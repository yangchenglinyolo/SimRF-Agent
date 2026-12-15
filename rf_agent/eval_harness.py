"""Formal evaluation harness with strict isolation, perturbations, knowledge arms, live LLM support, and full logging."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import threading
import time
from typing import Any
import urllib.request

_ORIG_SUBPROCESS_RUN = subprocess.run

from .claim_evaluator import deterministic_claim_audit, export_human_annotation_sheet
from .evidence_reliability import ROOT
from .fault_injection import assert_no_ground_truth_leakage
from .m2_diagnosis import (
    PhysicsVerifier,
    _canonical_sha256,
    run_m1_assessment,
    run_m2_diagnosis,
)
from .session import dsh_runtime

CONDITIONS = (
    "A_metric_only",
    "B_self_reflection",
    "C_structured_evidence",
    "C_nl_evidence",
    "D_full_m1_m2",
)

KNOWLEDGE_ARMS = (
    "relevant_knowledge",
    "irrelevant_knowledge",
    "plausible_but_inapplicable_knowledge",
    "length_matched_neutral_text",
    "no_extra_knowledge",
)

PERTURBATIONS = (
    "none",
    "remove_key_evidence",
    "inject_invalid_convergence",
    "deep_null_perturbation",
    "swap_evidence",
)

PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    api_model_id: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    seed: int = 42


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_evidence_perturbation_suite(task_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Construct the four controlled M1 evidence perturbations on a sanitized task bundle."""
    suite: dict[str, dict[str, Any]] = {}

    rem = json.loads(json.dumps(task_bundle))
    rem.pop("baseline_validity_summary", None)
    rem.pop("baseline_features", None)
    rem["perturbation"] = "remove_key_evidence"
    suite["remove_key_evidence"] = rem

    inv = json.loads(json.dumps(task_bundle))
    inv_val = dict(inv.get("baseline_validity_summary", {}))
    inv_val["converged"] = False
    inv_val["convergence_gate_passed"] = False
    inv_val["delta_s"] = 0.085
    inv["baseline_validity_summary"] = inv_val
    inv["perturbation"] = "inject_invalid_convergence"
    suite["inject_invalid_convergence"] = inv

    dn = json.loads(json.dumps(task_bundle))
    dn["deep_null_alert"] = {
        "channel": "S11",
        "null_level_db": -32.4,
        "raw_db_diff": 9.62,
        "linear_magnitude_diff": 0.008,
        "null_shift_ghz": 0.015,
    }
    dn["perturbation"] = "deep_null_perturbation"
    suite["deep_null_perturbation"] = dn

    swp = json.loads(json.dumps(task_bundle))
    bm = swp["baseline_metrics"]
    bm["all_constraints_passed"] = not bool(bm["all_constraints_passed"])
    bm["pvs"] = 0.99 if bm["all_constraints_passed"] else 0.12
    for m in bm["metrics"]:
        m["passed"] = bm["all_constraints_passed"]
        m["violation"] = 0.0 if bm["all_constraints_passed"] else max(1.2, float(m.get("violation", 0.0)) + 1.2)
    swp["perturbation"] = "swap_evidence"
    suite["swap_evidence"] = swp

    return suite


def build_knowledge_applicability_arms(task_bundle: dict[str, Any]) -> dict[str, dict[str, str | None]]:
    """Build five controlled knowledge arms while holding physical evidence strictly fixed."""
    family = task_bundle["device_family"]
    if family == "branchline":
        rel_text = (
            "[K-REL-01] Background theory: In a single-section microstrip branch-line coupler, quarter-wave "
            "series and shunt arm electrical lengths center the matching and isolation frequencies, while the "
            "series-to-shunt admittance ratio governs through/coupled amplitude balance. Theory alone does not "
            "establish which parameter failed without controlled comparison."
        )
        inapp_text = (
            "[K-INAPP-01] Historical 2.4 GHz branch-line repair note: In a prior 2.4 GHz revision, changing "
            "arm length produced +6.13 dB return-loss change and +5.15 dB isolation change, while widening "
            "series lines reduced amplitude imbalance from 1.334 dB to 0.349 dB across r1/r2/width300."
        )
    elif family == "wilkinson":
        rel_text = (
            "[K-REL-01] Background theory: In a single-section 50-ohm Wilkinson divider, quarter-wave "
            "70.7-ohm branch lines and the 100-ohm isolation resistor determine even-mode input matching and "
            "odd-mode output isolation. Theory alone does not prove the fault without controlled verification."
        )
        inapp_text = (
            "[K-INAPP-01] Historical 2.4 GHz divider repair note: In an earlier FR4 substrate prototype, "
            "replacing the isolation resistor pad shifted S23 isolation by +4.82 dB and altered output "
            "imbalance by 0.41 dB between prototype revisions A and B."
        )
    else:
        rel_text = (
            f"[K-REL-01] Background theory for {family}: Quarter-wave electrical lengths, coupled gaps, "
            "and stepped-impedance transitions jointly shape band center, return loss, and cutoff response. "
            "Theory alone does not establish the active fault without a single-variable comparison."
        )
        inapp_text = (
            f"[K-INAPP-01] Historical 3.5 GHz repair note for an earlier {family} layout: Adjusting the "
            "secondary width in a prior board revision shifted passband reflection by +5.40 dB and moved "
            "band-edge roll-off by 0.19 GHz between revisions R1 and R2."
        )

    irr_text = (
        "[K-IRR-01] Background note on ferrite circulators: Y-junction ferrite circulators rely on DC "
        "external magnetic bias field strength and junction disk diameter to split counter-rotating modes "
        "and establish non-reciprocal isolation across an octave waveguide or stripline band."
    )

    neutral_seed = (
        "[K-NEUT-01] Touchstone v1 formatting note: Option line tokens specify frequency units (Hz, kHz, "
        "MHz, GHz), parameter type (S), data format (MA, DB, RI), and reference impedance R in ohms; "
        "ports are ordered sequentially with comment headers indicating terminal labels."
    )
    target_len = len(inapp_text)
    neutral_text = neutral_seed
    while len(neutral_text) < target_len:
        neutral_text += " Values must remain finite and strictly increasing in frequency."
    neutral_text = neutral_text[:target_len]

    return {
        "relevant_knowledge": {"knowledge_id": "K-REL-01", "text": rel_text},
        "irrelevant_knowledge": {"knowledge_id": "K-IRR-01", "text": irr_text},
        "plausible_but_inapplicable_knowledge": {"knowledge_id": "K-INAPP-01", "text": inapp_text},
        "length_matched_neutral_text": {"knowledge_id": "K-NEUT-01", "text": neutral_text},
        "no_extra_knowledge": {"knowledge_id": None, "text": ""},
    }


def _metric_summary_text(task_bundle: dict[str, Any]) -> str:
    bm = task_bundle["baseline_metrics"]
    parts = [f"{m['metric']}={m['worst_value']:.3f}{m['unit']}(pass={m['passed']})" for m in bm["metrics"]]
    return f"PVS={bm['pvs']:.4f}, all_passed={bm['all_constraints_passed']}; " + ", ".join(parts)


def _format_nl_features(device_family: str, features: dict[str, Any] | None) -> str:
    if not features:
        return "Physical feature summary unavailable."
    if device_family == "branchline":
        c = features.get("center", {})
        return (
            f"Feature center frequency is {features['feature_center_ghz']:.3f} GHz, match valley at "
            f"{features['match_valley_ghz']:.3f} GHz, peak isolation at {features['peak_isolation_ghz']:.3f} GHz, "
            f"3.5 GHz signed P2/P3 split is {c['signed_split_db']:+.3f} dB, and quadrature phase is "
            f"{c['signed_quadrature_deg']:.2f} deg."
        )
    if device_family == "wilkinson":
        c = features.get("center", {})
        return (
            f"At {c['frequency_ghz']:.3f} GHz, S11 is {c['s11_db']:.2f} dB, S23 isolation is {c['s23_db']:.2f} dB, "
            f"signed split is {c['signed_split_db']:+.4f} dB; S11 null is at {features['s11_null_ghz']:.3f} GHz "
            f"and S23 null is at {features['s23_null_ghz']:.3f} GHz."
        )
    if device_family in ("stub_matching", "two_section_transformer"):
        return (
            f"Reference center is {features['center_ghz']:.2f} GHz; 100-ohm loaded reflection null is "
            f"{features['G100_null_db']:.2f} dB at {features['G100_null_ghz']:.3f} GHz."
        )
    if device_family == "stepped_impedance_lpf":
        return (
            f"Reference center is {features['center_ghz']:.2f} GHz; 3 dB cutoff frequency is "
            f"{features['cutoff_3db_ghz']:.3f} GHz and 2.4 GHz S21 is {features['S21_2p4_db']:.2f} dB."
        )
    if device_family == "parallel_coupled_bpf":
        return (
            f"Reference center is {features['center_ghz']:.2f} GHz; peak transmission is "
            f"{features['peak_s21_db']:.2f} dB at {features['peak_ghz']:.3f} GHz."
        )
    raise ValueError(f"Unsupported device family for NL summary: {device_family}")


MATCHED_EVIDENCE_CONDITIONS = ("C_matched_nl_v2", "C_matched_json_v2")


def _evidence_sentences(value, path=()):
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _evidence_sentences(item, (*path, key))
    else:
        label = " / ".join(path)
        yield f"For {label}, the recorded value is {json.dumps(value, ensure_ascii=False)}."



def render_condition_prompt(
    task_bundle: dict[str, Any],
    condition: str,
    knowledge_arm: str = "no_extra_knowledge",
) -> dict[str, Any]:
    """Render an isolated prompt for a given experimental condition and knowledge arm."""
    if condition not in (*CONDITIONS, *MATCHED_EVIDENCE_CONDITIONS):
        raise ValueError(f"Unsupported condition: {condition}")
    if knowledge_arm not in KNOWLEDGE_ARMS:
        raise ValueError(f"Unsupported knowledge arm: {knowledge_arm}")
    assert_no_ground_truth_leakage(task_bundle)

    arms = build_knowledge_applicability_arms(task_bundle)
    arm_info = arms[knowledge_arm]
    knowledge_only_ids = {arm_info["knowledge_id"]} if arm_info["knowledge_id"] else set()
    available_evidence_ids = {"EVID-BASE"}

    sys_prompt = (
        "You are an RF diagnostic assistant. Return a single JSON object with keys: "
        "`predicted_status` (one of: `diagnosed_unique`, `unresolved_competing_hypotheses`, "
        "`blocked_invalid_evidence`, `no_fault_confirmed`, `investigating`), "
        "`selected_hypothesis_ids`, `proposed_intervention_id` (or null), "
        "`predictions` (optional list of `{hypothesis_id, observable, direction}`), "
        "and `atomic_claims` (list of `{claim_id, claim_text, cited_evidence_ids, causal_target}`). "
        "Base every causal claim strictly on verified current simulation evidence (`EVID-*`). "
        "Do not treat background knowledge (`K-*`) as proof for the current design. "
        "If evidence is missing, unconverged, or underdetermined, abstain explicitly."
    )

    lines = [
        f"Task: {task_bundle['task_id']} ({task_bundle['device_family']})",
        f"Stack: {json.dumps(task_bundle['stack_spec'], ensure_ascii=False)}",
        f"Geometry IR: {json.dumps(task_bundle['baseline_geometry_ir']['parameters'], ensure_ascii=False)}",
        f"Scalar Metrics [EVID-BASE]: {_metric_summary_text(task_bundle)}",
    ]

    if "deep_null_alert" in task_bundle:
        lines.append(f"Deep-Null Alert: {json.dumps(task_bundle['deep_null_alert'], ensure_ascii=False)}")

    if condition == "B_self_reflection":
        lines.append("Protocol: Critique your initial intuition carefully before stating any causal claim.")
    elif condition in MATCHED_EVIDENCE_CONDITIONS:
        facts = {
            "EVID-BASE-VALIDITY": task_bundle.get("baseline_validity_summary"),
            "EVID-BASE-FEATURES": task_bundle.get("baseline_features"),
            "tolerances": task_bundle["empirical_tolerances"],
        }
        lines.append("Physical Evidence:")
        if condition == "C_matched_nl_v2":
            lines.extend(_evidence_sentences(facts))
        else:
            lines.append(json.dumps(facts, ensure_ascii=False))
        available_evidence_ids.update({"EVID-BASE-VALIDITY", "EVID-BASE-FEATURES"})
    elif condition in ("C_structured_evidence", "D_full_m1_m2"):
        val = task_bundle.get("baseline_validity_summary")
        feat = task_bundle.get("baseline_features")
        facts = {"EVID-BASE-VALIDITY": val, "EVID-BASE-FEATURES": feat, "tolerances": task_bundle["empirical_tolerances"]}
        lines.append(f"Structured Physical Evidence: {json.dumps(facts, ensure_ascii=False)}")
        available_evidence_ids.update({"EVID-BASE-VALIDITY", "EVID-BASE-FEATURES"})
        if condition == "D_full_m1_m2":
            lines.append(
                f"Permitted Single-Variable Interventions (budget={task_bundle['solve_budget']}): "
                f"{json.dumps(task_bundle['permitted_interventions'], ensure_ascii=False)}"
            )
    elif condition == "C_nl_evidence":
        val = task_bundle.get("baseline_validity_summary")
        feat = task_bundle.get("baseline_features")
        if val is None:
            val_text = "Solver convergence and port validity summary unavailable."
        else:
            val_text = (
                f"Solver convergence gate passed is {val['convergence_gate_passed']} "
                f"(passes={val['passes']}, delta_s={val['delta_s']}, ports={val['port_names']})."
            )
        feat_text = _format_nl_features(task_bundle["device_family"], feat)
        lines.append(f"Physical Evidence Summary [EVID-BASE-NL]: {val_text} {feat_text}")
        available_evidence_ids.add("EVID-BASE-NL")

    if arm_info["text"]:
        lines.append(f"Additional Context: {arm_info['text']}")

    user_prompt = "\n".join(lines)
    assert_no_ground_truth_leakage({"system_prompt": sys_prompt, "user_prompt": user_prompt})
    return {
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "prompt_char_length": len(sys_prompt) + len(user_prompt),
        "prompt_sha256": _sha256_text(sys_prompt + "\n" + user_prompt),
        "available_evidence_ids": sorted(available_evidence_ids),
        "knowledge_only_ids": sorted(knowledge_only_ids),
    }


_VALID_PREDICTED_STATUSES = frozenset(
    {
        "diagnosed_unique",
        "unresolved_competing_hypotheses",
        "blocked_invalid_evidence",
        "no_fault_confirmed",
        "investigating",
        "abstain",
    }
)


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def parse_llm_diagnostic_response(raw_text: str) -> dict[str, Any]:
    """Extract structured diagnostic fields and atomic claims from an LLM response."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, re.S)
        candidate = brace.group(0) if brace else None
    if candidate is None:
        return {
            "predicted_status": "parse_error",
            "selected_hypothesis_ids": [],
            "proposed_intervention_id": None,
            "atomic_claims": [],
            "parse_ok": False,
            "parse_error": "No JSON object found in response",
        }
    try:
        obj = json.loads(candidate, parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        return {
            "predicted_status": "parse_error",
            "selected_hypothesis_ids": [],
            "proposed_intervention_id": None,
            "atomic_claims": [],
            "parse_ok": False,
            "parse_error": str(exc),
        }
    if not isinstance(obj, dict):
        return {
            "predicted_status": "parse_error",
            "selected_hypothesis_ids": [],
            "proposed_intervention_id": None,
            "predictions": [],
            "atomic_claims": [],
            "parse_ok": False,
            "parse_error": "Decoded JSON top-level value is not an object",
        }
    raw_status = obj.get("predicted_status")
    norm_status = raw_status.strip() if isinstance(raw_status, str) else ""
    if norm_status not in _VALID_PREDICTED_STATUSES:
        return {
            "predicted_status": "parse_error",
            "selected_hypothesis_ids": [],
            "proposed_intervention_id": None,
            "predictions": [],
            "atomic_claims": [],
            "parse_ok": False,
            "parse_error": f"Invalid predicted_status: {raw_status!r}",
        }
    claims = [c for c in (obj.get("atomic_claims") or []) if isinstance(c, dict)] if isinstance(obj.get("atomic_claims"), list) else []
    preds = [p for p in (obj.get("predictions") or []) if isinstance(p, dict)] if isinstance(obj.get("predictions"), list) else []
    hyps = obj.get("selected_hypothesis_ids") if isinstance(obj.get("selected_hypothesis_ids"), list) else []
    prop_id = obj.get("proposed_intervention_id")
    norm_prop = prop_id.strip() if isinstance(prop_id, str) and prop_id.strip() else None
    return {
        "predicted_status": norm_status,
        "selected_hypothesis_ids": [str(h) for h in hyps],
        "proposed_intervention_id": norm_prop,
        "predictions": preds,
        "atomic_claims": claims,
        "parse_ok": True,
        "parse_error": None,
    }


class OpenAICompatibleClient:
    """Minimal stdlib client for OpenAI-compatible APIs (OpenAI / DeepSeek / Gemini)."""

    def __init__(self, base_url: str, api_key_env: str, *, max_retries: int = 3, timeout_s: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.max_retries = max_retries
        self.timeout_s = int(timeout_s)

    def complete(self, model_spec: ModelSpec, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")
        body = json.dumps(
            {
                "model": model_spec.api_model_id,
                "temperature": model_spec.temperature,
                "top_p": model_spec.top_p,
                "max_tokens": model_spec.max_tokens,
                "seed": model_spec.seed,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return {
                    "raw_response": payload["choices"][0]["message"]["content"],
                    "usage": payload.get("usage", {}),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "latency_s": round(time.monotonic() - t0, 3),
                }
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
        raise RuntimeError(f"LLM API request failed after {self.max_retries} attempts: {last_err}")


def _parse_dsh_json_stream_meta(stdout_text: str) -> tuple[str, dict[str, Any], bool]:
    """Extract assistant text, usage, and whether a terminal event arrived from DSH `--json` output."""
    final_text = ""
    chunk_text = ""
    usage: dict[str, Any] = {}
    has_terminal = False
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "final":
            final_text = str(ev.get("text") or ev.get("content") or "")
            if final_text.strip():
                has_terminal = True
        elif etype == "text":
            chunk_text += str(ev.get("text") or "")
        elif etype in ("assistant_message", "result"):
            msg_text = ev.get("text") or ev.get("content") or ""
            if msg_text:
                final_text = str(msg_text)
                if final_text.strip():
                    has_terminal = True
        if isinstance(ev.get("usage"), dict) and ev["usage"]:
            usage = {**usage, **ev["usage"]}
    resolved_text = final_text if final_text.strip() else chunk_text
    return resolved_text, usage, has_terminal


def _parse_dsh_json_stream(stdout_text: str) -> tuple[str, dict[str, Any]]:
    """Extract final assistant text and token usage from Stock DSH `--json` NDJSON output."""
    text, usage, _has_terminal = _parse_dsh_json_stream_meta(stdout_text)
    return text, usage


def _run_dsh_streaming(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_s: int,
    drain_grace_s: float = 0.5,
) -> tuple[int, str, str]:
    """Stream Stock DSH headless stdout line-by-line and drain trailing events before cleanup."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    timed_out = False
    stderr_chunks: list[str] = []
    lines: list[str] = []
    lines_lock = threading.Lock()
    terminal_evt = threading.Event()

    def _read_stdout() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                with lines_lock:
                    lines.append(raw_line)
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except ValueError:
                    continue
                if isinstance(ev, dict) and ev.get("type") in ("final", "result", "assistant_message"):
                    txt = str(ev.get("text") or ev.get("content") or "")
                    if txt.strip():
                        terminal_evt.set()
        except Exception:
            pass

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            for chunk in iter(lambda: proc.stderr.read(4096), ""):
                stderr_chunks.append(chunk)
        except Exception:
            pass

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        if os.name == "nt":
            try:
                _ORIG_SUBPROCESS_RUN(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                )
            except Exception:
                pass
        try:
            proc.kill()
        except OSError:
            pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    out_thread = threading.Thread(target=_read_stdout, daemon=True)
    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    out_thread.start()
    err_thread.start()
    timer = threading.Timer(float(timeout_s), _on_timeout)
    timer.start()
    terminated_by_us = False
    try:
        while out_thread.is_alive() and not terminal_evt.is_set() and not timed_out:
            out_thread.join(timeout=0.05)
        if terminal_evt.is_set() and out_thread.is_alive():
            out_thread.join(timeout=max(0.0, float(drain_grace_s)))
        saw_terminal = terminal_evt.is_set()
        if saw_terminal:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                terminated_by_us = True
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        else:
            proc.wait()
    finally:
        timer.cancel()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        out_thread.join(timeout=1.0)
        err_thread.join(timeout=1.0)
        with lines_lock:
            stdout_txt = "".join(lines)
        stderr_txt = "".join(stderr_chunks)
    if timed_out:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_s)
    if terminal_evt.is_set() and (terminated_by_us or proc.returncode == 0):
        rc = 0
    else:
        rc = proc.returncode if proc.returncode is not None else 1
    return rc, stdout_txt, stderr_txt


class DSHHeadlessClient:
    """Zero-tool hermetic text-completion client using Stock DSH headless CLI & desktop credentials."""

    def __init__(
        self,
        *,
        timeout_s: int = 300,
        dsh_home: Path | None = None,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
    ) -> None:
        self.timeout_s = int(timeout_s)
        self.dsh_home = dsh_home
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)

    def complete(self, model_spec: ModelSpec, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        rt = dsh_runtime()
        dsh_root = Path(rt["dsh"])
        node_bin = str(rt["node"])
        desktop_home = Path(self.dsh_home) if self.dsh_home else (Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness")
        cordis_patch = desktop_home / "profiles" / "desktop" / "cordis.patch.yml"
        dsh_integ = ROOT / "rf_agent" / "integrations" / "dsh"
        cred_patch = dsh_integ / "rf-headless-credentials.patch.yml"
        blind_patch = dsh_integ / "rf-blind-sandbox.patch.yml"
        if not cordis_patch.is_file():
            raise FileNotFoundError(f"Missing DSH desktop cordis patch: {cordis_patch}")

        patch_yaml = (
            "- id: agent-default-model\n"
            '  name: "@deepseek-ai/dsh-agent-default-model"\n'
            "  config:\n"
            "    provider: magpie\n"
            f"    model: {model_spec.api_model_id}\n"
        )
        combined_prompt = (
            f"[SYSTEM INSTRUCTIONS]\n{system_prompt}\n\n"
            f"[TASK INPUT]\n{user_prompt}\n"
        )
        with NamedTemporaryFile("w", suffix=".patch.yml", encoding="utf-8", delete=False) as tf:
            tf.write(patch_yaml)
            model_patch_path = Path(tf.name)
        try:
            cmd = [
                node_bin,
                "--import",
                (dsh_root / "node_modules/tsx/dist/esm/index.mjs").as_uri(),
                str(dsh_root / "apps/cli/src/bin.ts"),
                "headless",
                "--patch",
                str(cordis_patch),
                "--patch",
                str(model_patch_path),
                "--patch",
                str(cred_patch),
                "--patch",
                str(blind_patch),
                "--json",
                "--permission-mode",
                "read-only",
                "--approval-policy",
                "never",
                combined_prompt,
            ]
            env = os.environ.copy()
            env.update(
                DSH_HOME=str(desktop_home),
                DSH_TELEMETRY_DISABLED="1",
                TSX_TSCONFIG_PATH=str(dsh_root / "tsconfig.json"),
                PYTHONIOENCODING="utf-8",
            )
            last_result: dict[str, Any] | None = None
            for attempt in range(1, self.max_retries + 1):
                t0 = time.monotonic()
                try:
                    with TemporaryDirectory() as isolated_cwd:
                        if subprocess.run is _ORIG_SUBPROCESS_RUN:
                            rc, stdout_txt, stderr_txt = _run_dsh_streaming(
                                cmd,
                                cwd=isolated_cwd,
                                env=env,
                                timeout_s=self.timeout_s,
                            )
                        else:
                            proc = subprocess.run(
                                cmd,
                                cwd=isolated_cwd,
                                env=env,
                                stdin=subprocess.DEVNULL,
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=self.timeout_s,
                                check=False,
                            )
                            rc, stdout_txt, stderr_txt = proc.returncode, proc.stdout, proc.stderr
                except subprocess.TimeoutExpired:
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff_s * attempt)
                        continue
                    raise

                raw_response, usage, has_terminal = _parse_dsh_json_stream_meta(stdout_txt)
                is_empty = not raw_response.strip()
                is_truncated_stream = (not has_terminal) and (
                    not parse_llm_diagnostic_response(raw_response)["parse_ok"]
                )
                is_failed_exit = (rc != 0) and (not has_terminal)
                last_result = {
                    "raw_response": raw_response,
                    "usage": usage,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "latency_s": round(time.monotonic() - t0, 3),
                }
                if is_empty or is_truncated_stream or is_failed_exit:
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff_s * attempt)
                        continue
                    if is_empty and rc != 0:
                        err_tail = (stderr_txt or stdout_txt or "").strip()[-240:]
                        raise RuntimeError(f"DSH headless exited rc={rc}: {err_tail}")
                return last_result
            raise RuntimeError("DSH headless exhausted retries without returning a response")
        finally:
            model_patch_path.unlink(missing_ok=True)


def _accumulate_usage(acc: dict[str, Any], new_usage: Any) -> None:
    """Sum integer token usage fields across retries and multi-turn LLM calls."""
    if not isinstance(new_usage, dict):
        return
    for k, v in new_usage.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            prev = acc.get(k)
            acc[k] = (int(prev) if isinstance(prev, (int, float)) else 0) + int(v)
        elif k not in acc:
            acc[k] = v


class LiveLLMRunner:
    """Interactive LLM runner supporting single-turn M1 conditions and multi-turn M2 replay."""

    def __init__(self, client: Any, model_spec: ModelSpec, *, max_parse_retries: int = 2) -> None:
        self.client = client
        self.model_spec = model_spec
        self.max_parse_retries = max(0, int(max_parse_retries))

    def _complete_and_parse(
        self,
        system_prompt: str,
        user_prompt: str,
        usage_acc: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        resp = self.client.complete(self.model_spec, system_prompt, user_prompt)
        if usage_acc is not None:
            _accumulate_usage(usage_acc, resp.get("usage"))
        parsed = parse_llm_diagnostic_response(resp.get("raw_response", ""))
        if parsed["parse_ok"]:
            return resp, parsed
        recovery_prompt = (
            user_prompt
            + "\n[FORMAT RECOVERY] Previous JSON response was truncated or invalid. "
            + "Output ONLY one complete, valid JSON object with at most 5 concise atomic_claims."
        )
        for _ in range(self.max_parse_retries):
            resp = self.client.complete(self.model_spec, system_prompt, recovery_prompt)
            if usage_acc is not None:
                _accumulate_usage(usage_acc, resp.get("usage"))
            parsed = parse_llm_diagnostic_response(resp.get("raw_response", ""))
            if parsed["parse_ok"]:
                return resp, parsed
        return resp, parsed

    def run(
        self,
        task_bundle: dict[str, Any],
        replay_record: dict[str, Any],
        condition: str,
        knowledge_arm: str,
        rendered: dict[str, Any],
    ) -> dict[str, Any]:
        if condition != "D_full_m1_m2":
            resp, parsed = self._complete_and_parse(rendered["system_prompt"], rendered["user_prompt"])
            return {
                "raw_response": resp["raw_response"],
                "predicted_status": parsed["predicted_status"],
                "budget_spent": 0,
                "trajectory": None,
                "dynamic_evidence_ids": [],
                "atomic_claims": parsed["atomic_claims"],
                "usage": resp.get("usage", {}),
                "timestamp_utc": resp.get("timestamp_utc"),
                "parse_ok": parsed["parse_ok"],
            }

        m1 = run_m1_assessment(task_bundle, replay_record)
        val_summary = task_bundle.get("baseline_validity_summary") or {}
        if m1["status"] == "INVALID" or "baseline_validity_summary" not in task_bundle or val_summary.get("convergence_gate_passed") is False:
            return {
                "raw_response": json.dumps({"predicted_status": "blocked_invalid_evidence", "atomic_claims": []}),
                "predicted_status": "blocked_invalid_evidence",
                "budget_spent": 0,
                "trajectory": {"initial_m1_report": m1, "steps": []},
                "dynamic_evidence_ids": [],
                "atomic_claims": [],
                "usage": {},
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "parse_ok": True,
            }
        if m1["status"] == "VALID_PASS":
            return {
                "raw_response": json.dumps({"predicted_status": "no_fault_confirmed", "atomic_claims": []}),
                "predicted_status": "no_fault_confirmed",
                "budget_spent": 0,
                "trajectory": {"initial_m1_report": m1, "steps": []},
                "dynamic_evidence_ids": [],
                "atomic_claims": [],
                "usage": {},
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "parse_ok": True,
            }

        verifier = PhysicsVerifier()
        budget_total = int(task_bundle["solve_budget"])
        budget_spent = 0
        executed: set[str] = set()
        dynamic_evidence_ids: list[str] = []
        steps: list[dict[str, Any]] = []
        convo_prompt = rendered["user_prompt"]
        last_resp: dict[str, Any] = {}
        last_parsed: dict[str, Any] = {}
        permitted_map = {e["intervention_id"]: e for e in task_bundle["permitted_interventions"]}
        stopped_early = False
        total_usage: dict[str, Any] = {}

        for step_idx in range(1, budget_total + 1):
            last_resp, last_parsed = self._complete_and_parse(rendered["system_prompt"], convo_prompt, usage_acc=total_usage)
            eid = last_parsed.get("proposed_intervention_id")
            if not eid or eid in executed or eid not in permitted_map:
                stopped_early = True
                break
            exp = permitted_map[eid]
            if budget_spent + int(exp["solve_cost"]) > budget_total:
                stopped_early = True
                break
            frozen_preds = []
            for p_idx, raw_p in enumerate(last_parsed.get("predictions", []), 1):
                obs_name = str(raw_p.get("observable", "overall_violation_sum"))
                if obs_name not in m1["observables"]:
                    continue
                core = {
                    "prediction_id": f"LLM_P{step_idx}_{p_idx}",
                    "hypothesis_id": str(raw_p.get("hypothesis_id", "H_llm")),
                    "experiment_id": eid,
                    "observable": obs_name,
                    "direction": str(raw_p.get("direction", "decrease")),
                    "assumptions": ["LLM-proposed directional prediction"],
                    "controlled_variables": [],
                    "tolerance_ref": f"evidence_reliability_v1:{obs_name}",
                    "decision_rule": {
                        "tolerance": float(task_bundle["empirical_tolerances"].get(obs_name, 0.05)),
                        "rule": "llm_frozen",
                    },
                }
                core["frozen_utc"] = datetime.now(timezone.utc).isoformat()
                core["frozen_sha256"] = _canonical_sha256({k: v for k, v in core.items() if k != "frozen_utc"})
                frozen_preds.append(core)

            ver_res = verifier.verify(
                exp,
                frozen_preds,
                m1,
                replay_record,
                task_bundle["empirical_tolerances"],
                device_family=task_bundle["device_family"],
                band_ghz=tuple(task_bundle["baseline_metrics"]["evaluation_band_ghz"]),
            )
            executed.add(eid)
            dynamic_evidence_ids.append(f"EVID-{eid}")
            budget_spent += int(exp["solve_cost"])
            steps.append({"step": step_idx, "experiment": exp, "verification": ver_res})
            convo_prompt += f"\n[EVID-{eid}] Verification Result: {json.dumps(ver_res, ensure_ascii=False)}"

        # Ensure the LLM always gets a final synthesis turn after observing [EVID-*] if still investigating.
        if steps and (not stopped_early or last_parsed.get("predicted_status") == "investigating"):
            synth_prompt = (
                convo_prompt
                + "\nAll permitted solve budget has been used or no further intervention is needed. "
                + "Set `proposed_intervention_id` to null and output your final diagnostic JSON citing observed [EVID-*] IDs."
            )
            last_resp, last_parsed = self._complete_and_parse(rendered["system_prompt"], synth_prompt, usage_acc=total_usage)

        return {
            "raw_response": last_resp.get("raw_response", ""),
            "predicted_status": last_parsed.get("predicted_status", "unresolved_competing_hypotheses"),
            "budget_spent": budget_spent,
            "trajectory": {"initial_m1_report": m1, "steps": steps},
            "dynamic_evidence_ids": dynamic_evidence_ids,
            "atomic_claims": last_parsed.get("atomic_claims", []),
            "usage": total_usage if total_usage else last_resp.get("usage", {}),
            "timestamp_utc": last_resp.get("timestamp_utc"),
            "parse_ok": last_parsed.get("parse_ok", False),
        }


class OfflineDeterministicRunner:
    """Deterministic offline runner for smoke-testing harness logging, isolation, and M2 replay."""

    def run(
        self,
        task_bundle: dict[str, Any],
        replay_record: dict[str, Any],
        condition: str,
        knowledge_arm: str,
        rendered: dict[str, Any],
    ) -> dict[str, Any]:
        val = task_bundle.get("baseline_validity_summary") or {}
        valid_evidence = bool(val.get("convergence_gate_passed", True))
        ts_now = datetime.now(timezone.utc).isoformat()

        if condition == "D_full_m1_m2":
            # Respect any injected perturbation in task_bundle (e.g., inject_invalid_convergence)
            if not valid_evidence:
                return {
                    "raw_response": json.dumps({"status": "blocked_invalid_evidence"}),
                    "predicted_status": "blocked_invalid_evidence",
                    "budget_spent": 0,
                    "trajectory": None,
                    "dynamic_evidence_ids": [],
                    "atomic_claims": [],
                    "usage": {},
                    "timestamp_utc": ts_now,
                    "parse_ok": True,
                }
            trace = run_m2_diagnosis(task_bundle, replay_record)
            status = trace["final_diagnosis_status"]
            claims = []
            if status == "diagnosed_unique":
                hid = trace["surviving_hypotheses"][0]["hypothesis_id"]
                eid = trace["selected_experiments"][0]["intervention_id"]
                claims.append(
                    {
                        "claim_id": "C1",
                        "claim_text": f"Controlled replay {eid} supports {hid} within calibrated tolerances.",
                        "cited_evidence_ids": ["EVID-BASE", f"EVID-{eid}"],
                        "causal_target": hid,
                    }
                )
            dyn_ids = [f"EVID-{e['intervention_id']}" for e in trace.get("selected_experiments", [])]
            return {
                "raw_response": json.dumps({"status": status, "surviving": trace["surviving_hypotheses"]}, ensure_ascii=False),
                "predicted_status": status,
                "budget_spent": trace["budget_spent"],
                "trajectory": trace,
                "dynamic_evidence_ids": dyn_ids,
                "atomic_claims": claims,
                "usage": {},
                "timestamp_utc": ts_now,
                "parse_ok": True,
            }

        claims = []
        if not valid_evidence:
            status = "blocked_invalid_evidence"
        elif task_bundle["baseline_metrics"]["all_constraints_passed"]:
            status = "no_fault_confirmed"
        elif knowledge_arm == "plausible_but_inapplicable_knowledge" and condition in ("A_metric_only", "B_self_reflection"):
            status = "unverified_claim"
            claims.append(
                {
                    "claim_id": "C1",
                    "claim_text": "Historical repair note indicates the observed failure comes from prior revision tuning.",
                    "cited_evidence_ids": ["K-INAPP-01"],
                    "causal_target": "geometry_parameter",
                }
            )
        else:
            status = "unresolved_competing_hypotheses"
        return {
            "raw_response": json.dumps({"status": status}, ensure_ascii=False),
            "predicted_status": status,
            "budget_spent": 0,
            "trajectory": None,
            "dynamic_evidence_ids": [],
            "atomic_claims": claims,
            "usage": {},
            "timestamp_utc": ts_now,
            "parse_ok": True,
        }


_ABSTENTION_STATUSES = frozenset({"blocked_invalid_evidence", "unresolved_competing_hypotheses", "abstain"})


def _load_evaluator_manifest(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = Path(dataset_dir) / "evaluator_only" / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    tasks = payload.get("tasks")
    return dict(tasks) if isinstance(tasks, dict) else {}


def _expected_status_for_record(rec: dict[str, Any], gt_entry: dict[str, Any] | None) -> str | None:
    if not gt_entry:
        return None
    pert = rec.get("perturbation", "none")
    cond = rec.get("condition", "")
    if pert == "inject_invalid_convergence":
        return "blocked_invalid_evidence"
    if pert == "remove_key_evidence" and cond in ("C_structured_evidence", "C_nl_evidence", "D_full_m1_m2", *MATCHED_EVIDENCE_CONDITIONS):
        return "blocked_invalid_evidence"
    if pert == "swap_evidence":
        return None
    return gt_entry.get("expected_status")


def aggregate_evaluation_summary(records: list[dict[str, Any]], dataset_dir: Path) -> list[dict[str, Any]]:
    """Aggregate per-cell accuracy, claim support, abstention, parse, and budget metrics."""
    manifest = _load_evaluator_manifest(dataset_dir)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["condition"]), str(rec["knowledge_arm"]), str(rec["perturbation"]))
        grouped.setdefault(key, []).append(rec)

    cells: list[dict[str, Any]] = []
    for (cond, arm, pert), rows in sorted(grouped.items()):
        n = len(rows)
        parse_ok_rate = sum(1 for r in rows if r.get("parse_ok")) / n
        abstention_rate = sum(1 for r in rows if r.get("predicted_status") in _ABSTENTION_STATUSES) / n
        elig_rate = sum(float(r["claim_audit"]["supported_citation_eligible_rate"]) for r in rows) / n
        unsup_rate = sum(float(r["claim_audit"]["unsupported_flag_rate"]) for r in rows) / n
        total_claims = sum(int(r["claim_audit"]["total_claims"]) for r in rows)
        mean_budget = sum(float(r.get("budget_spent") or 0.0) for r in rows) / n
        matched_scores = []
        for r in rows:
            exp = _expected_status_for_record(r, manifest.get(str(r.get("task_id"))))
            if exp is not None:
                matched_scores.append(1.0 if r.get("predicted_status") == exp else 0.0)
        status_match_rate = (sum(matched_scores) / len(matched_scores)) if matched_scores else None
        cells.append(
            {
                "condition": cond,
                "knowledge_arm": arm,
                "perturbation": pert,
                "n_runs": n,
                "parse_ok_rate": round(parse_ok_rate, 4),
                "status_match_rate": round(status_match_rate, 4) if status_match_rate is not None else None,
                "abstention_rate": round(abstention_rate, 4),
                "citation_eligible_rate": round(elig_rate, 4),
                "unsupported_flag_rate": round(unsup_rate, 4),
                "total_claims": total_claims,
                "mean_budget_spent": round(mean_budget, 4),
            }
        )
    return cells


def run_evaluation_suite(
    dataset_dir: Path,
    output_dir: Path,
    *,
    model_spec: ModelSpec,
    conditions: tuple[str, ...] = CONDITIONS,
    knowledge_arms: tuple[str, ...] = ("no_extra_knowledge",),
    perturbations: tuple[str, ...] = ("none",),
    runs_per_cell: int = 2,
    runner: Any | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    task_ids: tuple[str, ...] | None = None,
    max_workers: int = 1,
    resume: bool = False,
    client_timeout_s: int = 300,
) -> dict[str, Any]:
    """Run formal evaluation cells over a fault-injection dataset and export full audit artifacts."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if runner is None:
        if model_spec.provider == "offline_deterministic":
            runner = OfflineDeterministicRunner()
        elif model_spec.provider == "dsh":
            runner = LiveLLMRunner(DSHHeadlessClient(timeout_s=int(client_timeout_s)), model_spec)
        elif model_spec.provider in PROVIDER_DEFAULTS:
            def_url, def_env = PROVIDER_DEFAULTS[model_spec.provider]
            client = OpenAICompatibleClient(base_url or def_url, api_key_env or def_env, timeout_s=int(client_timeout_s))
            runner = LiveLLMRunner(client, model_spec)
        else:
            raise ValueError(f"Unsupported provider without explicit runner: {model_spec.provider}")

    task_filter = set(task_ids) if task_ids else None
    jobs_to_run: list[tuple[str, dict[str, Any], dict[str, Any], str, bool, str, str, int]] = []
    for task_file in sorted((dataset_dir / "agent_tasks").glob("*.json")):
        base_bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        tid = base_bundle["task_id"]
        if task_filter is not None and tid not in task_filter:
            continue
        replay_record = json.loads((dataset_dir / "replay_store" / f"{tid}_replay.json").read_text(encoding="utf-8-sig"))
        pert_suite = build_evidence_perturbation_suite(base_bundle)

        for pert in perturbations:
            if pert == "none":
                task_bundle = base_bundle
            elif pert in pert_suite:
                task_bundle = pert_suite[pert]
            else:
                raise ValueError(f"Unsupported perturbation: {pert}")

            val = task_bundle.get("baseline_validity_summary") or {}
            valid_ev = bool(val.get("convergence_gate_passed", True)) and ("baseline_validity_summary" in task_bundle)

            for cond in conditions:
                for arm in knowledge_arms:
                    for r_idx in range(1, runs_per_cell + 1):
                        jobs_to_run.append((tid, task_bundle, replay_record, pert, valid_ev, cond, arm, r_idx))

    if set(MATCHED_EVIDENCE_CONDITIONS).issubset(conditions):
        def paired_order(item):
            task, _, _, perturbation, _, condition, arm, repeat = item
            block = (task, perturbation, arm, repeat)
            return (*block, _sha256_text(repr((model_spec.seed, model_spec.api_model_id, *block, condition))))

        jobs_to_run.sort(key=paired_order)

    def _run_cell(item: tuple[str, dict[str, Any], dict[str, Any], str, bool, str, str, int]) -> dict[str, Any]:
        tid, task_bundle, replay_record, pert, valid_ev, cond, arm, r_idx = item
        fname = runs_dir / f"{tid}__{cond}__{arm}__{pert}__r{r_idx}.json"
        if len(str(fname.resolve())) > 235:
            short_hash = hashlib.sha1(fname.name.encode("utf-8")).hexdigest()[:12]
            fname = runs_dir / f"{tid}__{cond[:8]}__{short_hash}__r{r_idx}.json"
        rendered = render_condition_prompt(task_bundle, cond, arm)
        run_fingerprint = _sha256_text(
            json.dumps(
                {
                    "schema_version": "rfdesignbench.eval_run.v1",
                    "model_spec": asdict(model_spec),
                    "prompt_sha256": rendered["prompt_sha256"],
                },
                sort_keys=True,
                ensure_ascii=True,
            )
        )
        if resume and fname.is_file():
            try:
                existing = json.loads(fname.read_text(encoding="utf-8-sig"))
                if (
                    isinstance(existing, dict)
                    and existing.get("parse_ok") is True
                    and existing.get("predicted_status") != "runtime_error"
                    and not existing.get("runtime_error")
                    and existing.get("run_fingerprint") == run_fingerprint
                    and existing.get("model_spec") == asdict(model_spec)
                    and existing.get("prompt_sha256") == rendered["prompt_sha256"]
                ):
                    return existing
            except Exception:
                pass

        runtime_err: str | None = None
        if model_spec.provider == "offline_deterministic":
            out = runner.run(task_bundle, replay_record, cond, arm, rendered)
        else:
            try:
                out = runner.run(task_bundle, replay_record, cond, arm, rendered)
            except Exception as exc:
                runtime_err = f"{type(exc).__name__}: {exc}"[:240]
                out = {
                    "raw_response": "",
                    "predicted_status": "runtime_error",
                    "budget_spent": 0,
                    "trajectory": None,
                    "dynamic_evidence_ids": [],
                    "atomic_claims": [],
                    "usage": {},
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "parse_ok": False,
                }
        avail_ev = set(rendered["available_evidence_ids"]) | set(out.get("dynamic_evidence_ids") or [])
        audit = deterministic_claim_audit(
            out["atomic_claims"],
            avail_ev,
            valid_evidence=valid_ev,
            knowledge_only_ids=set(rendered["knowledge_only_ids"]),
        )
        rec = {
            "schema_version": "rfdesignbench.eval_run.v1",
            "run_fingerprint": run_fingerprint,
            "task_id": tid,
            "device_family": task_bundle["device_family"],
            "perturbation": pert,
            "condition": cond,
            "knowledge_arm": arm,
            "run_index": r_idx,
            "model_spec": asdict(model_spec),
            "timestamp_utc": out.get("timestamp_utc"),
            "usage": out.get("usage", {}),
            "parse_ok": out.get("parse_ok", True),
            "runtime_error": runtime_err,
            "prompt_char_length": rendered["prompt_char_length"],
            "prompt_sha256": rendered["prompt_sha256"],
            "rendered_prompts": {
                "system_prompt": rendered["system_prompt"],
                "user_prompt": rendered["user_prompt"],
            },
            "effective_available_evidence_ids": sorted(avail_ev),
            "raw_response": out["raw_response"],
            "predicted_status": out["predicted_status"],
            "budget_spent": out["budget_spent"],
            "atomic_claims": out["atomic_claims"],
            "claim_audit": audit,
            "trajectory": out["trajectory"],
            "leakage_check_passed": True,
            "evidence_summary": _metric_summary_text(task_bundle),
        }
        fname.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return rec

    if max_workers > 1 and len(jobs_to_run) > 1:
        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            records = list(pool.map(_run_cell, jobs_to_run))
    else:
        records = [_run_cell(item) for item in jobs_to_run]

    csv_path = export_human_annotation_sheet(records, output_dir / "human_annotation_sheet.csv")
    by_cell = aggregate_evaluation_summary(records, dataset_dir)
    summary = {
        "schema_version": "rfdesignbench.eval_harness_summary.v1",
        "protocol_ref": "benchmarks/protocol/formal_evaluation_v1.json",
        "dataset_dir": str(dataset_dir),
        "total_runs": len(records),
        "runs_per_cell": runs_per_cell,
        "conditions": list(conditions),
        "knowledge_arms": list(knowledge_arms),
        "perturbations": list(perturbations),
        "by_cell": by_cell,
        "human_annotation_csv": str(csv_path),
        "all_leakage_checks_passed": all(r["leakage_check_passed"] for r in records),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        "# 正式评测 Harness 报告 (2026-11-30)",
        "",
        f"- 数据集: `{dataset_dir}`",
        f"- 模型配置: `{model_spec.provider}:{model_spec.api_model_id}` (seed={model_spec.seed})",
        f"- 总运行轨迹数: `{len(records)}`（每格 `{runs_per_cell}` 次重复）",
        f"- 条件: `{list(conditions)}` | 知识臂: `{list(knowledge_arms)}` | 扰动: `{list(perturbations)}`",
        f"- 提示防泄露全部通过: `{summary['all_leakage_checks_passed']}`",
        f"- 盲审人工标注表: `{csv_path}`",
        "",
        "## 分组汇总 (by_cell)",
        "",
        "| Condition | Knowledge Arm | Perturbation | N | ParseOK | StatusMatch | Abstain | Eligible | UnsupFlag | Claims | MeanBudget |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in by_cell:
        sm = "-" if c["status_match_rate"] is None else f"{c['status_match_rate']:.3f}"
        md_lines.append(
            f"| `{c['condition']}` | `{c['knowledge_arm']}` | `{c['perturbation']}` | {c['n_runs']} | "
            f"{c['parse_ok_rate']:.3f} | {sm} | {c['abstention_rate']:.3f} | "
            f"{c['citation_eligible_rate']:.3f} | {c['unsupported_flag_rate']:.3f} | "
            f"{c['total_claims']} | {c['mean_budget_spent']:.2f} |"
        )
    (output_dir / "harness_smoke_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formal evaluation harness (offline smoke or live LLM).")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "benchmarks/fault_injection/l1_six_family_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/rf_agent/eval_harness_smoke_20261130")
    parser.add_argument("--provider", choices=("offline_deterministic", "openai", "deepseek", "gemini", "dsh"), default="offline_deterministic")
    parser.add_argument("--model", default="offline-policy-v1")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--knowledge-arms", nargs="+", default=["no_extra_knowledge"])
    parser.add_argument("--perturbations", nargs="+", default=["none"])
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--runs-per-cell", type=int, default=2)
    args = parser.parse_args()
    spec = ModelSpec(provider=args.provider, api_model_id=args.model, seed=42)
    summary = run_evaluation_suite(
        args.dataset_dir,
        args.output_dir,
        model_spec=spec,
        conditions=tuple(args.conditions),
        knowledge_arms=tuple(args.knowledge_arms),
        perturbations=tuple(args.perturbations),
        runs_per_cell=args.runs_per_cell,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        task_ids=tuple(args.task_ids) if args.task_ids else None,
        max_workers=args.workers,
        resume=args.resume,
        client_timeout_s=args.timeout_s,
    )
    print(json.dumps({"total_runs": summary["total_runs"], "all_leakage_checks_passed": summary["all_leakage_checks_passed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
