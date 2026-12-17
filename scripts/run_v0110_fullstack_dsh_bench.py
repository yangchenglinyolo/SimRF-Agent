"""Stock DSH Full-Stack 2.5D Multilayer/SIW & 3D Waveguide STEP Benchmark (v0.11.0):
Compares Arm A (Bare Raw JSON) vs Arm C (v0.11.0 rf_design_assist 2.5D/3D compiler)
across 2 models x 2 complex tasks (M1_siw_bpf_10g, M2_wr34_tee_25g) = 8 trials,
plus 1 retry of B3_dual_stub_bsf_3p5g__C__glm with generous 600s timeout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import _validate_layout, make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.fault_injection import assert_no_ground_truth_leakage
from rf_agent.modeling import (
    CompiledModel,
    Solid3DIR,
    compile_legacy_planar_layout,
    compile_solid_3d,
    export_compiled_to_edb,
    import_step_and_solve_hfss,
)
from scripts.direct_dsh_m4 import _run_dsh_turn
from scripts.run_v0101_dsh_e2e_bench import (
    BENCH_ROOT as V0101_BENCH_ROOT,
    BLIND_PATCH,
    SUB_DICT,
    SUB_SPEC,
    _model_tag,
    _parse_json_reply,
    run_single_trial as run_planar_trial,
)

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")

BENCH_ROOT = ROOT / "runs" / "rf_agent" / "bench_v0110_fullstack_dsh"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db_arr(z: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-12))


def _sample_trace(freqs: np.ndarray, chs: list[tuple[str, np.ndarray]], pts: list[float]) -> list[dict[str, float]]:
    rows = []
    for fi in pts:
        i = int(np.argmin(np.abs(freqs - fi)))
        row: dict[str, float] = {"f_ghz": round(float(freqs[i]), 3)}
        for k, arr in chs:
            row[k] = round(float(arr[i]), 2)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Strict HFSS Touchstone Gate Evaluators
# ---------------------------------------------------------------------------

def evaluate_m1_siw_bpf(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=2)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    s11 = _db_arr(S[:, 0, 0])
    s21 = _db_arr(S[:, 1, 0])

    m_pb = (freqs >= 9.80 - 1e-6) & (freqs <= 10.20 + 1e-6)
    m_lo = (freqs >= 7.00 - 1e-6) & (freqs <= 8.80 + 1e-6)
    m_hi = (freqs >= 11.20 - 1e-6) & (freqs <= 13.00 + 1e-6)
    i10 = int(np.argmin(np.abs(freqs - 10.0)))

    max_s11_pb = round(float(np.max(s11[m_pb])), 3)
    min_s21_pb = round(float(np.min(s21[m_pb])), 3)
    max_s21_lo = round(float(np.max(s21[m_lo])), 3)
    max_s21_hi = round(float(np.max(s21[m_hi])), 3)

    gates = {
        "max_s11_pb_le_neg14": max_s11_pb <= -14.0,
        "min_s21_pb_ge_neg2p5": min_s21_pb >= -2.5,
        "max_s21_lo_le_neg20": max_s21_lo <= -20.0,
        "max_s21_hi_le_neg20": max_s21_hi <= -20.0,
    }
    margins = {
        "s11_pb": round(-14.0 - max_s11_pb, 3),
        "s21_pb": round(min_s21_pb - (-2.5), 3),
        "sb_lo": round(-20.0 - max_s21_lo, 3),
        "sb_hi": round(-20.0 - max_s21_hi, 3),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": margins,
        "worst_margin": round(min(margins.values()), 3),
        "metrics": {
            "passband_ghz": [9.80, 10.20],
            "max_s11_pb_db": max_s11_pb,
            "min_s21_pb_db": min_s21_pb,
            "s21_10ghz_db": round(float(s21[i10]), 3),
            "max_s21_lo_7p0_8p8_db": max_s21_lo,
            "max_s21_hi_11p2_13p0_db": max_s21_hi,
        },
        "trace_samples": _sample_trace(freqs, [("S11", s11), ("S21", s21)], [7.0, 8.8, 9.5, 9.8, 10.0, 10.2, 10.6, 11.2, 13.0]),
    }


def evaluate_m2_wr34_tee(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=6)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    m = (freqs >= 24.50 - 1e-6) & (freqs <= 25.50 + 1e-6)
    s11_all = _db_arr(S[:, 0, 0])
    s11 = s11_all[m]
    s21 = _db_arr(S[:, 2, 0])[m]
    s31 = _db_arr(S[:, 4, 0])[m]
    imb = np.abs(s21 - s31)

    max_s11 = round(float(np.max(s11)), 3)
    min_s21 = round(float(np.min(s21)), 3)
    min_s31 = round(float(np.min(s31)), 3)
    max_imb = round(float(np.max(imb)), 4)

    gates = {
        "max_s11_le_neg20": max_s11 <= -20.0,
        "min_s21_ge_neg3p15": min_s21 >= -3.15,
        "min_s31_ge_neg3p15": min_s31 >= -3.15,
        "max_imb_le_0p05": max_imb <= 0.05,
    }
    margins = {
        "s11": round(-20.0 - max_s11, 3),
        "s21": round(min_s21 - (-3.15), 3),
        "s31": round(min_s31 - (-3.15), 3),
        "imb": round(0.05 - max_imb, 4),
    }
    i25 = int(np.argmin(np.abs(freqs - 25.0)))
    i_notch = int(np.argmin(np.abs(S[:, 0, 0])))
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": margins,
        "worst_margin": round(min(margins.values()), 3),
        "metrics": {
            "band_ghz": [24.50, 25.50],
            "max_s11_db": max_s11,
            "s11_25ghz_db": round(float(s11_all[i25]), 3),
            "min_s21_db": min_s21,
            "min_s31_db": min_s31,
            "max_imbalance_db": max_imb,
            "f_notch_ghz": round(float(freqs[i_notch]), 3),
            "s11_notch_db": round(float(s11_all[i_notch]), 3),
        },
        "trace_samples": _sample_trace(
            freqs,
            [("S11", s11_all), ("S21", _db_arr(S[:, 2, 0])), ("S31", _db_arr(S[:, 4, 0]))],
            [22.0, 24.0, 24.5, 25.0, 25.5, 26.5, 28.0],
        ),
    }


TASKS: dict[str, dict[str, Any]] = {
    "M1_siw_bpf_10g": {
        "title": "X-Band 10 GHz 3-Cavity Inductive-Post SIW Bandpass Filter",
        "kind": "siw_25d",
        "work_tag": "m1",
        "spec_text": (
            "Design a single-substrate 10.0 GHz 3-cavity inductive-post Substrate Integrated Waveguide (SIW) bandpass filter "
            "on RO4350B (er=3.66, tand=0.0037, h_mm=0.762, copper_thickness_mm=0.035), 0.1 mm manufacturing grid.\n"
            "Architecture: 50 ohm microstrip feeds (P1 left edge, P2 right edge) -> linear microstrip-to-SIW tapers -> "
            "SIW channel bounded by dual solid via_fences (role='siw_wall', pitch/drill <= 2.0 and pitch/lambda_g(12 GHz) <= 0.10, "
            "default pitch_mm <= 0.95, drill_mm=0.5) -> 4 inductive iris via pairs forming 3 coupled TE101 cavities.\n"
            "Target HFSS gates:\n"
            "  1) Passband 9.80–10.20 GHz: max |S11| <= -14.0 dB and min |S21| >= -2.5 dB\n"
            "  2) Lower stopband 7.00–8.80 GHz: max |S21| <= -20.0 dB\n"
            "  3) Upper stopband 11.20–13.00 GHz: max |S21| <= -20.0 dB"
        ),
    },
    "M2_wr34_tee_25g": {
        "title": "Ka-Band 25 GHz WR34 H-Plane CNC-Filleted Waveguide 3-Port Power Divider",
        "kind": "solid_3d",
        "work_tag": "m2",
        "spec_text": (
            "Design a Ka-band 25.0 GHz WR34 (a_mm=8.636, b_mm=4.318) 3-port H-plane waveguide equal-split power divider "
            "with CNC-milled interior corner fillets (fillet_edges_mm >= 0.2, recommended 0.35 mm).\n"
            "Port convention: P1 = Input waveport along X at x=0.0 (center [0, 0, 2.159], modes=2), "
            "P2 & P3 = symmetric Output waveports along +Y and -Y (modes=2, a_mm=8.636, b_mm=4.318, e_field_axis='Z').\n"
            "Matching topology: T-junction septum (or chamfer) plus inductive input iris.\n"
            "Target HFSS gates across 24.50–25.50 GHz:\n"
            "  1) max |S11| <= -20.0 dB\n"
            "  2) min |S21|, |S31| >= -3.15 dB\n"
            "  3) max ||S21| - |S31|| <= 0.05 dB"
        ),
    },
}


# ---------------------------------------------------------------------------
# Prompt Builders (Strict Zero-Leakage)
# ---------------------------------------------------------------------------

def build_arm_a_prompt(task_id: str) -> str:
    t = TASKS[task_id]
    if task_id == "M1_siw_bpf_10g":
        schema_block = (
            "```json\n"
            "{\n"
            '  "final_layout": {\n'
            '    "board_mm": [0.0, 0.0, W_mm, H_mm],\n'
            '    "grid_mm": 0.1,\n'
            '    "auto_fill_corners": true,\n'
            '    "substrate": {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035},\n'
            '    "polygons": [[[x0,y0], [x1,y0], ...]],\n'
            '    "ports": [{"name": "P1", "axis": "X", "x": 0.0, "y": yc, "width": 1.6, "impedance": 50.0, "type": "lumped"}],\n'
            '    "vias": [{"name": "Iris_In_Bot", "x": xk, "y": yk, "drill_mm": 0.6, "solid": true}],\n'
            '    "via_fences": [{"name": "SIW_Wall_Bot", "role": "siw_wall", "points": [[xa, yb], [xb, yb]], "pitch_mm": 0.95, "drill_mm": 0.5, "solid": true, "siw_max_freq_ghz": 12.0, "er": 3.66}]\n'
            "  },\n"
            '  "summary": "engineering summary (mark analytical predictions as unverified by HFSS)"\n'
            "}\n"
            "```"
        )
    else:
        schema_block = (
            "```json\n"
            "{\n"
            '  "final_layout": {\n'
            '    "name": "wr34_hplane_tee",\n'
            '    "material": "vacuum",\n'
            '    "er": 1.0,\n'
            '    "fillet_edges_mm": 0.35,\n'
            '    "ops": [\n'
            '      {"name": "InputArm", "op": "union", "shape": "box", "origin_mm": [0.0, -4.318, 0.0], "size_mm": [22.636, 8.636, 4.318]},\n'
            '      {"name": "OutputArms", "op": "union", "shape": "box", "origin_mm": [14.0, -16.318, 0.0], "size_mm": [8.636, 32.636, 4.318]},\n'
            '      {"name": "MatchSeptum", "op": "subtract", "shape": "box", "origin_mm": [x_s, -0.6, 0.0], "size_mm": [d_sep, 1.2, 4.318]}\n'
            "    ],\n"
            '    "ports": [\n'
            '      {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, 2.159], "a_mm": 8.636, "b_mm": 4.318, "e_field_axis": "Z", "modes": 2},\n'
            '      {"name": "P2", "axis": "Y", "coord_mm": 16.318, "center_mm": [18.318, 16.318, 2.159], "a_mm": 8.636, "b_mm": 4.318, "e_field_axis": "Z", "modes": 2},\n'
            '      {"name": "P3", "axis": "Y", "coord_mm": -16.318, "center_mm": [18.318, -16.318, 2.159], "a_mm": 8.636, "b_mm": 4.318, "e_field_axis": "Z", "modes": 2}\n'
            "    ]\n"
            "  },\n"
            '  "summary": "engineering summary (mark analytical predictions as unverified by HFSS)"\n'
            "}\n"
            "```"
        )
    p = (
        f"You are operating in Bare Baseline mode (no external RF synthesis or geometry tools are available).\n"
        f"Task: {t['title']}\n{t['spec_text']}\n\n"
        f"Output ONLY one strict JSON object matching the exact schema below:\n{schema_block}\n"
        "The host will independently validate geometry/B-Rep and run HFSS 2026.1."
    )
    assert_no_ground_truth_leakage({"prompt": p})
    return p


def build_arm_c_prompt(task_id: str, output_dir: Path) -> str:
    t = TASKS[task_id]
    out_posix = output_dir.as_posix()
    if task_id == "M1_siw_bpf_10g":
        tmpl_hint = (
            f"Call `rf_design_assist(action='compile_topology')` with `template='siw_bpf'` "
            f"(`L_cav_mm, L_mid_mm, y_io_mm, y_mid_mm, w_taper_end_mm, n_cavities=3, wall_pitch_mm=0.95`), "
            f"`substrate`={json.dumps(SUB_DICT)}, `render_3d: true`, `output_dir: '{out_posix}'`."
        )
    else:
        tmpl_hint = (
            f"Call `rf_design_assist(action='compile_topology')` with `template='wr34_hplane_tee'` "
            f"(`d_sep_mm, x_iris_mm, p_iris_mm, fillet_mm=0.35`) OR raw `Solid3DIR` (`ops, ports, fillet_edges_mm`), "
            f"`output_dir: '{out_posix}'`."
        )
    p = (
        f"You are operating in v0.11.0 Full-Stack RF-Agent Toolchain mode with `rf_design_assist`.\n"
        f"Task: {t['title']}\n{t['spec_text']}\n\n"
        "Recommended closed-loop workflow (using `rf_design_assist` ONLY; shell/file tools are disabled):\n"
        "1. Optionally call `rf_design_assist(action='compile_topology', payload={'describe_schema': true})` or `action='microstrip'` to check parameters and 50 ohm feed sizing.\n"
        f"2. {tmpl_hint}\n"
        "3. Verify `passed == true` in the tool response (clean SIW via leakage / OCCT watertight manifold B-Rep).\n"
        '4. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}\n'
        "The host will independently verify geometry and run HFSS 2026.1."
    )
    assert_no_ground_truth_leakage({"prompt": p})
    return p


# ---------------------------------------------------------------------------
# Extraction & Independent Validators
# ---------------------------------------------------------------------------

def _extract_fullstack_from_round(
    parsed_reply: dict[str, Any] | None,
    events_path: Path,
    turn_start_line: int,
    prefer_compiled: bool,
) -> dict[str, Any] | None:
    if prefer_compiled and isinstance(parsed_reply, dict):
        cp = parsed_reply.get("compiled_layout_path")
        if isinstance(cp, str) and Path(cp).is_file():
            try:
                return json.loads(Path(cp).read_text(encoding="utf-8"))
            except Exception:
                pass

    last_passed: dict[str, Any] | None = None
    last_any: dict[str, Any] | None = None
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines()[turn_start_line:]:
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("type") == "tool_result" and ev.get("status") == "completed":
                try:
                    obj = json.loads(ev.get("result") or "{}")
                except Exception:
                    continue
                if obj.get("truncated") and isinstance(obj.get("detail_path"), str) and Path(obj["detail_path"]).is_file():
                    try:
                        obj = json.loads(Path(obj["detail_path"]).read_text(encoding="utf-8"))
                    except Exception:
                        pass
                cand: dict[str, Any] | None = None
                if isinstance(obj.get("legacy_layout"), dict):
                    cand = obj["legacy_layout"]
                elif isinstance(obj.get("compiled_layout_path"), str) and Path(obj["compiled_layout_path"]).is_file():
                    try:
                        cand = json.loads(Path(obj["compiled_layout_path"]).read_text(encoding="utf-8"))
                    except Exception:
                        cand = None
                if cand is not None:
                    last_any = cand
                    if obj.get("passed") is True:
                        last_passed = cand

    if prefer_compiled:
        if last_passed is not None:
            return last_passed
        if last_any is not None:
            return last_any

    if isinstance(parsed_reply, dict):
        fl = parsed_reply.get("final_layout")
        if isinstance(fl, dict):
            return fl
        if any(k in parsed_reply for k in ("ops", "polygons", "traces", "via_fences")):
            return parsed_reply
    return last_any


def _validate_m1_siw(layout: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    norm = dict(layout)
    if "substrate" not in norm or not isinstance(norm["substrate"], dict):
        norm["substrate"] = dict(SUB_DICT)
    issues: list[str] = []
    if not (norm.get("via_fences") or []):
        issues.append("missing_siw_via_fences")
    if len(norm.get("vias") or []) < 4:
        issues.append("missing_inductive_iris_vias (need >= 4 vias)")
    try:
        pf = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": norm})
        if not pf.get("passed"):
            issues.extend([str(x) for x in (pf.get("issues") or ["preflight_failed"])])
    except Exception as exc:
        issues.append(f"preflight_error: {exc}")
    try:
        vinfo = _validate_layout(norm)
        fences = vinfo.get("fence_audits") or []
        if not fences:
            issues.append("no_siw_fence_audits")
        for fa in fences:
            if fa.get("role") == "siw_wall" and not fa.get("siw_leakage_ok"):
                issues.append(f"siw_leakage_violation:{fa.get('name')} p/d={fa.get('pitch_to_diameter')} p/lg={fa.get('pitch_to_lambda_g')}")
    except Exception as exc:
        issues.append(f"siw_layout_validation_error: {exc}")
    return len(issues) == 0, issues, norm


def _validate_m2_wr34(
    payload: dict[str, Any], step_out: Path
) -> tuple[bool, list[str], CompiledModel | None]:
    raw_ir = dict(payload.get("solid_3d_ir") or payload)
    issues: list[str] = []
    try:
        ir = Solid3DIR.model_validate(raw_ir)
    except Exception as exc:
        return False, [f"Solid3DIR_schema_error: {exc}"], None

    if float(ir.fillet_edges_mm) < 0.2 - 1e-6:
        issues.append(f"fillet_edges_mm={ir.fillet_edges_mm} < 0.2 mm CNC fillet requirement")
    if len(ir.ports) != 3:
        issues.append(f"expected 3 waveports (P1,P2,P3), got {len(ir.ports)}")
    for idx, p in enumerate(ir.ports):
        a_p = float(p.get("a_mm", 0.0))
        b_p = float(p.get("b_mm", 0.0))
        if abs(a_p - 8.636) > 0.05 or abs(b_p - 4.318) > 0.05:
            issues.append(f"port {p.get('name', idx)} dimensions {a_p}x{b_p} != WR34 8.636x4.318 mm")
        if int(p.get("modes", 1)) < 2:
            issues.append(f"port {p.get('name', idx)} needs modes >= 2 for higher-order mode audit")
    if issues:
        return False, issues, None

    try:
        compiled = compile_solid_3d(ir, step_out)
        if not compiled.brep_audit.get("is_manifold"):
            issues.append("OCCT solid is non-manifold")
        return len(issues) == 0, issues, compiled
    except Exception as exc:
        return False, [f"OCCT_compile_error: {exc}"], None


# ---------------------------------------------------------------------------
# Closed-Loop Runner
# ---------------------------------------------------------------------------

def run_fullstack_trial(
    *,
    model: str,
    arm: str,
    task_id: str,
    max_rounds: int = 4,
) -> dict[str, Any]:
    task = TASKS[task_id]
    m_tag = _model_tag(model)
    trial_id = f"{task_id}__{arm}__{m_tag}"
    trial_dir = BENCH_ROOT / "trials" / trial_id
    if trial_dir.exists():
        shutil.rmtree(trial_dir, ignore_errors=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    events_path = trial_dir / "events.jsonl"
    meta: dict[str, Any] = {"trial_id": trial_id, "model": model, "arm": arm, "task_id": task_id}

    is_arm_c = arm == "C"
    extra_env = {"RF_BLIND_ALLOWED_TOOLS": "rf_design_assist"} if is_arm_c else {"RF_BLIND_ALLOWED_TOOLS": "__none__"}

    dsh_sid: str | None = None
    geom_defect_blocks = 0
    hfss_solves = 0
    first_try_valid_geom: bool | None = None
    passed = False
    rounds_log: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_round_dir: Path | None = None
    total_tool_calls = 0

    next_prompt = build_arm_c_prompt(task_id, trial_dir / "dsh_render_r1") if is_arm_c else build_arm_a_prompt(task_id)

    for rnd in range(1, max_rounds + 1):
        lines_before = len(events_path.read_text(encoding="utf-8").splitlines()) if events_path.is_file() else 0
        rnd_dir = trial_dir / f"dsh_render_r{rnd}"
        if rnd > 1:
            if dsh_sid is None:
                base_p = build_arm_c_prompt(task_id, rnd_dir) if is_arm_c else build_arm_a_prompt(task_id)
                parts = [base_p]
                if best_eval is not None:
                    parts.append(
                        f"Prior best HFSS evaluation: worst_margin={best_eval['worst_margin']}, "
                        f"metrics={json.dumps(best_eval['metrics'])}"
                    )
                parts.append(f"Current Round {rnd} update:\n{next_prompt}")
                next_prompt = "\n\n".join(parts)
            if is_arm_c:
                next_prompt = next_prompt.replace("<ROUND_DIR>", rnd_dir.as_posix())

        res = _run_dsh_turn(
            session_dir=trial_dir,
            meta=meta,
            turn_num=rnd,
            model=model,
            prompt=next_prompt,
            permission_mode="workspace-write",
            work_dir=str(trial_dir),
            write_scope=f"fs_{arm.lower()}",
            solve_budget=0,
            dsh_session_id=dsh_sid,
            timeout_s=600,
            idle_timeout_s=480,
            extra_patches=[BLIND_PATCH],
            extra_env=extra_env,
            add_dirs=[BENCH_ROOT],
            include_rf_patches=True,
        )
        reason_obj = res.get("reason")
        turn_failed = (res.get("returncode") != 0) or (
            isinstance(reason_obj, dict) and reason_obj.get("kind") in ("error", "idle_timeout")
        )
        dsh_sid = None if turn_failed else (res.get("dsh_session_id") or dsh_sid)
        tcalls = [tc.get("tool") for tc in (res.get("tool_calls") or [])]
        total_tool_calls += len(tcalls)
        parsed = _parse_json_reply(res.get("final_text", ""))
        cand = _extract_fullstack_from_round(parsed, events_path, lines_before, prefer_compiled=is_arm_c)

        r_rec: dict[str, Any] = {
            "round": rnd,
            "dsh_rc": res.get("returncode"),
            "dsh_reason": reason_obj,
            "dsh_session_reset": bool(turn_failed),
            "tool_calls": tcalls,
            "layout_extracted": cand is not None,
        }
        if cand is None:
            geom_defect_blocks += 1
            if first_try_valid_geom is None:
                first_try_valid_geom = False
            r_rec["status"] = "NO_LAYOUT_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                next_prompt = (
                    f"Round {rnd} did not return a valid compiled layout/Solid3DIR JSON. "
                    + (
                        "Call `rf_design_assist(action='compile_topology')` (`output_dir: '<ROUND_DIR>'`) and verify `passed == true`, then reply STRICT JSON."
                        if is_arm_c
                        else "Reply ONLY one valid JSON object matching the schema with `final_layout`."
                    )
                )
            continue

        # Validate + Solve according to task kind
        if task["kind"] == "siw_25d":
            valid_geom, issues, norm_layout = _validate_m1_siw(cand)
            compiled_3d = None
        else:
            step_path = rnd_dir / f"{trial_id}_r{rnd}.step"
            valid_geom, issues, compiled_3d = _validate_m2_wr34(cand, step_path)
            norm_layout = cand

        r_rec["preflight_passed"] = valid_geom
        r_rec["preflight_issues"] = issues
        if first_try_valid_geom is None:
            first_try_valid_geom = valid_geom

        if not valid_geom:
            geom_defect_blocks += 1
            r_rec["status"] = "GEOM_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                iss_txt = "\n".join(f"- {x}" for x in issues[:8])
                next_prompt = (
                    f"Round {rnd} failed independent geometry/DFM/B-Rep verification (HFSS skipped):\n{iss_txt}\n\n"
                    + (
                        "Fix parameters and re-run `compile_topology` (`output_dir: '<ROUND_DIR>'`) until `passed == true`, then reply strict JSON."
                        if is_arm_c
                        else "Repair the JSON geometry/ports/fillets/fences and reply ONLY updated strict JSON."
                    )
                )
            continue

        case_id = f"{trial_id}_r{rnd}"
        try:
            if task["kind"] == "siw_25d":
                work_root = Path(rf"C:\hfss_v4_work\v0110_fs\{task['work_tag']}_{arm}_{m_tag}_r{rnd}")
                work_root.mkdir(parents=True, exist_ok=True)
                case_dir = build_and_solve_parametric_v4(
                    layout_fn=None,
                    params={},
                    var_meta={},
                    meta={
                        "case_id": case_id,
                        "family_id": "v0110_siw_bpf",
                        "topology": "siw_bpf",
                        "n_ports": 2,
                        "center_ghz": 10.0,
                        "start_ghz": 7.0,
                        "stop_ghz": 13.0,
                        "points": 61,
                        "airbox_margin_xy_mm": 18.0,
                        "airbox_margin_z_mm": 18.0,
                    },
                    substrate=SUB_SPEC,
                    grid_mm=None,
                    max_delta_s=0.02,
                    max_passes=16,
                    sweep_type="Interpolating",
                    custom_3d_builder=make_unified_builder(norm_layout),
                    archive_root=trial_dir,
                    work_root=work_root,
                    force_resolve=True,
                )
                hfss_solves += 1
                aedt_path = case_dir / f"{case_id}.aedt"
                ts_path = case_dir / "native.s2p"
                ev = evaluate_m1_siw_bpf(ts_path)
                r_rec["status"] = "SOLVED"
                r_rec["aedt"] = str(aedt_path)
                r_rec["aedt_sha256"] = _sha256(aedt_path)
                r_rec["touchstone"] = str(ts_path)
                r_rec["touchstone_sha256"] = _sha256(ts_path)
                r_rec["eval"] = ev
                if best_eval is None or float(ev["worst_margin"]) > float(best_eval["worst_margin"]):
                    best_eval = ev
                    best_round_dir = case_dir
                if ev["passed"]:
                    edb_res = export_compiled_to_edb(
                        compile_legacy_planar_layout(norm_layout),
                        case_dir / f"{case_id}.aedb",
                        edb_version="2026.1",
                    )
                    a3 = audit_and_render_aedt_3d(
                        aedt_path,
                        case_dir / "audit3d",
                        device_id=case_id,
                        work_root=work_root,
                        layout_args={**norm_layout, "substrate": SUB_DICT},
                    )
                    r_rec["edb_vias_created"] = edb_res.get("vias_created")
                    r_rec["audit3d_checks_passed"] = a3.get("checks_passed")
                    r_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
                    passed = True
                    rounds_log.append(r_rec)
                    break
                rounds_log.append(r_rec)
            else:
                assert compiled_3d is not None
                arch_dir = trial_dir / case_id
                solve_res = import_step_and_solve_hfss(
                    compiled_3d,
                    arch_dir,
                    freq_ghz=25.0,
                    sweep_ghz=(22.0, 28.0, 61),
                    aedt_version="2026.1",
                    max_delta_s=0.015,
                    max_passes=14,
                    mesh_max_length_mm=0.85,
                    audit_3d=False,
                )
                hfss_solves += 1
                aedt_path = Path(solve_res["aedt"])
                ts_path = Path(solve_res["touchstone"])
                ev = evaluate_m2_wr34_tee(ts_path)
                wp_ok = bool((solve_res.get("waveport_mode_audit") or {}).get("passed"))
                vol_ok = float(solve_res.get("volume_rel_err", 1.0)) < 1e-3
                r_rec["status"] = "SOLVED"
                r_rec["aedt"] = str(aedt_path)
                r_rec["aedt_sha256"] = solve_res["aedt_sha256"]
                r_rec["touchstone"] = str(ts_path)
                r_rec["touchstone_sha256"] = solve_res["touchstone_sha256"]
                r_rec["step"] = solve_res["step"]
                r_rec["volume_rel_err"] = solve_res["volume_rel_err"]
                r_rec["waveport_mode_audit_passed"] = wp_ok
                r_rec["eval"] = ev
                if best_eval is None or float(ev["worst_margin"]) > float(best_eval["worst_margin"]):
                    best_eval = ev
                    best_round_dir = arch_dir
                if ev["passed"] and wp_ok and vol_ok:
                    tmp_a3 = Path(rf"C:\hfss_v4_work\v0110_fs\a3_{arm}_{m_tag}_r{rnd}")
                    tmp_a3.mkdir(parents=True, exist_ok=True)
                    a3 = audit_and_render_aedt_3d(
                        aedt_path,
                        arch_dir / "audit3d",
                        device_id=case_id,
                        is_waveguide=True,
                        work_root=tmp_a3,
                    )
                    r_rec["audit3d_checks_passed"] = a3.get("checks_passed")
                    r_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
                    passed = True
                    rounds_log.append(r_rec)
                    break
                rounds_log.append(r_rec)

            if rnd < max_rounds:
                gates_txt = json.dumps({"metrics": ev["metrics"], "margins": ev["margins"], "passed": ev["passed"]}, indent=2)
                samples_txt = json.dumps(ev["trace_samples"])
                if is_arm_c:
                    next_prompt = (
                        f"HFSS 2026.1 Round {rnd} solved (`{ts_path.as_posix()}`), NOT all target gates passed (worst_margin={ev['worst_margin']}):\n"
                        f"{gates_txt}\nTrace samples (GHz, dB): {samples_txt}\n\n"
                        "Adjust cavity/iris/septum/taper dimensions cleanly via `compile_topology` (`output_dir: '<ROUND_DIR>'`, ensuring `passed == true`) "
                        "and reply STRICT JSON."
                    )
                else:
                    next_prompt = (
                        f"HFSS 2026.1 Round {rnd} solved, NOT all target gates passed (worst_margin={ev['worst_margin']}):\n"
                        f"{gates_txt}\nTrace samples (GHz, dB): {samples_txt}\n\n"
                        "Update geometry dimensions in `final_layout` JSON and reply strict JSON."
                    )
        except Exception as exc:
            r_rec["status"] = "HFSS_ERROR"
            r_rec["hfss_error"] = repr(exc)
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                next_prompt = f"Round {rnd} HFSS build/solve failed: {exc}. Fix geometry cleanly and reply strict JSON."

    return {
        "trial_id": trial_id,
        "model": model,
        "arm": arm,
        "task_id": task_id,
        "passed": passed,
        "first_try_valid_geom": bool(first_try_valid_geom),
        "geom_defect_blocks": geom_defect_blocks,
        "hfss_solves": hfss_solves,
        "rounds_used": len(rounds_log),
        "total_tool_calls": total_tool_calls,
        "best_worst_margin": best_eval["worst_margin"] if best_eval else None,
        "best_metrics": best_eval["metrics"] if best_eval else None,
        "best_archive_dir": str(best_round_dir) if best_round_dir else None,
        "rounds": rounds_log,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    trials = list(summary.get("trials") or [])
    lines = [
        "# v0.11.0 Stock DSH Full-Stack 2.5D SIW & 3D Waveguide Benchmark",
        "",
        f"- Models: `{', '.join(summary.get('models') or [])}`",
        f"- Updated: `{summary.get('updated_at')}`",
        "",
        "| Trial ID | Model | Arm | Task | PASS | 1st-Try Valid Geom | Geom Blocks | HFSS Solves | Worst Margin | Key Metrics |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for t in trials:
        m = json.dumps(t.get("best_metrics") or {}, ensure_ascii=False)
        if len(m) > 95:
            m = m[:92] + "..."
        lines.append(
            f"| `{t['trial_id']}` | `{t['model']}` | **{t['arm']}** | `{t['task_id']}` | "
            f"{'PASS' if t['passed'] else 'FAIL'} | {'Yes' if t['first_try_valid_geom'] else 'No'} | "
            f"{t['geom_defect_blocks']} | {t['hfss_solves']} | {t['best_worst_margin']} | `{m}` |"
        )
    lines.append("")
    lines.append("## Aggregate Summary by Arm")
    lines.append("")
    lines.append("| Arm | Completed | Passed | Pass Rate | 1st-Try Valid Geom | Geom Blocks | HFSS Solves |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "C"):
        sub = [t for t in trials if t["arm"] == arm]
        if not sub:
            continue
        n = len(sub)
        np_ = sum(1 for t in sub if t["passed"])
        nf_ = sum(1 for t in sub if t["first_try_valid_geom"])
        lines.append(
            f"| **{arm}** | {n} | {np_} | {np_/n*100:.1f}% | {nf_/n*100:.1f}% | "
            f"{sum(int(t['geom_defect_blocks']) for t in sub)} | {sum(int(t['hfss_solves']) for t in sub)} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_dry_run() -> dict[str, Any]:
    dry_dir = BENCH_ROOT / "_dry_run"
    if dry_dir.exists():
        shutil.rmtree(dry_dir, ignore_errors=True)
    dry_dir.mkdir(parents=True, exist_ok=True)

    prompts_ok = {
        tid: {"arm_a": len(build_arm_a_prompt(tid)), "arm_c": len(build_arm_c_prompt(tid, dry_dir / tid))}
        for tid in TASKS
    }

    siw_comp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.7,
                "L_mid_mm": 10.4,
                "y_io_mm": 3.1,
                "y_mid_mm": 2.1,
                "w_taper_end_mm": 3.8,
                "n_cavities": 3,
                "substrate": SUB_DICT,
                "output_dir": str(dry_dir / "siw"),
            },
        },
    )
    siw_lay = siw_comp.get("legacy_layout") or json.loads(
        Path(siw_comp["compiled_layout_path"]).read_text(encoding="utf-8")
    )
    ok_siw, iss_siw, _ = _validate_m1_siw(siw_lay)
    assert ok_siw and not iss_siw, iss_siw

    bad_siw = dict(siw_lay)
    bad_siw.pop("via_fences", None)
    ok_bad_siw, iss_bad_siw, _ = _validate_m1_siw(bad_siw)
    assert (not ok_bad_siw) and iss_bad_siw

    tee_comp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wr34_hplane_tee",
                "d_sep_mm": 4.2,
                "x_iris_mm": 8.0,
                "p_iris_mm": 1.2,
                "fillet_mm": 0.35,
                "output_dir": str(dry_dir / "tee"),
            },
        },
    )
    tee_payload = json.loads(Path(tee_comp["compiled_layout_path"]).read_text(encoding="utf-8"))
    ok_tee, iss_tee, comp_3d = _validate_m2_wr34(tee_payload, dry_dir / "tee" / "val.step")
    assert ok_tee and not iss_tee and comp_3d is not None, iss_tee

    bad_tee = json.loads(json.dumps(tee_payload["solid_3d_ir"]))
    bad_tee["fillet_edges_mm"] = 0.0
    ok_bad_tee, _, _ = _validate_m2_wr34(bad_tee, dry_dir / "tee" / "bad.step")
    assert not ok_bad_tee

    gates_smoke: dict[str, Any] = {}
    siw_s2p = ROOT / "runs" / "rf_agent" / "modeling_v010_closed_loop" / "siw_bpf_10g_closed_loop" / "siw_bpf_r11" / "native.s2p"
    if siw_s2p.is_file():
        gates_smoke["M1_on_r11"] = evaluate_m1_siw_bpf(siw_s2p)
    wg_s6p = ROOT / "runs" / "rf_agent" / "modeling_v010_closed_loop" / "wr34_hplane_tee_closed_loop" / "r4" / "native.s6p"
    if wg_s6p.is_file():
        gates_smoke["M2_on_r4"] = evaluate_m2_wr34_tee(wg_s6p)

    out = {"prompts": prompts_ok, "siw_val": ok_siw, "tee_val": ok_tee, "negatives_blocked": True, "gates_smoke": gates_smoke}
    print("FULLSTACK_DRY_RUN_OK:", json.dumps(out, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-rounds", type=int, default=4)
    args = ap.parse_args()

    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        run_dry_run()
        return 0

    models = ["auto/deepseek-v4.1-flash", "auto/glm-5.3-flash"]
    summary_path = BENCH_ROOT / "summary.json"
    table_path = BENCH_ROOT / "summary_table.md"
    existing: dict[str, Any] = {}
    if summary_path.is_file() and not args.force:
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    done_by_id: dict[str, dict[str, Any]] = {
        t["trial_id"]: t for t in (existing.get("trials") or []) if not args.force
    }

    for model in models:
        m_tag = _model_tag(model)
        for task_id in TASKS:
            for arm in ("A", "C"):
                tid = f"{task_id}__{arm}__{m_tag}"
                if tid in done_by_id:
                    rec = done_by_id[tid]
                else:
                    rec = run_fullstack_trial(model=model, arm=arm, task_id=task_id, max_rounds=args.max_rounds)
                    done_by_id[tid] = rec
                summary = {
                    "version": "v0.11.0",
                    "models": models,
                    "max_rounds": args.max_rounds,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "trials": list(done_by_id.values()),
                }
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                table_path.write_text(_render_markdown(summary), encoding="utf-8")
                print(
                    f"FULLSTACK_TRIAL {tid}: passed={rec['passed']} 1st_geom={rec['first_try_valid_geom']} "
                    f"blocks={rec['geom_defect_blocks']} solves={rec['hfss_solves']} margin={rec['best_worst_margin']}"
                )

    # Retry B3_dual_stub_bsf_3p5g__C__glm with generous 600s timeout
    retry_path = BENCH_ROOT / "b3_glm_retry.json"
    if not retry_path.is_file() or args.force:
        b3_rec = run_planar_trial(
            model="auto/glm-5.3-flash",
            arm="C",
            task_id="B3_dual_stub_bsf_3p5g",
            max_rounds=args.max_rounds,
            bench_root=BENCH_ROOT / "_b3_glm_retry",
        )
        retry_path.write_text(json.dumps(b3_rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"B3_GLM_RETRY: passed={b3_rec['passed']} solves={b3_rec['hfss_solves']} margin={b3_rec['best_worst_margin']}"
        )

    print("FULLSTACK_BENCHMARK_COMPLETE:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
