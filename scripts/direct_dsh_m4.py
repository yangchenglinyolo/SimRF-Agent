"""Streaming Director for Stock DSH across all 7 M4 non-array devices and 3 frontier models.

Directs Stock DSH (C:\\dsh) in headless JSON mode with runtime model pinning
(`auto/deepseek-v4.1-flash`, `auto/gpt-6.2-sol`, `auto/glm-5.3-flash`), streams
every prompt, thinking block, tool call, tool result, HFSS queue wait, and
independent Python verification into `runs/rf_sessions/<session>/events.jsonl`
for live display in the RF-Agent Workbench Web UI (`http://127.0.0.1:8765/#dsh`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import jobs, m1_m4_tools
from rf_agent.evidence_reliability import sha256_file
from rf_agent.session import dsh_runtime

DSH_ROOT = Path(os.environ.get("DSH_ROOT", r"C:\dsh"))
DEFAULT_MODELS = (
    "auto/deepseek-v4.1-flash",
    "auto/gpt-6.2-sol",
    "auto/glm-5.3-flash",
)
SESSIONS_ROOT = ROOT / "runs" / "rf_sessions"
COMPARE_FILE = SESSIONS_ROOT / "dsh_m4_model_compare.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _node_bin() -> str:
    try:
        return str(dsh_runtime()["node"])
    except Exception:
        found = shutil.which("node")
        if found:
            return found
        raise FileNotFoundError("Node.js binary not found")


def _dsh_env(
    *,
    write_scope: str,
    solve_budget: int,
    work_dir: str,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    desktop_home = Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness"
    env = os.environ.copy()
    for k in ("RF_TOOL_ARCHIVE_SCOPE", "RF_TOOL_ARCHIVE_SHA256", "RF_BLIND_SANDBOX"):
        env.pop(k, None)
    env.update(
        DSH_HOME=str(desktop_home),
        DSH_TELEMETRY_DISABLED="1",
        TSX_TSCONFIG_PATH=str(DSH_ROOT / "tsconfig.json"),
        RF_BACKEND_PYTHON=sys.executable,
        RF_SOLVER_WORK_DIR=work_dir,
        RF_TOOL_WRITE_SCOPE=write_scope,
        RF_TOOL_SOLVE_BUDGET=str(solve_budget),
        PYTHONIOENCODING="utf-8",
    )
    if extra_env:
        env.update(extra_env)
    return env


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def _write_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    meta["updated_at"] = _now()
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)


def _run_dsh_turn(
    *,
    session_dir: Path,
    meta: dict[str, Any],
    turn_num: int,
    model: str,
    prompt: str,
    permission_mode: str,
    work_dir: str,
    write_scope: str,
    solve_budget: int,
    dsh_session_id: str | None = None,
    timeout_s: int = 240,
    extra_patches: list[Path] | None = None,
    extra_env: dict[str, str] | None = None,
    add_dirs: list[Path] | None = None,
    reasoning_effort: str | None = None,
    include_rf_patches: bool = True,
    cwd: Path | None = None,
    stream_path_override: Path | None = None,
    idle_timeout_s: float | None = None,
) -> dict[str, Any]:
    events_path = session_dir / "events.jsonl"
    stream_path = session_dir / "stream.jsonl"
    if stream_path_override is not None:
        stream_path = Path(stream_path_override)
    stream_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path = session_dir / "stderr.log"
    meta_path = session_dir / "meta.json"

    _append_jsonl(
        events_path,
        {
            "type": "director_prompt",
            "turn": turn_num,
            "model": model,
            "timestamp": _now(),
            "prompt": prompt,
        },
    )

    desktop_home = Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness"
    cordis_patch = desktop_home / "profiles" / "desktop" / "cordis.patch.yml"
    dsh_integ = ROOT / "rf_agent" / "integrations" / "dsh"

    patch_yaml = (
        "- id: agent-default-model\n"
        '  name: "@deepseek-ai/dsh-agent-default-model"\n'
        "  config:\n"
        "    provider: " + os.environ.get("DSH_MODEL_PROVIDER", "openai") + "\n"
        f"    model: {model}\n"
    )
    if reasoning_effort:
        patch_yaml += f"    reasoningEffort: {reasoning_effort}\n"
    with NamedTemporaryFile("w", suffix=".patch.yml", encoding="utf-8", delete=False) as tf:
        tf.write(patch_yaml)
        model_patch_path = Path(tf.name)

    try:
        cmd = [
            _node_bin(),
            "--import",
            (DSH_ROOT / "node_modules/tsx/dist/esm/index.mjs").as_uri(),
            str(DSH_ROOT / "apps/cli/src/bin.ts"),
            "headless",
            "--patch",
            str(cordis_patch),
            "--patch",
            str(model_patch_path),
            "--patch",
            str(dsh_integ / "rf-headless-credentials.patch.yml"),
        ]
        if include_rf_patches:
            cmd.extend([
                "--patch",
                str(dsh_integ / "rf-agent.patch.yml"),
                "--patch",
                str(dsh_integ / "rf-interaction.patch.yml"),
            ])
        for ep in (extra_patches or []):
            cmd.extend(["--patch", str(ep)])
        cmd.extend([
            "--json",
            "--permission-mode",
            permission_mode,
            "--approval-policy",
            "never",
        ])
        if permission_mode == "workspace-write":
            dir_list = add_dirs if add_dirs is not None else [
                ROOT / "runs" / "rf_jobs",
                ROOT / "runs" / "rf_agent",
                ROOT / "runs" / "rf_model_audits",
                ROOT / "hub" / "rag",
                Path(work_dir),
            ]
            for d in dir_list:
                Path(d).mkdir(parents=True, exist_ok=True)
                cmd.extend(["--add-dir", str(Path(d).resolve())])
        if dsh_session_id:
            cmd.extend(["--session-id", dsh_session_id])
        cmd.append(prompt)

        env_work = os.environ.get("RF_SOLVER_WORK_DIR", "").strip()
        dsh_cwd = Path(env_work) if env_work else ROOT
        if not dsh_cwd.is_dir():
            dsh_cwd = ROOT
        if cwd is not None:
            dsh_cwd = Path(cwd)
        env = _dsh_env(write_scope=write_scope, solve_budget=solve_budget, work_dir=work_dir, extra_env=extra_env)
        proc = subprocess.Popen(
            cmd,
            cwd=dsh_cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        captured_session_id = dsh_session_id
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        final_text = ""
        turn_reason = None
        idle_timed_out = False
        t0 = time.monotonic()
        last_activity = [t0]
        stop_idle_watch = threading.Event()
        watchdog = threading.Timer(float(timeout_s), proc.terminate)
        watchdog.daemon = True
        watchdog.start()
        if idle_timeout_s is not None and float(idle_timeout_s) > 0:
            idle_limit = float(idle_timeout_s)

            def _watch_idle() -> None:
                while not stop_idle_watch.wait(min(1.0, max(0.05, idle_limit / 4.0))):
                    if proc.poll() is not None:
                        return
                    if time.monotonic() - last_activity[0] >= idle_limit:
                        nonlocal idle_timed_out
                        idle_timed_out = True
                        proc.terminate()
                        return

            idle_thread = threading.Thread(target=_watch_idle, daemon=True)
            idle_thread.start()
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                last_activity[0] = time.monotonic()
                line = raw_line.strip()
                if not line:
                    continue
                with stream_path.open("a", encoding="utf-8") as sf:
                    sf.write(line + "\n")
                    sf.flush()
                try:
                    ev = json.loads(line)
                except ValueError:
                    _append_jsonl(events_path, {"type": "raw", "turn": turn_num, "text": line})
                    continue

                ev_with_turn = dict(ev, turn=turn_num)
                _append_jsonl(events_path, ev_with_turn)

                etype = ev.get("type")
                if etype == "session" and ev.get("sessionId"):
                    captured_session_id = ev["sessionId"]
                elif etype == "tool_call":
                    tool_calls.append(ev)
                elif etype == "tool_result":
                    tool_results.append(ev)
                elif etype == "error" and turn_reason is None:
                    turn_reason = {"kind": "error", "error": ev.get("error") or ev}
                elif etype == "final":
                    final_text = str(ev.get("text") or "")
                    turn_reason = ev.get("reason")
                    break
                elif etype == "text":
                    final_text += str(ev.get("text") or "")

                if time.monotonic() - t0 > timeout_s:
                    proc.terminate()
                    break

            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=5)
        finally:
            stop_idle_watch.set()
            watchdog.cancel()
        if idle_timed_out and turn_reason is None:
            turn_reason = {"kind": "idle_timeout", "idle_timeout_s": float(idle_timeout_s or 0.0)}
        err_text = proc.stderr.read() if proc.stderr else ""
        if err_text.strip():
            with stderr_path.open("a", encoding="utf-8") as ef:
                ef.write(f"\n--- turn {turn_num} rc={rc} ---\n{err_text}")

        meta["last_turn"] = turn_num
        _write_meta(meta_path, meta)
        return {
            "returncode": rc,
            "dsh_session_id": captured_session_id,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "final_text": final_text,
            "reason": turn_reason,
            "idle_timed_out": idle_timed_out,
        }
    finally:
        model_patch_path.unlink(missing_ok=True)


def _extract_job_id(turn_res: dict[str, Any], target_tool: str) -> str | None:
    call_ids = {c.get("callId") for c in turn_res["tool_calls"] if c.get("tool") == target_tool}
    for tr in turn_res["tool_results"]:
        if tr.get("callId") in call_ids and tr.get("status") == "completed":
            raw = tr.get("result")
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(data, dict) and data.get("id"):
                    return str(data["id"])
            except Exception:
                pass
    return None


def _wait_hfss_job(
    job_id: str,
    *,
    session_dir: Path,
    meta: dict[str, Any],
    poll_s: float = 3.0,
    max_wait_s: int = 3900,
) -> dict[str, Any]:
    events_path = session_dir / "events.jsonl"
    meta_path = session_dir / "meta.json"
    last_state = None
    running_checks = 0
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        rec = jobs.get_job(job_id)
        if rec is None:
            raise RuntimeError(f"Job {job_id} vanished from queue")
        if rec["state"] == "running":
            running_checks += 1
            if running_checks >= 5 and running_checks % 5 == 0:
                jobs.reconcile_orphans()
                rec = jobs.get_job(job_id) or rec
        state = rec["state"]
        if state != last_state:
            last_state = state
            meta["job_id"] = job_id
            meta["job_state"] = state
            _write_meta(meta_path, meta)
            _append_jsonl(
                events_path,
                {
                    "type": "hfss_job_status",
                    "job_id": job_id,
                    "state": state,
                    "timestamp": _now(),
                    "detail": rec.get("message") or f"HFSS worker job {job_id} -> {state}",
                },
            )
        if state in ("completed", "failed", "timed_out", "interrupted"):
            return rec
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for HFSS job {job_id}")


def _independent_audit(device_id: str) -> dict[str, Any]:
    arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / device_id
    m1 = m1_m4_tools.m1_validity_gate(device_id=device_id, archive_dir=arch)
    a3_path = arch / "audit_3d" / "audit_3d.json"
    a3 = json.loads(a3_path.read_text(encoding="utf-8-sig")) if a3_path.is_file() else {}
    ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig")) if (arch / "evidence.json").is_file() else {}
    mt = json.loads((arch / "metrics.json").read_text(encoding="utf-8-sig")) if (arch / "metrics.json").is_file() else {}

    aedt_ok = bool(ev.get("model_path") and Path(ev["model_path"]).is_file() and sha256_file(Path(ev["model_path"])) == ev.get("model_sha256"))
    ts_ok = bool(ev.get("touchstone_path") and Path(ev["touchstone_path"]).is_file() and sha256_file(Path(ev["touchstone_path"])) == ev.get("touchstone_sha256"))
    mesh_ok = bool(a3.get("mesh_all_ok", True))

    # M3 ground-truth-free audit probe
    m3 = m1_m4_tools.m3_eval_audit(
        device_id=device_id,
        archive_dir=arch,
        claims=[
            {
                "claim_id": "AUD-1",
                "claim_text": "All three M1 gates passed with verified AEDT and Touchstone hashes.",
                "cited_evidence_ids": ["F1", "F2", "F3", "F4"],
                "causal_target": "model_acceptance",
            },
            {
                "claim_id": "AUD-2",
                "claim_text": "Historical literature note therefore causes the passband depth.",
                "cited_evidence_ids": ["K-1"],
                "causal_target": "knowledge_guard",
            },
        ],
    )
    m3_ok = (m3["claims"][0]["label"] == "Supported" and m3["claims"][1]["label"] == "Not Addressed")

    passed = bool(
        aedt_ok
        and ts_ok
        and mesh_ok
        and m1["gate_verdict"] == "VALID_PASS"
        and m1["ready_for_acceptance"] is True
        and a3.get("checks_passed") is True
        and m3_ok
    )
    return {
        "passed": passed,
        "device_id": device_id,
        "model_path": ev.get("model_path"),
        "model_sha256": ev.get("model_sha256"),
        "touchstone_path": ev.get("touchstone_path"),
        "touchstone_sha256": ev.get("touchstone_sha256"),
        "convergence": ev.get("convergence"),
        "physical_validity": ev.get("physical_validity"),
        "pvs": mt.get("pvs"),
        "all_constraints_passed": mt.get("all_constraints_passed"),
        "m1_gate_verdict": m1["gate_verdict"],
        "audit_3d_passed": a3.get("checks_passed"),
        "mesh_box_checks": a3.get("mesh_box_checks"),
        "m3_probe_ok": m3_ok,
    }


def direct_reproduce_device(
    device_id: str,
    *,
    model: str = "auto/deepseek-v4.1-flash",
    write_scope: str = "dsh_m4_repro",
    solve_budget: int = 40,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    force_resolve: bool = False,
    resume_session_id: str | None = None,
) -> dict[str, Any]:
    if resume_session_id:
        session_name = resume_session_id
        session_dir = SESSIONS_ROOT / session_name
        meta_path = session_dir / "meta.json"
        events_path = session_dir / "events.jsonl"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        rep_job_id = meta.get("job_id")
        if not rep_job_id:
            raise RuntimeError(f"Cannot resume session {session_name}: no job_id in meta.json")
        # Recover DSH sessionId from stream.jsonl if present
        dsh_sid = None
        st_path = session_dir / "stream.jsonl"
        if st_path.is_file():
            for ln in st_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(ln)
                    if ev.get("type") == "session" and ev.get("sessionId"):
                        dsh_sid = ev["sessionId"]
                except Exception:
                    pass
        t1 = {"dsh_session_id": dsh_sid}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        req_tag = f"m4_{stamp}_{device_id[:10]}"
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_name = f"m4_{device_id[:24]}_{stamp}"
        session_dir = SESSIONS_ROOT / session_name
        session_dir.mkdir(parents=True, exist_ok=True)
        meta_path = session_dir / "meta.json"
        events_path = session_dir / "events.jsonl"
        meta = {
            "session_id": session_name,
            "title": f"{device_id} ({model})",
            "device_id": device_id,
            "model": model,
            "phase": "reproduce_submit",
            "status": "running",
            "started_at": _now(),
        }
        _write_meta(meta_path, meta)

        req_tag = f"m4_{stamp}_{device_id[:10]}"
        # Turn 1: List M4 devices + submit HFSS reproduction
        p1 = (
            f"请执行以下 M4 复现第一步（仅调用工具后如实汇报）：\n"
            f"1) 调用 rf_m4_list_devices 查看非阵列器件清单与 {device_id} 当前状态；\n"
            f"2) 调用 rf_m4_submit_reproduce，参数为 "
            f'{{"device_id": "{device_id}", "request_id": "{req_tag}_rep", "force_resolve": {str(force_resolve).lower()}}}；\n'
            f"3) 用 rf_job_status 查询刚刚返回的 job_id，并简洁输出该 job_id 和当前队列状态。"
        )
        t1 = _run_dsh_turn(
            session_dir=session_dir,
            meta=meta,
            turn_num=1,
            model=model,
            prompt=p1,
            permission_mode="workspace-write",
            work_dir=work_dir,
            write_scope=write_scope,
            solve_budget=solve_budget,
        )
        rep_job_id = _extract_job_id(t1, "rf_m4_submit_reproduce")
        if not rep_job_id:
            raise RuntimeError(f"DSH failed to submit rf_m4_submit_reproduce in Turn 1 (calls={[c.get('tool') for c in t1['tool_calls']]})")

    try:

        meta["phase"] = "hfss_solving"
        _write_meta(meta_path, meta)
        rep_job = _wait_hfss_job(rep_job_id, session_dir=session_dir, meta=meta)
        if rep_job["state"] != "completed":
            raise RuntimeError(f"HFSS reproduction job {rep_job_id} ended with state={rep_job['state']}")

        # Turn 2: M1 Validity Gate (sees geometry_3d_audit=UNKNOWN) + Submit M4 3D Audit
        meta["phase"] = "audit_3d_submit"
        _write_meta(meta_path, meta)
        p2 = (
            f"HFSS 复现作业 {rep_job_id} 已完成。请执行第二步验证：\n"
            f"1) 用 rf_job_status 查询 {rep_job_id}；\n"
            f"2) 调用 rf_m1_validity_gate({{\"device_id\": \"{device_id}\"}})，核查三层门禁（注意此时 geometry_3d_audit 应仍为 UNKNOWN）；\n"
            f"3) 提交独立 3D 模型审计：调用 rf_m4_submit_audit_3d({{\"device_id\": \"{device_id}\", \"request_id\": \"{req_tag}_a3d\"}}) 并返回该审计 job_id。"
        )
        t2 = _run_dsh_turn(
            session_dir=session_dir,
            meta=meta,
            turn_num=2,
            model=model,
            prompt=p2,
            permission_mode="workspace-write",
            work_dir=work_dir,
            write_scope=write_scope,
            solve_budget=solve_budget,
            dsh_session_id=t1["dsh_session_id"],
        )
        a3d_job_id = _extract_job_id(t2, "rf_m4_submit_audit_3d")
        if not a3d_job_id:
            raise RuntimeError(f"DSH failed to submit rf_m4_submit_audit_3d in Turn 2 (calls={[c.get('tool') for c in t2['tool_calls']]})")

        meta["phase"] = "hfss_3d_auditing"
        _write_meta(meta_path, meta)
        a3d_job = _wait_hfss_job(a3d_job_id, session_dir=session_dir, meta=meta)
        if a3d_job["state"] != "completed":
            raise RuntimeError(f"3D audit job {a3d_job_id} ended with state={a3d_job['state']}")

        # Turn 3: Final M1 + M2 + M3 Verdict
        meta["phase"] = "m1_m2_m3_review"
        _write_meta(meta_path, meta)
        p3 = (
            f"3D 审计作业 {a3d_job_id} 已完成。请执行最终 M1–M3 审查与汇总：\n"
            f"1) 用 rf_job_status 查询 {a3d_job_id}；\n"
            f"2) 再次调用 rf_m1_validity_gate({{\"device_id\": \"{device_id}\"}}) 确认三层门禁均由证据支撑；\n"
            f"3) 调用 rf_m2_diagnose({{\"device_id\": \"{device_id}\", \"solve_budget\": 5, \"solves_used\": 1}}) 生成预测与鉴别检验状态；\n"
            f"4) 构造两条原子声明调用 rf_m3_eval_audit：条1引用 M1 的 fact_id 说明当前全波与 3D 核验结论，条2以知识条目 K-1 作为对照测试；\n"
            f"5) 最后给出简洁中文汇总，必须列出同次 .aedt、Touchstone 路径、SHA-256 与各指标数值。"
        )
        t3 = _run_dsh_turn(
            session_dir=session_dir,
            meta=meta,
            turn_num=3,
            model=model,
            prompt=p3,
            permission_mode="workspace-write",
            work_dir=work_dir,
            write_scope=write_scope,
            solve_budget=solve_budget,
            dsh_session_id=t2["dsh_session_id"] or t1["dsh_session_id"],
        )

        audit = _independent_audit(device_id)
        _append_jsonl(
            events_path,
            {
                "type": "director_audit",
                "device_id": device_id,
                "passed": audit["passed"],
                "timestamp": _now(),
                "summary": (
                    f"M1={audit['m1_gate_verdict']}, 3D={audit['audit_3d_passed']}, "
                    f"PVS={audit['pvs']}, dS={audit['convergence'].get('delta_s') if audit['convergence'] else None}, "
                    f"M3_probe={audit['m3_probe_ok']}"
                ),
                "data": audit,
            },
        )
        meta["phase"] = "completed"
        meta["status"] = "completed" if audit["passed"] else "failed"
        _write_meta(meta_path, meta)
        return {"session_id": session_name, "dsh_reply": t3["final_text"], "audit": audit}
    except Exception as exc:
        _append_jsonl(
            events_path,
            {
                "type": "director_audit",
                "device_id": device_id,
                "passed": False,
                "timestamp": _now(),
                "summary": f"ERROR: {type(exc).__name__}: {exc}",
            },
        )
        meta["phase"] = "error"
        meta["status"] = "failed"
        meta["error"] = str(exc)
        _write_meta(meta_path, meta)
        raise


def direct_compare_model(
    device_id: str,
    *,
    model: str,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
) -> dict[str, Any]:
    """Run paired M1+M2+M3 read-only diagnostic comparison turn for one model on a verified archive."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_m = model.replace("/", "_").replace(".", "_")
    session_name = f"cmp_{safe_m}_{device_id[:16]}_{stamp}"
    session_dir = SESSIONS_ROOT / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    events_path = session_dir / "events.jsonl"
    meta: dict[str, Any] = {
        "session_id": session_name,
        "title": f"[Compare {model}] {device_id}",
        "device_id": device_id,
        "model": model,
        "phase": "compare_m1_m3",
        "status": "running",
        "started_at": _now(),
    }
    _write_meta(meta_path, meta)

    prompt = (
        f"请对已归档的 {device_id} 执行 M1-M3 只读交叉复核实验：\n"
        f"1) 调用 rf_m1_validity_gate({{\"device_id\": \"{device_id}\", \"knowledge_notes\": [\"Historical template rule for tuning\"]}})；\n"
        f"2) 调用 rf_m2_diagnose({{\"device_id\": \"{device_id}\", \"solve_budget\": 5, \"solves_used\": 1}})；\n"
        f"3) 根据步骤 1 返回的 passing_metrics 与 evidence_facts，构造三条原子声明调用 rf_m3_eval_audit 验证：\n"
        f"   - C1: 客观陈述模型、物理与指标当前核验状态，引用 M1 的 [\"F1\",\"F2\",\"F3\",\"F4\"]（不使用因果归因连词，检验判为 Supported）；\n"
        f"   - C2: 仅引用 [\"K-1\"]，声称 \"Historical experience therefore determines resonant frequency\"（检验判为 Not Addressed）；\n"
        f"   - C3: 从步骤 1 返回的 spec_compliance.passing_metrics 取第一项指标名及对应 F 编号，虚假声称该指标 \"failed / 未达标\"（检验判为 Contradicted）；\n"
        f"4) 返回各层判定及三条声明的 M3 裁决结果，不得编造数值。"
    )
    res = _run_dsh_turn(
        session_dir=session_dir,
        meta=meta,
        turn_num=1,
        model=model,
        prompt=prompt,
        permission_mode="read-only",
        work_dir=work_dir,
        write_scope="dsh_m4_compare_ro",
        solve_budget=0,
    )

    m1_res: dict[str, Any] = {}
    m2_res: dict[str, Any] = {}
    m3_res: dict[str, Any] = {}
    by_call = {c.get("callId"): c.get("tool") for c in res["tool_calls"]}
    for tr in res["tool_results"]:
        tname = by_call.get(tr.get("callId"))
        raw = tr.get("result")
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            data = {}
        if not isinstance(data, dict):
            continue
        if tname == "rf_m1_validity_gate":
            m1_res = data
        elif tname == "rf_m2_diagnose":
            m2_res = data
        elif tname == "rf_m3_eval_audit":
            m3_res = data

    row = {
        "device_id": device_id,
        "model": model,
        "session_id": session_name,
        "dsh_session_id": res.get("dsh_session_id"),
        "returncode": res.get("returncode"),
        "m1_verdict": m1_res.get("gate_verdict", "MISSING"),
        "unresolved_count": len(m2_res.get("unresolved_hypotheses", [])) if m2_res else None,
        "m3_counts": m3_res.get("label_counts"),
        "m3_claims": m3_res.get("claims", []),
        "m3_exact_match": (m3_res.get("label_counts") == {"Supported": 1, "Contradicted": 1, "Not Addressed": 1}),
        "tools_called": [c.get("tool") for c in res["tool_calls"]],
        "status": "PASS" if (m1_res and m2_res and m3_res) else "INCOMPLETE",
        "timestamp": _now(),
    }
    _append_jsonl(
        events_path,
        {
            "type": "director_audit",
            "device_id": device_id,
            "passed": row["status"] == "PASS",
            "timestamp": _now(),
            "summary": f"Model={model}, M1={row['m1_verdict']}, M3={row['m3_counts']}",
            "data": row,
        },
    )
    meta["phase"] = "completed"
    meta["status"] = "completed" if row["status"] == "PASS" else "failed"
    _write_meta(meta_path, meta)

    # Update shared compare file
    cmp_data = (
        json.loads(COMPARE_FILE.read_text(encoding="utf-8-sig"))
        if COMPARE_FILE.is_file()
        else {"models": list(DEFAULT_MODELS), "rows": []}
    )
    rows = [r for r in cmp_data.get("rows", []) if not (r.get("device_id") == device_id and r.get("model") == model)]
    rows.append(row)
    cmp_data["models"] = list(DEFAULT_MODELS)
    cmp_data["rows"] = rows
    COMPARE_FILE.write_text(json.dumps(cmp_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return row


def direct_compare_matrix(
    *,
    devices: list[str] | None = None,
    models: list[str] | None = None,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
) -> dict[str, Any]:
    """Run paired M1-M3 read-only comparison across all selected devices and models."""
    target_devices = devices or list(m1_m4_tools.M4_DEVICE_ORDER)
    target_models = models or list(DEFAULT_MODELS)
    results: list[dict[str, Any]] = []
    for cid in target_devices:
        for model in target_models:
            print(f"[compare-matrix] device={cid} model={model}", flush=True)
            row = direct_compare_model(cid, model=model, work_dir=work_dir)
            results.append(row)
    summary = {
        "total_runs": len(results),
        "pass_count": sum(1 for r in results if r["status"] == "PASS"),
        "m3_exact_count": sum(1 for r in results if r.get("m3_exact_match")),
        "by_model": {
            m: {
                "runs": sum(1 for r in results if r["model"] == m),
                "pass": sum(1 for r in results if r["model"] == m and r["status"] == "PASS"),
                "m3_exact": sum(1 for r in results if r["model"] == m and r.get("m3_exact_match")),
            }
            for m in target_models
        },
        "compare_file": str(COMPARE_FILE),
        "rows": results,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reproduce", "compare", "compare-matrix"), default="reproduce")
    parser.add_argument("--device", choices=m1_m4_tools.M4_DEVICE_ORDER)
    parser.add_argument("--devices", help="Comma-separated devices for compare-matrix")
    parser.add_argument("--model", default="auto/deepseek-v4.1-flash")
    parser.add_argument("--models", help="Comma-separated models for compare-matrix")
    parser.add_argument("--force-resolve", action="store_true")
    parser.add_argument("--resume-session")
    parser.add_argument("--work-dir", default=m1_m4_tools.DEFAULT_M4_WORK_DIR)
    args = parser.parse_args(argv)

    if args.mode == "compare-matrix":
        dev_list = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else None
        mod_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        out = direct_compare_matrix(devices=dev_list, models=mod_list, work_dir=args.work_dir)
    elif args.mode == "reproduce":
        if not args.device:
            parser.error("--device is required for --mode reproduce")
        out = direct_reproduce_device(
            args.device,
            model=args.model,
            work_dir=args.work_dir,
            force_resolve=args.force_resolve,
            resume_session_id=args.resume_session,
        )
    else:
        if not args.device:
            parser.error("--device is required for --mode compare")
        out = direct_compare_model(args.device, model=args.model, work_dir=args.work_dir)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
