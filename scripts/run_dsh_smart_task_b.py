"""Turn-by-turn Director for Stock DSH (`model: smart`) on Task B Dual-Bypass ABSF.

Reuses the Stock DSH headless JSON invocation pattern from `scripts/direct_dsh_m4.py`,
with explicit support for arbitrary multi-turn prompts, session persistence/resumption,
streaming audit logs, and read-only connectivity smoke tests.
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

from rf_agent.session import dsh_runtime

DSH_ROOT = Path(os.environ.get("DSH_ROOT", r"C:\dsh"))
SESSIONS_ROOT = ROOT / "runs" / "rf_sessions"
DEFAULT_WORK_DIR = r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp"
DEFAULT_BACKEND_PYTHON = r"C:\Users\admin\aris-mcp\pyaedt-mcp-venv\python.exe"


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


def _dsh_env(*, work_dir: str, write_scope: str, solve_budget: int) -> dict[str, str]:
    desktop_home = Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness"
    env = os.environ.copy()
    for k in (
        "RF_TOOL_ARCHIVE_SCOPE",
        "RF_TOOL_ARCHIVE_SHA256",
        "RF_BLIND_SANDBOX",
        "RF_BLIND_CASE_ROOT",
        "RF_BLIND_TRIAL_ROOT",
    ):
        env.pop(k, None)
    backend_py = DEFAULT_BACKEND_PYTHON if Path(DEFAULT_BACKEND_PYTHON).is_file() else sys.executable
    env.update(
        DSH_HOME=str(desktop_home),
        DSH_TELEMETRY_DISABLED="1",
        TSX_TSCONFIG_PATH=str(DSH_ROOT / "tsconfig.json"),
        RF_BACKEND_PYTHON=backend_py,
        RF_SOLVER_WORK_DIR=work_dir,
        RF_TOOL_WRITE_SCOPE=write_scope,
        RF_TOOL_SOLVE_BUDGET=str(solve_budget),
        PYTHONIOENCODING="utf-8",
    )
    return env


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_dsh_turn(
    *,
    session_dir: Path,
    model: str,
    prompt: str,
    permission_mode: str = "workspace-write",
    work_dir: str = DEFAULT_WORK_DIR,
    write_scope: str = "task_b_dual_bypass",
    solve_budget: int = 99,
    new_session: bool = False,
    timeout_s: int = 1200,
) -> dict[str, Any]:
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    if meta_path.is_file() and not new_session:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dsh_session_id = meta.get("dsh_session_id")
        turn_num = int(meta.get("last_turn", 0)) + 1
    else:
        meta = {
            "session_name": session_dir.name,
            "model": model,
            "created_at": _now(),
            "last_turn": 0,
            "dsh_session_id": None,
        }
        dsh_session_id = None
        turn_num = 1

    events_path = session_dir / "events.jsonl"
    stream_path = session_dir / "stream.jsonl"
    stderr_path = session_dir / "stderr.log"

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
        "    provider: magpie\n"
        f"    model: {model}\n"
    )
    with NamedTemporaryFile("w", suffix=".patch.yml", encoding="utf-8", delete=False) as tf:
        tf.write(patch_yaml)
        model_patch_path = Path(tf.name)

    t0 = time.monotonic()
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
            "--patch",
            str(dsh_integ / "rf-agent.patch.yml"),
            "--patch",
            str(dsh_integ / "rf-interaction.patch.yml"),
            "--json",
            "--permission-mode",
            permission_mode,
            "--approval-policy",
            "never",
        ]
        if permission_mode == "workspace-write":
            add_dirs = [
                ROOT,
                ROOT / "runs" / "rf_jobs",
                ROOT / "runs" / "rf_agent",
                ROOT / "runs" / "rf_model_audits",
                ROOT / "hub" / "rag",
                Path(work_dir),
            ]
            for d in add_dirs:
                Path(d).mkdir(parents=True, exist_ok=True)
                cmd.extend(["--add-dir", str(Path(d).resolve())])
        if dsh_session_id:
            cmd.extend(["--session-id", dsh_session_id])
        cmd.append(prompt)

        env = _dsh_env(work_dir=work_dir, write_scope=write_scope, solve_budget=solve_budget)
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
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
        watchdog = threading.Timer(float(timeout_s), proc.terminate)
        watchdog.daemon = True
        watchdog.start()
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                with stream_path.open("a", encoding="utf-8") as sf:
                    sf.write(line + "\n")
                    sf.flush()
                try:
                    ev = json.loads(line)
                except ValueError:
                    _append_jsonl(events_path, {"type": "raw", "turn": turn_num, "timestamp": _now(), "text": line})
                    continue

                _append_jsonl(events_path, dict(ev, turn=turn_num, timestamp=_now()))
                etype = ev.get("type")
                if etype == "session" and ev.get("sessionId"):
                    captured_session_id = ev["sessionId"]
                elif etype == "tool_call":
                    tool_calls.append({"tool": ev.get("tool"), "callId": ev.get("callId"), "input": ev.get("input") if "input" in ev else ev.get("args")})
                elif etype == "tool_result":
                    tool_results.append({"tool": ev.get("tool"), "callId": ev.get("callId"), "status": ev.get("status")})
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
            watchdog.cancel()

        err_text = proc.stderr.read() if proc.stderr else ""
        if err_text.strip():
            with stderr_path.open("a", encoding="utf-8") as ef:
                ef.write(f"\n--- turn {turn_num} rc={rc} ---\n{err_text}")

        elapsed_s = round(time.monotonic() - t0, 2)
        meta["model"] = model
        meta["last_turn"] = turn_num
        meta["dsh_session_id"] = captured_session_id
        meta["updated_at"] = _now()
        _write_json(meta_path, meta)

        summary = {
            "turn": turn_num,
            "model": model,
            "returncode": rc,
            "dsh_session_id": captured_session_id,
            "elapsed_s": elapsed_s,
            "reason": turn_reason,
            "tool_calls_count": len(tool_calls),
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "final_text": final_text,
            "stderr_tail": err_text.strip()[-1000:] if err_text.strip() else "",
        }
        _write_json(session_dir / f"turn_{turn_num}_summary.json", summary)
        return summary
    finally:
        model_patch_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-name", default="task_b_dual_bypass_smart")
    ap.add_argument("--model", default="smart")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--timeout-s", type=int, default=1200)
    ap.add_argument(
        "--permission-mode",
        choices=("read-only", "workspace-write", "danger-full-access"),
        default="workspace-write",
    )
    ap.add_argument("--new-session", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        smoke_dir = SESSIONS_ROOT / "task_b_smart_smoke"
        smoke_prompt = (
            "Read-only connectivity test. Call `rf_list_devices({})` and reply starting with `SMOKE_OK`."
        )
        res = run_dsh_turn(
            session_dir=smoke_dir,
            model=args.model,
            prompt=smoke_prompt,
            permission_mode="read-only",
            new_session=True,
            timeout_s=args.timeout_s,
        )
        print(
            f"[SMOKE] rc={res['returncode']} elapsed={res['elapsed_s']}s "
            f"session={res['dsh_session_id']} reason={res['reason']} "
            f"tools={res['tool_calls_count']} text_len={len(res['final_text'])}",
            flush=True,
        )
        print(res["final_text"][:800], flush=True)
        if res["stderr_tail"]:
            print(f"[STDERR] {res['stderr_tail']}", flush=True)
        return 0 if (res["returncode"] == 0 and bool(res["final_text"].strip())) else 1

    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        prompt_text = args.prompt
    else:
        raise ValueError("Specify either --prompt, --prompt-file, or --smoke-test")

    res = run_dsh_turn(
        session_dir=SESSIONS_ROOT / args.session_name,
        model=args.model,
        prompt=prompt_text,
        permission_mode=args.permission_mode,
        new_session=args.new_session,
        timeout_s=args.timeout_s,
    )
    print(
        f"[TURN {res['turn']}] rc={res['returncode']} elapsed={res['elapsed_s']}s "
        f"session={res['dsh_session_id']} reason={res['reason']} "
        f"tools={res['tool_calls_count']} text_len={len(res['final_text'])}",
        flush=True,
    )
    print(res["final_text"][:1500], flush=True)
    if res["stderr_tail"]:
        print(f"[STDERR] {res['stderr_tail']}", flush=True)
    return 0 if res["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
