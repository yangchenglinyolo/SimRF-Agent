"""Lightweight CLI wrapper to delegate scoped coding/chore tasks to Stock DSH workers."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.direct_dsh_m4 import SESSIONS_ROOT, _run_dsh_turn

FRAME_64KB_GUARDRAIL = (
    "[UPSTREAM 64KB SINGLE-FRAME INPUT LIMIT] The magpie/smart Quick proxy truncates earlier "
    "conversation messages and tool outputs whenever the total input frame sent to the model "
    "exceeds 64 KB. Keep every file read or shell output <= 80-100 lines (targeted line ranges "
    "only), never dump large JSON or full files, edit each target file right after reading its "
    "slice, and run concise (-q) verification commands."
)


def _is_failed_turn(res: dict[str, Any]) -> bool:
    reason = res.get("reason")
    reason_kind = reason.get("kind") if isinstance(reason, dict) else None
    if bool(res.get("idle_timed_out")) or reason_kind in ("error", "idle_timeout"):
        return True
    if int(res.get("returncode") or 0) != 0:
        return True
    return not str(res.get("final_text") or "").strip()


def run_worker(
    *,
    prompt: str,
    tag: str = "smart",
    model: str = "smart",
    reasoning_effort: str | None = None,
    timeout_s: int = 1200,
    idle_timeout_s: float = 300.0,
    max_retries: int = 1,
    session_id: str | None = None,
    permission_mode: str = "danger-full-access",
    frame_guard: bool = True,
) -> tuple[int, Path, dict[str, Any]]:
    """Run Stock DSH headless worker with automatic retries on transient errors or idle hangs."""
    eff = reasoning_effort if reasoning_effort is not None else ("max" if model == "smart" else None)
    effective_prompt = f"{FRAME_64KB_GUARDRAIL}\n\n{prompt}" if frame_guard else prompt
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = SESSIONS_ROOT / f"smart_worker_{tag}_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    stream_path = SESSIONS_ROOT / f"smart_worker_{tag}_{stamp}.jsonl"
    meta: dict[str, Any] = {"worker": "dsh_smart_worker", "tag": tag, "model": model, "reasoning_effort": eff}

    last_res: dict[str, Any] = {}
    cur_session = session_id
    for attempt in range(max(0, max_retries) + 1):
        if stream_path.exists():
            stream_path.unlink()
        last_res = _run_dsh_turn(
            session_dir=session_dir,
            meta=meta,
            turn_num=attempt + 1,
            model=model,
            prompt=effective_prompt,
            permission_mode=permission_mode,
            work_dir=str(ROOT / "runs" / "rf_sessions"),
            write_scope=f"smart_{tag}",
            solve_budget=0,
            dsh_session_id=cur_session,
            timeout_s=timeout_s,
            add_dirs=[],
            reasoning_effort=eff,
            include_rf_patches=False,
            cwd=ROOT,
            stream_path_override=stream_path,
            idle_timeout_s=idle_timeout_s,
        )
        if not _is_failed_turn(last_res):
            return 0, stream_path, last_res
        cur_session = None
    return 1, stream_path, last_res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Delegate scoped coding/chore tasks to Stock DSH workers.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Inline task prompt.")
    src.add_argument("--prompt-file", type=Path, help="Path to UTF-8 prompt file.")
    p.add_argument("--tag", default="smart", help="Session and JSONL log tag.")
    p.add_argument("--model", default="smart", help="DSH model ID (default: smart).")
    p.add_argument("--reasoning-effort", default=None, help="Reasoning effort override (defaults to max for smart).")
    p.add_argument("--timeout-s", type=int, default=1200, help="Per-attempt hard timeout in seconds.")
    p.add_argument("--idle-timeout-s", type=float, default=300.0, help="Stdout silence timeout in seconds.")
    p.add_argument("--max-retries", type=int, default=1, help="Retries after transient error or idle timeout.")
    p.add_argument("--session-id", default=None, help="Optional DSH session ID to resume on first attempt.")
    p.add_argument("--permission-mode", default="danger-full-access", help="DSH permission mode.")
    p.add_argument("--no-frame-guard", action="store_true", help="Disable prepending FRAME_64KB_GUARDRAIL.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompt_text = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    rc, stream_path, res = run_worker(
        prompt=prompt_text,
        tag=args.tag,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        timeout_s=args.timeout_s,
        idle_timeout_s=args.idle_timeout_s,
        max_retries=args.max_retries,
        session_id=args.session_id,
        permission_mode=args.permission_mode,
        frame_guard=not args.no_frame_guard,
    )
    print(f"STREAM={stream_path}")
    if res.get("reason"):
        print(f"REASON={res['reason']}")
    print(res.get("final_text") or "")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
