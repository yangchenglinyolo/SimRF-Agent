#!/usr/bin/env python
"""Replay an existing DSH hard-blind results file and report optional tool usage.

Read-only: no scoring changes, no HFSS, no raw replies. Only rows with
eligible_for_scoring == True are counted. "Optional" tools are blind-sandbox
tools beyond the core pair (rf_m4_submit_trial, rf_job_status) that the bare
ablation is limited to; agent scaffold tools are reported separately.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT = Path("runs/rf_sessions/dsh_hard_blind_results.json")
CORE = ("rf_m4_submit_trial", "rf_job_status")
OPTIONAL = (
    "rf_task_decompose_plan_loop", "rf_m1_validity_gate", "rf_m1_physics_reduce",
    "rf_m2_diagnose", "rf_m3_eval_audit", "rf_m3_coopt_propose",
    "rf_m4_realizability_gate", "rf_m4_submit_audit_3d",
)
SCAFFOLD = ("todo_write", "create_goal", "update_goal", "get_goal")


def summarize(rows: list[dict]) -> dict:
    by_mode: dict[str, dict] = defaultdict(lambda: {"rows": 0, "skipped_ineligible": 0,
                                                     "rows_using": Counter(), "calls": Counter()})
    for row in rows:
        mode = by_mode[str(row.get("ablation_mode", "unknown"))]
        if row.get("eligible_for_scoring") is not True:
            mode["skipped_ineligible"] += 1
            continue
        tools = [str(t) for t in row.get("tools_called") or []]
        mode["rows"] += 1
        mode["calls"].update(tools)
        mode["rows_using"].update(set(tools))
    out = {}
    for name, m in sorted(by_mode.items()):
        n = m["rows"]
        known = set(CORE) | set(OPTIONAL) | set(SCAFFOLD)
        other = sorted(t for t in m["calls"] if t not in known)
        any_opt = sum(1 for r in rows if r.get("ablation_mode") == name
                      and r.get("eligible_for_scoring") is True
                      and set(r.get("tools_called") or []) & set(OPTIONAL))
        out[name] = {
            "eligible_rows": n,
            "skipped_ineligible": m["skipped_ineligible"],
            "rows_with_any_optional": any_opt,
            "tools": {t: {"rows": m["rows_using"][t], "share": round(m["rows_using"][t] / n, 3) if n else 0.0,
                          "calls": m["calls"][t]}
                      for t in (*CORE, *OPTIONAL, *SCAFFOLD, *other)},
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="?", type=Path, default=DEFAULT)
    ap.add_argument("--json", action="store_true", help="emit JSON summary")
    args = ap.parse_args()
    rows = json.loads(args.results.read_text(encoding="utf-8")).get("rows", [])
    summary = summarize(rows)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    for mode, s in summary.items():
        print(f"[{mode}] eligible={s['eligible_rows']} skipped_ineligible={s['skipped_ineligible']} "
              f"any_optional={s['rows_with_any_optional']}/{s['eligible_rows']}")
        for tool, t in s["tools"].items():
            tag = "core" if tool in CORE else "opt" if tool in OPTIONAL else "scaf" if tool in SCAFFOLD else "other"
            print(f"  {tag:5} {tool:30} rows={t['rows']:3} share={t['share']:.3f} calls={t['calls']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
