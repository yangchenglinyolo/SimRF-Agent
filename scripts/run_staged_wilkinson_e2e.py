"""Live HFSS end-to-end driver for bottom-up staged Wilkinson build and structural audit.

Runs through the exact rf_agent.capabilities.invoke tool boundary shared by DSH and MCP:
  1. Negative prerequisite checks (skipping line / antenna_unit / premature unit submit -> STAGE_LOCKED).
  2. line50 (50 ohm microstrip line, w=1.7 mm, L=30 mm) -> HFSS solve -> settle -> handoff.
  3. line_arm (70.7 ohm arm trace, w=0.9 mm, L=30 mm) -> HFSS solve -> settle -> handoff.
  4. unit (3.5 GHz Wilkinson divider) -> HFSS solve -> settle.
  5. rf_stage_workflow_audit(plan_id, require_structural_log=True).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _configure_env(write_scope: str, solve_budget: int) -> None:
    os.environ["RF_TOOL_WRITE_SCOPE"] = write_scope
    os.environ["RF_TOOL_SOLVE_BUDGET"] = str(solve_budget)
    os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = "1"
    os.environ["RF_SOLVER_WORK_DIR"] = r"D:\Users\admin\Desktop\com\srf\dsh_m4"
    os.environ["RF_JOB_STALL_TIMEOUT_S"] = "1200"


def _wait_job(invoke_fn: Any, job_id: str, policy: Any) -> dict[str, Any]:
    terminal = {"completed", "failed", "timed_out", "interrupted", "canceled", "rejected"}
    while True:
        st = invoke_fn("rf_job_status", {"job_id": job_id, "wait_seconds": 30}, policy=policy)
        if st.get("state") in terminal:
            return st


def run_e2e(plan_id: str, *, write_scope: str = "wk35_e2e_01", solve_budget: int = 6) -> dict[str, Any]:
    _configure_env(write_scope, solve_budget)

    from rf_agent import capabilities, staged_build, wilkinson
    from rf_agent.tool_policy import ToolError, host_policy
    from scripts.staged_wilkinson_ladder import BAND, CENTER, LENGTH, STACK, line_payload, spec

    staged_dir = ROOT / "runs" / "rf_agent" / "staged" / plan_id
    if staged_dir.exists():
        raise SystemExit(
            f"Staged plan directory already exists: {staged_dir}\n"
            "Plans are frozen once created; pass a fresh --plan-id."
        )

    policy = host_policy()
    assert policy.can_submit, "Expected writable host_policy"
    invoke = capabilities.invoke

    # 1. Negative gate proofs (zero HFSS cost)
    negatives: dict[str, Any] = {}

    try:
        invoke(
            "rf_stage_plan_create",
            {
                "plan_id": f"{plan_id}_baddiv",
                "title": "Negative test: skip line before divider unit",
                "solve_budget": 3,
                "stages": [
                    {"id": "unit", "kind": "unit", "gate": staged_build.divider_gate(BAND)},
                ],
            },
            policy=policy,
        )
        raise AssertionError("Expected ToolError when creating divider unit without line")
    except ToolError as exc:
        negatives["skip_line_for_unit"] = exc.error

    try:
        invoke(
            "rf_stage_plan_create",
            {
                "plan_id": f"{plan_id}_badant",
                "title": "Negative test: skip antenna_unit before antenna_array",
                "solve_budget": 3,
                "stages": [
                    {"id": "arr1", "kind": "antenna_array", "gate": staged_build.antenna_unit_gate([2.45, 2.75])},
                ],
            },
            policy=policy,
        )
        raise AssertionError("Expected ToolError when creating antenna_array without antenna_unit")
    except ToolError as exc:
        negatives["skip_antenna_unit_for_array"] = exc.error

    plan_spec = spec()
    created = invoke(
        "rf_stage_plan_create",
        {
            "plan_id": plan_id,
            "title": plan_spec["title"],
            "solve_budget": plan_spec["solve_budget"],
            "stages": plan_spec["stages"],
        },
        policy=policy,
    )

    try:
        invoke(
            "rf_stage_submit",
            {
                "plan_id": plan_id,
                "stage_id": "unit",
                "request_id": f"{plan_id}_premature_unit",
                "geometry": wilkinson.dimensioned_ir(),
                "structural_change": ["Attempted premature Wilkinson assembly before lines pass"],
                "change_rationale": "Negative gate verification",
            },
            policy=policy,
        )
        raise AssertionError("Expected STAGE_LOCKED for premature unit submit")
    except ToolError as exc:
        assert exc.error.get("code") == "STAGE_LOCKED", f"Unexpected code: {exc.error}"
        negatives["premature_unit_submit"] = exc.error

    # 2. Stage 1: line50
    p50 = line_payload("line50", 1.7)
    sub_50 = invoke(
        "rf_stage_submit",
        {
            "plan_id": plan_id,
            "stage_id": "line50",
            "request_id": f"{plan_id}_line50_1",
            "candidate": p50["candidate"],
            "rules": p50["rules"],
            "structural_change": [
                "Baseline 50 ohm straight microstrip feed line (w=1.7 mm, L=30.0 mm) on RO4350B h=0.762 mm"
            ],
            "change_rationale": (
                "Verify 50 ohm characteristic impedance Z0 and effective permittivity eps_eff via HFSS "
                "before arm and divider stages"
            ),
        },
        policy=policy,
    )
    job_50 = _wait_job(invoke, sub_50["id"], policy)
    assert job_50["state"] == "completed", f"line50 job failed: {job_50}"
    rep_50 = invoke("rf_stage_settle", {"plan_id": plan_id, "stage_id": "line50"}, policy=policy)
    assert rep_50["state"] == "passed", f"line50 gate failed: {rep_50}"
    ho_50 = invoke("rf_stage_handoff", {"plan_id": plan_id, "stage_id": "line50"}, policy=policy)

    # 3. Stage 2: line_arm
    parm = line_payload("line_arm", 0.9)
    sub_arm = invoke(
        "rf_stage_submit",
        {
            "plan_id": plan_id,
            "stage_id": "line_arm",
            "request_id": f"{plan_id}_arm_1",
            "candidate": parm["candidate"],
            "rules": parm["rules"],
            "structural_change": [
                "Narrowed microstrip trace width from 1.7 mm to 0.9 mm (L=30.0 mm) for 70.7 ohm Wilkinson quarter-wave branch arm"
            ],
            "change_rationale": "Measure HFSS Z0 (~70.7 ohm) and eps_eff of quarter-wave arm trace after line50 handoff",
        },
        policy=policy,
    )
    job_arm = _wait_job(invoke, sub_arm["id"], policy)
    assert job_arm["state"] == "completed", f"line_arm job failed: {job_arm}"
    rep_arm = invoke("rf_stage_settle", {"plan_id": plan_id, "stage_id": "line_arm"}, policy=policy)
    assert rep_arm["state"] == "passed", f"line_arm gate failed: {rep_arm}"
    ho_arm = invoke("rf_stage_handoff", {"plan_id": plan_id, "stage_id": "line_arm"}, policy=policy)

    # 4. Stage 3: unit (3.5 GHz Wilkinson divider)
    sub_unit = invoke(
        "rf_stage_submit",
        {
            "plan_id": plan_id,
            "stage_id": "unit",
            "request_id": f"{plan_id}_unit_1",
            "geometry": wilkinson.dimensioned_ir(),
            "structural_change": [
                "Assembled 3-port Wilkinson divider combining verified 50 ohm feed (1.7 mm) and symmetric 70.7 ohm quarter-wave arms (0.9 mm)",
                "Added 100 ohm lumped isolation resistor across P2/P3 output ports",
            ],
            "change_rationale": "Assemble and gate complete 3.5 GHz Wilkinson divider unit after line50 and line_arm passed HFSS gates",
        },
        policy=policy,
    )
    job_unit = _wait_job(invoke, sub_unit["id"], policy)
    assert job_unit["state"] == "completed", f"unit job failed: {job_unit}"
    rep_unit = invoke("rf_stage_settle", {"plan_id": plan_id, "stage_id": "unit"}, policy=policy)
    assert rep_unit["state"] == "passed", f"unit gate failed: {rep_unit}"

    # 5. Stage 4: Workflow & structural changelog audit
    audit = invoke(
        "rf_stage_workflow_audit",
        {"plan_id": plan_id, "require_structural_log": True},
        policy=policy,
    )
    assert audit["passed"] is True, f"Workflow audit failed: {audit}"
    assert audit["failed_checks"] == []
    assert audit["changelog_count"] == 3

    return {
        "plan_id": plan_id,
        "created_status": created,
        "negative_checks": negatives,
        "stages": {
            "line50": {"submit": sub_50, "report": rep_50, "handoff": ho_50},
            "line_arm": {"submit": sub_arm, "report": rep_arm, "handoff": ho_arm},
            "unit": {"submit": sub_unit, "report": rep_unit},
        },
        "workflow_audit": audit,
        "plan_status": invoke("rf_stage_status", {"plan_id": plan_id}, policy=policy),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live HFSS end-to-end staged Wilkinson closed loop")
    parser.add_argument("--plan-id", default="wk35_audit_e2e_01")
    parser.add_argument("--write-scope", default="wk35_e2e_01")
    parser.add_argument("--solve-budget", type=int, default=6)
    args = parser.parse_args(argv)
    summary = run_e2e(args.plan_id, write_scope=args.write_scope, solve_budget=args.solve_budget)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
