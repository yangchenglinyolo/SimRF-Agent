"""Staged 3.5 GHz Wilkinson build: 50 ohm line -> 70.7 ohm arm line -> divider unit.

    python -B scripts/staged_wilkinson_ladder.py create
    python -B scripts/staged_wilkinson_ladder.py submit line50     # then: settle line50
    python -B scripts/staged_wilkinson_ladder.py submit line_arm   # then: settle line_arm
    python -B scripts/staged_wilkinson_ladder.py submit unit       # then: settle unit
    python -B scripts/staged_wilkinson_ladder.py status

Every submit is one HFSS solve through the job queue. A stage opens only after the
stages it requires have passed their gates.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rf_agent import staged_build, wilkinson  # noqa: E402

PLAN = "wk35_ladder_01"
BAND, CENTER = [3.4, 3.6], 3.5
STACK = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
LENGTH = 30.0


def line_payload(case_id, width, length=LENGTH):
    half = length / 2
    return {"case_id": case_id, "candidate": {
        "board_mm": [-half, -10.0, half, 10.0], "stackup": STACK,
        "traces": [{"name": "line", "role": "line", "width_mm": width, "points": [[-half, 0.0], [half, 0.0]]}],
        "ports": [{"name": "P1", "axis": "X", "x": -half, "y": 0.0, "width": width},
                  {"name": "P2", "axis": "X", "x": half, "y": 0.0, "width": width}],
    }, "rules": {
        "grid_mm": 0.1, "min_clearance_mm": 0.2, "trace_roles": {"line": 1},
        "substrate": {"er": STACK["er"], "h_mm": STACK["h_mm"], "tand": STACK["tand"]},
        "solver": {"center_ghz": CENTER, "start_ghz": 2.5, "stop_ghz": 4.5, "points": 401,
                   "substrate_name": "RO4350B"},
    }}


def spec():
    arm = staged_build.line_gate(BAND, CENTER, LENGTH, STACK["er"], target_ohm=70.71)
    # A 70.7 ohm line is not matched to the 50 ohm ports; gate it on extracted Z0 and eps_eff only.
    arm["checks"] = [c for c in arm["checks"] if c["metric"] != "reflection_db"]
    return {"title": "3.5 GHz Wilkinson on RO4350B 0.762 mm, staged", "solve_budget": 6, "stages": [
        {"id": "line50", "kind": "line", "gate": staged_build.line_gate(BAND, CENTER, LENGTH, STACK["er"]),
         "note": "1.7 mm feed line, 30 mm long"},
        {"id": "line_arm", "kind": "line", "requires": ["line50"], "gate": arm,
         "note": "0.9 mm quarter-wave arm line, 30 mm long"},
        {"id": "unit", "kind": "unit", "requires": ["line50", "line_arm"], "gate": staged_build.divider_gate(BAND),
         "note": "native single-section Wilkinson with the verified widths"},
    ]}


PAIR_PLAN, LONG = "wk35_line_pair_01", 50.0


def pair_spec():
    """Two 1.7 mm lines of 30 and 50 mm: the length difference removes the port parasitics."""
    return {"title": "1.7 mm line, two-length effective permittivity", "solve_budget": 2, "stages": [
        {"id": "line50", "kind": "line", "gate": staged_build.line_gate(BAND, CENTER, LENGTH, STACK["er"]),
         "note": "30 mm line; reuse the solved line50 of wk35_ladder_01 with register"},
        {"id": "line50_long", "kind": "line", "requires": ["line50"], "note": "50 mm line, same width and ports",
         "gate": {"band_ghz": BAND, "center_ghz": CENTER, "checks": [
             {"metric": "reflection_db", "ports": [1, 2], "max": -20.0},
             {"metric": "multiline_eps_eff", "reference_stage": "line50", "delta_length_mm": LONG - LENGTH,
              "er_max": STACK["er"], "min": 1.0}]}},
    ]}


SPECS = {PLAN: spec, PAIR_PLAN: pair_spec}
JOBS = {
    "line50_long": lambda: ("planar_candidate", line_payload("line50_long", 1.7, LONG)),
    "line50": lambda: ("planar_candidate", line_payload("line50", 1.7)),
    "line_arm": lambda: ("planar_candidate", line_payload("line_arm", 0.9)),
    "unit": lambda: ("wilkinson", {"ir": wilkinson.dimensioned_ir(), "max_repairs": 0}),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("create", "submit", "settle", "status", "handoff", "register"))
    parser.add_argument("stage", nargs="?")
    parser.add_argument("--plan", choices=tuple(SPECS), default=PLAN)
    parser.add_argument("--request-id")
    parser.add_argument("--from-plan", help="register: reuse the passed evidence of this stage in another plan")
    args = parser.parse_args()
    PLAN = args.plan
    spec = SPECS[PLAN]
    if args.action == "create":
        out = staged_build.create_plan(PLAN, spec())
    elif args.action == "status":
        out = staged_build.status(PLAN)
    elif args.action == "submit":
        kind, payload = JOBS[args.stage]()
        out = staged_build.submit_stage(PLAN, args.stage, kind, payload, args.request_id or f"{PLAN}_{args.stage}_1")
    elif args.action == "settle":
        out = staged_build.settle_stage(PLAN, args.stage)
    elif args.action == "register":
        source = staged_build.load_plan(args.from_plan)["stages"][args.stage]["attempts"][-1]
        out = staged_build.register_external(PLAN, args.stage, source["model"], source["touchstone"],
                                             source["convergence_file"])
    else:
        out = staged_build.handoff(PLAN, args.stage)
    print(json.dumps(out, ensure_ascii=False, indent=2))
