"""Single-parameter HFSS feedback using the existing three-port Wilkinson task."""
from copy import deepcopy
from pathlib import Path

from tools.agent import design, dual_loop
from . import builder, feedback_loop
from .device_metrics import read_hfss_touchstone


def observation(report):
    metrics = {m["metric"]: {**m, "passed": m["status"] == "PASS"} for m in report["metrics"]}
    points = read_hfss_touchstone(report["touchstone_path"], expected_ports=3,
                                  expected_sha256=report["touchstone_sha256"]).points
    peak = min(points, key=lambda p: abs(p.s[1][2]))
    return {"status": "PASS" if report["passed"] else "FAIL", "raw_metrics": metrics,
            "nulls": {"isolation_null_GHz": peak.freq_ghz, "isolation_null_at_edge": peak in (points[0], points[-1])}}


def run_design(job_id, max_repairs, job_dir, geometry=None, baseline_run_id=None):
    from . import wilkinson
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError("Expected a nonnegative integer repair budget")
    if geometry is not None and baseline_run_id is not None:
        raise ValueError("Use either a Wilkinson Geometry IR or an archived run")
    task = feedback_loop.read_json(builder.ROOT / "benchmarks/tasks/divider_3p5_wilkinson.json")
    hard = [name for name, role in task["roles"].items() if role == "hard"]
    def solve(candidate, run_id):
        return wilkinson.build_and_solve(candidate, run_id)
    run_id = baseline_run_id or job_id + "_seed"
    trace = {"status": "running", "device": "wilkinson", "initial_run": run_id, "run_id": None, "decisions": [],
             "skipped_proposals": [], "attempts": [], "repair_solves": 0,
             "max_repairs": max_repairs, "all_constraints_passed": None}
    folder = Path(job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "wilkinson_trajectory.json"
    if baseline_run_id is None:
        ir = wilkinson.dimensioned_ir() if geometry is None else geometry
        wilkinson.validate_ir(ir)
        current = feedback_loop.solve_candidate(solve, ir, run_id, trace, journal)
    else:
        current = wilkinson.inspect_run(run_id)
        ir = current["geometry_ir"]
    trace.update(run_id=run_id, all_constraints_passed=current["passed"])
    feedback_loop.save(journal, trace)
    seen = {tuple(sorted(ir["parameters"].items()))}
    revision = ir["revision"]
    for idx in range(1, max_repairs + 1):
        if current["passed"]:
            break
        before = observation(current)
        options = dual_loop.intervention_proposals(before, design.merge_known(ir["parameters"]), [])
        for option in options:
            key = option["parameter"]
            if key not in ir["parameters"]:
                continue
            trial = deepcopy(ir)
            trial["parameters"][key] = round(option["value"], 1)
            trial["revision"] = revision + 1
            signature = tuple(sorted(trial["parameters"].items()))
            if signature in seen:
                continue
            seen.add(signature)
            try:
                wilkinson.validate_ir(trial)
            except ValueError as error:
                trace["skipped_proposals"].append({"parent_run": trace["run_id"], "parameter": key,
                                                  "new_mm": trial["parameters"][key], "reason": str(error)})
                feedback_loop.save(journal, trace)
                continue
            break
        else:
            break
        new_id = job_id + f"_r{idx}"
        result = feedback_loop.solve_candidate(solve, trial, new_id, trace, journal,
                                               parent_run=trace["run_id"], proposal=option)
        revision = trial["revision"]
        after = observation(result)
        old_score = dual_loop.score(before, task)
        new_score = dual_loop.score(after, task)
        if old_score is None or new_score is None:
            raise ValueError("Incomplete three-port evaluation cannot be used to rank the trial")
        lost = feedback_loop.newly_failed_metrics(
            {name: before["raw_metrics"][name]["passed"] for name in hard},
            {name: after["raw_metrics"][name]["passed"] for name in hard},
        )
        accepted = new_score < old_score and not lost
        trace["decisions"].append({"parent_run": trace["run_id"], "candidate_run": new_id,
                                   "proposal": {"parameter": key, "old_mm": ir["parameters"][key],
                                                "new_mm": trial["parameters"][key], "hypothesis": option["hypothesis_id"]},
                                   "decision": "accept" if accepted else "rollback",
                                   "newly_failed_metrics": lost,
                                   "native_score_before": old_score, "native_score_after": new_score,
                                   "model": result["model_path"], "touchstone": result["touchstone_path"],
                                   "candidate_evidence": result.get("artifacts", {})})
        if accepted:
            current, ir, trace["run_id"] = result, trial, new_id
        trace.update(repair_solves=idx, all_constraints_passed=current["passed"])
        feedback_loop.save(journal, trace)
    trace.update(status="completed", trajectory_path=str(journal), model=current["model_path"], touchstone=current["touchstone_path"])
    feedback_loop.save(journal, trace)
    return trace
