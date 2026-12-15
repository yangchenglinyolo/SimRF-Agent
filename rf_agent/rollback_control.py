"""Replay the stage-six controlled fault under two delivery rules."""
import json
from datetime import datetime, timezone
from pathlib import Path

from rf_agent import feedback_loop as feedback
from rf_agent.records import read_feedback


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def evidence(snapshot):
    directory = Path(snapshot["run_dir"])
    report = read_feedback("rf:" + snapshot["run_id"], snapshot["geometry_ir"]["design_id"])
    require(report["metrics"] == snapshot["metrics"] and report["pvs"] == snapshot["pvs"]
            and report["all_constraints_passed"] == snapshot["passed"], "Registered feedback disagrees")
    objects = {}
    for name in ("DesignSpec", "GeometrySpec", "SimulationResult", "FeedbackReport"):
        path = directory / "records" / (name + ".json")
        obj = feedback.read_json(path)
        objects[name] = {"id": obj["id"], "path": str(path), "sha256": feedback.digest(path)}
    return {"run_id": snapshot["run_id"], **snapshot["evidence"], "four_objects": objects,
            "data_source": report["data_origin"], "protocol": report["metric_protocol"],
            "pvs": report["pvs"], "metrics": report["metrics"], "all_constraints_passed": snapshot["passed"]}


def replay():
    folder = feedback.ARCHIVE / "feedback" / "pvda_gate6"
    journal = folder / "trajectory.json"
    trace = feedback.read_json(journal)
    archived_outcome = feedback.verify_trajectory(journal)
    require(archived_outcome == feedback.read_json(folder / "verification.json"), "Stage-six verification differs")
    first = trace["events"][0]
    require(first["type"] == "controlled_fault" and first["parent_run"] == "baseline_002"
            and first["run_id"] == "pvda_gate6_fault", "Unexpected stage-six intervention")
    before, after = (feedback.inspect_run(feedback.ARCHIVE / key)
                     for key in [first["parent_run"], first["run_id"]])
    proposal = first["proposal"]
    require(proposal["expected_response"] == "lower full-band PVS" and first["fault_observed"] is True,
            "Expected pre-solve fault target and confirmed observation")
    feedback.verify_intervention(before, after, proposal)
    comparison = feedback.compare(before, after)
    require(comparison == first["comparison"] and comparison["decision"] == "rollback"
            and after["pvs"] < before["pvs"], "The intervention failed to trigger the documented rollback")
    return {
        "schema": "rf_rollback_control.v1", "study_type": "post-hoc mechanism replay",
        "included_in_main_six_arm_experiment": False, "additional_hfss_solves": 0,
        "interpretation": "This intentionally degrading intervention exercises delivery logic. "
                          "The replay does not estimate an incremental benefit in the six-arm experiment.",
        "source": {"stage": 6, "workflow": trace["workflow_id"], "event_index": 0,
                   "trajectory_path": str(journal), "trajectory_sha256": feedback.digest(journal),
                   "verification_path": str(folder / "verification.json"),
                   "verification_sha256": feedback.digest(folder / "verification.json")},
        "original_fault": {
            "pre_solve_candidate": proposal, "recording_method": "Stage-six solve_one writes proposal to trajectory "
                "before calling build_and_solve, then updates the event with the result. The final journal is retained.",
            "status": first["status"], "observed": first["fault_observed"],
            "original_workflow_disposition": "Stage six deliberately adopted the fault as the starting point for repair."},
        "baseline": evidence(before), "intervention": evidence(after),
        "protocol_path": str(feedback.PROTOCOL), "protocol_sha256": before["protocol_sha256"],
        "comparison": comparison,
        "delivery_policies": {
            "precommitted": {"rule": "Deliver proposed candidate regardless of subsequent scores.",
                             "selected_run": after["run_id"], "selected_pvs": after["pvs"]},
            "active_verification": {"rule": trace["acceptance_rule"], "decision": comparison["decision"],
                                    "selected_run": before["run_id"], "selected_pvs": before["pvs"]}},
        "verified": True,
    }


if __name__ == "__main__":
    result = replay()
    destination = feedback.ARCHIVE / "feedback" / "pvda_gate6" / "rollback_control.json"
    if destination.exists():
        saved = feedback.read_json(destination)
        saved.pop("verified_utc")
        require(saved == result, "Archived replay disagrees with fresh recomputation")
    else:
        result["verified_utc"] = datetime.now(timezone.utc).isoformat()
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"PASS: {destination}")
