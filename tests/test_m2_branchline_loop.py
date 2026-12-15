"""End-to-end tests for branch-line fault injection isolation and the 6-module M2 diagnosis loop."""

import copy
import json
from pathlib import Path
import pytest

from rf_agent.evidence_reliability import ROOT
from rf_agent.fault_injection import assert_no_ground_truth_leakage, build_branchline_pilot_dataset
from rf_agent.m2_diagnosis import PhysicsVerifier, evaluate_pilot_traces, run_m1_assessment, run_m2_diagnosis


def test_fault_injection_isolation_and_schema(tmp_path: Path):
    ds_dir = tmp_path / "branchline_pilot_v1"
    summary = build_branchline_pilot_dataset(ds_dir)
    assert summary["task_count"] == 5
    assert (ds_dir / "evaluator_only/manifest.json").is_file()

    for task_file in sorted((ds_dir / "agent_tasks").glob("*.json")):
        bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        assert_no_ground_truth_leakage(bundle)
        assert "ground_truth" not in json.dumps(bundle)


def test_prediction_registry_tamper_detection(tmp_path: Path):
    ds_dir = tmp_path / "branchline_pilot_v1"
    build_branchline_pilot_dataset(ds_dir)
    bundle = json.loads((ds_dir / "agent_tasks/BL-DEV-001.json").read_text(encoding="utf-8-sig"))
    replay = json.loads((ds_dir / "replay_store/BL-DEV-001_replay.json").read_text(encoding="utf-8-sig"))

    trace = run_m2_diagnosis(bundle, replay)
    tampered_pred = copy.deepcopy(trace["frozen_predictions"][0])
    tampered_pred["direction"] = "no_change" if tampered_pred["direction"] != "no_change" else "increase"

    m1 = run_m1_assessment(bundle, replay)
    verifier = PhysicsVerifier()
    with pytest.raises(ValueError, match="hash mismatch"):
        verifier.verify(
            bundle["permitted_interventions"][0],
            [tampered_pred],
            m1,
            replay,
            bundle["empirical_tolerances"],
        )


def test_m2_closed_loop_on_five_real_hfss_tasks(tmp_path: Path):
    ds_dir = tmp_path / "branchline_pilot_v1"
    build_branchline_pilot_dataset(ds_dir)

    m2_proto = json.loads((ROOT / "benchmarks/protocol/m2_diagnosis_v1.json").read_text(encoding="utf-8-sig"))
    required_trace_keys = set(m2_proto["loop_trace_required_fields"])

    traces = []
    by_id = {}
    for tid in ("BL-DEV-001", "BL-DEV-002", "BL-DEV-003", "BL-DEV-004", "BL-DEV-005"):
        bundle = json.loads((ds_dir / f"agent_tasks/{tid}.json").read_text(encoding="utf-8-sig"))
        replay = json.loads((ds_dir / f"replay_store/{tid}_replay.json").read_text(encoding="utf-8-sig"))
        trace = run_m2_diagnosis(bundle, replay)
        assert required_trace_keys <= set(trace.keys())
        traces.append(trace)
        by_id[tid] = trace

    assert by_id["BL-DEV-001"]["final_diagnosis_status"] == "diagnosed_unique"
    assert [h["hypothesis_id"] for h in by_id["BL-DEV-001"]["surviving_hypotheses"]] == ["H_len"]
    assert 1 <= by_id["BL-DEV-001"]["budget_spent"] <= 3
    assert by_id["BL-DEV-001"]["abstained"] is False

    assert by_id["BL-DEV-002"]["final_diagnosis_status"] == "diagnosed_unique"
    assert [h["hypothesis_id"] for h in by_id["BL-DEV-002"]["surviving_hypotheses"]] == ["H_imp"]
    assert 1 <= by_id["BL-DEV-002"]["budget_spent"] <= 3
    assert by_id["BL-DEV-002"]["abstained"] is False

    assert by_id["BL-DEV-003"]["final_diagnosis_status"] == "no_fault_confirmed"
    assert by_id["BL-DEV-003"]["budget_spent"] == 0
    assert by_id["BL-DEV-003"]["abstained"] is False

    assert by_id["BL-DEV-004"]["final_diagnosis_status"] == "blocked_invalid_evidence"
    assert by_id["BL-DEV-004"]["budget_spent"] == 0
    assert by_id["BL-DEV-004"]["abstained"] is True

    assert by_id["BL-DEV-005"]["final_diagnosis_status"] == "unresolved_competing_hypotheses"
    assert by_id["BL-DEV-005"]["budget_spent"] == 0
    assert by_id["BL-DEV-005"]["abstained"] is True
    assert len(by_id["BL-DEV-005"]["surviving_hypotheses"]) >= 2

    ev = evaluate_pilot_traces(ds_dir, traces)
    assert ev["passed_tasks"] == 5
    assert ev["total_tasks"] == 5
