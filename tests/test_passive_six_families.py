"""Tests for parameterized 2.4 GHz passive families, 8 new HFSS solves, and 6-family L1 benchmark."""

import json
from pathlib import Path
import pytest

from rf_agent.eval_harness import CONDITIONS, render_condition_prompt
from rf_agent.evidence_reliability import ROOT, check_physical_validity, parse_touchstone
from rf_agent.fault_injection import assert_no_ground_truth_leakage, build_l1_six_family_dataset
from rf_agent.passive_families import (
    ARCHIVE_ROOT,
    FAULT_CASES,
    coupled_bpf_layout,
    stepped_lpf_layout,
    stub_matching_layout,
    two_section_layout,
)


def test_parameterized_layouts_reproduce_archived_nominals():
    p26 = ROOT / "runs/rf_agent/passive-designs-20261126"

    om_layout, _ = stub_matching_layout("open_match", stub_length_mm=6.9, line_d_mm=25.8, stub_width_mm=1.6, short_via=False)
    assert om_layout == json.loads((p26 / "open_match/layout.json").read_text(encoding="utf-8-sig"))

    sm_layout, _ = stub_matching_layout("short_match", stub_length_mm=11.2, line_d_mm=11.4, stub_width_mm=1.6, short_via=True)
    sm_expected = json.loads((p26 / "short_match/layout.json").read_text(encoding="utf-8-sig"))
    assert sm_layout["nets"] == sm_expected["nets"]
    assert sm_layout["ports"] == sm_expected["ports"]
    assert sm_layout["via"] == pytest.approx(sm_expected["via"], abs=1e-9)

    ts_layout, _ = two_section_layout("two_section", sec1_length_mm=18.7, sec1_width_mm=1.3, sec2_length_mm=19.1, sec2_width_mm=0.7)
    assert ts_layout == json.loads((p26 / "two_section/layout.json").read_text(encoding="utf-8-sig"))

    lpf_layout, _ = stepped_lpf_layout("stepped_lpf", cap_length_mm=7.8, cap_width_mm=4.7, ind_width_mm=0.5)
    assert lpf_layout == json.loads((p26 / "stepped_lpf/layout.json").read_text(encoding="utf-8-sig"))

    bpf_raw, _ = coupled_bpf_layout("coupled_bpf", resonator_length_mm=37.0, coupling_gap_mm=0.3)
    assert bpf_raw["nets"] == json.loads((p26 / "coupled_bpf/layout.json").read_text(encoding="utf-8-sig"))["nets"]

    bpf_tuned, _ = coupled_bpf_layout("coupled_bpf_tuned", resonator_length_mm=39.8, coupling_gap_mm=0.3)
    assert bpf_tuned["nets"] == json.loads((p26 / "coupled_bpf_tuned/layout.json").read_text(encoding="utf-8-sig"))["nets"]

    with pytest.raises(ValueError, match="0.1 mm grid"):
        stub_matching_layout("bad", stub_length_mm=6.95)


def test_all_eight_new_hfss_fault_solves_valid_and_converged():
    for case_id, family_id, _ in FAULT_CASES:
        ev_path = ARCHIVE_ROOT / case_id / "evidence.json"
        assert ev_path.is_file(), f"Missing solved archive for {case_id}"
        ev = json.loads(ev_path.read_text(encoding="utf-8-sig"))
        assert ev["status"] == "SOLVED"
        assert ev["convergence"]["gate_passed"] is True
        ts = parse_touchstone(Path(ev["touchstone_path"]), n_ports=2)
        phys = check_physical_validity(ts, reciprocal=True)
        assert phys["valid"] is True


def test_six_family_l1_benchmark_18_tasks_isolated_and_faults_fail(tmp_path: Path):
    ds_dir = tmp_path / "l1_six_family_v1"
    summary = build_l1_six_family_dataset(ds_dir)
    assert summary["task_count"] == 18

    for tid in ("SM-DEV-001", "TS-DEV-001", "LPF-DEV-001", "BPF-DEV-001", "BPF-DEV-002"):
        bundle = json.loads((ds_dir / f"agent_tasks/{tid}.json").read_text(encoding="utf-8-sig"))
        assert bundle["baseline_metrics"]["all_constraints_passed"] is False

    for tid in ("SM-DEV-002", "TS-DEV-002", "LPF-DEV-002", "BPF-DEV-003"):
        bundle = json.loads((ds_dir / f"agent_tasks/{tid}.json").read_text(encoding="utf-8-sig"))
        assert bundle["baseline_metrics"]["all_constraints_passed"] is True

    for task_file in sorted((ds_dir / "agent_tasks").glob("*.json")):
        bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        assert_no_ground_truth_leakage(bundle)
        for cond in CONDITIONS:
            rendered = render_condition_prompt(bundle, cond)
            assert rendered["prompt_char_length"] > 0


def test_m2_diagnosis_passes_all_18_tasks_across_six_families(tmp_path: Path):
    from rf_agent.m2_diagnosis import evaluate_pilot_traces, run_m2_diagnosis

    ds_dir = tmp_path / "l1_six_family_v1"
    build_l1_six_family_dataset(ds_dir)
    traces = []
    for task_file in sorted((ds_dir / "agent_tasks").glob("*.json")):
        bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        replay = json.loads((ds_dir / "replay_store" / f"{bundle['task_id']}_replay.json").read_text(encoding="utf-8-sig"))
        traces.append(run_m2_diagnosis(bundle, replay))
    ev = evaluate_pilot_traces(ds_dir, traces)
    assert ev["total_tasks"] == 18
    assert ev["passed_tasks"] == 18


def test_m2_hypothesis_replenishment_on_total_elimination():
    from rf_agent.m2_diagnosis import HypothesisGenerator

    gen = HypothesisGenerator()
    extras = gen.propose_fallback({"H_len", "H_imp", "H_feed"})
    assert len(extras) == 1
    assert extras[0]["hypothesis_id"] == "H_unmodeled_parasitic"
    assert gen.propose_fallback({"H_len", "H_unmodeled_parasitic"}) == []
