"""Offline regression checks for SRW v4 fixes (Opus 5.5 P0/P1 findings, Tier-1 wiring, v4_02 plan)."""
import json
from pathlib import Path
from unittest.mock import patch

from paper.naacl2027_srw import analyze_matrix_v4, run_matrix_v4
from rf_agent import jobs
from rf_agent.evidence_reliability import parse_touchstone

ROOT = Path(__file__).resolve().parents[1]


def test_effective_handles_full_pass_surplus_tradeoffs_and_guards():
    assert run_matrix_v4.effective(
        {"band_RL_db": 0.852, "band_iso_db": 1.331, "band_balance_db": -2.318, "band_phase_deg": 1.739},
        {"band_RL_db": 1.536, "band_iso_db": 0.899, "band_balance_db": 0.069, "band_phase_deg": 3.247},
        "band_balance_db",
    ) is True
    assert run_matrix_v4.effective(
        {"low_RL_db": 7.103, "low_iso_db": 15.353, "low_balance_db": -1.515, "low_phase_deg": 4.644,
         "high_RL_db": 3.389, "high_iso_db": 12.942, "high_balance_db": -2.281, "high_phase_deg": 3.536},
        {"low_RL_db": 10.884, "low_iso_db": 12.737, "low_balance_db": 0.203, "low_phase_deg": 4.170,
         "high_RL_db": 7.257, "high_iso_db": 14.090, "high_balance_db": 0.409, "high_phase_deg": 3.071},
        "high_balance_db",
    ) is True
    assert run_matrix_v4.effective({"band_RL_db": 0.5, "band_iso_db": -2.0}, {"band_RL_db": -0.1, "band_iso_db": -1.0}, "band_iso_db") is False
    assert run_matrix_v4.effective({"band_RL_db": -1.0, "band_iso_db": -2.0}, {"band_RL_db": -1.4, "band_iso_db": -1.0}, "band_iso_db") is False
    assert run_matrix_v4.effective({"band_RL_db": 5.0, "band_iso_db": -2.0}, {"band_RL_db": 3.5, "band_iso_db": -1.0}, "band_iso_db") is True


def test_plan_v4_02_scope_prefix_and_analyze_report():
    plan_v2 = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_02.json").read_bytes())
    plan_v3 = {**plan_v2, "plan_id": "srw_v4_complexity_03"}
    assert plan_v2["plan_id"] == "srw_v4_complexity_02a"
    assert plan_v2["starts"]["wk_single_2"]["arm_end_x_mm"] == 24.5
    assert plan_v2["starts"]["wk_coupled_2"]["arm_end_x_mm"] == 24.5
    p1 = run_matrix_v4._scope_prefix({"plan_id": "srw_v4_complexity_01"})
    p2 = run_matrix_v4._scope_prefix(plan_v2)
    p3 = run_matrix_v4._scope_prefix(plan_v3)
    assert p1 == "v4" and p2 != p1 and p2 != p3

    summary_path = ROOT / "runs/srw_v4_complexity_01/summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_bytes())
        md = analyze_matrix_v4.report(summary)
        assert "## 汇总对照" in md and "p=" in md and "重试 A/B" in md


def test_infra_failure_narrow_markers_and_measure_rejection(tmp_path):
    # Timed_out is NOT retried automatically (p02 already at 7200s); bare "terminated" without AEDT context is NOT retried.
    assert run_matrix_v4._is_infra_failure({"state": "timed_out"}) is False
    assert run_matrix_v4._is_infra_failure({"state": "interrupted"}) is True
    d1 = tmp_path / "j1"
    d1.mkdir()
    (d1 / "stderr.log").write_text("process terminated cleanly", encoding="utf-8")
    assert run_matrix_v4._is_infra_failure({"state": "failed", "job_dir": str(d1)}) is False
    d2 = tmp_path / "j2"
    d2.mkdir()
    (d2 / "stderr.log").write_text("rf_agent/model_audit.py line 46 TypeError NoneType", encoding="utf-8")
    assert run_matrix_v4._is_infra_failure({"state": "failed", "job_dir": str(d2)}) is True

    # Test step() catches measure() ValueError as rejected_invalid instead of throwing out to main()
    plan = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_02.json").read_bytes())
    out = tmp_path / "srw_out"
    prefix = run_matrix_v4._scope_prefix(plan)
    scope = f"{prefix}_bl_single_1_opus_B"
    (out / scope).mkdir(parents=True)
    (out / scope / "trajectory.json").write_text(json.dumps({
        "start": "bl_single_1", "model": plan["routes"][0], "arm": "B", "scope": scope,
        "steps": [{"job": "j_step1", "decision": {"target": "band_RL_db", "prediction": "up", "rationale": "r", "edit": {"arm_length_mm": 14.0}}, "exchange": "x.json"}]
    }), encoding="utf-8")
    base_dir = tmp_path / "arch_base"
    base_dir.mkdir()
    fake_result = tmp_path / "res.json"
    fake_result.write_text(json.dumps({"archive_dir": str(base_dir)}), encoding="utf-8")
    fake_sha = run_matrix_v4.sha256_file(fake_result)

    def fake_get_job(jid, tool_scope=None):
        return {"id": jid, "kind": "build", "state": "completed", "result_path": str(fake_result), "result_sha256": fake_sha}

    calls = {"n": 0}
    fake_ir = {"revision": 1, "topology": "single_section_microstrip_branchline", "parameters": {"shunt_width_mm": 0.8, "series_width_mm": 2.1, "arm_length_mm": 13.9, "feed_width_mm": 0.8, "feed_length_mm": 26.0}}
    def fake_measure(fam, arch):
        calls["n"] += 1
        if calls["n"] == 1:
            return fake_ir, {"freqs_ghz": [3.5], "S": [[[0]]]}, {"band_RL_db": 1.0, "band_iso_db": 1.0, "band_balance_db": 1.0, "band_phase_deg": 1.0}, {}
        if calls["n"] == 2:
            return fake_ir, {"freqs_ghz": [3.5], "S": [[[0]]]}, {"band_RL_db": -1.0, "band_iso_db": 1.0, "band_balance_db": 1.0, "band_phase_deg": 1.0}, {}
        raise ValueError("Unconverged")

    with patch.object(jobs, "get_job", side_effect=fake_get_job), \
         patch.object(run_matrix_v4, "measure", side_effect=fake_measure), \
         patch.object(run_matrix_v4, "model_input", return_value={"stub": True}), \
         patch.object(run_matrix_v4.exchange_log, "chat", return_value={"choices": [{"message": {"content": json.dumps({"target": "band_RL_db", "prediction": "ok", "rationale": "ok", "edit": {"arm_length_mm": 14.2}})}}]}), \
         patch.object(jobs, "submit_job", return_value={"id": "j_step2"}):
        res = run_matrix_v4.step("bl_single_1", "opus", "B", plan=plan, base={"bl_single_1": "j_qual"}, out=out, models={"opus": plan["routes"][0]})
    assert res == "submitted"
    saved = json.loads((out / scope / "trajectory.json").read_bytes())
    assert saved["steps"][0]["state"] == "rejected_invalid" and saved["steps"][0]["rejection_reason"] == "Unconverged"


def test_real_v4_touchstones_arm_b_model_input_alignment():
    root_v1 = ROOT / "runs/srw_v4_complexity_01"
    if not (root_v1 / "summary.json").exists():
        return
    plan_v2 = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_02.json").read_bytes())
    for fam, tname in [("wk", "v4_wk_single_1_opus_B"), ("bl", "v4_bl_single_2_opus_B"), ("p02", "v4_p02_single_1_opus_B")]:
        t = json.loads((root_v1 / tname / "trajectory.json").read_bytes())
        ts_path = Path(t["baseline"]["evidence"]["touchstone_path"])
        ir = json.loads((ts_path.parent / "geometry_ir.json").read_bytes())
        ts = parse_touchstone(ts_path)
        inp = run_matrix_v4.model_input(fam, ir, ts, t["baseline"]["margins"], "B", [], plan=plan_v2)
        for card in inp["tier1"]:
            assert "port_side_match" not in card
            if fam in ("bl", "p02"):
                assert [r["port"] for r in card["reflection"]] == [1]
            if fam == "p02":
                assert card["samples_in_band"] == 1
                assert "scaling_candidate" not in card
        if fam == "p02":
            assert "tier1_dual_band" in inp and "bands" in inp["tier1_dual_band"]


def test_siw_family_measure_candidate_and_tier1_wiring():
    plan_fast = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_fast_01.json").read_bytes())
    assert plan_fast["plan_id"] == "srw_v4_fast_01"
    ref_dir = ROOT / plan_fast["references"]["siw"]
    ir, ts, m, _ = run_matrix_v4.measure("siw", ref_dir)
    assert min(m.values()) > 0
    inp = run_matrix_v4.model_input("siw", ir, ts, m, "B", [], plan=plan_fast)
    assert len(inp["tier1"]) == 1
    assert [r["port"] for r in inp["tier1"][0]["reflection"]] == [1, 2, 3, 4]
    assert "port_side_match" not in inp["tier1"][0]
    kind, payload = run_matrix_v4.candidate("siw", ir, {"l_ap_mm": 7.5}, "test_siw", "n1", plan=plan_fast)
    assert kind == "m4_trial" and payload["parameter_overrides"]["l_ap_mm"] == 7.5
