"""Tests for the unified M1-M4 closed-loop packet, P0/P1 audit fixes, and 3-arm runner."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from paper.naacl2027_srw import analyze_matrix_v4, run_matrix_v4
from rf_agent import m1_m4_tools as m
from rf_agent import m3_coopt_and_routing as m3
from rf_agent.devices_v4.batch2_mmwave import mmw_28g_siw_bpf_v4_layout
from rf_agent.devices_v4.common_v4 import dry_check_layout
from rf_agent.m1_m4_closed_loop import build_m1_m4_closed_loop_brief, validate_m4_candidate_preflight
from rf_agent.tool_abstention import ABSTAIN

ROOT = Path(__file__).resolve().parents[1]


def test_dry_check_layout_tolerates_float_dust_and_catches_real_disconnect():
    # Exact reproduction of bpf_coupled_1 + taper_len_mm=2.4 where x0+dx had 2e-15 mm float dust
    params = {
        "a_siw_mm": 5.4,
        "cav1_len_mm": 4.6,
        "cav2_len_mm": 5.0,
        "iris_ext_y_mm": 1.7,
        "iris_int_y_mm": 1.0,
        "taper_len_mm": 2.4,
        "taper_w_mm": 1.8,
        "w50_mm": 0.8,
        "feed_len_mm": 1.5,
    }
    lay = mmw_28g_siw_bpf_v4_layout(params)
    res = dry_check_layout(lay, case_id="mmw_28g_siw_bpf_v4_taper2p4")
    assert res["ok"] is True

    # Real 1.0 mm disconnect must still fail
    broken = {
        "board_mm": [0.0, -5.0, 20.0, 5.0],
        "rects": [[0.0, -0.5, 5.0, 1.0], [6.0, -0.5, 5.0, 1.0]],
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [],
    }
    with pytest.raises(ValueError, match="min_gap_mm=1.0000"):
        dry_check_layout(broken, case_id="broken")


def test_adaptive_m2_step_size_and_duplicate_rollback_guard():
    # Severe detuning (pvs=0.15) proposes larger step than fine trim (pvs=0.85)
    hyps = [{"hypothesis_id": "H_ap", "suspected_parameters": ["w_coup_mm"]}]
    verifs = [{"hypothesis_id": "H_ap", "classification": "not_tested"}]
    cur = {"w_coup_mm": 11.8}
    severe = m3._propose_trial_overrides(None, hyps, verifs, [], target_hypothesis_id="H_ap", current_params=cur, grid_mm=0.1, baseline_pvs=0.15)
    fine = m3._propose_trial_overrides(None, hyps, verifs, [], target_hypothesis_id="H_ap", current_params=cur, grid_mm=0.1, baseline_pvs=0.85)
    assert severe is not None and fine is not None
    assert abs(severe["parameter_overrides"]["w_coup_mm"] - 11.8) >= 0.2 - 1e-9
    assert abs(fine["parameter_overrides"]["w_coup_mm"] - 11.8) == pytest.approx(0.1)

    # Duplicate-state guard rejects pure rollback to baseline on Arm C, allows combined forward edit
    plan = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_m1m4_hard_01.json").read_bytes())
    ir_siw = json.loads((ROOT / plan["references"]["siw"] / "geometry_ir.json").read_bytes())
    base_p = {**ir_siw["parameters"], "l_ap_mm": 7.4}
    step1_p = {**ir_siw["parameters"], "l_ap_mm": 7.8}
    ir_cur = {**ir_siw, "parameters": step1_p}
    base_sig = tuple(round(float(base_p[p]), 6) for p in run_matrix_v4.EDITABLE["siw"])
    step1_sig = tuple(round(float(step1_p[p]), 6) for p in run_matrix_v4.EDITABLE["siw"])
    with pytest.raises(ValueError, match="Duplicate geometry"):
        run_matrix_v4.candidate("siw", ir_cur, {"l_ap_mm": 7.4}, "t", "n2", plan=plan, arm="C", seen_states={base_sig, step1_sig})
    kind, _ = run_matrix_v4.candidate("siw", ir_cur, {"l_ap_mm": 7.4, "a_wg_mm": 5.4}, "t", "n2", plan=plan, arm="C", seen_states={base_sig, step1_sig})
    assert kind == "m4_trial"


def test_m1_validity_gate_string_substrate_and_unaudited_policy():
    bl_arch = ROOT / "runs/rf_agent/j_e474ce6763394930a1"
    if bl_arch.is_dir():
        g_bl = m.m1_validity_gate(archive_dir=bl_arch, require_3d_audit=False)
        assert g_bl["module"] == "M1_validity_gate"
        assert g_bl["engineering_diagnostics"]["dfm"]["substrate"] is not None

    fast_traj = ROOT / "runs/srw_v4_fast_01/v4_a51102_siw_coupled_2_opus_B/trajectory.json"
    if fast_traj.is_file():
        traj = json.loads(fast_traj.read_bytes())
        siw_arch = Path(traj["baseline"]["evidence"]["touchstone_path"]).parent
        strict = m.m1_validity_gate(device_id="mmw_28g_siw_coupler_v4", archive_dir=siw_arch)
        assert strict["gate_verdict"] == "INVALID_UNKNOWN"
        unlocked = m.m1_validity_gate(device_id="mmw_28g_siw_coupler_v4", archive_dir=siw_arch, require_3d_audit=False)
        assert unlocked["gate_verdict"] == "VALID_FAIL_UNAUDITED"
        assert unlocked["ready_for_acceptance"] is False
        assert unlocked["model_validity"]["checks"]["geometry_3d_audit"] == "SKIPPED_BY_POLICY"


def test_closed_loop_brief_and_p0_p1_fixes_across_bl_siw_bpf():
    plan = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_m1m4_hard_01.json").read_bytes())

    # 1) BPF reference passes measure(), respects 0.1 mm grid override, marks M4 unverified, < 20KB
    bpf_ref = ROOT / plan["references"]["bpf"]
    ir_bpf, ts_bpf, m_bpf, _ = run_matrix_v4.measure("bpf", bpf_ref)
    assert min(m_bpf.values()) > 0
    inp_bpf = run_matrix_v4.model_input(
        "bpf", ir_bpf, ts_bpf, m_bpf, "C", [],
        plan=plan, arch_dir=bpf_ref, baseline_arch=bpf_ref,
        baseline_params=ir_bpf["parameters"], baseline_margins=m_bpf, steps=[],
    )
    pkt_bpf = inp_bpf["m1_m4_closed_loop"]
    guidance_bpf = pkt_bpf["closed_loop_guidance"]
    assert isinstance(guidance_bpf, list) and len(guidance_bpf) >= 5
    joined_g = "\n".join(guidance_bpf)
    for prefix in ("[M1", "[M2", "[Idea 1", "[Idea 4", "[M3/M4"):
        assert prefix in joined_g
    vf_poles = pkt_bpf["m1"]["physics_reduction"]["vector_fitting"]["poles"]
    if len(vf_poles) >= 2:
        qs = [float(p.get("q_loaded") or 0.0) for p in vf_poles]
        assert qs == sorted(qs, reverse=True)
    assert pkt_bpf["m1"]["validity"]["gate_verdict"] == "VALID_PASS_UNAUDITED"
    assert pkt_bpf["m2"]["m4_routing"]["decision_token"] != "BLOCK_L0_INVALID"
    assert pkt_bpf["m3_and_idea1_gates"]["tier1_gated"][0]["tool_gates"]["gates"]["port_side_match"]["decision"] == ABSTAIN
    assert pkt_bpf["m4_realizability"]["circuit_level_prediction_unverified_by_hfss"] is True
    assert pkt_bpf["m4_realizability"]["grid_mm"] == 0.1
    assert pkt_bpf["m4_realizability"]["dfm_passed"] is True
    assert pkt_bpf["m4_realizability"]["presolve_physics"]["w_theory_mm"] is not None
    assert "violations" in pkt_bpf["m4_realizability"]["presolve_physics"]
    assert pkt_bpf["idea4_episodic_memory"]["coupled_linear_estimate"]["status"] == ABSTAIN
    assert len(json.dumps(pkt_bpf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) < 14 * 1024

    # 2) SIW sequential_parent=True & grid_mm_override=0.1 across multi-step trajectory (P1-1, P1-2)
    fast_traj = ROOT / "runs/srw_v4_fast_01/v4_a51102_siw_coupled_2_opus_B/trajectory.json"
    if fast_traj.is_file():
        traj = json.loads(fast_traj.read_bytes())
        base_arch = Path(traj["baseline"]["evidence"]["touchstone_path"]).parent
        step1_arch = Path(traj["steps"][0]["evidence"]["touchstone_path"]).parent
        step_last_arch = Path(traj["steps"][-1]["evidence"]["touchstone_path"]).parent
        ir_s, ts_s, m_s, _ = run_matrix_v4.measure("siw", step_last_arch)
        ir_b, _, m_b, _ = run_matrix_v4.measure("siw", base_arch)
        trial_archs = [Path(s["evidence"]["touchstone_path"]).parent for s in traj["steps"]]
        comps = m.compare_trial_archives(
            "mmw_28g_siw_coupler_v4",
            base_arch,
            trial_archs,
            require_3d_audit=False,
            sequential_parent=True,
        )
        assert all("trial_parameters" in c and "reference_archive_dir" in c for c in comps)
        assert any(c["is_single_variable"] for c in comps)

        inp_siw = run_matrix_v4.model_input(
            "siw", ir_s, ts_s, m_s, "C", [],
            plan=plan, arch_dir=step1_arch, baseline_arch=base_arch,
            trial_archives=[step1_arch], baseline_params=ir_b["parameters"],
            baseline_margins=m_b, steps=traj["steps"][:1],
        )
        pkt_siw = inp_siw["m1_m4_closed_loop"]
        assert pkt_siw["m1"]["validity"]["gate_verdict"] == "VALID_FAIL_UNAUDITED"
        assert "kramers_kronig" in pkt_siw["m1"]["physics_reduction"]
        assert "vector_fitting" in pkt_siw["m1"]["physics_reduction"]
        assert "tdr_impulse" in pkt_siw["m1"]["physics_reduction"]
        # GP is withheld until >=3 unique solved nodes exist
        assert "gp_surrogate" not in pkt_siw["m3_and_idea1_gates"]["coopt"]
        assert len(json.dumps(pkt_siw, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) < 8500

        if len(traj["steps"]) >= 2:
            step2_arch = Path(traj["steps"][1]["evidence"]["touchstone_path"]).parent
            ir_s2, ts_s2, m_s2, _ = run_matrix_v4.measure("siw", step2_arch)
            inp_siw3 = run_matrix_v4.model_input(
                "siw", ir_s2, ts_s2, m_s2, "C", [],
                plan=plan, arch_dir=step2_arch, baseline_arch=base_arch,
                trial_archives=[step1_arch, step2_arch], baseline_params=ir_b["parameters"],
                baseline_margins=m_b, steps=traj["steps"][:2],
            )
            pkt_siw3 = inp_siw3["m1_m4_closed_loop"]
            gp_info = pkt_siw3["m3_and_idea1_gates"]["coopt"]["gp_surrogate"]
            assert gp_info["tool"] == "tool_18_co_kriging_gp"
            assert gp_info["circuit_level_prediction_unverified_by_hfss"] is True
            seen_sigs3 = {tuple(s.values()) for s in pkt_siw3["idea4_episodic_memory"]["already_evaluated_editable_states"]}
            assert tuple(gp_info["top_candidates"][0]["params"].values()) not in seen_sigs3
            assert "±" in "\n".join(pkt_siw3["closed_loop_guidance"])

        assert pkt_siw["m4_realizability"]["grid_mm"] == 0.1
        assert pkt_siw["m4_realizability"]["presolve_physics"]["w_theory_mm"] is not None
        assert "violations" in pkt_siw["m4_realizability"]["presolve_physics"]
        assert pkt_siw["m4_realizability"]["presolve_physics"]["passed"] or pkt_siw["m4_realizability"]["presolve_physics"]["violations"]
        assert "rollback_policy" in pkt_siw["idea4_episodic_memory"]
        hint = (pkt_siw["m2"]["plan_loop"].get("next_trial_hint") or {}).get("parameter_overrides") or {}
        for v in hint.values():
            assert abs(round(v / 0.1) * 0.1 - v) < 1e-6

    # 3) P0-1 regression: bl_coupled_1 lengthening arm_length_mm MUST NOT fire premise_collapse
    bl_fast_p = ROOT / "runs/srw_v4_fast_01/v4_a51102_bl_coupled_1_sol_A/trajectory.json"
    if bl_fast_p.is_file():
        bl_t = json.loads(bl_fast_p.read_bytes())
        bl_base = Path(bl_t["baseline"]["evidence"]["touchstone_path"]).parent
        bl_step2 = Path(bl_t["steps"][1]["evidence"]["touchstone_path"]).parent
        ir_b0, _, m_b0, _ = run_matrix_v4.measure("bl", bl_base)
        ir_b2, ts_b2, m_b2, _ = run_matrix_v4.measure("bl", bl_step2)
        inp_bl1 = run_matrix_v4.model_input(
            "bl", ir_b2, ts_b2, m_b2, "C", [],
            plan=plan, arch_dir=bl_step2, baseline_arch=bl_base,
            baseline_params=ir_b0["parameters"], baseline_margins=m_b0, steps=bl_t["steps"][:2],
        )
        assert inp_bl1["m1_m4_closed_loop"]["m2"]["monotonicity_check"]["premise_collapse"] is False

    # 4) Arm C requires arch_dir (P2-4)
    with pytest.raises(ValueError, match="arch_dir"):
        run_matrix_v4.model_input("bpf", ir_bpf, ts_bpf, m_bpf, "C", [], plan=plan)


def test_hard_starts_0p1mm_preflight_symmetric_bounds_and_3arm_report():
    plan = json.loads((ROOT / "paper/naacl2027_srw/experiment_plan_v4_m1m4_hard_01.json").read_bytes())
    assert plan["arms_codes"] == "ABC"
    for fam, key_prefix in (("siw", "siw_coupled_"), ("bpf", "bpf_coupled_")):
        ref_ir = json.loads((ROOT / plan["references"][fam] / "geometry_ir.json").read_bytes())
        dev_id = run_matrix_v4.M4_DEVICE_ID[fam]
        for sname, ov in plan["starts"].items():
            if not sname.startswith(key_prefix):
                continue
            for v in ov.values():
                assert abs(round(v / 0.1) * 0.1 - v) < 1e-6, f"{sname} off 0.1 mm grid"
            merged = {**ref_ir["parameters"], **ov}
            ok, reasons = validate_m4_candidate_preflight(dev_id, merged, grid_mm=0.1)
            assert ok, f"{sname} failed preflight: {reasons}"

    # Out-of-grid and out-of-bounds rejected symmetrically for Arms A & C (P0-3, P2-7)
    ir_bpf = json.loads((ROOT / plan["references"]["bpf"] / "geometry_ir.json").read_bytes())
    with pytest.raises(ValueError, match="grid"):
        run_matrix_v4.candidate("bpf", ir_bpf, {"cav1_len_mm": 4.15}, "t", "n1", plan=plan, arm="C")
    for arm in ("A", "C"):
        with pytest.raises(ValueError, match="outside physical bounds"):
            run_matrix_v4.candidate("bpf", ir_bpf, {"iris_ext_y_mm": 2.4}, "t", "n1", plan=plan, arm=arm)

    # Report requires complete triplets, includes C in 分组明细, omits empty 复杂度交互
    synth = {
        "trajectories": [
            {"start": "bpf_coupled_1", "arm": "A", "model": "opus", "first_effective": 3, "first_pass": None, "status": "budget_exhausted", "final_worst_margin": -0.5, "best_worst_margin": -0.4},
            {"start": "bpf_coupled_1", "arm": "B", "model": "opus", "first_effective": 2, "first_pass": 4, "status": "passed", "final_worst_margin": 0.1, "best_worst_margin": 0.1},
            {"start": "bpf_coupled_1", "arm": "C", "model": "opus", "first_effective": 1, "first_pass": 2, "status": "passed", "final_worst_margin": 0.4, "best_worst_margin": 0.4},
            {"start": "bpf_coupled_2", "arm": "A", "model": "opus", "first_effective": 2, "first_pass": 4, "status": "passed", "final_worst_margin": 0.1, "best_worst_margin": 0.1},
            {"start": "bpf_coupled_2", "arm": "C", "model": "opus", "first_effective": None, "first_pass": None, "status": "brief_error", "final_worst_margin": -1.0, "best_worst_margin": -1.0},
        ]
    }
    md3 = analyze_matrix_v4.report(synth)
    assert "完整 A/B/C 三元组：1/2" in md3
    assert "缺失/未达终态区块：1" in md3
    assert "A vs C" in md3 and "B vs C" in md3 and "C−A（百分点）" in md3
    assert "## 复杂度交互" not in md3

    # Also verify 2-arm A vs C report (iter2) and legacy 2-arm A vs B
    synth_ac = {
        "trajectories": [
            {"start": "siw_coupled_1", "arm": "A", "model": "opus", "first_effective": 3, "first_pass": None, "status": "budget_exhausted", "final_worst_margin": -0.4, "best_worst_margin": -0.2},
            {"start": "siw_coupled_1", "arm": "C", "model": "opus", "first_effective": 1, "first_pass": 2, "status": "passed", "final_worst_margin": 0.3, "best_worst_margin": 0.3},
        ]
    }
    md_ac = analyze_matrix_v4.report(synth_ac)
    assert "完整 A/C 配对：1/1" in md_ac and "k=1 (A vs C)" in md_ac and "| A | C | C−A（百分点） |" in md_ac
    assert "A vs B" not in md_ac

    fast_sum = ROOT / "runs/srw_v4_fast_01/summary.json"
    if fast_sum.is_file():
        md_ab = analyze_matrix_v4.report(json.loads(fast_sum.read_bytes()))
        assert "k=1 (A vs B)" in md_ab and "A vs C" not in md_ab


def test_symptom_aware_routing_presolve_sync_and_gateway_refusal():
    # 1) SIW symmetric RL failure prioritizes H_taper_iso and lengthens taper_len_mm (never scales down)
    siw_hyps = [
        {"hypothesis_id": "H_ap_split", "suspected_parameters": ["l_ap_mm", "w_coup_mm"]},
        {"hypothesis_id": "H_wg_width", "suspected_parameters": ["a_wg_mm"]},
        {"hypothesis_id": "H_taper_iso", "suspected_parameters": ["taper_len_mm", "taper_w_mm"]},
    ]
    siw_verifs = [{"hypothesis_id": h["hypothesis_id"], "classification": "not_tested"} for h in siw_hyps]
    siw_m1 = {
        "model_validity": {"status": "PASS"},
        "physical_consistency": {"status": "PASS"},
        "spec_compliance": {"status": "FAIL", "pvs": 0.4, "failing_metrics": ["worst_rl_db", "band_iso_db"]},
        "engineering_diagnostics": {"tightest_metric": {"metric": "worst_rl_db", "margin": -2.09}},
    }
    siw_cur = {"a_wg_mm": 5.3, "w_coup_mm": 10.4, "l_ap_mm": 7.4, "taper_len_mm": 2.5, "taper_w_mm": 1.8}
    route_siw = m3.m4_route_decision(
        m1_report=siw_m1,
        physics_reduction={"warm_start_length_scale_hint": 0.96},
        hypotheses=siw_hyps,
        verifications=siw_verifs,
        machine_comps=[],
        solve_budget=4,
        solves_used=1,
        current_params=siw_cur,
        grid_mm=0.1,
    )
    ov_siw = (route_siw.get("next_recommended_trial") or {}).get("parameter_overrides") or {}
    assert "taper_len_mm" in ov_siw and ov_siw["taper_len_mm"] > 2.5

    # 2) Severely detuned BPF must never pick H_taper_trans / taper_len_mm even when cav & iris are already tested
    bpf_hyps = [
        {"hypothesis_id": "H_cav_res", "suspected_parameters": ["cav1_len_mm", "cav2_len_mm", "a_siw_mm"]},
        {"hypothesis_id": "H_iris_coup", "suspected_parameters": ["iris_ext_y_mm", "iris_int_y_mm"]},
        {"hypothesis_id": "H_taper_trans", "suspected_parameters": ["taper_len_mm", "taper_w_mm"]},
    ]
    bpf_verifs = [
        {"hypothesis_id": "H_cav_res", "classification": "indeterminate"},
        {"hypothesis_id": "H_iris_coup", "classification": "indeterminate"},
        {"hypothesis_id": "H_taper_trans", "classification": "not_tested"},
    ]
    bpf_m1 = {
        "model_validity": {"status": "PASS"},
        "physical_consistency": {"status": "PASS"},
        "spec_compliance": {"status": "FAIL", "pvs": 0.1, "failing_metrics": ["passband_worst_s21_db", "passband_worst_s11_db"]},
        "engineering_diagnostics": {"tightest_metric": {"metric": "passband_worst_s21_db", "margin": -13.71}},
    }
    bpf_cur = {"a_siw_mm": 5.4, "cav1_len_mm": 4.5, "cav2_len_mm": 5.0, "iris_ext_y_mm": 1.9, "iris_int_y_mm": 1.0, "taper_len_mm": 2.5, "taper_w_mm": 1.8}
    route_bpf = m3.m4_route_decision(
        m1_report=bpf_m1,
        physics_reduction={"warm_start_length_scale_hint": 0.98},
        hypotheses=bpf_hyps,
        verifications=bpf_verifs,
        machine_comps=[],
        solve_budget=4,
        solves_used=2,
        current_params=bpf_cur,
        grid_mm=0.1,
    )
    ov_bpf = (route_bpf.get("next_recommended_trial") or {}).get("parameter_overrides") or {}
    assert "taper_len_mm" not in ov_bpf and "taper_w_mm" not in ov_bpf

    # 3) Gateway refusal helper detects Kiro proxy refusal cleanly
    assert run_matrix_v4._is_gateway_refusal("The selected model cannot continue this conversation. Please select a different model.") is True
    assert run_matrix_v4._is_gateway_refusal('{"target": "band_RL_db"}') is False

    # 4) DSH rf_task_decompose_plan_loop & rf_m4_realizability_gate expose Idea 1, Idea 4 & auto-presolve
    case_f = ROOT / "runs/rf_agent/blind_cases/case_f"
    if (case_f / "design_variables.json").is_file():
        pl_f = m.m2_task_plan_loop(
            "mmw_28g_siw_coupler_v4",
            archive_dir=case_f,
            solve_budget=3,
            solves_used=0,
        )
        assert "idea1_tool_gates" in pl_f and "gates" in pl_f["idea1_tool_gates"]
        assert "idea4_episodic_memory" in pl_f and pl_f["idea4_episodic_memory"]["best_node"]["index"] == 0
        rg_f = m.m4_realizability_check(
            device_id="mmw_28g_siw_coupler_v4",
            archive_dir=case_f,
            params={"l_ap_mm": 8.0},
        )
        assert rg_f["presolve_physics"]["passed"] is True
        assert "note_constraint_graph" in rg_f

    # 5) port_extension coopt abstains on fixed-feed wilkinson_1to4; upper-edge RL shortens sec_len & scales ohm
    case_g = ROOT / "runs/rf_agent/blind_cases/case_g"
    if (case_g / "design_variables.json").is_file():
        pe_g = m.m3_coopt_propose(device_id="wilkinson_1to4_wideband_v4", archive_dir=case_g, method="port_extension")
        assert pe_g["decision"] == ABSTAIN and pe_g["reason"] == "fixed_topology_no_editable_feed_section"

    wk_hyps = [{"hypothesis_id": "H_sec", "suspected_parameters": ["sec1_horiz_mm"]}]
    wk_verifs = [{"hypothesis_id": "H_sec", "classification": "not_tested"}]
    wk_m1 = {
        "engineering_diagnostics": {
            "tightest_metric": {"metric": "wideband_min_rl1_db", "worst_frequency_ghz": 4.2, "margin": -4.67}
        }
    }
    ov_wk = m3._propose_trial_overrides(
        {"warm_start_length_scale_hint": 1.0, "target_center_ghz": 3.5},
        wk_hyps,
        wk_verifs,
        [],
        current_params={"sec1_horiz_mm": 7.3},
        grid_mm=0.1,
        baseline_pvs=0.48,
        m1_report=wk_m1,
    )
    assert ov_wk["parameter_overrides"]["sec1_horiz_mm"] < 7.3

    ohm_ov = m3._propose_trial_overrides(
        {"warm_start_length_scale_hint": 1.0},
        [{"hypothesis_id": "H_r", "suspected_parameters": ["r1_ohm"]}],
        [{"hypothesis_id": "H_r", "classification": "not_tested"}],
        [],
        var_meta={"r1_ohm": {"unit": "ohm", "grid_mm": 5.0, "bounds": [10.0, 400.0]}},
        current_params={"r1_ohm": 45.0},
        baseline_pvs=0.48,
    )
    assert ohm_ov["parameter_overrides"]["r1_ohm"] >= 55.0

    # 6) Scoped blind audit_3d path resolution finds <scope>/audit/<trial_name>/audit_3d.json
    from scripts import direct_blind_eval

    scoped_trial = ROOT / "runs/rf_agent/m4_t/f_claude_003805/case_f_t3_lap7p45_tl3p0"
    if scoped_trial.is_dir():
        ev = json.loads((scoped_trial / "evidence.json").read_text(encoding="utf-8-sig"))
        ok, st, reasons = direct_blind_eval._evaluate_audit_3d(scoped_trial, ev, require_audit_3d=True)
        assert ok is True and st == "PASS" and reasons == []
