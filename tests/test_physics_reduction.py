"""Tests for Tools 1-22 Physics Reduction, Causal Chain Routing, Co-Opt, L4 Gate, and Dual-Loop Preflight."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from rf_agent import capabilities, m1_m4_tools
from rf_agent.devices_v4.parametric_hfss_v4 import ARCHIVE_V4
from rf_agent.m3_coopt_and_routing import (
    check_monotonicity_conflict,
    compute_naacl_reasoning_metrics,
    cost_normalized_eig_select,
    internal_port_partition_coopt,
    l4_realizability_gate,
    multi_fidelity_gp_predict,
    port_extension_coopt,
    presolve_physics_gate,
    run_dual_loop_preflight,
    space_mapping_broyden_step,
    srft_matching_synthesis,
    validate_constraint_graph_invariants,
    validate_signed_causal_chain,
)
from rf_agent.physics_reduction import (
    active_scan_reflection_and_tarc,
    axial_ratio_from_c4_modes,
    bode_fano_limit,
    cascade_feed_array_srf,
    characteristic_mode_analysis,
    coupling_matrix_inband_summary,
    deembed_two_port_fixtures,
    dissipation_eigenmodes,
    group_delay_dispersion,
    impedance_quadrant_and_notch_robustness,
    jacobian_sensitivity_svd,
    kramers_kronig_causality_check,
    rollett_stability_and_gain_circles,
    symmetry_eigenmode_decomp,
    tdr_impulse_response,
    vector_fitting_poles,
)
from rf_agent.tool_policy import ToolError


def _make_ts(freqs: np.ndarray, s_mat: np.ndarray, z0: float = 50.0) -> dict:
    return {"freqs_ghz": freqs, "S": s_mat, "n_ports": int(s_mat.shape[1]), "z0_ohm": z0}


def test_tools_1_to_8_synthetic_first_principles():
    freqs = np.linspace(3.0, 4.0, 101)

    # Tool 1: Lossy 2-port odd-mode vs non-passive
    s_lossy = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_lossy[:, 0, 1] = 0.7
    s_lossy[:, 1, 0] = 0.7
    s_lossy[:, 0, 0] = 0.2
    s_lossy[:, 1, 1] = 0.2
    t1_ok = dissipation_eigenmodes(_make_ts(freqs, s_lossy))
    assert t1_ok["passivity_ok"] is True
    assert t1_ok["lossiest_mode"] == "odd_anti_phase"
    assert t1_ok["lambda_min"] > 0.0

    s_active = s_lossy.copy()
    s_active[:, 1, 0] = 1.4
    t1_bad = dissipation_eigenmodes(_make_ts(freqs, s_active))
    assert t1_bad["passivity_ok"] is False
    assert t1_bad["lambda_min"] < -0.5

    # Tool 2 & Tool 8: Ideal 5-port RHCP SRF feed network [0.5, -0.5j, -0.5, 0.5j]
    s_srf = np.zeros((freqs.size, 5, 5), dtype=np.complex128)
    s21 = 0.5 * np.array([1.0, -1j, -1.0, 1j], dtype=np.complex128)
    s_srf[:, 1:5, 0] = s21[None, :]
    s_srf[:, 0, 1:5] = s21[None, :]
    t2 = symmetry_eigenmode_decomp(_make_ts(freqs, s_srf))
    assert t2["c4_eigenmode"]["target_rhcp_mag"] == pytest.approx(1.0, abs=1e-4)
    assert t2["c4_eigenmode"]["cross_lhcp_ratio"] == pytest.approx(0.0, abs=1e-5)
    assert t2["c4_eigenmode"]["implied_AR_dB"] == pytest.approx(0.0, abs=1e-4)

    ar_pure = axial_ratio_from_c4_modes(s21)
    assert ar_pure["ar_db"] == pytest.approx(0.0, abs=1e-4)
    ar_contam = axial_ratio_from_c4_modes(s21 + 0.08 * np.array([1.0, 1j, -1.0, -1j]))
    assert ar_contam["ar_db"] > 1.0 and ar_contam["passes_3db"] is True

    # Tool 3: Exact SRF reflection cancellation Gamma_in ≈ S11 when array ports match identically
    s_arr = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    for m in range(4):
        s_arr[:, m, m] = 0.25 + 0.1j
    # Feed isolated input S11 = 0.02 -> without cancellation would look ~0.27; SRF cancels to 0.02!
    s_srf[:, 0, 0] = 0.02 + 0j
    t3 = cascade_feed_array_srf(_make_ts(freqs, s_srf), _make_ts(freqs, s_arr))
    assert abs(t3["worst_cascaded_s11_db"] - t3["worst_isolated_s11_db"]) < 0.05

    # Tool 4: Known constant 100 ps delay difference between S21 and S31
    s_gd = np.zeros((freqs.size, 3, 3), dtype=np.complex128)
    tau_s21_ns = 0.250
    tau_s31_ns = 0.150
    s_gd[:, 1, 0] = 0.7 * np.exp(-2j * math.pi * freqs * tau_s21_ns)
    s_gd[:, 2, 0] = 0.7 * np.exp(-2j * math.pi * freqs * tau_s31_ns)
    t4 = group_delay_dispersion(_make_ts(freqs, s_gd), port_pair=(1, 0), ref_pair=(2, 0))
    assert t4["mean_tau_g_ps"] == pytest.approx(250.0, abs=1.0)
    assert t4["group_delay_diff_ps"] == pytest.approx(100.0, abs=1.0)

    # Tool 5: High-Q load hits Bode-Fano limit across 28.6% FBW; out-of-band returns available=False
    t5 = bode_fano_limit(_make_ts(freqs, s_lossy), target_band_ghz=(3.0, 4.0), s11_limit_db=-15.0, load_q_override=12.0)
    assert t5["near_physical_limit"] is True
    t5_oob = bode_fano_limit(_make_ts(freqs, s_lossy), target_band_ghz=(10.0, 11.0))
    assert t5_oob["available"] is False and t5_oob["out_of_band"] is True

    # Tool 6: Inductive vs capacitive quadrant + steep notch slope > 150 dB/GHz
    s_notch = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    # Construct narrow notch around 3.5 GHz
    s_notch[:, 0, 0] = 0.4 + 0.5j  # inductive (x > 0)
    detune = (freqs - 3.5) / 0.015
    s_notch[:, 1, 0] = 0.002 + 0.9 * np.abs(detune) / np.sqrt(1.0 + detune**2)
    t6 = impedance_quadrant_and_notch_robustness(_make_ts(freqs, s_notch))
    assert "inductive" in t6["impedance_worst"]["tag"]
    assert any(fl["flag"] == "low_confidence_notch" for fl in t6["robustness_flags"])

    # Tool 7: TDR reflection peak at known round-trip distance
    eps_eff = 4.0
    z_target_mm = 30.0
    tau_rt_ns = 2.0 * z_target_mm * math.sqrt(eps_eff) / 299.792458
    f_wide = np.linspace(1.0, 11.0, 201)
    s_tdr = np.zeros((f_wide.size, 1, 1), dtype=np.complex128)
    s_tdr[:, 0, 0] = 0.5 * np.exp(-2j * math.pi * f_wide * tau_rt_ns)
    t7 = tdr_impulse_response(_make_ts(f_wide, s_tdr), eps_eff=eps_eff, device_length_mm=60.0)
    assert t7["available"] is True and t7["resolution_gate"]["localizable"] is True
    assert abs(t7["top_peaks"][0]["z_mm"] - z_target_mm) <= 5.0
    # Without a device length the peaks are withheld instead of being reported as faults.
    assert tdr_impulse_response(_make_ts(f_wide, s_tdr), eps_eff=eps_eff)["top_peaks"] == []


def test_tools_9_15_16_17_19_20_21_22():
    # Tool 9: Rank-deficient Jacobian detects null space
    params = np.array([[1.0, 1.0], [2.0, 2.0], [1.0, 3.0], [3.0, 1.0]])
    metrics = (2.0 * params[:, 0])[:, None]  # param 2 has zero sensitivity
    t9 = jacobian_sensitivity_svd(params, metrics, ["len_mm", "unused_mm"], ["s11_db"])
    assert t9["available"] is True
    assert t9["effective_rank"] == 1
    assert len(t9["null_space_directions"]) == 1
    assert abs(t9["null_space_directions"][0]["unused_mm"]) > 0.95

    # Tool 15: CMA eigenmodes (near-resonant X≈0 -> MS≈1)
    z_mat = np.array([[50.0 + 1.0j, 5.0 - 2.0j], [5.0 - 2.0j, 50.0 + 40.0j]])
    t15 = characteristic_mode_analysis(z_mat)
    assert t15["radiator_resonant"] is True
    assert t15["modal_significance"][0] > 0.95

    # Tool 16: Vector Fitting recovers Lorentzian pole frequency
    freqs = np.linspace(2.5, 4.5, 101)
    s_vf = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_op = 1j * 2.0 * math.pi * freqs
    p0 = -0.15 + 1j * 2.0 * math.pi * 3.5
    s_vf[:, 1, 0] = 0.25 / (s_op - p0) + 0.25 / (s_op - np.conj(p0))
    t16 = vector_fitting_poles(_make_ts(freqs, s_vf), port_i=1, port_j=0, n_poles=4, n_iters=4)
    assert t16["available"] is True
    assert t16["fit_rmse"] < 1e-2
    assert any(abs(p["freq_ghz"] - 3.5) < 0.05 for p in t16["poles"])

    # Tool 17 & 19 & 22: Two-port / Four-port checks
    s_2p = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_2p[:, 0, 0] = 0.1 * np.exp(-2j * math.pi * freqs * 0.2)
    s_2p[:, 1, 1] = 0.1
    s_2p[:, 1, 0] = 0.85 * np.exp(-2j * math.pi * freqs * 0.15)
    s_2p[:, 0, 1] = 0.15 * np.exp(-2j * math.pi * freqs * 0.15)
    t17 = coupling_matrix_inband_summary(_make_ts(freqs, s_2p), target_band_ghz=(3.2, 3.8))
    assert t17["available"] is True and t17["estimated_q_e"] > 0.0
    t19 = active_scan_reflection_and_tarc(_make_ts(freqs, s_2p), target_band_ghz=(3.2, 3.8))
    assert t19["worst_tarc"] < 1.05
    t22 = rollett_stability_and_gain_circles(_make_ts(freqs, s_2p), target_band_ghz=(3.2, 3.8))
    assert t22["unconditionally_stable"] is True and t22["k_min"] > 1.0

    # Tool 20: Causal Lorentzian vs deliberately non-causal spike
    t20_ok = kramers_kronig_causality_check(_make_ts(freqs, s_vf), port_i=1, port_j=0)
    assert t20_ok["causality_ok"] is True
    s_noncausal = s_vf.copy()
    s_noncausal[50, 1, 0] += 3.0j  # artificial imaginary-only delta spike violates KK
    t20_bad = kramers_kronig_causality_check(_make_ts(freqs, s_noncausal), port_i=1, port_j=0)
    assert t20_bad["causality_ok"] is False

    # Tool 21: Exact T-matrix fixture de-embedding round-trip recovery
    theta = 0.4
    s_fix = np.array([[0.1, 0.9 * np.exp(-1j * theta)], [0.9 * np.exp(-1j * theta), 0.15]], dtype=np.complex128)
    s_dut_true = np.array([[0.25 + 0.05j, 0.72 - 0.1j], [0.72 - 0.1j, 0.22 - 0.08j]], dtype=np.complex128)
    from rf_agent.physics_reduction import _s_to_t_2port, _t_to_s_2port

    t_meas = _s_to_t_2port(s_fix) @ _s_to_t_2port(s_dut_true) @ _s_to_t_2port(s_fix)
    s_meas = _t_to_s_2port(t_meas)
    t21 = deembed_two_port_fixtures(s_meas, s_fix, s_fix)
    assert np.allclose(t21["s_dut"], s_dut_true, atol=1e-9)


def test_tools_10_to_14_18_causal_chains_l4_and_dual_loop():
    # Tool 10: Cost=0 observable beats Cost=1 HFSS solve under EIG/(cost+eps)
    hyps = [{"hypothesis_id": "H1"}, {"hypothesis_id": "H2"}, {"hypothesis_id": "H3"}]
    eig = cost_normalized_eig_select(
        hyps,
        [
            {"action_id": "hfss_sweep", "cost": 1.0, "discriminates": ["H1"]},
            {"action_id": "cached_l2_delay", "cost": 0.0, "discriminates": ["H1"]},
        ],
    )
    assert eig["selected"]["action_id"] == "cached_l2_delay"
    assert eig["selected"]["cost"] == 0.0

    # Causal chain rejects L4->L1 skip
    bad_chain = {
        "causal_chain": {"L4_root_cause": "arm_len", "L1_metric_effect": "-"},
        "zero_cost_falsification": {"secondary_observable": "tau_g"},
        "monotonicity_check": {"parameter": "arm_len", "expected_sign": "+", "premise_collapse_action": "rollback"},
        "realizability_check": {"parasitic_and_tolerance_checked": True},
    }
    assert validate_signed_causal_chain(bad_chain)["valid"] is False

    # Premise Collapse on opposite monotonicity sign
    mono = check_monotonicity_conflict(
        [{"comparison_id": "CMP1", "changed_parameters": {"arm_len_mm": {"delta": 0.5}}, "delta_pvs": -0.25}],
        expected_signs={"arm_len_mm:pvs": "+"},
    )
    assert mono["premise_collapse"] is True and mono["rollback_layer"] == "L3"

    # Tool 11: Port-Extension Co-Opt fixes inductive mismatch
    freqs = np.linspace(2.3, 2.5, 41)
    s_bad = np.zeros((freqs.size, 1, 1), dtype=np.complex128)
    s_bad[:, 0, 0] = 0.55 + 0.35j
    t11 = port_extension_coopt(_make_ts(freqs, s_bad), target_band_ghz=(2.35, 2.45), eps_eff=2.9)
    assert t11["circuit_level_prediction_unverified_by_hfss"] is True
    assert t11["status"] == "candidate_unverified_by_hfss"
    assert t11["predicted_worst_s11_db"] < t11["baseline_worst_s11_db"] - 5.0

    # Tool 12: Space Mapping Broyden step
    t12 = space_mapping_broyden_step(
        [[4.6, 5.0], [4.3, 4.7]],
        [[4.5, 4.9], [4.2, 4.6]],
        [4.1, 4.5],
        grid_mm=0.05,
    )
    assert t12["circuit_level_prediction_unverified_by_hfss"] is True
    assert len(t12["next_x_fine"]) == 2

    # Tool 13: Internal Port Partitioning
    s_3p = np.zeros((freqs.size, 3, 3), dtype=np.complex128)
    s_3p[:, 0, 0] = 0.4
    s_3p[:, 0, 1] = 0.5
    s_3p[:, 1, 0] = 0.5
    s_3p[:, 1, 1] = 0.1
    t13 = internal_port_partition_coopt(
        _make_ts(freqs, s_3p),
        external_ports=[0],
        internal_ports=[1, 2],
        candidate_terminations=[
            {"id": "cancel", "type": "gamma", "gamma": -0.8},
            {"id": "worse", "type": "gamma", "gamma": 0.6},
        ],
    )
    assert t13["circuit_level_prediction_unverified_by_hfss"] is True
    assert t13["best_termination"]["candidate_id"] == "cancel"

    # Tool 14: SRFT boosts TPG
    t14 = srft_matching_synthesis(_make_ts(freqs, s_bad), target_band_ghz=(2.35, 2.45))
    assert t14["circuit_level_prediction_unverified_by_hfss"] is True
    assert t14["predicted_min_tpg"] > t14["baseline_min_tpg"]

    # Tool 18: Co-Kriging GP selects region near peak
    t18 = multi_fidelity_gp_predict(
        [[1.0], [2.0], [4.0]],
        [0.1, 0.9, 0.2],
        [[1.5], [2.1], [3.5]],
        x_coarse=[[1.0], [2.0], [3.0], [4.0]],
        y_coarse=[0.12, 0.88, 0.4, 0.22],
    )
    assert t18["circuit_level_prediction_unverified_by_hfss"] is True
    assert t18["best_candidate_idx"] == 1

    # Section 4.4 NAACL metrics
    naacl = compute_naacl_reasoning_metrics(
        [
            {"supported_intermediate_rate": 1.0, "zero_cost_pruned_rate": 0.5, "realizable": True, "delta_pvs": 0.8, "hfss_solves": 2},
            {"supported_intermediate_rate": 0.5, "zero_cost_pruned_rate": 0.5, "realizable": False, "delta_pvs": 0.2, "hfss_solves": 1},
        ]
    )
    assert naacl["dcf"] == 0.75 and naacl["rpr"] == 0.5

    # L4 Realizability Gate: flags tight-margin lumped RLC as theoretical_upper_bound
    l4 = l4_realizability_gate(
        {"w_line_mm": 0.6},
        lumped_elements=[{"name": f"L{i}", "value": 3.0} for i in range(6)],
        f0_ghz=3.5,
        tau_g_ps=214.0,
        q_eff=40.0,
        tol_pct=0.03,
        phase_margin_deg=0.35,
    )
    assert l4["classification"] == "theoretical_upper_bound" and l4["realizable"] is False

    # Section 9.1 Constraint Graph & Section 9.2 Pre-Solve EM Gate (all 3 inner gates required)
    good_pre = run_dual_loop_preflight(
        graph_inputs={
            "nodes": {"feed": (0.0, 4.0, 5.0, 5.6), "stub": (4.8, 4.0, 10.0, 4.8)},
            "conn_edges": [("feed", "stub")],
            "substrate_bbox": (-2.0, -2.0, 15.0, 12.0),
        },
        presolve_inputs={
            "eps_r": 3.66,
            "h_mm": 0.762,
            "z0_ohm": 50.0,
            "actual_w_mm": 1.6,
            "f_min_ghz": 2.4,
            "f_max_ghz": 4.2,
            "airbox_dist_mm": 35.0,
        },
        realizability_inputs={"params": {"w_feed": 1.6}},
    )
    assert good_pre["allow_hfss_outer_loop"] is True

    # P0-2: Off-grid geometric parameter (w50_mm=1.65 on 0.1mm grid) fails preflight even with valid graph & presolve
    offgrid_pre = run_dual_loop_preflight(
        graph_inputs={
            "nodes": {"feed": (0.0, 4.0, 5.0, 5.6), "stub": (4.8, 4.0, 10.0, 4.8)},
            "conn_edges": [("feed", "stub")],
            "substrate_bbox": (-2.0, -2.0, 15.0, 12.0),
        },
        presolve_inputs={
            "eps_r": 3.66,
            "h_mm": 0.762,
            "z0_ohm": 50.0,
            "actual_w_mm": 1.6,
            "f_min_ghz": 2.4,
            "f_max_ghz": 4.2,
            "airbox_dist_mm": 35.0,
        },
        realizability_inputs={"params": {"w50_mm": 1.65, "r2_ohm": 123.5}},
    )
    assert offgrid_pre["l4_realizability"]["grid_passed"] is False
    assert offgrid_pre["allow_hfss_outer_loop"] is False

    # P0-3: Edge-only contact fails by default ("face_contact"), passes only with explicit "edge_contact" relation
    edge_only_fail = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (1.0, 0.0, 2.0, 1.0)},
        conn_edges=[("A", "B")],
        substrate_bbox=(-1.0, -1.0, 3.0, 2.0),
    )
    assert edge_only_fail["passed"] is False and "edge_only_contact:A-B" in edge_only_fail["connectivity_failures"]
    edge_only_explicit = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (1.0, 0.0, 2.0, 1.0)},
        conn_edges=[("A", "B", "edge_contact")],
        substrate_bbox=(-1.0, -1.0, 3.0, 2.0),
    )
    assert edge_only_explicit["passed"] is True

    bad_pre = validate_constraint_graph_invariants(
        nodes={"feed": (0.0, 4.0, 5.0, 5.6), "stub": (6.0, 4.0, 10.0, 4.8)},  # gap breaks connectivity
        conn_edges=[("feed", "stub")],
        substrate_bbox=(-2.0, -2.0, 15.0, 12.0),
    )
    assert bad_pre["passed"] is False


def test_real_archives_mcp_tools_and_payload_budget_preserved():
    # Verify all 7 archived reference devices preserve lean M1 payload (<7000 wilkinson, <7800 all)
    repro_root = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT
    for dev_id in m1_m4_tools.M4_NON_ARRAY_DEVICES:
        arch = repro_root / dev_id
        if not arch.is_dir():
            continue
        m1 = m1_m4_tools.m1_validity_gate(device_id=dev_id, archive_dir=arch)
        assert "physics_reduction_brief" in m1["engineering_diagnostics"]
        size_ascii = len(json.dumps(m1, ensure_ascii=True))
        n_metrics = len(m1["spec_compliance"]["metrics"])
        if dev_id == "wilkinson_1to4_wideband_v4":
            assert size_ascii < 7000
        assert size_ascii < 7800

    # Verify new MCP tools end-to-end on blind case_a & wilkinson
    case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
    if (case_a / "native.s2p").is_file():
        red = capabilities.invoke(
            "rf_m1_physics_reduce",
            {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a)},
        )
        assert red["warm_start_length_scale_hint"] < 0.985  # detuned lower (~27 GHz vs 28 GHz)

        diag = capabilities.invoke(
            "rf_m2_diagnose",
            {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a), "solve_budget": 2, "solves_used": 0},
        )
        assert all("probability" not in h for h in diag["hypotheses"])
        assert diag["m4_routing"]["next_recommended_trial"]["circuit_level_prediction_unverified_by_hfss"] is True

        coopt = capabilities.invoke(
            "rf_m3_coopt_propose",
            {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a), "method": "port_extension"},
        )
        assert coopt["circuit_level_prediction_unverified_by_hfss"] is True

        l4_gate = capabilities.invoke(
            "rf_m4_realizability_gate",
            {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a)},
        )
        assert "allow_hfss_outer_loop" in l4_gate

    # Verify blind sandbox fails closed without RF_BLIND_CASE_ROOT and allows new zero-leakage tools when configured
    prev_sbx = os.environ.get("RF_BLIND_SANDBOX")
    prev_case = os.environ.get("RF_BLIND_CASE_ROOT")
    os.environ["RF_BLIND_SANDBOX"] = "1"
    os.environ["RF_BLIND_CASE_ROOT"] = str(case_a.resolve())
    try:
        sbx_names = {s["name"] for s in capabilities.tool_specs(catalog=True)}
        assert {"rf_m1_physics_reduce", "rf_m3_coopt_propose", "rf_m4_realizability_gate"} <= sbx_names
        with pytest.raises(ToolError) as ctx:
            capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(repro_root / "mmw_28g_siw_bpf_v4")})
        assert ctx.value.error["code"] == "INVALID_INPUT"
    finally:
        if prev_sbx is None:
            os.environ.pop("RF_BLIND_SANDBOX", None)
        else:
            os.environ["RF_BLIND_SANDBOX"] = prev_sbx
        if prev_case is None:
            os.environ.pop("RF_BLIND_CASE_ROOT", None)
        else:
            os.environ["RF_BLIND_CASE_ROOT"] = prev_case


def test_codex_audit_regressions(tmp_path: Path, monkeypatch):
    # 1. Poisoned evidence.json blind-sandbox artifact escape must fail closed (without writing to runs/)
    trial_root = tmp_path / "m4_t"
    trial_dir = trial_root / "_pytest_poisoned_sbx"
    trial_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(m1_m4_tools, "DEFAULT_M4_TRIALS_ROOT", trial_root)
    outside_ts = tmp_path / "outside.s2p"
    outside_ts.write_text("# GHZ S MA R 50\n3.5 0.1 0 0.9 0 0.9 0 0.1 0\n", encoding="utf-8")
    outside_aedt = tmp_path / "outside.aedt"
    outside_aedt.write_text("dummy", encoding="utf-8")
    (trial_dir / "evidence.json").write_text(
        json.dumps(
            {
                "device_id": "mmw_28g_siw_bpf_v4",
                "touchstone_path": str(outside_ts),
                "model_path": str(outside_aedt),
                "metrics": {},
                "convergence": {"is_converged": True},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RF_BLIND_SANDBOX", "1")
    monkeypatch.setenv("RF_BLIND_CASE_ROOT", str(trial_root))
    with pytest.raises(ToolError) as ctx:
        capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(trial_dir)})
    assert ctx.value.error["code"] == "INVALID_INPUT" and "sandbox" in str(ctx.value).lower()
    with pytest.raises(ValueError, match="sandbox"):
        m1_m4_tools.m1_validity_gate(device_id="mmw_28g_siw_bpf_v4", archive_dir=trial_dir)
    with pytest.raises(ValueError, match="sandbox"):
        m1_m4_tools.m4_realizability_check(device_id="mmw_28g_siw_bpf_v4", archive_dir=trial_dir)
    monkeypatch.delenv("RF_BLIND_CASE_ROOT", raising=False)
    monkeypatch.delenv("RF_BLIND_SANDBOX", raising=False)

    # 2. Tool 20 anti-causal conjugate pole rejection
    freqs = np.linspace(1.0, 6.0, 201)
    pole = 1.0 / (0.8 + 1j * (freqs - 3.5))
    s_causal = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_causal[:, 0, 1] = s_causal[:, 1, 0] = 0.6 * pole * np.exp(-0.1j * freqs)
    s_causal[:, 0, 0] = s_causal[:, 1, 1] = 0.25 * pole
    s_anti = np.conj(s_causal)
    kk_anti = kramers_kronig_causality_check(_make_ts(freqs, s_anti), 0, 1)
    assert kk_anti["causality_ok"] is False

    # 3. Tool 8 pure c3 & zero circular excitation (ar_db=None) + Tool 4/6/19 out_of_band_fallback
    ar_c3 = axial_ratio_from_c4_modes(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128), already_mode_domain=True)
    assert ar_c3["domain"] == "port_dft_not_farfield"
    assert ar_c3["primary_mode"] == "c3" and ar_c3["ar_db"] == 0.0
    ar_zero = axial_ratio_from_c4_modes(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.complex128), already_mode_domain=True)
    assert ar_zero["status"] == "no_circular_excitation" and ar_zero["ar_db"] is None

    s4 = np.zeros((5, 4, 4), dtype=np.complex128)
    for k in range(5):
        s4[k, :, 0] = 0.25 * np.exp(1j * (-3.0 * np.pi / 2.0) * np.arange(4))
    gd_oob = group_delay_dispersion(_make_ts(np.linspace(3.0, 4.0, 5), s4), target_band_ghz=(10.0, 11.0))
    imp_oob = impedance_quadrant_and_notch_robustness(_make_ts(np.linspace(3.0, 4.0, 5), s4), target_band_ghz=(10.0, 11.0))
    tarc_oob = active_scan_reflection_and_tarc(_make_ts(np.linspace(3.0, 4.0, 5), s4), target_band_ghz=(10.0, 11.0))
    assert gd_oob["out_of_band_fallback"] is True and imp_oob["out_of_band_fallback"] is True and tarc_oob["out_of_band_fallback"] is True

    # 4. Tool 15 S11=1 open-circuit singularity & lossless R=0 whitening guard
    s_oc = np.tile(np.array([[1.0 + 0j, 0.0], [0.0, 1.0 + 0j]]), (5, 1, 1))
    cm_oc = characteristic_mode_analysis(_make_ts(np.linspace(3.0, 4.0, 5), s_oc))
    assert cm_oc["available"] is False and cm_oc["reason"] == "open_circuit_singularity"

    s_ll = np.tile(np.array([[-1.0 + 0j, 0.0], [0.0, 1j]]), (5, 1, 1))
    cm_ll = characteristic_mode_analysis(_make_ts(np.linspace(3.0, 4.0, 5), s_ll))
    assert cm_ll["available"] is False and cm_ll["reason"] == "non_positive_resistance_matrix"

    # 5. Tool 3 validation errors on mismatched z0 and disjoint sweep
    f_a = np.linspace(2.0, 3.0, 11)
    f_b = np.linspace(4.0, 5.0, 11)
    with pytest.raises(ValueError, match="(?i)reference impedance"):
        cascade_feed_array_srf(_make_ts(f_a, np.zeros((11, 2, 2)), z0=50.0), _make_ts(f_a, np.zeros((11, 2, 2)), z0=75.0))
    with pytest.raises(ValueError, match="(?i)overlap"):
        cascade_feed_array_srf(_make_ts(f_a, np.zeros((11, 2, 2))), _make_ts(f_b, np.zeros((11, 2, 2))))

    # 6. Tool 22 unilateral and degenerate stability circle guards
    s_uni = np.tile(np.array([[0.2 + 0j, 0.0], [1.8 + 0j, 0.3 + 0j]]), (5, 1, 1))
    stab_uni = rollett_stability_and_gain_circles(_make_ts(np.linspace(3.0, 4.0, 5), s_uni))
    assert stab_uni["unilateral"] is True and stab_uni["k_min"] is None and stab_uni["msg_center_db"] is None

    s_deg = np.tile(np.array([[0.0, 0.5 + 0j], [1.0 + 0j, 0.5 + 0j]]), (5, 1, 1))
    stab_deg = rollett_stability_and_gain_circles(_make_ts(np.linspace(3.0, 4.0, 5), s_deg))
    assert stab_deg["unilateral"] is False and stab_deg["load_stability_circle"]["degenerate"] is True

    # 7. L4 element sensitivity, empty preflight fail-closed, and substrate/isolated-node graph checks
    l4_base = l4_realizability_gate(
        {"w_line_mm": 0.6},
        lumped_elements=[{"name": "L_base", "value": 1.0}],
        f0_ghz=3.5,
        tau_g_ps=50.0,
        q_eff=50.0,
        tol_pct=0.01,
    )
    l4_elem = l4_realizability_gate(
        {"w_line_mm": 0.6},
        lumped_elements=[{"name": "L_big", "value": 8.0, "tol_pct": 0.15, "q_factor": 12.0, "parasitic_pf": 0.4}],
        f0_ghz=3.5,
        tau_g_ps=50.0,
        q_eff=50.0,
        tol_pct=0.01,
    )
    assert l4_elem["circuit_level_prediction_unverified_by_hfss"] is True
    assert l4_elem["finite_q_il_db"] > l4_base["finite_q_il_db"] and l4_elem["mc_pass_rate"] < l4_base["mc_pass_rate"]

    empty_pre = run_dual_loop_preflight()
    assert empty_pre["allow_hfss_outer_loop"] is False

    bad_sub = validate_constraint_graph_invariants(
        nodes={"feed": (0.0, 0.0, 4.0, 1.0)},
        conn_edges=[],
        substrate_bbox=(2.0, 2.0, 1.0, 1.0),  # inverted
    )
    assert bad_sub["passed"] is False and "inverted_substrate_bbox_margin" in bad_sub["containment_failures"]

    bad_iso = validate_constraint_graph_invariants(
        nodes={"feed": (0.0, 0.0, 4.0, 1.0), "stub": (4.0, 0.0, 6.0, 1.0), "island": (10.0, 10.0, 12.0, 12.0)},
        conn_edges=[("feed", "stub")],
        substrate_bbox=(-1.0, -1.0, 15.0, 15.0),
    )
    assert bad_iso["passed"] is False and "isolated_node:island" in bad_iso["connectivity_failures"]

    # 8. rf_m3_coopt_propose(method="jacobian_svd") via capabilities.invoke
    repro_arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "wilkinson_1to4_wideband_v4"
    if repro_arch.is_dir():
        jac_res = capabilities.invoke(
            "rf_m3_coopt_propose",
            {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(repro_arch), "method": "jacobian_svd", "trial_archive_dirs": [str(repro_arch)]},
        )
        assert jac_res["circuit_level_prediction_unverified_by_hfss"] is True
        assert jac_res["status"] == "candidate_unverified_by_hfss"


def test_dsh_audit_regressions():
    from rf_agent.physics_reduction import _interp_complex_s

    # 1. Mixed-sweep unstable unilateral frequency must not pass unconditional stability
    s_mix = np.array(
        [
            [[1.2 + 0j, 0.0], [1.0 + 0j, 0.0]],
            [[0.0, 0.1 + 0j], [1.0 + 0j, 0.0]],
        ],
        dtype=np.complex128,
    )
    stab_mix = rollett_stability_and_gain_circles(_make_ts(np.array([3.0, 3.5]), s_mix))
    assert stab_mix["unconditionally_stable"] is False

    # 2. Attenuated anti-causal time advance |S|=0.01 must be rejected by relative KK residual
    f_kk = np.linspace(1.0, 16.0, 16)
    s_adv = np.zeros((16, 1, 1), dtype=np.complex128)
    s_adv[:, 0, 0] = 0.01 * np.exp(1j * 2.0 * np.pi * f_kk / 4.0)
    kk_adv = kramers_kronig_causality_check(_make_ts(f_kk, s_adv), 0, 0)
    assert kk_adv["causality_ok"] is False

    # 3. Closely spaced _interp_complex_s must interpolate instead of skipping via default rtol
    interp_s = _interp_complex_s(
        np.array([10.0, 10.0001]),
        np.array([[[0.0 + 0j]], [[1.0 + 0j]]]),
        np.array([10.00005, 10.0001]),
    )
    assert abs(interp_s[0, 0, 0] - 0.5) < 1e-6

    # 4. check_monotonicity_conflict: ignore NaN, check bare parameter key, check expected "0" sign
    nan_chk = check_monotonicity_conflict(
        [{"comparison_id": "C_nan", "changed_parameters": {"x": {"delta": 1.0}}, "delta_pvs": float("nan"), "metric_deltas": {"S11": {"delta": float("nan")}}}],
        expected_signs={"x:S11": "+", "x:pvs": "+"},
    )
    assert nan_chk["premise_collapse"] is False

    bare_chk = check_monotonicity_conflict(
        [{"comparison_id": "C_bare", "changed_parameters": {"x": {"delta": 1.0}}, "delta_pvs": -0.02}],
        expected_signs={"x": "+"},
    )
    assert bare_chk["premise_collapse"] is True

    zero_chk = check_monotonicity_conflict(
        [{"comparison_id": "C_zero", "changed_parameters": {"x": {"delta": 1.0}}, "delta_pvs": 0.1}],
        expected_signs={"x:pvs": "0"},
    )
    assert zero_chk["premise_collapse"] is True

    # 5. space_mapping_broyden_step respects trust_radius even when no grid point fits
    sm_res = space_mapping_broyden_step(
        x_fine_history=[[0.0], [0.49]],
        x_coarse_history=[[0.0], [0.49]],
        x_coarse_opt=[1.0],
        grid_mm=1.0,
        trust_radius=0.02,
    )
    assert abs(sm_res["next_x_fine"][0] - 0.49) <= 0.02 + 1e-9
    assert sm_res["grid_infeasible_within_trust_radius"] is True

    # 6. L4 realizability gate: NaN trace fails DFM, mc_samples=0 safe, non-advisory Bode-Fano blocks without lumped elements
    l4_nan = l4_realizability_gate({"w_feed": float("nan")})
    assert l4_nan["classification"] == "REALIZABILITY_FAIL" and l4_nan["realizable"] is False

    l4_zero_mc = l4_realizability_gate(
        {"w_feed": 0.8},
        lumped_elements=[{"name": "C1", "value": 1.0, "tol_pct": 0.05}],
        mc_samples=0,
    )
    assert math.isfinite(l4_zero_mc["mc_pass_rate"])

    l4_bf = l4_realizability_gate(
        {"w_feed": 0.8},
        lumped_elements=[],
        bode_fano_info={"near_physical_limit": True, "advisory_only": False},
    )
    assert l4_bf["bode_fano_ok"] is False and l4_bf["classification"] == "theoretical_upper_bound"

    # 7. Constraint graph isolated multi-node without conn_edges & overlapping rectangles at min_spacing_mm=0
    iso_empty = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (2.0, 0.0, 3.0, 1.0)},
        conn_edges=[],
        substrate_bbox=(0.0, 0.0, 4.0, 2.0),
    )
    assert iso_empty["passed"] is False and {"isolated_node:A", "isolated_node:B"} <= set(iso_empty["connectivity_failures"])

    overlap_zero = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (0.5, 0.0, 1.5, 1.0)},
        conn_edges=[("A", "B")],
        substrate_bbox=(0.0, 0.0, 2.0, 2.0),
        min_spacing_mm=0.0,
    )
    assert overlap_zero["passed"] is True
    # Remove connection to assert non-connected overlap check when min_spacing_mm=0
    overlap_short = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (0.5, 0.0, 1.5, 1.0)},
        conn_edges=[],
        substrate_bbox=(0.0, 0.0, 2.0, 2.0),
        min_spacing_mm=0.0,
    )
    assert overlap_short["passed"] is False and len(overlap_short["spacing_failures"]) == 1


def test_opus55_audit_regressions():
    from rf_agent.m3_coopt_and_routing import m4_route_decision

    # 1. Tool 21 zero-S21 de-embedding degeneracy must surface NaN + degenerate mask
    s_thru = np.array([[0.0, 1.0 + 0j], [1.0 + 0j, 0.0]], dtype=np.complex128)
    s_zero_s21 = np.array([[0.5 + 0j, 1e-9 + 0j], [0.0, 0.5 + 0j]], dtype=np.complex128)
    deemb = deembed_two_port_fixtures(s_zero_s21, s_thru, s_thru)
    assert deemb["degenerate"] is True
    assert deemb["degenerate_freq_indices"] == [0]
    assert deemb["max_s21_mag"] is None
    assert np.all(np.isnan(deemb["s_dut"]))

    # 2. Tool 20 <16 points returns causality_ok=None (not True) and does not falsely trigger causality warning
    f8 = np.linspace(3.0, 4.0, 8)
    s8 = np.tile(np.array([[0.1 + 0j, 0.8 + 0j], [0.8 + 0j, 0.1 + 0j]]), (8, 1, 1))
    ts8 = _make_ts(f8, s8)
    kk8 = kramers_kronig_causality_check(ts8, 0, 1)
    assert kk8["available"] is False and kk8["causality_ok"] is None

    route = m4_route_decision(
        m1_report={
            "model_validity": {"status": "FAIL"},
            "physical_consistency": {"status": "PASS"},
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["s11_db"]},
        },
        hypotheses=[],
        verifications=[],
        machine_comps=[],
        solve_budget=5,
        solves_used=0,
        physics_reduction={"kramers_kronig": kk8},
    )
    assert route["causality_warning"] is False


def test_verified_audit_p0_p1_p2_regressions(tmp_path: Path, monkeypatch):
    from rf_agent.m3_coopt_and_routing import _propose_trial_overrides, m4_route_decision
    from rf_agent.physics_reduction import compile_first_principle_symptom_vector

    # P0-1: Session-scoped RF_BLIND_CASE_ROOT blocks cross-case access (case_a -> case_b)
    case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
    case_b = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_b"
    if case_a.is_dir() and case_b.is_dir():
        monkeypatch.setenv("RF_BLIND_SANDBOX", "1")
        monkeypatch.setenv("RF_BLIND_CASE_ROOT", str(case_a))
        ok_res = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a)})
        assert ok_res["module"] == "M1_physics_reduction"
        with pytest.raises(ToolError) as ctx:
            capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_b)})
        assert ctx.value.error["code"] == "INVALID_INPUT"
        monkeypatch.delenv("RF_BLIND_CASE_ROOT", raising=False)
        monkeypatch.delenv("RF_BLIND_SANDBOX", raising=False)

    # P0-2: validate_m4_trial_params rejects design_variables.json symlink escaping blind sandbox (inside tmp_path)
    sbx_root = tmp_path / "m4_t_sbx"
    sbx_dir = sbx_root / "_pytest_p0_2_symlink"
    sbx_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(m1_m4_tools, "DEFAULT_M4_TRIALS_ROOT", sbx_root)
    outside_dv = tmp_path / "outside_dv.json"
    outside_dv.write_text(json.dumps({"geometry_ir": {"parameters": {"w50_mm": 1.6}}}), encoding="utf-8")
    monkeypatch.setenv("RF_BLIND_SANDBOX", "1")
    monkeypatch.setenv("RF_BLIND_CASE_ROOT", str(sbx_root))
    try:
        (sbx_dir / "design_variables.json").symlink_to(outside_dv)
        with pytest.raises(ValueError, match="sandbox"):
            m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", sbx_dir, {"w50_mm": 1.7})
    except OSError:
        # Symlink privilege unavailable: verify RF_BLIND_CASE_ROOT still rejects cross-root validate_m4_trial_params
        monkeypatch.setenv("RF_BLIND_CASE_ROOT", str(tmp_path / "other_case"))
        with pytest.raises(ValueError, match="sandbox"):
            m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", sbx_dir, {"w50_mm": 1.7})
    monkeypatch.delenv("RF_BLIND_CASE_ROOT", raising=False)
    monkeypatch.delenv("RF_BLIND_SANDBOX", raising=False)

    # P0-3 & P0-4 on archived wilkinson_1to4_wideband_v4
    wk_arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "wilkinson_1to4_wideband_v4"
    if wk_arch.is_dir():
        audit_p03 = m1_m4_tools.m3_eval_audit(
            device_id="wilkinson_1to4_wideband_v4",
            archive_dir=wk_arch,
            claims=[
                {
                    "claim_id": "C1",
                    "claim_text": "Increasing w50_mm will improve return loss because the feed is mismatched.",
                    "cited_evidence_ids": ["F1"],
                    "causal_target": "w50_mm",
                    "controlled_comparison": True,
                }
            ],
        )
        assert audit_p03["claims"][0]["label"] == "Not Addressed"

        diag0 = m1_m4_tools.m2_diagnose(device_id="wilkinson_1to4_wideband_v4", archive_dir=wk_arch)
        self_contradictions = [
            {"controlled_variable": p["controlled_variable"], "verdict": "contradicted", "detail": "self-reported"}
            for p in diag0["registered_predictions"]
        ]
        diag_p04 = m1_m4_tools.m2_diagnose(
            device_id="wilkinson_1to4_wideband_v4",
            archive_dir=wk_arch,
            controlled_comparisons=self_contradictions,
        )
        assert len(diag_p04["surviving_hypotheses"]) == len(diag0["hypotheses"])
        assert all(not v["archive_verified"] for v in diag_p04["deterministic_verification"] if v["hypothesis_id"] != "H_model_validity")
        assert diag_p04["uniqueness_proven"] is False or not diag_p04["failing_metrics"]

    # P0-5: Partial preflight omits graph/L4 -> must fail closed
    partial_pre = run_dual_loop_preflight(presolve_inputs={"eps_r": 3.66, "h_mm": 0.762})
    assert partial_pre["allow_hfss_outer_loop"] is False
    assert partial_pre["constraint_graph"]["passed"] is False
    assert partial_pre["l4_realizability"]["realizable"] is False

    # P1-1 & P1-7: 4-port S=I4 -> implied_AR_dB is None & symptom compiler does not raise TypeError
    f5 = np.linspace(3.0, 4.0, 5)
    s_id4 = np.broadcast_to(np.eye(4, dtype=np.complex128), (5, 4, 4)).copy()
    t2_4 = symmetry_eigenmode_decomp(_make_ts(f5, s_id4))
    assert t2_4["c4_eigenmode"]["implied_AR_dB"] is None
    assert t2_4["c4_eigenmode"]["ar_status"] == "not_applicable_no_independent_feed_port"
    sym_4 = compile_first_principle_symptom_vector(_make_ts(f5, s_id4))
    assert sym_4["module"] == "M1_physics_reduction"

    # P1-2: Exact SRF delta_a perturbation norm (S22=0.9, SA=0.9 -> 1.85827)
    s21_v = math.sqrt(1.0 - 0.81)
    s_f2 = np.tile(np.array([[0.0, s21_v], [s21_v, 0.9]], dtype=np.complex128), (5, 1, 1))
    s_a1 = np.tile(np.array([[0.9]], dtype=np.complex128), (5, 1, 1))
    srf_exact = cascade_feed_array_srf(_make_ts(f5, s_f2), _make_ts(f5, s_a1))
    assert abs(srf_exact["max_coupling_perturbation_mag"] - 1.85827) < 1e-4

    # Verified P1-4 preservation: lossless 1-port parallel RLC Q_e=10
    f0_q, qe_true = 3.5, 10.0
    fq = np.linspace(3.45, 3.55, 2001)
    y_n = 1j * qe_true * (fq / f0_q - f0_q / fq)
    s_res = np.zeros((fq.size, 2, 2), dtype=np.complex128)
    s_res[:, 0, 0] = (1.0 - y_n) / (1.0 + y_n)
    t17_q = coupling_matrix_inband_summary(_make_ts(fq, s_res), target_band_ghz=(3.48, 3.52))
    assert abs(t17_q["estimated_q_e"] - 10.0) < 0.05

    # Verified P1-5 preservation: Rollett load circle satisfies |Gamma_in| == 1
    s11_r, s22_r, s12_r, s21_r = 0.2 + 0.1j, 0.3 + 0.05j, 0.5 + 0.2j, 0.4 - 0.1j
    s_rol = np.tile(np.array([[s11_r, s12_r], [s21_r, s22_r]], dtype=np.complex128), (5, 1, 1))
    t22_r = rollett_stability_and_gain_circles(_make_ts(f5, s_rol))
    c_l = complex(*t22_r["load_stability_circle"]["center"])
    r_l = float(t22_r["load_stability_circle"]["radius"])
    delta_r = s11_r * s22_r - s12_r * s21_r
    gl = c_l + r_l * np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 16))
    gin = (s11_r - delta_r * gl) / (1.0 - s22_r * gl)
    assert float(np.max(np.abs(np.abs(gin) - 1.0))) < 1e-3

    # P1-6: CMA lambda=1.0 -> significant mode but NOT radiator_resonant
    cm_nonres = characteristic_mode_analysis(np.array([[50.0 + 50.0j]], dtype=np.complex128))
    assert cm_nonres["significant_mode_count"] == 1 and cm_nonres["radiator_resonant"] is False

    # P1-8: P04 paper device (grid_mm=None) works cleanly in m2_diagnose and m3_coopt_propose(space_mapping)
    p04_arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "paper_p04_zhu_mwcl2005_uwb_mmr_v4"
    if p04_arch.is_dir():
        d_p04 = m1_m4_tools.m2_diagnose(device_id="paper_p04_zhu_mwcl2005_uwb_mmr_v4", archive_dir=p04_arch)
        assert d_p04["device_id"] == "paper_p04_zhu_mwcl2005_uwb_mmr_v4"
        sm_p04 = m1_m4_tools.m3_coopt_propose(
            device_id="paper_p04_zhu_mwcl2005_uwb_mmr_v4",
            archive_dir=p04_arch,
            method="space_mapping",
            space_mapping_args={"x_fine_history": [[7.7], [7.8]], "x_coarse_history": [[7.7], [7.8]], "x_coarse_opt": [7.85]},
        )
        assert sm_p04["circuit_level_prediction_unverified_by_hfss"] is True

    # P1-9: _propose_trial_overrides does not extrapolate multi-variable comparison
    prop_mv = _propose_trial_overrides(
        None,
        [{"hypothesis_id": "H1", "suspected_parameters": ["w_line_mm"]}],
        [{"hypothesis_id": "H1", "classification": "not_tested"}],
        [{"is_single_variable": False, "provenance_verified": True, "delta_pvs": 0.1, "changed_parameters": {"w_line_mm": {"delta": 0.1}}}],
        current_params={"w_line_mm": 1.0},
    )
    assert prop_mv is not None and prop_mv["strategy"] != "empirical_improving_extrapolation"

    # P1-11 & P1-12 & P1-13
    l4_low_f = l4_realizability_gate({"w_feed": 0.8}, lumped_elements=[{"name": "C1", "value": 1.0, "parasitic_pf": 1.0}], f0_ghz=0.5, tau_g_ps=200.0, tol_pct=0.05)
    l4_hi_f = l4_realizability_gate({"w_feed": 0.8}, lumped_elements=[{"name": "C1", "value": 1.0, "parasitic_pf": 1.0}], f0_ghz=28.0, tau_g_ps=200.0, tol_pct=0.05)
    assert l4_hi_f["mc_pass_rate"] <= l4_low_f["mc_pass_rate"]

    ck_sf = multi_fidelity_gp_predict([0.0, 1.0], [0.0, 1.0], [100.0], length_scale=0.1, noise=1e-6)
    ck = multi_fidelity_gp_predict([0.0, 1.0], [0.0, 1.0], [100.0], x_coarse=[0.0, 1.0], y_coarse=[0.0, 1.0], length_scale=0.1, noise=1e-6)
    assert ck["predicted_std"][0] > 1.35 and ck["predicted_std"][0] > ck_sf["predicted_std"][0] * 1.35

    route_unk = m4_route_decision(
        m1_report={"model_validity": {"status": "PASS"}, "physical_consistency": {"status": "UNKNOWN"}, "spec_compliance": {"status": "PASS"}},
        physics_reduction=None,
        hypotheses=[],
        verifications=[],
        machine_comps=[],
        solve_budget=5,
        solves_used=0,
    )
    assert route_unk["decision_token"] == "BLOCK_L0_INVALID"

    # P2-2 / P1-9 / P1-a / III-3: Missing or mismatched nested keys raise ToolError(INVALID_INPUT)
    with pytest.raises(ToolError) as e_sm:
        capabilities.invoke("rf_m3_coopt_propose", {"method": "space_mapping", "space_mapping_args": {}})
    assert e_sm.value.error["code"] == "INVALID_INPUT"
    with pytest.raises(ToolError) as e_ip:
        capabilities.invoke(
            "rf_m3_coopt_propose",
            {
                "method": "internal_port",
                "archive_dir": str(case_a),
                "internal_port_args": {"s_passive_path": "x", "internal_ports": [1], "candidate_loads": []},
            },
        )
    assert e_ip.value.error["code"] == "INVALID_INPUT"
    with pytest.raises(ToolError) as e_gp:
        capabilities.invoke("rf_m3_coopt_propose", {"method": "co_kriging", "gp_args": {"x_fine": [[1.0]]}})
    assert e_gp.value.error["code"] == "INVALID_INPUT"
    with pytest.raises(ToolError) as e_cg:
        capabilities.invoke("rf_m4_realizability_gate", {"constraint_graph": {"nodes": {}}})
    assert e_cg.value.error["code"] == "INVALID_INPUT"


def test_third_audit_13_fixes(tmp_path: Path, monkeypatch):
    from rf_agent.m3_coopt_and_routing import _propose_trial_overrides, m4_route_decision
    from rf_agent.physics_reduction import compact_physics_brief, compile_first_principle_symptom_vector

    # P0-5: compact_physics_brief must NOT emit heuristic bf_near into HFSS M1 gate
    f5 = np.linspace(3.0, 4.0, 5)
    s2 = np.tile(np.array([[0.1 + 0j, 0.8 + 0j], [0.8 + 0j, 0.1 + 0j]]), (5, 1, 1))
    brief = compact_physics_brief(compile_first_principle_symptom_vector(_make_ts(f5, s2)))
    assert "bf_near" not in brief

    # P0-4: advisory_only=True Bode-Fano never triggers TOPOLOGY_UPGRADE; routing carries advisory_only & unverified tag
    route_adv = m4_route_decision(
        m1_report={
            "model_validity": {"status": "PASS"},
            "physical_consistency": {"status": "PASS"},
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["s11_db"]},
        },
        physics_reduction={"bode_fano": {"near_physical_limit": True, "advisory_only": True}},
        hypotheses=[{"hypothesis_id": "H1", "suspected_parameters": ["w50_mm"]}],
        verifications=[{"hypothesis_id": "H1", "classification": "not_tested"}],
        machine_comps=[{"delta_pvs": 0.0}],
        solve_budget=5,
        solves_used=3,
        current_params={"w50_mm": 1.6},
    )
    assert route_adv["decision_token"] != "TOPOLOGY_UPGRADE"
    assert route_adv["advisory_only"] is True and route_adv["circuit_level_prediction_unverified_by_hfss"] is True

    # P0-7 & P1-12: Low MC yield warning does NOT block HFSS outer loop, while slot_gap_mm=0.05 fails DFM
    mc_warn_gate = run_dual_loop_preflight(
        graph_inputs={"nodes": {"feed": (0.0, 0.0, 5.0, 1.0)}, "conn_edges": [], "substrate_bbox": (-1.0, -1.0, 10.0, 5.0)},
        presolve_inputs={"eps_r": 3.66, "h_mm": 0.762, "z0_ohm": 50.0, "actual_w_mm": 1.6, "f_min_ghz": 2.4, "f_max_ghz": 4.2, "airbox_dist_mm": 35.0},
        realizability_inputs={"params": {"w50_mm": 1.6}, "lumped_elements": [{"name": "L1", "value": 8.0, "tol_pct": 0.2}], "tau_g_ps": 300.0},
    )
    assert mc_warn_gate["l4_realizability"]["realizable"] is False
    assert mc_warn_gate["l4_realizability"]["dfm_passed"] is True
    assert mc_warn_gate["allow_hfss_outer_loop"] is True

    l4_slot = l4_realizability_gate({"slot_gap_mm": 0.05, "side_w_mm": 0.10})
    assert l4_slot["dfm_passed"] is False and len(l4_slot["dfm_violations"]) == 2

    # P1-4: Extrapolation advances from trial value (4.5 -> 4.3), not re-submitting base+delta
    ext_prop = _propose_trial_overrides(
        None,
        [{"hypothesis_id": "H1", "suspected_parameters": ["cav1_len_mm"]}],
        [{"hypothesis_id": "H1", "classification": "not_tested"}],
        [{"is_single_variable": True, "provenance_verified": True, "delta_pvs": 0.05, "changed_parameters": {"cav1_len_mm": {"base": 4.7, "trial": 4.5, "delta": -0.2}}}],
        current_params={"cav1_len_mm": 4.7},
    )
    assert ext_prop["parameter_overrides"]["cav1_len_mm"] == pytest.approx(4.3)

    # P1-5: Integer 1 in expected_signs does not cause false Premise Collapse
    int_mono = check_monotonicity_conflict(
        [{"comparison_id": "CMP1", "changed_parameters": {"x": {"delta": 0.1}}, "delta_pvs": 0.05}],
        expected_signs={"x:pvs": 1},
    )
    assert int_mono["premise_collapse"] is False

    # P1-9: Underdetermined Jacobian (< param count) returns available=False
    case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
    trial_win = m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / "b_ds_115746" / "t2_cav_center_28g"
    if (case_a / "evidence.json").is_file() and (trial_win / "evidence.json").is_file():
        diag_j = m1_m4_tools.m2_diagnose(device_id="mmw_28g_siw_bpf_v4", archive_dir=case_a, trial_archive_dirs=[trial_win])
        assert diag_j["jacobian_sensitivity"]["available"] is False
        assert diag_j["jacobian_sensitivity"]["reason"] == "underdetermined_samples_lt_params"

    # P1-11: Co-Kriging minimize=True selects lower-S11 candidate and scales std by signal variance
    ck_min = multi_fidelity_gp_predict([0.0, 1.0], [-20.0, -2.0], [0.05, 0.95], minimize=True, length_scale=0.1)
    assert ck_min["best_candidate_idx"] == 0 and ck_min["predicted_std"][0] > 0.0

    # P1-13 part 2: BFS detects disconnected A-B and C-D two-island constraint graph
    two_islands = validate_constraint_graph_invariants(
        nodes={"A": (0.0, 0.0, 1.0, 1.0), "B": (0.8, 0.0, 2.0, 1.0), "C": (5.0, 0.0, 6.0, 1.0), "D": (5.8, 0.0, 7.0, 1.0)},
        conn_edges=[("A", "B"), ("C", "D")],
        substrate_bbox=(-1.0, -1.0, 9.0, 3.0),
    )
    assert two_islands["passed"] is False
    assert any("disconnected_components:2" in v for v in two_islands["connectivity_failures"])

    # P2: TDR transmission one-way distance & internal_port validation & Muntoni contiguous BW
    tdr_tx = tdr_impulse_response(_make_ts(np.linspace(1.0, 5.0, 41), np.tile(s2[0], (41, 1, 1))), port_i=1, port_j=0)
    tdr_rx = tdr_impulse_response(_make_ts(np.linspace(1.0, 5.0, 41), np.tile(s2[0], (41, 1, 1))), port_i=0, port_j=0)
    assert tdr_tx["spatial_resolution_mm"] == pytest.approx(2.0 * tdr_rx["spatial_resolution_mm"], abs=0.02)

    with pytest.raises(ValueError, match="disjoint"):
        internal_port_partition_coopt(_make_ts(f5, np.zeros((5, 3, 3))), external_ports=[0, 1], internal_ports=[1, 2], candidate_terminations=[{"gamma": 0.0}])

    f_m = np.linspace(1.8, 3.3, 16)
    s_m = np.full((16, 1, 1), 0.8 + 0j, dtype=np.complex128)  # -1.9 dB everywhere except 2 isolated dips
    s_m[2, 0, 0] = 0.2 + 0j   # 2.0 GHz
    s_m[14, 0, 0] = 0.2 + 0j  # 3.2 GHz
    mun_sc = m1_m4_tools._score_partial_muntoni_s11(_make_ts(f_m, s_m))
    assert mun_sc["metrics"][1]["worst_value"] == 0.0

    # P0-2 (scoped audit dir) & P1-14 (stale SHA audit -> UNKNOWN) & P2 consecutive default=0 inside tmp_path
    arch = tmp_path / "case_tmp"
    (arch / "audit_3d").mkdir(parents=True)
    (arch / "dev.aedt").write_text("new_aedt_bytes", encoding="utf-8")
    (arch / "dev.s1p").write_text("# GHZ S MA R 50\n2.4 0.1 0\n2.6 0.1 0\n", encoding="utf-8")
    (arch / "convergence.prop").write_text("Passes=10\nDeltaS=0.01\nConverged=true\n", encoding="utf-8")
    (arch / "audit_3d" / "audit_3d.json").write_text(json.dumps({"checks_passed": True, "aedt_sha256": "deadbeef_old_sha"}), encoding="utf-8")
    monkeypatch.setenv("RF_BLIND_SANDBOX", "1")
    monkeypatch.setenv("RF_BLIND_CASE_ROOT", str(arch))
    m1_stale = m1_m4_tools.m1_validity_gate(archive_dir=arch)
    assert m1_stale["model_validity"]["checks"]["geometry_3d_audit"] == "UNKNOWN"
    assert m1_stale["model_validity"]["checks"]["convergence_gate"] == "FAIL"


def test_iter4_matched_band_multiband_and_joint_hints():
    from rf_agent.fault_injection import assert_no_ground_truth_leakage

    blind_root = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases"

    case_g = blind_root / "case_g"
    if (case_g / "evidence.json").is_file():
        pr_g = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_g)})
        assert 3.05 <= pr_g["observed_center_ghz"] <= 3.20
        assert 0.87 <= pr_g["warm_start_length_scale_hint"] <= 0.92
        assert pr_g["scale_hint_applicable"] is True
        pl_g = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_g), "solve_budget": 3, "solves_used": 0})
        jh_g = pl_g["budget_aware_joint_hint"]
        assert jh_g is not None and jh_g["circuit_level_prediction_unverified_by_hfss"] is True
        ov_g = jh_g["parameter_overrides"]
        assert ov_g["sec1_horiz_mm"] < 7.0 and ov_g["sec2_len_mm"] < 10.2
        assert ov_g["r1_ohm"] > 45.0 and ov_g["r2_ohm"] > 80.0
        assert_no_ground_truth_leakage(pl_g)

    case_f = blind_root / "case_f"
    if (case_f / "evidence.json").is_file():
        pr_f = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_coupler_v4", "archive_dir": str(case_f)})
        assert pr_f["scale_hint_applicable"] is False
        assert pr_f["warm_start_length_scale_hint"] == 1.0
        assert pr_f["matched_band_analysis"]["truncated_low"] is True
        assert pr_f["band_checkpoints"][-1]["s11_db"] > -8.0
        assert pr_f["band_checkpoints"][0]["split_s21_minus_s31_db"] > 1.0
        pl_f = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": "mmw_28g_siw_coupler_v4", "archive_dir": str(case_f), "solve_budget": 3, "solves_used": 0})
        jh_f = pl_f["budget_aware_joint_hint"]
        assert jh_f is not None
        assert jh_f["parameter_overrides"]["w_coup_mm"] < 11.9
        assert jh_f["parameter_overrides"]["l_ap_mm"] > 7.6
        assert_no_ground_truth_leakage(pl_f)

    case_e = blind_root / "case_e"
    if (case_e / "evidence.json").is_file():
        m1_e = capabilities.invoke("rf_m1_validity_gate", {"device_id": "paper_alazemi_jmw2025_triband_blc_v4", "archive_dir": str(case_e)})
        assert len(json.dumps(m1_e, ensure_ascii=True)) < 7800
        assert m1_e["engineering_diagnostics"]["tightest_metric"] is not None
        assert "_truncated_count" not in (m1_e["engineering_diagnostics"].get("current_parameters") or {})
        pr_e = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "paper_alazemi_jmw2025_triband_blc_v4", "archive_dir": str(case_e)})
        assert pr_e["multi_band"] is True
        assert pr_e["scale_hint_applicable"] is False
        assert pr_e["warm_start_length_scale_hint"] == 1.0
        assert len(pr_e["matched_band_analysis"]["per_band_notches"]) == 3
        assert [row["target_ghz"] for row in pr_e["matched_band_analysis"]["per_band_notches"]] == [1.5, 2.4, 4.2]
        pl_e = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": "paper_alazemi_jmw2025_triband_blc_v4", "archive_dir": str(case_e), "solve_budget": 3, "solves_used": 0})
        jh_e = pl_e["budget_aware_joint_hint"]
        assert jh_e is not None
        ov_e = jh_e["parameter_overrides"]
        assert ov_e["l11_mm"] > 6.8 and ov_e["l12_mm"] > 7.1
        assert ov_e["l5_mm"] < 11.0 and ov_e["l6_mm"] < 11.0
        assert_no_ground_truth_leakage(pl_e)

    case_a = blind_root / "case_a"
    if (case_a / "evidence.json").is_file():
        pr_a = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a)})
        assert pr_a["scale_hint_applicable"] is True
        assert pr_a["warm_start_length_scale_hint"] < 0.985

    for cid, dev in (
        ("case_a", "mmw_28g_siw_bpf_v4"),
        ("case_d", "paper_yang_tmtt2025_wr34_fdc_5_4_v4"),
        ("case_e", "paper_alazemi_jmw2025_triband_blc_v4"),
        ("case_f", "mmw_28g_siw_coupler_v4"),
        ("case_g", "wilkinson_1to4_wideband_v4"),
    ):
        cdir = blind_root / cid
        if (cdir / "evidence.json").is_file():
            pl_c = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": dev, "archive_dir": str(cdir), "solve_budget": 3, "solves_used": 0})
            assert len(json.dumps(pl_c, ensure_ascii=False)) < 7500
            assert_no_ground_truth_leakage(pl_c)

    t1_opus = m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / "f_claude_112232" / "caseF_t1_wcoup11p2"
    t2_opus = m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / "f_claude_112232" / "caseF_t2_wc11p2_lap8p5"
    if (case_f / "evidence.json").is_file() and (t2_opus / "evidence.json").is_file():
        pl_t2 = capabilities.invoke(
            "rf_task_decompose_plan_loop",
            {
                "device_id": "mmw_28g_siw_coupler_v4",
                "archive_dir": str(case_f),
                "trial_archive_dirs": [str(t1_opus), str(t2_opus)],
                "solve_budget": 3,
                "solves_used": 2,
            },
        )
        assert len(json.dumps(pl_t2, ensure_ascii=False)) < 7500
        jh_t2 = pl_t2["budget_aware_joint_hint"]
        assert jh_t2 is not None
        assert "w_coup_mm" not in jh_t2["parameter_overrides"]
        assert 8.75 <= jh_t2["parameter_overrides"]["l_ap_mm"] <= 9.0
        assert_no_ground_truth_leakage(pl_t2)


def test_iter7_dispersion_antenna_and_alazemi_upgrades():
    from rf_agent.fault_injection import assert_no_ground_truth_leakage

    blind_root = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases"

    # 1. 1-port wideband CP stacked patch antenna matched-band center (~2.575 GHz vs stale 2.87 GHz notch)
    mun_arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "paper_muntoni_access2024_cp_stacked_v4"
    if (mun_arch / "native.s1p").is_file():
        pr_m = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "paper_muntoni_access2024_cp_stacked_v4", "archive_dir": str(mun_arch)})
        assert 2.50 <= pr_m["observed_center_ghz"] <= 2.65
        assert pr_m["matched_band_analysis"]["center_method"] == "s11_matched_band"
        assert pr_m["scale_hint_applicable"] is True

    # 2. case_a TE10 waveguide dispersion scaling: [4.65, 5.05] -> [4.30, 4.65] (vs TEM ~[4.45, 4.85])
    case_a = blind_root / "case_a"
    if (case_a / "evidence.json").is_file():
        pl_a = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a), "solve_budget": 3, "solves_used": 0})
        jh_a = pl_a["budget_aware_joint_hint"]
        assert jh_a is not None
        ov_a = jh_a["parameter_overrides"]
        assert 4.20 <= ov_a["cav1_len_mm"] <= 4.35
        assert 4.60 <= ov_a["cav2_len_mm"] <= 4.75
        assert "dispersion" in jh_a["rationale"].lower()
        assert_no_ground_truth_leakage(pl_a)

    # 3. case_e Iter-7 L_trunk + Hammerstad-Bekkadahl open-stub l_qw
    case_e = blind_root / "case_e"
    if (case_e / "evidence.json").is_file():
        pl_e = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": "paper_alazemi_jmw2025_triband_blc_v4", "archive_dir": str(case_e), "solve_budget": 3, "solves_used": 0})
        jh_e = pl_e["budget_aware_joint_hint"]
        assert jh_e is not None
        ov_e = jh_e["parameter_overrides"]
        assert 8.9 <= ov_e["l11_mm"] <= 9.3
        assert 9.3 <= ov_e["l12_mm"] <= 9.7
        assert 9.5 <= ov_e["l5_mm"] <= 9.8
        assert 9.5 <= ov_e["l6_mm"] <= 9.8
        assert_no_ground_truth_leakage(pl_e)


def test_iter8_usability_farfield_cp_and_z11_checkpoints():
    from jsonschema import Draft202012Validator
    from rf_agent.fault_injection import assert_no_ground_truth_leakage

    blind_root = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases"

    # 1. _normalize_lossless_json turns NaN/Inf into None without breaking lossless JSON
    sanitized = capabilities._normalize_lossless_json({"ok": -0.0, "bad": [float("nan"), float("inf")]})
    assert math.copysign(1.0, sanitized["ok"]) > 0.0
    assert sanitized["bad"] == [None, None]

    # 2. rf_m4_realizability_gate accepts nested dicts, metadata strings, and band_ghz in presolve_checks
    case_f = blind_root / "case_f"
    if (case_f / "evidence.json").is_file():
        rg = capabilities.invoke(
            "rf_m4_realizability_gate",
            {
                "device_id": "mmw_28g_siw_coupler_v4",
                "archive_dir": str(case_f),
                "params": {
                    "current_parameters": {"w_coup_mm": 11.2, "l_ap_mm": 8.85},
                    "substrate": "RT5880",
                    "grid_mm": 0.05,
                },
                "presolve_checks": {"band_ghz": [27.3, 28.7], "eps_r": 2.2, "h_mm": 0.254, "target_center_ghz": 28.0},
            },
        )
        assert rg["l4_realizability"]["realizable"] is True

    # 3. rf_m4_submit_trial schema allows omitting request_id and base_archive_dir (using archive_dir alias) + 64-char trial_name
    trial_schema = capabilities._TOOLS["rf_m4_submit_trial"].input_schema
    assert Draft202012Validator(trial_schema).is_valid(
        {
            "device_id": "mmw_28g_siw_bpf_v4",
            "archive_dir": "runs/rf_agent/blind_cases/case_a",
            "trial_name": "b" * 60,
            "parameter_overrides": {"cav1_len_mm": 4.3},
        }
    )

    # 4. band_checkpoints include Z11(f) and all 6 blind cases stay < 7.5 KB with zero leakage
    for cid, dev in (
        ("case_a", "mmw_28g_siw_bpf_v4"),
        ("case_d", "paper_yang_tmtt2025_wr34_fdc_5_4_v4"),
        ("case_e", "paper_alazemi_jmw2025_triband_blc_v4"),
        ("case_f", "mmw_28g_siw_coupler_v4"),
        ("case_g", "wilkinson_1to4_wideband_v4"),
        ("case_h", "paper_muntoni_access2024_cp_stacked_v4"),
    ):
        cdir = blind_root / cid
        if (cdir / "evidence.json").is_file():
            pr = capabilities.invoke("rf_m1_physics_reduce", {"device_id": dev, "archive_dir": str(cdir)})
            assert "z11_r_ohm" in pr["band_checkpoints"][0] and "z11_x_ohm" in pr["band_checkpoints"][0]
            pl = capabilities.invoke("rf_task_decompose_plan_loop", {"device_id": dev, "archive_dir": str(cdir), "solve_budget": 3, "solves_used": 0})
            assert len(json.dumps(pl, ensure_ascii=False)) < 7500
            assert_no_ground_truth_leakage(pl)

    # 5. case_h far_field_cp AR(f) diagnostics surfaced cleanly
    case_h = blind_root / "case_h"
    if (case_h / "far_field_summary.json").is_file():
        m1_h = capabilities.invoke("rf_m1_validity_gate", {"device_id": "paper_muntoni_access2024_cp_stacked_v4", "archive_dir": str(case_h)})
        ff_cp = m1_h["engineering_diagnostics"]["far_field_cp"]
        assert ff_cp["ar_min_freq_ghz"] < 2.3
        assert ff_cp["ar_center_vs_f0_ghz"] < -0.3

    # 6. case_e 4.2 GHz capacitive mismatch triggers l3_mm / l4_mm alignment hint
    t2_e = m1_m4_tools.ROOT / "runs" / "rf_agent" / "m4_t" / "e_claude_200638" / "case_e_t2_w1p1_l5l6_9p6"
    case_e = blind_root / "case_e"
    if (case_e / "evidence.json").is_file() and (t2_e / "evidence.json").is_file():
        pl_e2 = capabilities.invoke(
            "rf_task_decompose_plan_loop",
            {
                "device_id": "paper_alazemi_jmw2025_triband_blc_v4",
                "archive_dir": str(case_e),
                "trial_archive_dirs": [str(t2_e)],
                "solve_budget": 3,
                "solves_used": 2,
            },
        )
        jh_e2 = pl_e2["budget_aware_joint_hint"]
        assert jh_e2 is not None
        assert jh_e2["parameter_overrides"]["l3_mm"] > 6.7
        assert jh_e2["parameter_overrides"]["l4_mm"] > 2.5


def test_iter9_2port_filter_pole_zero_and_group_delay_extraction():
    from rf_agent import physics_reduction as pr

    freqs = np.linspace(24.0, 26.0, 201)
    # Construct passive 2-port bandpass response with 2 in-band poles (24.92, 25.08 GHz)
    # and 4 stopband transmission zeros (24.30, 24.60, 25.40, 25.70 GHz).
    pb = 1.0 / (1.0 + ((freqs - 25.0) / 0.20) ** 4)
    zeros = [24.30, 24.60, 25.40, 25.70]
    tz_factor = np.ones_like(freqs)
    for fz in zeros:
        tz_factor *= np.sqrt(((freqs - fz) ** 2 + 0.002 ** 2) / ((freqs - fz) ** 2 + 0.05 ** 2))
    s21_mag = np.clip(0.92 * pb * tz_factor, 1e-5, 0.99)
    # Non-linear phase inside passband (~1.2 ns + dispersion ripple)
    phase_rad = -2.0 * np.pi * 1.2 * (freqs - 25.0) - 0.15 * np.sin(8.0 * (freqs - 25.0))
    s21 = s21_mag * np.exp(1j * phase_rad)
    # Two in-band S11 poles at 24.92 and 25.08 GHz
    s11_mag = np.sqrt(np.clip(1.0 - s21_mag ** 2, 1e-6, 0.9999))
    for fp in (24.92, 25.08):
        s11_mag = np.minimum(s11_mag, 0.04 + 0.5 * ((freqs - fp) / 0.08) ** 2)
    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11_mag
    s_mat[:, 1, 1] = s11_mag
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21

    ts_parsed = {"n_ports": 2, "freqs_ghz": freqs, "S": s_mat, "z0_ohm": 50.0}
    res = pr.compile_first_principle_symptom_vector(
        ts_parsed,
        target_band_ghz=(24.85, 25.15),
        f0_ghz=25.0,
        s11_limit_db=-15.0,
    )
    fpz = res["filter_pole_zero_summary"]
    lo_tz = [x["f_ghz"] for x in fpz["lower_tz"]]
    hi_tz = [x["f_ghz"] for x in fpz["upper_tz"]]
    poles = [x["f_ghz"] for x in fpz["s11_inband_poles_ghz"]]
    gd = fpz["passband_group_delay_ns"]
    assert len(lo_tz) >= 2 and any(abs(f - 24.60) <= 0.02 for f in lo_tz) and any(abs(f - 24.30) <= 0.02 for f in lo_tz)
    assert len(hi_tz) >= 2 and any(abs(f - 25.40) <= 0.02 for f in hi_tz) and any(abs(f - 25.70) <= 0.02 for f in hi_tz)
    assert len(poles) >= 2
    assert gd is not None and gd["min_ns"] > 0.5 and gd["ripple_ns"] > 0.0
