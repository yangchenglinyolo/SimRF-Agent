"""Unit tests for experimental M5/M6 research protocol and unit-invariant normalized Jacobian."""

from __future__ import annotations

import math
import pytest

from rf_agent.m5_m6_research import (
    ResearchIdeaCard,
    compare_design_space_expansions,
    normalized_jacobian_analysis,
)


def test_normalized_jacobian_is_strictly_unit_invariant() -> None:
    """Scaling output metrics (deg -> rad) or input vars (mm -> um) must leave J_tilde, SVD, and angles identical."""
    # Columns: w_sh_mm, l_st_ser_mm; Rows: amp (dB), phase (deg), s11 (dB)
    J_deg_mm = [
        [3.10, -0.2083],
        [22.2525, -2.4183],
        [2.50, -0.1233],
    ]
    dx_mm = [0.4, 0.6]
    dy_deg = [0.3, 3.0, 20.0]

    res_deg = normalized_jacobian_analysis(
        J_deg_mm,
        dx_mm,
        dy_deg,
        ["w_sh_mm", "l_st_ser_mm"],
        ["amp_db", "phase", "s11_db"],
        source_label="TEST_DEG_MM",
        signed_response=False,
        residual_vector=[2.0, 15.0, 12.0],
    )

    # Convert row 2 (phase) from deg to rad, and col 1 from mm to um (x1000)
    deg_to_rad = math.pi / 180.0
    J_rad_um = [
        [3.10 / 1000.0, -0.2083],
        [(22.2525 * deg_to_rad) / 1000.0, -2.4183 * deg_to_rad],
        [2.50 / 1000.0, -0.1233],
    ]
    dx_um_mm = [0.4 * 1000.0, 0.6]
    dy_rad = [0.3, 3.0 * deg_to_rad, 20.0]

    res_rad = normalized_jacobian_analysis(
        J_rad_um,
        dx_um_mm,
        dy_rad,
        ["w_sh_um", "l_st_ser_mm"],
        ["amp_db", "phase", "s11_db"],
        source_label="TEST_RAD_UM",
        signed_response=False,
        residual_vector=[2.0, 15.0 * deg_to_rad, 12.0],
    )

    for r_deg, r_rad in zip(res_deg["J_tilde"], res_rad["J_tilde"]):
        assert r_deg == pytest.approx(r_rad, abs=1e-6)
    assert res_deg["singular_values"] == pytest.approx(res_rad["singular_values"], abs=1e-6)
    assert res_deg["condition_number"] == pytest.approx(res_rad["condition_number"], rel=1e-6)
    assert res_deg["effective_rank_entropy"] == pytest.approx(res_rad["effective_rank_entropy"], abs=1e-4)
    assert res_deg["max_pairwise_decoupling_angle_deg"] == pytest.approx(
        res_rad["max_pairwise_decoupling_angle_deg"], abs=1e-3
    )
    for k in res_deg["linearized_reachability"]:
        assert res_deg["linearized_reachability"][k] == pytest.approx(res_rad["linearized_reachability"][k], abs=1e-6)


def test_m5_card_requires_pre_sim_registration_and_valid_fields() -> None:
    card = ResearchIdeaCard(
        idea_id="B1_sir_absf",
        task_id="task_b",
        title="Stepped-impedance absorptive arm",
        physical_basis="Controls resonator harmonic spacing and admittance slope at stopband edges.",
        literature_refs=[{"authors": "Psychogiou et al.", "venue": "IEEE TMTT 2017", "doi": "10.1109/TMTT.2017.2734086"}],
        math_model="ABCD matrix of SIR shunt arm + 0805 resistor termination",
        expected_effect="Improve 3.3 GHz S11 below -15 dB while preserving 3.5 GHz notch",
        side_effects="May tighten upper passband skirt if Z_high/Z_low ratio exceeds 3",
        falsification_condition="HFSS 3.3-3.7 GHz min absorption < 94% or S11 > -13 dB",
        verification_cost={"circuit_runs": 1, "hfss_runs_budget": 1},
        novelty_classification="structural_improvement",
        pre_sim_prediction={"stopband_min_abs_pct": 97.5, "stopband_max_s11_db": -16.5},
        acceptance_gate={"stopband_max_s21_db": -20.0, "stopband_max_s11_db": -15.0},
    )
    payload = card.to_dict()
    assert payload["experimental_module"] == "M5_M6_EXPERIMENTAL"

    card.status = "hfss_tested"
    with pytest.raises(ValueError, match="post_sim_comparison"):
        card.validate()


def test_m6_compare_design_space_expansions_ranks_higher_dof_candidate() -> None:
    base = normalized_jacobian_analysis(
        [[2.0, 1.9], [2.0, 2.0]],
        [0.5, 0.5],
        [0.3, 3.0],
        ["x1", "x2"],
        ["amp", "phase"],
        source_label="CIRCUIT_BASE",
        signed_response=True,
        residual_vector=[0.6, 4.0],
    )
    exp_good = normalized_jacobian_analysis(
        [[2.0, 0.05], [0.05, 6.0]],
        [0.5, 0.5],
        [0.3, 3.0],
        ["x1", "x_new"],
        ["amp", "phase"],
        source_label="CIRCUIT_EXP_GOOD",
        signed_response=True,
        residual_vector=[0.6, 4.0],
    )
    comp = compare_design_space_expansions("base", base, {"exp_good": exp_good})
    assert comp["experimental_m6"] is True
    assert comp["ranked_expansions"][0]["adds_effective_dof"] is True
    assert comp["ranked_expansions"][0]["effective_rank_entropy"] > base["effective_rank_entropy"]
