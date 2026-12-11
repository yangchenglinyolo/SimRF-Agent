"""Unit tests for Idea 1 (tool abstention) and Idea 4 (episodic sensitivity memory)."""

from __future__ import annotations

import copy

from rf_agent.episodic_memory import build_episodic_memory
from rf_agent.tool_abstention import ABSTAIN, ACT, BOUND_ONLY, apply_selective_abstention, evaluate_tool_gates


def _sample_card(
    *,
    physically_valid: bool = True,
    meets_reflection: bool = False,
    truncated: bool = False,
    observed_center_ghz: float | None = 3.25,
    scale_factor: float = 0.9286,
    warnings: list[str] | None = None,
    scaling_error: str | None = None,
    has_scaling_candidate: bool = True,
    has_port_side_match: bool = True,
    psm_at_bound: bool = False,
    directional_hint: str = "z_real_high_adjust_z0_or_ratio",
    steep_notches: list[str] | None = None,
    split_meets: bool = False,
    max_abs_split_db: float = 1.4,
    iso_meets: bool = False,
) -> dict:
    card: dict = {
        "band_ghz": [3.1, 3.9],
        "center_ghz": 3.5,
        "samples_in_band": 17,
        "validity": {"passive": physically_valid, "lambda_min": 0.01, "lambda_min_ghz": 3.5, "physically_valid": physically_valid},
        "reflection": [{"port": 1, "in_band_worst_db": -16.0 if meets_reflection else -9.0, "worst_ghz": 3.9, "covers_band": meets_reflection}],
        "impedance": [
            {
                "port": 1,
                "at_worst": {"port": "P1", "freq_ghz": 3.9, "r_norm": 1.3, "x_norm": 0.2, "tag": "high_r", "directional_hint": directional_hint},
                "at_centre": {"port": "P1", "freq_ghz": 3.5, "r_norm": 1.1, "x_norm": 0.0, "tag": "near_50", "directional_hint": "well_matched"},
                "steep_notches": list(steep_notches or []),
            }
        ],
        "meets_reflection_limit": meets_reflection,
        "detuning": (
            {"port": 1, "observed_center_ghz": None, "reason": "no contiguous run below -15.0 dB"}
            if observed_center_ghz is None
            else {
                "port": 1,
                "observed_center_ghz": observed_center_ghz,
                "run_ghz": [3.1, 3.4],
                "sweep_ghz": [3.1, 3.9],
                "basis": "in_band",
                "scale_factor": scale_factor,
                "truncated": truncated,
                "truncated_low": truncated,
                "truncated_high": False,
                "center_bound": "upper_bound" if truncated else "exact",
                "min_s11_ghz": 3.1 if truncated else observed_center_ghz,
                "min_s11_db": -16.2,
            }
        ),
        "network": {
            "split": {"max_abs_split_db": max_abs_split_db, "meets_limit": split_meets},
            "isolation": {"worst_db": -12.0 if not iso_meets else -18.0, "meets_limit": iso_meets},
        },
        "next_actions": [
            "Consider scaling resonant parameters with scaling_candidate (arm_length_mm -> 14.2)",
            "Try 43 ohm, 7.3 mm port-section match to widen RL band",
            "Inspect coupling balance (1.4 dB exceeds limit)",
        ],
    }
    if scaling_error is not None:
        card["scaling_error"] = scaling_error
    if has_scaling_candidate:
        card["scaling_candidate"] = {
            "scale_factor": scale_factor,
            "proposed_parameters": {"arm_length_mm": 14.2, "series_width_mm": 1.9},
            "warnings": list(warnings or []),
        }
    if has_port_side_match:
        card["port_side_match"] = {
            "z_section_ohm": 43.0,
            "length_mm": 7.3,
            "at_search_bound": psm_at_bound,
        }
    return card


def test_port_side_match_abstention_on_fixed_topology():
    card = _sample_card()
    gates = evaluate_tool_gates(card, editable_params=["arm_length_mm", "series_width_mm", "shunt_width_mm"], fixed_topology=True)
    assert gates["gates"]["port_side_match"]["decision"] == ABSTAIN
    assert "fixed_topology_no_editable_feed_section" in gates["gates"]["port_side_match"]["reasons"]

    # Allowed when explicit feed width + length pair are editable.
    gates_feed = evaluate_tool_gates(
        card,
        editable_params=["arm_length_mm", "feed_width_mm", "feed_length_mm"],
        fixed_topology=True,
    )
    assert gates_feed["gates"]["port_side_match"]["decision"] == ACT

    # BOUND_ONLY when at_search_bound=True.
    card_bound = _sample_card(psm_at_bound=True)
    gates_bound = evaluate_tool_gates(
        card_bound,
        editable_params=["arm_length_mm", "feed_width_mm", "feed_length_mm"],
        fixed_topology=True,
    )
    assert gates_bound["gates"]["port_side_match"]["decision"] == BOUND_ONLY


def test_frequency_scaling_gates_and_abstention_cases():
    editable = ["arm_length_mm", "series_width_mm"]
    # Clean single-band detuning -> ACT
    clean = evaluate_tool_gates(_sample_card(), editable_params=editable)
    assert clean["gates"]["frequency_scaling"]["decision"] == ACT

    # Truncated sweep -> BOUND_ONLY
    trunc = evaluate_tool_gates(_sample_card(truncated=True), editable_params=editable)
    assert trunc["gates"]["frequency_scaling"]["decision"] == BOUND_ONLY

    # Multi-band / meets_reflection / physically invalid / scaling_error -> ABSTAIN
    for kwargs in (
        {"multi_band": True},
        {},
    ):
        c = _sample_card()
        g = evaluate_tool_gates(c, editable_params=editable, **kwargs)
        if kwargs.get("multi_band"):
            assert g["gates"]["frequency_scaling"]["decision"] == ABSTAIN

    assert evaluate_tool_gates(_sample_card(meets_reflection=True), editable_params=editable)["gates"]["frequency_scaling"]["decision"] == ABSTAIN
    assert evaluate_tool_gates(_sample_card(physically_valid=False), editable_params=editable)["gates"]["frequency_scaling"]["decision"] == ABSTAIN
    assert evaluate_tool_gates(_sample_card(scaling_error="bounds conflict"), editable_params=editable)["gates"]["frequency_scaling"]["decision"] == ABSTAIN

    # Width/height mismatch warning -> BOUND_ONLY
    warn_gate = evaluate_tool_gates(
        _sample_card(warnings=["width scaling may violate substrate height h"]),
        editable_params=editable,
    )
    assert warn_gate["gates"]["frequency_scaling"]["decision"] == BOUND_ONLY


def test_impedance_hint_and_apply_selective_abstention_immutability():
    # Heuristic electrical-length or steep notch -> BOUND_ONLY
    c_heur = _sample_card(directional_hint="port_plane_capacitive_heuristic_sign_depends_on_electrical_length")
    assert evaluate_tool_gates(c_heur)["gates"]["impedance_hint"]["decision"] == BOUND_ONLY

    c_notch = _sample_card(steep_notches=["P1 steep notch near 3.45 GHz"])
    assert evaluate_tool_gates(c_notch)["gates"]["impedance_hint"]["decision"] == BOUND_ONLY

    # Clean hint -> ACT
    c_clean = _sample_card()
    assert evaluate_tool_gates(c_clean)["gates"]["impedance_hint"]["decision"] == ACT

    # apply_selective_abstention does not mutate input card, strips abstained payloads, cleans next_actions, keeps network ACT
    snapshot = copy.deepcopy(c_clean)
    filtered = apply_selective_abstention(
        c_clean,
        editable_params=["arm_length_mm", "series_width_mm"],
        fixed_topology=True,
        split_limit_db=1.0,
    )
    assert c_clean == snapshot
    assert "port_side_match" not in filtered
    assert "port_side_match" in filtered["suppressed_tools"]
    assert not any("43 ohm" in a or "port-section" in a for a in filtered["next_actions"])
    assert filtered["tool_gates"]["gates"]["network_coupling"]["decision"] == ACT
    assert filtered["tool_gates"]["gates"]["frequency_scaling"]["decision"] == ACT


def test_episodic_memory_best_anchor_rollback_and_failed_steps():
    baseline_params = {"arm_length_mm": 15.3, "series_width_mm": 2.1, "shunt_width_mm": 1.6}
    baseline_margins = {"band_RL_db": -7.6, "band_iso_db": -6.0, "band_balance_db": -2.0}
    steps = [
        {
            "job": "j1",
            "state": "completed",
            "decision": {"edit": {"arm_length_mm": 13.6}},
            "margins": {"band_RL_db": -0.7, "band_iso_db": -1.7, "band_balance_db": -3.5},
        },
        {
            "job": "j_timeout",
            "state": "timed_out",
            "decision": {"edit": {"arm_length_mm": 99.0}},
            "margins": None,
        },
        {
            "job": "j2",
            "state": "completed",
            "decision": {"edit": {"series_width_mm": 2.8}},
            "margins": {"band_RL_db": -1.2, "band_iso_db": -0.6, "band_balance_db": -0.2},
        },
        {
            "job": "j3_regress",
            "state": "completed",
            "decision": {"edit": {"series_width_mm": 3.4}},
            "margins": {"band_RL_db": -3.0, "band_iso_db": -2.5, "band_balance_db": -1.5},
        },
    ]

    mem = build_episodic_memory(
        baseline_params,
        baseline_margins,
        steps,
        ["arm_length_mm", "series_width_mm", "shunt_width_mm"],
    )
    assert len(mem["nodes"]) == 4  # root + 3 completed
    assert len(mem["failed_attempts"]) == 1 and mem["failed_attempts"][0]["job"] == "j_timeout"
    assert mem["current_node"]["params"]["arm_length_mm"] == 13.6  # timeout 99.0 never applied
    assert mem["best_node"]["job"] == "j2"
    assert mem["regressed_from_best"] is True
    assert mem["rollback_to_best_edit"] == {"series_width_mm": 2.8}
    assert mem["parameter_coverage"]["shunt_width_mm"]["unexplored"] is True
    assert mem["parameter_coverage"]["series_width_mm"]["unexplored"] is False


def test_episodic_memory_secants_brackets_duplicates_and_coupled_2x2():
    # Exact linear 2x2 problem around (x=10.0, y=2.0) with true optimum at (x=10.2, y=2.4):
    # m1 = -0.5 + 2.0*(x - 10.0) + 0.5*(y - 2.0)  -> at (10.2, 2.4): +0.1
    # m2 = -1.2 - 0.5*(x - 10.0) + 3.0*(y - 2.0)  -> at (10.2, 2.4): -0.1 (wait: make optimum +0.2 at (10.3, 2.4))
    # Let true targets m1 = +0.2, m2 = +0.2 at (10.3, 2.5):
    # m1(x, y) = 0.2 + 2.0*(x - 10.3) + 0.5*(y - 2.5)
    # m2(x, y) = 0.2 - 0.5*(x - 10.3) + 3.0*(y - 2.5)
    def eval_m(x: float, y: float) -> dict[str, float]:
        return {
            "m1": round(0.2 + 2.0 * (x - 10.3) + 0.5 * (y - 2.5), 6),
            "m2": round(0.2 - 0.5 * (x - 10.3) + 3.0 * (y - 2.5), 6),
        }

    base = {"x": 10.0, "y": 2.0}
    steps = [
        {"job": "j1", "state": "completed", "decision": {"edit": {"x": 10.2}}, "margins": eval_m(10.2, 2.0)},
        {"job": "j2", "state": "completed", "decision": {"edit": {"y": 2.2}}, "margins": eval_m(10.2, 2.2)},
        # Duplicate visit back to (10.2, 2.0) then back to (10.2, 2.2) to verify duplicate detection
        {"job": "j3_dup", "state": "completed", "decision": {"edit": {"y": 2.0}}, "margins": eval_m(10.2, 2.0)},
    ]
    mem = build_episodic_memory(
        base,
        eval_m(10.0, 2.0),
        steps,
        ["x", "y"],
        param_bounds={"x": (9.5, 11.0), "y": (1.5, 3.0)},
        grid_mm=0.1,
        trust_radius_factor=2.0,
    )
    assert len(mem["duplicate_or_oscillating_edits"]) == 1
    assert mem["duplicate_or_oscillating_edits"][0]["job"] == "j3_dup"
    assert abs(mem["empirical_sensitivities"]["x"]["m1"]["latest_slope_per_mm"] - 2.0) < 1e-6
    assert abs(mem["empirical_sensitivities"]["y"]["m2"]["latest_slope_per_mm"] - 3.0) < 1e-6

    est = mem["coupled_linear_estimate"]
    assert est["status"] == "CANDIDATE"
    assert est["circuit_level_prediction_unverified_by_hfss"] is True
    assert est["anchor_node_index"] == 2  # (10.2, 2.2)
    assert est["proposed_edit_from_best"] == {"x": 10.3, "y": 2.5}
    assert est["predicted_worst_margin"] > 0.15

    # Bracket detection via slope sign inversion (convex/concave extremum in parameter z)
    mem_bracket = build_episodic_memory(
        {"z": 1.0},
        {"m": -1.0},
        [
            {"job": "b1", "state": "completed", "decision": {"edit": {"z": 1.2}}, "margins": {"m": -0.2}},
            {"job": "b2", "state": "completed", "decision": {"edit": {"z": 1.4}}, "margins": {"m": -0.6}},
        ],
        ["z"],
    )
    assert mem_bracket["empirical_sensitivities"]["z"]["m"]["bracket_detected"] is True
    assert mem_bracket["empirical_sensitivities"]["z"]["m"]["bracket_interval"] == [1.0, 1.4]


def test_episodic_memory_abstention_on_already_passing_singular_or_non_improving():
    # 1) Already passing -> ABSTAIN
    mem_pass = build_episodic_memory(
        {"x": 10.0},
        {"m1": 0.5, "m2": 0.3},
        [],
        ["x"],
    )
    assert mem_pass["coupled_linear_estimate"]["status"] == "ABSTAIN"
    assert mem_pass["coupled_linear_estimate"]["reason"] == "all_margins_already_pass"
    assert mem_pass["coupled_linear_estimate"]["circuit_level_prediction_unverified_by_hfss"] is True

    # 2) Singular zero-rank Jacobian (changing x does not change margins at all) -> ABSTAIN
    mem_zero = build_episodic_memory(
        {"x": 10.0},
        {"m1": -1.0},
        [{"job": "j1", "state": "completed", "decision": {"edit": {"x": 10.1}}, "margins": {"m1": -1.0}}],
        ["x"],
    )
    assert mem_zero["coupled_linear_estimate"]["status"] == "ABSTAIN"

    # 3) Clamped at hard parameter bound -> non-improving -> ABSTAIN
    mem_bound = build_episodic_memory(
        {"x": 1.0},
        {"m1": -1.0},
        [{"job": "j1", "state": "completed", "decision": {"edit": {"x": 1.2}}, "margins": {"m1": -0.5}}],
        ["x"],
        param_bounds={"x": (1.0, 1.2)},
    )
    assert mem_bound["parameter_coverage"]["x"]["at_bound"] is True
    assert mem_bound["coupled_linear_estimate"]["status"] == "ABSTAIN"


def test_best_node_prioritizes_worst_margin_and_taper_nonscaling_gates():
    # Regression test: node with worst_margin=-3.33 & 2 passing secondary metrics MUST NOT beat -2.09 & 1 passing
    mem = build_episodic_memory(
        {"w": 10.4, "l": 7.4},
        {"rl": -2.09, "iso": -1.40, "bal": -1.48, "phase": +0.6},
        [
            {"job": "s1", "state": "completed", "decision": {"edit": {"l": 7.9}}, "margins": {"rl": -2.40, "iso": -1.50, "bal": +0.1, "phase": +0.8}},
            {"job": "s2", "state": "completed", "decision": {"edit": {"l": 8.5}}, "margins": {"rl": -3.33, "iso": -2.10, "bal": +0.2, "phase": +0.9}},
        ],
        ["w", "l"],
    )
    assert mem["best_node"]["index"] == 0
    assert mem["regressed_from_best"] is True
    assert mem["rollback_to_best_edit"] == {"l": 7.4}

    # Editable taper_len_mm + taper_w_mm should unlock BOUND_ONLY port_side_match when reflection fails,
    # and missing scaling_candidate with >=1.5% detuning should yield BOUND_ONLY frequency_scaling.
    c = _sample_card(
        meets_reflection=False,
        has_port_side_match=False,
        has_scaling_candidate=False,
        observed_center_ghz=29.98,
        scale_factor=1.0707,
    )
    gates = evaluate_tool_gates(
        c,
        editable_params=["a_wg_mm", "l_ap_mm", "taper_len_mm", "taper_w_mm"],
        fixed_topology=True,
    )
    assert gates["gates"]["port_side_match"]["decision"] == BOUND_ONLY
    assert gates["gates"]["frequency_scaling"]["decision"] == BOUND_ONLY
