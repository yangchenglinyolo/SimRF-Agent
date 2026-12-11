"""Selective tool abstention and applicability gating for Tier-1 RF diagnostics.

Gates individual diagnostic proposals (frequency scaling, port-side matching,
port-plane impedance hints, and network coupling diagnostics) into one of three
explicit modes: ``ACT``, ``BOUND_ONLY``, or ``ABSTAIN``.
"""

from __future__ import annotations

import copy
from typing import Any

ACT = "ACT"
BOUND_ONLY = "BOUND_ONLY"
ABSTAIN = "ABSTAIN"

_LENGTH_TOKENS = ("length", "arm", "len", "radius", "rad", "stub")
_FEED_TOKENS = ("feed", "port", "stub", "match", "taper")
_WIDTH_TOKENS = ("width", "w_", "_w")


def _is_length_param(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _LENGTH_TOKENS) or low.startswith("l_") or low.endswith("_l") or "_l_" in low


def _has_editable_feed_section(editable_params: list[str] | None) -> bool:
    if not editable_params:
        return False
    feed_params = [p for p in editable_params if any(tok in p.lower() for tok in _FEED_TOKENS)]
    has_w = any(any(tok in p.lower() for tok in _WIDTH_TOKENS) for p in feed_params)
    has_l = any(_is_length_param(p) for p in feed_params)
    return has_w and has_l


def _gate_entry(decision: str, reasons: list[str], allowed_action: str) -> dict[str, Any]:
    return {"decision": decision, "reasons": reasons, "allowed_action": allowed_action}


def _gate_frequency_scaling(
    card: dict[str, Any],
    *,
    physically_valid: bool,
    editable_params: list[str] | None,
    multi_band: bool,
    param_bounds: dict[str, tuple[float, float]] | None,
) -> dict[str, Any]:
    if not physically_valid:
        return _gate_entry(ABSTAIN, ["s_parameters_not_physically_valid"], "Fix passivity/reciprocity before scaling")
    if card.get("meets_reflection_limit"):
        return _gate_entry(ABSTAIN, ["reflection_already_meets_limit"], "No frequency rescaling needed")
    detuning = card.get("detuning") or {}
    if detuning.get("observed_center_ghz") is None:
        return _gate_entry(
            ABSTAIN,
            [detuning.get("reason") or "no_observed_matched_center"],
            "Restore a measurable match before frequency scaling",
        )
    if multi_band:
        return _gate_entry(ABSTAIN, ["multi_band_response_violates_single_scale"], "Tune band-specific couplings instead")
    if card.get("scaling_error"):
        return _gate_entry(ABSTAIN, [f"scaling_error: {card['scaling_error']}"], "Inspect scaling prerequisites")

    cand = card.get("scaling_candidate")
    if editable_params is not None:
        if cand is not None:
            proposed = cand.get("proposed_parameters") or {}
            if not any(p in editable_params for p in proposed):
                return _gate_entry(
                    ABSTAIN,
                    ["no_editable_overlap_with_proposed_parameters"],
                    "Proposed scaling targets non-editable parameters",
                )
        elif not any(_is_length_param(p) for p in editable_params):
            return _gate_entry(
                ABSTAIN,
                ["no_editable_resonant_length_parameter"],
                "No editable resonant length parameter available",
            )

    if detuning.get("truncated"):
        bound_dir = detuning.get("center_bound") or "bounded"
        return _gate_entry(
            BOUND_ONLY,
            [f"matched_band_truncated_at_sweep_edge ({bound_dir})"],
            "Use directional bound only; do not treat midpoint as exact target",
        )

    if cand is not None:
        reasons: list[str] = []
        warnings = cand.get("warnings") or []
        for w in warnings:
            low = str(w).lower()
            if any(k in low for k in ("width", "substrate", "height", "clamp", "bound")):
                reasons.append(f"scaling_warning: {w}")
        if param_bounds:
            for pname, val in (cand.get("proposed_parameters") or {}).items():
                if pname in param_bounds:
                    lo, hi = param_bounds[pname]
                    if val < lo - 1e-9 or val > hi + 1e-9:
                        reasons.append(f"proposed_{pname}_outside_bounds ({val} not in [{lo}, {hi}])")
        if reasons:
            return _gate_entry(
                BOUND_ONLY,
                reasons,
                "Prefer length-only adjustment or clamp inside parameter bounds",
            )
        scale_factor = float(detuning.get("scale_factor", 1.0))
        if abs(scale_factor - 1.0) >= 0.015:
            return _gate_entry(
                ACT,
                [f"valid_single_band_detuning (scale_factor={scale_factor:.4f})"],
                "Apply proposed resonant length scaling candidate",
            )
        return _gate_entry(ABSTAIN, ["detuning_below_action_threshold"], "Fine-tune impedance or coupling instead")

    if cand is None and detuning.get("observed_center_ghz") is not None:
        scale_factor = float(detuning.get("scale_factor", 1.0))
        if abs(scale_factor - 1.0) >= 0.015:
            return _gate_entry(
                BOUND_ONLY,
                [f"detuning_direction_only (scale_factor={scale_factor:.4f}, no_uniform_scaling_candidate)"],
                "Use detuning direction to adjust resonant cavity/arm lengths rather than uniform scaling",
            )

    return _gate_entry(ABSTAIN, ["no_scaling_candidate_available"], "Tune impedance or coupling directly")


def _gate_port_side_match(
    card: dict[str, Any],
    *,
    physically_valid: bool,
    editable_params: list[str] | None,
    fixed_topology: bool,
) -> dict[str, Any]:
    if not physically_valid:
        return _gate_entry(ABSTAIN, ["s_parameters_not_physically_valid"], "Fix passivity/reciprocity first")
    if card.get("meets_reflection_limit"):
        return _gate_entry(ABSTAIN, ["reflection_already_meets_limit"], "No port-side matching change needed")
    if fixed_topology and not _has_editable_feed_section(editable_params):
        return _gate_entry(
            ABSTAIN,
            ["fixed_topology_no_editable_feed_section"],
            "External matching-section edits blocked when feeds are frozen",
        )
    psm = card.get("port_side_match")
    if not psm:
        if _has_editable_feed_section(editable_params):
            return _gate_entry(
                BOUND_ONLY,
                ["editable_taper_or_feed_transition_available"],
                "Tune editable transition taper length/width if reflection fails symmetrically across ports",
            )
        return _gate_entry(ABSTAIN, ["port_side_match_absent"], "No port-side match candidate emitted")
    if psm.get("at_search_bound"):
        return _gate_entry(
            BOUND_ONLY,
            ["port_side_match_at_search_bound"],
            "Treat result as search-bound direction only; do not extrapolate past bound",
        )
    return _gate_entry(ACT, ["editable_feed_section_and_bounded_candidate"], "Evaluate port-side matching candidate")


def _gate_impedance_hint(
    card: dict[str, Any],
    *,
    physically_valid: bool,
    scored_ports: list[int] | None,
) -> dict[str, Any]:
    if not physically_valid:
        return _gate_entry(ABSTAIN, ["s_parameters_not_physically_valid"], "Fix passivity/reciprocity first")
    entries = card.get("impedance") or []
    if scored_ports is not None:
        port_set = set(scored_ports)
        entries = [row for row in entries if row.get("port") in port_set]
    if not entries:
        return _gate_entry(ABSTAIN, ["no_impedance_entries_for_scored_ports"], "No port impedance hint available")

    caution_reasons: list[str] = []
    for row in entries:
        p = row.get("port")
        hint = str((row.get("at_worst") or {}).get("directional_hint") or "")
        if "heuristic" in hint or "sign_depends_on_electrical_length" in hint:
            caution_reasons.append(f"P{p}_port_plane_reactance_depends_on_electrical_length")
        notches = row.get("steep_notches") or []
        if notches:
            caution_reasons.append(f"P{p}_steep_notch_detected ({len(notches)})")

    if caution_reasons:
        return _gate_entry(
            BOUND_ONLY,
            caution_reasons,
            "Use reactance sign only with electrical-length/notch caution",
        )
    return _gate_entry(ACT, ["clean_impedance_quadrant_and_no_steep_notches"], "Use impedance quadrant directional hint")


def _gate_network_coupling(
    card: dict[str, Any],
    *,
    physically_valid: bool,
    split_limit_db: float | None,
) -> dict[str, Any]:
    if not physically_valid:
        return _gate_entry(ABSTAIN, ["s_parameters_not_physically_valid"], "Fix passivity/reciprocity first")
    net = card.get("network")
    if not net:
        return _gate_entry(ABSTAIN, ["network_diagnostics_absent"], "Single-port or missing network block")

    reasons: list[str] = []
    split = net.get("split")
    if isinstance(split, dict):
        if split_limit_db is not None:
            max_abs = split.get("max_abs_split_db")
            if max_abs is not None and float(max_abs) > float(split_limit_db):
                reasons.append(f"split_exceeds_limit ({float(max_abs):.3f} > {float(split_limit_db):.3f} dB)")
        elif split.get("meets_limit") is False:
            reasons.append("split_fails_limit")

    iso = net.get("isolation")
    if isinstance(iso, dict) and iso.get("meets_limit") is False:
        reasons.append("isolation_fails_limit")

    if net.get("output_even_odd_center"):
        reasons.append("output_even_odd_center_present")

    if reasons:
        return _gate_entry(ACT, reasons, "Prioritize coupling/isolation geometry adjustments")
    return _gate_entry(
        BOUND_ONLY,
        ["network_metrics_currently_within_limits"],
        "Monitor split and isolation against regression during tuning",
    )


def evaluate_tool_gates(
    card: dict[str, Any],
    *,
    editable_params: list[str] | None = None,
    scored_ports: list[int] | None = None,
    multi_band: bool = False,
    fixed_topology: bool = True,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    split_limit_db: float | None = None,
) -> dict[str, Any]:
    """Evaluate ACT / BOUND_ONLY / ABSTAIN applicability gates for a Tier-1 card."""
    physically_valid = bool((card.get("validity") or {}).get("physically_valid", False))
    gates = {
        "frequency_scaling": _gate_frequency_scaling(
            card,
            physically_valid=physically_valid,
            editable_params=editable_params,
            multi_band=multi_band,
            param_bounds=param_bounds,
        ),
        "port_side_match": _gate_port_side_match(
            card,
            physically_valid=physically_valid,
            editable_params=editable_params,
            fixed_topology=fixed_topology,
        ),
        "impedance_hint": _gate_impedance_hint(
            card,
            physically_valid=physically_valid,
            scored_ports=scored_ports,
        ),
        "network_coupling": _gate_network_coupling(
            card,
            physically_valid=physically_valid,
            split_limit_db=split_limit_db,
        ),
    }

    summary = {ACT: [], BOUND_ONLY: [], ABSTAIN: []}
    for name, info in gates.items():
        summary[info["decision"]].append(name)

    return {
        "gates": gates,
        "summary": {
            "act": summary[ACT],
            "bound_only": summary[BOUND_ONLY],
            "abstain": summary[ABSTAIN],
        },
        "abstention_count": len(summary[ABSTAIN]),
    }


def _matches_abstained_action(text: str, *, abstain_psm: bool, abstain_fs: bool) -> bool:
    low = text.lower()
    if abstain_psm and (
        any(tok in low for tok in ("port-section", "port section", "port-side match", "port_side_match", "43 ohm", "match section"))
        or (" ohm," in low and "section at p" in low)
    ):
        return True
    if abstain_fs and any(tok in low for tok in ("scaling_candidate", "frequency scaling", "frequency_scaling", "rescale", "scale ")):
        return True
    return False


def apply_selective_abstention(card: dict[str, Any], **gate_kwargs: Any) -> dict[str, Any]:
    """Return a deep-copied Tier-1 card filtered by selective applicability gates."""
    out = copy.deepcopy(card)
    report = evaluate_tool_gates(card, **gate_kwargs)
    out["tool_gates"] = report

    gates = report["gates"]
    suppressed: dict[str, Any] = {}

    if gates["frequency_scaling"]["decision"] == ABSTAIN:
        if "scaling_candidate" in out:
            suppressed["frequency_scaling"] = {
                "reasons": gates["frequency_scaling"]["reasons"],
                "suppressed_payload": out.pop("scaling_candidate"),
            }
        else:
            suppressed["frequency_scaling"] = {"reasons": gates["frequency_scaling"]["reasons"], "suppressed_payload": None}
    elif gates["frequency_scaling"]["decision"] == BOUND_ONLY:
        cand = out.get("scaling_candidate")
        if isinstance(cand, dict) and (card.get("detuning") or {}).get("truncated"):
            cand.pop("proposed_parameters", None)
            cand.pop("target_hz", None)
            cand["bound_only_warning"] = (
                "Matched band is truncated at sweep edge; concrete scaling point targets removed (use direction/bound only)."
            )
        out["bound_only_warning"] = "; ".join(gates["frequency_scaling"]["reasons"])

    if gates["port_side_match"]["decision"] == ABSTAIN:
        if "port_side_match" in out:
            suppressed["port_side_match"] = {
                "reasons": gates["port_side_match"]["reasons"],
                "suppressed_payload": out.pop("port_side_match"),
            }
        else:
            suppressed["port_side_match"] = {"reasons": gates["port_side_match"]["reasons"], "suppressed_payload": None}
    elif gates["port_side_match"]["decision"] == BOUND_ONLY and isinstance(out.get("port_side_match"), dict):
        out["port_side_match"]["bound_only_warning"] = (
            "Port-side match hit search bound; do not extrapolate past the tested bound."
        )

    if suppressed:
        out["suppressed_tools"] = suppressed

    abstain_psm = gates["port_side_match"]["decision"] == ABSTAIN
    abstain_fs = gates["frequency_scaling"]["decision"] == ABSTAIN
    raw_actions = list(out.get("next_actions") or [])
    filtered_actions = [
        act for act in raw_actions if not _matches_abstained_action(str(act), abstain_psm=abstain_psm, abstain_fs=abstain_fs)
    ]

    for tool_name in ("frequency_scaling", "port_side_match", "impedance_hint"):
        g = gates[tool_name]
        if g["decision"] == ABSTAIN and tool_name in suppressed and suppressed[tool_name]["suppressed_payload"] is not None:
            filtered_actions.append(f"[ABSTAIN {tool_name}] {', '.join(g['reasons'])} — {g['allowed_action']}")
        elif g["decision"] == BOUND_ONLY:
            filtered_actions.append(f"[BOUND_ONLY {tool_name}] {', '.join(g['reasons'])} — {g['allowed_action']}")

    out["next_actions"] = filtered_actions
    return out
