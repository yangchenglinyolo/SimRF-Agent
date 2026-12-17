"""Unified M1-M4 closed-loop engineering packet + Idea 1 & Idea 4 helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .devices_v4.common_v4 import dry_check_layout
from .devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from .episodic_memory import build_episodic_memory
from .m1_m4_tools import (
    M4_NON_ARRAY_DEVICES,
    m1_physics_reduce,
    m1_validity_gate,
    m2_diagnose,
    m2_task_plan_loop,
    m3_coopt_propose,
    m4_realizability_check,
)
from .m3_coopt_and_routing import check_monotonicity_conflict, cost_normalized_eig_select, multi_fidelity_gp_predict
from .tool_abstention import ABSTAIN, apply_selective_abstention

_MAX_BRIEF_BYTES = 8 * 1024
_UNVERIFIED_NOTICE = "电路级预测，未经 HFSS 验证；仅用于筛选下一步候选，严禁作为结论"


def _compact_dissipation(d: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(d, dict):
        return None
    keys = ("passivity_ok", "lambda_min", "lambda_min_freq_ghz", "lambda_max", "lossiest_mode")
    return {k: d.get(k) for k in keys if k in d}


def _compact_sym_modes(s: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(s, dict):
        return None
    keys = ("even_odd_pair", "even_odd_coupling_max", "c4_eigenmode")
    return {k: s.get(k) for k in keys if k in s}


def _compact_gd_and_cm(gd: dict[str, Any] | None, cm: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(gd, dict):
        keys = (
            "available",
            "mean_tau_g_ps",
            "max_tau_g_ps",
            "tau_g_variation_ps",
            "phase_center_deg",
            "band_edge_phase_spread_deg",
        )
        out["group_delay_dispersion"] = {k: gd.get(k) for k in keys if k in gd}
    if isinstance(cm, dict):
        keys = ("available", "peak_delay_freq_ghz", "estimated_q_e", "in_band_reflection_dips_ghz", "estimated_k12")
        out["coupling_matrix"] = {k: cm.get(k) for k in keys if k in cm}
    return out


def _compact_bode_fano(bf: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(bf, dict):
        return None
    keys = (
        "fbw",
        "bode_fano_gamma_min_db",
        "margin_to_bode_fano_db",
        "near_physical_limit",
        "out_of_band_fallback",
    )
    return {k: bf.get(k) for k in keys if k in bf}


def _compact_tdr(tdr: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(tdr, dict):
        return None
    out = {
        k: tdr.get(k)
        for k in ("available", "resolution_gate", "resonant_ringing_detected", "late_ringing_ratio")
        if k in tdr
    }
    if "top_peaks" in tdr and isinstance(tdr["top_peaks"], list):
        out["top_peaks"] = tdr["top_peaks"][:3]
    return out


def _compact_vector_fitting(vf: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(vf, dict):
        return None
    out = {k: vf.get(k) for k in ("available", "fit_rmse") if k in vf}
    poles = vf.get("poles")
    if isinstance(poles, list):
        out["poles"] = sorted(
            poles,
            key=lambda p: float(p.get("q_loaded") or 0.0) if isinstance(p, dict) else 0.0,
            reverse=True,
        )[:4]
    return out


def _compact_kramers_kronig(kk: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(kk, dict):
        return None
    return {k: kk.get(k) for k in ("available", "causality_ok", "causality_residual") if k in kk}


def _derive_presolve_checks(
    fam: str,
    device_id: str | None,
    params: dict[str, float],
    editable_params: list[str] | None = None,
) -> dict[str, Any]:
    editable_set = set(editable_params or ())
    if device_id and device_id in M4_NON_ARRAY_DEVICES:
        spec = M4_NON_ARRAY_DEVICES[device_id]
        sub = SUBSTRATE_PRESETS[spec["substrate_key"]]
        tband = spec["target_band_ghz"]
        checks: dict[str, Any] = {
            "eps_r": float(sub.er),
            "h_mm": float(sub.height_mm),
            "z0_ohm": 50.0,
            "f_min_ghz": float(tband[0]),
            "f_max_ghz": float(tband[1]),
            "airbox_dist_mm": float(spec.get("airbox_margin_z_mm") or 15.0),
        }
        if "w50_mm" in editable_set and isinstance(params.get("w50_mm"), (int, float)):
            checks["actual_w_mm"] = float(params["w50_mm"])
        if device_id == "mmw_28g_siw_coupler_v4" and isinstance(params.get("l_ap_mm"), (int, float)):
            checks["via_pitch_mm"] = round(max((float(params["l_ap_mm"]) - 1.0) / 11.0, (2.0 - 0.25) / 3.0), 4)
        return checks

    tband = (3.4, 3.6) if fam == "wk" else ((0.92, 2.03) if fam == "p02" else (3.1, 3.9))
    checks = {
        "eps_r": 3.66,
        "h_mm": 0.762,
        "z0_ohm": 50.0,
        "f_min_ghz": float(tband[0]),
        "f_max_ghz": float(tband[1]),
        "airbox_dist_mm": 25.0 if fam == "bl" else 15.0,
    }
    w50_key = "w50_mm" if params.get("w50_mm") is not None else "feed_width_mm"
    w50 = params.get(w50_key)
    if w50_key in editable_set and isinstance(w50, (int, float)):
        checks["actual_w_mm"] = float(w50)
    return checks


def _gp_surrogate_candidates(
    mem: dict[str, Any],
    editable_params: list[str],
    param_bounds: dict[str, tuple[float, float]] | None,
    grid_mm: float,
) -> dict[str, Any] | None:
    nodes = mem.get("nodes") or []
    if len(nodes) < 3 or not editable_params:
        return None

    unique_rows: dict[tuple[float, ...], float] = {}
    for n in nodes:
        sig = tuple(round(float(n["params"][p]), 6) for p in editable_params)
        wm = float(n["worst_margin"])
        if sig not in unique_rows or wm > unique_rows[sig]:
            unique_rows[sig] = wm
    if len(unique_rows) < 3:
        return None

    best_params = mem["best_node"]["params"]
    seen_sigs = set(unique_rows.keys())

    def _valid_sig(cand: dict[str, float]) -> tuple[float, ...] | None:
        for p in editable_params:
            v = cand[p]
            if v <= 0:
                return None
            if param_bounds and p in param_bounds:
                lo, hi = param_bounds[p]
                if v < lo - 1e-9 or v > hi + 1e-9:
                    return None
        sig = tuple(round(float(cand[p]), 6) for p in editable_params)
        return None if sig in seen_sigs else sig

    cand_dicts: list[dict[str, float]] = []
    seen_cands: set[tuple[float, ...]] = set()
    for p in editable_params:
        for step_m in (-2, -1, 1, 2):
            val = round(round((float(best_params[p]) + step_m * grid_mm) / grid_mm) * grid_mm, 6)
            cand = {q: round(float(best_params[q]), 6) for q in editable_params}
            cand[p] = val
            sig = _valid_sig(cand)
            if sig is not None and sig not in seen_cands:
                seen_cands.add(sig)
                cand_dicts.append(cand)

    cov = mem.get("parameter_coverage") or {}
    sorted_p = sorted(editable_params, key=lambda p: ((cov.get(p) or {}).get("n_edits", 0), p), reverse=True)
    if len(sorted_p) >= 2:
        p1, p2 = sorted_p[0], sorted_p[1]
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                cand = {q: round(float(best_params[q]), 6) for q in editable_params}
                cand[p1] = round(round((float(best_params[p1]) + s1 * grid_mm) / grid_mm) * grid_mm, 6)
                cand[p2] = round(round((float(best_params[p2]) + s2 * grid_mm) / grid_mm) * grid_mm, 6)
                sig = _valid_sig(cand)
                if sig is not None and sig not in seen_cands:
                    seen_cands.add(sig)
                    cand_dicts.append(cand)

    if not cand_dicts:
        return None

    x_fine = [list(sig) for sig in unique_rows]
    y_fine = [unique_rows[sig] for sig in unique_rows]
    x_cand = [[cand[p] for p in editable_params] for cand in cand_dicts]
    gp = multi_fidelity_gp_predict(x_fine, y_fine, x_cand, minimize=False)

    mus = gp.get("predicted_mean") or []
    stds = gp.get("predicted_std") or []
    eis = gp.get("expected_improvement") or []
    order = sorted(range(len(cand_dicts)), key=lambda i: (eis[i], mus[i]), reverse=True)[:3]
    ranked = [
        {
            "params": cand_dicts[i],
            "pred_mean": round(float(mus[i]), 4),
            "pred_std": round(float(stds[i]), 4),
            "expected_improvement": round(float(eis[i]), 4),
        }
        for i in order
    ]
    return {
        "tool": "tool_18_co_kriging_gp",
        "status": "CANDIDATE",
        "circuit_level_prediction_unverified_by_hfss": True,
        "notice": _UNVERIFIED_NOTICE,
        "top_candidates": ranked,
    }


def _planar_m2_summary(
    *,
    fam: str,
    m1_gate: dict[str, Any],
    mem: dict[str, Any],
    solve_budget: int,
) -> dict[str, Any]:
    failing = list((m1_gate.get("spec_compliance") or {}).get("failing_metrics") or [])
    nodes = mem.get("nodes") or []
    cov = mem.get("parameter_coverage") or {}

    if fam == "bl":
        hypotheses = [
            {
                "hypothesis_id": "H_len",
                "component": "coupler_quarter_wave_arms",
                "suspected_parameters": ["arm_length_mm"],
                "mechanism": "electrical_length_detuning",
                "status": "active",
            },
            {
                "hypothesis_id": "H_imp",
                "component": "series_shunt_branch_impedances",
                "suspected_parameters": ["series_width_mm", "shunt_width_mm"],
                "mechanism": "branch_admittance_ratio",
                "status": "active",
            },
        ]
        actions = [
            {"action_id": "sweep_arm_length", "action_type": "hfss_single_var", "cost": 1.0, "target_hypothesis_id": "H_len"},
            {"action_id": "sweep_series_or_shunt_width", "action_type": "hfss_single_var", "cost": 1.0, "target_hypothesis_id": "H_imp"},
        ]
    else:
        hypotheses = [
            {
                "hypothesis_id": "H_arm_len",
                "component": "quarter_wave_arm_length",
                "suspected_parameters": ["arm_end_x_mm"],
                "mechanism": "even_odd_mode_detuning",
                "status": "active",
            },
            {
                "hypothesis_id": "H_arm_imp",
                "component": "branch_impedance_and_layout",
                "suspected_parameters": ["w70_mm", "ysep_mm"],
                "mechanism": "arm_impedance_mismatch",
                "status": "active",
            },
        ]
        actions = [
            {"action_id": "sweep_arm_end_x", "action_type": "hfss_single_var", "cost": 1.0, "target_hypothesis_id": "H_arm_len"},
            {"action_id": "sweep_w70_or_ysep", "action_type": "hfss_single_var", "cost": 1.0, "target_hypothesis_id": "H_arm_imp"},
        ]

    det_verif: list[dict[str, Any]] = []
    for h in hypotheses:
        tested = any((cov.get(p) or {}).get("n_edits", 0) > 0 for p in h["suspected_parameters"])
        det_verif.append({
            "hypothesis_id": h["hypothesis_id"],
            "classification": "tested_in_trajectory" if tested else "not_tested",
            "suspected_parameters": h["suspected_parameters"],
        })

    # Convert consecutive single-parameter trajectory transitions into check_monotonicity_conflict format.
    comps: list[dict[str, Any]] = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        diffs = {
            p: b["params"][p] - a["params"][p]
            for p in a["params"]
            if p in b["params"] and abs(b["params"][p] - a["params"][p]) > 1e-6
        }
        if len(diffs) == 1:
            pname, dp = next(iter(diffs.items()))
            comps.append({
                "comparison_id": f"step_{i}_to_{i+1}",
                "trial_gate_verdict": "VALID_FAIL",
                "provenance_verified": True,
                "changed_parameters": {pname: {"delta": round(dp, 6)}},
                "delta_pvs": round(b["worst_margin"] - a["worst_margin"], 4),
            })

    mono = check_monotonicity_conflict(comps, expected_signs=None, noise_pvs=0.05)
    eig_sel = cost_normalized_eig_select(hypotheses, actions)
    next_actions = []
    if failing:
        unexplored = [p for p, info in cov.items() if info.get("unexplored")]
        if unexplored:
            next_actions.append(f"Explore untouched parameters before oscillating: {unexplored}")
        if eig_sel.get("selected"):
            next_actions.append(f"Highest EIG action: {eig_sel['selected']['action_id']}")

    return {
        "m1_gate_verdict": m1_gate.get("gate_verdict"),
        "surviving_hypotheses": [h["hypothesis_id"] for h in hypotheses],
        "deterministic_verification": det_verif,
        "discriminating_test_selection": eig_sel.get("selected"),
        "jacobian_sensitivity": None,
        "monotonicity_check": mono,
        "m4_routing": {
            "decision_token": "RUN_CONTROLLED_TRIAL",
            "circuit_level_prediction_unverified_by_hfss": True,
            "excluded_fixed_hypotheses": ["H_feed"] if fam == "bl" else [],
        },
        "plan_loop": {
            "current_stage": "diagnostic_iteration" if len(nodes) > 1 else "baseline_diagnosis",
            "remaining_budget": max(0, solve_budget - max(0, len(nodes) - 1)),
            "next_actions": next_actions,
        },
    }


def _compact_sensitivities(sens: dict[str, dict[str, Any]]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for p, mdict in sens.items():
        compact[p] = {
            m: {
                "latest_slope_per_mm": round(float(info["latest_slope_per_mm"]), 4),
                "bracket_detected": bool(info.get("bracket_detected")),
                "bracket_interval": info.get("bracket_interval"),
            }
            for m, info in mdict.items()
        }
    return compact


_LEVER_GUIDANCE = {
    "bpf": "a_siw_mm & cav1_len_mm/cav2_len_mm set TE101 passband center/poles (~1/L); iris_int_y_mm controls dip & k12 bandwidth; iris_ext_y_mm controls external Qe & S11; treat taper_len_mm/taper_w_mm as secondary polish after passband is within ~3 dB.",
    "siw": "taper_len_mm/taper_w_mm set shared 4-port transition RL & low-edge isolation (lengthen taper_len_mm for broadband match); l_ap_mm sets TE10/TE20 beat-phase 3 dB split & phase orthogonality; w_coup_mm sets dual-mode dispersion; a_wg_mm tunes cutoff & match.",
    "bl": "arm_length_mm shifts center frequency inversely (~1/L) to center RL/iso/balance across 3.1-3.9 GHz; series_width_mm & shunt_width_mm jointly set power split & Ys^2-Yp^2=Y0^2 match (feeds frozen).",
    "wk": "arm_end_x_mm shifts quarter-wave center frequency inversely (~1/L); w70_mm sets branch impedance & isolation/RL trade-off.",
}


def _build_closed_loop_guidance(
    *,
    fam: str,
    m1_block: dict[str, Any],
    m2_block: dict[str, Any],
    m3_block: dict[str, Any],
    m4_block: dict[str, Any],
    idea4_block: dict[str, Any],
    worst_margin: float,
) -> list[str]:
    val = m1_block["validity"]
    phys = m1_block["physics_reduction"]
    kk = phys.get("kramers_kronig") or {}
    tm = val.get("tightest_metric") or {}
    kk_txt = "causality=OK" if kk.get("causality_ok") is not False else f"causality_warn(res={kk.get('causality_residual')})"
    tm_txt = f"{tm.get('metric')}={tm.get('margin')}@{tm.get('freq_ghz')}GHz" if tm else f"failing={val.get('failing_metrics')}"
    lines = [
        f"[M1 Validity & Tightest Metric] verdict={val.get('gate_verdict')}, {kk_txt}, tightest={tm_txt}."
    ]

    poles = [p for p in ((phys.get("vector_fitting") or {}).get("poles") or []) if isinstance(p, dict) and float(p.get("q_loaded") or 0) >= 5.0]
    pole_txt = ", ".join(f"{p.get('freq_ghz')}GHz(Q={p.get('q_loaded')})" for p in poles[:2]) or "none>=5"
    loss_mode = (phys.get("dissipation_svd") or {}).get("lossiest_mode")
    lever = _LEVER_GUIDANCE.get(fam, "Adjust editable resonant lengths and couplings jointly.")
    sym_rl_note = ""
    if fam == "siw":
        for gc in (m3_block.get("tier1_gated") or []):
            ports_rl = [
                float(r["in_band_worst_db"])
                for r in (gc.get("reflection") or [])
                if isinstance(r, dict) and isinstance(r.get("in_band_worst_db"), (int, float))
            ]
            failing_rl = [v for v in ports_rl if v > -15.0]
            if len(ports_rl) >= 3 and len(failing_rl) >= 3 and (max(ports_rl) - min(ports_rl)) <= 3.0:
                sym_rl_note = " 4-port symmetric RL mismatch detected -> prioritize lengthening taper_len_mm (transition match) before aperture tweaks."
                break
    lines.append(
        f"[M1 Physics & Levers] observed_center={phys.get('observed_center_ghz')}GHz (scale_hint={phys.get('warm_start_length_scale_hint')}), "
        f"highQ_poles=[{pole_txt}], lossiest={loss_mode}. Levers: {lever}{sym_rl_note}"
    )

    hyps = m2_block.get("surviving_hypotheses") or []
    step_policy = (
        f"severe_detuning(worst={worst_margin:+.2f}): use proportional multi-grid steps or orthogonal length+coupling edits under 4-solve budget"
        if worst_margin < -2.0
        else f"moderate_or_close(worst={worst_margin:+.2f}): fine local step"
    )
    hint = (m2_block.get("plan_loop") or {}).get("next_trial_hint") or {}
    hint_txt = f", next_hint={hint.get('parameter_overrides')}" if hint.get("parameter_overrides") else ""
    lines.append(f"[M2 Strategy] surviving_hypotheses={hyps}; {step_policy}{hint_txt}.")

    summaries = [((c.get("tool_gates") or {}).get("summary") or {}) for c in (m3_block.get("tier1_gated") or [])]
    if summaries:
        s0 = summaries[0]
        bl_fs_note = (
            " (ABSTAIN only blocks blind uniform rescaling; arm_length_mm remains editable for band-edge symmetry)"
            if fam == "bl" and "frequency_scaling" in (s0.get("abstain") or [])
            else ""
        )
        lines.append(
            f"[Idea 1 Gates] ACT={s0.get('act', [])}, BOUND_ONLY={s0.get('bound_only', [])}, ABSTAIN={s0.get('abstain', [])}.{bl_fs_note}"
        )

    best_n = idea4_block["best_node"]
    cov = idea4_block.get("parameter_coverage") or {}
    unexp = [k for k, v in cov.items() if isinstance(v, dict) and v.get("unexplored")]
    prot = [r.get("metric") for r in (idea4_block.get("protected_headroom") or [])]
    reg_txt = (
        f"REGRESSED from best(node={best_n['index']}, worst={best_n['worst_margin']}); MERGE rollback_to_best_edit={idea4_block['rollback_to_best_edit']} with NEW forward edit in ONE submission — NEVER re-submit any already_evaluated state"
        if idea4_block.get("regressed_from_best")
        else f"at best_node(index={best_n['index']}, worst={best_n['worst_margin']})"
    )
    lines.append(f"[Idea 4 Memory] {reg_txt}; unexplored={unexp}; protected_headroom={prot}.")

    pre = m4_block.get("presolve_physics") or {}
    gp = ((m3_block.get("coopt") or {}).get("gp_surrogate") or {}).get("top_candidates") or []
    gp_txt = (
        f"GP_top1(circuit-level unverified by HFSS, advisory only)={gp[0]['params']} pred={gp[0]['pred_mean']:+.2f}±{gp[0]['pred_std']:.2f}; "
        if gp
        else ""
    )
    lines.append(
        f"[M3/M4 Pre-Solve] {gp_txt}dfm_passed={m4_block.get('dfm_passed')}, grid_mm={m4_block.get('grid_mm')}, "
        f"presolve_passed={pre.get('passed')}, presolve_violations={pre.get('violations') or []}."
    )
    return lines


def _trim_packet(packet: dict[str, Any], budget_bytes: int = _MAX_BRIEF_BYTES) -> dict[str, Any]:
    raw_len = len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if raw_len <= budget_bytes:
        return packet

    # 1. Trim verbose next_actions lists in gated Tier-1 cards if oversize.
    for c in (packet.get("m3_and_idea1_gates") or {}).get("tier1_gated") or []:
        if isinstance(c, dict):
            c.pop("suppressed_tools", None)
            if isinstance(c.get("next_actions"), list) and len(c["next_actions"]) > 4:
                c["next_actions"] = c["next_actions"][:4]

    raw_len = len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if raw_len <= budget_bytes:
        return packet

    # 2. Trim verbose lists inside M2 deterministic_verification, Tier-1 network details, and abstained linear estimates.
    m2 = packet.get("m2") or {}
    if isinstance(m2.get("deterministic_verification"), list):
        m2["deterministic_verification"] = [
            {k: v for k, v in row.items() if k != "detail"}
            for row in m2["deterministic_verification"]
        ]
    for c in (packet.get("m3_and_idea1_gates") or {}).get("tier1_gated") or []:
        if isinstance(c, dict):
            c.pop("next_actions", None)
            net = c.get("network")
            if isinstance(net, dict):
                compact_net: dict[str, Any] = {}
                if isinstance(net.get("split"), dict):
                    compact_net["split"] = {k: net["split"].get(k) for k in ("max_abs_split_db", "meets_limit") if k in net["split"]}
                if isinstance(net.get("isolation"), dict):
                    compact_net["isolation"] = {k: net["isolation"].get(k) for k in ("worst_db", "meets_limit") if k in net["isolation"]}
                c["network"] = compact_net
    mem_blk = packet.get("idea4_episodic_memory") or {}
    cle = mem_blk.get("coupled_linear_estimate")
    if isinstance(cle, dict) and cle.get("status") == ABSTAIN:
        for drop_k in ("predicted_margins", "predicted_worst_margin", "predicted_gain_over_best", "notice"):
            cle.pop(drop_k, None)
    cov = mem_blk.get("parameter_coverage") or {}
    for info in cov.values():
        if isinstance(info, dict) and len(info.get("tested_values") or []) > 5:
            info["tested_values"] = info["tested_values"][-5:]

    raw_len = len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if raw_len <= budget_bytes:
        return packet

    # 3. Compact verbose diagnostic prose & per-port arrays if still over byte budget.
    if isinstance(m2.get("m4_routing"), dict):
        for drop_k in ("notice", "rationale", "advisory_only", "causality_warning"):
            m2["m4_routing"].pop(drop_k, None)
        nrt = m2["m4_routing"].get("next_recommended_trial")
        if isinstance(nrt, dict):
            nrt.pop("recommended_base_archive_dir", None)
            nrt.pop("rationale", None)
    if isinstance(m2.get("discriminating_test_selection"), dict):
        m2["discriminating_test_selection"].pop("reason", None)
    if isinstance(m2.get("plan_loop"), dict):
        m2["plan_loop"].pop("next_actions", None)
    for c in (packet.get("m3_and_idea1_gates") or {}).get("tier1_gated") or []:
        if isinstance(c, dict) and isinstance(c.get("reflection"), list):
            c["reflection"] = [
                {
                    "port": r.get("port"),
                    "in_band_worst_db": r.get("in_band_worst_db"),
                    "worst_ghz": r.get("worst_ghz"),
                }
                for r in c["reflection"]
                if isinstance(r, dict)
            ]
        if isinstance(c, dict) and isinstance(c.get("tool_gates"), dict) and isinstance(c["tool_gates"].get("gates"), dict):
            c["tool_gates"]["gates"] = {
                k: {"decision": v.get("decision")}
                for k, v in c["tool_gates"]["gates"].items()
                if isinstance(v, dict)
            }
    pr_blk = (packet.get("m1") or {}).get("physics_reduction") or {}
    if isinstance(pr_blk, dict) and isinstance(pr_blk.get("first_principle_symptoms"), list):
        for sym in pr_blk["first_principle_symptoms"]:
            if isinstance(sym, dict) and isinstance(sym.get("detail"), str) and len(sym["detail"]) > 48:
                sym["detail"] = sym["detail"][:45] + "..."
    if isinstance(pr_blk, dict) and isinstance(pr_blk.get("symptom_to_action"), list) and len(pr_blk["symptom_to_action"]) > 2:
        pr_blk["symptom_to_action"] = pr_blk["symptom_to_action"][:2]
    vf = (packet.get("m1") or {}).get("physics_reduction", {}).get("vector_fitting")
    if isinstance(vf, dict) and isinstance(vf.get("poles"), list) and len(vf["poles"]) > 2:
        vf["poles"] = vf["poles"][:2]
    tdr = (packet.get("m1") or {}).get("physics_reduction", {}).get("tdr_impulse")
    if isinstance(tdr, dict) and isinstance(tdr.get("top_peaks"), list) and len(tdr["top_peaks"]) > 2:
        tdr["top_peaks"] = tdr["top_peaks"][:2]
    coopt = (packet.get("m3_and_idea1_gates") or {}).get("coopt") or {}
    jsvd = coopt.get("jacobian_svd")
    if isinstance(jsvd, dict):
        if "parameter_overrides" not in jsvd and "proposed_parameters" not in jsvd:
            coopt.pop("jacobian_svd", None)
        else:
            jsvd.pop("notice", None)
    return packet


def build_m1_m4_closed_loop_brief(
    *,
    fam: str,
    device_id: str | None,
    current_archive: Path,
    baseline_archive: Path,
    completed_trial_archives: list[Path],
    baseline_params: dict[str, float],
    baseline_margins: dict[str, float],
    current_params: dict[str, float],
    steps: list[dict[str, Any]],
    editable_params: list[str],
    tier1_cards: list[dict[str, Any]],
    scored_ports: list[int],
    param_bounds: dict[str, tuple[float, float]] | None = None,
    split_limit_db: float | None = None,
    grid_mm: float = 0.1,
    solve_budget: int = 4,
    eps_eff: float = 2.5,
    s11_limit_db: float = -15.0,
) -> dict[str, Any]:
    """Assemble a compact, grounded M1-M4 + Idea 1 + Idea 4 closed-loop packet."""
    m1_gate = m1_validity_gate(device_id=device_id, archive_dir=current_archive, require_3d_audit=False)
    m1_phys = m1_physics_reduce(
        device_id=device_id,
        archive_dir=current_archive,
        eps_eff=eps_eff,
        s11_limit_db=s11_limit_db,
        include_raw_tools=True,
    )

    n_ports = int(m1_phys.get("n_ports") or len(scored_ports) or 2)
    phys_compact: dict[str, Any] = {
        "observed_center_ghz": m1_phys.get("observed_center_ghz"),
        "warm_start_length_scale_hint": m1_phys.get("warm_start_length_scale_hint"),
        "first_principle_symptoms": [
            f"{s.get('axiom')}:{s.get('severity')}"
            for s in (m1_phys.get("first_principle_symptoms") or [])[:3]
            if isinstance(s, dict)
        ],
        "symptom_to_action": [
            {
                "id": a.get("id") or a.get("symptom_id"),
                "dir": a.get("dir") or a.get("direction_hint"),
                "act": str(a.get("action") or a.get("parameter_action") or "")[:40],
            }
            for a in (m1_phys.get("symptom_to_action") or [])[:2]
        ],
        "dissipation_svd": _compact_dissipation(m1_phys.get("dissipation_svd")),
        "bode_fano": _compact_bode_fano(m1_phys.get("bode_fano")),
        "kramers_kronig": _compact_kramers_kronig(m1_phys.get("kramers_kronig")),
        "vector_fitting": _compact_vector_fitting(m1_phys.get("vector_fitting")),
        "tdr_impulse": _compact_tdr(m1_phys.get("tdr_impulse")),
    }
    if n_ports >= 4:
        phys_compact["symmetry_eigenmodes"] = _compact_sym_modes(m1_phys.get("symmetry_eigenmodes"))
    if n_ports == 2 or fam == "bpf":
        phys_compact.update(
            _compact_gd_and_cm(m1_phys.get("group_delay_dispersion"), m1_phys.get("coupling_matrix"))
        )

    m1_block = {
        "validity": {
            "gate_verdict": m1_gate.get("gate_verdict"),
            "model_validity_status": (m1_gate.get("model_validity") or {}).get("status"),
            "physical_consistency_status": (m1_gate.get("physical_consistency") or {}).get("status"),
            "failing_metrics": (m1_gate.get("spec_compliance") or {}).get("failing_metrics") or [],
            "tightest_metric": (m1_gate.get("engineering_diagnostics") or {}).get("tightest_metric"),
        },
        "physics_reduction": phys_compact,
    }

    mem = build_episodic_memory(
        baseline_params,
        baseline_margins,
        steps,
        editable_params,
        param_bounds=param_bounds,
        grid_mm=grid_mm,
    )

    # M2 diagnosis & task plan loop
    is_native_m4 = device_id is not None and device_id in M4_NON_ARRAY_DEVICES
    if is_native_m4:
        trials_arg = list(completed_trial_archives) if completed_trial_archives else None
        solves_used = 1 + len(completed_trial_archives)
        d2 = m2_diagnose(
            device_id=device_id,
            archive_dir=baseline_archive,
            trial_archive_dirs=trials_arg,
            solve_budget=solve_budget + 1,
            solves_used=solves_used,
            require_3d_audit=False,
            sequential_parent=True,
            grid_mm_override=grid_mm,
        )
        pl2 = m2_task_plan_loop(
            device_id=device_id,
            archive_dir=baseline_archive,
            trial_archive_dirs=trials_arg,
            solve_budget=solve_budget + 1,
            solves_used=solves_used,
            require_3d_audit=False,
            sequential_parent=True,
            grid_mm_override=grid_mm,
        )
        loop_info = pl2.get("loop") or {}
        plan_steps = (pl2.get("plan") or {}).get("steps") or []
        m2_block = {
            "m1_gate_verdict": d2.get("m1_gate_verdict"),
            "surviving_hypotheses": d2.get("surviving_hypotheses"),
            "deterministic_verification": d2.get("deterministic_verification"),
            "discriminating_test_selection": d2.get("discriminating_test_selection"),
            "jacobian_sensitivity": d2.get("jacobian_sensitivity"),
            "monotonicity_check": d2.get("monotonicity_check"),
            "m4_routing": d2.get("m4_routing"),
            "plan_loop": {
                "current_stage": loop_info.get("loop_action") or (plan_steps[0].get("stage") if plan_steps else None),
                "next_actions": [
                    s.get("action") for s in plan_steps[:3] if isinstance(s, dict) and s.get("action")
                ],
                "next_trial_hint": loop_info.get("next_trial_hint"),
                "stagnation_detected": loop_info.get("stagnation_detected"),
            },
        }
    else:
        m2_block = _planar_m2_summary(fam=fam, m1_gate=m1_gate, mem=mem, solve_budget=solve_budget)

    # M3 co-optimization & Idea 1 selective abstention
    gated_cards = [
        apply_selective_abstention(
            card,
            editable_params=editable_params,
            scored_ports=scored_ports,
            multi_band=(len(tier1_cards) > 1),
            fixed_topology=True,
            param_bounds=param_bounds,
            split_limit_db=split_limit_db,
        )
        for card in tier1_cards
    ]
    compact_cards: list[dict[str, Any]] = []
    for gc in gated_cards:
        if isinstance(gc, dict):
            tg = gc.get("tool_gates")
            tg_compact = tg
            if isinstance(tg, dict) and isinstance(tg.get("gates"), dict):
                tg_compact = {
                    "summary": tg.get("summary"),
                    "gates": {
                        k: {"decision": v.get("decision"), "reasons": v.get("reasons")}
                        for k, v in tg["gates"].items()
                    },
                }
            card_c = {
                k: gc.get(k)
                for k in ("band_ghz", "center_ghz", "meets_reflection_limit", "reflection", "detuning", "scaling_candidate", "network")
                if k in gc
            }
            if tg_compact is not None:
                card_c["tool_gates"] = tg_compact
            if isinstance(gc.get("next_actions"), list):
                card_c["next_actions"] = gc["next_actions"][:3]
            compact_cards.append(card_c)
    gated_cards = compact_cards
    coopt_summary: dict[str, Any] = {}
    any_psm_abstained = any(
        ((gc.get("tool_gates") or {}).get("gates") or {}).get("port_side_match", {}).get("decision") == ABSTAIN
        for gc in gated_cards
    )
    if any_psm_abstained:
        coopt_summary["port_extension"] = {
            "decision": ABSTAIN,
            "reason": "fixed_topology_no_editable_feed_section",
        }
    if is_native_m4 and len(completed_trial_archives) >= 1:
        jac_prop = m3_coopt_propose(
            device_id=device_id,
            archive_dir=baseline_archive,
            method="jacobian_svd",
            trial_archive_dirs=completed_trial_archives,
            require_3d_audit=False,
            sequential_parent=True,
        )
        if isinstance(jac_prop, dict) and jac_prop.get("status") != "SKIPPED":
            coopt_summary["jacobian_svd"] = jac_prop

    gp_cand = _gp_surrogate_candidates(mem, editable_params, param_bounds, grid_mm)
    if gp_cand is not None:
        coopt_summary["gp_surrogate"] = gp_cand

    m3_block = {
        "tier1_gated": gated_cards,
        "coopt": coopt_summary,
    }

    # M4 realizability + Section 9.2 EM presolve physics gate
    pre_checks = _derive_presolve_checks(fam, device_id, current_params, editable_params=editable_params)
    r4 = m4_realizability_check(
        device_id=device_id,
        archive_dir=current_archive,
        params=current_params,
        presolve_checks=pre_checks,
        grid_mm_override=grid_mm,
    )
    l4 = r4.get("l4_realizability") or {}
    pre_res = r4.get("presolve_physics") or {}
    pre_checks_out = pre_res.get("checks") or {}
    m4_block = {
        "circuit_level_prediction_unverified_by_hfss": True,
        "classification": l4.get("classification"),
        "dfm_passed": l4.get("dfm_passed"),
        "grid_mm": l4.get("grid_mm"),
        "grid_passed": l4.get("grid_passed"),
        "bode_fano_ok": l4.get("bode_fano_ok"),
        "finite_q_il_db": l4.get("finite_q_il_db"),
        "mc_pass_rate": l4.get("mc_pass_rate"),
        "warnings": l4.get("warnings") or [],
        "presolve_physics": {
            "passed": pre_res.get("passed"),
            "w_theory_mm": pre_checks_out.get("w_theory_mm"),
            "violations": pre_res.get("failures") or pre_res.get("violations") or [],
            "checks": pre_checks_out,
        },
    }

    # Idea 4 episodic memory (strictly grounded)
    best_node = mem["best_node"]
    idea4_block = {
        "best_node": {
            "index": best_node["index"],
            "job": best_node["job"],
            "params": {p: best_node["params"].get(p) for p in editable_params},
            "worst_margin": round(float(best_node["worst_margin"]), 4),
        },
        "current_node_index": mem["current_node"]["index"],
        "regressed_from_best": mem["regressed_from_best"],
        "rollback_to_best_edit": mem["rollback_to_best_edit"],
        "already_evaluated_editable_states": mem["already_evaluated_editable_states"],
        "rollback_policy": mem["rollback_policy"],
        "parameter_coverage": mem["parameter_coverage"],
        "duplicate_or_oscillating_edits": mem["duplicate_or_oscillating_edits"],
        "empirical_sensitivities": _compact_sensitivities(mem["empirical_sensitivities"]),
        "protected_headroom": mem["protected_headroom"],
        "coupled_linear_estimate": mem["coupled_linear_estimate"],
    }

    guidance = _build_closed_loop_guidance(
        fam=fam,
        m1_block=m1_block,
        m2_block=m2_block,
        m3_block=m3_block,
        m4_block=m4_block,
        idea4_block=idea4_block,
        worst_margin=float(mem["current_node"]["worst_margin"]),
    )

    packet = {
        "closed_loop_guidance": guidance,
        "m1": m1_block,
        "m2": m2_block,
        "m3_and_idea1_gates": m3_block,
        "m4_realizability": m4_block,
        "idea4_episodic_memory": idea4_block,
    }
    return _trim_packet(packet)


def validate_m4_candidate_preflight(
    device_id: str | None,
    params: dict[str, float],
    *,
    grid_mm: float = 0.1,
) -> tuple[bool, list[str]]:
    """Zero-HFSS-cost pre-submission geometry & M4 realizability guard."""
    reasons: list[str] = []
    if device_id is not None and device_id in M4_NON_ARRAY_DEVICES:
        spec = M4_NON_ARRAY_DEVICES[device_id]
        try:
            lay = spec["layout_fn"](params)
            chk = dry_check_layout(lay, case_id=device_id)
            if not chk.get("ok"):
                reasons.append(f"dry_check_layout_failed: {chk}")
        except Exception as exc:
            reasons.append(f"layout_generation_failed: {exc}")

    r4 = m4_realizability_check(device_id=device_id, params=params, grid_mm_override=grid_mm)
    l4 = r4.get("l4_realizability") or {}
    if not l4.get("dfm_passed", True):
        reasons.append(f"m4_dfm_violation: {l4.get('dfm_violations') or l4.get('warnings')}")
    if not l4.get("grid_passed", True):
        reasons.append(f"m4_grid_violation: {l4.get('grid_violations')}")
    return len(reasons) == 0, reasons
