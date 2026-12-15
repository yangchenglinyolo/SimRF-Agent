"""Round 2 Task B (3.5 GHz ABSF) — Single-Variable Sensitivity, M5 Idea Synthesis, Bidirectional Screening & DFM Gate.

STRICT AGENTS.md §1 COMPLIANCE:
- All electromagnetic predictions computed here are CIRCUIT-LEVEL PREDICTIONS ONLY
  (`circuit_level_prediction_unverified_by_hfss: True`).
- Checks full stopband (3.3-3.7 GHz) AND full passbands (2.0-2.8 & 4.2-5.0 GHz),
  including BOTH directions (S11 & S22, A_p1 & A_p2) for asymmetric Idea B2.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from rf_agent.m5_m6_research import ResearchIdeaCard, normalized_jacobian_analysis
from research_exploration.r4_r6_screen_all import (
    FREQS_B,
    PB_MASK,
    SB_MASK,
    SUB,
    _abcd_shunt_y,
    _abcd_tline,
    _abcd_to_s2,
    _coupled_2port_bandstop_cell,
    _sim_b2_comp_diplexer,
    _snap,
    _y_open_stub,
    _y_short_stub,
    coupled_ms_props,
    microstrip_props,
)

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r2"

B3_FROZEN_PARAMS = {
    "w50_mm": 1.7,
    "ws_mm": 0.3,
    "ls_mm": 14.1,
    "wm_mm": 1.8,
    "l_mid_mm": 13.9,
    "l_off_mm": 14.4,
    "wa1_mm": 0.7,
    "la1_mm": 13.1,
    "wsh1_mm": 5.0,
    "lsh1_mm": 12.8,
    "wa2_mm": 0.3,
    "la2_mm": 15.4,
    "wsh2_mm": 5.0,
    "lsh2_mm": 12.8,
    "ra_ohm": 70.0,
}


def eval_task_b_bidir(s_list: list[tuple[complex, complex, complex, complex]]) -> dict[str, Any]:
    """Evaluate full bidirectional S-parameters for Task B circuit screening."""
    s11_db = np.array([20.0 * math.log10(max(abs(s[0]), 1e-15)) for s in s_list])
    s21_db = np.array([20.0 * math.log10(max(abs(s[1]), 1e-15)) for s in s_list])
    s22_db = np.array([20.0 * math.log10(max(abs(s[3]), 1e-15)) for s in s_list])
    a1_pct = np.array([100.0 * max(0.0, 1.0 - abs(s[0]) ** 2 - abs(s[1]) ** 2) for s in s_list])
    a2_pct = np.array([100.0 * max(0.0, 1.0 - abs(s[3]) ** 2 - abs(s[2]) ** 2) for s in s_list])

    sb_s21 = float(np.max(s21_db[SB_MASK]))
    sb_s11 = float(np.max(s11_db[SB_MASK]))
    sb_s22 = float(np.max(s22_db[SB_MASK]))
    sb_a1 = float(np.min(a1_pct[SB_MASK]))
    sb_a2 = float(np.min(a2_pct[SB_MASK]))
    pb_il = float(-np.min(s21_db[PB_MASK]))
    pb_s11 = float(np.max(s11_db[PB_MASK]))
    pb_s22 = float(np.max(s22_db[PB_MASK]))

    # Fixed frequencies for diagnostic breakdown
    f33_i = int(np.argmin(np.abs(FREQS_B - 3.3)))
    f35_i = int(np.argmin(np.abs(FREQS_B - 3.5)))
    f37_i = int(np.argmin(np.abs(FREQS_B - 3.7)))
    f28_i = int(np.argmin(np.abs(FREQS_B - 2.8)))
    f42_i = int(np.argmin(np.abs(FREQS_B - 4.2)))

    worst_refl_sb = max(sb_s11, sb_s22)
    worst_abs_sb = min(sb_a1, sb_a2)
    viol = (
        max(0.0, sb_s21 + 20.0) / 10.0
        + max(0.0, worst_refl_sb + 15.0) / 5.0
        + max(0.0, 95.0 - worst_abs_sb) / 15.0
        + max(0.0, pb_il - 0.5) / 0.5
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "stopband_max_s21_db": round(sb_s21, 3),
        "stopband_max_s11_db": round(sb_s11, 3),
        "stopband_max_s22_db": round(sb_s22, 3),
        "stopband_min_a1_pct": round(sb_a1, 2),
        "stopband_min_a2_pct": round(sb_a2, 2),
        "passband_max_il_db": round(pb_il, 3),
        "passband_max_s11_db": round(pb_s11, 3),
        "passband_max_s22_db": round(pb_s22, 3),
        "s11_3p3_db": round(float(s11_db[f33_i]), 3),
        "s11_3p5_db": round(float(s11_db[f35_i]), 3),
        "s11_3p7_db": round(float(s11_db[f37_i]), 3),
        "il_2p8_db": round(float(-s21_db[f28_i]), 3),
        "il_4p2_db": round(float(-s21_db[f42_i]), 3),
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(
            sb_s21 <= -20.0 and sb_s11 <= -15.0 and sb_s22 <= -15.0
            and sb_a1 >= 95.0 and sb_a2 >= 95.0 and pb_il <= 0.5
        ),
    }


def _y_sir_shorted_stub(z1: float, g1: complex, l1: float, z2: float, g2: complex, l2: float) -> complex:
    """Shorted stub at far tip (l2) cascading into impedance step (l1) toward junction."""
    y_tip = _y_short_stub(z2, g2, l2)
    m = _abcd_tline(z1, g1, l1)
    y0 = 1.0 / z1
    gl = g1 * max(l1, 0.0)
    th = cmath.tanh(gl)
    return y0 * (y_tip + y0 * th) / (y0 + y_tip * th)


def _sim_b1_sir(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    """Idea B1: Complementary 2-pole BSF + SIR stepped-impedance absorptive shorted stubs (2 resistors)."""
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zm, _, gm = microstrip_props(p["wm_mm"], f)
        za1, _, ga1 = microstrip_props(p["wa1_mm"], f)
        za2, _, ga2 = microstrip_props(p["wa2_mm"], f)
        zsh1a, _, gsh1a = microstrip_props(p["wsh1a_mm"], f)
        zsh1b, _, gsh1b = microstrip_props(p["wsh1b_mm"], f)
        zsh2a, _, gsh2a = microstrip_props(p["wsh2a_mm"], f)
        zsh2b, _, gsh2b = microstrip_props(p["wsh2b_mm"], f)
        y1 = _y_sir_shorted_stub(zsh1a, gsh1a, p["lsh1a_mm"], zsh1b, gsh1b, p["lsh1b_mm"])
        y2 = _y_sir_shorted_stub(zsh2a, gsh2a, p["lsh2a_mm"], zsh2b, gsh2b, p["lsh2b_mm"])
        m_br = _abcd_tline(za1, ga1, p["la1_mm"]) @ _abcd_shunt_y(y1) @ _abcd_tline(za2, ga2, p["la2_mm"]) @ _abcd_shunt_y(y2)
        y_abs = (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = _abcd_tline(z50, g50, p["l_off_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, p["l_mid_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(z50, g50, p["l_off_mm"])
        out.append(_abcd_to_s2(_abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)))
    return out


def _sim_b2_stagger(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    """Idea B2: Stagger-tuned asymmetric Left/Right absorptive diplexer arms (2 resistors)."""
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zm, _, gm = microstrip_props(p["wm_mm"], f)

        def _arm_y(wa1: float, la1: float, wsh1: float, lsh1: float, wa2: float, la2: float, wsh2: float, lsh2: float, ra: float) -> complex:
            za1, _, ga1 = microstrip_props(wa1, f)
            zsh1, _, gsh1 = microstrip_props(wsh1, f)
            za2, _, ga2 = microstrip_props(wa2, f)
            zsh2, _, gsh2 = microstrip_props(wsh2, f)
            mb = (
                _abcd_tline(za1, ga1, la1)
                @ _abcd_shunt_y(_y_short_stub(zsh1, gsh1, lsh1))
                @ _abcd_tline(za2, ga2, la2)
                @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, lsh2))
            )
            return (mb[1, 0] * ra + mb[1, 1]) / (mb[0, 0] * ra + mb[0, 1])

        y_l = _arm_y(p["wa1_l_mm"], p["la1_l_mm"], p["wsh1_l_mm"], p["lsh1_l_mm"], p["wa2_mm"], p["la2_mm"], p["wsh2_mm"], p["lsh2_l_mm"], p["ra_l_ohm"])
        y_r = _arm_y(p["wa1_r_mm"], p["la1_r_mm"], p["wsh1_r_mm"], p["lsh1_r_mm"], p["wa2_mm"], p["la2_mm"], p["wsh2_mm"], p["lsh2_r_mm"], p["ra_r_ohm"])
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = _abcd_tline(z50, g50, p["l_off_l_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, p["l_mid_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(z50, g50, p["l_off_r_mm"])
        out.append(_abcd_to_s2(_abcd_shunt_y(y_l) @ m_core @ _abcd_shunt_y(y_r)))
    return out


def _sim_b3_coupled_assist(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    """Idea B3: Coupled-line assisted absorptive cells + 2-pole open-stub core (2 resistors)."""
    out = []
    for f in FREQS_B:
        ze, zo, ge, go = coupled_ms_props(p["wc_mm"], p["sc_mm"], f)
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zm, _, gm = microstrip_props(p["wm_mm"], f)
        zst, _, gst = microstrip_props(p["wst_mm"], f)
        # Coupled port 3 loaded with shorted stub + Ra series/parallel termination; port 4 open
        y_sh = _y_short_stub(zst, gst, p["lst_mm"])
        z_load3 = 1.0 / (y_sh + 1.0 / p["ra_ohm"])
        cell_l = _coupled_2port_bandstop_cell(ze, zo, ge, go, p["lc_mm"], z_load3, 1e12 + 0j)
        cell_r = np.array([[cell_l[1, 1], cell_l[0, 1]], [cell_l[1, 0], cell_l[0, 0]]], dtype=np.complex128)
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = _abcd_tline(z50, g50, p["l_off_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, p["l_mid_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(z50, g50, p["l_off_mm"])
        out.append(_abcd_to_s2(cell_l @ m_core @ cell_r))
    return out


def _optimize_0p1mm(sim_fn: Any, base: dict[str, float], keys: list[str], bounds: list[tuple[float, float]], steps: list[float], maxiter: int = 120) -> tuple[dict[str, float], dict[str, Any]]:
    x0 = np.array([base[k] for k in keys], dtype=float)

    def _decode(x: np.ndarray) -> dict[str, float]:
        d = dict(base)
        for idx, k in enumerate(keys):
            lo, hi = bounds[idx]
            val = min(hi, max(lo, float(x[idx])))
            d[k] = _snap(val, steps[idx])
        return d

    def _obj(x: np.ndarray) -> float:
        d = dict(base)
        for idx, k in enumerate(keys):
            lo, hi = bounds[idx]
            d[k] = min(hi, max(lo, float(x[idx])))
        ev = eval_task_b_bidir(sim_fn(d))
        worst_sb_r = max(ev["stopband_max_s11_db"], ev["stopband_max_s22_db"])
        worst_sb_a = min(ev["stopband_min_a1_pct"], ev["stopband_min_a2_pct"])
        return (
            3.0 * max(0.0, ev["stopband_max_s21_db"] + 21.0)
            + 4.0 * max(0.0, worst_sb_r + 15.5)
            + 1.0 * max(0.0, 95.5 - worst_sb_a)
            + 8.0 * max(0.0, ev["passband_max_il_db"] - 0.5)
            + 0.05 * max(ev["stopband_max_s21_db"], -40.0)
            + 0.15 * ev["passband_max_il_db"]
        )

    res = minimize(_obj, x0, method="Powell", options={"maxiter": maxiter, "ftol": 1e-4})
    p_snap = _decode(res.x)
    ev_snap = eval_task_b_bidir(sim_fn(p_snap))
    return p_snap, ev_snap


def _dfm_check(params: dict[str, Any]) -> dict[str, Any]:
    mm_vals = {k: v for k, v in params.items() if k.endswith("_mm")}
    return l4_realizability_gate(mm_vals, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Single-variable causal sweep around B3_FROZEN_PARAMS in circuit model
    base_ev = eval_task_b_bidir(_sim_b2_comp_diplexer(B3_FROZEN_PARAMS))
    sv_vars = [
        ("ws_mm", 0.1), ("ls_mm", 0.3), ("wm_mm", 0.2), ("l_mid_mm", 0.4),
        ("l_off_mm", 0.5), ("wa1_mm", 0.2), ("la1_mm", 0.4), ("lsh1_mm", 0.4),
        ("wa2_mm", 0.2), ("ra_ohm", 15.0),
    ]
    sv_rows: list[dict[str, Any]] = []
    J_cols = []
    for k, step in sv_vars:
        p_hi = dict(B3_FROZEN_PARAMS); p_hi[k] = round(p_hi[k] + step, 4)
        p_lo = dict(B3_FROZEN_PARAMS); p_lo[k] = round(max(0.2 if k.endswith("_mm") else 15.0, p_lo[k] - step), 4)
        e_hi = eval_task_b_bidir(_sim_b2_comp_diplexer(p_hi))
        e_lo = eval_task_b_bidir(_sim_b2_comp_diplexer(p_lo))
        best_dir = ("+", p_hi, e_hi) if e_hi["predicted_pvs"] >= e_lo["predicted_pvs"] else ("-", p_lo, e_lo)
        # Derivatives wrt metrics [s11_3p3_db, sb_s11, il_2p8_db, pb_il]
        denom = max(p_hi[k] - p_lo[k], 1e-6)
        J_cols.append([
            (e_hi["s11_3p3_db"] - e_lo["s11_3p3_db"]) / denom,
            (e_hi["stopband_max_s11_db"] - e_lo["stopband_max_s11_db"]) / denom,
            (e_hi["il_2p8_db"] - e_lo["il_2p8_db"]) / denom,
            (e_hi["passband_max_il_db"] - e_lo["passband_max_il_db"]) / denom,
        ])
        sv_rows.append({
            "param": k,
            "step": step,
            "best_sign": best_dir[0],
            "best_val": best_dir[1][k],
            "predicted_pvs": best_dir[2]["predicted_pvs"],
            "delta_pvs": round(best_dir[2]["predicted_pvs"] - base_ev["predicted_pvs"], 5),
            "s11_3p3_db": best_dir[2]["s11_3p3_db"],
            "il_2p8_db": best_dir[2]["il_2p8_db"],
            "stopband_max_s11_db": best_dir[2]["stopband_max_s11_db"],
            "passband_max_il_db": best_dir[2]["passband_max_il_db"],
        })
    sv_rows.sort(key=lambda r: r["predicted_pvs"], reverse=True)
    J_b = np.column_stack(J_cols)
    jac_b = normalized_jacobian_analysis(
        J_b,
        [s for _, s in sv_vars],
        [3.0, 3.0, 0.5, 0.5],
        [v for v, _ in sv_vars],
        ["s11_3p3_db", "sb_max_s11_db", "il_2p8_db", "pb_max_il_db"],
        source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS",
        signed_response=True,
    )

    # 2. Screen Idea B1 (SIR absorptive stubs)
    b1_base = {
        "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.3, "wm_mm": 1.9, "l_mid_mm": 13.1, "l_off_mm": 13.6,
        "wa1_mm": 0.7, "la1_mm": 12.2, "wa2_mm": 0.3, "la2_mm": 14.0,
        "wsh1a_mm": 3.2, "lsh1a_mm": 6.0, "wsh1b_mm": 5.4, "lsh1b_mm": 5.5,
        "wsh2a_mm": 3.2, "lsh2a_mm": 6.0, "wsh2b_mm": 5.4, "lsh2b_mm": 5.5, "ra_ohm": 70.0,
    }
    p_b1, ev_b1 = _optimize_0p1mm(
        _sim_b1_sir, b1_base,
        ["ls_mm", "l_off_mm", "wa1_mm", "la1_mm", "wsh1a_mm", "lsh1a_mm", "wsh1b_mm", "lsh1b_mm", "wsh2a_mm", "lsh2a_mm", "lsh2b_mm", "ra_ohm"],
        [(11.5, 14.5), (11.0, 15.5), (0.3, 1.4), (9.0, 15.0), (1.0, 5.5), (3.0, 9.0), (2.0, 6.0), (3.0, 9.0), (1.0, 5.5), (3.0, 9.0), (3.0, 9.0), (35.0, 120.0)],
        [0.1]*11 + [5.0], maxiter=140,
    )

    # 3. Screen Idea B2 (Stagger-tuned asymmetric arms, checking S11 & S22)
    b2_base = {
        "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.3, "wm_mm": 1.9, "l_mid_mm": 13.1,
        "l_off_l_mm": 13.2, "l_off_r_mm": 14.0,
        "wa1_l_mm": 0.7, "la1_l_mm": 12.0, "wsh1_l_mm": 5.0, "lsh1_l_mm": 12.8, "lsh2_l_mm": 12.8, "ra_l_ohm": 65.0,
        "wa1_r_mm": 0.7, "la1_r_mm": 12.8, "wsh1_r_mm": 5.0, "lsh1_r_mm": 11.4, "lsh2_r_mm": 11.4, "ra_r_ohm": 75.0,
        "wa2_mm": 0.3, "la2_mm": 14.4, "wsh2_mm": 5.0,
    }
    p_b2, ev_b2 = _optimize_0p1mm(
        _sim_b2_stagger, b2_base,
        ["ls_mm", "l_off_l_mm", "l_off_r_mm", "la1_l_mm", "lsh1_l_mm", "lsh2_l_mm", "ra_l_ohm", "la1_r_mm", "lsh1_r_mm", "lsh2_r_mm", "ra_r_ohm"],
        [(11.5, 14.5), (10.5, 16.0), (10.5, 16.0), (9.5, 15.0), (9.5, 14.5), (9.5, 14.5), (35.0, 120.0), (9.5, 15.0), (9.5, 14.5), (9.5, 14.5), (35.0, 120.0)],
        [0.1]*6 + [5.0] + [0.1]*3 + [5.0], maxiter=140,
    )

    # 4. Screen Idea B3 (Coupled-line assisted absorptive arm)
    b3_base = {
        "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.3, "wm_mm": 1.8, "l_mid_mm": 13.1, "l_off_mm": 10.0,
        "wc_mm": 1.2, "sc_mm": 0.3, "lc_mm": 13.5, "wst_mm": 3.0, "lst_mm": 12.2, "ra_ohm": 55.0,
    }
    p_b3, ev_b3 = _optimize_0p1mm(
        _sim_b3_coupled_assist, b3_base,
        ["ls_mm", "l_off_mm", "wc_mm", "sc_mm", "lc_mm", "wst_mm", "lst_mm", "ra_ohm"],
        [(11.5, 14.5), (6.0, 15.0), (0.4, 2.2), (0.2, 0.8), (10.0, 16.0), (1.0, 5.0), (9.5, 14.5), (25.0, 120.0)],
        [0.1]*7 + [5.0], maxiter=120,
    )

    # M5 Idea Cards with literature refs & pre-sim registration
    lit_refs = [
        {"authors": "D. Psychogiou & R. Gomez-Garcia", "title": "Reflectionless Adaptive RF Filters: Bandpass, Bandstop, and Cascade Designs", "venue": "IEEE TMTT vol. 65, no. 11, pp. 4593-4605", "year": "2017", "doi": "10.1109/TMTT.2017.2734086"},
        {"authors": "M. A. Morgan & T. A. Boyd", "title": "Theoretical and Experimental Study of a New Class of Reflectionless Filter", "venue": "IEEE TMTT", "year": "2011"},
    ]
    cards = [
        ResearchIdeaCard(
            idea_id="B_r2_sv_causal",
            task_id="task_b",
            title=f"Single-variable causal probe on frozen b3 ({sv_rows[0]['param']} -> {sv_rows[0]['best_val']})",
            physical_basis="Directly isolates the single parameter with largest normalized sensitivity on 3.3 GHz reflection & 2.8 GHz skirt loss.",
            literature_refs=lit_refs,
            math_model="Complementary 2-pole BSF + shorted-stub diplexer ABCD sensitivity J_tilde",
            expected_effect=f"Shift {sv_rows[0]['param']} to improve 3.3 GHz match / passband skirt without multi-variable confounding.",
            side_effects="Center notch may shift slightly (~20-50 MHz) when changing offset/stub length.",
            falsification_condition="No monotonic reduction in target metric violation vs frozen b3_absf_v3.",
            verification_cost={"circuit_evals": 20, "hfss_budget_allocated": 1},
            novelty_classification="structural_improvement",
            pre_sim_prediction=sv_rows[0],
            acceptance_gate={"stopband_max_s21_db": -20.0, "stopband_max_s11_db": -15.0, "stopband_min_abs_pct": 95.0, "passband_max_il_db": 0.5},
            status="screened_circuit",
        ).to_dict(),
        ResearchIdeaCard(
            idea_id="B1_r2_sir_absorber",
            task_id="task_b",
            title="Stepped-impedance resonator (SIR) shorted-stub absorptive arms",
            physical_basis="Two-step impedance transformation in each shorted stub controls input susceptance slope dB/df across 3.3-3.7 GHz and pushes first parasitic passband notch higher.",
            literature_refs=lit_refs,
            math_model="Y_sir(f) = Y01*(Y_short(Z2,l2)+jY01*tan(th1))/(Y01+j*Y_short*tan(th1))",
            expected_effect="Flatten stopband S11 <= -15 dB across 3.3-3.7 GHz and lower 2.8 GHz transition IL.",
            side_effects="Step discontinuity parasitic capacitance in microstrip can lower effective resonance vs ideal ABCD.",
            falsification_condition="HFSS 3D solve shows worse stopband S11 and worse passband IL than b3_absf_v3 after alignment.",
            verification_cost={"circuit_evals": 140, "hfss_budget_allocated": 2},
            novelty_classification="structural_improvement",
            pre_sim_prediction=ev_b1,
            acceptance_gate={"stopband_max_s21_db": -20.0, "stopband_max_s11_db": -15.0, "stopband_min_abs_pct": 95.0, "passband_max_il_db": 0.5},
            status="screened_circuit",
        ).to_dict(),
        ResearchIdeaCard(
            idea_id="B2_r2_stagger_arms",
            task_id="task_b",
            title="Stagger-tuned asymmetric Left/Right absorptive arms",
            physical_basis="Staggering Left arm below 3.5 GHz and Right arm above 3.5 GHz broadens absorption bandwidth, subject to bidirectional S11 and S22 symmetry check.",
            literature_refs=lit_refs,
            math_model="Asymmetric ABCD cascade Y_L(f) || M_core || Y_R(f) verifying S11 and S22 jointly",
            expected_effect="Broaden stopband match bandwidth across 3.3-3.7 GHz; risk is asymmetric S11 vs S22 degradation.",
            side_effects="Loss of symmetry can worsen S22 even when S11 improves.",
            falsification_condition="Either S11 or S22 fails -15 dB more severely than symmetric b3_absf_v3, or passband IL worsens.",
            verification_cost={"circuit_evals": 140, "hfss_budget_allocated": 1},
            novelty_classification="structural_improvement",
            pre_sim_prediction=ev_b2,
            acceptance_gate={"stopband_max_s21_db": -20.0, "stopband_max_s11_db": -15.0, "stopband_max_s22_db": -15.0, "passband_max_il_db": 0.5},
            status="screened_circuit",
        ).to_dict(),
        ResearchIdeaCard(
            idea_id="B3_r2_coupled_assist",
            task_id="task_b",
            title="Coupled-line assisted absorptive arm (2 resistors)",
            physical_basis="Edge-coupled lambda/4 microstrip section controls external coupling Q_e to the lossy shorted-stub tank.",
            literature_refs=lit_refs,
            math_model="4-port coupled Z-matrix terminated with (shorted stub || R_a) reduced to 2-port ABCD",
            expected_effect="Decouples stopband external Q_e from direct T-junction discontinuity.",
            side_effects="Weak coupling at realizable PCB gaps (>=0.2 mm) limits stopband bandwidth on h=0.762 mm RO4350B.",
            falsification_condition="Circuit or HFSS stopband S21 > -20 dB or stopband A_min < 85%.",
            verification_cost={"circuit_evals": 120, "hfss_budget_allocated": 0},
            novelty_classification="method_transfer",
            pre_sim_prediction=ev_b3,
            acceptance_gate={"stopband_max_s21_db": -20.0, "stopband_max_s11_db": -15.0, "stopband_min_abs_pct": 95.0, "passband_max_il_db": 0.5},
            status="screened_circuit",
        ).to_dict(),
    ]

    summary = {
        "notice": "CIRCUIT-LEVEL PREDICTIONS ONLY (UNVERIFIED BY HFSS). Sole authority is HFSS 2026.1.",
        "frozen_b3_circuit_eval": base_ev,
        "single_variable_ranking_around_b3": sv_rows,
        "single_variable_normalized_jacobian": jac_b,
        "candidates": {
            "B1_r2_sir_absorber": {"params": p_b1, "eval": ev_b1, "dfm": _dfm_check(p_b1)},
            "B2_r2_stagger_arms": {"params": p_b2, "eval": ev_b2, "dfm": _dfm_check(p_b2)},
            "B3_r2_coupled_assist": {"params": p_b3, "eval": ev_b3, "dfm": _dfm_check(p_b3)},
        },
        "m5_idea_cards": cards,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "task_b_r2_screening.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Task B R2 Screen] SV #1:", sv_rows[0])
    print("[Task B R2 Screen] B1_sir:", ev_b1["stopband_max_s21_db"], ev_b1["stopband_max_s11_db"], ev_b1["stopband_min_a1_pct"], ev_b1["passband_max_il_db"], "pvs=", ev_b1["predicted_pvs"])
    print("[Task B R2 Screen] B2_stag:", ev_b2["stopband_max_s21_db"], ev_b2["stopband_max_s11_db"], ev_b2["stopband_max_s22_db"], ev_b2["passband_max_il_db"], "pvs=", ev_b2["predicted_pvs"])
    print("[Task B R2 Screen] B3_cpl:", ev_b3["stopband_max_s21_db"], ev_b3["stopband_max_s11_db"], ev_b3["stopband_min_a1_pct"], ev_b3["passband_max_il_db"], "pvs=", ev_b3["predicted_pvs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
