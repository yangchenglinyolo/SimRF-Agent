"""Round 3 Route 1 — RO4350B Coupling & Topology Circuit Screening (Zero HFSS Solves).

STRICT AGENTS.md §1/§4/§6 COMPLIANCE:
- ZERO HFSS solves launched or existing .aedt/.s2p archives modified.
- ALL results produced here are CIRCUIT-LEVEL PREDICTIONS ONLY
  (`circuit_level_prediction_unverified_by_hfss: True`, status_label: "候选，电路级预测，未经 HFSS 验证").
- Unified port reference plane (5.0 mm w50=1.7 mm microstrip feeds at P1 and P2) and
  unified frequency grid (`FREQS_301 = np.linspace(2.0, 5.0, 301)` matching `b9/native.s2p`).
- Exact complex nodal/branch power conservation on the actual lossy network (NO lossless subtraction
  proxy): P_ref + P_trans + P_resistors + P_main_path_loss + P_abs_non_resistor_loss == 100.0%.
"""

from __future__ import annotations

import argparse
import cmath
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from research_exploration.r4_r6_screen_all import (
    _abcd_series_z,
    _abcd_shunt_y,
    _abcd_tline,
    _abcd_to_s2,
    _snap,
    _y_open_stub,
    _y_short_stub,
    coupled_ms_props,
    microstrip_props,
)

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3"
OUT_JSON = OUT_DIR / "r3_route1_topology_screening.json"

Z0_PORT = 50.0
W50_MM = 1.7
FEED_MM = 5.0
SUB_TAND = 0.0037

FREQS_301 = np.linspace(2.0, 5.0, 301)
SB_MASK_301 = (FREQS_301 >= 3.3 - 1e-9) & (FREQS_301 <= 3.7 + 1e-9)
PB_LOW_MASK_301 = (FREQS_301 >= 2.0 - 1e-9) & (FREQS_301 <= 2.8 + 1e-9)
PB_HIGH_MASK_301 = (FREQS_301 >= 4.2 - 1e-9) & (FREQS_301 <= 5.0 + 1e-9)
PB_MASK_301 = PB_LOW_MASK_301 | PB_HIGH_MASK_301

OPT_FREQS = np.array([
    2.0, 2.1, 2.2, 2.4, 2.6, 2.7, 2.75, 2.8,
    3.3, 3.35, 3.4, 3.45, 3.5, 3.55, 3.6, 3.65, 3.7,
    4.2, 4.25, 4.3, 4.4, 4.6, 4.8, 4.9, 5.0,
])
OPT_SB_MASK = (OPT_FREQS >= 3.3 - 1e-9) & (OPT_FREQS <= 3.7 + 1e-9)
OPT_PB_MASK = ((OPT_FREQS >= 2.0 - 1e-9) & (OPT_FREQS <= 2.8 + 1e-9)) | (
    (OPT_FREQS >= 4.2 - 1e-9) & (OPT_FREQS <= 5.0 + 1e-9)
)
OPT_EDGE_IDXS = (int(np.argmin(np.abs(OPT_FREQS - 2.8))), int(np.argmin(np.abs(OPT_FREQS - 4.2))))
KEY_FREQS = (2.0, 2.4, 2.8, 3.5, 4.2, 4.6, 5.0)

B9_PARAMS: dict[str, float] = {
    "w50_mm": 1.7,
    "ws_mm": 0.3,
    "ls_mm": 13.8,
    "wm_mm": 1.8,
    "l_mid_mm": 13.9,
    "l_off_mm": 14.4,
    "wa1_mm": 0.6,
    "la1_mm": 13.1,
    "wsh1_mm": 5.0,
    "lsh1_mm": 12.8,
    "wa2_mm": 0.3,
    "la2_mm": 15.4,
    "wsh2_mm": 5.0,
    "lsh2_mm": 12.8,
    "ra_ohm": 70.0,
}


@dataclass(frozen=True)
class QSpec:
    name: str
    q_l_3p5: float
    q_c_3p5: float
    c_pad_pf: float
    l_via_nh: float
    q_via_3p5: float
    c_esl_nh: float = 0.25
    ideal_zero_parasitic: bool = False


Q_TIERS: dict[str, QSpec] = {
    "pessimistic": QSpec("pessimistic", q_l_3p5=40.0, q_c_3p5=100.0, c_pad_pf=0.08, l_via_nh=0.35, q_via_3p5=80.0),
    "nominal": QSpec("nominal", q_l_3p5=60.0, q_c_3p5=150.0, c_pad_pf=0.05, l_via_nh=0.25, q_via_3p5=100.0),
    "high_q_aircore": QSpec("high_q_aircore", q_l_3p5=90.0, q_c_3p5=250.0, c_pad_pf=0.03, l_via_nh=0.20, q_via_3p5=120.0),
    "ideal_test": QSpec(
        "ideal_test",
        q_l_3p5=1e12,
        q_c_3p5=1e12,
        c_pad_pf=0.0,
        l_via_nh=0.0,
        q_via_3p5=1e12,
        c_esl_nh=0.0,
        ideal_zero_parasitic=True,
    ),
}


def ms_props(w_mm: float, f_ghz: float, *, lossless: bool = False) -> tuple[float, float, complex]:
    z0, ee, g = microstrip_props(w_mm, f_ghz)
    return z0, ee, (complex(0.0, g.imag) if lossless else g)


def _l_srf_ghz(l_nh: float) -> float:
    return min(14.0, 26.0 / math.sqrt(max(l_nh, 0.5)))


def _c_srf_ghz(c_pf: float, qspec: QSpec) -> float:
    if qspec.c_esl_nh <= 0.0:
        return 1e6
    return 1.0 / (2.0 * math.pi * math.sqrt(max(c_pf * 1e-12 * qspec.c_esl_nh * 1e-9, 1e-30))) / 1e9


def z_inductor(l_nh: float, f_ghz: float, qspec: QSpec) -> complex:
    w = 2.0 * math.pi * f_ghz * 1e9
    l_h = l_nh * 1e-9
    if qspec.ideal_zero_parasitic:
        return complex(0.0, w * l_h)
    q_f = qspec.q_l_3p5 * math.sqrt(max(f_ghz, 0.1) / 3.5)
    z_ser = complex((w * l_h) / max(q_f, 1.0), w * l_h)
    f_srf = _l_srf_ghz(l_nh) * 1e9
    c_p = 1.0 / ((2.0 * math.pi * f_srf) ** 2 * max(l_h, 1e-15))
    y_tot = (1.0 / z_ser) + complex(w * c_p * SUB_TAND, w * c_p)
    return 1.0 / y_tot


def z_capacitor(c_pf: float, f_ghz: float, qspec: QSpec) -> complex:
    w = 2.0 * math.pi * f_ghz * 1e9
    c_f = c_pf * 1e-12
    if qspec.ideal_zero_parasitic:
        return complex(0.0, -1.0 / (w * c_f))
    q_f = qspec.q_c_3p5 * (3.5 / max(f_ghz, 0.1))
    r_c = 1.0 / (w * c_f * max(q_f, 1.0))
    return complex(r_c, w * (qspec.c_esl_nh * 1e-9) - 1.0 / (w * c_f))


def y_pad(f_ghz: float, qspec: QSpec, mult: float = 1.0) -> complex:
    if qspec.ideal_zero_parasitic or qspec.c_pad_pf <= 0.0:
        return 0j
    w = 2.0 * math.pi * f_ghz * 1e9
    c_p = qspec.c_pad_pf * 1e-12 * mult
    return complex(w * c_p * SUB_TAND, w * c_p)


def z_via(f_ghz: float, qspec: QSpec) -> complex:
    if qspec.ideal_zero_parasitic or qspec.l_via_nh <= 0.0:
        return 0j
    w = 2.0 * math.pi * f_ghz * 1e9
    l_v = qspec.l_via_nh * 1e-9
    q_v = qspec.q_via_3p5 * math.sqrt(max(f_ghz, 0.1) / 3.5)
    return complex((w * l_v) / max(q_v, 1.0), w * l_v)


def _coupled_2port_open24_abcd(w_mm: float, s_mm: float, l_mm: float, f_ghz: float, *, lossless: bool = False) -> np.ndarray:
    """Exact 2-port diagonal coupled-line bandpass cell (P1->P3 with P2, P4 open-circuited)."""
    ze, zo, ge, go = coupled_ms_props(w_mm, s_mm, f_ghz)
    if lossless:
        ge = complex(0.0, ge.imag)
        go = complex(0.0, go.imag)
    coth_e = 1.0 / cmath.tanh(ge * l_mm)
    coth_o = 1.0 / cmath.tanh(go * l_mm)
    csch_e = 1.0 / cmath.sinh(ge * l_mm)
    csch_o = 1.0 / cmath.sinh(go * l_mm)
    z11 = 0.5 * (ze * coth_e + zo * coth_o)
    z13 = 0.5 * (ze * csch_e - zo * csch_o)
    if abs(z13) < 1e-12:
        z13 = complex(1e-12, 0.0)
    a = z11 / z13
    b = (z11 * z11 - z13 * z13) / z13
    c = 1.0 / z13
    return np.array([[a, b], [c, a]], dtype=np.complex128)


def _abcd_to_y2(m: np.ndarray) -> np.ndarray:
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    if abs(b) < 1e-15:
        b = complex(1e-15, 0.0)
    return np.array([[d / b, (b * c - a * d) / b], [-1.0 / b, a / b]], dtype=np.complex128)


def _y2_to_abcd(y: np.ndarray) -> np.ndarray:
    y11, y12, y21, y22 = y[0, 0], y[0, 1], y[1, 0], y[1, 1]
    if abs(y21) < 1e-15:
        y21 = complex(1e-15, 0.0)
    a = -y22 / y21
    b = -1.0 / y21
    c = -(y11 * y22 - y12 * y21) / y21
    d = -y11 / y21
    return np.array([[a, b], [c, d]], dtype=np.complex128)


def _inv_abcd(m: np.ndarray) -> np.ndarray:
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    return np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]], dtype=np.complex128) / det


def _cascade_abcd(blocks: list[np.ndarray]) -> np.ndarray:
    m = np.eye(2, dtype=np.complex128)
    for blk in blocks:
        m = m @ blk
    return m


def _solve_cascade_exact(blocks: list[tuple[str, str, np.ndarray, Any]]) -> dict[str, Any]:
    """Exact RMS power accounting over any cascade of elementary or composite 2-port blocks.

    Each item is `(tag, category, abcd_matrix, sub_power_fn_or_None)`.
    `category` in {"main", "resistor", "abs_nonR", "custom"}.
    If `sub_power_fn` is provided, it receives `(v_in, i_in, v_out, i_out)` and returns
    `dict(p_res, p_main, p_abs_non_r, p_lumped, p_tl)`.
    """
    m_tot = _cascade_abcd([b[2] for b in blocks])
    s11, s21, s12, s22 = _abcd_to_s2(m_tot, Z0_PORT)
    v_out = s21 * math.sqrt(Z0_PORT)
    i_out = v_out / Z0_PORT

    p_ref = abs(s11) ** 2
    p_trans = abs(s21) ** 2
    p_res = 0.0
    p_main = 0.0
    p_abs_non_r = 0.0
    p_lumped = 0.0
    p_tl = 0.0

    # Back-propagate exact (V, I) from Port 2 to Port 1
    states_after: list[tuple[complex, complex]] = [(0j, 0j)] * len(blocks)
    v_cur, i_cur = v_out, i_out
    for idx in range(len(blocks) - 1, -1, -1):
        states_after[idx] = (v_cur, i_cur)
        m_blk = blocks[idx][2]
        v_prev = m_blk[0, 0] * v_cur + m_blk[0, 1] * i_cur
        i_prev = m_blk[1, 0] * v_cur + m_blk[1, 1] * i_cur
        p_blk = float((v_prev * i_prev.conjugate() - v_cur * i_cur.conjugate()).real)
        tag, cat, _, sub_fn = blocks[idx]
        if sub_fn is not None:
            sub = sub_fn(v_prev, i_prev, v_cur, i_cur)
            p_res += sub.get("p_res", 0.0)
            p_main += sub.get("p_main", 0.0)
            p_abs_non_r += sub.get("p_abs_non_r", 0.0)
            p_lumped += sub.get("p_lumped", 0.0)
            p_tl += sub.get("p_tl", 0.0)
        elif cat == "main":
            p_main += p_blk
            p_tl += p_blk
        elif cat == "main_lumped":
            p_main += p_blk
            p_lumped += p_blk
        elif cat == "resistor":
            p_res += p_blk
        elif cat == "abs_nonR":
            p_abs_non_r += p_blk
            p_tl += p_blk
        elif cat == "abs_nonR_lumped":
            p_abs_non_r += p_blk
            p_lumped += p_blk
        v_cur, i_cur = v_prev, i_prev

    p_net_check = float((v_cur * i_cur.conjugate()).real)
    p_non_r = p_main + p_abs_non_r
    cons_err_pct = 100.0 * ((p_ref + p_trans + p_res + p_non_r) - 1.0)
    return {
        "s": (s11, s21, s12, s22),
        "p_ref_pct": 100.0 * p_ref,
        "p_trans_pct": 100.0 * p_trans,
        "p_resistors_pct": 100.0 * p_res,
        "p_main_path_loss_pct": 100.0 * p_main,
        "p_abs_non_resistor_loss_pct": 100.0 * p_abs_non_r,
        "p_non_resistor_total_pct": 100.0 * p_non_r,
        "p_lumped_q_and_parasitic_loss_pct": 100.0 * p_lumped,
        "p_microstrip_tl_loss_pct": 100.0 * p_tl,
        "conservation_err_pct": cons_err_pct,
        "p_net_diff_pct": 100.0 * (p_net_check - (1.0 - p_ref)),
    }


def _arm_cascade_solver(
    arm_sections: list[tuple[str, str, np.ndarray]],
    ra_ohm: float,
) -> tuple[complex, Callable[[complex, complex, complex, complex], dict[str, float]]]:
    """Compute input admittance Y_arm of an absorber arm ending in Ra, plus exact sub-power splitter."""
    m_arm = _cascade_abcd([sec[2] for sec in arm_sections])
    y_arm = (m_arm[1, 0] * ra_ohm + m_arm[1, 1]) / (m_arm[0, 0] * ra_ohm + m_arm[0, 1])
    inv_secs = [_inv_abcd(sec[2]) for sec in arm_sections]

    def _split(v_in: complex, i_in: complex, v_out: complex, i_out: complex) -> dict[str, float]:
        # Shunt node carries current i_shunt = i_in - i_out = y_arm * v_in (note v_in == v_out)
        v_cur = v_in
        i_cur = y_arm * v_in
        p_tl = 0.0
        p_lumped = 0.0
        for (_, kind, _), inv_m in zip(arm_sections, inv_secs):
            v_next = inv_m[0, 0] * v_cur + inv_m[0, 1] * i_cur
            i_next = inv_m[1, 0] * v_cur + inv_m[1, 1] * i_cur
            dp = float((v_cur * i_cur.conjugate() - v_next * i_next.conjugate()).real)
            if kind == "lumped":
                p_lumped += dp
            else:
                p_tl += dp
            v_cur, i_cur = v_next, i_next
        p_r = float((abs(v_cur) ** 2) / ra_ohm)
        return {
            "p_res": p_r,
            "p_main": 0.0,
            "p_abs_non_r": p_tl + p_lumped,
            "p_lumped": p_lumped,
            "p_tl": p_tl,
        }

    return y_arm, _split


def _shunt_y_exact(y_val: complex, category: str) -> tuple[np.ndarray, Callable[[complex, complex, complex, complex], dict[str, float]]]:
    m = _abcd_shunt_y(y_val)

    def _split(v_in: complex, i_in: complex, v_out: complex, i_out: complex) -> dict[str, float]:
        p = float((abs(v_in) ** 2) * y_val.real)
        if category == "main":
            return {"p_main": p, "p_tl": p}
        if category == "main_lumped":
            return {"p_main": p, "p_lumped": p}
        if category == "abs_nonR_lumped":
            return {"p_abs_non_r": p, "p_lumped": p}
        return {"p_abs_non_r": p, "p_tl": p}

    return m, _split


# ---------------------------------------------------------------------------
# Topology Evaluation Definitions (All share 5.0 mm w50=1.7 mm P1/P2 feeds)
# ---------------------------------------------------------------------------

def _feed_block(f_ghz: float, *, lossless: bool = False) -> tuple[str, str, np.ndarray, Any]:
    z50, _, g50 = ms_props(W50_MM, f_ghz, lossless=lossless)
    return ("feed_50", "main", _abcd_tline(z50, g50, FEED_MM), None)


def sim_b9_family_point(p: dict[str, float], f_ghz: float, *, lossless: bool = False) -> dict[str, Any]:
    """C0 / C0b: 2-pole shorted-stub diplexer ABSF with 5.0 mm feeds at P1/P2."""
    za1, _, ga1 = ms_props(p["wa1_mm"], f_ghz, lossless=lossless)
    zsh1, _, gsh1 = ms_props(p["wsh1_mm"], f_ghz, lossless=lossless)
    za2, _, ga2 = ms_props(p["wa2_mm"], f_ghz, lossless=lossless)
    zsh2, _, gsh2 = ms_props(p["wsh2_mm"], f_ghz, lossless=lossless)
    arm_secs = [
        ("la1", "tl", _abcd_tline(za1, ga1, p["la1_mm"])),
        ("sh1", "tl", _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))),
        ("la2", "tl", _abcd_tline(za2, ga2, p["la2_mm"])),
        ("sh2", "tl", _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))),
    ]
    y_abs, arm_fn = _arm_cascade_solver(arm_secs, p["ra_ohm"])

    z50, _, g50 = ms_props(W50_MM, f_ghz, lossless=lossless)
    zs, _, gs = ms_props(p["ws_mm"], f_ghz, lossless=lossless)
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    ys = _y_open_stub(zs, gs, p["ls_mm"])

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("abs_L", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("off_L", "main", _abcd_tline(z50, g50, p["l_off_mm"]), None),
        ("stub_L", "main", _abcd_shunt_y(ys), None),
        ("mid", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("stub_R", "main", _abcd_shunt_y(ys), None),
        ("off_R", "main", _abcd_tline(z50, g50, p["l_off_mm"]), None),
        ("abs_R", "custom", _abcd_shunt_y(y_abs), arm_fn),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def sim_d1_dual_tz_elliptic(p: dict[str, float], f_ghz: float, *, lossless: bool = False) -> dict[str, Any]:
    """D1: 2-pole shorted-stub diplexer + dual shunt open-stub TZs (~2.8 & ~4.2 GHz) after la1."""
    za1, _, ga1 = ms_props(p["wa1_mm"], f_ghz, lossless=lossless)
    zt1, _, gt1 = ms_props(p["wtz1_mm"], f_ghz, lossless=lossless)
    zt2, _, gt2 = ms_props(p["wtz2_mm"], f_ghz, lossless=lossless)
    zsh1, _, gsh1 = ms_props(p["wsh1_mm"], f_ghz, lossless=lossless)
    za2, _, ga2 = ms_props(p["wa2_mm"], f_ghz, lossless=lossless)
    zsh2, _, gsh2 = ms_props(p["wsh2_mm"], f_ghz, lossless=lossless)

    y_node1 = (
        _y_open_stub(zt1, gt1, p["ltz1_mm"])
        + _y_open_stub(zt2, gt2, p["ltz2_mm"])
        + _y_short_stub(zsh1, gsh1, p["lsh1_mm"])
    )
    arm_secs = [
        ("la1", "tl", _abcd_tline(za1, ga1, p["la1_mm"])),
        ("tz_sh1", "tl", _abcd_shunt_y(y_node1)),
        ("la2", "tl", _abcd_tline(za2, ga2, p["la2_mm"])),
        ("sh2", "tl", _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))),
    ]
    y_abs, arm_fn = _arm_cascade_solver(arm_secs, p["ra_ohm"])

    zoff, _, goff = ms_props(p["woff_mm"], f_ghz, lossless=lossless)
    zs, _, gs = ms_props(p["ws_mm"], f_ghz, lossless=lossless)
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    ys = _y_open_stub(zs, gs, p["ls_mm"])

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("abs_L", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("off_L", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("stub_L", "main", _abcd_shunt_y(ys), None),
        ("mid", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("stub_R", "main", _abcd_shunt_y(ys), None),
        ("off_R", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("abs_R", "custom", _abcd_shunt_y(y_abs), arm_fn),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def sim_d2_coupled_arm(p: dict[str, float], f_ghz: float, *, lossless: bool = False) -> dict[str, Any]:
    """D2: Edge-coupled bandpass section (s >= 0.2 mm) feeding shorted-stub + Ra absorber arm."""
    m_coup = _coupled_2port_open24_abcd(p["wc_mm"], p["sc_mm"], p["lc_mm"], f_ghz, lossless=lossless)
    zsh1, _, gsh1 = ms_props(p["wsh1_mm"], f_ghz, lossless=lossless)
    za2, _, ga2 = ms_props(p["wa2_mm"], f_ghz, lossless=lossless)
    zsh2, _, gsh2 = ms_props(p["wsh2_mm"], f_ghz, lossless=lossless)
    arm_secs = [
        ("coupled", "tl", m_coup),
        ("sh1", "tl", _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))),
        ("la2", "tl", _abcd_tline(za2, ga2, p["la2_mm"])),
        ("sh2", "tl", _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))),
    ]
    y_abs, arm_fn = _arm_cascade_solver(arm_secs, p["ra_ohm"])

    zoff, _, goff = ms_props(p["woff_mm"], f_ghz, lossless=lossless)
    zs, _, gs = ms_props(p["ws_mm"], f_ghz, lossless=lossless)
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    ys = _y_open_stub(zs, gs, p["ls_mm"])

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("abs_L", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("off_L", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("stub_L", "main", _abcd_shunt_y(ys), None),
        ("mid", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("stub_R", "main", _abcd_shunt_y(ys), None),
        ("off_R", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("abs_R", "custom", _abcd_shunt_y(y_abs), arm_fn),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def sim_d3_dual_path_interference(p: dict[str, float], f_ghz: float, *, lossless: bool = False) -> dict[str, Any]:
    """D3: Symmetrical transversal dual-path network (short main path A || resistive coupled BPF path B)."""
    # Path A: short wide microstrip through-line with central shunt open stub
    za, _, ga = ms_props(p["wa_mm"], f_ghz, lossless=lossless)
    zsa, _, gsa = ms_props(p["wsa_mm"], f_ghz, lossless=lossless)
    m_a_half = _abcd_tline(za, ga, 0.5 * p["la_mm"])
    m_a_stub = _abcd_shunt_y(_y_open_stub(zsa, gsa, p["lsa_mm"]))
    secs_a = [("a_L", m_a_half), ("a_stub", m_a_stub), ("a_R", m_a_half)]
    m_a = _cascade_abcd([x[1] for x in secs_a])

    # Path B: symmetric coupled-line BPF interference arm with two shunt Ra termination stubs
    m_cb = _coupled_2port_open24_abcd(p["wc_mm"], p["sc_mm"], p["lc_mm"], f_ghz, lossless=lossless)
    zb, _, gb = ms_props(p["wb_mm"], f_ghz, lossless=lossless)
    zshb, _, gshb = ms_props(p["wshb_mm"], f_ghz, lossless=lossless)
    # Shunt absorber stub in Path B: short stub + Ra in series or shunt Ra loaded line
    # Here each end of the inner Path-B line has shunt (1/Ra + Y_short_stub) across node-to-ground
    m_rb = _abcd_shunt_y((1.0 / p["ra_ohm"]) + _y_short_stub(zshb, gshb, p["lshb_mm"]))
    m_b_mid = _abcd_tline(zb, gb, p["lb_mm"])
    secs_b = [("b_cL", m_cb), ("b_rL", m_rb), ("b_mid", m_b_mid), ("b_rR", m_rb), ("b_cR", m_cb)]
    m_b = _cascade_abcd([x[1] for x in secs_b])

    y_a = _abcd_to_y2(m_a)
    y_b = _abcd_to_y2(m_b)
    m_core = _y2_to_abcd(y_a + y_b)

    def _dual_split(v_in: complex, i_in: complex, v_out: complex, i_out: complex) -> dict[str, float]:
        # Path A current at left port
        ia_in = y_a[0, 0] * v_in + y_a[0, 1] * v_out
        ia_out = -(y_a[1, 0] * v_in + y_a[1, 1] * v_out)
        p_a = float((v_in * ia_in.conjugate() - v_out * ia_out.conjugate()).real)

        # Path B trace for resistor vs microstrip loss
        ib_in = y_b[0, 0] * v_in + y_b[0, 1] * v_out
        vb, ib = v_in, ib_in
        p_r_b = 0.0
        p_tl_b = 0.0
        for name, m_sec in secs_b:
            inv_m = _inv_abcd(m_sec)
            vb_next = inv_m[0, 0] * vb + inv_m[0, 1] * ib
            ib_next = inv_m[1, 0] * vb + inv_m[1, 1] * ib
            dp = float((vb * ib.conjugate() - vb_next * ib_next.conjugate()).real)
            if name in ("b_rL", "b_rR"):
                pr = float((abs(vb) ** 2) / p["ra_ohm"])
                p_r_b += pr
                p_tl_b += (dp - pr)
            else:
                p_tl_b += dp
            vb, ib = vb_next, ib_next
        return {
            "p_res": p_r_b,
            "p_main": p_a,
            "p_abs_non_r": p_tl_b,
            "p_lumped": 0.0,
            "p_tl": p_a + p_tl_b,
        }

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("dual_core", "custom", m_core, _dual_split),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def sim_d4_3stub_highq_diplexer(p: dict[str, float], f_ghz: float, *, lossless: bool = False) -> dict[str, Any]:
    """D4: Outer-edge port-matching transformers + 2-pole absorber arms + 3-stub high-Q main BSF."""
    za1, _, ga1 = ms_props(p["wa1_mm"], f_ghz, lossless=lossless)
    zsh1, _, gsh1 = ms_props(p["wsh1_mm"], f_ghz, lossless=lossless)
    za2, _, ga2 = ms_props(p["wa2_mm"], f_ghz, lossless=lossless)
    zsh2, _, gsh2 = ms_props(p["wsh2_mm"], f_ghz, lossless=lossless)
    arm_secs = [
        ("la1", "tl", _abcd_tline(za1, ga1, p["la1_mm"])),
        ("sh1", "tl", _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))),
        ("la2", "tl", _abcd_tline(za2, ga2, p["la2_mm"])),
        ("sh2", "tl", _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))),
    ]
    y_abs, arm_fn = _arm_cascade_solver(arm_secs, p["ra_ohm"])

    zpm, _, gpm = ms_props(p["wpm_mm"], f_ghz, lossless=lossless)
    zoff, _, goff = ms_props(p["woff_mm"], f_ghz, lossless=lossless)
    z1, _, g1 = ms_props(p["ws1_mm"], f_ghz, lossless=lossless)
    z2, _, g2 = ms_props(p["ws2_mm"], f_ghz, lossless=lossless)
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    y1 = _y_open_stub(z1, g1, p["ls1_mm"])
    y2 = _y_open_stub(z2, g2, p["ls2_mm"])

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("pm_L", "main", _abcd_tline(zpm, gpm, p["lpm_mm"]), None),
        ("abs_L", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("off_L", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("stub1_L", "main", _abcd_shunt_y(y1), None),
        ("mid_L", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("stub2_C", "main", _abcd_shunt_y(y2), None),
        ("mid_R", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("stub1_R", "main", _abcd_shunt_y(y1), None),
        ("off_R", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("abs_R", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("pm_R", "main", _abcd_tline(zpm, gpm, p["lpm_mm"]), None),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def _safe_inv(z: complex) -> complex:
    return (1.0 / z) if abs(z) >= 1e-13 else complex(0.0, 1e13)


def sim_s1_semilumped_diplexer(
    p: dict[str, float],
    f_ghz: float,
    *,
    qspec: QSpec = Q_TIERS["nominal"],
    lossless: bool = False,
) -> dict[str, Any]:
    """S1: Semi-lumped 3-trap series-LC main BSF + compact 2-pole series/parallel-LC absorber arms (2 resistors)."""
    # Absorber arm: short SMT launch pad line -> series (Ls1+Cs1) -> shunt parallel-LC tank (+pad+via) -> Ra + via
    z_launch, _, g_launch = ms_props(0.8, f_ghz, lossless=lossless)
    z_ser = z_inductor(p["ls_arm_nh"], f_ghz, qspec) + z_capacitor(p["cs_arm_pf"], f_ghz, qspec)
    y_tank = (
        _safe_inv(z_inductor(p["lp_arm_nh"], f_ghz, qspec))
        + _safe_inv(z_capacitor(p["cp_arm_pf"], f_ghz, qspec))
        + y_pad(f_ghz, qspec, 2.0)
    )
    z_tank = _safe_inv(y_tank) + z_via(f_ghz, qspec)
    z_gnd_ret = z_via(f_ghz, qspec)
    ra = p["ra_ohm"]

    arm_secs = [
        ("launch", "tl", _abcd_tline(z_launch, g_launch, 0.6)),
        ("pad_in", "lumped", _abcd_shunt_y(y_pad(f_ghz, qspec, 1.0))),
        ("ser_lc", "lumped", _abcd_series_z(z_ser)),
        ("tank", "lumped", _abcd_shunt_y(_safe_inv(z_tank))),
        ("pad_r", "tl", _abcd_tline(z_launch, g_launch, 0.6)),
        ("via_r", "lumped", _abcd_series_z(z_gnd_ret)),
    ]
    y_abs, arm_fn = _arm_cascade_solver(arm_secs, ra)

    # Main BSF: 3 shunt series-LC traps separated by l_mid wide microstrip, flanked by l_off
    zoff, _, goff = ms_props(p["woff_mm"], f_ghz, lossless=lossless)
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    y_trap1 = _safe_inv(z_inductor(p["lm1_nh"], f_ghz, qspec) + z_capacitor(p["cm1_pf"], f_ghz, qspec) + z_via(f_ghz, qspec)) + y_pad(f_ghz, qspec, 2.0)
    y_trap2 = _safe_inv(z_inductor(p["lm2_nh"], f_ghz, qspec) + z_capacitor(p["cm2_pf"], f_ghz, qspec) + z_via(f_ghz, qspec)) + y_pad(f_ghz, qspec, 2.0)

    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        ("abs_L", "custom", _abcd_shunt_y(y_abs), arm_fn),
        ("off_L", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("trap1_L", "main_lumped", _abcd_shunt_y(y_trap1), None),
        ("mid_L", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("trap2_C", "main_lumped", _abcd_shunt_y(y_trap2), None),
        ("mid_R", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        ("trap1_R", "main_lumped", _abcd_shunt_y(y_trap1), None),
        ("off_R", "main", _abcd_tline(zoff, goff, p["l_off_mm"]), None),
        ("abs_R", "custom", _abcd_shunt_y(y_abs), arm_fn),
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


def _bridged_t_zpz_cell_block(
    tag: str,
    lb1_nh: float,
    cb1_pf: float,
    lb2_nh: float,
    cb2_pf: float,
    la1_nh: float,
    ca1_pf: float,
    la2_nh: float,
    ca2_pf: float,
    ra_ohm: float,
    f_ghz: float,
    qspec: QSpec,
) -> tuple[str, str, np.ndarray, Any]:
    """Single 3rd-order Z-P-Z Constant-R-type Bridged-T cell with exact finite-Q & parasitic nodal accounting."""
    z_b1 = z_inductor(lb1_nh, f_ghz, qspec) + z_capacitor(cb1_pf, f_ghz, qspec)
    z_b2 = z_inductor(lb2_nh, f_ghz, qspec) + z_capacitor(cb2_pf, f_ghz, qspec)
    y_b = _safe_inv(z_b1) + _safe_inv(z_b2) + y_pad(f_ghz, qspec, 2.0)

    y_a1 = _safe_inv(z_inductor(la1_nh, f_ghz, qspec)) + _safe_inv(z_capacitor(ca1_pf, f_ghz, qspec)) + y_pad(f_ghz, qspec, 2.0)
    y_a2 = _safe_inv(z_inductor(la2_nh, f_ghz, qspec)) + _safe_inv(z_capacitor(ca2_pf, f_ghz, qspec)) + y_pad(f_ghz, qspec, 2.0)
    z_a = _safe_inv(y_a1) + _safe_inv(y_a2) + z_via(f_ghz, qspec)
    y_a = _safe_inv(z_a) + y_pad(f_ghz, qspec, 1.0)

    y_p_end = y_pad(f_ghz, qspec, 1.0)
    ra = ra_ohm
    g = 1.0 / ra
    denom_m = 2.0 * g + y_a
    y11 = y_b + y_p_end + g - (g * g) / denom_m
    y12 = -y_b - (g * g) / denom_m
    m_cell = _y2_to_abcd(np.array([[y11, y12], [y12, y11]], dtype=np.complex128))

    def _bt_split(v_in: complex, i_in: complex, v_out: complex, i_out: complex) -> dict[str, float]:
        v_m = (g * (v_in + v_out)) / denom_m
        p_r = float(((abs(v_in - v_m) ** 2) + (abs(v_out - v_m) ** 2)) / ra)
        p_bridge = float((abs(v_in - v_out) ** 2) * y_b.real + (abs(v_in) ** 2 + abs(v_out) ** 2) * y_p_end.real)
        p_shunt_a = float((abs(v_m) ** 2) * y_a.real)
        return {
            "p_res": p_r,
            "p_main": p_bridge,
            "p_abs_non_r": p_shunt_a,
            "p_lumped": p_bridge + p_shunt_a,
            "p_tl": 0.0,
        }

    return (tag, "custom", m_cell, _bt_split)


def sim_s2_bridged_t_1cell(
    p: dict[str, float],
    f_ghz: float,
    *,
    qspec: QSpec = Q_TIERS["nominal"],
    lossless: bool = False,
) -> dict[str, Any]:
    """S2: 1-cell Z-P-Z Bridged-T ABSF (2 resistors) with 5.0 mm feeds."""
    # Optional short SMT pad launch microstrip inside cell edges (0.6 mm each side of bridge) unless ideal_test
    launch = [] if qspec.ideal_zero_parasitic else [("smt_in", "main", _abcd_tline(*ms_props(W50_MM, f_ghz, lossless=lossless)[::2], 0.6), None)]
    launch_out = [] if qspec.ideal_zero_parasitic else [("smt_out", "main", _abcd_tline(*ms_props(W50_MM, f_ghz, lossless=lossless)[::2], 0.6), None)]
    bt = _bridged_t_zpz_cell_block(
        "bt1",
        p["lb1_nh"], p["cb1_pf"], p["lb2_nh"], p["cb2_pf"],
        p["la1_nh"], p["ca1_pf"], p["la2_nh"], p["ca2_pf"],
        p["ra_ohm"], f_ghz, qspec,
    )
    blocks = [_feed_block(f_ghz, lossless=lossless), *launch, bt, *launch_out, _feed_block(f_ghz, lossless=lossless)]
    return _solve_cascade_exact(blocks)


def sim_s3_bridged_t_2cell(
    p: dict[str, float],
    f_ghz: float,
    *,
    qspec: QSpec = Q_TIERS["nominal"],
    lossless: bool = False,
) -> dict[str, Any]:
    """S3: 2-cell staggered Z-P-Z Bridged-T cascade (4 resistors total) + short 50-ohm interconnect + 5.0 mm feeds."""
    zm, _, gm = ms_props(p["wm_mm"], f_ghz, lossless=lossless)
    bt1 = _bridged_t_zpz_cell_block(
        "bt1",
        p["c1_lb1_nh"], p["c1_cb1_pf"], p["c1_lb2_nh"], p["c1_cb2_pf"],
        p["c1_la1_nh"], p["c1_ca1_pf"], p["c1_la2_nh"], p["c1_ca2_pf"],
        p["ra1_ohm"], f_ghz, qspec,
    )
    bt2 = _bridged_t_zpz_cell_block(
        "bt2",
        p["c2_lb1_nh"], p["c2_cb1_pf"], p["c2_lb2_nh"], p["c2_cb2_pf"],
        p["c2_la1_nh"], p["c2_ca1_pf"], p["c2_la2_nh"], p["c2_ca2_pf"],
        p["ra2_ohm"], f_ghz, qspec,
    )
    blocks = [
        _feed_block(f_ghz, lossless=lossless),
        bt1,
        ("mid", "main", _abcd_tline(zm, gm, p["l_mid_mm"]), None),
        bt2,
        _feed_block(f_ghz, lossless=lossless),
    ]
    return _solve_cascade_exact(blocks)


# ---------------------------------------------------------------------------
# Unified Evaluation, DFM / SRF Check, Optimization, and Reporting Helpers
# ---------------------------------------------------------------------------

def _var_meta(params: dict[str, float], *, min_trace_mm: float = 0.2) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for k in params:
        if k.endswith("_ohm"):
            unit = "ohm"
        elif k.endswith("_nh"):
            unit = "nh"
        elif k.endswith("_pf"):
            unit = "pf"
        else:
            unit = "mm"
        role = "locked" if k == "w50_mm" else "independent"
        meta[k] = {"var": f"p_{k}", "unit": unit, "role": role}
    return meta


def _lumped_list_for_gate(p: dict[str, float], qspec: QSpec) -> list[dict[str, Any]] | None:
    els = []
    for k, v in p.items():
        if k.endswith("_nh"):
            els.append({"name": k, "kind": "L", "value": float(v), "q_factor": qspec.q_l_3p5, "parasitic_pf": qspec.c_pad_pf, "tol_pct": 0.02})
        elif k.endswith("_pf"):
            els.append({"name": k, "kind": "C", "value": float(v), "q_factor": qspec.q_c_3p5, "parasitic_pf": qspec.c_pad_pf, "tol_pct": 0.02})
    return els or None


def _srf_summary(p: dict[str, float], qspec: QSpec) -> dict[str, Any]:
    srf_items: dict[str, float] = {}
    violations: list[str] = []
    for k, v in p.items():
        if k.endswith("_nh"):
            fs = _l_srf_ghz(v)
            srf_items[k] = round(fs, 2)
            if fs < 7.0:
                violations.append(f"{k}_srf={fs:.2f}GHz<7.0")
        elif k.endswith("_pf"):
            fs = _c_srf_ghz(v, qspec)
            srf_items[k] = round(fs, 2)
            if fs < 7.0:
                violations.append(f"{k}_srf={fs:.2f}GHz<7.0")
    return {"srf_ghz_by_part": srf_items, "min_srf_ghz": min(srf_items.values()) if srf_items else None, "srf_ok_ge_7ghz": not violations, "violations": violations}


def evaluate_topology(
    sim_pt_fn: Callable[[dict[str, float], float], dict[str, Any]],
    p: dict[str, float],
    *,
    resistor_count: int,
    qspec: QSpec | None = None,
    min_gap_mm: float | None = None,
    freq_scale: float = 1.0,
) -> dict[str, Any]:
    rows = [sim_pt_fn(p, float(f) * freq_scale) for f in FREQS_301]
    s11_arr = np.array([r["s"][0] for r in rows], dtype=np.complex128)
    s21_arr = np.array([r["s"][1] for r in rows], dtype=np.complex128)
    s12_arr = np.array([r["s"][2] for r in rows], dtype=np.complex128)
    s22_arr = np.array([r["s"][3] for r in rows], dtype=np.complex128)

    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_arr), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_arr), 1e-15))
    s22_db = 20.0 * np.log10(np.maximum(np.abs(s22_arr), 1e-15))
    a1_pct = 100.0 * np.maximum(0.0, 1.0 - np.abs(s11_arr) ** 2 - np.abs(s21_arr) ** 2)
    a2_pct = 100.0 * np.maximum(0.0, 1.0 - np.abs(s22_arr) ** 2 - np.abs(s12_arr) ** 2)

    max_cons_err = max(abs(r["conservation_err_pct"]) for r in rows)
    max_sv = max(
        float(np.linalg.svd(np.array([[s11_arr[i], s12_arr[i]], [s21_arr[i], s22_arr[i]]]), compute_uv=False)[0])
        for i in range(len(FREQS_301))
    )
    max_reciprocity_err = float(np.max(np.abs(s21_arr - s12_arr)))

    sb_s21 = float(np.max(s21_db[SB_MASK_301]))
    sb_s11 = float(np.max(s11_db[SB_MASK_301]))
    sb_s22 = float(np.max(s22_db[SB_MASK_301]))
    sb_a1 = float(np.min(a1_pct[SB_MASK_301]))
    sb_a2 = float(np.min(a2_pct[SB_MASK_301]))

    i_pb_low = int(np.argmin(s21_db[PB_LOW_MASK_301]))
    pb_low_il = float(-s21_db[PB_LOW_MASK_301][i_pb_low])
    pb_low_f = float(FREQS_301[PB_LOW_MASK_301][i_pb_low])
    pb_low_max_s11 = float(np.max(s11_db[PB_LOW_MASK_301]))

    i_pb_high = int(np.argmin(s21_db[PB_HIGH_MASK_301]))
    pb_high_il = float(-s21_db[PB_HIGH_MASK_301][i_pb_high])
    pb_high_f = float(FREQS_301[PB_HIGH_MASK_301][i_pb_high])
    pb_high_max_s11 = float(np.max(s11_db[PB_HIGH_MASK_301]))

    pb_max_il = max(pb_low_il, pb_high_il)

    key_pts: dict[str, Any] = {}
    for ft in KEY_FREQS:
        idx = int(np.argmin(np.abs(FREQS_301 - ft)))
        r = rows[idx]
        s11, s21 = r["s"][0], r["s"][1]
        il = -float(s21_db[idx])
        ml1 = -10.0 * math.log10(max(1.0 - abs(s11) ** 2, 1e-12))
        dl1 = il - ml1
        key_pts[f"{ft:.1f}G"] = {
            "s11_db": round(float(s11_db[idx]), 3),
            "s22_db": round(float(s22_db[idx]), 3),
            "s21_db": round(float(s21_db[idx]), 3),
            "il_db": round(il, 3),
            "ml1_db": round(ml1, 3),
            "dl1_db": round(dl1, 3),
            "p_ref_pct": round(r["p_ref_pct"], 3),
            "p_trans_pct": round(r["p_trans_pct"], 3),
            "p_resistors_pct": round(r["p_resistors_pct"], 3),
            "p_main_path_loss_pct": round(r["p_main_path_loss_pct"], 3),
            "p_abs_non_resistor_loss_pct": round(r["p_abs_non_resistor_loss_pct"], 3),
            "p_non_resistor_total_pct": round(r["p_non_resistor_total_pct"], 3),
            "p_lumped_q_and_parasitic_loss_pct": round(r["p_lumped_q_and_parasitic_loss_pct"], 3),
            "p_microstrip_tl_loss_pct": round(r["p_microstrip_tl_loss_pct"], 3),
            "conservation_err_pct": round(r["conservation_err_pct"], 9),
        }

    gate = l4_realizability_gate(
        p,
        var_meta=_var_meta(p),
        grid_mm=0.1,
        min_trace_mm=0.2,
        min_gap_mm=0.2,
        lumped_elements=_lumped_list_for_gate(p, qspec) if qspec else None,
        f0_ghz=3.5,
    )
    if min_gap_mm is not None and min_gap_mm < 0.2 - 1e-9:
        gate["dfm_passed"] = False
        gate["realizable"] = False

    all_pass = bool(
        sb_s21 <= -20.0
        and sb_s11 <= -15.0
        and sb_s22 <= -15.0
        and sb_a1 >= 95.0
        and sb_a2 >= 95.0
        and pb_max_il <= 0.5
    )
    viol = (
        max(0.0, sb_s21 + 20.0) / 10.0
        + max(0.0, max(sb_s11, sb_s22) + 15.0) / 5.0
        + max(0.0, 95.0 - min(sb_a1, sb_a2)) / 15.0
        + max(0.0, pb_max_il - 0.5) / 0.5
    )
    res: dict[str, Any] = {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": "候选，电路级预测，未经 HFSS 验证",
        "resistor_count": resistor_count,
        "port_ref_plane": f"{FEED_MM:.1f} mm w50={W50_MM:.1f} mm feeds at P1 & P2",
        "freq_grid": "2.0-5.0 GHz, 301 pts (0.01 GHz step)",
        "max_conservation_err_pct": float(f"{max_cons_err:.3e}"),
        "passive_max_sv": round(max_sv, 6),
        "max_reciprocity_err": float(f"{max_reciprocity_err:.3e}"),
        "stopband_3p3_3p7": {
            "max_s21_db": round(sb_s21, 3),
            "max_s11_db": round(sb_s11, 3),
            "max_s22_db": round(sb_s22, 3),
            "s11_margin_vs_neg15_db": round(-15.0 - sb_s11, 3),
            "s22_margin_vs_neg15_db": round(-15.0 - sb_s22, 3),
            "min_a1_pct": round(sb_a1, 2),
            "min_a2_pct": round(sb_a2, 2),
        },
        "passband_lower_2p0_2p8": {
            "max_il_db": round(pb_low_il, 3),
            "max_il_freq_ghz": round(pb_low_f, 3),
            "max_s11_db": round(pb_low_max_s11, 3),
        },
        "passband_upper_4p2_5p0": {
            "max_il_db": round(pb_high_il, 3),
            "max_il_freq_ghz": round(pb_high_f, 3),
            "max_s11_db": round(pb_high_max_s11, 3),
        },
        "passband_max_il_db": round(pb_max_il, 3),
        "key_points": key_pts,
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": all_pass,
        "l4_dfm": {
            "classification": gate.get("classification"),
            "realizable": bool(gate.get("realizable", False)),
            "dfm_passed": bool(gate.get("dfm_passed", False)),
            "grid_passed": bool(gate.get("grid_passed", False)),
            "mc_pass_rate": gate.get("mc_pass_rate"),
            "dfm_violations": gate.get("dfm_violations", []),
            "grid_violations": gate.get("grid_violations", []),
        },
    }
    if qspec is not None:
        res["q_tier"] = qspec.name
        res["srf_check"] = _srf_summary(p, qspec)
    return res


def _snap_param_dict(p: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in p.items():
        if k.endswith("_ohm"):
            out[k] = _snap(v, 1.0)
        elif k.endswith("_nh"):
            out[k] = _snap(v, 0.1)
        elif k.endswith("_pf"):
            out[k] = _snap(v, 0.05)
        else:
            out[k] = _snap(v, 0.1)
    return out


def optimize_topology(
    name: str,
    sim_pt_fn: Callable[[dict[str, float], float], dict[str, Any]],
    base: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    *,
    seeds: list[dict[str, float]] | None = None,
    de_maxiter: int = 55,
    de_popsize: int = 7,
    powell_maxfev: int = 2000,
    min_srf_ghz: float = 7.0,
) -> dict[str, float]:
    t0 = time.perf_counter()
    keys = list(bounds.keys())
    bnds = [bounds[k] for k in keys]
    lo = np.array([b[0] for b in bnds], dtype=float)
    hi = np.array([b[1] for b in bnds], dtype=float)

    def _obj(x: np.ndarray) -> float:
        xc = np.clip(x, lo, hi)
        p = dict(base)
        for k, v in zip(keys, xc):
            p[k] = float(v)
        # Mild SRF enforcement for lumped components
        srf_pen = 0.0
        for k in keys:
            if k.endswith("_nh"):
                fs = _l_srf_ghz(p[k])
                if fs < min_srf_ghz:
                    srf_pen += 50.0 * (min_srf_ghz - fs) ** 2
        rows = [sim_pt_fn(p, float(f)) for f in OPT_FREQS]
        s11 = np.array([20.0 * math.log10(max(abs(r["s"][0]), 1e-15)) for r in rows])
        s21 = np.array([20.0 * math.log10(max(abs(r["s"][1]), 1e-15)) for r in rows])
        s22 = np.array([20.0 * math.log10(max(abs(r["s"][3]), 1e-15)) for r in rows])
        a1 = np.array([100.0 * max(0.0, 1.0 - abs(r["s"][0]) ** 2 - abs(r["s"][1]) ** 2) for r in rows])
        a2 = np.array([100.0 * max(0.0, 1.0 - abs(r["s"][3]) ** 2 - abs(r["s"][2]) ** 2) for r in rows])

        sb_s21 = float(np.max(s21[OPT_SB_MASK]))
        sb_refl = max(float(np.max(s11[OPT_SB_MASK])), float(np.max(s22[OPT_SB_MASK])))
        sb_abs = min(float(np.min(a1[OPT_SB_MASK])), float(np.min(a2[OPT_SB_MASK])))
        pb_il = float(-np.min(s21[OPT_PB_MASK]))
        pb_mean = float(np.mean(-s21[OPT_PB_MASK]))

        r_edge = sum(rows[i]["p_resistors_pct"] for i in OPT_EDGE_IDXS)
        m_edge = sum(rows[i]["p_main_path_loss_pct"] for i in OPT_EDGE_IDXS)

        return (
            srf_pen
            + 20.0 * max(0.0, pb_il - 0.45) ** 2
            + 6.0 * max(0.0, pb_il - 0.42)
            + 12.0 * max(0.0, sb_refl + 16.5) ** 2
            + 4.0 * max(0.0, sb_refl + 16.0)
            + 6.0 * max(0.0, sb_s21 + 22.0) ** 2
            + 2.5 * max(0.0, 96.0 - sb_abs) ** 2
            + 0.35 * pb_mean
            + 0.03 * r_edge
            + 0.04 * m_edge
        )

    de_res = differential_evolution(
        _obj,
        bounds=bnds,
        seed=42,
        maxiter=de_maxiter,
        popsize=de_popsize,
        tol=1e-3,
        mutation=(0.5, 1.0),
        recombination=0.75,
        polish=False,
    )

    candidate_xs: list[np.ndarray] = [np.clip(de_res.x, lo, hi)]
    for sd in (seeds or []):
        candidate_xs.append(np.clip(np.array([sd[k] for k in keys], dtype=float), lo, hi))

    best_snapped = dict(base)
    best_val = 1e18
    for x0 in candidate_xs:
        res_p = minimize(_obj, x0, method="Powell", options={"maxfev": powell_maxfev, "ftol": 1e-4, "xtol": 1e-3})
        xc = np.clip(res_p.x, lo, hi)
        cand = dict(base)
        for k, v in zip(keys, xc):
            cand[k] = float(v)
        snapped = _snap_param_dict(cand)
        for k in keys:
            snapped[k] = min(max(snapped[k], bounds[k][0]), bounds[k][1])
        snapped = _snap_param_dict(snapped)
        val = _obj(np.array([snapped[k] for k in keys], dtype=float))
        if val < best_val:
            best_val = val
            best_snapped = snapped

    dt = time.perf_counter() - t0
    print(f"[OPT {name}] obj={best_val:.4f} elapsed={dt:.1f}s", flush=True)
    return best_snapped


def _delta_vs_ref(cand_ev: dict[str, Any], ref_ev: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    shifts_to_main = False
    for fkey in ("2.8G", "4.2G"):
        ce = cand_ev["key_points"][fkey]
        re = ref_ev["key_points"][fkey]
        d_res = round(ce["p_resistors_pct"] - re["p_resistors_pct"], 3)
        d_main = round(ce["p_main_path_loss_pct"] - re["p_main_path_loss_pct"], 3)
        d_nonr = round(ce["p_non_resistor_total_pct"] - re["p_non_resistor_total_pct"], 3)
        d_il = round(ce["il_db"] - re["il_db"], 3)
        if d_main > 0.2:
            shifts_to_main = True
        out[fkey] = {
            "delta_il_db": d_il,
            "delta_p_resistors_pct": d_res,
            "delta_p_main_path_loss_pct": d_main,
            "delta_p_non_resistor_total_pct": d_nonr,
        }
    out["no_loss_shift_to_main_path"] = not shifts_to_main
    return out


# ---------------------------------------------------------------------------
# Built-in Self-Tests (--self-test)
# ---------------------------------------------------------------------------

def run_self_tests() -> int:
    print("=== Running r3_route1_topology_screen self-tests ===", flush=True)
    # 1. Analytical Constant-R Bridged-T Identity (lossless, zero parasitics, Ra=50, Za*Zb=50^2)
    z0 = 50.0
    l1, c1 = 5.0, 0.72
    l2, c2 = 4.0, 0.34
    p_ideal_bt = {
        "lb1_nh": l1, "cb1_pf": c1,
        "lb2_nh": l2, "cb2_pf": c2,
        "la1_nh": (z0 ** 2) * c1 * 1e-3, "ca1_pf": l1 * 1e3 / (z0 ** 2),
        "la2_nh": (z0 ** 2) * c2 * 1e-3, "ca2_pf": l2 * 1e3 / (z0 ** 2),
        "ra_ohm": z0,
    }
    def _eval_pure_bt(freq_ghz: float) -> dict[str, Any]:
        bt = _bridged_t_zpz_cell_block(
            "bt_ideal",
            p_ideal_bt["lb1_nh"], p_ideal_bt["cb1_pf"], p_ideal_bt["lb2_nh"], p_ideal_bt["cb2_pf"],
            p_ideal_bt["la1_nh"], p_ideal_bt["ca1_pf"], p_ideal_bt["la2_nh"], p_ideal_bt["ca2_pf"],
            p_ideal_bt["ra_ohm"], freq_ghz, Q_TIERS["ideal_test"],
        )
        return _solve_cascade_exact([bt])

    max_s11_bt = 0.0
    max_cons_bt = 0.0
    for f in FREQS_301:
        r = _eval_pure_bt(float(f))
        max_s11_bt = max(max_s11_bt, abs(r["s"][0]))
        max_cons_bt = max(max_cons_bt, abs(r["conservation_err_pct"]))
    fz1 = 1.0 / (2.0 * math.pi * math.sqrt(l1 * 1e-9 * c1 * 1e-12)) / 1e9
    fz2 = 1.0 / (2.0 * math.pi * math.sqrt(l2 * 1e-9 * c2 * 1e-12)) / 1e9
    # Pole frequency of Z_b between fz1 and fz2: L2*(w^2 - w2^2) + L1*(w^2 - w1^2) = 0 => w_p^2 = (L1*w1^2 + L2*w2^2)/(L1+L2)
    w1, w2 = 2.0 * math.pi * fz1, 2.0 * math.pi * fz2
    wp = math.sqrt((l1 * w1 ** 2 + l2 * w2 ** 2) / (l1 + l2))
    fp = wp / (2.0 * math.pi)
    rz1 = _eval_pure_bt(fz1)
    rz2 = _eval_pure_bt(fz2)
    rp = _eval_pure_bt(fp)
    assert max_s11_bt < 1e-10, f"Constant-R |S11| failed: {max_s11_bt}"
    assert max_cons_bt < 1e-10, f"Constant-R conservation failed: {max_cons_bt}"
    assert rz1["p_resistors_pct"] < 1e-8 and rz2["p_resistors_pct"] < 1e-8, f"Passband zero R leakage: {rz1['p_resistors_pct']}, {rz2['p_resistors_pct']}"
    s21_fp_db = 20.0 * math.log10(max(abs(rp["s"][1]), 1e-15))
    assert s21_fp_db < -100.0, f"Bridged-T pole isolation failed: {s21_fp_db}"
    print(f"[PASS] Constant-R Bridged-T identity: max|S11|={max_s11_bt:.2e}, S21(fp={fp:.3f}G)={s21_fp_db:.1f}dB, P_R(fz)={rz1['p_resistors_pct']:.2e}%/{rz2['p_resistors_pct']:.2e}%")

    # 2. Power conservation, passivity, reciprocity, symmetry across all 9 topology evaluators
    probe_cases: list[tuple[str, Callable[[dict[str, float], float], dict[str, Any]], dict[str, float]]] = [
        ("C0_b9", sim_b9_family_point, B9_PARAMS),
        ("D1_dual_tz", sim_d1_dual_tz_elliptic, {
            "w50_mm": 1.7, "woff_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.0, "wm_mm": 2.0, "l_mid_mm": 13.2,
            "l_off_mm": 13.6, "wa1_mm": 0.6, "la1_mm": 12.6, "wtz1_mm": 0.4, "ltz1_mm": 15.8,
            "wtz2_mm": 0.4, "ltz2_mm": 10.4, "wsh1_mm": 3.5, "lsh1_mm": 12.4,
            "wa2_mm": 0.3, "la2_mm": 13.8, "wsh2_mm": 4.0, "lsh2_mm": 12.4, "ra_ohm": 70.0,
        }),
        ("D2_coupled", sim_d2_coupled_arm, {
            "w50_mm": 1.7, "woff_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.2, "wm_mm": 2.0, "l_mid_mm": 13.2,
            "l_off_mm": 13.2, "wc_mm": 0.5, "sc_mm": 0.2, "lc_mm": 12.5,
            "wsh1_mm": 3.5, "lsh1_mm": 12.4, "wa2_mm": 0.4, "la2_mm": 13.0, "wsh2_mm": 4.0, "lsh2_mm": 12.4, "ra_ohm": 75.0,
        }),
        ("D3_dual_path", sim_d3_dual_path_interference, {
            "w50_mm": 1.7, "wa_mm": 2.0, "la_mm": 20.0, "wsa_mm": 0.4, "lsa_mm": 13.0,
            "wc_mm": 0.5, "sc_mm": 0.2, "lc_mm": 12.5, "wb_mm": 0.6, "lb_mm": 22.0,
            "wshb_mm": 2.5, "lshb_mm": 12.4, "ra_ohm": 70.0,
        }),
        ("D4_3stub", sim_d4_3stub_highq_diplexer, {
            "w50_mm": 1.7, "wpm_mm": 1.8, "lpm_mm": 4.0, "woff_mm": 1.8, "l_off_mm": 12.5,
            "ws1_mm": 0.3, "ls1_mm": 13.2, "ws2_mm": 0.7, "ls2_mm": 12.9, "wm_mm": 2.4, "l_mid_mm": 12.8,
            "wa1_mm": 0.5, "la1_mm": 12.4, "wsh1_mm": 4.5, "lsh1_mm": 12.3,
            "wa2_mm": 0.3, "la2_mm": 13.6, "wsh2_mm": 5.0, "lsh2_mm": 12.2, "ra_ohm": 95.0,
        }),
        ("S1_semi", lambda p, f: sim_s1_semilumped_diplexer(p, f, qspec=Q_TIERS["nominal"]), {
            "w50_mm": 1.7, "woff_mm": 2.0, "l_off_mm": 10.0, "wm_mm": 2.2, "l_mid_mm": 12.0,
            "lm1_nh": 5.0, "cm1_pf": 0.4, "lm2_nh": 4.0, "cm2_pf": 0.5,
            "ls_arm_nh": 7.0, "cs_arm_pf": 0.3, "lp_arm_nh": 1.5, "cp_arm_pf": 1.4, "ra_ohm": 65.0,
        }),
        ("S2_bt1", lambda p, f: sim_s2_bridged_t_1cell(p, f, qspec=Q_TIERS["nominal"]), {
            "lb1_nh": 5.0, "cb1_pf": 0.7, "lb2_nh": 4.0, "cb2_pf": 0.35,
            "la1_nh": 1.8, "ca1_pf": 2.0, "la2_nh": 0.9, "ca2_pf": 1.6, "ra_ohm": 52.0,
        }),
        ("S3_bt2_sym", lambda p, f: sim_s3_bridged_t_2cell(p, f, qspec=Q_TIERS["nominal"]), {
            "c1_lb1_nh": 5.0, "c1_cb1_pf": 0.7, "c1_lb2_nh": 4.0, "c1_cb2_pf": 0.35,
            "c1_la1_nh": 1.8, "c1_ca1_pf": 2.0, "c1_la2_nh": 0.9, "c1_ca2_pf": 1.6, "ra1_ohm": 50.0,
            "wm_mm": 1.7, "l_mid_mm": 6.0,
            "c2_lb1_nh": 5.0, "c2_cb1_pf": 0.7, "c2_lb2_nh": 4.0, "c2_cb2_pf": 0.35,
            "c2_la1_nh": 1.8, "c2_ca1_pf": 2.0, "c2_la2_nh": 0.9, "c2_ca2_pf": 1.6, "ra2_ohm": 50.0,
        }),
        ("S3_bt2_stag", lambda p, f: sim_s3_bridged_t_2cell(p, f, qspec=Q_TIERS["nominal"]), {
            "c1_lb1_nh": 5.0, "c1_cb1_pf": 0.7, "c1_lb2_nh": 4.0, "c1_cb2_pf": 0.35,
            "c1_la1_nh": 1.8, "c1_ca1_pf": 2.0, "c1_la2_nh": 0.9, "c1_ca2_pf": 1.6, "ra1_ohm": 50.0,
            "wm_mm": 1.7, "l_mid_mm": 6.0,
            "c2_lb1_nh": 4.8, "c2_cb1_pf": 0.65, "c2_lb2_nh": 4.2, "c2_cb2_pf": 0.35,
            "c2_la1_nh": 1.7, "c2_ca1_pf": 1.9, "c2_la2_nh": 0.9, "c2_ca2_pf": 1.7, "ra2_ohm": 50.0,
        }),
    ]
    for label, fn, prm in probe_cases:
        max_c, max_sv, max_rec, max_sym = 0.0, 0.0, 0.0, 0.0
        for f in (2.0, 2.8, 3.5, 4.2, 5.0):
            r = fn(prm, f)
            s11, s21, s12, s22 = r["s"]
            max_c = max(max_c, abs(r["conservation_err_pct"]))
            max_sv = max(max_sv, float(np.linalg.svd(np.array([[s11, s12], [s21, s22]]), compute_uv=False)[0]))
            max_rec = max(max_rec, abs(s21 - s12))
            max_sym = max(max_sym, abs(s11 - s22))
        assert max_c < 1e-9, f"{label} conservation error {max_c}"
        assert max_sv <= 1.0 + 1e-9, f"{label} passivity violation {max_sv}"
        assert max_rec < 1e-9, f"{label} reciprocity violation {max_rec}"
        if label != "S3_bt2_stag":
            assert max_sym < 1e-9, f"{label} symmetry violation {max_sym}"
        print(f"[PASS] {label:12s} | cons_err={max_c:.2e}% | max_sv={max_sv:.6f} | recip={max_rec:.2e} | sym={max_sym:.2e}")

    # 3. Finite-Q monotonicity for semi-lumped models
    for label, sim_q, prm in (
        ("S1_semi", sim_s1_semilumped_diplexer, probe_cases[5][2]),
        ("S2_bt1", sim_s2_bridged_t_1cell, probe_cases[6][2]),
        ("S3_bt2", sim_s3_bridged_t_2cell, probe_cases[7][2]),
    ):
        il_by_tier = {}
        for tname in ("pessimistic", "nominal", "high_q_aircore"):
            r = sim_q(prm, 2.8, qspec=Q_TIERS[tname])
            il_by_tier[tname] = -20.0 * math.log10(max(abs(r["s"][1]), 1e-15))
        assert il_by_tier["pessimistic"] > il_by_tier["nominal"] > il_by_tier["high_q_aircore"], (
            f"{label} Q monotonicity failed: {il_by_tier}"
        )
        print(f"[PASS] {label:12s} Q-monotonicity @2.8GHz: { {k: round(v, 3) for k, v in il_by_tier.items()} }")

    print("=== All self-tests PASSED ===", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main Screening Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run exact analytical and conservation self-tests only.")
    args = ap.parse_args()
    if args.self_test:
        return run_self_tests()

    # Run self-tests upfront as invariant guard
    run_self_tests()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, Any] = {}

    # 1. C0_b9_ref + notch-aligned reference (5.0 mm feed plane)
    ev_c0 = evaluate_topology(sim_b9_family_point, B9_PARAMS, resistor_count=2)
    ev_c0_aligned = evaluate_topology(sim_b9_family_point, B9_PARAMS, resistor_count=2, freq_scale=0.9465)
    candidates["C0_b9_ref"] = {
        "family": "control",
        "mechanism": "Frozen b9_r3_sv_wa1 geometry in unified 5.0 mm feed circuit model",
        "params": B9_PARAMS,
        **ev_c0,
    }
    candidates["C0_b9_aligned"] = {
        "family": "control",
        "mechanism": "Frozen b9_r3_sv_wa1 geometry with 0.9465x notch alignment (matches HFSS 3.5 GHz notch)",
        "params": B9_PARAMS,
        **ev_c0_aligned,
    }

    # 2. C0b_b9_reopt: globally re-optimized b9 topology
    b9_bounds = {
        "ws_mm": (0.2, 0.8), "ls_mm": (11.5, 14.5), "wm_mm": (0.8, 3.2), "l_mid_mm": (11.0, 16.0),
        "l_off_mm": (11.0, 16.0), "wa1_mm": (0.2, 1.2), "la1_mm": (10.5, 15.0),
        "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.5, 14.5), "wa2_mm": (0.2, 0.9),
        "la2_mm": (11.0, 16.5), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.5, 14.5), "ra_ohm": (40.0, 140.0),
    }
    p_c0b = optimize_topology("C0b_b9_reopt", sim_b9_family_point, B9_PARAMS, b9_bounds, seeds=[B9_PARAMS], de_maxiter=45, de_popsize=6)
    ev_c0b = evaluate_topology(sim_b9_family_point, p_c0b, resistor_count=2)
    candidates["C0b_b9_reopt"] = {
        "family": "control",
        "mechanism": "Same 2-pole shorted-stub diplexer topology as b9 globally re-optimized on 0.1 mm grid",
        "params": p_c0b,
        **ev_c0b,
    }

    # 3. D1: Dual-TZ Open-Stub Elliptic Diplexer
    d1_base = {
        "w50_mm": 1.7, "woff_mm": 1.8, "ws_mm": 0.3, "ls_mm": 13.0, "wm_mm": 2.2, "l_mid_mm": 13.2,
        "l_off_mm": 13.4, "wa1_mm": 0.6, "la1_mm": 12.4, "wtz1_mm": 0.5, "ltz1_mm": 15.6,
        "wtz2_mm": 0.5, "ltz2_mm": 10.3, "wsh1_mm": 3.5, "lsh1_mm": 12.4,
        "wa2_mm": 0.3, "la2_mm": 13.5, "wsh2_mm": 4.5, "lsh2_mm": 12.3, "ra_ohm": 80.0,
    }
    d1_bounds = {
        "woff_mm": (1.2, 2.8), "ws_mm": (0.2, 0.8), "ls_mm": (11.5, 14.5), "wm_mm": (1.0, 3.2),
        "l_mid_mm": (10.5, 16.0), "l_off_mm": (10.5, 16.0), "wa1_mm": (0.2, 1.4), "la1_mm": (9.5, 15.0),
        "wtz1_mm": (0.2, 1.4), "ltz1_mm": (13.5, 18.0), "wtz2_mm": (0.2, 1.4), "ltz2_mm": (8.5, 12.5),
        "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.0, 15.0), "wa2_mm": (0.2, 1.0), "la2_mm": (10.0, 16.0),
        "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.0, 15.0), "ra_ohm": (35.0, 145.0),
    }
    p_d1 = optimize_topology("D1_dual_tz", sim_d1_dual_tz_elliptic, d1_base, d1_bounds, seeds=[d1_base], de_maxiter=55, de_popsize=7)
    ev_d1 = evaluate_topology(sim_d1_dual_tz_elliptic, p_d1, resistor_count=2)
    candidates["D1_dual_tz_elliptic_diplexer"] = {
        "family": "distributed",
        "mechanism": "2-pole shorted-stub diplexer + dual passband-edge open-stub TZs (~2.8 & ~4.2 GHz) after la1 + stepped main line",
        "params": p_d1,
        **ev_d1,
    }

    # 4. D2: Coupled-Arm Diplexer (gap >= 0.2 mm DFM)
    d2_base = {
        "w50_mm": 1.7, "woff_mm": 1.8, "ws_mm": 0.3, "ls_mm": 13.1, "wm_mm": 2.2, "l_mid_mm": 13.1,
        "l_off_mm": 13.3, "wc_mm": 0.4, "sc_mm": 0.2, "lc_mm": 12.5,
        "wsh1_mm": 3.5, "lsh1_mm": 12.3, "wa2_mm": 0.4, "la2_mm": 13.2, "wsh2_mm": 4.5, "lsh2_mm": 12.3, "ra_ohm": 75.0,
    }
    d2_bounds = {
        "woff_mm": (1.2, 2.8), "ws_mm": (0.2, 0.8), "ls_mm": (11.5, 14.5), "wm_mm": (1.0, 3.2),
        "l_mid_mm": (10.5, 16.0), "l_off_mm": (10.5, 16.0), "wc_mm": (0.2, 1.5), "sc_mm": (0.2, 0.8),
        "lc_mm": (9.5, 16.0), "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.0, 15.0),
        "wa2_mm": (0.2, 1.2), "la2_mm": (9.5, 16.0), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.0, 15.0), "ra_ohm": (30.0, 145.0),
    }
    p_d2 = optimize_topology("D2_coupled_arm", sim_d2_coupled_arm, d2_base, d2_bounds, seeds=[d2_base], de_maxiter=55, de_popsize=7)
    ev_d2 = evaluate_topology(sim_d2_coupled_arm, p_d2, resistor_count=2, min_gap_mm=p_d2["sc_mm"])
    candidates["D2_coupled_arm_diplexer"] = {
        "family": "distributed",
        "mechanism": "Edge-coupled microstrip bandpass coupling (sc >= 0.2 mm) + 2-pole shorted-stub absorber arm",
        "params": p_d2,
        **ev_d2,
    }

    # 5. D3: Dual-Path Transversal / Signal-Interference Network
    d3_base = {
        "w50_mm": 1.7, "wa_mm": 2.0, "la_mm": 18.0, "wsa_mm": 0.4, "lsa_mm": 13.0,
        "wc_mm": 0.4, "sc_mm": 0.2, "lc_mm": 12.6, "wb_mm": 0.5, "lb_mm": 20.0,
        "wshb_mm": 2.5, "lshb_mm": 12.4, "ra_ohm": 70.0,
    }
    d3_bounds = {
        "wa_mm": (1.0, 3.5), "la_mm": (6.0, 34.0), "wsa_mm": (0.2, 1.2), "lsa_mm": (10.0, 15.5),
        "wc_mm": (0.2, 1.5), "sc_mm": (0.2, 0.8), "lc_mm": (8.5, 16.5),
        "wb_mm": (0.2, 1.8), "lb_mm": (4.0, 36.0), "wshb_mm": (0.5, 5.5), "lshb_mm": (8.5, 16.0), "ra_ohm": (25.0, 150.0),
    }
    p_d3 = optimize_topology("D3_dual_path", sim_d3_dual_path_interference, d3_base, d3_bounds, seeds=[d3_base], de_maxiter=60, de_popsize=7)
    ev_d3 = evaluate_topology(sim_d3_dual_path_interference, p_d3, resistor_count=2, min_gap_mm=p_d3["sc_mm"])
    candidates["D3_dual_path_interference"] = {
        "family": "distributed",
        "mechanism": "Symmetrical dual-path transversal interference (short main path A || coupled resistive path B)",
        "params": p_d3,
        **ev_d3,
    }

    # 6. D4: 3-Stub High-Q Main BSF + Stepped Matching Transformers + 2-Pole Absorber Arms
    d4_base = {
        "w50_mm": 1.7, "wpm_mm": 1.8, "lpm_mm": 3.0, "woff_mm": 1.8, "l_off_mm": 12.5,
        "ws1_mm": 0.3, "ls1_mm": 13.2, "ws2_mm": 0.8, "ls2_mm": 12.9, "wm_mm": 2.5, "l_mid_mm": 12.5,
        "wa1_mm": 0.5, "la1_mm": 12.3, "wsh1_mm": 5.0, "lsh1_mm": 12.2,
        "wa2_mm": 0.2, "la2_mm": 13.6, "wsh2_mm": 5.5, "lsh2_mm": 12.2, "ra_ohm": 105.0,
    }
    d4_bounds = {
        "wpm_mm": (1.2, 2.8), "lpm_mm": (0.5, 10.0), "woff_mm": (1.2, 2.8), "l_off_mm": (10.0, 15.5),
        "ws1_mm": (0.2, 1.0), "ls1_mm": (11.0, 14.5), "ws2_mm": (0.2, 1.6), "ls2_mm": (11.0, 14.5),
        "wm_mm": (1.2, 3.4), "l_mid_mm": (10.0, 15.5),
        "wa1_mm": (0.2, 1.2), "la1_mm": (10.0, 15.0), "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.0, 14.5),
        "wa2_mm": (0.2, 1.0), "la2_mm": (10.0, 16.0), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.0, 14.5), "ra_ohm": (40.0, 145.0),
    }
    p_d4 = optimize_topology("D4_3stub", sim_d4_3stub_highq_diplexer, d4_base, d4_bounds, seeds=[d4_base], de_maxiter=55, de_popsize=7)
    ev_d4 = evaluate_topology(sim_d4_3stub_highq_diplexer, p_d4, resistor_count=2)
    candidates["D4_3stub_highQ_diplexer"] = {
        "family": "distributed",
        "mechanism": "3-stub open-stub main BSF + outer-edge matching transformers + 2-pole shorted-stub absorber arms",
        "params": p_d4,
        **ev_d4,
    }

    # 7. S1: Semi-Lumped 3-Trap Main BSF + Compact Semi-Lumped Absorber Arms (nominal Q tier)
    s1_base = {
        "w50_mm": 1.7, "woff_mm": 2.0, "l_off_mm": 10.0, "wm_mm": 2.4, "l_mid_mm": 11.5,
        "lm1_nh": 5.5, "cm1_pf": 0.35, "lm2_nh": 3.8, "cm2_pf": 0.55,
        "ls_arm_nh": 6.5, "cs_arm_pf": 0.30, "lp_arm_nh": 1.3, "cp_arm_pf": 1.60, "ra_ohm": 65.0,
    }
    s1_bounds = {
        "woff_mm": (1.2, 3.0), "l_off_mm": (4.0, 16.0), "wm_mm": (1.2, 3.2), "l_mid_mm": (5.0, 16.0),
        "lm1_nh": (2.0, 12.0), "cm1_pf": (0.15, 1.5), "lm2_nh": (1.5, 12.0), "cm2_pf": (0.15, 1.5),
        "ls_arm_nh": (2.0, 12.0), "cs_arm_pf": (0.15, 1.5), "lp_arm_nh": (0.5, 4.0), "cp_arm_pf": (0.3, 5.0),
        "ra_ohm": (30.0, 130.0),
    }
    p_s1 = optimize_topology(
        "S1_semilumped",
        lambda p, f: sim_s1_semilumped_diplexer(p, f, qspec=Q_TIERS["nominal"]),
        s1_base, s1_bounds, seeds=[s1_base], de_maxiter=55, de_popsize=7,
    )
    ev_s1 = evaluate_topology(lambda p, f: sim_s1_semilumped_diplexer(p, f, qspec=Q_TIERS["nominal"]), p_s1, resistor_count=2, qspec=Q_TIERS["nominal"])
    candidates["S1_semilumped_diplexer"] = {
        "family": "semi_lumped",
        "mechanism": "3-trap series-LC main BSF + compact semi-lumped series-LC/parallel-LC absorber arms (with pad & via parasitics)",
        "params": p_s1,
        **ev_s1,
        "q_sensitivity_tiers": {
            t: evaluate_topology(lambda p, f, ts=Q_TIERS[t]: sim_s1_semilumped_diplexer(p, f, qspec=ts), p_s1, resistor_count=2, qspec=Q_TIERS[t])
            for t in ("pessimistic", "nominal", "high_q_aircore")
        },
    }

    # 8. S2: 1-Cell Constant-R-type Z-P-Z Bridged-T (2 resistors)
    s2_seed = {
        "w50_mm": 1.7,
        "lb1_nh": 6.8, "cb1_pf": 0.50, "lb2_nh": 4.2, "cb2_pf": 0.35,
        "la1_nh": 1.2, "ca1_pf": 2.70, "la2_nh": 0.9, "ca2_pf": 1.70, "ra_ohm": 50.0,
    }
    s2_bounds = {
        "lb1_nh": (2.0, 12.0), "cb1_pf": (0.15, 1.5), "lb2_nh": (1.5, 10.0), "cb2_pf": (0.15, 1.2),
        "la1_nh": (0.5, 4.5), "ca1_pf": (0.5, 5.0), "la2_nh": (0.5, 4.5), "ca2_pf": (0.5, 5.0),
        "ra_ohm": (35.0, 75.0),
    }
    p_s2 = optimize_topology(
        "S2_bt1",
        lambda p, f: sim_s2_bridged_t_1cell(p, f, qspec=Q_TIERS["nominal"]),
        s2_seed, s2_bounds, seeds=[s2_seed], de_maxiter=55, de_popsize=7,
    )
    ev_s2 = evaluate_topology(lambda p, f: sim_s2_bridged_t_1cell(p, f, qspec=Q_TIERS["nominal"]), p_s2, resistor_count=2, qspec=Q_TIERS["nominal"])
    candidates["S2_bridged_t_zpz_1cell"] = {
        "family": "semi_lumped",
        "mechanism": "1-cell Z-P-Z Constant-R-type Bridged-T (2 passband bypass zeros near 2.8 & 4.2 GHz, stopband pole near 3.5 GHz, 2 resistors)",
        "params": p_s2,
        **ev_s2,
        "q_sensitivity_tiers": {
            t: evaluate_topology(lambda p, f, ts=Q_TIERS[t]: sim_s2_bridged_t_1cell(p, f, qspec=ts), p_s2, resistor_count=2, qspec=Q_TIERS[t])
            for t in ("pessimistic", "nominal", "high_q_aircore")
        },
    }

    # 9. S3: 2-Cell Staggered Z-P-Z Bridged-T Cascade (4 resistors total — explicitly flagged)
    s3_seed = {
        "w50_mm": 1.7,
        "c1_lb1_nh": 6.4, "c1_cb1_pf": 0.55, "c1_lb2_nh": 4.2, "c1_cb2_pf": 0.35,
        "c1_la1_nh": 1.4, "c1_ca1_pf": 2.55, "c1_la2_nh": 0.9, "c1_ca2_pf": 1.70, "ra1_ohm": 50.0,
        "wm_mm": 1.7, "l_mid_mm": 6.0,
        "c2_lb1_nh": 6.8, "c2_cb1_pf": 0.50, "c2_lb2_nh": 4.0, "c2_cb2_pf": 0.35,
        "c2_la1_nh": 1.3, "c2_ca1_pf": 2.70, "c2_la2_nh": 0.9, "c2_ca2_pf": 1.60, "ra2_ohm": 50.0,
    }
    s3_bounds = {
        "c1_lb1_nh": (2.5, 11.5), "c1_cb1_pf": (0.20, 1.4), "c1_lb2_nh": (1.5, 9.0), "c1_cb2_pf": (0.15, 1.0),
        "c1_la1_nh": (0.5, 4.0), "c1_ca1_pf": (0.6, 5.0), "c1_la2_nh": (0.5, 3.5), "c1_ca2_pf": (0.5, 4.5), "ra1_ohm": (38.0, 68.0),
        "wm_mm": (1.2, 2.5), "l_mid_mm": (1.0, 12.0),
        "c2_lb1_nh": (2.5, 11.5), "c2_cb1_pf": (0.20, 1.4), "c2_lb2_nh": (1.5, 9.0), "c2_cb2_pf": (0.15, 1.0),
        "c2_la1_nh": (0.5, 4.0), "c2_ca1_pf": (0.6, 5.0), "c2_la2_nh": (0.5, 3.5), "c2_ca2_pf": (0.5, 4.5), "ra2_ohm": (38.0, 68.0),
    }
    p_s3 = optimize_topology(
        "S3_bt2",
        lambda p, f: sim_s3_bridged_t_2cell(p, f, qspec=Q_TIERS["nominal"]),
        s3_seed, s3_bounds, seeds=[s3_seed], de_maxiter=60, de_popsize=7,
    )
    ev_s3 = evaluate_topology(lambda p, f: sim_s3_bridged_t_2cell(p, f, qspec=Q_TIERS["nominal"]), p_s3, resistor_count=4, qspec=Q_TIERS["nominal"])
    candidates["S3_bridged_t_zpz_2cell"] = {
        "family": "semi_lumped",
        "mechanism": "2-cell staggered Z-P-Z Bridged-T cascade (4 resistors total — exceeds 2-resistor baseline budget, flagged explicitly)",
        "resistor_count_note": "4 resistors (exceeds 2-resistor baseline cap; included strictly as performance benchmark)",
        "params": p_s3,
        **ev_s3,
        "q_sensitivity_tiers": {
            t: evaluate_topology(lambda p, f, ts=Q_TIERS[t]: sim_s3_bridged_t_2cell(p, f, qspec=ts), p_s3, resistor_count=4, qspec=Q_TIERS[t])
            for t in ("pessimistic", "nominal", "high_q_aircore")
        },
    }

    # Compute exact deltas vs BOTH C0_b9_aligned and C0b_b9_reopt for every candidate
    ref_aligned = candidates["C0_b9_aligned"]
    ref_reopt = candidates["C0b_b9_reopt"]
    for cid, row in candidates.items():
        row["delta_vs_C0_b9_aligned"] = _delta_vs_ref(row, ref_aligned)
        row["delta_vs_C0b_b9_reopt"] = _delta_vs_ref(row, ref_reopt)

    payload = {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": "候选，电路级预测，未经 HFSS 验证",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm)",
        "specs": {
            "passband_lower_ghz": [2.0, 2.8],
            "stopband_ghz": [3.3, 3.7],
            "passband_upper_ghz": [4.2, 5.0],
            "passband_max_il_db": 0.5,
            "stopband_max_s21_db": -20.0,
            "stopband_max_s11_s22_db": -15.0,
            "stopband_min_a1_a2_pct": 95.0,
        },
        "q_tiers": {
            k: {
                "q_l_3p5": v.q_l_3p5,
                "q_c_3p5": v.q_c_3p5,
                "c_pad_pf": v.c_pad_pf,
                "l_via_nh": v.l_via_nh,
                "q_via_3p5": v.q_via_3p5,
                "c_esl_nh": v.c_esl_nh,
            }
            for k, v in Q_TIERS.items()
            if k != "ideal_test"
        },
        "candidates": candidates,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Route 1 Circuit Screening Summary (候选，电路级预测，未经 HFSS 验证) ===", flush=True)
    for cid, row in candidates.items():
        sb = row["stopband_3p3_3p7"]
        p28 = row["key_points"]["2.8G"]
        p42 = row["key_points"]["4.2G"]
        print(
            f"{cid:28s} | R#{row['resistor_count']} | SB: S21={sb['max_s21_db']:6.2f} S11={sb['max_s11_db']:6.2f} A1={sb['min_a1_pct']:5.1f}% | "
            f"PB L/U={row['passband_lower_2p0_2p8']['max_il_db']:5.3f}/{row['passband_upper_4p2_5p0']['max_il_db']:5.3f} | "
            f"2.8G(IL={p28['il_db']:5.3f} Ref={p28['p_ref_pct']:5.2f}% R={p28['p_resistors_pct']:5.2f}% Main={p28['p_main_path_loss_pct']:5.2f}% AbsNR={p28['p_abs_non_resistor_loss_pct']:5.2f}%) | "
            f"4.2G(IL={p42['il_db']:5.3f} Ref={p42['p_ref_pct']:5.2f}% R={p42['p_resistors_pct']:5.2f}% Main={p42['p_main_path_loss_pct']:5.2f}% AbsNR={p42['p_abs_non_resistor_loss_pct']:5.2f}%) | "
            f"PASS={row['predicted_all_pass']} consErr={row['max_conservation_err_pct']:.1e}%",
            flush=True,
        )
    print(f"[SAVED] {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
