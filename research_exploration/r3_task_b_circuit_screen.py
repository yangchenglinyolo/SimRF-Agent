"""Round 3 Task B — High-Selectivity Absorptive Bandstop Circuit Screening.

STRICT AGENTS.md §1/§4 COMPLIANCE:
- ALL performance metrics computed here are CIRCUIT-LEVEL PREDICTIONS ONLY
  (`circuit_level_prediction_unverified_by_hfss: True`). Never mix with HFSS tables.
- Evaluates bidirectional stopband (3.3-3.7 GHz, S11/S22 margin vs -15 dB, S21 <= -20 dB, A1/A2 >= 95%),
  BOTH full passbands (2.0-2.8 & 4.2-5.0 GHz <= 0.5 dB), all 4 band edges (2.0, 2.8, 4.2, 5.0 GHz)
  with IL/ML/DL and lossless-line resistor-vs-line loss decomposition,
  0.1 mm grid snapping before evaluation, and L4 DFM gate (min trace/gap >= 0.2 mm, resistors <= 2).
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from research_exploration.r4_r6_screen_all import (
    FREQS_B,
    PB_MASK,
    SB_MASK,
    _abcd_shunt_y,
    _abcd_tline,
    _abcd_to_s2,
    _coupled_2port_bandstop_cell,
    _snap,
    _y_open_stub,
    _y_short_stub,
    coupled_ms_props,
    microstrip_props,
)

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3"
PB_LOW_MASK = (FREQS_B >= 2.0 - 1e-9) & (FREQS_B <= 2.8 + 1e-9)
PB_HIGH_MASK = (FREQS_B >= 4.2 - 1e-9) & (FREQS_B <= 5.0 + 1e-9)

B9_PARAMS = {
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


def ms_props(w_mm: float, f_ghz: float, *, lossless: bool = False) -> tuple[float, float, complex]:
    z0, ee, g = microstrip_props(w_mm, f_ghz)
    return z0, ee, (complex(0.0, g.imag) if lossless else g)


def cms_props(w_mm: float, s_mm: float, f_ghz: float, *, lossless: bool = False) -> tuple[float, float, complex, complex]:
    ze, zo, ge, go = coupled_ms_props(w_mm, s_mm, f_ghz)
    if lossless:
        return ze, zo, complex(0.0, ge.imag), complex(0.0, go.imag)
    return ze, zo, ge, go


def _cascade_abs_arm_2pole(p: dict[str, float], f: float, *, lossless: bool = False) -> complex:
    za1, _, ga1 = ms_props(p["wa1_mm"], f, lossless=lossless)
    zsh1, _, gsh1 = ms_props(p["wsh1_mm"], f, lossless=lossless)
    za2, _, ga2 = ms_props(p["wa2_mm"], f, lossless=lossless)
    zsh2, _, gsh2 = ms_props(p["wsh2_mm"], f, lossless=lossless)
    m_br = (
        _abcd_tline(za1, ga1, p["la1_mm"])
        @ _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))
        @ _abcd_tline(za2, ga2, p["la2_mm"])
        @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))
    )
    return (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])


def sim_b9_2pole_diplexer(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    out = []
    for f in freqs:
        z50, _, g50 = ms_props(p["w50_mm"], float(f), lossless=lossless)
        zs, _, gs = ms_props(p["ws_mm"], float(f), lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], float(f), lossless=lossless)
        y_abs = _cascade_abs_arm_2pole(p, float(f), lossless=lossless)
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = (
            _abcd_tline(z50, g50, p["l_off_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zm, gm, p["l_mid_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(z50, g50, p["l_off_mm"])
        )
        out.append(_abcd_to_s2(_abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)))
    return out


def sim_h1_dual_tz_open_arm(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    """Complementary diplexer with dual shunt open-stub transmission zeros (at ~2.8 & ~4.2 GHz) inside each absorber arm."""
    out = []
    for f in freqs:
        ff = float(f)
        z50, _, g50 = ms_props(1.7, ff, lossless=lossless)
        zs, _, gs = ms_props(p["ws_mm"], ff, lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], ff, lossless=lossless)
        za1, _, ga1 = ms_props(p["wa1_mm"], ff, lossless=lossless)
        za2, _, ga2 = ms_props(p["wa2_mm"], ff, lossless=lossless)
        zt1, _, gt1 = ms_props(p["wtz1_mm"], ff, lossless=lossless)
        zt2, _, gt2 = ms_props(p["wtz2_mm"], ff, lossless=lossless)
        zsh2, _, gsh2 = ms_props(p["wsh2_mm"], ff, lossless=lossless)

        y_tz = _y_open_stub(zt1, gt1, p["ltz1_mm"]) + _y_open_stub(zt2, gt2, p["ltz2_mm"])
        m_br = (
            _abcd_tline(za1, ga1, p["la1_mm"])
            @ _abcd_shunt_y(y_tz)
            @ _abcd_tline(za2, ga2, p["la2_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))
        )
        y_abs = (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = (
            _abcd_tline(z50, g50, p["l_off_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zm, gm, p["l_mid_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(z50, g50, p["l_off_mm"])
        )
        out.append(_abcd_to_s2(_abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)))
    return out


def sim_h2_order3_bpf_arm(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    """3rd-order shorted-stub BPF absorber arms + outer-edge stepped port-matching transformers."""
    out = []
    for f in freqs:
        ff = float(f)
        zpm, _, gpm = ms_props(p["wpm_mm"], ff, lossless=lossless)
        zoff, _, goff = ms_props(p["woff_mm"], ff, lossless=lossless)
        zs, _, gs = ms_props(p["ws_mm"], ff, lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], ff, lossless=lossless)
        za1, _, ga1 = ms_props(p["wa1_mm"], ff, lossless=lossless)
        za2, _, ga2 = ms_props(p["wa2_mm"], ff, lossless=lossless)
        za3, _, ga3 = ms_props(p["wa3_mm"], ff, lossless=lossless)
        zsh1, _, gsh1 = ms_props(p["wsh1_mm"], ff, lossless=lossless)
        zsh2, _, gsh2 = ms_props(p["wsh2_mm"], ff, lossless=lossless)
        zsh3, _, gsh3 = ms_props(p["wsh3_mm"], ff, lossless=lossless)

        m_br = (
            _abcd_tline(za1, ga1, p["la1_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))
            @ _abcd_tline(za2, ga2, p["la2_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))
            @ _abcd_tline(za3, ga3, p["la3_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh3, gsh3, p["lsh3_mm"]))
        )
        y_abs = (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = (
            _abcd_tline(zoff, goff, p["l_off_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zm, gm, p["l_mid_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zoff, goff, p["l_off_mm"])
        )
        m_pm = _abcd_tline(zpm, gpm, p["lpm_mm"])
        out.append(_abcd_to_s2(m_pm @ _abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs) @ m_pm))
    return out


def sim_h3_dual_tz_sir_main(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    """Combines H1 dual-TZ open-stub absorber arms with stepped-impedance (SIR) main BSF stubs & stepped main line."""
    out = []
    for f in freqs:
        ff = float(f)
        zoff, _, goff = ms_props(p["woff_mm"], ff, lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], ff, lossless=lossless)
        zsa, _, gsa = ms_props(p["wsa_mm"], ff, lossless=lossless)
        zsb, _, gsb = ms_props(p["wsb_mm"], ff, lossless=lossless)

        za1, _, ga1 = ms_props(p["wa1_mm"], ff, lossless=lossless)
        za2, _, ga2 = ms_props(p["wa2_mm"], ff, lossless=lossless)
        zt1, _, gt1 = ms_props(p["wtz1_mm"], ff, lossless=lossless)
        zt2, _, gt2 = ms_props(p["wtz2_mm"], ff, lossless=lossless)
        zsh1, _, gsh1 = ms_props(p["wsh1_mm"], ff, lossless=lossless)
        zsh2, _, gsh2 = ms_props(p["wsh2_mm"], ff, lossless=lossless)

        # Dual-TZ + shorted stub arm (sharp skirt + bandpass absorption)
        y_tz = _y_open_stub(zt1, gt1, p["ltz1_mm"]) + _y_open_stub(zt2, gt2, p["ltz2_mm"])
        m_br = (
            _abcd_tline(za1, ga1, p["la1_mm"])
            @ _abcd_shunt_y(y_tz + _y_short_stub(zsh1, gsh1, p["lsh1_mm"]))
            @ _abcd_tline(za2, ga2, p["la2_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))
        )
        y_abs = (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])

        # SIR main bandstop open stub: open end segment b transformed through segment a
        y_sir_tip = _y_open_stub(zsb, gsb, p["lsb_mm"])
        m_sa = _abcd_tline(zsa, gsa, p["lsa_mm"])
        ys = (m_sa[1, 0] + m_sa[1, 1] * y_sir_tip) / (m_sa[0, 0] + m_sa[0, 1] * y_sir_tip)

        m_core = (
            _abcd_tline(zoff, goff, p["l_off_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zm, gm, p["l_mid_mm"])
            @ _abcd_shunt_y(ys)
            @ _abcd_tline(zoff, goff, p["l_off_mm"])
        )
        out.append(_abcd_to_s2(_abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)))
    return out


def sim_h4_coupled_lossy_cell(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    """Reflectionless edge-coupled 2-cell BSF (gap >= 0.2 mm) + port open stubs (2 resistors total)."""
    out = []
    for f in freqs:
        ff = float(f)
        ze, zo, ge, go = cms_props(p["wc_mm"], p["sc_mm"], ff, lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], ff, lossless=lossless)
        zt, _, gt = ms_props(p["wt_mm"], ff, lossless=lossless)
        z_t3 = 1.0 / max(abs(_y_open_stub(zt, gt, p["lt_mm"])), 1e-12) * 0.0
        # P3 open/stub termination, P4 = Ra
        y_p3 = _y_open_stub(zt, gt, p["lt_mm"])
        zt3 = (1.0 / y_p3) if abs(y_p3) > 1e-12 else complex(1e12, 0.0)
        cell = _coupled_2port_bandstop_cell(ze, zo, ge, go, p["lc_mm"], p["ra_ohm"] + 0j, zt3)
        cell_rev = np.array([[cell[1, 1], cell[0, 1]], [cell[1, 0], cell[0, 0]]], dtype=np.complex128)
        m = cell @ _abcd_tline(zm, gm, p["l_mid_mm"]) @ cell_rev
        out.append(_abcd_to_s2(m))
    return out


def sim_h6_3stub_main_2pole_abs(
    p: dict[str, float],
    *,
    freqs: np.ndarray = FREQS_B,
    lossless: bool = False,
) -> list[tuple[complex, complex, complex, complex]]:
    """3-stub main open-stub BSF (ws1,ls1,ws2,ls2,wm,l_mid) + l_off + symmetric 2-pole shorted-stub absorber arms."""
    out = []
    for f in freqs:
        ff = float(f)
        z50, _, g50 = ms_props(p["w50_mm"], ff, lossless=lossless)
        z1, _, g1 = ms_props(p["ws1_mm"], ff, lossless=lossless)
        z2, _, g2 = ms_props(p["ws2_mm"], ff, lossless=lossless)
        zm, _, gm = ms_props(p["wm_mm"], ff, lossless=lossless)
        y_abs = _cascade_abs_arm_2pole(p, ff, lossless=lossless)
        y1 = _y_open_stub(z1, g1, p["ls1_mm"])
        y2 = _y_open_stub(z2, g2, p["ls2_mm"])
        tm = _abcd_tline(zm, gm, p["l_mid_mm"])
        toff = _abcd_tline(z50, g50, p["l_off_mm"])
        m_core = toff @ _abcd_shunt_y(y1) @ tm @ _abcd_shunt_y(y2) @ tm @ _abcd_shunt_y(y1) @ toff
        out.append(_abcd_to_s2(_abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)))
    return out


def _compute_ro4350b_finite_qu_floor() -> dict[str, Any]:
    """Compute RO4350B unloaded Qu table at 3.5 GHz and pure reflective 2-stub / 3-stub BSF passband IL floor."""
    qu_rows: list[dict[str, Any]] = []
    for w in (0.2, 0.3, 0.5, 0.8, 1.2, 1.7, 3.0, 5.0):
        z0, _, g35 = microstrip_props(w, 3.5)
        _, _, g42 = microstrip_props(w, 4.2)
        qu = g35.imag / (2.0 * g35.real)
        qu_rows.append(
            {
                "w_mm": w,
                "z0_ohm": round(z0, 2),
                "alpha_3p5_db_per_mm": round(g35.real * 8.686, 4),
                "unloaded_qu_3p5": round(qu, 1),
                "loss_50mm_at_4p2_db": round(g42.real * 8.686 * 50.0, 3),
            }
        )

    def _eval_bsf2(x: np.ndarray, freqs: np.ndarray, lossless: bool) -> np.ndarray:
        ws, ls, wm, lmid, wpm, lpm = x
        vals = []
        for f in freqs:
            zs, _, gs = ms_props(float(ws), float(f), lossless=lossless)
            zm, _, gm = ms_props(float(wm), float(f), lossless=lossless)
            zp, _, gp = ms_props(float(wpm), float(f), lossless=lossless)
            ys = _y_open_stub(zs, gs, float(ls))
            tp = _abcd_tline(zp, gp, float(lpm))
            m = tp @ _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, float(lmid)) @ _abcd_shunt_y(ys) @ tp
            vals.append(20.0 * math.log10(max(abs(_abcd_to_s2(m)[1]), 1e-15)))
        return np.array(vals)

    def _eval_bsf3(x: np.ndarray, freqs: np.ndarray, lossless: bool) -> np.ndarray:
        ws1, ls1, ws2, ls2, wm, lmid = x
        vals = []
        for f in freqs:
            z1, _, g1 = ms_props(float(ws1), float(f), lossless=lossless)
            z2, _, g2 = ms_props(float(ws2), float(f), lossless=lossless)
            zm, _, gm = ms_props(float(wm), float(f), lossless=lossless)
            y1, y2 = _y_open_stub(z1, g1, float(ls1)), _y_open_stub(z2, g2, float(ls2))
            tm = _abcd_tline(zm, gm, float(lmid))
            m = _abcd_shunt_y(y1) @ tm @ _abcd_shunt_y(y2) @ tm @ _abcd_shunt_y(y1)
            vals.append(20.0 * math.log10(max(abs(_abcd_to_s2(m)[1]), 1e-15)))
        return np.array(vals)

    benchmarks: dict[str, Any] = {}
    specs = [
        (
            "pure_2stub_reflective_bsf",
            _eval_bsf2,
            [0.4, 13.0, 2.2, 13.0, 1.7, 5.0],
            [0.2, 10.0, 0.8, 9.0, 0.8, 0.0],
            [2.5, 16.0, 4.0, 18.0, 4.0, 15.0],
        ),
        (
            "pure_3stub_reflective_bsf",
            _eval_bsf3,
            [0.3, 13.0, 0.6, 12.8, 2.2, 13.0],
            [0.2, 10.0, 0.2, 10.0, 1.0, 9.0],
            [2.0, 15.5, 2.5, 15.5, 3.5, 16.0],
        ),
    ]
    for name, fn, x0, lo, hi in specs:
        entry: dict[str, Any] = {}
        for ll in (True, False):
            def _obj(x: np.ndarray) -> float:
                xc = np.clip(x, lo, hi)
                s21 = fn(xc, OPT_FREQS, ll)
                return float(-np.min(s21[OPT_PB_MASK])) + 20.0 * max(0.0, float(np.max(s21[OPT_SB_MASK])) + 20.2) ** 2

            res = minimize(_obj, x0, method="Powell", options={"maxfev": 1500})
            xc = np.clip(res.x, lo, hi)
            s21_full = fn(xc, FREQS_B, ll)
            edge_il = {
                f"{ft:.1f}G": round(float(-s21_full[int(np.argmin(np.abs(FREQS_B - ft)))]), 3)
                for ft in (2.0, 2.4, 2.8, 4.2, 4.6, 5.0)
            }
            entry["lossless" if ll else "ro4350b_lossy"] = {
                "stopband_max_s21_db": round(float(np.max(s21_full[SB_MASK])), 3),
                "passband_max_il_db": round(float(-np.min(s21_full[PB_MASK])), 3),
                "edge_il_db": edge_il,
            }
        benchmarks[name] = entry

    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": "候选，电路级预测，未经 HFSS 验证",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm)",
        "unloaded_qu_at_3p5_ghz": qu_rows,
        "pure_reflective_bsf_benchmarks_zero_resistors": benchmarks,
    }


def eval_r3_circuit(
    sim_fn: Callable[..., list[tuple[complex, complex, complex, complex]]],
    p: dict[str, float],
    *,
    var_meta: dict[str, dict[str, Any]],
    resistor_count: int = 2,
    freqs: np.ndarray = FREQS_B,
    min_gap_mm: float | None = None,
) -> dict[str, Any]:
    """Unified bidirectional, 4-edge, DFM-checked evaluator (CIRCUIT-LEVEL UNVERIFIED BY HFSS)."""
    s_lossy = sim_fn(p, freqs=freqs, lossless=False)
    s_lossless = sim_fn(p, freqs=freqs, lossless=True)

    s11_db = np.array([20.0 * math.log10(max(abs(x[0]), 1e-15)) for x in s_lossy])
    s21_db = np.array([20.0 * math.log10(max(abs(x[1]), 1e-15)) for x in s_lossy])
    s22_db = np.array([20.0 * math.log10(max(abs(x[3]), 1e-15)) for x in s_lossy])
    a1_pct = np.array([100.0 * max(0.0, 1.0 - abs(x[0]) ** 2 - abs(x[1]) ** 2) for x in s_lossy])
    a2_pct = np.array([100.0 * max(0.0, 1.0 - abs(x[3]) ** 2 - abs(x[2]) ** 2) for x in s_lossy])

    sb_s21 = float(np.max(s21_db[SB_MASK]))
    sb_s11 = float(np.max(s11_db[SB_MASK]))
    sb_s22 = float(np.max(s22_db[SB_MASK]))
    sb_a1 = float(np.min(a1_pct[SB_MASK]))
    sb_a2 = float(np.min(a2_pct[SB_MASK]))

    pb_low_il = float(-np.min(s21_db[PB_LOW_MASK]))
    pb_low_f = float(freqs[PB_LOW_MASK][int(np.argmin(s21_db[PB_LOW_MASK]))])
    pb_high_il = float(-np.min(s21_db[PB_HIGH_MASK]))
    pb_high_f = float(freqs[PB_HIGH_MASK][int(np.argmin(s21_db[PB_HIGH_MASK]))])
    pb_max_il = max(pb_low_il, pb_high_il)

    edge_points: dict[str, Any] = {}
    for ft in (2.0, 2.4, 2.8, 4.2, 4.6, 5.0):
        idx = int(np.argmin(np.abs(freqs - ft)))
        s11, s21, _, s22 = s_lossy[idx]
        s11_ll, s21_ll, _, _ = s_lossless[idx]
        il = -20.0 * math.log10(max(abs(s21), 1e-15))
        ml1 = -10.0 * math.log10(max(1.0 - abs(s11) ** 2, 1e-12))
        dl1 = il - ml1
        p_def_lossy = 100.0 * max(0.0, 1.0 - abs(s11) ** 2 - abs(s21) ** 2)
        p_res_ll = 100.0 * max(0.0, 1.0 - abs(s11_ll) ** 2 - abs(s21_ll) ** 2)
        edge_points[f"{ft:.1f}G"] = {
            "s11_db": round(float(s11_db[idx]), 3),
            "s22_db": round(float(s22_db[idx]), 3),
            "il_db": round(il, 3),
            "ml1_db": round(ml1, 3),
            "dl1_db": round(dl1, 3),
            "p_ref_pct": round(100.0 * abs(s11) ** 2, 2),
            "p_trans_pct": round(100.0 * abs(s21) ** 2, 2),
            "p_deficit_lossy_pct": round(p_def_lossy, 2),
            "p_resistor_circuit_pct": round(p_res_ll, 2),
            "p_line_loss_circuit_pct": round(p_def_lossy - p_res_ll, 2),
        }

    # Check passive/reciprocal
    max_sig = max(float(np.linalg.svd(np.array([[x[0], x[2]], [x[1], x[3]]]), compute_uv=False)[0]) for x in s_lossy)

    # Check 0.1 mm grid and DFM via L4 gate
    l4_res = l4_realizability_gate(
        p,
        var_meta=var_meta,
        grid_mm=0.1,
        min_trace_mm=0.2,
        min_gap_mm=0.2,
        f0_ghz=3.5,
    )
    if min_gap_mm is not None and min_gap_mm < 0.2 - 1e-9:
        l4_res["dfm_passed"] = False
        l4_res["realizable"] = False

    worst_refl_sb = max(sb_s11, sb_s22)
    worst_abs_sb = min(sb_a1, sb_a2)
    viol = (
        max(0.0, sb_s21 + 20.0) / 10.0
        + max(0.0, worst_refl_sb + 15.0) / 5.0
        + max(0.0, 95.0 - worst_abs_sb) / 15.0
        + max(0.0, pb_max_il - 0.5) / 0.5
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": "候选，电路级预测，未经 HFSS 验证",
        "resistor_count": resistor_count,
        "passive_max_sv": round(max_sig, 5),
        "stopband_3p3_3p7": {
            "max_s21_db": round(sb_s21, 3),
            "max_s11_db": round(sb_s11, 3),
            "max_s22_db": round(sb_s22, 3),
            "s11_margin_vs_neg15_db": round(-15.0 - sb_s11, 3),
            "s22_margin_vs_neg15_db": round(-15.0 - sb_s22, 3),
            "min_a1_pct": round(sb_a1, 2),
            "min_a2_pct": round(sb_a2, 2),
        },
        "passband_lower_max_il_db": round(pb_low_il, 3),
        "passband_lower_max_il_freq_ghz": round(pb_low_f, 3),
        "passband_upper_max_il_db": round(pb_high_il, 3),
        "passband_upper_max_il_freq_ghz": round(pb_high_f, 3),
        "passband_max_il_db": round(pb_max_il, 3),
        "edge_points": edge_points,
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(
            sb_s21 <= -20.0
            and sb_s11 <= -15.0
            and sb_s22 <= -15.0
            and sb_a1 >= 95.0
            and sb_a2 >= 95.0
            and pb_max_il <= 0.5
        ),
        "l4_dfm": {
            "classification": l4_res.get("classification"),
            "realizable": bool(l4_res.get("realizable", False)),
            "dfm_passed": bool(l4_res.get("dfm_passed", False)),
            "grid_passed": bool(l4_res.get("grid_passed", False)),
            "dfm_violations": l4_res.get("dfm_violations", []),
            "grid_violations": l4_res.get("grid_violations", []),
        },
    }


OPT_FREQS = np.array([
    2.0, 2.1, 2.2, 2.4, 2.6, 2.7, 2.75, 2.8,
    3.3, 3.35, 3.4, 3.45, 3.5, 3.55, 3.6, 3.65, 3.7,
    4.2, 4.25, 4.3, 4.4, 4.6, 4.8, 4.9, 5.0,
])
OPT_SB_MASK = (OPT_FREQS >= 3.3 - 1e-9) & (OPT_FREQS <= 3.7 + 1e-9)
OPT_PB_MASK = ((OPT_FREQS >= 2.0 - 1e-9) & (OPT_FREQS <= 2.8 + 1e-9)) | ((OPT_FREQS >= 4.2 - 1e-9) & (OPT_FREQS <= 5.0 + 1e-9))


def _opt_candidate(
    sim_fn: Callable[..., list[tuple[complex, complex, complex, complex]]],
    base: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    starts: list[dict[str, float]],
    *,
    maxiter: int = 180,
    maxfev: int = 3000,
    label: str = "",
) -> dict[str, float]:
    keys = list(bounds.keys())
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)

    def obj(x: np.ndarray) -> float:
        xc = np.clip(x, lo, hi)
        p = dict(base)
        for k, v in zip(keys, xc):
            p[k] = float(v)
        s = sim_fn(p, freqs=OPT_FREQS, lossless=False)
        s11 = np.array([20.0 * math.log10(max(abs(r[0]), 1e-15)) for r in s])
        s21 = np.array([20.0 * math.log10(max(abs(r[1]), 1e-15)) for r in s])
        s22 = np.array([20.0 * math.log10(max(abs(r[3]), 1e-15)) for r in s])
        a1 = np.array([100.0 * max(0.0, 1.0 - abs(r[0]) ** 2 - abs(r[1]) ** 2) for r in s])
        a2 = np.array([100.0 * max(0.0, 1.0 - abs(r[3]) ** 2 - abs(r[2]) ** 2) for r in s])

        sb_s21 = float(np.max(s21[OPT_SB_MASK]))
        sb_refl = max(float(np.max(s11[OPT_SB_MASK])), float(np.max(s22[OPT_SB_MASK])))
        sb_abs = min(float(np.min(a1[OPT_SB_MASK])), float(np.min(a2[OPT_SB_MASK])))
        pb_il = float(-np.min(s21[OPT_PB_MASK]))
        pb_mean_il = float(np.mean((-s21[OPT_PB_MASK])))

        # Smooth penalty targeting stopband S11/S22 <= -17.5 dB (margin), S21 <= -23 dB, A >= 97%, passband IL <= 0.45 dB
        loss = (
            18.0 * max(0.0, pb_il - 0.45) ** 2
            + 6.0 * max(0.0, pb_il - 0.45)
            + 12.0 * max(0.0, sb_refl + 17.5) ** 2
            + 4.0 * max(0.0, sb_refl + 17.0)
            + 6.0 * max(0.0, sb_s21 + 23.0) ** 2
            + 2.0 * max(0.0, 97.0 - sb_abs) ** 2
            + 0.4 * pb_mean_il
        )
        return loss

    best_p = dict(base)
    best_score = 1e18
    for idx_s, st in enumerate(starts):
        x0 = np.array([st[k] for k in keys], dtype=float)
        res = minimize(
            obj,
            x0,
            method="Powell",
            options={"maxfev": maxfev, "ftol": 1e-4, "xtol": 1e-3},
        )
        xc = np.clip(res.x, lo, hi)
        cand = dict(base)
        for k, v in zip(keys, xc):
            cand[k] = _snap(float(v), 1.0 if k.endswith("_ohm") else 0.1)
        val_snapped = obj(np.array([cand[k] for k in keys], dtype=float))
        if val_snapped < best_score:
            best_score = val_snapped
            best_p = cand
    if label:
        print(f"[OPT {label}] snapped_obj={best_score:.4f}", flush=True)
    return best_p


def _meta(keys: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        unit = "ohm" if k.endswith("_ohm") else "mm"
        role = "locked" if k == "w50_mm" else "independent"
        out[k] = {"var": f"p_{k}", "unit": unit, "role": role}
    return out


def _estimate_footprint(p: dict[str, float], extra_y: float = 0.0) -> dict[str, float]:
    l_off = p.get("l_off_mm", p.get("lc_mm", 12.0))
    l_mid = p.get("l_mid_mm", 12.0)
    x_mm = round(10.0 + 2.0 * l_off + l_mid, 1)
    y_up = p.get("la1_mm", 12.0) + p.get("la2_mm", 12.0) + p.get("la3_mm", 0.0) + 6.0 + extra_y
    y_dn = p.get("ls_mm", p.get("lsa_mm", 12.0) + p.get("lsb_mm", 0.0)) + 3.0
    return {"x_mm": x_mm, "y_mm": round(y_up + y_dn, 1)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, Any] = {}

    # H0: b9_r3_sv_wa1 circuit baseline (both unscaled physical and 0.9465 notch-aligned note)
    ev_h0 = eval_r3_circuit(sim_b9_2pole_diplexer, B9_PARAMS, var_meta=_meta(list(B9_PARAMS)))
    ev_h0_aligned = eval_r3_circuit(
        lambda pp, freqs=FREQS_B, lossless=False: sim_b9_2pole_diplexer(pp, freqs=freqs * 0.9465, lossless=lossless),
        B9_PARAMS,
        var_meta=_meta(list(B9_PARAMS)),
    )
    candidates["H0_b9_circuit_ref"] = {
        "mechanism": "Baseline 2-pole shorted-stub diplexer (b9_r3_sv_wa1 exact params in circuit model)",
        "params": B9_PARAMS,
        "footprint_mm": _estimate_footprint(B9_PARAMS),
        **ev_h0,
        "hfss_notch_aligned_0p9465_ref": {
            "circuit_level_prediction_unverified_by_hfss": True,
            "stopband_3p3_3p7": ev_h0_aligned["stopband_3p3_3p7"],
            "passband_lower_max_il_db": ev_h0_aligned["passband_lower_max_il_db"],
            "passband_upper_max_il_db": ev_h0_aligned["passband_upper_max_il_db"],
            "edge_points": ev_h0_aligned["edge_points"],
        },
    }

    # H5: Re-optimized 2-pole control ablation (same topology as b9, all 14 free DOF)
    h5_bounds = {
        "ws_mm": (0.2, 0.7), "ls_mm": (11.5, 14.5), "wm_mm": (0.8, 3.0), "l_mid_mm": (11.0, 16.0),
        "l_off_mm": (11.0, 16.0), "wa1_mm": (0.3, 1.2), "la1_mm": (10.5, 15.0),
        "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.5, 14.5), "wa2_mm": (0.2, 0.8),
        "la2_mm": (11.5, 16.5), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.5, 14.5), "ra_ohm": (45.0, 130.0),
    }
    h5_starts = [
        B9_PARAMS,
        {**B9_PARAMS, "ls_mm": 13.0, "l_mid_mm": 13.2, "l_off_mm": 13.5, "la1_mm": 12.2, "lsh1_mm": 12.2, "la2_mm": 14.0, "lsh2_mm": 12.2, "ra_ohm": 85.0},
        {**B9_PARAMS, "ws_mm": 0.2, "ls_mm": 13.1, "wm_mm": 2.4, "l_mid_mm": 13.8, "l_off_mm": 13.2, "wa1_mm": 0.4, "la1_mm": 12.5, "wsh1_mm": 3.0, "lsh1_mm": 12.2, "wa2_mm": 0.3, "la2_mm": 13.8, "wsh2_mm": 3.0, "lsh2_mm": 12.4, "ra_ohm": 95.0},
    ]
    p_h5 = _opt_candidate(sim_b9_2pole_diplexer, B9_PARAMS, h5_bounds, h5_starts)
    candidates["H5_b9_topo_reopt"] = {
        "mechanism": "Control ablation: 2-pole shorted-stub diplexer (same topology as b9) globally re-optimized on 0.1 mm grid",
        "params": p_h5,
        "footprint_mm": _estimate_footprint(p_h5),
        **eval_r3_circuit(sim_b9_2pole_diplexer, p_h5, var_meta=_meta(list(p_h5))),
    }

    # H1: Dual-TZ Open-Stub Absorber Arm (open stubs at ~2.8 & ~4.2 GHz inside arm)
    h1_base = {
        "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.0, "wm_mm": 2.0, "l_mid_mm": 13.4, "l_off_mm": 13.2,
        "wa1_mm": 0.6, "la1_mm": 12.4, "wtz1_mm": 0.4, "ltz1_mm": 15.8, "wtz2_mm": 0.4, "ltz2_mm": 10.4,
        "wa2_mm": 0.4, "la2_mm": 13.2, "wsh2_mm": 3.5, "lsh2_mm": 12.6, "ra_ohm": 75.0,
    }
    h1_bounds = {
        "ws_mm": (0.2, 0.7), "ls_mm": (11.5, 14.5), "wm_mm": (0.8, 3.0), "l_mid_mm": (10.5, 16.0),
        "l_off_mm": (10.5, 16.5), "wa1_mm": (0.2, 1.4), "la1_mm": (8.0, 15.5),
        "wtz1_mm": (0.2, 1.6), "ltz1_mm": (13.0, 18.5), "wtz2_mm": (0.2, 1.6), "ltz2_mm": (8.5, 12.5),
        "wa2_mm": (0.2, 1.2), "la2_mm": (9.0, 16.0), "wsh2_mm": (1.0, 5.5), "lsh2_mm": (9.5, 15.5), "ra_ohm": (30.0, 150.0),
    }
    h1_starts = [
        h1_base,
        {**h1_base, "wa1_mm": 0.9, "la1_mm": 11.2, "wtz1_mm": 0.7, "ltz1_mm": 15.5, "wtz2_mm": 0.7, "ltz2_mm": 10.2, "wa2_mm": 0.6, "la2_mm": 12.0, "ra_ohm": 60.0},
        {**h1_base, "ws_mm": 0.2, "wm_mm": 2.4, "la1_mm": 13.0, "wtz1_mm": 1.0, "ltz1_mm": 15.2, "wtz2_mm": 1.0, "ltz2_mm": 10.0, "ra_ohm": 90.0},
    ]
    p_h1 = _opt_candidate(sim_h1_dual_tz_open_arm, h1_base, h1_bounds, h1_starts, maxiter=220)
    candidates["H1_dual_tz_open_arm"] = {
        "mechanism": "Complementary diplexer with dual shunt open-stub TZs (~2.8 & ~4.2 GHz) inside absorber branch",
        "params": p_h1,
        "footprint_mm": _estimate_footprint(p_h1, extra_y=2.0),
        **eval_r3_circuit(sim_h1_dual_tz_open_arm, p_h1, var_meta=_meta(list(p_h1))),
    }

    # H2: 3rd-order shorted-stub BPF absorber arms + port matching transformer
    h2_base = {
        "w50_mm": 1.7, "wpm_mm": 1.9, "lpm_mm": 6.0, "woff_mm": 1.7, "l_off_mm": 13.0,
        "ws_mm": 0.3, "ls_mm": 13.0, "wm_mm": 2.0, "l_mid_mm": 13.4,
        "wa1_mm": 0.6, "la1_mm": 12.2, "wsh1_mm": 3.5, "lsh1_mm": 12.3,
        "wa2_mm": 0.3, "la2_mm": 13.0, "wsh2_mm": 3.5, "lsh2_mm": 12.3,
        "wa3_mm": 0.4, "la3_mm": 13.0, "wsh3_mm": 3.5, "lsh3_mm": 12.3, "ra_ohm": 80.0,
    }
    h2_bounds = {
        "wpm_mm": (1.2, 2.6), "lpm_mm": (2.0, 12.0), "woff_mm": (1.2, 2.4), "l_off_mm": (10.5, 16.0),
        "ws_mm": (0.2, 0.6), "ls_mm": (11.5, 14.5), "wm_mm": (1.0, 3.0), "l_mid_mm": (11.0, 15.5),
        "wa1_mm": (0.2, 1.2), "la1_mm": (10.0, 15.0), "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.5, 14.5),
        "wa2_mm": (0.2, 0.9), "la2_mm": (10.0, 15.5), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.5, 14.5),
        "wa3_mm": (0.2, 1.0), "la3_mm": (10.0, 15.5), "wsh3_mm": (1.5, 5.5), "lsh3_mm": (10.5, 14.5), "ra_ohm": (35.0, 150.0),
    }
    h2_starts = [
        h2_base,
        {**h2_base, "wpm_mm": 2.2, "lpm_mm": 8.0, "wa1_mm": 0.5, "wa2_mm": 0.3, "wa3_mm": 0.5, "wsh1_mm": 2.5, "wsh2_mm": 4.5, "wsh3_mm": 2.5, "ra_ohm": 65.0},
    ]
    p_h2 = _opt_candidate(sim_h2_order3_bpf_arm, h2_base, h2_bounds, h2_starts, maxiter=220)
    candidates["H2_order3_bpf_arm"] = {
        "mechanism": "3rd-order shorted-stub BPF absorber arms + stepped port-matching transformer",
        "params": p_h2,
        "footprint_mm": _estimate_footprint(p_h2),
        **eval_r3_circuit(sim_h2_order3_bpf_arm, p_h2, var_meta=_meta(list(p_h2))),
    }

    # H3: Dual-TZ + Shorted-Stub Arm + SIR Main Bandstop Stubs + Stepped Main Line
    h3_base = {
        "w50_mm": 1.7, "woff_mm": 1.9, "l_off_mm": 13.0, "wm_mm": 2.1, "l_mid_mm": 13.4,
        "wsa_mm": 0.4, "lsa_mm": 6.5, "wsb_mm": 0.3, "lsb_mm": 6.8,
        "wa1_mm": 0.6, "la1_mm": 12.2, "wtz1_mm": 0.6, "ltz1_mm": 15.6, "wtz2_mm": 0.6, "ltz2_mm": 10.3,
        "wsh1_mm": 3.5, "lsh1_mm": 12.4, "wa2_mm": 0.4, "la2_mm": 13.0, "wsh2_mm": 3.5, "lsh2_mm": 12.4, "ra_ohm": 70.0,
    }
    h3_bounds = {
        "woff_mm": (1.2, 2.5), "l_off_mm": (10.5, 16.0), "wm_mm": (1.0, 3.0), "l_mid_mm": (10.5, 16.0),
        "wsa_mm": (0.2, 1.0), "lsa_mm": (4.0, 9.0), "wsb_mm": (0.2, 1.0), "lsb_mm": (4.0, 9.0),
        "wa1_mm": (0.2, 1.4), "la1_mm": (8.5, 15.5), "wtz1_mm": (0.2, 1.6), "ltz1_mm": (13.0, 18.0),
        "wtz2_mm": (0.2, 1.6), "ltz2_mm": (8.5, 12.5), "wsh1_mm": (1.0, 5.5), "lsh1_mm": (10.0, 15.0),
        "wa2_mm": (0.2, 1.2), "la2_mm": (9.5, 15.5), "wsh2_mm": (1.0, 5.5), "lsh2_mm": (10.0, 15.0), "ra_ohm": (30.0, 150.0),
    }
    h3_starts = [
        h3_base,
        {**h3_base, "wsa_mm": 0.2, "lsa_mm": 6.2, "wsb_mm": 0.7, "lsb_mm": 5.2, "wtz1_mm": 0.9, "ltz1_mm": 15.4, "wtz2_mm": 0.9, "ltz2_mm": 10.1, "ra_ohm": 60.0},
        {**h3_base, "woff_mm": 2.2, "wm_mm": 2.4, "wsa_mm": 0.5, "wsb_mm": 0.2, "lsa_mm": 5.8, "lsb_mm": 7.6, "wa1_mm": 0.8, "ra_ohm": 85.0},
    ]
    p_h3 = _opt_candidate(sim_h3_dual_tz_sir_main, h3_base, h3_bounds, h3_starts, maxiter=240)
    candidates["H3_dual_tz_sir_main"] = {
        "mechanism": "Dual-TZ open-stub + shorted-stub absorber arm paired with SIR main open stubs & stepped main line",
        "params": p_h3,
        "footprint_mm": _estimate_footprint(p_h3, extra_y=2.0),
        **eval_r3_circuit(sim_h3_dual_tz_sir_main, p_h3, var_meta=_meta(list(p_h3))),
    }

    # H4: Edge-coupled lossy bandstop cell (DFM gap >= 0.2 mm)
    h4_base = {"w50_mm": 1.7, "wc_mm": 0.4, "sc_mm": 0.2, "lc_mm": 12.8, "wm_mm": 1.7, "l_mid_mm": 13.0, "wt_mm": 0.4, "lt_mm": 6.0, "ra_ohm": 65.0}
    h4_bounds = {"wc_mm": (0.2, 1.5), "sc_mm": (0.2, 0.8), "lc_mm": (9.5, 16.0), "wm_mm": (0.8, 2.8), "l_mid_mm": (8.0, 18.0), "wt_mm": (0.2, 1.4), "lt_mm": (1.0, 15.0), "ra_ohm": (25.0, 150.0)}
    h4_starts = [h4_base, {**h4_base, "wc_mm": 0.7, "lc_mm": 12.2, "l_mid_mm": 14.0, "ra_ohm": 50.0}]
    p_h4 = _opt_candidate(sim_h4_coupled_lossy_cell, h4_base, h4_bounds, h4_starts, maxiter=160, label="H4")
    candidates["H4_coupled_lossy_cell"] = {
        "mechanism": "Cascaded edge-coupled bandstop cell (gap >= 0.2 mm DFM floor on 0.762 mm RO4350B)",
        "params": p_h4,
        "footprint_mm": {"x_mm": round(10.0 + 2.0 * p_h4["lc_mm"] + p_h4["l_mid_mm"], 1), "y_mm": round(p_h4["lt_mm"] + 8.0, 1)},
        **eval_r3_circuit(sim_h4_coupled_lossy_cell, p_h4, var_meta=_meta(list(p_h4)), min_gap_mm=p_h4["sc_mm"]),
    }

    # H6: 3-stub main open-stub BSF + 2-pole shorted-stub absorber arms (2 resistors total)
    h6_base = {
        "w50_mm": 1.7, "ws1_mm": 0.3, "ls1_mm": 13.1, "ws2_mm": 0.5, "ls2_mm": 12.9,
        "wm_mm": 2.2, "l_mid_mm": 13.1, "l_off_mm": 13.5,
        "wa1_mm": 0.5, "la1_mm": 12.3, "wsh1_mm": 5.0, "lsh1_mm": 12.2,
        "wa2_mm": 0.2, "la2_mm": 14.0, "wsh2_mm": 5.5, "lsh2_mm": 12.2, "ra_ohm": 115.0,
    }
    h6_bounds = {
        "ws1_mm": (0.2, 1.0), "ls1_mm": (11.0, 14.5), "ws2_mm": (0.2, 1.5), "ls2_mm": (11.0, 14.5),
        "wm_mm": (1.2, 3.2), "l_mid_mm": (10.5, 15.5), "l_off_mm": (10.5, 16.0),
        "wa1_mm": (0.2, 1.2), "la1_mm": (10.5, 15.0), "wsh1_mm": (1.5, 5.5), "lsh1_mm": (10.5, 14.5),
        "wa2_mm": (0.2, 1.0), "la2_mm": (10.5, 16.0), "wsh2_mm": (1.5, 5.5), "lsh2_mm": (10.5, 14.5), "ra_ohm": (40.0, 140.0),
    }
    h6_starts = [
        h6_base,
        {**h6_base, "ws1_mm": 0.2, "ws2_mm": 0.7, "wm_mm": 2.4, "l_mid_mm": 13.3, "ra_ohm": 100.0},
    ]
    p_h6 = _opt_candidate(sim_h6_3stub_main_2pole_abs, h6_base, h6_bounds, h6_starts, maxfev=3000, label="H6")
    candidates["H6_3stub_main_2pole_abs"] = {
        "mechanism": "3-stub open-stub main BSF + symmetric 2-pole shorted-stub absorber arms (2 resistors total)",
        "params": p_h6,
        "footprint_mm": {
            "x_mm": round(10.0 + 2.0 * p_h6["l_off_mm"] + 2.0 * p_h6["l_mid_mm"], 1),
            "y_mm": round(p_h6["la1_mm"] + p_h6["la2_mm"] + 6.0 + max(p_h6["ls1_mm"], p_h6["ls2_mm"]) + 3.0, 1),
        },
        **eval_r3_circuit(sim_h6_3stub_main_2pole_abs, p_h6, var_meta=_meta(list(p_h6))),
    }

    qu_floor = _compute_ro4350b_finite_qu_floor()

    payload = {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": "候选，电路级预测，未经 HFSS 验证",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm)",
        "ro4350b_finite_qu_floor_circuit_only": qu_floor,
        "candidates": candidates,
    }
    out_path = OUT_DIR / "task_b_r3_circuit_screening.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== Task B Round 3 Circuit Screening (CIRCUIT-LEVEL UNVERIFIED BY HFSS) ===")
    for cid, row in candidates.items():
        sb = row["stopband_3p3_3p7"]
        ep = row["edge_points"]
        print(
            f"{cid:22s} | SB: S21={sb['max_s21_db']:6.2f} S11={sb['max_s11_db']:6.2f}(m={sb['s11_margin_vs_neg15_db']:+5.2f}) "
            f"S22={sb['max_s22_db']:6.2f}(m={sb['s22_margin_vs_neg15_db']:+5.2f}) A={sb['min_a1_pct']:5.1f}%/{sb['min_a2_pct']:5.1f}% | "
            f"PB IL: L={row['passband_lower_max_il_db']:5.3f}(@{row['passband_lower_max_il_freq_ghz']:.1f}) "
            f"U={row['passband_upper_max_il_db']:5.3f}(@{row['passband_upper_max_il_freq_ghz']:.1f}) | "
            f"2.8={ep['2.8G']['il_db']:.2f}(ML={ep['2.8G']['ml1_db']:.2f}+DL={ep['2.8G']['dl1_db']:.2f}, R={ep['2.8G']['p_resistor_circuit_pct']:.1f}%) "
            f"4.2={ep['4.2G']['il_db']:.2f}(ML={ep['4.2G']['ml1_db']:.2f}+DL={ep['4.2G']['dl1_db']:.2f}, R={ep['4.2G']['p_resistor_circuit_pct']:.1f}%) | "
            f"PVS={row['predicted_pvs']:.5f} PASS={row['predicted_all_pass']} L4={row['l4_dfm']['classification']}"
        )
    print(f"[SAVED] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
