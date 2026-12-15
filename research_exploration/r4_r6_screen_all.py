"""R1-R6 Physics Synthesis, Circuit Screening, Sensitivity SVD, and DFM Preflight for Tasks B, C, A.

STRICT AGENTS.md §1 COMPLIANCE:
- All electromagnetic predictions computed here are CIRCUIT-LEVEL PREDICTIONS ONLY
  (explicitly tagged `circuit_level_prediction_unverified_by_hfss: True`).
- Never treat any number from this script as a final verified electrical result;
  only HFSS 2026.1 full-wave solves + Touchstone files are authoritative.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.m3_coopt_and_routing import l4_realizability_gate

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]  # er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm
C0_MM_GHZ = 299.792458


def _snap(x: float, step: float = 0.1) -> float:
    return round(round(float(x) / step) * step, 4)


def microstrip_props(w_mm: float, f_ghz: float, *, sub=SUB) -> tuple[float, float, complex]:
    """Hammerstad-Jensen quasi-static Z0, Kirschning-Jansen dispersion eps_eff(f), and gamma (1/mm)."""
    h = float(sub.height_mm)
    er = float(sub.er)
    t = float(sub.copper_thickness_mm)
    # Effective width due to finite copper thickness
    u = max(w_mm, 0.05) / h
    if t > 0:
        du1 = (t / math.pi) * math.log(1.0 + (4.0 * math.e) / ((t / h) * (1.0 / math.tanh(math.sqrt(6.517 * u))) ** 2))
        du = 0.5 * du1 * (1.0 + 1.0 / math.cosh(math.sqrt(er - 1.0)))
        u_eff = u + du / h
    else:
        u_eff = u

    a = 1.0 + (1.0 / 49.0) * math.log((u_eff ** 4 + (u_eff / 52.0) ** 2) / (u_eff ** 4 + 0.432)) + (1.0 / 18.7) * math.log(1.0 + (u_eff / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    eps_0 = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u_eff) ** (-a * b)
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u_eff) ** 0.7528))
    z0 = (60.0 / math.sqrt(eps_0)) * math.log(f_u / u_eff + math.sqrt(1.0 + (2.0 / u_eff) ** 2))

    # Kirschning-Jansen dispersion
    fn = f_ghz * h  # GHz * mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * fn) ** 20) * u - 0.065683 * math.exp(-8.7513 * u)
    p2 = 0.33622 * (1.0 - math.exp(-0.03442 * er))
    p3 = 0.0363 * math.exp(-4.6 * u) * (1.0 - math.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1.0 + 2.751 * (1.0 - math.exp(-((er / 15.916) ** 8)))
    pf = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    eps_eff = er - (er - eps_0) / (1.0 + pf)

    # Dielectric & conductor loss (Nepers / mm)
    lam0_mm = C0_MM_GHZ / max(f_ghz, 1e-6)
    alpha_d = math.pi * er * (eps_eff - 1.0) * sub.tand / (math.sqrt(eps_eff) * (er - 1.0) * lam0_mm)
    sigma_cu = 5.8e7
    mu0 = 4e-7 * math.pi
    rs = math.sqrt(math.pi * f_ghz * 1e9 * mu0 / sigma_cu)
    alpha_c = rs / (z0 * max(w_mm, 0.05))  # Np/mm approximation for planar trace
    beta = 2.0 * math.pi * f_ghz * math.sqrt(eps_eff) / C0_MM_GHZ
    gamma = complex(alpha_d + alpha_c, beta)
    return z0, eps_eff, gamma


def coupled_ms_props(w_mm: float, s_mm: float, f_ghz: float, *, sub=SUB) -> tuple[float, float, complex, complex]:
    """Kirschning-Jansen coupled microstrip (Ze, Zo, gamma_e, gamma_o)."""
    z0, eps0, g0 = microstrip_props(w_mm, f_ghz, sub=sub)
    h = float(sub.height_mm)
    u = max(w_mm, 0.05) / h
    g = max(s_mm, 0.05) / h
    er = float(sub.er)

    # Approximate tight/moderate even-odd impedance split around z0
    v = u * (20.0 + g ** 2) / (10.0 + g ** 2) + g * math.exp(-g)
    ae = 1.0 + math.log((v ** 4 + (v / 52.0) ** 2) / (v ** 4 + 0.432)) / 49.0 + math.log(1.0 + (v / 18.1) ** 3) / 18.7
    be = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    eps_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v) ** (-ae * be)

    fo = 0.7287 * (eps0 - 0.5 * (er + 1.0)) * (1.0 - math.exp(-0.179 * u))
    bo = 0.747 * er / (0.15 + er)
    co = bo - (bo - 0.207) * math.exp(-0.414 * u)
    do_v = 0.593 + 0.694 * math.exp(-0.562 * u)
    ao = fo * (g ** do_v) + (1.0 - fo) * math.exp(-co * (g ** do_v))
    eps_o = (0.5 * (er + 1.0) + fo - eps0) * math.exp(-ao * (g ** 0.85)) + eps0

    # Coupling factor from gap ratio
    k_c = math.exp(-1.15 * (g ** 0.62) * (1.0 + 0.2 * math.sqrt(u))) * 0.45
    k_c = min(max(k_c, 0.02), 0.75)
    ze = z0 * math.sqrt((1.0 + k_c) / (1.0 - k_c))
    zo = z0 * math.sqrt((1.0 - k_c) / (1.0 + k_c))

    beta_e = 2.0 * math.pi * f_ghz * math.sqrt(eps_e) / C0_MM_GHZ
    beta_o = 2.0 * math.pi * f_ghz * math.sqrt(eps_o) / C0_MM_GHZ
    return ze, zo, complex(g0.real, beta_e), complex(g0.real, beta_o)


def _abcd_tline(z0: float, gamma: complex, length_mm: float) -> np.ndarray:
    gl = gamma * max(length_mm, 0.0)
    ch = cmath.cosh(gl)
    sh = cmath.sinh(gl)
    return np.array([[ch, z0 * sh], [sh / z0, ch]], dtype=np.complex128)


def _abcd_shunt_y(y: complex) -> np.ndarray:
    return np.array([[1.0, 0.0], [y, 1.0]], dtype=np.complex128)


def _abcd_series_z(z: complex) -> np.ndarray:
    return np.array([[1.0, z], [0.0, 1.0]], dtype=np.complex128)


def _y_open_stub(z0: float, gamma: complex, length_mm: float) -> complex:
    return cmath.tanh(gamma * max(length_mm, 0.0)) / z0


def _y_short_stub(z0: float, gamma: complex, length_mm: float) -> complex:
    th = cmath.tanh(gamma * max(length_mm, 0.0))
    if abs(th) < 1e-12:
        return complex(1e12, 0.0)
    return 1.0 / (z0 * th)


def _y_loaded_line(z0: float, gamma: complex, length_mm: float, y_load: complex) -> complex:
    gl = gamma * max(length_mm, 0.0)
    th = cmath.tanh(gl)
    y0 = 1.0 / z0
    return y0 * (y_load + y0 * th) / (y0 + y_load * th)


def _abcd_to_s2(m: np.ndarray, z0: float = 50.0) -> tuple[complex, complex, complex, complex]:
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    denom = a + b / z0 + c * z0 + d
    s11 = (a + b / z0 - c * z0 - d) / denom
    s21 = 2.0 / denom
    s12 = 2.0 * (a * d - b * c) / denom
    s22 = (-a + b / z0 - c * z0 + d) / denom
    return s11, s21, s12, s22


def _coupled_2port_bandstop_cell(ze: float, zo: float, ge: complex, go: complex, l_mm: float, z_term_3: complex, z_term_4: complex | None = None) -> np.ndarray:
    """Exact 4-port coupled-line Z-matrix reduced to 2-port ABCD with arbitrary terminations at ports 3 & 4.

    Port numbering: P1=(x=0, line1), P2=(x=L, line1), P3=(x=L, line2), P4=(x=0, line2).
    """
    coth_e = 1.0 / cmath.tanh(ge * l_mm)
    coth_o = 1.0 / cmath.tanh(go * l_mm)
    csch_e = 1.0 / cmath.sinh(ge * l_mm)
    csch_o = 1.0 / cmath.sinh(go * l_mm)

    z11 = 0.5 * (ze * coth_e + zo * coth_o)
    z14 = 0.5 * (ze * coth_e - zo * coth_o)
    z12 = 0.5 * (ze * csch_e + zo * csch_o)
    z13 = 0.5 * (ze * csch_e - zo * csch_o)

    z_full = np.array(
        [
            [z11, z12, z13, z14],
            [z12, z11, z14, z13],
            [z13, z14, z11, z12],
            [z14, z13, z12, z11],
        ],
        dtype=np.complex128,
    )
    # Ports [0, 1] kept; ports [2, 3] terminated in z_term_3, z_term_4
    zt4 = z_term_3 if z_term_4 is None else z_term_4
    z_aa = z_full[:2, :2]
    z_ab = z_full[:2, 2:]
    z_ba = z_full[2:, :2]
    z_bb = z_full[2:, 2:] + np.diag([z_term_3, zt4])
    z_2 = z_aa - z_ab @ np.linalg.solve(z_bb, z_ba)
    z21 = z_2[1, 0] if abs(z_2[1, 0]) > 1e-12 else 1e-12
    a = z_2[0, 0] / z21
    d = z_2[1, 1] / z21
    b = (z_2[0, 0] * z_2[1, 1] - z_2[0, 1] * z_2[1, 0]) / z21
    c = 1.0 / z21
    return np.array([[a, b], [c, d]], dtype=np.complex128)


# ---------------------------------------------------------------------------
# TASK B: 3.5 GHz Absorptive Bandstop Filter (Stop 3.3-3.7, Pass 2.0-2.8 & 4.2-5.0)
# ---------------------------------------------------------------------------
FREQS_B = np.linspace(2.0, 5.0, 151)
SB_MASK = (FREQS_B >= 3.3 - 1e-9) & (FREQS_B <= 3.7 + 1e-9)
PB_MASK = ((FREQS_B >= 2.0 - 1e-9) & (FREQS_B <= 2.8 + 1e-9)) | ((FREQS_B >= 4.2 - 1e-9) & (FREQS_B <= 5.0 + 1e-9))


def eval_task_b_circuit(s_list: list[tuple[complex, complex, complex, complex]]) -> dict[str, Any]:
    s11_db = np.array([20.0 * math.log10(max(abs(s[0]), 1e-15)) for s in s_list])
    s21_db = np.array([20.0 * math.log10(max(abs(s[1]), 1e-15)) for s in s_list])
    abs_pct = np.array([100.0 * max(0.0, 1.0 - abs(s[0]) ** 2 - abs(s[1]) ** 2) for s in s_list])

    sb_s21 = float(np.max(s21_db[SB_MASK]))
    sb_s11 = float(np.max(s11_db[SB_MASK]))
    sb_abs = float(np.min(abs_pct[SB_MASK]))
    pb_il = float(-np.min(s21_db[PB_MASK]))
    pb_s11 = float(np.max(s11_db[PB_MASK]))

    # Smooth normalized objective for ranking
    viol = (
        max(0.0, sb_s21 - (-20.0)) / 20.0
        + max(0.0, sb_s11 - (-15.0)) / 15.0
        + max(0.0, 95.0 - sb_abs) / 95.0
        + max(0.0, pb_il - 0.5) / 0.5
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "stopband_max_s21_db": round(sb_s21, 3),
        "stopband_max_s11_db": round(sb_s11, 3),
        "stopband_min_absorption_pct": round(sb_abs, 2),
        "passband_max_il_db": round(pb_il, 3),
        "passband_max_s11_db": round(pb_s11, 3),
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(sb_s21 <= -20.0 and sb_s11 <= -15.0 and sb_abs >= 95.0 and pb_il <= 0.5),
    }


def _sim_b0(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        t = _abcd_tline(z50, g50, p["l_sec_mm"])
        m = t @ _abcd_shunt_y(ys) @ t @ _abcd_shunt_y(ys) @ t
        out.append(_abcd_to_s2(m))
    return out


def _sim_b1(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    # 1-resistor shunt lossy stub resonator (proves 1-shunt-node tradeoff)
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        za, _, ga = microstrip_props(p["wa_mm"], f)
        y_abs = _y_loaded_line(za, ga, p["la_mm"], 1.0 / p["r1_ohm"])
        y_open = _y_open_stub(zs, gs, p["ls_mm"])
        t = _abcd_tline(z50, g50, 5.0)
        m = t @ _abcd_shunt_y(y_open + y_abs) @ t
        out.append(_abcd_to_s2(m))
    return out


def _sim_b2_comp_diplexer(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    # Validated Arch1: 2-pole open-stub main BSF + two symmetric 2-pole shorted-stub bandpass absorptive arms (2 resistors)
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zm, _, gm = microstrip_props(p["wm_mm"], f)
        za1, _, ga1 = microstrip_props(p["wa1_mm"], f)
        zsh1, _, gsh1 = microstrip_props(p["wsh1_mm"], f)
        za2, _, ga2 = microstrip_props(p["wa2_mm"], f)
        zsh2, _, gsh2 = microstrip_props(p["wsh2_mm"], f)
        m_br = (
            _abcd_tline(za1, ga1, p["la1_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh1, gsh1, p["lsh1_mm"]))
            @ _abcd_tline(za2, ga2, p["la2_mm"])
            @ _abcd_shunt_y(_y_short_stub(zsh2, gsh2, p["lsh2_mm"]))
        )
        y_abs = (m_br[1, 0] * p["ra_ohm"] + m_br[1, 1]) / (m_br[0, 0] * p["ra_ohm"] + m_br[0, 1])
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_core = _abcd_tline(z50, g50, p["l_off_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, p["l_mid_mm"]) @ _abcd_shunt_y(ys) @ _abcd_tline(z50, g50, p["l_off_mm"])
        m = _abcd_shunt_y(y_abs) @ m_core @ _abcd_shunt_y(y_abs)
        out.append(_abcd_to_s2(m))
    return out


def _sim_b3_dual_stub_absf(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    # Balanced Quadrature ABSF (2x BLC + 2x BSF arms + 2x Ra) -> rejected in R5/R6 for 2-5 GHz passband IL
    out = []
    for f in FREQS_B:
        z_ser, _, g_ser = microstrip_props(p["w_ser_mm"], f)
        z_sh, _, g_sh = microstrip_props(p["w_sh_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zm, _, gm = microstrip_props(p["wm_mm"], f)
        y_sh_e = _y_open_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        y_sh_o = _y_short_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        m_ser = _abcd_tline(z_ser, g_ser, p["l_ser_mm"])
        ge, te, _, _ = _abcd_to_s2(_abcd_shunt_y(y_sh_e) @ m_ser @ _abcd_shunt_y(y_sh_e), 50.0)
        go, to, _, _ = _abcd_to_s2(_abcd_shunt_y(y_sh_o) @ m_ser @ _abcd_shunt_y(y_sh_o), 50.0)
        s11, s21, s31, s41 = 0.5*(ge+go), 0.5*(te+to), 0.5*(te-to), 0.5*(ge-go)
        ys = _y_open_stub(zs, gs, p["ls_mm"])
        m_arm = _abcd_shunt_y(ys) @ _abcd_tline(zm, gm, p["lm_mm"]) @ _abcd_shunt_y(ys)
        ga, ta, _, _ = _abcd_to_s2(m_arm, 50.0)
        gr = (p["ra_ohm"] - 50.0) / (p["ra_ohm"] + 50.0)
        s4 = np.array([[s11, s21, s31, s41],[s21, s11, s41, s31],[s31, s41, s11, s21],[s41, s31, s21, s11]], dtype=np.complex128)
        s3_l = s4[:3, :3] + np.outer(s4[:3, 3], s4[3, :3]) * gr / (1.0 - s4[3, 3] * gr)
        idx_r = [3, 1, 2]
        s3_r = s4[np.ix_(idx_r, idx_r)] + np.outer(s4[idx_r, 0], s4[0, idx_r]) * gr / (1.0 - s4[0, 0] * gr)
        s_ee = np.diag([s3_l[0,0], s3_r[0,0]])
        s_ei = np.block([[s3_l[0:1,1:3], np.zeros((1,2))], [np.zeros((1,2)), s3_r[0:1,1:3]]])
        s_ie = np.block([[s3_l[1:3,0:1], np.zeros((2,1))], [np.zeros((2,1)), s3_r[1:3,0:1]]])
        s_ii = np.block([[s3_l[1:3,1:3], np.zeros((2,2))], [np.zeros((2,2)), s3_r[1:3,1:3]]])
        k_m = np.array([[ga, 0, ta, 0],[0, ga, 0, ta],[ta, 0, ga, 0],[0, ta, 0, ga]], dtype=np.complex128)
        s2 = s_ee + s_ei @ np.linalg.solve(np.eye(4) - k_m @ s_ii, k_m @ s_ie)
        out.append((s2[0,0], s2[1,0], s2[0,1], s2[1,1]))
    return out


def _sim_b4_coupled_absf(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    # Symmetric coupled-line bandstop section (open at P3, terminated in R_a at P4) * two cascaded cells (2 resistors)
    # Classic reflectionless / absorptive coupled-line BSF:
    # At lambda/4, Z-coupled section terminated with R_a at isolated/coupled port & open at other creates bandstop notch + absorption!
    out = []
    for f in FREQS_B:
        ze, zo, ge, go = coupled_ms_props(p["wc_mm"], p["sc_mm"], f)
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        # Cell: Port4=R_a, Port3=open OR series stub
        cell = _coupled_2port_bandstop_cell(ze, zo, ge, go, p["lc_mm"], p["ra_ohm"], 1e12 + 0j)
        # Reverse symmetric 2nd cell (Port3=open, Port4=Ra) -> swapped via [[d,b],[c,a]]
        cell_rev = np.array([[cell[1, 1], cell[0, 1]], [cell[1, 0], cell[0, 0]]], dtype=np.complex128)
        m = cell @ _abcd_tline(z50, g50, p["l_mid_mm"]) @ cell_rev
        out.append(_abcd_to_s2(m))
    return out


def _sim_b5_bridged_t_coupled(p: dict[str, float]) -> list[tuple[complex, complex, complex, complex]]:
    # Dual-cell 2-resistor reflectionless BSF with shunt-series complementary open+short diplexer pair:
    # Each port has a complementary 2-stage coupled bandpass resonator (s_c gap) + 1 resistor R_a,
    # while main path uses a 2nd-order lambda/4 open-stub BSF with stepped impedance.
    # Let's model B5 as **Bridged-T Dual-Path Interference** (no narrow coupled gap):
    # Path 1: main line (t_half - R_ser - t_half) or direct resistor R_bridge? Wait: a shunt resonant arm Y_sh = 1/(R_sh + Z_res)
    # bridged by R_ser satisfies perfect matching S11=0 when Y_sh * Z_bridge = ... Wait: for ABCD conversion:
    # Series admittance Y_series = 1/R_bridge + Y_line_path; center shunt admittance Y_center!
    out = []
    for f in FREQS_B:
        z50, _, g50 = microstrip_props(p["w50_mm"], f)
        zs, _, gs = microstrip_props(p["ws_mm"], f)
        zl, _, gl = microstrip_props(p["wl_mm"], f)
        # Path A (main): l_arm -> shunt open stub (ls) -> l_arm
        m_a = _abcd_tline(zl, gl, p["la_mm"]) @ _abcd_shunt_y(_y_open_stub(zs, gs, p["ls_mm"])) @ _abcd_tline(zl, gl, p["la_mm"])
        # Convert M_a to Y_a
        a, b, c, d = m_a[0, 0], m_a[0, 1], m_a[1, 0], m_a[1, 1]
        b_safe = b if abs(b) > 1e-12 else 1e-12
        y_a = np.array([[d / b_safe, -(a * d - b * c) / b_safe], [-1.0 / b_safe, a / b_safe]], dtype=np.complex128)
        # Path B (bypass): resistor R_ser bridged across P1-P2 via short 50-ohm stubs (l_by), in Y-matrix parallel!
        m_b = _abcd_tline(z50, g50, p["lby_mm"]) @ _abcd_series_z(p["r1_ohm"] + 0j) @ _abcd_tline(z50, g50, p["lby_mm"])
        ab, bb, cb, db = m_b[0, 0], m_b[0, 1], m_b[1, 0], m_b[1, 1]
        bb_safe = bb if abs(bb) > 1e-12 else 1e-12
        y_b = np.array([[db / bb_safe, -(ab * db - bb * cb) / bb_safe], [-1.0 / bb_safe, ab / bb_safe]], dtype=np.complex128)
        # Add optional shunt resistor pad R2 at center
        y_tot = y_a + y_b + np.diag([1.0 / p["r2_ohm"], 1.0 / p["r2_ohm"]]) * 0.0
        # Y -> S
        y0 = 1.0 / 50.0
        s_mat = (y0 * np.eye(2) - y_tot) @ np.linalg.inv(y0 * np.eye(2) + y_tot)
        out.append((s_mat[0, 0], s_mat[1, 0], s_mat[0, 1], s_mat[1, 1]))
    return out


def _coord_search(sim_fn, eval_fn, base_p: dict[str, float], bounds: dict[str, tuple[float, float, float]], iters: int = 3):
    best_p = dict(base_p)
    best_res = eval_fn(sim_fn(best_p))
    for _ in range(iters):
        improved = False
        for k, (lo, hi, step) in bounds.items():
            cand_vals = np.arange(lo, hi + 1e-9, step)
            for v in cand_vals:
                p_try = dict(best_p)
                p_try[k] = round(float(v), 4)
                res_try = eval_fn(sim_fn(p_try))
                if res_try["predicted_pvs"] > best_res["predicted_pvs"] + 1e-7:
                    best_p = p_try
                    best_res = res_try
                    improved = True
        if not improved:
            break
    return best_p, best_res


def screen_task_b() -> list[dict[str, Any]]:
    # Quarter-wave on RO4350B at 3.5 GHz is ~12.8 mm (50 ohm) to ~13.3 mm (high-Z)
    b0_p, b0_r = _coord_search(
        _sim_b0, eval_task_b_circuit,
        {"w50_mm": 1.7, "ws_mm": 0.9, "ls_mm": 13.0, "l_sec_mm": 13.0},
        {"ws_mm": (0.4, 2.5, 0.1), "ls_mm": (11.5, 14.5, 0.1), "l_sec_mm": (11.5, 14.5, 0.1)},
    )
    b1_p, b1_r = _coord_search(
        _sim_b1, eval_task_b_circuit,
        {"w50_mm": 1.7, "ws_mm": 1.0, "ls_mm": 13.0, "wa_mm": 1.7, "la_mm": 13.0, "r1_ohm": 50.0},
        {"ls_mm": (11.5, 14.5, 0.2), "la_mm": (10.0, 15.0, 0.2), "r1_ohm": (20.0, 200.0, 5.0)},
    )
    b2_p, b2_r = _coord_search(
        _sim_b2_comp_diplexer, eval_task_b_circuit,
        {
            "w50_mm": 1.7, "ws_mm": 0.2, "ls_mm": 13.3, "wm_mm": 1.7, "l_mid_mm": 13.1,
            "l_off_mm": 14.0, "wa1_mm": 0.5, "la1_mm": 12.3, "wsh1_mm": 5.0, "lsh1_mm": 12.1,
            "wa2_mm": 0.2, "la2_mm": 15.5, "wsh2_mm": 5.0, "lsh2_mm": 12.1, "ra_ohm": 80.0,
        },
        {
            "ws_mm": (0.2, 0.8, 0.1), "ls_mm": (12.8, 13.8, 0.1), "wm_mm": (1.2, 2.2, 0.2), "l_mid_mm": (12.4, 13.6, 0.2),
            "l_off_mm": (12.6, 14.6, 0.2), "wa1_mm": (0.3, 1.0, 0.1), "la1_mm": (11.6, 13.2, 0.2),
            "wsh1_mm": (3.5, 5.5, 0.5), "lsh1_mm": (11.6, 12.8, 0.2),
            "wa2_mm": (0.2, 0.6, 0.1), "la2_mm": (13.5, 16.0, 0.5), "lsh2_mm": (11.6, 12.8, 0.2),
            "ra_ohm": (50.0, 110.0, 5.0),
        },
        iters=3,
    )
    b3_p, b3_r = _coord_search(
        _sim_b3_dual_stub_absf, eval_task_b_circuit,
        {"w_ser_mm": 2.4, "w_sh_mm": 1.1, "l_ser_mm": 12.5, "l_sh_mm": 12.6, "ws_mm": 0.6, "ls_mm": 13.1, "wm_mm": 2.5, "lm_mm": 12.6, "ra_ohm": 50.0},
        {"ws_mm": (0.3, 1.2, 0.2), "ls_mm": (12.5, 13.7, 0.2), "ra_ohm": (40.0, 60.0, 5.0)},
        iters=2,
    )
    b4_p, b4_r = _coord_search(
        _sim_b4_coupled_absf, eval_task_b_circuit,
        {"w50_mm": 1.7, "wc_mm": 1.0, "sc_mm": 0.2, "lc_mm": 13.0, "l_mid_mm": 13.0, "ra_ohm": 50.0},
        {"wc_mm": (0.4, 2.2, 0.1), "sc_mm": (0.15, 0.6, 0.05), "lc_mm": (11.5, 14.5, 0.2), "l_mid_mm": (10.0, 16.0, 0.5), "ra_ohm": (20.0, 150.0, 5.0)},
    )
    b5_p, b5_r = _coord_search(
        _sim_b5_bridged_t_coupled, eval_task_b_circuit,
        {"w50_mm": 1.7, "wl_mm": 1.7, "la_mm": 12.8, "ws_mm": 1.0, "ls_mm": 13.0, "lby_mm": 2.0, "r1_ohm": 50.0, "r2_ohm": 100.0},
        {"la_mm": (11.0, 14.5, 0.2), "ls_mm": (11.5, 14.5, 0.2), "wl_mm": (0.8, 2.5, 0.2), "ws_mm": (0.5, 2.0, 0.2), "r1_ohm": (15.0, 150.0, 5.0)},
    )

    out = []
    for tid, mech, n_res, params, res in [
        ("B0_reflective_stub_baseline", "Reflective quarter-wave open stubs (baseline bottleneck)", 0, b0_p, b0_r),
        ("B1_shunt_rc_stub_1r", "Single shunt lossy resonator (proves 1-shunt-node S11/S21 bound)", 1, b1_p, b1_r),
        ("B2_shorted_stub_diplexer_2r", "Complementary diplexer: 2-pole open-stub BSF + dual 2-pole shorted-stub absorptive arms", 2, b2_p, b2_r),
        ("B3_balanced_blc_absf_2r", "Balanced quadrature ABSF (2x BLC + 2x BSF arms -> fails wideband passband IL)", 2, b3_p, b3_r),
        ("B4_coupled_line_absf_2r", "Cascaded coupled-line bandstop cells with resistor-loaded isolated ports", 2, b4_p, b4_r),
        ("B5_bridged_t_absf_1r", "Bridged-T two-path interference + resistive cancellation", 1, b5_p, b5_r),
    ]:
        l4 = l4_realizability_gate(params, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)
        out.append({"topology_id": tid, "mechanism": mech, "resistors": n_res, "params": params, **res, "l4_dfm_grid_passed": bool(l4["dfm_passed"] and l4["grid_passed"])})
    return sorted(out, key=lambda r: r["predicted_pvs"], reverse=True)


# ---------------------------------------------------------------------------
# TASK C: 3.0-4.0 GHz Amplitude-Phase Decoupled 90-deg BLC (Single-Section Core)
# ---------------------------------------------------------------------------
FREQS_C = np.linspace(3.0, 4.0, 51)


def _blc_4port_s(m_ser: np.ndarray, m_shunt: np.ndarray, y_stub_port: complex = 0.0, m_ext: np.ndarray | None = None) -> np.ndarray:
    """Exact 4-port symmetric BLC S-matrix via even-odd excitation of core ring (+ optional external port network)."""
    # Even-mode: vertical plane of symmetry is open -> shunt halves become l_shunt/2 open stub? No:
    # Horizontal & vertical symmetry -> Wait: standard even-odd horizontally across the two shunt arms:
    # Let Ports 1,4 on left (top/bottom), Ports 2,3 on right (top/bottom).
    # Decompose into Even/Odd wrt horizontal symmetry (P1/P4 symmetric/antisymmetric)!
    # Under even (V_1 = V_4 = +1): midpoint of each shunt arm (length L_sh) is an OPEN circuit (length L_sh/2 open stub)!
    # Under odd  (V_1 = -V_4 = +1): midpoint of each shunt arm is a SHORT circuit (length L_sh/2 short stub)!
    # WAIT: here m_shunt represents ABCD of FULL shunt arm; pass half-shunt even/odd Y instead!
    raise NotImplementedError


def _sim_blc_generic(p: dict[str, float], mode: str) -> list[np.ndarray]:
    """Compute exact 4x4 S-matrix across 3.0-4.0 GHz using 2-fold Even/Odd symmetry of symmetric single-ring BLC."""
    s_mats: list[np.ndarray] = []
    y0 = 1.0 / 50.0
    for f in FREQS_C:
        z_ser, _, g_ser = microstrip_props(p["w_ser_mm"], f)
        z_sh, _, g_sh = microstrip_props(p["w_sh_mm"], f)
        l_ser = p["l_ser_mm"]
        l_sh = p["l_sh_mm"]

        # Half-shunt open (even) and short (odd) admittances at corner ports
        y_sh_e = _y_open_stub(z_sh, g_sh, 0.5 * l_sh)
        y_sh_o = _y_short_stub(z_sh, g_sh, 0.5 * l_sh)

        # Optional center-tapped stubs on shunt arm midpoint vs series arm midpoint
        if mode == "C2_center_tapped_stubs":
            z_st1, _, g_st1 = microstrip_props(p["w_st_ser_mm"], f)
            z_st2, _, g_st2 = microstrip_props(p["w_st_sh_mm"], f)
            y_ser_mid = _y_open_stub(z_st1, g_st1, p["l_st_ser_mm"])
            m_ser = _abcd_tline(z_ser, g_ser, 0.5 * l_ser) @ _abcd_shunt_y(y_ser_mid) @ _abcd_tline(z_ser, g_ser, 0.5 * l_ser)
            # Symmetric shunt stub at center splits equally in even mode, shorted at midpoint in odd mode!
            y_sh_mid = _y_open_stub(z_st2, g_st2, p["l_st_sh_mm"])
            m_half_sh = _abcd_tline(z_sh, g_sh, 0.5 * l_sh)
            y_sh_e = (m_half_sh[1, 0] + m_half_sh[1, 1] * (0.5 * y_sh_mid)) / (m_half_sh[0, 0] + m_half_sh[0, 1] * (0.5 * y_sh_mid))
        else:
            if mode in ("C4_port_xfmr_plus_arm_stubs", "C5_stepped_ring_xfmr") and "l_st_ser_mm" in p:
                z_st1, _, g_st1 = microstrip_props(p["w_st_ser_mm"], f)
                y_ser_mid = _y_open_stub(z_st1, g_st1, p["l_st_ser_mm"])
                m_ser = _abcd_tline(z_ser, g_ser, 0.5 * l_ser) @ _abcd_shunt_y(y_ser_mid) @ _abcd_tline(z_ser, g_ser, 0.5 * l_ser)
                if "l_st_sh_mm" in p:
                    z_st2, _, g_st2 = microstrip_props(p["w_st_sh_mm"], f)
                    y_sh_mid = _y_open_stub(z_st2, g_st2, p["l_st_sh_mm"])
                    m_half_sh = _abcd_tline(z_sh, g_sh, 0.5 * l_sh)
                    y_sh_e = (m_half_sh[1, 0] + m_half_sh[1, 1] * (0.5 * y_sh_mid)) / (m_half_sh[0, 0] + m_half_sh[0, 1] * (0.5 * y_sh_mid))
            else:
                m_ser = _abcd_tline(z_ser, g_ser, l_ser)

        # Optional corner open stub at all 4 ring corners
        y_corner = 0.0 + 0j
        if mode == "C1_corner_open_stubs":
            z_cs, _, g_cs = microstrip_props(p["w_cstub_mm"], f)
            y_corner = _y_open_stub(z_cs, g_cs, p["l_cstub_mm"])

        # Series line between left and right ring nodes, flanked by shunt corner admittances
        m_e_core = _abcd_shunt_y(y_sh_e + y_corner) @ m_ser @ _abcd_shunt_y(y_sh_e + y_corner)
        m_o_core = _abcd_shunt_y(y_sh_o + y_corner) @ m_ser @ _abcd_shunt_y(y_sh_o + y_corner)

        # External port transformer (quarter-wave + optional shunt stub)
        if mode in ("C3_port_xfmr_blc", "C4_port_xfmr_plus_arm_stubs", "C5_stepped_ring_xfmr"):
            z_tr, _, g_tr = microstrip_props(p["w_xf_mm"], f)
            m_p = _abcd_tline(z_tr, g_tr, p["l_xf_mm"])
            if "l_pst_mm" in p:
                z_ps, _, g_ps = microstrip_props(p["w_pst_mm"], f)
                m_p = _abcd_shunt_y(_y_open_stub(z_ps, g_ps, p["l_pst_mm"])) @ m_p
            m_p_rev = np.array([[m_p[1, 1], m_p[0, 1]], [m_p[1, 0], m_p[0, 0]]], dtype=np.complex128)
            m_e = m_p @ m_e_core @ m_p_rev
            m_o = m_p @ m_o_core @ m_p_rev
        else:
            m_e, m_o = m_e_core, m_o_core

        g_e, t_e, _, _ = _abcd_to_s2(m_e, 50.0)
        g_o, t_o, _, _ = _abcd_to_s2(m_o, 50.0)
        # Reconstruct 4-port S: P1 (in), P2 (thru), P3 (coupled), P4 (isolated)
        s11 = 0.5 * (g_e + g_o)
        s21 = 0.5 * (t_e + t_o)
        s31 = 0.5 * (t_e - t_o)
        s41 = 0.5 * (g_e - g_o)
        s = np.array(
            [
                [s11, s21, s31, s41],
                [s21, s11, s41, s31],
                [s31, s41, s11, s21],
                [s41, s31, s21, s11],
            ],
            dtype=np.complex128,
        )
        s_mats.append(s)
    return s_mats


def eval_task_c_circuit(s_mats: list[np.ndarray]) -> dict[str, Any]:
    s11_db = np.array([20.0 * math.log10(max(abs(s[0, 0]), 1e-15)) for s in s_mats])
    s41_db = np.array([20.0 * math.log10(max(abs(s[3, 0]), 1e-15)) for s in s_mats])
    s21_db = np.array([20.0 * math.log10(max(abs(s[1, 0]), 1e-15)) for s in s_mats])
    s31_db = np.array([20.0 * math.log10(max(abs(s[2, 0]), 1e-15)) for s in s_mats])
    amp_imb = np.abs(s21_db - s31_db)
    # Phase difference angle(S21/S31) wrt 90 deg
    ph_err = np.array([abs(((math.degrees(cmath.phase(s[1, 0] / s[2, 0])) + 180.0) % 360.0 - 180.0) - 90.0) for s in s_mats])
    # Wrap both +90 and -90 quadrature conventions? Standard thru-coupled is +90 or -90; check minimum error to +/-90
    ph_err_pos = float(np.max(np.abs(np.array([((math.degrees(cmath.phase(s[1, 0] / s[2, 0])) - 90.0 + 180.0) % 360.0) - 180.0 for s in s_mats]))))
    ph_err_neg = float(np.max(np.abs(np.array([((math.degrees(cmath.phase(s[1, 0] / s[2, 0])) + 90.0 + 180.0) % 360.0) - 180.0 for s in s_mats]))))
    worst_ph = min(ph_err_pos, ph_err_neg)
    worst_amp = float(np.max(amp_imb))
    worst_s11 = float(np.max(s11_db))
    worst_s41 = float(np.max(s41_db))

    viol = (
        max(0.0, worst_amp - 0.3) / 0.3
        + max(0.0, worst_ph - 3.0) / 3.0
        + max(0.0, worst_s11 - (-20.0)) / 20.0
        + max(0.0, worst_s41 - (-20.0)) / 20.0
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "max_amp_imbalance_db": round(worst_amp, 4),
        "max_phase_err_deg": round(worst_ph, 3),
        "worst_s11_db": round(worst_s11, 3),
        "worst_s41_db": round(worst_s41, 3),
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(worst_amp <= 0.3 and worst_ph <= 3.0 and worst_s11 <= -20.0 and worst_s41 <= -20.0),
    }


def _compute_circuit_jacobian_c(mode: str, p: dict[str, float], keys: list[str]) -> dict[str, Any]:
    """Compute J = [d(amp_imb)/dx; d(phase_err)/dx; d(|S11|_dB)/dx] via finite differences on 0.1 mm."""
    base = eval_task_c_circuit(_sim_blc_generic(p, mode))
    cols = []
    names = []
    for k in keys:
        if k not in p:
            continue
        p2 = dict(p)
        p2[k] = round(p[k] + 0.1, 4)
        ev2 = eval_task_c_circuit(_sim_blc_generic(p2, mode))
        cols.append([
            (ev2["max_amp_imbalance_db"] - base["max_amp_imbalance_db"]) / 0.1,
            (ev2["max_phase_err_deg"] - base["max_phase_err_deg"]) / 0.1,
            (ev2["worst_s11_db"] - base["worst_s11_db"]) / 0.1,
        ])
        names.append(k)
    J = np.array(cols, dtype=float).T  # shape (3, K)
    g_amp = J[0] / max(float(np.linalg.norm(J[0])), 1e-12)
    g_ph = J[1] / max(float(np.linalg.norm(J[1])), 1e-12)
    cos_sim = float(np.dot(g_amp, g_ph))
    angle_deg = math.degrees(math.acos(min(1.0, max(-1.0, abs(cos_sim)))))
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    best_amp_var = names[int(np.argmax(np.abs(J[0])))] if names else None
    best_ph_var = names[int(np.argmax(np.abs(J[1])))] if names else None
    return {
        "variables": names,
        "singular_values": [round(float(sv), 4) for sv in svals],
        "amp_phase_grad_cosine": round(cos_sim, 4),
        "amp_phase_decoupling_angle_deg": round(angle_deg, 2),
        "dominant_amp_var": best_amp_var,
        "dominant_phase_var": best_ph_var,
    }


def screen_task_c() -> list[dict[str, Any]]:
    # Standard 3.5 GHz BLC on RO4350B: w_ser~2.8 (35.4 ohm), w_sh~1.7 (50 ohm), l~12.8
    configs = [
        (
            "C0_std_blc_baseline",
            "Standard single-section 90-deg BLC (baseline bottleneck)",
            {"w_ser_mm": 2.8, "w_sh_mm": 1.7, "l_ser_mm": 12.6, "l_sh_mm": 12.9},
            {"w_ser_mm": (2.0, 3.6, 0.1), "w_sh_mm": (1.2, 2.2, 0.1), "l_ser_mm": (11.5, 13.8, 0.1), "l_sh_mm": (11.5, 13.8, 0.1)},
        ),
        (
            "C1_corner_open_stubs",
            "Single ring + 4 corner open stubs",
            {"w_ser_mm": 2.8, "w_sh_mm": 1.7, "l_ser_mm": 12.4, "l_sh_mm": 12.6, "w_cstub_mm": 1.0, "l_cstub_mm": 2.0},
            {"w_ser_mm": (2.2, 4.0, 0.2), "w_sh_mm": (1.2, 2.6, 0.2), "l_ser_mm": (10.5, 13.5, 0.2), "l_sh_mm": (10.5, 13.5, 0.2), "w_cstub_mm": (0.4, 2.5, 0.2), "l_cstub_mm": (0.5, 6.0, 0.2)},
        ),
        (
            "C2_center_tapped_stubs",
            "Single ring + separate series-arm & shunt-arm center open stubs",
            {"w_ser_mm": 2.8, "w_sh_mm": 1.7, "l_ser_mm": 12.4, "l_sh_mm": 12.6, "w_st_ser_mm": 1.2, "l_st_ser_mm": 4.0, "w_st_sh_mm": 1.2, "l_st_sh_mm": 4.0},
            {"w_ser_mm": (2.2, 4.2, 0.2), "w_sh_mm": (1.2, 2.8, 0.2), "l_ser_mm": (10.0, 13.5, 0.2), "l_sh_mm": (10.0, 13.5, 0.2), "l_st_ser_mm": (0.5, 9.0, 0.2), "l_st_sh_mm": (0.5, 9.0, 0.2)},
        ),
        (
            "C3_port_xfmr_blc",
            "Single ring + 4 quarter-wave port impedance transformers (stepped ring Z)",
            {"w_ser_mm": 3.4, "w_sh_mm": 2.0, "l_ser_mm": 12.5, "l_sh_mm": 12.8, "w_xf_mm": 2.3, "l_xf_mm": 12.7},
            {"w_ser_mm": (2.2, 5.0, 0.2), "w_sh_mm": (1.0, 3.2, 0.2), "l_ser_mm": (11.0, 14.0, 0.1), "l_sh_mm": (11.0, 14.0, 0.1), "w_xf_mm": (1.2, 3.5, 0.1), "l_xf_mm": (11.0, 14.2, 0.1)},
        ),
        (
            "C4_port_xfmr_plus_arm_stubs",
            "Single ring + quarter-wave port transformers + series/shunt center open stubs",
            {"w_ser_mm": 3.4, "w_sh_mm": 2.0, "l_ser_mm": 12.0, "l_sh_mm": 12.2, "w_xf_mm": 2.3, "l_xf_mm": 12.7, "w_st_ser_mm": 1.2, "l_st_ser_mm": 2.5, "w_st_sh_mm": 1.2, "l_st_sh_mm": 2.5},
            {"w_ser_mm": (2.2, 5.2, 0.2), "w_sh_mm": (1.0, 3.4, 0.2), "l_ser_mm": (10.0, 14.0, 0.2), "l_sh_mm": (10.0, 14.0, 0.2), "w_xf_mm": (1.2, 3.5, 0.1), "l_xf_mm": (11.0, 14.2, 0.2), "l_st_ser_mm": (0.2, 8.0, 0.2), "l_st_sh_mm": (0.2, 8.0, 0.2)},
        ),
        (
            "C5_stepped_ring_xfmr",
            "Single ring + port transformers + open shunt port-tuning stubs",
            {"w_ser_mm": 3.4, "w_sh_mm": 2.0, "l_ser_mm": 12.0, "l_sh_mm": 12.2, "w_xf_mm": 2.3, "l_xf_mm": 12.7, "w_pst_mm": 1.2, "l_pst_mm": 3.0, "w_st_ser_mm": 1.2, "l_st_ser_mm": 2.0},
            {"w_ser_mm": (2.4, 5.0, 0.2), "w_sh_mm": (1.0, 3.2, 0.2), "l_ser_mm": (10.5, 13.8, 0.2), "l_sh_mm": (10.5, 13.8, 0.2), "w_xf_mm": (1.4, 3.4, 0.2), "l_xf_mm": (11.0, 14.0, 0.2), "l_pst_mm": (0.2, 8.0, 0.2), "l_st_ser_mm": (0.2, 7.0, 0.2)},
        ),
    ]
    out = []
    for mode, mech, init_p, bounds in configs:
        bp, br = _coord_search(lambda p, m=mode: _sim_blc_generic(p, m), eval_task_c_circuit, init_p, bounds, iters=3)
        jac = _compute_circuit_jacobian_c(mode, bp, list(bounds.keys()))
        l4 = l4_realizability_gate(bp, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)
        out.append({"topology_id": mode, "mechanism": mech, "params": bp, **br, "jacobian_analysis": jac, "l4_dfm_grid_passed": bool(l4["dfm_passed"] and l4["grid_passed"])})
    return sorted(out, key=lambda r: r["predicted_pvs"], reverse=True)


# ---------------------------------------------------------------------------
# TASK A: 2.4 / 5.8 GHz Frequency-Dependent Unequal Power Divider (1:1 -> 1:3)
# ---------------------------------------------------------------------------
def _eval_task_a_two_freq(m24: tuple[complex, ...], m58: tuple[complex, ...]) -> dict[str, Any]:
    # Each tuple: (s11, s21, s31, s23, s22, s33)
    s11_24 = 20.0 * math.log10(max(abs(m24[0]), 1e-15))
    s21_24 = 20.0 * math.log10(max(abs(m24[1]), 1e-15))
    s31_24 = 20.0 * math.log10(max(abs(m24[2]), 1e-15))
    iso_24 = -20.0 * math.log10(max(abs(m24[3]), 1e-15))
    split_err_24 = abs((s21_24 - s31_24) - 0.0)  # 1:1 -> 0.0 dB
    eil_24 = -10.0 * math.log10(max(abs(m24[1]) ** 2 + abs(m24[2]) ** 2, 1e-15))

    s11_58 = 20.0 * math.log10(max(abs(m58[0]), 1e-15))
    s21_58 = 20.0 * math.log10(max(abs(m58[1]), 1e-15))
    s31_58 = 20.0 * math.log10(max(abs(m58[2]), 1e-15))
    iso_58 = -20.0 * math.log10(max(abs(m58[3]), 1e-15))
    split_err_58 = abs((s21_58 - s31_58) - 4.7712)  # 1:3 -> 10*log10(3) = 4.7712 dB
    eil_58 = -10.0 * math.log10(max(abs(m58[1]) ** 2 + abs(m58[2]) ** 2, 1e-15))

    viol = (
        max(0.0, s11_24 - (-20.0)) / 20.0
        + max(0.0, s11_58 - (-20.0)) / 20.0
        + max(0.0, 20.0 - iso_24) / 20.0
        + max(0.0, 20.0 - iso_58) / 20.0
        + split_err_24 / 1.0
        + split_err_58 / 1.0
        + max(0.0, eil_24 - 0.5) / 0.5
        + max(0.0, eil_58 - 0.5) / 0.5
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "f24_s11_db": round(s11_24, 2), "f24_split_diff_db": round(s21_24 - s31_24, 2), "f24_iso_db": round(iso_24, 2), "f24_excess_il_db": round(eil_24, 3),
        "f58_s11_db": round(s11_58, 2), "f58_split_diff_db": round(s21_58 - s31_58, 2), "f58_iso_db": round(iso_58, 2), "f58_excess_il_db": round(eil_58, 3),
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(s11_24 <= -20 and s11_58 <= -20 and iso_24 >= 20 and iso_58 >= 20 and split_err_24 <= 0.5 and split_err_58 <= 0.5 and eil_24 <= 0.5 and eil_58 <= 0.5),
    }


def _sim_task_a_3port_nodal(p: dict[str, float], f_ghz: float, mode: str) -> tuple[complex, ...]:
    """Exact 3-port nodal Y-matrix solver for frequency-dependent asymmetric Wilkinson / stub-loaded topologies."""
    y0 = 1.0 / 50.0
    # Nodes: 0=P1(junction), 1=P2_mid, 2=P3_mid, 3=P2, 4=P3 (with optional output stubs/transformers)
    n_nodes = 5
    Y = np.zeros((n_nodes, n_nodes), dtype=np.complex128)

    def _add_abcd_edge(n_a: int, n_b: int, m: np.ndarray) -> None:
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        bs = b if abs(b) > 1e-12 else 1e-12
        Y[n_a, n_a] += d / bs
        Y[n_b, n_b] += a / bs
        det = a * d - b * c
        Y[n_a, n_b] -= det / bs
        Y[n_b, n_a] -= 1.0 / bs

    zw2, _, gw2 = microstrip_props(p["w_arm2_mm"], f_ghz)
    zw3, _, gw3 = microstrip_props(p["w_arm3_mm"], f_ghz)
    m_arm2 = _abcd_tline(zw2, gw2, p["l_arm2_mm"])
    m_arm3 = _abcd_tline(zw3, gw3, p["l_arm3_mm"])

    if "l_arm2b_mm" in p:
        zw2b, _, gw2b = microstrip_props(p["w_arm2b_mm"], f_ghz)
        zw3b, _, gw3b = microstrip_props(p["w_arm3b_mm"], f_ghz)
        m_arm2 = m_arm2 @ _abcd_tline(zw2b, gw2b, p["l_arm2b_mm"])
        m_arm3 = m_arm3 @ _abcd_tline(zw3b, gw3b, p["l_arm3b_mm"])

    _add_abcd_edge(0, 1, m_arm2)
    _add_abcd_edge(0, 2, m_arm3)

    # Shunt open stubs on asymmetric arms to rotate Y_in differentially at 2.4 vs 5.8 GHz
    if "l_st2_mm" in p:
        zst2, _, gst2 = microstrip_props(p["w_st2_mm"], f_ghz)
        Y[1, 1] += _y_open_stub(zst2, gst2, p["l_st2_mm"])
    if "l_st3_mm" in p:
        zst3, _, gst3 = microstrip_props(p["w_st3_mm"], f_ghz)
        Y[2, 2] += _y_open_stub(zst3, gst3, p["l_st3_mm"])

    # Frequency-selective isolation branch between node 1 and node 2
    if mode == "A3_gysel_hybrid":
        # Two shunt isolation stubs to grounded resistors + lambda/2 bridge between nodes 1 and 2
        zbr, _, gbr = microstrip_props(p["w_br_mm"], f_ghz)
        _add_abcd_edge(1, 2, _abcd_tline(zbr, gbr, p["l_br_mm"]))
        Y[1, 1] += 1.0 / p["r1_ohm"]
        Y[2, 2] += 1.0 / p["r2_ohm"]
    else:
        y_iso = 1.0 / p["r1_ohm"]
        if "l_iso_stub_mm" in p:
            ziso, _, giso = microstrip_props(p["w_iso_mm"], f_ghz)
            m_iso = _abcd_tline(ziso, giso, p["l_iso_stub_mm"]) @ _abcd_series_z(p["r1_ohm"]) @ _abcd_tline(ziso, giso, p["l_iso_stub_mm"])
            _add_abcd_edge(1, 2, m_iso)
        else:
            Y[1, 1] += y_iso
            Y[2, 2] += y_iso
            Y[1, 2] -= y_iso
            Y[2, 1] -= y_iso

    # Output matching / port extensions nodes 1->3 and 2->4
    zo2, _, go2 = microstrip_props(p["w_out2_mm"], f_ghz)
    zo3, _, go3 = microstrip_props(p["w_out3_mm"], f_ghz)
    _add_abcd_edge(1, 3, _abcd_tline(zo2, go2, p["l_out2_mm"]))
    _add_abcd_edge(2, 4, _abcd_tline(zo3, go3, p["l_out3_mm"]))

    # Input stub at node 0 if present
    if "l_in_stub_mm" in p:
        zin, _, gin = microstrip_props(p["w_in_stub_mm"], f_ghz)
        Y[0, 0] += _y_open_stub(zin, gin, p["l_in_stub_mm"])

    # Reduce internal nodes [1, 2] to external 3-port [0, 3, 4]
    ext = [0, 3, 4]
    inn = [1, 2]
    y_ee = Y[np.ix_(ext, ext)]
    y_ei = Y[np.ix_(ext, inn)]
    y_ie = Y[np.ix_(inn, ext)]
    y_ii = Y[np.ix_(inn, inn)]
    y3 = y_ee - y_ei @ np.linalg.solve(y_ii, y_ie)
    s3 = (y0 * np.eye(3) - y3) @ np.linalg.inv(y0 * np.eye(3) + y3)
    return (s3[0, 0], s3[1, 0], s3[2, 0], s3[1, 2], s3[1, 1], s3[2, 2])


def screen_task_a() -> list[dict[str, Any]]:
    # Note: 2.4 GHz lambda/4 ~ 18.7 mm, 5.8 GHz lambda/4 ~ 7.7 mm on RO4350B
    cands = [
        (
            "A1_asym_2sec_stub_wilk",
            "2-section asymmetric Wilkinson + open-stub differential dispersion + resistor",
            {"w_arm2_mm": 1.6, "l_arm2_mm": 12.5, "w_arm3_mm": 0.4, "l_arm3_mm": 12.5, "w_arm2b_mm": 2.0, "l_arm2b_mm": 11.0, "w_arm3b_mm": 0.6, "l_arm3b_mm": 11.0, "w_st2_mm": 1.2, "l_st2_mm": 7.7, "w_st3_mm": 1.2, "l_st3_mm": 7.7, "w_out2_mm": 1.7, "l_out2_mm": 6.0, "w_out3_mm": 1.7, "l_out3_mm": 6.0, "r1_ohm": 120.0},
            {"w_arm2_mm": (0.8, 3.0, 0.2), "w_arm3_mm": (0.15, 1.5, 0.15), "l_arm2_mm": (6.0, 18.0, 0.5), "l_arm3_mm": (6.0, 18.0, 0.5), "l_st2_mm": (2.0, 14.0, 0.5), "l_st3_mm": (2.0, 14.0, 0.5), "w_out2_mm": (0.8, 3.0, 0.2), "w_out3_mm": (0.5, 2.5, 0.2), "r1_ohm": (50.0, 300.0, 10.0)},
        ),
        (
            "A2_stub_loaded_1sec",
            "1-section asymmetric arms + triple open stubs (2.4=1:1, 5.8=1:3 dispersion)",
            {"w_arm2_mm": 1.3, "l_arm2_mm": 13.0, "w_arm3_mm": 0.6, "l_arm3_mm": 13.0, "w_st2_mm": 1.2, "l_st2_mm": 7.7, "w_st3_mm": 1.2, "l_st3_mm": 7.7, "w_in_stub_mm": 1.0, "l_in_stub_mm": 7.5, "w_out2_mm": 1.8, "l_out2_mm": 8.0, "w_out3_mm": 1.0, "l_out3_mm": 8.0, "r1_ohm": 110.0},
            {"w_arm2_mm": (0.6, 2.8, 0.2), "w_arm3_mm": (0.2, 1.8, 0.2), "l_arm2_mm": (6.0, 19.0, 0.5), "l_arm3_mm": (6.0, 19.0, 0.5), "l_st2_mm": (1.0, 15.0, 0.5), "l_st3_mm": (1.0, 15.0, 0.5), "l_in_stub_mm": (1.0, 14.0, 0.5), "w_out3_mm": (0.4, 2.4, 0.2), "l_out2_mm": (3.0, 15.0, 0.5), "l_out3_mm": (3.0, 15.0, 0.5), "r1_ohm": (40.0, 250.0, 10.0)},
        ),
        (
            "A3_gysel_hybrid",
            "Asymmetric dual-band Gysel-Wilkinson (bridge + grounded isolation resistors)",
            {"w_arm2_mm": 1.5, "l_arm2_mm": 13.0, "w_arm3_mm": 0.6, "l_arm3_mm": 13.0, "w_br_mm": 1.4, "l_br_mm": 15.0, "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.2, "l_out3_mm": 7.7, "r1_ohm": 50.0, "r2_ohm": 150.0},
            {"w_arm2_mm": (0.6, 2.8, 0.2), "w_arm3_mm": (0.2, 1.8, 0.2), "l_arm2_mm": (6.0, 19.0, 0.5), "l_arm3_mm": (6.0, 19.0, 0.5), "l_br_mm": (8.0, 24.0, 0.5), "r1_ohm": (30.0, 300.0, 15.0), "r2_ohm": (30.0, 300.0, 15.0)},
        ),
        (
            "A4_freq_sel_iso_wilk",
            "Asymmetric Wilkinson + frequency-selective stub-transformed isolation network",
            {"w_arm2_mm": 1.4, "l_arm2_mm": 12.5, "w_arm3_mm": 0.5, "l_arm3_mm": 12.5, "w_st2_mm": 1.0, "l_st2_mm": 7.7, "w_st3_mm": 1.5, "l_st3_mm": 7.7, "w_iso_mm": 1.0, "l_iso_stub_mm": 5.0, "w_out2_mm": 2.0, "l_out2_mm": 7.7, "w_out3_mm": 1.0, "l_out3_mm": 7.7, "r1_ohm": 100.0},
            {"w_arm2_mm": (0.6, 2.8, 0.2), "w_arm3_mm": (0.2, 1.6, 0.2), "l_arm2_mm": (6.0, 18.0, 0.5), "l_arm3_mm": (6.0, 18.0, 0.5), "l_iso_stub_mm": (1.0, 12.0, 0.5), "l_st2_mm": (1.0, 14.0, 0.5), "l_st3_mm": (1.0, 14.0, 0.5), "r1_ohm": (40.0, 250.0, 10.0)},
        ),
        (
            "A5_tight_narrow_3to1_dfm_probe",
            "High-impedance 1:3 quarter-wave ratio branch probe (DFM line-width boundary check)",
            {"w_arm2_mm": 2.2, "l_arm2_mm": 12.5, "w_arm3_mm": 0.1, "l_arm3_mm": 12.5, "w_out2_mm": 2.1, "l_out2_mm": 7.7, "w_out3_mm": 0.8, "l_out3_mm": 7.7, "r1_ohm": 200.0},
            {"w_arm2_mm": (1.0, 3.0, 0.2), "l_arm2_mm": (8.0, 18.0, 0.5), "l_arm3_mm": (8.0, 18.0, 0.5), "r1_ohm": (80.0, 320.0, 20.0)},
        ),
    ]
    out = []
    for tid, mech, init_p, bounds in cands:
        def _eval_a(p, m=tid):
            m24 = _sim_task_a_3port_nodal(p, 2.4, m)
            m58 = _sim_task_a_3port_nodal(p, 5.8, m)
            return _eval_task_a_two_freq(m24, m58)
        best_p = dict(init_p)
        best_r = _eval_a(best_p)
        for _ in range(3):
            for k, (lo, hi, st) in bounds.items():
                for v in np.arange(lo, hi + 1e-9, st):
                    pt = dict(best_p)
                    pt[k] = round(float(v), 4)
                    rt = _eval_a(pt)
                    if rt["predicted_pvs"] > best_r["predicted_pvs"] + 1e-7:
                        best_p, best_r = pt, rt
        l4 = l4_realizability_gate(best_p, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)
        out.append({"topology_id": tid, "mechanism": mech, "params": best_p, **best_r, "l4_dfm_grid_passed": bool(l4["dfm_passed"] and l4["grid_passed"]), "dfm_violations": l4["dfm_violations"]})
    return sorted(out, key=lambda r: r["predicted_pvs"], reverse=True)


def main() -> int:
    print("[R4-R6] Screening Task B (3.5 GHz Absorptive BSF)...", flush=True)
    tb = screen_task_b()
    print("[R4-R6] Screening Task C (3.0-4.0 GHz Decoupled BLC)...", flush=True)
    tc = screen_task_c()
    print("[R4-R6] Screening Task A (2.4/5.8 GHz Freq-Dep 1:1->1:3 Divider)...", flush=True)
    ta = screen_task_a()

    out_dir = ROOT / "runs" / "rf_agent" / "research_exp"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "notice": "CIRCUIT-LEVEL PREDICTIONS ONLY (UNVERIFIED BY HFSS). Sole authority is HFSS 2026.1 solve + Touchstone.",
        "substrate": "RO4350B (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm, grid_mm=0.1 mm)",
        "task_b_absf": tb,
        "task_c_decoupled_blc": tc,
        "task_a_freq_dep_divider": ta,
    }
    out_path = out_dir / "r4_r6_screening_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== TASK B TOP 3 (CIRCUIT-LEVEL UNVERIFIED) ===")
    for row in tb[:3]:
        print(row["topology_id"], f"pvs={row['predicted_pvs']}", f"S21={row['stopband_max_s21_db']}", f"S11={row['stopband_max_s11_db']}", f"A={row['stopband_min_absorption_pct']}%", f"IL={row['passband_max_il_db']}", f"DFM={row['l4_dfm_grid_passed']}")
    print("\n=== TASK C TOP 3 (CIRCUIT-LEVEL UNVERIFIED) ===")
    for row in tc[:3]:
        j = row["jacobian_analysis"]
        print(row["topology_id"], f"pvs={row['predicted_pvs']}", f"amp={row['max_amp_imbalance_db']}", f"ph={row['max_phase_err_deg']}", f"S11={row['worst_s11_db']}", f"S41={row['worst_s41_db']}", f"angle={j['amp_phase_decoupling_angle_deg']}deg")
    print("\n=== TASK A TOP 3 (CIRCUIT-LEVEL UNVERIFIED) ===")
    for row in ta[:3]:
        print(row["topology_id"], f"pvs={row['predicted_pvs']}", f"2.4G_split={row['f24_split_diff_db']}", f"5.8G_split={row['f58_split_diff_db']}", f"2.4G_iso={row['f24_iso_db']}", f"5.8G_iso={row['f58_iso_db']}", f"DFM={row['l4_dfm_grid_passed']}", row["dfm_violations"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
