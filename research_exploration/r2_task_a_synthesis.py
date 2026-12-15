"""Round 2 Task A (2.4 GHz 1:1 -> 5.8 GHz 1:3 Frequency-Dependent Power Divider) Analytical Synthesis.

STRICT AGENTS.md §1 COMPLIANCE:
- All network predictions here are CIRCUIT-LEVEL PREDICTIONS ONLY
  (`circuit_level_prediction_unverified_by_hfss: True`).
- Uses exact 3-port nodal Y -> S matrix assembly and nonlinear least-squares solving of
  dual-band (2.4 GHz 1:1 & 5.8 GHz 1:3) match, split, and isolation constraints,
  followed by 0.1 mm grid snapping, passivity/reciprocity checks, and l4_realizability_gate.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from rf_agent.m5_m6_research import ResearchIdeaCard
from research_exploration.r4_r6_screen_all import (
    _abcd_shunt_y,
    _abcd_tline,
    _coupled_2port_bandstop_cell,
    _snap,
    _y_open_stub,
    _y_short_stub,
    microstrip_props,
)

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_a_r2"
F_LOW = 2.4
F_HIGH = 5.8


def _abcd_to_y(m: np.ndarray) -> np.ndarray:
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    b_safe = b if abs(b) > 1e-9 else 1e-9
    det = a * d - b * c
    return np.array([[d / b_safe, -det / b_safe], [-1.0 / b_safe, a / b_safe]], dtype=np.complex128)


def _assemble_3port_s(
    m_arm2: np.ndarray,
    m_arm3: np.ndarray,
    m_iso: np.ndarray,
    *,
    y_in_shunt: complex = 0.0 + 0j,
    y_out2_shunt: complex = 0.0 + 0j,
    y_out3_shunt: complex = 0.0 + 0j,
    m_in_feed: np.ndarray | None = None,
    m_out2: np.ndarray | None = None,
    m_out3: np.ndarray | None = None,
    z0: float = 50.0,
) -> np.ndarray:
    """Assemble exact 3-port S-matrix (P1=input, P2=out2, P3=out3) from internal arm & isolation 2-ports."""
    # Internal nodes before external port transformers (nodes n1, n2, n3)
    y2_a = _abcd_to_y(m_arm2)
    y3_a = _abcd_to_y(m_arm3)
    y_iso = _abcd_to_y(m_iso)

    y_core = np.zeros((3, 3), dtype=np.complex128)
    # Branch 1-2 (arm2)
    y_core[0, 0] += y2_a[0, 0] + y_in_shunt
    y_core[0, 1] += y2_a[0, 1]
    y_core[1, 0] += y2_a[1, 0]
    y_core[1, 1] += y2_a[1, 1] + y_out2_shunt
    # Branch 1-3 (arm3)
    y_core[0, 0] += y3_a[0, 0]
    y_core[0, 2] += y3_a[0, 1]
    y_core[2, 0] += y3_a[1, 0]
    y_core[2, 2] += y3_a[1, 1] + y_out3_shunt
    # Isolation 2-3
    y_core[1, 1] += y_iso[0, 0]
    y_core[1, 2] += y_iso[0, 1]
    y_core[2, 1] += y_iso[1, 0]
    y_core[2, 2] += y_iso[1, 1]

    y0 = 1.0 / z0
    s_core = np.linalg.solve(y0 * np.eye(3) + y_core, y0 * np.eye(3) - y_core)

    # Cascade optional external 2-port matching networks at P1, P2, P3 via Redheffer/cascade
    def _port_2s(m_net: np.ndarray | None) -> tuple[complex, complex, complex, complex]:
        if m_net is None:
            return 0j, 1 + 0j, 1 + 0j, 0j
        a, b, c, d = m_net[0, 0], m_net[0, 1], m_net[1, 0], m_net[1, 1]
        den = a + b / z0 + c * z0 + d
        return (a + b / z0 - c * z0 - d) / den, 2.0 / den, 2.0 * (a * d - b * c) / den, (-a + b / z0 - c * z0 + d) / den

    if m_in_feed is None and m_out2 is None and m_out3 is None:
        return s_core

    # Multiport external reflection/transmission matrices:
    # Port side (a_ext) <-> internal side (b_core), via 2-port [s_11, s_12; s_21, s_22] where side 1=ext, side 2=core
    p_nets = [_port_2s(m_in_feed), _port_2s(m_out2), _port_2s(m_out3)]
    s_ee = np.diag([pn[0] for pn in p_nets])
    s_ei = np.diag([pn[1] for pn in p_nets])
    s_ie = np.diag([pn[2] for pn in p_nets])
    s_ii = np.diag([pn[3] for pn in p_nets])
    return s_ee + s_ei @ s_core @ np.linalg.solve(np.eye(3) - s_ii @ s_core, s_ie)


def _sim_a1_2sec_asym(p: dict[str, float], f: float) -> np.ndarray:
    """A1: Two-section asymmetric stepped-impedance arms + stub-assisted isolation resistor."""
    z2a, _, g2a = microstrip_props(p["w_2a_mm"], f)
    z2b, _, g2b = microstrip_props(p["w_2b_mm"], f)
    z3a, _, g3a = microstrip_props(p["w_3a_mm"], f)
    z3b, _, g3b = microstrip_props(p["w_3b_mm"], f)
    z_is, _, g_is = microstrip_props(p["w_iso_mm"], f)
    z_o2, _, g_o2 = microstrip_props(p["w_out2_mm"], f)
    z_o3, _, g_o3 = microstrip_props(p["w_out3_mm"], f)
    z_in, _, g_in = microstrip_props(p["w_in_mm"], f)

    m2 = _abcd_tline(z2a, g2a, p["l_2a_mm"]) @ _abcd_tline(z2b, g2b, p["l_2b_mm"])
    m3 = _abcd_tline(z3a, g3a, p["l_3a_mm"]) @ _abcd_tline(z3b, g3b, p["l_3b_mm"])
    m_is = _abcd_tline(z_is, g_is, 0.5 * p["l_iso_mm"]) @ np.array([[1.0, p["r1_ohm"] + 0j], [0.0, 1.0]], dtype=np.complex128) @ _abcd_tline(z_is, g_is, 0.5 * p["l_iso_mm"])
    m_in = _abcd_tline(z_in, g_in, p["l_in_mm"])
    m_o2 = _abcd_tline(z_o2, g_o2, p["l_out2_mm"])
    m_o3 = _abcd_tline(z_o3, g_o3, p["l_out3_mm"])
    return _assemble_3port_s(m2, m3, m_is, m_in_feed=m_in, m_out2=m_o2, m_out3=m_o3)


def _sim_a2_t_pi_stub(p: dict[str, float], f: float) -> np.ndarray:
    """A2: Stub-loaded asymmetric T/Pi arms (center open stubs + freq-selective isolation stub)."""
    z2a, _, g2a = microstrip_props(p["w_2a_mm"], f)
    z2s, _, g2s = microstrip_props(p["w_st2_mm"], f)
    z3a, _, g3a = microstrip_props(p["w_3a_mm"], f)
    z3s, _, g3s = microstrip_props(p["w_st3_mm"], f)
    zis, _, gis = microstrip_props(p["w_iso_mm"], f)
    zo2, _, go2 = microstrip_props(p["w_out2_mm"], f)
    zo3, _, go3 = microstrip_props(p["w_out3_mm"], f)
    zin, _, gin = microstrip_props(p["w_in_st_mm"], f)

    m2 = _abcd_tline(z2a, g2a, p["l_2a_mm"]) @ _abcd_shunt_y(_y_open_stub(z2s, g2s, p["l_st2_mm"])) @ _abcd_tline(z2a, g2a, p["l_2b_mm"])
    m3 = _abcd_tline(z3a, g3a, p["l_3a_mm"]) @ _abcd_shunt_y(_y_open_stub(z3s, g3s, p["l_st3_mm"])) @ _abcd_tline(z3a, g3a, p["l_3b_mm"])
    # Series resistor flanked by two short microstrip bridges + center open stub for dual-band X=0 cancel
    z_res_arm = p["r1_ohm"] + 0j
    y_mid_st = _y_open_stub(zis, gis, p["l_iso_st_mm"])
    m_is = _abcd_tline(zis, gis, p["l_iso_mm"]) @ np.array([[1.0, z_res_arm], [0.0, 1.0]], dtype=np.complex128) @ _abcd_shunt_y(y_mid_st) @ _abcd_tline(zis, gis, p["l_iso_mm"])
    y_in_st = _y_open_stub(zin, gin, p["l_in_st_mm"])
    m_o2 = _abcd_tline(zo2, go2, p["l_out2_mm"])
    m_o3 = _abcd_tline(zo3, go3, p["l_out3_mm"])
    return _assemble_3port_s(m2, m3, m_is, y_in_shunt=y_in_st, m_out2=m_o2, m_out3=m_o3)


def _sim_a3_asym_coupled(p: dict[str, float], f: float) -> np.ndarray:
    """A3: Asymmetric coupled-line + open-stub loaded frequency-dependent divider."""
    from research_exploration.r4_r6_screen_all import coupled_ms_props

    ze2, zo2, ge2, go2 = coupled_ms_props(p["w_c2_mm"], p["s_c2_mm"], f)
    z3a, _, g3a = microstrip_props(p["w_3a_mm"], f)
    z_st, _, g_st = microstrip_props(p["w_st3_mm"], f)
    zis, _, gis = microstrip_props(p["w_iso_mm"], f)
    z_out2, _, g_out2 = microstrip_props(p["w_out2_mm"], f)
    z_out3, _, g_out3 = microstrip_props(p["w_out3_mm"], f)

    # Arm 2 uses coupled section with open ports 3 & 4 (acts as C-band bandpass / S-band dispersion!)
    m2 = _coupled_2port_bandstop_cell(ze2, zo2, ge2, go2, p["l_c2_mm"], 1e12 + 0j, 1e12 + 0j)
    m3 = _abcd_tline(z3a, g3a, p["l_3a_mm"]) @ _abcd_shunt_y(_y_open_stub(z_st, g_st, p["l_st3_mm"])) @ _abcd_tline(z3a, g3a, p["l_3b_mm"])
    m_is = _abcd_tline(zis, gis, 0.5 * p["l_iso_mm"]) @ np.array([[1.0, p["r1_ohm"] + 0j], [0.0, 1.0]], dtype=np.complex128) @ _abcd_tline(zis, gis, 0.5 * p["l_iso_mm"])
    return _assemble_3port_s(m2, m3, m_is, m_out2=_abcd_tline(z_out2, g_out2, p["l_out2_mm"]), m_out3=_abcd_tline(z_out3, g_out3, p["l_out3_mm"]))


def _sim_a4_freq_sel_iso(p: dict[str, float], f: float) -> np.ndarray:
    """A4: Dual-band asymmetric Wilkinson + 2-resistor/stub frequency-selective isolation network (Pi RLC-stub)."""
    z2a, _, g2a = microstrip_props(p["w_2a_mm"], f)
    z2b, _, g2b = microstrip_props(p["w_2b_mm"], f)
    z3a, _, g3a = microstrip_props(p["w_3a_mm"], f)
    z3b, _, g3b = microstrip_props(p["w_3b_mm"], f)
    zis, _, gis = microstrip_props(p["w_iso_mm"], f)
    zst, _, gst = microstrip_props(p["w_iso_st_mm"], f)
    z_2s, _, g_2s = microstrip_props(p["w_st2_mm"], f)
    z_o2, _, g_o2 = microstrip_props(p["w_out2_mm"], f)
    z_o3, _, g_o3 = microstrip_props(p["w_out3_mm"], f)

    # Arm 2 has frequency-selective shunt stub that loads Arm 2 selectively near 5.8 GHz
    m2 = _abcd_tline(z2a, g2a, p["l_2a_mm"]) @ _abcd_shunt_y(_y_open_stub(z_2s, g_2s, p["l_st2_mm"])) @ _abcd_tline(z2b, g2b, p["l_2b_mm"])
    m3 = _abcd_tline(z3a, g3a, p["l_3a_mm"]) @ _abcd_tline(z3b, g3b, p["l_3b_mm"])
    # Pi isolation network: R1 + R2 in series separated by open stub (tunes imaginary impedance across 2.4 & 5.8 GHz!)
    y_st_iso = _y_open_stub(zst, gst, p["l_iso_st_mm"])
    m_r1 = np.array([[1.0, p["r1_ohm"] + 0j], [0.0, 1.0]], dtype=np.complex128)
    m_r2 = np.array([[1.0, p["r2_ohm"] + 0j], [0.0, 1.0]], dtype=np.complex128)
    m_is = _abcd_tline(zis, gis, p["l_iso_mm"]) @ m_r1 @ _abcd_shunt_y(y_st_iso) @ m_r2 @ _abcd_tline(zis, gis, p["l_iso_mm"])
    return _assemble_3port_s(m2, m3, m_is, m_out2=_abcd_tline(z_o2, g_o2, p["l_out2_mm"]), m_out3=_abcd_tline(z_o3, g_o3, p["l_out3_mm"]))


def _sim_a5_resonator_split(p: dict[str, float], f: float) -> np.ndarray:
    """A5: Resonator-loaded frequency-selective splitting + 2-step matching + grounded Gysel-like resistor."""
    z2a, _, g2a = microstrip_props(p["w_2a_mm"], f)
    z3a, _, g3a = microstrip_props(p["w_3a_mm"], f)
    zr2, _, gr2 = microstrip_props(p["w_res2_mm"], f)
    zr3, _, gr3 = microstrip_props(p["w_res3_mm"], f)
    zis, _, gis = microstrip_props(p["w_iso_mm"], f)
    z_o2, _, g_o2 = microstrip_props(p["w_out2_mm"], f)
    z_o3, _, g_o3 = microstrip_props(p["w_out3_mm"], f)

    # Shunt open stubs tuned differentially at Port-2 node vs Port-3 node + stepped arms
    m2 = _abcd_tline(z2a, g2a, p["l_2a_mm"])
    m3 = _abcd_tline(z3a, g3a, p["l_3a_mm"])
    y_r2 = _y_open_stub(zr2, gr2, p["l_res2_mm"])
    y_r3 = _y_open_stub(zr3, gr3, p["l_res3_mm"])
    # Series resistor + shorted stub parallel isolation for 2.4 & 5.8 GHz
    y_sh_i = _y_short_stub(zis, gis, p["l_sh_iso_mm"])
    m_is = _abcd_tline(zis, gis, p["l_iso_mm"]) @ np.array([[1.0, p["r1_ohm"] + 0j], [0.0, 1.0]], dtype=np.complex128) @ _abcd_shunt_y(y_sh_i) @ _abcd_tline(zis, gis, p["l_iso_mm"])
    return _assemble_3port_s(
        m2, m3, m_is,
        y_out2_shunt=y_r2,
        y_out3_shunt=y_r3,
        m_out2=_abcd_tline(z_o2, g_o2, p["l_out2_mm"]),
        m_out3=_abcd_tline(z_o3, g_o3, p["l_out3_mm"]),
    )


def eval_task_a_dualband(sim_fn: Any, p: dict[str, float]) -> dict[str, Any]:
    s_l = sim_fn(p, F_LOW)
    s_h = sim_fn(p, F_HIGH)

    def _stats(s: np.ndarray, target_r2: float, target_r3: float) -> dict[str, Any]:
        s11 = 20.0 * math.log10(max(abs(s[0, 0]), 1e-15))
        s22 = 20.0 * math.log10(max(abs(s[1, 1]), 1e-15))
        s33 = 20.0 * math.log10(max(abs(s[2, 2]), 1e-15))
        s21 = 20.0 * math.log10(max(abs(s[1, 0]), 1e-15))
        s31 = 20.0 * math.log10(max(abs(s[2, 0]), 1e-15))
        s23 = 20.0 * math.log10(max(abs(s[1, 2]), 1e-15))
        p2, p3 = abs(s[1, 0]) ** 2, abs(s[2, 0]) ** 2
        excess_il = -10.0 * math.log10(max(p2 + p3, 1e-15))
        # Passivity eigenvalue max(svd(S)) and reciprocity max(|S - S^T|)
        max_sv = float(np.max(np.linalg.svd(s, compute_uv=False)))
        recip_err = float(np.max(np.abs(s - s.T)))
        return {
            "s11_db": round(s11, 3),
            "s22_db": round(s22, 3),
            "s33_db": round(s33, 3),
            "s21_db": round(s21, 3),
            "s31_db": round(s31, 3),
            "s23_iso_db": round(-s23, 3),
            "p2_frac": round(p2 / max(p2 + p3, 1e-12), 4),
            "p3_frac": round(p3 / max(p2 + p3, 1e-12), 4),
            "ratio_p3_over_p2": round(p3 / max(p2, 1e-12), 4),
            "split_err_db": round(abs((s31 - s21) - 10.0 * math.log10(target_r3 / target_r2)), 3),
            "excess_il_db": round(excess_il, 3),
            "passive_max_sv": round(max_sv, 6),
            "reciprocal_max_err": round(recip_err, 8),
        }

    st_l = _stats(s_l, 0.5, 0.5)
    st_h = _stats(s_h, 0.25, 0.75)

    viol = (
        max(0.0, st_l["s11_db"] + 20.0) / 10.0
        + max(0.0, st_h["s11_db"] + 20.0) / 10.0
        + max(0.0, 20.0 - st_l["s23_iso_db"]) / 10.0
        + max(0.0, 20.0 - st_h["s23_iso_db"]) / 10.0
        + st_l["split_err_db"] / 0.5
        + st_h["split_err_db"] / 0.5
        + max(0.0, st_l["excess_il_db"] - 0.5) / 0.5
        + max(0.0, st_h["excess_il_db"] - 0.5) / 0.5
    )
    return {
        "circuit_level_prediction_unverified_by_hfss": True,
        "f_2p4G": st_l,
        "f_5p8G": st_h,
        "passivity_and_reciprocity_ok": bool(
            st_l["passive_max_sv"] <= 1.0001 and st_h["passive_max_sv"] <= 1.0001
            and st_l["reciprocal_max_err"] <= 1e-5 and st_h["reciprocal_max_err"] <= 1e-5
        ),
        "predicted_pvs": round(math.exp(-viol), 5),
        "predicted_all_pass": bool(
            st_l["s11_db"] <= -20.0 and st_h["s11_db"] <= -20.0
            and st_l["s23_iso_db"] >= 20.0 and st_h["s23_iso_db"] >= 20.0
            and st_l["split_err_db"] <= 0.3 and st_h["split_err_db"] <= 0.3
            and st_l["excess_il_db"] <= 0.5 and st_h["excess_il_db"] <= 0.5
        ),
    }


def _solve_analytical_least_squares(
    sim_fn: Any,
    base: dict[str, float],
    keys: list[str],
    bounds: list[tuple[float, float]],
    n_starts: int = 8,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Multi-start Levenberg-Marquardt / TRF analytical constraint solver -> 0.1 mm grid snap."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    x_nom = np.array([base[k] for k in keys], dtype=float)
    rng = np.random.default_rng(20261204)

    def _dec(x: np.ndarray, snap: bool = False) -> dict[str, float]:
        d = dict(base)
        for i, k in enumerate(keys):
            val = min(float(hi[i]), max(float(lo[i]), float(x[i])))
            if snap:
                d[k] = _snap(val, 5.0 if k.startswith("r") else 0.1)
            else:
                d[k] = val
        return d

    # Complex dual-band residual vector:
    # S11(2.4), S11(5.8), S23(2.4), S23(5.8), S22(2.4), S33(2.4), S22(5.8), S33(5.8),
    # |S21(2.4)| - 1/sqrt(2), |S31(2.4)| - 1/sqrt(2), |S21(5.8)| - 0.5, |S31(5.8)| - sqrt(3)/2
    def _res_vec(x: np.ndarray) -> np.ndarray:
        p = _dec(x, snap=False)
        s1 = sim_fn(p, F_LOW)
        s2 = sim_fn(p, F_HIGH)
        inv_s2 = 1.0 / math.sqrt(2.0)
        s3_2 = math.sqrt(3.0) / 2.0
        return np.array([
            1.6 * s1[0, 0].real, 1.6 * s1[0, 0].imag,
            1.6 * s2[0, 0].real, 1.6 * s2[0, 0].imag,
            1.6 * s1[1, 2].real, 1.6 * s1[1, 2].imag,
            1.6 * s2[1, 2].real, 1.6 * s2[1, 2].imag,
            0.8 * s1[1, 1].real, 0.8 * s1[1, 1].imag,
            0.8 * s1[2, 2].real, 0.8 * s1[2, 2].imag,
            0.8 * s2[1, 1].real, 0.8 * s2[1, 1].imag,
            0.8 * s2[2, 2].real, 0.8 * s2[2, 2].imag,
            2.5 * (abs(s1[1, 0]) - inv_s2),
            2.5 * (abs(s1[2, 0]) - inv_s2),
            2.5 * (abs(s2[1, 0]) - 0.5),
            2.5 * (abs(s2[2, 0]) - s3_2),
        ], dtype=float)

    best_p = dict(base)
    best_ev = eval_task_a_dualband(sim_fn, best_p)

    for s_idx in range(n_starts):
        if s_idx == 0:
            x0 = x_nom.copy()
        else:
            x0 = lo + rng.uniform(0.15, 0.85, size=len(keys)) * (hi - lo)
        lsq = least_squares(_res_vec, x0, bounds=(lo, hi), max_nfev=250, xtol=1e-6, ftol=1e-6)
        p_cand = _dec(lsq.x, snap=True)
        ev_cand = eval_task_a_dualband(sim_fn, p_cand)
        if ev_cand["predicted_pvs"] > best_ev["predicted_pvs"]:
            best_p, best_ev = p_cand, ev_cand

    return best_p, best_ev


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 5 dual-band unequal topologies with physically seeded RO4350B bounds (w >= 0.2 mm)
    # Note: lambda_g/4 at 2.4 GHz on RO4350B ~ 19.2 mm; at 5.8 GHz ~ 7.7 mm; avg/3.5 ~ 13 mm!
    specs = [
        ("A1_r2_2sec_asym_xfmr", "Two-section asymmetric stepped arms + dual-band isolation", _sim_a1_2sec_asym,
         {"w_2a_mm": 0.9, "l_2a_mm": 12.0, "w_2b_mm": 0.5, "l_2b_mm": 11.0,
          "w_3a_mm": 1.6, "l_3a_mm": 12.0, "w_3b_mm": 2.1, "l_3b_mm": 11.0,
          "w_iso_mm": 0.6, "l_iso_mm": 6.0, "w_in_mm": 1.7, "l_in_mm": 7.5,
          "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.7, "l_out3_mm": 7.7, "r1_ohm": 110.0},
         ["w_2a_mm", "l_2a_mm", "w_2b_mm", "l_2b_mm", "w_3a_mm", "l_3a_mm", "w_3b_mm", "l_3b_mm", "w_iso_mm", "l_iso_mm", "w_in_mm", "l_in_mm", "w_out2_mm", "l_out2_mm", "w_out3_mm", "l_out3_mm", "r1_ohm"],
         [(0.2, 4.0), (4.0, 22.0), (0.2, 4.0), (4.0, 22.0), (0.2, 4.0), (4.0, 22.0), (0.2, 4.0), (4.0, 22.0), (0.2, 2.5), (1.5, 16.0), (0.5, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (30.0, 300.0)],
         "method_transfer"),

        ("A2_r2_t_pi_stub_arms", "T/Pi open-stub loaded asymmetric arms + reactive-compensated isolation", _sim_a2_t_pi_stub,
         {"w_2a_mm": 0.9, "l_2a_mm": 8.0, "l_2b_mm": 8.0, "w_st2_mm": 1.4, "l_st2_mm": 7.7,
          "w_3a_mm": 1.6, "l_3a_mm": 8.0, "l_3b_mm": 8.0, "w_st3_mm": 1.0, "l_st3_mm": 6.0,
          "w_iso_mm": 0.6, "l_iso_mm": 3.0, "l_iso_st_mm": 5.0, "w_in_st_mm": 1.2, "l_in_st_mm": 6.0,
          "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.7, "l_out3_mm": 7.7, "r1_ohm": 110.0},
         ["w_2a_mm", "l_2a_mm", "l_2b_mm", "w_st2_mm", "l_st2_mm", "w_3a_mm", "l_3a_mm", "l_3b_mm", "w_st3_mm", "l_st3_mm", "l_iso_mm", "l_iso_st_mm", "l_in_st_mm", "w_out2_mm", "l_out2_mm", "w_out3_mm", "l_out3_mm", "r1_ohm"],
         [(0.2, 3.8), (3.0, 16.0), (3.0, 16.0), (0.3, 4.0), (2.0, 16.0), (0.2, 3.8), (3.0, 16.0), (3.0, 16.0), (0.3, 4.0), (2.0, 16.0), (1.0, 12.0), (1.0, 14.0), (1.0, 16.0), (0.3, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (30.0, 300.0)],
         "structural_improvement"),

        ("A3_r2_asym_coupled", "Asymmetric coupled-line + stub-loaded dual-band divider", _sim_a3_asym_coupled,
         {"w_c2_mm": 1.2, "s_c2_mm": 0.25, "l_c2_mm": 12.0, "w_3a_mm": 1.4, "l_3a_mm": 8.0, "l_3b_mm": 8.0, "w_st3_mm": 1.2, "l_st3_mm": 7.0,
          "w_iso_mm": 0.6, "l_iso_mm": 5.0, "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.7, "l_out3_mm": 7.7, "r1_ohm": 110.0},
         ["w_c2_mm", "s_c2_mm", "l_c2_mm", "w_3a_mm", "l_3a_mm", "l_3b_mm", "w_st3_mm", "l_st3_mm", "l_iso_mm", "w_out2_mm", "l_out2_mm", "w_out3_mm", "l_out3_mm", "r1_ohm"],
         [(0.3, 3.0), (0.2, 1.0), (4.0, 20.0), (0.2, 3.8), (3.0, 16.0), (3.0, 16.0), (0.3, 3.8), (2.0, 16.0), (1.5, 16.0), (0.3, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (30.0, 300.0)],
         "method_transfer"),

        ("A4_r2_freq_sel_iso", "Dual-band stub-shunted divider + 2-resistor/stub Pi isolation network", _sim_a4_freq_sel_iso,
         {"w_2a_mm": 1.1, "l_2a_mm": 8.0, "w_2b_mm": 0.7, "l_2b_mm": 8.0, "w_st2_mm": 1.8, "l_st2_mm": 7.7,
          "w_3a_mm": 1.5, "l_3a_mm": 8.0, "w_3b_mm": 1.8, "l_3b_mm": 8.0,
          "w_iso_mm": 0.6, "l_iso_mm": 3.0, "w_iso_st_mm": 1.4, "l_iso_st_mm": 6.5,
          "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.7, "l_out3_mm": 7.7, "r1_ohm": 70.0, "r2_ohm": 70.0},
         ["w_2a_mm", "l_2a_mm", "w_2b_mm", "l_2b_mm", "w_st2_mm", "l_st2_mm", "w_3a_mm", "l_3a_mm", "w_3b_mm", "l_3b_mm", "l_iso_mm", "w_iso_st_mm", "l_iso_st_mm", "w_out2_mm", "l_out2_mm", "w_out3_mm", "l_out3_mm", "r1_ohm", "r2_ohm"],
         [(0.2, 3.8), (3.0, 16.0), (0.2, 3.8), (3.0, 16.0), (0.3, 4.0), (2.0, 16.0), (0.2, 3.8), (3.0, 16.0), (0.2, 3.8), (3.0, 16.0), (1.0, 12.0), (0.3, 4.0), (1.5, 16.0), (0.3, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (20.0, 250.0), (20.0, 250.0)],
         "structural_improvement"),

        ("A5_r2_resonator_split", "Dual-port open-resonator frequency-selective splitting + shorted isolation stub", _sim_a5_resonator_split,
         {"w_2a_mm": 0.9, "l_2a_mm": 13.0, "w_3a_mm": 1.5, "l_3a_mm": 13.0,
          "w_res2_mm": 1.6, "l_res2_mm": 7.7, "w_res3_mm": 1.0, "l_res3_mm": 4.0,
          "w_iso_mm": 0.7, "l_iso_mm": 3.5, "l_sh_iso_mm": 6.5,
          "w_out2_mm": 1.7, "l_out2_mm": 7.7, "w_out3_mm": 1.7, "l_out3_mm": 7.7, "r1_ohm": 110.0},
         ["w_2a_mm", "l_2a_mm", "w_3a_mm", "l_3a_mm", "w_res2_mm", "l_res2_mm", "w_res3_mm", "l_res3_mm", "l_iso_mm", "l_sh_iso_mm", "w_out2_mm", "l_out2_mm", "w_out3_mm", "l_out3_mm", "r1_ohm"],
         [(0.2, 3.8), (6.0, 24.0), (0.2, 3.8), (6.0, 24.0), (0.3, 4.0), (2.0, 16.0), (0.3, 4.0), (2.0, 16.0), (1.0, 12.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (0.3, 4.0), (2.0, 18.0), (30.0, 300.0)],
         "method_transfer"),
    ]

    lit_a = [
        {"authors": "Y. Wu et al.", "title": "A Dual Band Unequal Wilkinson Power Divider Without Reactive Components", "venue": "IEEE TMTT vol. 59, no. 1, pp. 216-222", "year": "2011"},
        {"authors": "P.-H. Deng et al.", "title": "Unequal Wilkinson power dividers with favorable selectivity and high-isolation using coupled-line filter transformers", "venue": "IEEE TMTT", "year": "2015-2023"},
    ]

    out_rows = {}
    cards = []
    for tid, desc, fn, p0, keys, bounds, ncls in specs:
        p_opt, ev_opt = _solve_analytical_least_squares(fn, p0, keys, bounds, n_starts=10)
        l4 = l4_realizability_gate(p_opt, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)
        dfm_ok = bool(l4["dfm_passed"] and l4["grid_passed"])
        out_rows[tid] = {"mechanism": desc, "params": p_opt, "eval": ev_opt, "dfm": l4, "l4_dfm_grid_passed": dfm_ok}
        cards.append(
            ResearchIdeaCard(
                idea_id=tid,
                task_id="task_a",
                title=desc,
                physical_basis=desc,
                literature_refs=lit_a,
                math_model="Exact 3-port nodal Y->S dual-band nonlinear constraint solving at 2.4 GHz (1:1) & 5.8 GHz (1:3)",
                expected_effect="Synthesize realizable initial widths/lengths on RO4350B meeting match, split ratio, and S23 isolation simultaneously at 2.4 & 5.8 GHz.",
                side_effects="Narrow high-impedance sections or junction T-parasitics in HFSS may detune 5.8 GHz match.",
                falsification_condition="Analytical solver cannot meet S11<=-10 dB or dual-band split within realizable w>=0.2 mm.",
                verification_cost={"circuit_lsq_starts": 10, "hfss_budget_allocated": 0},
                novelty_classification=ncls,
                pre_sim_prediction=ev_opt,
                acceptance_gate={"f24_s11_db": -20.0, "f58_s11_db": -20.0, "f24_iso_db": 20.0, "f58_iso_db": 20.0, "excess_il_db": 0.5},
                status="screened_circuit" if dfm_ok else "rejected_dfm",
            ).to_dict()
        )

    ranked = sorted(out_rows.items(), key=lambda kv: kv[1]["eval"]["predicted_pvs"], reverse=True)
    best_id, best_obj = ranked[0]
    for tid, obj in ranked:
        e = obj["eval"]
        print(
            f"[Task A R2 Synth] {tid}: "
            f"2.4G(S11={e['f_2p4G']['s11_db']}, ratio=1:{e['f_2p4G']['ratio_p3_over_p2']}, Iso={e['f_2p4G']['s23_iso_db']}, exIL={e['f_2p4G']['excess_il_db']}) | "
            f"5.8G(S11={e['f_5p8G']['s11_db']}, ratio=1:{e['f_5p8G']['ratio_p3_over_p2']}, Iso={e['f_5p8G']['s23_iso_db']}, exIL={e['f_5p8G']['excess_il_db']}) | "
            f"DFM={obj['l4_dfm_grid_passed']} PVS={e['predicted_pvs']:.4f}",
            flush=True,
        )

    summary = {
        "notice": "CIRCUIT-LEVEL PREDICTIONS ONLY (UNVERIFIED BY HFSS). Sole authority is HFSS 2026.1.",
        "best_candidate_id": best_id,
        "ranked_ids": [k for k, _ in ranked],
        "candidates": out_rows,
        "m5_idea_cards": cards,
    }
    (OUT_DIR / "task_a_r2_synthesis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
