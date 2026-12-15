"""Round 2 Task C (3.0-4.0 GHz BLC) — Zero-HFSS Normalized J_tilde Re-Analysis & M5/M6 6-Mechanism Screening.

STRICT AGENTS.md §1 COMPLIANCE:
- Part A loads real archived Round 1 HFSS .s4p files (`c0..c4`) and computes unit-invariant
  J_tilde = D_y^{-1} J D_x both on worst-in-band metrics and fixed-frequency signed responses.
- Part B computes CIRCUIT-LEVEL PREDICTIONS ONLY (`circuit_level_prediction_unverified_by_hfss: True`)
  for all 6 candidate physical mechanisms (C1..C6) on the unchanged 3.0-4.0 GHz band.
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

from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from rf_agent.m5_m6_research import (
    ResearchIdeaCard,
    compare_design_space_expansions,
    normalized_jacobian_analysis,
)
from research_exploration.r4_r6_screen_all import (
    FREQS_C,
    _abcd_shunt_y,
    _abcd_tline,
    _abcd_to_s2,
    _sim_blc_generic,
    _snap,
    _y_open_stub,
    _y_short_stub,
    eval_task_c_circuit,
    microstrip_props,
)

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_c_r2"
R1_C_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_c_blc"

FIXED_FREQS_C = [3.0, 3.25, 3.5, 3.75, 4.0]


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def extract_signed_responses_s4p(ts: dict[str, Any], fixed_quad_sign: float = -90.0) -> dict[str, Any]:
    """Extract fixed-frequency signed (S21-S31 dB, wrapped phase err deg, |S11| dB, |S41| dB) + worst-in-band."""
    f = ts["freqs_ghz"]
    s = ts["S"]
    sel = [i for i, fv in enumerate(f) if 3.0 - 1e-7 <= float(fv) <= 4.0 + 1e-7]

    s11_db = np.array([20.0 * math.log10(max(abs(s[i, 0, 0]), 1e-15)) for i in range(len(f))])
    s41_db = np.array([20.0 * math.log10(max(abs(s[i, 3, 0]), 1e-15)) for i in range(len(f))])
    s21_db = np.array([20.0 * math.log10(max(abs(s[i, 1, 0]), 1e-15)) for i in range(len(f))])
    s31_db = np.array([20.0 * math.log10(max(abs(s[i, 2, 0]), 1e-15)) for i in range(len(f))])

    fixed_rows: dict[str, float] = {}
    for fq in FIXED_FREQS_C:
        idx = min(sel, key=lambda i: abs(float(f[i]) - fq))
        amp_signed = float(s21_db[idx] - s31_db[idx])
        ph_raw = math.degrees(cmath.phase(s[idx, 1, 0] / s[idx, 2, 0]))
        ph_signed = _wrap_deg(ph_raw - fixed_quad_sign)
        tag = f"{fq:.2f}G".replace(".", "p")
        fixed_rows[f"amp_{tag}_db"] = amp_signed
        fixed_rows[f"ph_{tag}_deg"] = ph_signed
        fixed_rows[f"s11_{tag}_db"] = float(s11_db[idx])

    imb_abs = [abs(s21_db[i] - s31_db[i]) for i in sel]
    ph_abs = [abs(_wrap_deg(math.degrees(cmath.phase(s[i, 1, 0] / s[i, 2, 0])) - fixed_quad_sign)) for i in sel]
    return {
        "worst_amp_imbalance_db": max(imb_abs),
        "worst_phase_err_deg": max(ph_abs),
        "worst_s11_db": max(float(s11_db[i]) for i in sel),
        "worst_s41_db": max(float(s41_db[i]) for i in sel),
        "fixed": fixed_rows,
    }


def extract_signed_responses_circuit(s_mats: list[np.ndarray], fixed_quad_sign: float = -90.0) -> dict[str, float]:
    fixed_rows: dict[str, float] = {}
    for fq in FIXED_FREQS_C:
        idx = int(np.argmin(np.abs(FREQS_C - fq)))
        s = s_mats[idx]
        s21_db = 20.0 * math.log10(max(abs(s[1, 0]), 1e-15))
        s31_db = 20.0 * math.log10(max(abs(s[2, 0]), 1e-15))
        s11_db = 20.0 * math.log10(max(abs(s[0, 0]), 1e-15))
        ph_raw = math.degrees(cmath.phase(s[1, 0] / s[2, 0]))
        tag = f"{fq:.2f}G".replace(".", "p")
        fixed_rows[f"amp_{tag}_db"] = float(s21_db - s31_db)
        fixed_rows[f"ph_{tag}_deg"] = _wrap_deg(ph_raw - fixed_quad_sign)
        fixed_rows[f"s11_{tag}_db"] = float(s11_db)
    return fixed_rows


def analyze_round1_hfss_normalized() -> dict[str, Any]:
    """Re-analyze Round 1 archived HFSS c0..c4 .s4p files with dimensionless J_tilde."""
    runs = {}
    for cid in ("c0_std_blc", "c1_decoupled_v1", "c2_sv_wsh", "c3_sv_lstser", "c4_directed_v2"):
        ts = parse_touchstone(R1_C_DIR / cid / "native.s4p")
        # Detect fixed quadrature sign at 3.5 GHz from c1_decoupled_v1
        runs[cid] = ts

    f1 = runs["c1_decoupled_v1"]["freqs_ghz"]
    i35 = int(np.argmin(np.abs(f1 - 3.5)))
    s1 = runs["c1_decoupled_v1"]["S"]
    ph35 = math.degrees(cmath.phase(s1[i35, 1, 0] / s1[i35, 2, 0]))
    quad_sign = 90.0 if abs(_wrap_deg(ph35 - 90.0)) <= abs(_wrap_deg(ph35 + 90.0)) else -90.0

    parsed = {cid: extract_signed_responses_s4p(ts, fixed_quad_sign=quad_sign) for cid, ts in runs.items()}
    r1, r2, r3 = parsed["c1_decoupled_v1"], parsed["c2_sv_wsh"], parsed["c3_sv_lstser"]

    # 1. Normalized J_tilde on worst-in-band (amplitude, phase, s11) [unit-invariant fix]
    J_worst = np.array([
        [(r2["worst_amp_imbalance_db"] - r1["worst_amp_imbalance_db"]) / 0.4, (r3["worst_amp_imbalance_db"] - r1["worst_amp_imbalance_db"]) / 0.6],
        [(r2["worst_phase_err_deg"] - r1["worst_phase_err_deg"]) / 0.4, (r3["worst_phase_err_deg"] - r1["worst_phase_err_deg"]) / 0.6],
        [(r2["worst_s11_db"] - r1["worst_s11_db"]) / 0.4, (r3["worst_s11_db"] - r1["worst_s11_db"]) / 0.6],
    ], dtype=float)
    jac_worst_norm = normalized_jacobian_analysis(
        J_worst,
        [0.4, 0.6],
        [0.3, 3.0, 20.0],
        ["w_sh_mm", "l_st_ser_mm"],
        ["worst_amp_db", "worst_phase_deg", "worst_s11_db"],
        source_label="HFSS_2026_1_S4P_R1_WORST_IN_BAND",
        signed_response=False,
        residual_vector=[r1["worst_amp_imbalance_db"], r1["worst_phase_err_deg"], r1["worst_s11_db"] + 20.0],
    )

    # 2. Normalized J_tilde on fixed-frequency signed (amp, phase) across [3.0..4.0 GHz]
    fkeys = []
    J_rows = []
    dy_tol = []
    res_vec = []
    for fq in FIXED_FREQS_C:
        tag = f"{fq:.2f}G".replace(".", "p")
        for mkey, tol in ((f"amp_{tag}_db", 0.3), (f"ph_{tag}_deg", 3.0)):
            fkeys.append(mkey)
            dy_tol.append(tol)
            J_rows.append([
                (r2["fixed"][mkey] - r1["fixed"][mkey]) / 0.4,
                (r3["fixed"][mkey] - r1["fixed"][mkey]) / 0.6,
            ])
            res_vec.append(r1["fixed"][mkey])
    jac_signed_norm = normalized_jacobian_analysis(
        np.array(J_rows, dtype=float),
        [0.4, 0.6],
        dy_tol,
        ["w_sh_mm", "l_st_ser_mm"],
        fkeys,
        source_label="HFSS_2026_1_S4P_R1_FIXED_FREQ_SIGNED",
        signed_response=True,
        residual_vector=res_vec,
    )
    return {
        "quadrature_sign_convention_deg": quad_sign,
        "parsed_r1_runs": parsed,
        "normalized_worst_in_band": jac_worst_norm,
        "normalized_fixed_freq_signed": jac_signed_norm,
    }


def _reconstruct_4port(g_e: complex, t_e: complex, g_o: complex, t_o: complex) -> np.ndarray:
    s11, s21, s31, s41 = 0.5 * (g_e + g_o), 0.5 * (t_e + t_o), 0.5 * (t_e - t_o), 0.5 * (g_e - g_o)
    return np.array(
        [[s11, s21, s31, s41], [s21, s11, s41, s31], [s31, s41, s11, s21], [s41, s31, s21, s11]],
        dtype=np.complex128,
    )


def _sim_c1_even_odd(p: dict[str, float]) -> list[np.ndarray]:
    """C1: Even/odd asymmetric perturbation via independent series-arm open stub + shunt center stub + ring widths."""
    return _sim_blc_generic(p, "C2_center_tapped_stubs")


def _sim_c2_port_phase_comp(p: dict[str, float]) -> list[np.ndarray]:
    """C2: Port phase-dispersion compensation (2-step port transformer + open shunt stub + ring)."""
    out = []
    for f in FREQS_C:
        z_ser, _, g_ser = microstrip_props(p["w_ser_mm"], f)
        z_sh, _, g_sh = microstrip_props(p["w_sh_mm"], f)
        z_x1, _, g_x1 = microstrip_props(p["w_xf1_mm"], f)
        z_x2, _, g_x2 = microstrip_props(p["w_xf2_mm"], f)
        z_ps, _, g_ps = microstrip_props(p["w_pst_mm"], f)
        y_e = _y_open_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        y_o = _y_short_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        m_ser = _abcd_tline(z_ser, g_ser, p["l_ser_mm"])
        m_p = _abcd_tline(z_x1, g_x1, p["l_xf1_mm"]) @ _abcd_shunt_y(_y_open_stub(z_ps, g_ps, p["l_pst_mm"])) @ _abcd_tline(z_x2, g_x2, p["l_xf2_mm"])
        m_pr = np.array([[m_p[1, 1], m_p[0, 1]], [m_p[1, 0], m_p[0, 0]]], dtype=np.complex128)
        ge, te, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_e) @ m_ser @ _abcd_shunt_y(y_e) @ m_pr, 50.0)
        go, to, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_o) @ m_ser @ _abcd_shunt_y(y_o) @ m_pr, 50.0)
        out.append(_reconstruct_4port(ge, te, go, to))
    return out


def _sim_c3_corner_cap_load(p: dict[str, float]) -> list[np.ndarray]:
    """C3: Corner/T-junction capacitive loading + stepped corner pads compensating junction parasitic phase."""
    out = []
    for f in FREQS_C:
        z_ser, _, g_ser = microstrip_props(p["w_ser_mm"], f)
        z_sh, _, g_sh = microstrip_props(p["w_sh_mm"], f)
        z_cap, _, g_cap = microstrip_props(p["w_cstub_mm"], f)
        z_xf, _, g_xf = microstrip_props(p["w_xf_mm"], f)
        y_e = _y_open_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"]) + _y_open_stub(z_cap, g_cap, p["l_cstub_mm"])
        y_o = _y_short_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"]) + _y_open_stub(z_cap, g_cap, p["l_cstub_mm"])
        m_ser = _abcd_tline(z_ser, g_ser, p["l_ser_mm"])
        m_p = _abcd_tline(z_xf, g_xf, p["l_xf_mm"])
        m_pr = np.array([[m_p[1, 1], m_p[0, 1]], [m_p[1, 0], m_p[0, 0]]], dtype=np.complex128)
        ge, te, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_e) @ m_ser @ _abcd_shunt_y(y_e) @ m_pr, 50.0)
        go, to, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_o) @ m_ser @ _abcd_shunt_y(y_o) @ m_pr, 50.0)
        out.append(_reconstruct_4port(ge, te, go, to))
    return out


def _sim_c4_multipath_bridge(p: dict[str, float]) -> list[np.ndarray]:
    """C4_mp: Additional internal center shunt-bridge path (triple-branch planar single-section ring)."""
    out = []
    for f in FREQS_C:
        z_ser, _, g_ser = microstrip_props(p["w_ser_mm"], f)
        z_sh, _, g_sh = microstrip_props(p["w_sh_mm"], f)
        z_br, _, g_br = microstrip_props(p["w_br_mm"], f)
        z_xf, _, g_xf = microstrip_props(p["w_xf_mm"], f)
        y_e = _y_open_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        y_o = _y_short_stub(z_sh, g_sh, 0.5 * p["l_sh_mm"])
        # Internal center vertical bridge at x=0: open in even mode (l_br/2), short in odd mode (l_br/2)
        y_bre = _y_open_stub(z_br, g_br, 0.5 * p["l_sh_mm"])
        y_bro = _y_short_stub(z_br, g_br, 0.5 * p["l_sh_mm"])
        m_ser_e = _abcd_tline(z_ser, g_ser, 0.5 * p["l_ser_mm"]) @ _abcd_shunt_y(y_bre) @ _abcd_tline(z_ser, g_ser, 0.5 * p["l_ser_mm"])
        m_ser_o = _abcd_tline(z_ser, g_ser, 0.5 * p["l_ser_mm"]) @ _abcd_shunt_y(y_bro) @ _abcd_tline(z_ser, g_ser, 0.5 * p["l_ser_mm"])
        m_p = _abcd_tline(z_xf, g_xf, p["l_xf_mm"])
        m_pr = np.array([[m_p[1, 1], m_p[0, 1]], [m_p[1, 0], m_p[0, 0]]], dtype=np.complex128)
        ge, te, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_e) @ m_ser_e @ _abcd_shunt_y(y_e) @ m_pr, 50.0)
        go, to, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_o) @ m_ser_o @ _abcd_shunt_y(y_o) @ m_pr, 50.0)
        out.append(_reconstruct_4port(ge, te, go, to))
    return out


def _sim_c5_sir_ring(p: dict[str, float]) -> list[np.ndarray]:
    """C5: Stepped-impedance single-section ring arms (3-segment SIR series arm + SIR shunt arm + port xfmr)."""
    out = []
    for f in FREQS_C:
        z_sa, _, g_sa = microstrip_props(p["w_sera_mm"], f)
        z_sb, _, g_sb = microstrip_props(p["w_serb_mm"], f)
        z_ha, _, g_ha = microstrip_props(p["w_sha_mm"], f)
        z_hb, _, g_hb = microstrip_props(p["w_shb_mm"], f)
        z_xf, _, g_xf = microstrip_props(p["w_xf_mm"], f)
        m_ser = _abcd_tline(z_sa, g_sa, p["l_sera_mm"]) @ _abcd_tline(z_sb, g_sb, p["l_serb_mm"]) @ _abcd_tline(z_sa, g_sa, p["l_sera_mm"])
        # Shunt arm symmetric SIR: tip segment at midpoint (l_shb/2 even/odd) cascaded into outer segment l_sha
        y_hb_e = _y_open_stub(z_hb, g_hb, 0.5 * p["l_shb_mm"])
        y_hb_o = _y_short_stub(z_hb, g_hb, 0.5 * p["l_shb_mm"])
        m_ha = _abcd_tline(z_ha, g_ha, p["l_sha_mm"])
        y_e = (m_ha[1, 0] + m_ha[1, 1] * y_hb_e) / (m_ha[0, 0] + m_ha[0, 1] * y_hb_e)
        y_o = (m_ha[1, 0] + m_ha[1, 1] * y_hb_o) / (m_ha[0, 0] + m_ha[0, 1] * y_hb_o)
        m_p = _abcd_tline(z_xf, g_xf, p["l_xf_mm"])
        m_pr = np.array([[m_p[1, 1], m_p[0, 1]], [m_p[1, 0], m_p[0, 0]]], dtype=np.complex128)
        ge, te, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_e) @ m_ser @ _abcd_shunt_y(y_e) @ m_pr, 50.0)
        go, to, _, _ = _abcd_to_s2(m_p @ _abcd_shunt_y(y_o) @ m_ser @ _abcd_shunt_y(y_o) @ m_pr, 50.0)
        out.append(_reconstruct_4port(ge, te, go, to))
    return out


def _sim_c6_two_section(p: dict[str, float]) -> list[np.ndarray]:
    """C6: Extended-topology benchmark control — 2-section cascaded 90-deg branch-line coupler."""
    out = []
    for f in FREQS_C:
        z_s1, _, g_s1 = microstrip_props(p["w_ser1_mm"], f)
        z_s2, _, g_s2 = microstrip_props(p["w_ser2_mm"], f)
        z_ho, _, g_ho = microstrip_props(p["w_sho_mm"], f)
        z_hm, _, g_hm = microstrip_props(p["w_shm_mm"], f)
        ye_o, yo_o = _y_open_stub(z_ho, g_ho, 0.5 * p["l_sh_mm"]), _y_short_stub(z_ho, g_ho, 0.5 * p["l_sh_mm"])
        ye_m, yo_m = _y_open_stub(z_hm, g_hm, 0.5 * p["l_sh_mm"]), _y_short_stub(z_hm, g_hm, 0.5 * p["l_sh_mm"])
        ms1 = _abcd_tline(z_s1, g_s1, p["l_ser1_mm"])
        ms2 = _abcd_tline(z_s2, g_s2, p["l_ser2_mm"])
        me = _abcd_shunt_y(ye_o) @ ms1 @ _abcd_shunt_y(ye_m) @ ms2 @ _abcd_shunt_y(ye_o)
        mo = _abcd_shunt_y(yo_o) @ ms1 @ _abcd_shunt_y(yo_m) @ ms2 @ _abcd_shunt_y(yo_o)
        ge, te, _, _ = _abcd_to_s2(me, 50.0)
        go, to, _, _ = _abcd_to_s2(mo, 50.0)
        out.append(_reconstruct_4port(ge, te, go, to))
    return out


def _opt_c_0p1mm(sim_fn: Any, base: dict[str, float], keys: list[str], bounds: list[tuple[float, float]]) -> tuple[dict[str, float], dict[str, Any]]:
    x0 = np.array([base[k] for k in keys], dtype=float)

    def _dec(x: np.ndarray, snap: bool) -> dict[str, float]:
        d = dict(base)
        for i, k in enumerate(keys):
            v = min(bounds[i][1], max(bounds[i][0], float(x[i])))
            d[k] = _snap(v, 0.1) if snap else v
        return d

    def _obj(x: np.ndarray) -> float:
        ev = eval_task_c_circuit(sim_fn(_dec(x, False)))
        return (
            ev["max_amp_imbalance_db"] / 0.3
            + ev["max_phase_err_deg"] / 3.0
            + 2.0 * max(0.0, ev["worst_s11_db"] + 20.0) / 10.0
            + 2.0 * max(0.0, ev["worst_s41_db"] + 20.0) / 10.0
            + 0.05 * max(ev["worst_s11_db"], -35.0)
        )

    res = minimize(_obj, x0, method="Powell", options={"maxiter": 140, "ftol": 1e-4})
    p_s = _dec(res.x, True)
    return p_s, eval_task_c_circuit(sim_fn(p_s))


def _norm_jac_circuit(sim_fn: Any, p: dict[str, float], var_names: list[str]) -> dict[str, Any]:
    s_base = sim_fn(p)
    f_base = extract_signed_responses_circuit(s_base, fixed_quad_sign=-90.0)
    # Detect sign closest at 3.5G
    ph35 = math.degrees(cmath.phase(s_base[25][1, 0] / s_base[25][2, 0]))
    qsign = 90.0 if abs(_wrap_deg(ph35 - 90.0)) <= abs(_wrap_deg(ph35 + 90.0)) else -90.0
    f_base = extract_signed_responses_circuit(s_base, fixed_quad_sign=qsign)
    dx_scales = [0.4 if v.startswith("w") else 0.8 for v in var_names]
    fkeys = []
    dy_tol = []
    for fq in FIXED_FREQS_C:
        tag = f"{fq:.2f}G".replace(".", "p")
        fkeys.extend([f"amp_{tag}_db", f"ph_{tag}_deg", f"s11_{tag}_db"])
        dy_tol.extend([0.3, 3.0, 20.0])
    J = np.zeros((len(fkeys), len(var_names)), dtype=float)
    for j, vn in enumerate(var_names):
        dp = 0.1
        p_hi = dict(p); p_hi[vn] = round(p_hi[vn] + dp, 4)
        f_hi = extract_signed_responses_circuit(sim_fn(p_hi), fixed_quad_sign=qsign)
        for i, fk in enumerate(fkeys):
            J[i, j] = (f_hi[fk] - f_base[fk]) / dp
    res_vec = [f_base[fk] if not fk.startswith("s11") else (f_base[fk] + 20.0) for fk in fkeys]
    return normalized_jacobian_analysis(
        J, dx_scales, dy_tol, var_names, fkeys,
        source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS",
        signed_response=True,
        residual_vector=res_vec,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hfss_r1_reanalysis = analyze_round1_hfss_normalized()

    # Baseline C0
    p_c0 = {"w_ser_mm": 3.0, "w_sh_mm": 1.7, "l_ser_mm": 11.6, "l_sh_mm": 12.8}
    jac_c0 = _norm_jac_circuit(lambda p: _sim_blc_generic(p, "C0_std_blc_baseline"), p_c0, ["w_ser_mm", "w_sh_mm", "l_ser_mm", "l_sh_mm"])

    configs = [
        ("C1_r2_even_odd_stubs", "Even/odd mode symmetric & antisymmetric ring-stub perturbation", _sim_c1_even_odd,
         {"w_ser_mm": 2.9, "w_sh_mm": 1.8, "l_ser_mm": 12.0, "l_sh_mm": 10.6, "w_st_ser_mm": 1.0, "l_st_ser_mm": 5.5, "w_st_sh_mm": 1.0, "l_st_sh_mm": 3.5},
         ["w_ser_mm", "w_sh_mm", "l_ser_mm", "l_sh_mm", "l_st_ser_mm", "l_st_sh_mm"],
         [(1.5, 4.5), (0.8, 3.0), (8.0, 15.0), (8.0, 15.0), (0.5, 9.0), (0.5, 9.0)], "structural_improvement"),
        ("C2_r2_port_phase_comp", "Port phase-dispersion compensation (2-step port xfmr + shunt stub)", _sim_c2_port_phase_comp,
         {"w_ser_mm": 3.3, "w_sh_mm": 2.0, "l_ser_mm": 11.8, "l_sh_mm": 12.2, "w_xf1_mm": 2.2, "l_xf1_mm": 6.0, "w_xf2_mm": 1.8, "l_xf2_mm": 6.0, "w_pst_mm": 1.0, "l_pst_mm": 2.0},
         ["w_ser_mm", "w_sh_mm", "l_ser_mm", "l_sh_mm", "w_xf1_mm", "l_xf1_mm", "w_xf2_mm", "l_xf2_mm", "l_pst_mm"],
         [(2.0, 4.5), (1.0, 3.2), (8.0, 15.0), (8.0, 15.0), (0.8, 3.5), (2.0, 10.0), (0.8, 3.5), (2.0, 10.0), (0.4, 5.0)], "method_transfer"),
        ("C3_r2_corner_cap_load", "Local corner/T-junction capacitive loading + port xfmr", _sim_c3_corner_cap_load,
         {"w_ser_mm": 3.4, "w_sh_mm": 2.0, "l_ser_mm": 11.5, "l_sh_mm": 11.0, "w_cstub_mm": 2.2, "l_cstub_mm": 2.6, "w_xf_mm": 2.2, "l_xf_mm": 12.2},
         ["w_ser_mm", "w_sh_mm", "l_ser_mm", "l_sh_mm", "w_cstub_mm", "l_cstub_mm", "w_xf_mm", "l_xf_mm"],
         [(2.0, 4.5), (1.0, 3.2), (8.0, 15.0), (8.0, 15.0), (0.8, 3.6), (0.5, 5.5), (1.0, 3.4), (8.0, 15.0)], "structural_improvement"),
        ("C4_r2_multipath_bridge", "Additional weak internal shunt-bridge interference path (planar 3-branch ring)", _sim_c4_multipath_bridge,
         {"w_ser_mm": 3.0, "w_sh_mm": 1.7, "l_ser_mm": 11.8, "l_sh_mm": 12.2, "w_br_mm": 0.4, "w_xf_mm": 2.1, "l_xf_mm": 12.0},
         ["w_ser_mm", "w_sh_mm", "l_ser_mm", "l_sh_mm", "w_br_mm", "w_xf_mm", "l_xf_mm"],
         [(1.8, 4.5), (0.8, 3.2), (8.0, 15.0), (8.0, 15.0), (0.2, 2.0), (1.0, 3.2), (8.0, 15.0)], "structural_improvement"),
        ("C5_r2_sir_ring", "Stepped-impedance ring arms (3-seg SIR series & shunt arms + port xfmr)", _sim_c5_sir_ring,
         {"w_sera_mm": 3.8, "l_sera_mm": 3.8, "w_serb_mm": 2.0, "l_serb_mm": 4.2, "w_sha_mm": 2.4, "l_sha_mm": 3.8, "w_shb_mm": 1.0, "l_shb_mm": 4.8, "w_xf_mm": 2.2, "l_xf_mm": 12.2},
         ["w_sera_mm", "l_sera_mm", "w_serb_mm", "l_serb_mm", "w_sha_mm", "l_sha_mm", "w_shb_mm", "l_shb_mm", "w_xf_mm", "l_xf_mm"],
         [(1.6, 5.0), (1.5, 6.0), (0.8, 3.8), (1.5, 6.5), (0.8, 3.8), (1.5, 6.0), (0.4, 2.5), (1.5, 6.5), (1.0, 3.4), (8.0, 15.0)], "method_transfer"),
        ("C6_r2_two_section_ctrl", "Two-section cascaded 90-deg BLC benchmark control (same 3.0-4.0 GHz band)", _sim_c6_two_section,
         {"w_ser1_mm": 2.6, "l_ser1_mm": 12.5, "w_ser2_mm": 2.6, "l_ser2_mm": 12.5, "w_sho_mm": 0.6, "w_shm_mm": 3.0, "l_sh_mm": 12.8},
         ["w_ser1_mm", "l_ser1_mm", "w_ser2_mm", "l_ser2_mm", "w_sho_mm", "w_shm_mm", "l_sh_mm"],
         [(1.2, 4.5), (9.5, 15.0), (1.2, 4.5), (9.5, 15.0), (0.3, 2.0), (1.2, 5.0), (9.5, 15.0)], "existing_method"),
    ]

    results = {}
    jacs = {}
    cards = []
    lit_c = [
        {"authors": "S. Lee & Y. Lee", "title": "Wideband Branch-Line Couplers With Single-Section Quarter-Wave Transformers for Arbitrary Coupling Levels", "venue": "IEEE MWCL vol. 22, no. 1, pp. 19-21", "year": "2012"},
        {"authors": "IEEE TMTT / MWCL", "title": "Stepped-impedance & stub-loaded broadband BLC phase/amplitude compensation", "venue": "IEEE Literature Synthesis", "year": "2015-2024"},
    ]

    for cid, desc, fn, p0, keys, bounds, ncls in configs:
        p_opt, ev_opt = _opt_c_0p1mm(fn, p0, keys, bounds)
        l4 = l4_realizability_gate(p_opt, grid_mm=0.1, min_trace_mm=0.15, min_gap_mm=0.15)
        jac = _norm_jac_circuit(fn, p_opt, keys)
        jacs[cid] = jac
        results[cid] = {
            "mechanism": desc,
            "params": p_opt,
            "eval": ev_opt,
            "normalized_jacobian": jac,
            "l4_dfm_grid_passed": bool(l4["dfm_passed"] and l4["grid_passed"]),
        }
        cards.append(
            ResearchIdeaCard(
                idea_id=cid,
                task_id="task_c",
                title=desc,
                physical_basis=desc,
                literature_refs=lit_c,
                math_model="Even-odd ABCD + 4-port S(3.0-4.0 GHz) + dimensionless J_tilde = D_y^{-1} J D_x",
                expected_effect="Increase normalized SVD effective rank & linearized reachability on 3.0-4.0 GHz.",
                side_effects="Extra stubs/steps may shift 3D junction dispersion in full-wave HFSS.",
                falsification_condition="Normalized J_tilde effective rank <= baseline OR HFSS fails to improve amplitude/phase reachability.",
                verification_cost={"circuit_evals": 140, "hfss_budget_allocated": 1 if cid != "C6_r2_two_section_ctrl" else 2},
                novelty_classification=ncls,
                pre_sim_prediction=ev_opt,
                acceptance_gate={"max_amp_imbalance_db": 0.3, "max_phase_err_deg": 3.0, "worst_s11_db": -20.0, "worst_s41_db": -20.0},
                status="screened_circuit",
                m6_expansion_metrics={
                    "effective_rank_entropy": jac["effective_rank_entropy"],
                    "condition_number": jac["condition_number"],
                    "linearized_reachability": jac["linearized_reachability"],
                },
            ).to_dict()
        )

    m6_comp = compare_design_space_expansions("C0_std_blc_baseline", jac_c0, jacs)
    payload = {
        "notice": "Part A is HFSS_2026_1_S4P re-analysis; Part B is CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS.",
        "round1_hfss_normalized_reanalysis": hfss_r1_reanalysis,
        "c0_baseline_circuit_jacobian": jac_c0,
        "m6_expansion_ranking": m6_comp,
        "candidates": results,
        "m5_idea_cards": cards,
    }
    out_path = OUT_DIR / "task_c_r2_screening.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Task C R1 Norm Re-analysis] worst_in_band sv=", hfss_r1_reanalysis["normalized_worst_in_band"]["singular_values"],
          "ang=", hfss_r1_reanalysis["normalized_worst_in_band"]["max_pairwise_decoupling_angle_deg"])
    print("[Task C R1 Norm Re-analysis] fixed_signed sv=", hfss_r1_reanalysis["normalized_fixed_freq_signed"]["singular_values"],
          "ang=", hfss_r1_reanalysis["normalized_fixed_freq_signed"]["max_pairwise_decoupling_angle_deg"])
    for r in m6_comp["ranked_expansions"]:
        ev = results[r["candidate_id"]]["eval"]
        print(f"[M6 Rank] {r['candidate_id']}: dA={ev['max_amp_imbalance_db']:.3f} dB, dP={ev['max_phase_err_deg']:.2f} deg, S11={ev['worst_s11_db']:.2f}, rank={r['effective_rank_entropy']:.2f}, red={r['linearized_residual_reduction']:.3f}, pvs={ev['predicted_pvs']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
