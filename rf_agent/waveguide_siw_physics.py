"""First-principles synthesis & HFSS Touchstone diagnostics for 2.5D SIW and 3D waveguide devices.

Every analytical/circuit/de-embedded output is explicitly labeled as an unverified candidate under
AGENTS.md Rule 1 / G2; converged HFSS Touchstone S-parameters remain the sole electrical authority.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rf_agent.evidence_reliability import parse_touchstone

_C_MM_GHZ = 299.792458
_G2_LABEL = "circuit-level / analytical prediction, unverified by HFSS"
_DEFAULT_SUB: dict[str, Any] = {
    "name": "RO4350B",
    "er": 3.66,
    "tand": 0.0037,
    "height_mm": 0.762,
    "copper_thickness_mm": 0.035,
}

# Standard Chebyshev 0.1 dB ripple low-pass prototype g_0..g_{N+1}
_CHEBYSHEV_0P1DB: dict[int, list[float]] = {
    2: [1.0, 0.8431, 0.6220, 1.3554],
    3: [1.0, 1.0316, 1.1474, 1.0316, 1.0],
    4: [1.0, 1.1088, 1.3062, 1.7704, 0.8181, 1.3554],
    5: [1.0, 1.1468, 1.3712, 1.9750, 1.3712, 1.1468, 1.0],
}


def _snap(val: float, grid_mm: float = 0.1) -> float:
    return round(round(float(val) / float(grid_mm)) * float(grid_mm), 4)


def _microstrip_50_w_mm(er: float, h_mm: float, t_cu: float = 0.035, z0: float = 50.0, grid_mm: float = 0.1) -> float:
    """Closed-form Hammerstad initial estimate for 50-ohm microstrip width (G2 unverified)."""
    A = (z0 / 60.0) * math.sqrt((er + 1.0) / 2.0) + ((er - 1.0) / (er + 1.0)) * (0.23 + 0.11 / er)
    B = (376.73 * math.pi) / (2.0 * z0 * math.sqrt(max(er, 1.0)))
    if A > 1.52:
        wh = 8.0 * math.exp(A) / (math.exp(2.0 * A) - 2.0)
    else:
        wh = (2.0 / math.pi) * (
            B - 1.0 - math.log(max(2.0 * B - 1.0, 1.001)) + ((er - 1.0) / (2.0 * er)) * (math.log(max(B - 1.0, 1.001)) + 0.39 - 0.61 / er)
        )
    return max(0.3, _snap(wh * float(h_mm) - float(t_cu) * 0.5, grid_mm))


def _siw_effective_params(
    siw_width_mm: float,
    er: float,
    wall_pitch_mm: float,
    wall_drill_mm: float,
) -> tuple[float, float, float]:
    """Refined Deslandes-Wu equivalent waveguide width a_eff (mm) & TE10 cutoff f_c (GHz)."""
    # Via fence centerlines in build_siw_bpf_graph sit at +/- (siw_width_mm/2 - 0.7)
    center_sep = max(2.0, float(siw_width_mm) - 1.4)
    d = float(wall_drill_mm)
    p = max(float(wall_pitch_mm), 0.1)
    a_eff = center_sep - 1.08 * (d * d) / p + 0.1 * (d * d) / max(center_sep, 1.0)
    a_eff = max(a_eff, 1.0)
    fc_ghz = _C_MM_GHZ / (2.0 * a_eff * math.sqrt(max(er, 1.0)))
    return center_sep, a_eff, fc_ghz


def _siw_lambda_g_mm(freq_ghz: float, fc_ghz: float, er: float) -> float:
    if freq_ghz <= fc_ghz * 1.02:
        raise ValueError(f"Frequency {freq_ghz:.3f} GHz is at or below SIW TE10 cutoff {fc_ghz:.3f} GHz")
    k0_eps = float(freq_ghz) * math.sqrt(max(er, 1.0))
    return _C_MM_GHZ / math.sqrt(max(k0_eps * k0_eps - (fc_ghz * math.sqrt(er)) ** 2, 1e-6))


def _k_inverter_to_post_y_mm(
    k_norm: float,
    a_eff_mm: float,
    lambda_g_mm: float,
    iris_drill_mm: float,
    y_wall_mm: float,
    grid_mm: float = 0.1,
    is_io: bool = False,
) -> tuple[float, float]:
    """Map normalized K-inverter to bilateral post offset y_iris_mm and electrical reactance X/Z0."""
    k = max(0.02, min(0.85, float(k_norm)))
    x_norm = k / max(1.0 - k * k, 1e-4)  # shunt X / Z0 for small gap: B/Y0 = -1/(X/Z0)
    # Approximate Marcuvitz symmetric two-post iris:
    # X/Z0 ~ (a_eff / lambda_g) * tan^2(pi * w_ap / (2 * a_eff))
    tan_sq = max(0.01, x_norm * (lambda_g_mm / max(a_eff_mm, 1.0)))
    w_ap_mm = (2.0 * a_eff_mm / math.pi) * math.atan(math.sqrt(tan_sq))
    # Outer I/O iris includes microstrip-taper junction loading; inner iris uses 0.25*d post offset
    y_k = 0.5 * w_ap_mm + (0.85 if is_io else 0.25) * float(iris_drill_mm)
    y_clamped = max(0.8, min(y_wall_mm - float(iris_drill_mm) - 0.3, y_k))
    return _snap(y_clamped, grid_mm), x_norm


def synthesize_siw_bpf_initial(
    f0_ghz: float,
    bw_ghz: float,
    *,
    n_cavities: int = 3,
    substrate: dict[str, Any] | None = None,
    siw_width_mm: float | None = None,
    wall_pitch_mm: float | None = None,
    wall_drill_mm: float | None = None,
    iris_drill_mm: float | None = None,
    feed_l_mm: float = 4.0,
    taper_l_mm: float = 4.0,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Synthesize initial 0.1 mm-grid Chebyshev inductive-post SIW BPF parameters for `siw_bpf` template."""
    f0 = float(f0_ghz)
    bw_req = float(bw_ghz)
    bw = max(0.05 * f0, bw_req)
    bw_clamped = bw > bw_req + 1e-9
    ncav = max(2, min(5, int(n_cavities)))
    sub = {**_DEFAULT_SUB, **(substrate or {})}
    er = float(sub["er"])
    h_mm = float(sub.get("height_mm", 0.762))
    t_cu = float(sub.get("copper_thickness_mm", 0.035))

    siw_max_freq = round(max((f0 + 0.5 * bw) * 1.15, f0 * 1.2), 2)
    lg_top = _C_MM_GHZ / (siw_max_freq * math.sqrt(er))
    # Select via drill/pitch consistent with Deslandes-Wu <=0.1*lambda_g and <=2*drill
    max_pitch_lg = 0.095 * lg_top
    if wall_drill_mm is None:
        w_drill = 0.5 if max_pitch_lg >= 0.75 else max(0.25, round(max_pitch_lg * 0.65, 2))
    else:
        w_drill = float(wall_drill_mm)
    if wall_pitch_mm is None:
        eff_pitch = max(round(w_drill + 0.15, 2), min(0.95, round(min(max_pitch_lg, 1.9 * w_drill), 2)))
    else:
        eff_pitch = min(float(wall_pitch_mm), round(max_pitch_lg, 2), round(1.95 * w_drill, 2))
        eff_pitch = max(round(w_drill + 0.12, 2), eff_pitch)
    i_drill = float(iris_drill_mm) if iris_drill_mm is not None else (0.6 if w_drill >= 0.45 else round(w_drill + 0.1, 2))

    if siw_width_mm is None:
        # Target single-mode TE10 cutoff fc ~ 0.68 * f0 using the same refined Deslandes-Wu correction as _siw_effective_params
        a_eff_target = _C_MM_GHZ / (2.0 * (0.68 * f0) * math.sqrt(er))
        approx_sep = a_eff_target + 1.08 * (w_drill**2) / max(eff_pitch, 0.2)
        via_comp = 1.08 * (w_drill**2) / max(eff_pitch, 0.2) - 0.1 * (w_drill**2) / max(approx_sep, 1.0)
        siw_w = _snap(a_eff_target + via_comp + 1.4, grid_mm)
    else:
        siw_w = _snap(siw_width_mm, grid_mm)

    y_wall = siw_w / 2.0 - 0.7
    center_sep, a_eff, fc_ghz = _siw_effective_params(siw_w, er, eff_pitch, w_drill)
    f1 = max(fc_ghz * 1.05, f0 - 0.5 * bw)
    f2 = f0 + 0.5 * bw
    lg0 = _siw_lambda_g_mm(f0, fc_ghz, er)
    lg1 = _siw_lambda_g_mm(f1, fc_ghz, er)
    lg2 = _siw_lambda_g_mm(f2, fc_ghz, er)
    fbw_lg = max(0.015, (lg1 - lg2) / lg0)

    g = _CHEBYSHEV_0P1DB[ncav]
    k_vals: list[float] = []
    for j in range(ncav + 1):
        if j == 0:
            kj = math.sqrt((math.pi * fbw_lg) / (2.0 * g[0] * g[1]))
        elif j == ncav:
            kj = math.sqrt((math.pi * fbw_lg) / (2.0 * g[ncav] * g[ncav + 1]))
        else:
            kj = (math.pi * fbw_lg) / (2.0 * math.sqrt(g[j] * g[j + 1]))
        k_vals.append(kj)

    y_vals: list[float] = []
    x_vals: list[float] = []
    for j, kj in enumerate(k_vals):
        yk, xk = _k_inverter_to_post_y_mm(
            kj, a_eff, lg0, i_drill, y_wall, grid_mm=grid_mm, is_io=(j == 0 or j == ncav)
        )
        y_vals.append(yk)
        x_vals.append(xk)

    # Phase length per cavity corrected for adjacent inductive-post reactances and finite post diameter
    cav_lengths: list[float] = []
    for k in range(ncav):
        theta_k = math.pi - 0.5 * (math.atan(2.0 * x_vals[k]) + math.atan(2.0 * x_vals[k + 1]))
        cav_lengths.append(_snap((theta_k / (2.0 * math.pi)) * lg0 + 0.30 * i_drill, grid_mm))

    L_cav = cav_lengths[0]
    L_mid = cav_lengths[1] if ncav >= 3 else L_cav
    y_io = y_vals[0]
    y_mid = y_vals[1] if len(y_vals) > 2 else y_vals[0]
    w50 = _microstrip_50_w_mm(er, h_mm, t_cu, grid_mm=grid_mm)
    # Taper end width matches ~40% of equivalent waveguide width (standard 50-ohm-to-SIW transition)
    w_tap = max(w50 + 0.5, min(siw_w - 2.4, _snap(0.40 * a_eff, grid_mm)))

    payload = {
        "template": "siw_bpf",
        "L_cav_mm": L_cav,
        "L_mid_mm": L_mid,
        "y_io_mm": y_io,
        "y_mid_mm": y_mid,
        "w_taper_end_mm": w_tap,
        "n_cavities": ncav,
        "siw_width_mm": siw_w,
        "w50_mm": w50,
        "feed_l_mm": _snap(feed_l_mm, grid_mm),
        "taper_l_mm": _snap(taper_l_mm, grid_mm),
        "wall_pitch_mm": eff_pitch,
        "wall_drill_mm": round(w_drill, 3),
        "iris_drill_mm": round(i_drill, 3),
        "siw_max_freq_ghz": siw_max_freq,
        "substrate": sub,
    }
    return {
        "status": "CANDIDATE",
        "verification_status": _G2_LABEL,
        "disclaimer": _G2_LABEL,
        "topology_kind": "siw_bpf",
        "analytical_telemetry": {
            "target_f0_ghz": f0,
            "target_bw_ghz": round(bw, 4),
            "bw_clamped": bw_clamped,
            "post_center_sep_mm": round(center_sep, 3),
            "a_eff_mm": round(a_eff, 3),
            "fc_te10_ghz": round(fc_ghz, 3),
            "lambda_g_f0_mm": round(lg0, 3),
            "fbw_guided": round(fbw_lg, 4),
        },
        "compile_topology_payload": payload,
    }


def _interp_3db_band_checked(freqs: np.ndarray, s21_db: np.ndarray) -> tuple[float, float, float, float, float, float, bool]:
    """Sub-grid linearly interpolated -3 dB edges, center frequency, BW, peak S21, peak freq, and bracketed flag."""
    i_pk = int(np.argmax(s21_db))
    s21_pk = float(s21_db[i_pk])
    f_pk = float(freqs[i_pk])
    thr = s21_pk - 3.0
    f_l = float(freqs[0])
    found_l = False
    for i in range(i_pk, 0, -1):
        if s21_db[i - 1] <= thr <= s21_db[i]:
            denom = max(float(s21_db[i] - s21_db[i - 1]), 1e-9)
            t = (thr - float(s21_db[i - 1])) / denom
            f_l = float(freqs[i - 1] + t * (freqs[i] - freqs[i - 1]))
            found_l = True
            break
    f_r = float(freqs[-1])
    found_r = False
    for i in range(i_pk, len(freqs) - 1):
        if s21_db[i] >= thr >= s21_db[i + 1]:
            denom = min(float(s21_db[i + 1] - s21_db[i]), -1e-9)
            t = (thr - float(s21_db[i])) / denom
            f_r = float(freqs[i] + t * (freqs[i + 1] - freqs[i]))
            found_r = True
            break
    bracketed = bool(found_l and found_r and f_r > f_l)
    if not bracketed:
        return f_pk, f_pk, f_pk, 0.0, s21_pk, f_pk, False
    return f_l, f_r, 0.5 * (f_l + f_r), max(0.02, f_r - f_l), s21_pk, f_pk, True


def _interp_3db_band(freqs: np.ndarray, s21_db: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Sub-grid linearly interpolated -3 dB edges, center frequency, BW, peak S21, and peak freq."""
    return _interp_3db_band_checked(freqs, s21_db)[:6]


def _sim_3pole_bpf_db(
    freqs_ghz: np.ndarray,
    f_outer: float,
    f_mid: float,
    k12: float,
    qe: float,
    qu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3-resonator bandpass coupling matrix S11/S21 (dB) vectorized across frequencies."""
    fv = np.maximum(np.asarray(freqs_ghz, dtype=float), 0.05)
    nf = len(fv)
    inv_qe = 1.0 / max(float(qe), 1e-3)
    inv_qu = 1.0 / max(float(qu), 1.0)
    jk = 1j * float(k12)
    fo = max(float(f_outer), 0.1)
    fm = max(float(f_mid), 0.1)

    po = 1j * (fv / fo - fo / fv) + inv_qu
    pm = 1j * (fv / fm - fm / fv) + inv_qu
    mats = np.zeros((nf, 3, 3), dtype=np.complex128)
    mats[:, 0, 0] = po + inv_qe
    mats[:, 2, 2] = po + inv_qe
    mats[:, 1, 1] = pm
    mats[:, 0, 1] = jk
    mats[:, 1, 0] = jk
    mats[:, 1, 2] = jk
    mats[:, 2, 1] = jk

    rhs = np.zeros((nf, 3, 1), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    sol = np.linalg.solve(mats, rhs)[..., 0]
    s21 = (2.0 * inv_qe) * sol[:, 2]
    s11 = 1.0 - (2.0 * inv_qe) * sol[:, 0]
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    return s11_db, s21_db


def _extract_siw_3pole_coupling_matrix(
    freqs: np.ndarray,
    s11_db: np.ndarray,
    s21_db: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> dict[str, float] | None:
    """Extract (f_outer, f_mid, k12, Qe, Qu) from HFSS 2-port .s2p via Nelder-Mead coupling-matrix fit."""
    try:
        from scipy.optimize import minimize
    except Exception:
        return None

    f0 = 0.5 * (float(f_lo) + float(f_hi))
    bw = max(0.05, float(f_hi) - float(f_lo))
    mask = (freqs >= f0 - 1.5 * bw) & (freqs <= f0 + 1.5 * bw)
    if int(np.sum(mask)) < 5:
        return None
    fm = freqs[mask]
    s11_h = np.maximum(s11_db[mask], -40.0)
    s21_h = s21_db[mask]
    w_pb = np.where((fm >= float(f_lo) - 0.25 * bw) & (fm <= float(f_hi) + 0.25 * bw), 2.0, 1.0)
    f_span = max(0.6 * f0 / 10.0, 1.5 * bw)

    def _loss(vec: np.ndarray) -> float:
        fo, fmid, k, qe, qu = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]), float(vec[4])
        if not (
            f0 - f_span <= fo <= f0 + f_span
            and f0 - f_span <= fmid <= f0 + f_span
            and 0.008 <= k <= 0.18
            and 4.0 <= qe <= 90.0
            and 40.0 <= qu <= 800.0
        ):
            return 1e6
        p11, p21 = _sim_3pole_bpf_db(fm, fo, fmid, k, qe, qu)
        p11_c = np.maximum(p11, -40.0)
        return float(np.mean(w_pb * ((p11_c - s11_h) ** 2 + 2.0 * (p21 - s21_h) ** 2)))

    k_guess = max(0.015, min(0.12, 1.15 * (bw / max(f0, 0.5))))
    starts = [
        [f0, f0, k_guess, 18.0, 165.0],
        [f0 + 0.18 * bw, f0 - 0.18 * bw, k_guess, 16.0, 165.0],
        [f0 - 0.18 * bw, f0 + 0.18 * bw, k_guess, 16.0, 165.0],
        [f0, f0, 0.85 * k_guess, 24.0, 165.0],
    ]
    best = None
    for x0 in starts:
        res = minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": 1500})
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        return None
    rmse = float(math.sqrt(max(float(best.fun), 0.0)))
    if rmse > 2.5:
        return None
    fo, fmid, k, qe, qu = [float(v) for v in best.x]
    return {
        "f_outer_ghz": round(fo, 4),
        "f_mid_ghz": round(fmid, 4),
        "k12": round(k, 5),
        "Qe": round(qe, 2),
        "Qu": round(qu, 1),
        "fit_rmse_db": round(rmse, 3),
    }


def diagnose_siw_bpf_touchstone(
    touchstone_path: str | Path,
    passband_ghz: list[float],
    current_params: dict[str, Any],
    *,
    stopband_lo_ghz: list[float] | None = None,
    stopband_hi_ghz: list[float] | None = None,
    substrate: dict[str, Any] | None = None,
    prev_params: dict[str, Any] | None = None,
    prev_touchstone_path: str | Path | None = None,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Read HFSS 2-port .s2p for SIW BPF and propose physical cavity/iris adjustments (Rule G2 candidate)."""
    ts = parse_touchstone(touchstone_path, n_ports=2)
    freqs = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12))

    f_lo, f_hi = float(passband_ghz[0]), float(passband_ghz[1])
    f_target = 0.5 * (f_lo + f_hi)
    bw_target = max(0.05, f_hi - f_lo)

    m_pb = (freqs >= f_lo - 1e-6) & (freqs <= f_hi + 1e-6)
    max_s11_pb = float(np.max(s11_db[m_pb])) if np.any(m_pb) else float(np.max(s11_db))
    min_s21_pb = float(np.min(s21_db[m_pb])) if np.any(m_pb) else float(np.min(s21_db))

    sb_lo_max = None
    if stopband_lo_ghz and len(stopband_lo_ghz) == 2:
        m_l = (freqs >= float(stopband_lo_ghz[0]) - 1e-6) & (freqs <= float(stopband_lo_ghz[1]) + 1e-6)
        if np.any(m_l):
            sb_lo_max = round(float(np.max(s21_db[m_l])), 3)
    sb_hi_max = None
    if stopband_hi_ghz and len(stopband_hi_ghz) == 2:
        m_h = (freqs >= float(stopband_hi_ghz[0]) - 1e-6) & (freqs <= float(stopband_hi_ghz[1]) + 1e-6)
        if np.any(m_h):
            sb_hi_max = round(float(np.max(s21_db[m_h])), 3)

    # Interpolated global passband peak & -3 dB window
    f1_meas, f2_meas, f_meas, bw_meas, s21_pk, f_pk, bw_bracketed = _interp_3db_band_checked(freqs, s21_db)

    # Extract current SIW parameters cleanly
    sub = {**_DEFAULT_SUB, **(substrate or current_params.get("substrate") or {})}
    er = float(sub["er"])
    siw_w = float(current_params.get("siw_width_mm", 12.6))
    L_cav = float(current_params["L_cav_mm"])
    L_mid = float(current_params.get("L_mid_mm", L_cav))
    y_io = float(current_params["y_io_mm"])
    y_mid = float(current_params["y_mid_mm"])
    w_tap = float(current_params.get("w_taper_end_mm", 4.2))
    n_cav = int(current_params.get("n_cavities", 3))
    wall_pitch = float(current_params.get("wall_pitch_mm", 0.95))
    wall_drill = float(current_params.get("wall_drill_mm", 0.5))
    iris_drill = float(current_params.get("iris_drill_mm", 0.6))
    y_wall = siw_w / 2.0 - 0.7

    _, a_eff, fc_ghz = _siw_effective_params(siw_w, er, wall_pitch, wall_drill)
    df_ghz = f_target - f_meas
    bw_scale = bw_target / 0.4

    # Analytic dispersion slope df/dL (negative: longer cavity lowers f0)
    f_ref = max(f_meas, fc_ghz * 1.05)
    df_dl = -max(0.2, (f_ref * f_ref - fc_ghz * fc_ghz) / (f_ref * max(L_cav, 2.0)))
    slope_src = "analytic_dispersion"
    prev_max_s11_pb: float | None = None
    prev_round_error: str | None = None
    if prev_params and prev_touchstone_path and Path(prev_touchstone_path).is_file():
        try:
            pts = parse_touchstone(prev_touchstone_path, n_ports=2)
            pf = np.asarray(pts["freqs_ghz"], dtype=float)
            pS = np.asarray(pts["S"], dtype=complex)
            p11 = 20.0 * np.log10(np.maximum(np.abs(pS[:, 0, 0]), 1e-12))
            p21 = 20.0 * np.log10(np.maximum(np.abs(pS[:, 1, 0]), 1e-12))
            pm_pb = (pf >= f_lo - 1e-6) & (pf <= f_hi + 1e-6)
            prev_max_s11_pb = float(np.max(p11[pm_pb])) if np.any(pm_pb) else float(np.max(p11))
            _, _, pf_meas, _, _, _, p_brack = _interp_3db_band_checked(pf, p21)
            dL_prev = 0.5 * ((L_cav - float(prev_params["L_cav_mm"])) + (L_mid - float(prev_params.get("L_mid_mm", prev_params["L_cav_mm"]))))
            if bw_bracketed and p_brack and abs(dL_prev) >= 0.08 and abs(f_meas - pf_meas) >= 0.05 * bw_target:
                emp_slope = (f_meas - pf_meas) / dL_prev
                if -3.0 <= emp_slope <= -0.15:
                    df_dl = emp_slope
                    slope_src = "two_point_hfss_secant"
        except (OSError, ValueError, KeyError, IndexError) as exc:
            prev_round_error = f"{type(exc).__name__}: {exc}"

    # In-band S11 shape metrics
    s11_lo = float(np.interp(f_lo, freqs, s11_db))
    s11_mid = float(np.interp(f_target, freqs, s11_db))
    s11_hi = float(np.interp(f_hi, freqs, s11_db))
    m_inner = (freqs >= f_lo + 0.2 * bw_target - 1e-6) & (freqs <= f_hi - 0.2 * bw_target + 1e-6)
    s11_inner_max = float(np.max(s11_db[m_inner])) if np.any(m_inner) else s11_mid

    # Empirically calibrated finite-Qu SIW 3 dB-to-passband BW ratios (validated on M1 Qu~167 HFSS solves)
    bw_ratio_target = {2: 1.70, 3: 1.58, 4: 1.44, 5: 1.36}.get(n_cav, 1.55)
    bw_3db_target = bw_ratio_target * bw_target
    max_y_iris = y_wall - iris_drill - 0.3

    next_L_cav = L_cav
    next_L_mid = L_mid
    next_y_io = y_io
    next_y_mid = y_mid
    next_w_tap = w_tap
    actions: list[str] = []
    cm_extracted: dict[str, Any] | None = None

    cm = None
    if n_cav == 3 and s21_pk >= -6.0 and abs(f_meas - f_target) <= max(0.15, 1.125 * bw_target):
        cm = _extract_siw_3pole_coupling_matrix(freqs, s11_db, s21_db, f_lo, f_hi)

    if cm is not None:
        g = _CHEBYSHEV_0P1DB[3]
        fbw = bw_target / max(f_target, 0.5)
        k12_target = 1.25 * fbw / math.sqrt(g[1] * g[2])
        # Empirical finite-Qu 3-pole SIW Qe*k12 (~0.72 calibrated on M1 10 GHz Qu~167 HFSS solve)
        qe_target = 0.72 / max(k12_target, 1e-4)
        cm_extracted = {
            **cm,
            "k12_target": round(k12_target, 4),
            "Qe_target": round(qe_target, 2),
        }

        dL_cav = max(-1.5, min(1.5, _snap((f_target - cm["f_outer_ghz"]) / df_dl, grid_mm)))
        dL_mid = max(-1.5, min(1.5, _snap((f_target - cm["f_mid_ghz"]) / df_dl, grid_mm)))
        next_L_cav = _snap(max(3.0, L_cav + dL_cav), grid_mm)
        next_L_mid = _snap(max(3.0, L_mid + dL_mid), grid_mm)
        if abs(dL_cav) >= 0.05:
            actions.append(
                f"CM f_outer={cm['f_outer_ghz']:.3f} vs {f_target:.3f} GHz -> step L_cav {L_cav:.1f}->{next_L_cav:.1f} mm"
            )
        if abs(dL_mid) >= 0.05:
            actions.append(
                f"CM f_mid={cm['f_mid_ghz']:.3f} vs {f_target:.3f} GHz -> step L_mid {L_mid:.1f}->{next_L_mid:.1f} mm"
            )

        if sb_hi_max is not None and sb_hi_max > -20.0:
            next_y_mid = _snap(max(0.8, y_mid - 0.2), grid_mm)
            actions.append(f"Upper stopband {sb_hi_max:.2f} > -20 dB -> tighten y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")
        elif cm["k12"] < 0.85 * k12_target or cm["k12"] > 1.18 * k12_target:
            dy_mid = max(-0.3, min(0.3, _snap(math.log(k12_target / max(cm["k12"], 1e-4)) / 6.0, grid_mm)))
            next_y_mid = _snap(max(0.8, min(max_y_iris, y_mid + dy_mid)), grid_mm)
            if next_y_mid != y_mid:
                actions.append(f"CM k12={cm['k12']:.4f} vs target {k12_target:.4f} -> adjust y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")

        if cm["Qe"] < 0.82 * qe_target or cm["Qe"] > 1.18 * qe_target:
            dy_io = max(-0.3, min(0.3, _snap(-math.log(qe_target / max(cm["Qe"], 1.0)) / 5.4, grid_mm)))
            next_y_io = _snap(min(max_y_iris, max(y_io + dy_io, next_y_mid + 0.3)), grid_mm)
            if next_y_io != y_io:
                actions.append(f"CM Qe={cm['Qe']:.2f} vs target {qe_target:.2f} -> adjust y_io {y_io:.1f}->{next_y_io:.1f} mm")

        # Ranked single-step residual fallback / anti-cycle safeguard
        res_ranked = sorted(
            [
                (abs(cm["f_outer_ghz"] - f_target) / max(0.05 * bw_target, 1e-3), "L_cav_mm", grid_mm if (f_target - cm["f_outer_ghz"]) / df_dl >= 0 else -grid_mm),
                (abs(cm["f_mid_ghz"] - f_target) / max(0.05 * bw_target, 1e-3), "L_mid_mm", grid_mm if (f_target - cm["f_mid_ghz"]) / df_dl >= 0 else -grid_mm),
                (abs(cm["k12"] - k12_target) / max(k12_target, 1e-3), "y_mid_mm", grid_mm if cm["k12"] < k12_target else -grid_mm),
                (abs(cm["Qe"] - qe_target) / max(qe_target, 1.0), "y_io_mm", grid_mm if cm["Qe"] > qe_target else -grid_mm),
            ],
            key=lambda item: item[0],
            reverse=True,
        )

        def _apply_ranked_step(cand_tuple: tuple[float, str, float]) -> None:
            nonlocal next_L_cav, next_L_mid, next_y_mid, next_y_io
            _, pname, delta = cand_tuple
            if pname == "L_cav_mm":
                next_L_cav = _snap(max(3.0, L_cav + delta), grid_mm)
            elif pname == "L_mid_mm":
                next_L_mid = _snap(max(3.0, L_mid + delta), grid_mm)
            elif pname == "y_mid_mm":
                next_y_mid = _snap(max(0.8, min(max_y_iris, y_mid + delta)), grid_mm)
            elif pname == "y_io_mm":
                next_y_io = _snap(min(max_y_iris, max(y_io + delta, next_y_mid + 0.3)), grid_mm)

        if max_s11_pb > -14.0 and (next_L_cav, next_L_mid, next_y_io, next_y_mid) == (L_cav, L_mid, y_io, y_mid):
            _apply_ranked_step(res_ranked[0])
            actions.append(f"All CM steps snapped to 0 with RL {max_s11_pb:.2f} > -14 dB -> apply largest residual 0.1 mm trim")

        if prev_params is not None:
            prev_4 = (
                _snap(float(prev_params["L_cav_mm"]), grid_mm),
                _snap(float(prev_params.get("L_mid_mm", prev_params["L_cav_mm"])), grid_mm),
                _snap(float(prev_params["y_io_mm"]), grid_mm),
                _snap(float(prev_params["y_mid_mm"]), grid_mm),
            )
            if (next_L_cav, next_L_mid, next_y_io, next_y_mid) == prev_4:
                found_alt = False
                for alt in res_ranked[1:] + res_ranked[:1]:
                    next_L_cav, next_L_mid, next_y_io, next_y_mid = L_cav, L_mid, y_io, y_mid
                    _apply_ranked_step(alt)
                    if (next_L_cav, next_L_mid, next_y_io, next_y_mid) not in (prev_4, (L_cav, L_mid, y_io, y_mid)):
                        actions.append(f"Anti-cycle guard avoided prev_params -> step {alt[1]} by {alt[2]:+.1f} mm")
                        found_alt = True
                        break
                if not found_alt:
                    next_L_cav, next_L_mid, next_y_io, next_y_mid = L_cav, L_mid, y_io, y_mid

        w_tap_max = _snap(min(siw_w - 2.2, 0.42 * a_eff), grid_mm)
        if max_s11_pb > -14.0 and (next_L_cav, next_L_mid, next_y_io, next_y_mid) == (L_cav, L_mid, y_io, y_mid) and w_tap < w_tap_max:
            next_w_tap = _snap(min(w_tap_max, w_tap + 0.2), grid_mm)
            actions.append(f"Cavity & coupling aligned; adjust taper w_taper_end {w_tap:.1f}->{next_w_tap:.1f} mm")
    else:
        dL_step = 0.0
        if abs(df_ghz) >= 0.1375 * bw_target:
            dL_raw = df_ghz / df_dl
            dL_step = max(-1.5, min(1.5, _snap(dL_raw, grid_mm)))
        elif max_s11_pb > -14.0 and abs(s11_lo - s11_hi) >= 3.5:
            if s11_hi > -14.0 and s11_lo < s11_hi - 3.5:
                dL_step = -grid_mm
            elif s11_lo > -14.0 and s11_hi < s11_lo - 3.5:
                dL_step = grid_mm

        next_L_cav = _snap(max(3.0, L_cav + dL_step), grid_mm)
        next_L_mid = _snap(max(3.0, L_mid + dL_step), grid_mm)

        # Regression-bisection safeguard if previous round was clearly closer in passband RL
        used_bisection = False
        if (
            prev_params is not None
            and prev_max_s11_pb is not None
            and prev_max_s11_pb < max_s11_pb - 1.5
            and abs(L_cav - float(prev_params["L_cav_mm"])) <= 0.1 + 1e-6
        ):
            used_bisection = True
            for key, cur_v in (("L_cav_mm", L_cav), ("L_mid_mm", L_mid), ("y_io_mm", y_io), ("y_mid_mm", y_mid), ("w_taper_end_mm", w_tap)):
                pv = float(prev_params.get(key, cur_v))
                mid_v = _snap(0.5 * (pv + cur_v), grid_mm)
                if mid_v == cur_v and abs(pv - cur_v) >= 0.05:
                    mid_v = _snap(cur_v + (grid_mm if pv > cur_v else -grid_mm), grid_mm)
                if key == "L_cav_mm":
                    next_L_cav = mid_v
                elif key == "L_mid_mm":
                    next_L_mid = mid_v
                elif key == "y_io_mm":
                    next_y_io = mid_v
                elif key == "y_mid_mm":
                    next_y_mid = mid_v
                elif key == "w_taper_end_mm":
                    next_w_tap = mid_v
            prev_4 = (
                _snap(float(prev_params["L_cav_mm"]), grid_mm),
                _snap(float(prev_params.get("L_mid_mm", prev_params["L_cav_mm"])), grid_mm),
                _snap(float(prev_params["y_io_mm"]), grid_mm),
                _snap(float(prev_params["y_mid_mm"]), grid_mm),
            )
            if (next_L_cav, next_L_mid, next_y_io, next_y_mid) == prev_4:
                next_L_mid = _snap(max(3.0, prev_4[1] - grid_mm), grid_mm)
            actions.append(
                f"Passband RL regressed vs prev round ({prev_max_s11_pb:.2f} -> {max_s11_pb:.2f} dB) -> bisect parameters toward previous round"
            )

        if not used_bisection:
            # 1) Inter-cavity coupling y_mid (bandwidth & stopband control, decoupled from center hump)
            if sb_hi_max is not None and sb_hi_max > -20.0 and abs(df_ghz) <= 0.875 * bw_target:
                next_y_mid = _snap(max(0.8, y_mid - 0.2), grid_mm)
                actions.append(f"Upper stopband {sb_hi_max:.2f} > -20 dB near target f0 -> tighten y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")
            elif bw_bracketed and bw_meas > 1.18 * bw_3db_target and s21_pk > -3.0:
                next_y_mid = _snap(max(0.8, y_mid - 0.2), grid_mm)
                actions.append(f"Measured 3dB BW {bw_meas:.2f} > 1.18*target {bw_3db_target:.2f} GHz -> reduce y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")
            elif bw_bracketed and bw_meas > 1.09 * bw_3db_target and max_s11_pb > -14.0 and s21_pk > -3.0:
                next_y_mid = _snap(max(0.8, y_mid - 0.1), grid_mm)
                actions.append(f"3dB BW {bw_meas:.2f} slightly above target {bw_3db_target:.2f} GHz -> trim y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")
            elif (s21_pk < -3.0 or (bw_bracketed and 0.0 < bw_meas < 0.80 * bw_3db_target)) and abs(df_ghz) <= 0.875 * bw_target:
                next_y_io = _snap(min(max_y_iris, y_io + 0.2), grid_mm)
                next_y_mid = _snap(min(max_y_iris, y_mid + 0.2), grid_mm)
                actions.append(f"Under-coupled/narrow passband (peak={s21_pk:.2f} dB, BW={bw_meas:.2f} GHz) -> widen y_io/y_mid by +0.2 mm")
            elif max(s11_lo, s11_hi) > -14.0 and s11_mid <= -15.0 and bw_bracketed and 0.0 < bw_meas < 1.02 * bw_3db_target:
                next_y_mid = _snap(min(max_y_iris, y_mid + 0.1), grid_mm)
                actions.append(f"Edges fail ({max(s11_lo, s11_hi):.1f} dB) while center is deep ({s11_mid:.1f} dB) -> widen y_mid {y_mid:.1f}->{next_y_mid:.1f} mm")

            if next_y_mid <= y_mid - 0.15 and dL_step >= 0.2:
                dL_step = _snap(dL_step - grid_mm, grid_mm)
                next_L_cav = _snap(max(3.0, L_cav + dL_step), grid_mm)
                next_L_mid = _snap(max(3.0, L_mid + dL_step), grid_mm)

            if abs(dL_step) >= 0.1:
                if abs(df_ghz) >= 0.1375 * bw_target:
                    actions.insert(0, f"Center f_meas={f_meas:.3f} vs {f_target:.3f} GHz (df={df_ghz:+.3f} GHz) -> step L_cav/L_mid by {dL_step:+.1f} mm")
                else:
                    actions.insert(0, f"Passband RL edge skew (S11 lo={s11_lo:.1f}, hi={s11_hi:.1f} dB) -> trim L_cav/L_mid by {dL_step:+.1f} mm")

            # 2) External coupling y_io & microstrip taper transition (no artificial y_mid+1.5 freeze)
            if next_y_io == y_io:
                if s11_inner_max > -10.5 and s21_pk >= -3.0:
                    next_y_io = _snap(min(max_y_iris, y_io + 0.2), grid_mm)
                elif s11_inner_max > -14.0 and s21_pk >= -3.0 and abs(df_ghz) <= 0.50 * bw_target:
                    next_y_io = _snap(min(max_y_iris, y_io + 0.1), grid_mm)
                elif max_s11_pb > -14.0 and s21_pk >= -2.5 and abs(df_ghz) <= 0.375 * bw_target and next_y_mid == y_mid and abs(dL_step) < 0.05:
                    next_y_io = _snap(min(max_y_iris, y_io + 0.1), grid_mm)
            next_y_io = _snap(min(max_y_iris, max(next_y_io, next_y_mid + 0.3)), grid_mm)

            w_tap_max = _snap(min(siw_w - 2.2, 0.42 * a_eff), grid_mm)
            if max_s11_pb > -14.0 and w_tap < w_tap_max:
                next_w_tap = _snap(min(w_tap_max, w_tap + 0.2), grid_mm)
            if next_y_io != y_io or next_w_tap != w_tap:
                actions.append(
                    f"External Q / inner RL ({s11_inner_max:.2f} dB, max_pb={max_s11_pb:.2f} dB) -> adjust y_io={y_io:.1f}->{next_y_io:.1f}, w_taper_end={next_w_tap:.1f} mm"
                )

    if not actions:
        actions.append("Frequency and coupling near target band; make single 0.1 mm trim on y_io/L_cav if residual gate remains tight.")

    next_payload = {
        **current_params,
        "template": "siw_bpf",
        "L_cav_mm": next_L_cav,
        "L_mid_mm": next_L_mid,
        "y_io_mm": next_y_io,
        "y_mid_mm": next_y_mid,
        "w_taper_end_mm": next_w_tap,
        "substrate": sub,
    }
    return {
        "status": "HFSS_DIAGNOSTIC",
        "topology_kind": "siw_bpf",
        "hfss_measured": {
            "passband_peak_s21_db": round(s21_pk, 3),
            "passband_peak_ghz": round(f_pk, 4),
            "measured_3db_center_ghz": round(f_meas, 4),
            "measured_3db_band_ghz": [round(f1_meas, 4), round(f2_meas, 4)],
            "measured_3db_bw_ghz": round(bw_meas, 4),
            "bw_3db_bracketed": bw_bracketed,
            "passband_max_s11_db": round(max_s11_pb, 3),
            "passband_min_s21_db": round(min_s21_pb, 3),
            "stopband_lo_max_s21_db": sb_lo_max,
            "stopband_hi_max_s21_db": sb_hi_max,
        },
        "extrapolated_candidate": {
            "status": "CANDIDATE",
            "verification_status": _G2_LABEL,
            "disclaimer": _G2_LABEL,
            "dispersion_slope_ghz_per_mm": round(df_dl, 4),
            "slope_source": slope_src,
            **({"prev_round_error": prev_round_error} if prev_round_error else {}),
            **({"coupling_matrix_extracted": cm_extracted} if cm_extracted is not None else {}),
            "action_summary": actions,
            "recommended_next_params": {
                "L_cav_mm": next_L_cav,
                "L_mid_mm": next_L_mid,
                "y_io_mm": next_y_io,
                "y_mid_mm": next_y_mid,
                "w_taper_end_mm": next_w_tap,
            },
            "next_compile_topology_payload": next_payload,
        },
    }


def _wg_lambda_g_mm(freq_ghz: float, a_mm: float) -> float:
    fc = _C_MM_GHZ / (2.0 * float(a_mm))
    if freq_ghz <= fc * 1.01:
        raise ValueError(f"Frequency {freq_ghz:.3f} GHz below waveguide TE10 cutoff {fc:.3f} GHz")
    return _C_MM_GHZ / math.sqrt(float(freq_ghz) ** 2 - fc * fc)


def _marcuvitz_iris_b_norm(p_iris_mm: float, a_mm: float, lambda_g_mm: float) -> float:
    """Normalized shunt susceptance B/Y0 (<0 inductive) of symmetric H-plane irises protruding p_iris_mm."""
    if p_iris_mm <= 0.05:
        return 0.0
    w_ap = max(0.25 * float(a_mm), float(a_mm) - 2.0 * float(p_iris_mm))
    arg = math.pi * w_ap / (2.0 * float(a_mm))
    cot_v = 1.0 / max(math.tan(arg), 1e-4)
    return -(float(lambda_g_mm) / float(a_mm)) * (cot_v * cot_v)


def _invert_marcuvitz_p_mm(b_target_ind_mag: float, a_mm: float, lambda_g_mm: float) -> float:
    """Solve B/Y0 = -b_target_ind_mag (with b_target_ind_mag > 0) for iris protrusion p_iris_mm."""
    val = math.sqrt(max(float(lambda_g_mm) / max(float(a_mm) * float(b_target_ind_mag), 1e-6), 1e-6))
    w_ap = (2.0 * float(a_mm) / math.pi) * math.atan(val)
    return 0.5 * (float(a_mm) - w_ap)


def _thick_iris_abcd(freq_ghz: float, p_iris_mm: float, t_iris_mm: float, a_mm: float) -> tuple[np.ndarray, float]:
    """First-principles ABCD transfer matrix of a symmetric thick inductive H-plane iris.

    Models half the Marcuvitz thin-step susceptance at each aperture face separated by a uniform
    waveguide slit of width d_ap = a - 2*p_iris and physical length t_iris (supporting both
    propagating TE10 and evanescent cutoff regimes inside thick CNC irises).
    """
    lg = _wg_lambda_g_mm(freq_ghz, a_mm)
    beta0 = 2.0 * math.pi / lg
    if p_iris_mm <= 0.05 or t_iris_mm <= 0.01:
        b_thin = _marcuvitz_iris_b_norm(p_iris_mm, a_mm, lg)
        return np.array([[1.0, 0.0], [1j * b_thin, 1.0]], dtype=complex), beta0
    d_ap = max(0.5, float(a_mm) - 2.0 * float(p_iris_mm))
    k0 = 2.0 * math.pi * float(freq_ghz) / _C_MM_GHZ
    fc_ap = _C_MM_GHZ / (2.0 * d_ap)
    if float(freq_ghz) > fc_ap:
        beta_ap = math.sqrt(max(k0 * k0 - (math.pi / d_ap) ** 2, 1e-12))
        gamma_t = 1j * beta_ap * float(t_iris_mm)
        z_ap = beta0 / beta_ap
    else:
        alpha_ap = math.sqrt(max((math.pi / d_ap) ** 2 - k0 * k0, 1e-12))
        gamma_t = alpha_ap * float(t_iris_mm)
        z_ap = 1j * (beta0 / alpha_ap)
    b_face = 0.5 * _marcuvitz_iris_b_norm(p_iris_mm, a_mm, lg)
    ch = complex(np.cosh(gamma_t))
    sh = complex(np.sinh(gamma_t))
    m_f = np.array([[1.0, 0.0], [1j * b_face, 1.0]], dtype=complex)
    m_s = np.array([[ch, z_ap * sh], [sh / z_ap, ch]], dtype=complex)
    return m_f @ m_s @ m_f, beta0


def _deembed_tee_junction_gamma(
    freq_ghz: float,
    s11: complex,
    x_iris_mm: float,
    p_iris_mm: float,
    t_iris_mm: float,
    a_mm: float,
    x_junc_mm: float = 14.0,
) -> complex:
    """De-embed port-1 S11 forward through the thick matching iris to the bare T-junction at x_junc_mm."""
    m_iris, beta0 = _thick_iris_abcd(freq_ghz, p_iris_mm, t_iris_mm, a_mm)
    g_l = complex(s11) * complex(np.exp(1j * 2.0 * beta0 * float(x_iris_mm)))
    v_r, i_r = np.linalg.inv(m_iris) @ np.array([1.0 + g_l, 1.0 - g_l], dtype=complex)
    denom = v_r + i_r
    g_r = (v_r - i_r) / denom if abs(denom) > 1e-9 else complex(0.999, 0.0)
    return g_r * complex(np.exp(1j * 2.0 * beta0 * (float(x_junc_mm) - (float(x_iris_mm) + float(t_iris_mm)))))


def _forward_tee_s11(
    freq_ghz: float,
    gamma_junc: complex,
    x_iris_mm: float,
    p_iris_mm: float,
    t_iris_mm: float,
    a_mm: float,
    x_junc_mm: float = 14.0,
) -> complex:
    """Predict port-1 S11 from bare junction Gamma(x_junc_mm) through thick iris (x_iris_mm, p_iris_mm)."""
    m_iris, beta0 = _thick_iris_abcd(freq_ghz, p_iris_mm, t_iris_mm, a_mm)
    g_r = complex(gamma_junc) * complex(np.exp(-1j * 2.0 * beta0 * (float(x_junc_mm) - (float(x_iris_mm) + float(t_iris_mm)))))
    v_l, i_l = m_iris @ np.array([1.0 + g_r, 1.0 - g_r], dtype=complex)
    denom = v_l + i_l
    g_l = (v_l - i_l) / denom if abs(denom) > 1e-9 else complex(0.999, 0.0)
    return g_l * complex(np.exp(-1j * 2.0 * beta0 * float(x_iris_mm)))


def synthesize_waveguide_hplane_tee_initial(
    f0_ghz: float,
    *,
    a_mm: float = 8.636,
    b_mm: float = 4.318,
    w_sep_mm: float = 1.2,
    t_iris_mm: float = 1.2,
    fillet_mm: float = 0.35,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Synthesize initial quarter-wave septum + iris parameters for `wr34_hplane_tee` template."""
    a = float(a_mm)
    fc = _C_MM_GHZ / (2.0 * a)
    lg = _wg_lambda_g_mm(float(f0_ghz), a)
    d_sep = _snap(min(0.85 * a, max(0.42 * a, 0.58 * a)), grid_mm)
    # Place thick matching iris ~0.18*lambda_g ahead of T-junction input mouth (x=14.0 mm) for wider bandwidth
    x_iris = _snap(max(2.5, min(11.4, 14.0 - float(t_iris_mm) - 0.18 * lg)), grid_mm)
    p_iris = _snap(min(0.28 * a, max(0.6, 0.14 * a)), grid_mm)
    payload = {
        "template": "wr34_hplane_tee",
        "d_sep_mm": d_sep,
        "x_iris_mm": x_iris,
        "p_iris_mm": p_iris,
        "w_sep_mm": round(float(w_sep_mm), 3),
        "t_iris_mm": round(float(t_iris_mm), 3),
        "fillet_mm": round(float(fillet_mm), 3),
        "a_mm": a,
        "b_mm": float(b_mm),
    }
    return {
        "status": "CANDIDATE",
        "verification_status": _G2_LABEL,
        "disclaimer": _G2_LABEL,
        "topology_kind": "wr34_hplane_tee",
        "analytical_telemetry": {
            "f0_ghz": float(f0_ghz),
            "fc_te10_ghz": round(fc, 4),
            "lambda_g_mm": round(lg, 3),
        },
        "compile_topology_payload": payload,
    }


def diagnose_waveguide_hplane_tee_touchstone(
    touchstone_path: str | Path,
    band_ghz: list[float],
    current_params: dict[str, Any],
    *,
    prev_params: dict[str, Any] | None = None,
    prev_touchstone_path: str | Path | None = None,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Thick-iris ABCD de-embedding & broadband minimax iris/septum synthesis from HFSS .s6p/.s3p (Rule G2)."""
    tpath = Path(touchstone_path)
    n_Guess = 6 if tpath.suffix.lower() == ".s6p" else (3 if tpath.suffix.lower() == ".s3p" else None)
    ts = parse_touchstone(tpath, n_ports=n_Guess)
    freqs = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    n_raw = int(S.shape[1])
    if n_raw == 6:
        idx_te10 = [0, 2, 4]  # [P1:1, P2:1, P3:1]
    elif n_raw == 3:
        idx_te10 = [0, 1, 2]
    else:
        raise ValueError(f"Expected 3-port or 6-port (2-mode) waveguide Touchstone, got n_ports={n_raw}")

    S_te = S[:, idx_te10, :][:, :, idx_te10]
    f_lo, f_hi = float(band_ghz[0]), float(band_ghz[1])
    f0 = 0.5 * (f_lo + f_hi)
    m = (freqs >= f_lo - 1e-6) & (freqs <= f_hi + 1e-6)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(S_te[:, 0, 0]), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(S_te[:, 1, 0]), 1e-12))
    s31_db = 20.0 * np.log10(np.maximum(np.abs(S_te[:, 2, 0]), 1e-12))
    imb_db = np.abs(s21_db - s31_db)

    i0 = int(np.argmin(np.abs(freqs - f0)))
    i_notch = int(np.argmin(np.abs(S_te[:, 0, 0])))
    s11_f0_c = complex(S_te[i0, 0, 0])

    a = float(current_params.get("a_mm", 8.636))
    b = float(current_params.get("b_mm", 4.318))
    d_sep = float(current_params["d_sep_mm"])
    x_iris = float(current_params["x_iris_mm"])
    p_iris = float(current_params["p_iris_mm"])
    w_sep = float(current_params.get("w_sep_mm", 1.2))
    t_iris = float(current_params.get("t_iris_mm", 1.2))
    fillet = float(current_params.get("fillet_mm", 0.35))

    lg0 = _wg_lambda_g_mm(f0, a)
    f_band = freqs[m] if np.any(m) else np.array([float(freqs[i0])], dtype=float)
    s11_band = S_te[m, 0, 0] if np.any(m) else np.array([s11_f0_c], dtype=complex)
    x_junc = 14.0

    gamma_junc_band = np.array(
        [_deembed_tee_junction_gamma(float(fk), complex(sk), x_iris, p_iris, t_iris, a, x_junc_mm=x_junc) for fk, sk in zip(f_band, s11_band)],
        dtype=complex,
    )
    f_sampled_0 = float(freqs[i0])
    gamma_junc_f0 = _deembed_tee_junction_gamma(f_sampled_0, s11_f0_c, x_iris, p_iris, t_iris, a, x_junc_mm=x_junc)
    mag_gamma_junc = min(0.995, float(abs(gamma_junc_f0)))

    # Broadband minimax grid search on exact 0.1 mm grid using vectorized thick-iris ABCD model
    p_max = min(0.36 * a, 0.5 * (a - 2.4))
    p_cands = np.arange(0.4, p_max + 0.5 * grid_mm, grid_mm)
    x_hi = min(11.4, x_junc - t_iris - 0.5)
    x_cands = np.arange(2.5, x_hi + 0.5 * grid_mm, grid_mm)

    beta_arr = np.array([2.0 * math.pi / _wg_lambda_g_mm(float(fk), a) for fk in f_band], dtype=float)
    best_x = x_iris
    best_p = p_iris
    best_obj = 1e9
    best_max_mag = 1.0

    for pc in p_cands:
        p_val = float(round(float(pc), 4))
        m_arr = np.array([_thick_iris_abcd(float(fk), p_val, t_iris, a)[0] for fk in f_band], dtype=complex)
        m00, m01, m10, m11 = m_arr[:, 0, 0], m_arr[:, 0, 1], m_arr[:, 1, 0], m_arr[:, 1, 1]
        for xc in x_cands:
            x_val = float(round(float(xc), 4))
            g_r = gamma_junc_band * np.exp(-1j * 2.0 * beta_arr * (x_junc - (x_val + t_iris)))
            v_l = m00 * (1.0 + g_r) + m01 * (1.0 - g_r)
            i_l = m10 * (1.0 + g_r) + m11 * (1.0 - g_r)
            s_mag = np.abs((v_l - i_l) / np.where(np.abs(v_l + i_l) > 1e-9, v_l + i_l, 1e-9))
            mx = float(np.max(s_mag))
            # Tiny tie-break favors placing iris closer to junction (lower dispersion across band)
            obj = mx + 1e-4 * (x_hi - x_val)
            if obj < best_obj:
                best_obj = obj
                best_max_mag = mx
                best_x = x_val
                best_p = p_val

    next_x = _snap(max(2.5, min(x_hi, best_x)), grid_mm)
    next_p = _snap(max(0.4, min(p_max, best_p)), grid_mm)
    pred_max_s11_db = 20.0 * math.log10(max(best_max_mag, 1e-12))

    # Adjust septum depth ONLY if broadband minimax target cannot reach <= -21.5 dB with current junction Gamma
    next_d = d_sep
    notes: list[str] = []
    prev_round_error_wg: str | None = None
    if pred_max_s11_db > -21.5:
        step_d = -0.4 if d_sep >= 0.54 * a else 0.4
        if prev_params and prev_touchstone_path and Path(prev_touchstone_path).is_file():
            try:
                prev_d = float(prev_params["d_sep_mm"])
                if abs(d_sep - prev_d) >= 0.08:
                    pts = parse_touchstone(prev_touchstone_path, n_ports=n_Guess)
                    pf = np.asarray(pts["freqs_ghz"], dtype=float)
                    pS = np.asarray(pts["S"], dtype=complex)[:, idx_te10, :][:, :, idx_te10]
                    pi0 = int(np.argmin(np.abs(pf - f0)))
                    prev_g = _deembed_tee_junction_gamma(
                        float(pf[pi0]),
                        complex(pS[pi0, 0, 0]),
                        float(prev_params["x_iris_mm"]),
                        float(prev_params["p_iris_mm"]),
                        float(prev_params.get("t_iris_mm", t_iris)),
                        a,
                        x_junc_mm=x_junc,
                    )
                    dg_dd = (mag_gamma_junc - float(abs(prev_g))) / (d_sep - prev_d)
                    step_d = -0.4 if dg_dd > 0 else 0.4
            except (OSError, ValueError, KeyError, IndexError) as exc:
                prev_round_error_wg = f"{type(exc).__name__}: {exc}"
        next_d = _snap(max(0.38 * a, min(0.78 * a, d_sep + step_d)), grid_mm)
        notes.append(
            f"Thick-iris broadband minimax ({pred_max_s11_db:.1f} dB > -21.5 dB; |Gamma_junc|={mag_gamma_junc:.3f}) -> step d_sep {d_sep:.1f}->{next_d:.1f} mm"
        )
    else:
        notes.append(
            f"Hold septum d_sep={d_sep:.1f} mm (|Gamma_junc|={mag_gamma_junc:.3f}); broadband minimax predicts {pred_max_s11_db:.1f} dB at x_iris={next_x:.1f}, p_iris={next_p:.1f} mm"
        )

    notes.append(f"Thick-iris ABCD target: d_sep={next_d:.1f} mm, x_iris={next_x:.1f} mm, p_iris={next_p:.1f} mm")

    next_payload = {
        "template": "wr34_hplane_tee",
        "d_sep_mm": next_d,
        "x_iris_mm": next_x,
        "p_iris_mm": next_p,
        "w_sep_mm": round(w_sep, 3),
        "t_iris_mm": round(t_iris, 3),
        "fillet_mm": round(fillet, 3),
        "a_mm": a,
        "b_mm": b,
    }
    return {
        "status": "HFSS_DIAGNOSTIC",
        "topology_kind": "wr34_hplane_tee",
        "hfss_measured": {
            "band_ghz": [f_lo, f_hi],
            "max_s11_db": round(float(np.max(s11_db[m])), 3) if np.any(m) else round(float(s11_db[i0]), 3),
            "s11_f0_db": round(float(s11_db[i0]), 3),
            "s11_f0_complex": [round(s11_f0_c.real, 5), round(s11_f0_c.imag, 5)],
            "f_notch_ghz": round(float(freqs[i_notch]), 4),
            "s11_notch_db": round(float(s11_db[i_notch]), 3),
            "min_s21_db": round(float(np.min(s21_db[m])), 3) if np.any(m) else round(float(s21_db[i0]), 3),
            "min_s31_db": round(float(np.min(s31_db[m])), 3) if np.any(m) else round(float(s31_db[i0]), 3),
            "max_imbalance_db": round(float(np.max(imb_db[m])), 4) if np.any(m) else round(float(imb_db[i0]), 4),
        },
        "extrapolated_candidate": {
            "status": "CANDIDATE",
            "verification_status": _G2_LABEL,
            "disclaimer": _G2_LABEL,
            "thick_iris_model": "marcuvitz_waveguide_section_abcd",
            "lambda_g_f0_mm": round(lg0, 3),
            "bare_junction_gamma_mag": round(mag_gamma_junc, 4),
            "predicted_minimax_s11_db": round(pred_max_s11_db, 3),
            **({"prev_round_error": prev_round_error_wg} if prev_round_error_wg else {}),
            "action_summary": notes,
            "recommended_next_params": {
                "d_sep_mm": next_d,
                "x_iris_mm": next_x,
                "p_iris_mm": next_p,
            },
            "next_compile_topology_payload": next_payload,
        },
    }
