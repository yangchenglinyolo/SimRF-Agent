"""Zero-HFSS-cost M1 Physics & Mathematical Reduction Toolbox (Tools 1-9, 15-17, 19-22).

Pure NumPy + Python stdlib implementations grounded in microwave first principles:
1. Multiport energy dissipation matrix eigendecomposition D(f) = I - S^H S
2. Symmetry eigenmode decomposition (U2 even/odd & C4 cyclic DFT F4)
3. Exact SRF feed-array cascade & mutual-coupling perturbation
4. Group delay & broadband phase dispersion decomposition
5. Bode-Fano broadband matching physical limit
6. Normalized impedance quadrant classification & steep-notch slope robustness
7. Windowed IFFT Time-Domain Reflectometry (TDR) impulse response
8. C4 eigenmode axial ratio (AR) & cross-polarization discrimination (XPD)
9. Parameter sensitivity Jacobian SVD & null-space / uncontrollability diagnostics
15. Characteristic Mode Analysis (CMA) on impedance matrix
16. Relaxed Vector Fitting (VF) pole-residue extraction
17. Coupling matrix / external-Q in-band summary
19. Active scan reflection & Total Active Reflection Coefficient (TARC)
20. Kramers-Kronig discrete Hilbert causality verification
21. Two-port T-matrix fixture de-embedding
22. Rollett stability factor K, mu-factor, MSG/MAG & stability circles
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

_C0_M_PER_S = 2.99792458e8


def _band_indices_with_flag(
    freqs: np.ndarray,
    target_band_ghz: tuple[float, float] | list[float] | None,
) -> tuple[np.ndarray, bool]:
    if target_band_ghz is not None and len(target_band_ghz) == 2:
        lo, hi = float(target_band_ghz[0]), float(target_band_ghz[1])
        idx = np.where((freqs >= lo - 1e-9) & (freqs <= hi + 1e-9))[0]
        if idx.size > 0:
            return idx, False
        return np.arange(freqs.size, dtype=int), True
    return np.arange(freqs.size, dtype=int), False


def _band_indices(freqs: np.ndarray, target_band_ghz: tuple[float, float] | list[float] | None) -> np.ndarray:
    idx, _fallback = _band_indices_with_flag(freqs, target_band_ghz)
    return idx


def _c4_dft_matrix() -> np.ndarray:
    """Unitary C4 cyclic DFT basis F4: cols = [common, RHCP_SRF(1,-j,-1,j), alt, LHCP(1,j,-1,-j)]."""
    return 0.5 * np.array(
        [
            [1.0 + 0j, 1.0 + 0j, 1.0 + 0j, 1.0 + 0j],
            [1.0 + 0j, -1j, -1.0 + 0j, 1j],
            [1.0 + 0j, -1.0 + 0j, 1.0 + 0j, -1.0 + 0j],
            [1.0 + 0j, 1j, -1.0 + 0j, -1j],
        ],
        dtype=np.complex128,
    )


def _safe_db(mag: float) -> float:
    return float(20.0 * math.log10(max(float(mag), 1e-12)))


def _interp_complex_s(src_freqs: np.ndarray, src_s: np.ndarray, dst_freqs: np.ndarray) -> np.ndarray:
    if src_freqs.size == dst_freqs.size and np.allclose(src_freqs, dst_freqs, rtol=0.0, atol=1e-9):
        return src_s.astype(np.complex128, copy=False)
    n_ports = src_s.shape[1]
    out = np.empty((dst_freqs.size, n_ports, n_ports), dtype=np.complex128)
    for i in range(n_ports):
        for j in range(n_ports):
            re = np.interp(dst_freqs, src_freqs, np.real(src_s[:, i, j]))
            im = np.interp(dst_freqs, src_freqs, np.imag(src_s[:, i, j]))
            out[:, i, j] = re + 1j * im
    return out


# ---------------------------------------------------------------------------
# Tool 1: Multiport Energy Dissipation Matrix Eigendecomposition
# ---------------------------------------------------------------------------
def dissipation_eigenmodes(ts_parsed: dict[str, Any], passivity_tol: float = 0.01) -> dict[str, Any]:
    """Tool 1: Compute D(f) = I - S^H(f)S(f) eigenvalues and lossiest excitation eigenmode."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_f, n_ports, _ = s_mat.shape
    eye = np.eye(n_ports, dtype=np.complex128)

    d_stack = eye[None, :, :] - np.einsum("fki,fkj->fij", np.conj(s_mat), s_mat)
    d_herm = 0.5 * (d_stack + np.conj(np.swapaxes(d_stack, -1, -2)))
    evals_all, evecs_all = np.linalg.eigh(d_herm)
    min_flat = int(np.argmin(evals_all[:, 0]))
    max_flat = int(np.argmax(evals_all[:, -1]))
    min_eig = float(evals_all[min_flat, 0])
    min_freq = float(freqs[min_flat])
    max_eig = float(evals_all[max_flat, -1])
    max_freq = float(freqs[max_flat])
    max_vec = evecs_all[max_flat, :, -1]

    # Phase-normalize dominant eigenvector to its largest magnitude entry
    idx_dom = int(np.argmax(np.abs(max_vec)))
    if abs(max_vec[idx_dom]) > 1e-12:
        max_vec = max_vec * np.exp(-1j * np.angle(max_vec[idx_dom]))

    v_abs = np.abs(max_vec)
    v_deg = np.degrees(np.angle(max_vec))
    power_frac = np.square(v_abs) / max(float(np.sum(np.square(v_abs))), 1e-12)
    if n_ports == 1 or float(np.max(power_frac)) > 0.90:
        lossiest_mode = "single_port"
    else:
        even_proj = abs(float(np.abs(np.sum(max_vec)) / math.sqrt(n_ports)))
        if even_proj >= 0.85:
            lossiest_mode = "even_in_phase"
        elif float(np.abs(np.sum(max_vec))) <= 0.30 * math.sqrt(n_ports):
            # Distinguish true ~180-deg anti-phase differential modes from quadrature/circular/mixed null-sum modes
            sig_entries = [max_vec[idx] for idx in range(n_ports) if abs(max_vec[idx]) > 0.15 * float(np.max(v_abs))]
            all_real_bipolar = all(abs(abs(np.angle(e)) - math.pi) < 0.45 or abs(np.angle(e)) < 0.45 for e in sig_entries)
            lossiest_mode = "odd_anti_phase" if all_real_bipolar else "non_even"
        else:
            lossiest_mode = "mixed_mode"

    return {
        "tool": "tool_1_dissipation_eigenmodes",
        "n_ports": int(n_ports),
        "lambda_min": round(min_eig, 6),
        "lambda_min_freq_ghz": round(min_freq, 4),
        "lambda_max": round(max_eig, 6),
        "lambda_max_freq_ghz": round(max_freq, 4),
        "passivity_ok": bool(min_eig >= -abs(float(passivity_tol))),
        "lossiest_mode": lossiest_mode,
        "v_max_abs": [0.0 if (v := round(float(x), 4)) == 0.0 else v for x in v_abs],
        "v_max_deg": [0.0 if (v := round(float(x), 2)) == 0.0 else v for x in v_deg],
    }


# ---------------------------------------------------------------------------
# Tool 8: C4 Eigenmode Axial Ratio & Cross-Polarization Discrimination
# ---------------------------------------------------------------------------
def axial_ratio_from_c4_modes(c_mode_or_a: Any, *, already_mode_domain: bool = False) -> dict[str, Any]:
    """Tool 8: Analytical AR & XPD upper bound from 4-port C4 modal coefficients or port excitations."""
    vec = np.asarray(c_mode_or_a, dtype=np.complex128).reshape(-1)
    if vec.size != 4:
        raise ValueError(f"axial_ratio_from_c4_modes expects length-4 vector, got {vec.size}")
    if already_mode_domain:
        c_mode = vec
    else:
        c_mode = np.conj(_c4_dft_matrix()).T @ vec

    mag_c1 = float(abs(c_mode[1]))
    mag_c3 = float(abs(c_mode[3]))
    if max(mag_c1, mag_c3) < 1e-6:
        return {
            "tool": "tool_8_axial_ratio_c4",
            "domain": "port_dft_not_farfield",
            "status": "no_circular_excitation",
            "primary_mode": None,
            "co_pol_mag": round(max(mag_c1, mag_c3), 6),
            "cross_pol_mag": round(min(mag_c1, mag_c3), 6),
            "cross_ratio_rho": None,
            "ar_db": None,
            "xpd_db": None,
            "passes_3db": False,
            "passes_1db": False,
        }

    # Pick dominant circular polarization sense (handles pure c3 / LHCP as well as RHCP)
    if mag_c3 > mag_c1:
        primary_mode = "c3"
        co_mag, cross_mag = mag_c3, mag_c1
    else:
        primary_mode = "c1"
        co_mag, cross_mag = mag_c1, mag_c3

    rho = min(cross_mag / max(co_mag, 1e-12), 0.999999)
    ar_db = float(20.0 * math.log10((1.0 + rho) / max(1.0 - rho, 1e-9)))
    xpd_db = float(-20.0 * math.log10(max(rho, 1e-12)))
    return {
        "tool": "tool_8_axial_ratio_c4",
        "domain": "port_dft_not_farfield",
        "status": "ok",
        "primary_mode": primary_mode,
        "co_pol_mag": round(co_mag, 5),
        "cross_pol_mag": round(cross_mag, 5),
        "cross_ratio_rho": round(rho, 6),
        "ar_db": round(ar_db, 4),
        "xpd_db": round(xpd_db, 3),
        "passes_3db": bool(ar_db <= 3.0),
        "passes_1db": bool(ar_db <= 1.0),
    }


# ---------------------------------------------------------------------------
# Tool 2: Symmetry Group Eigenmode Decomposition (U2 Even/Odd & C4 DFT)
# ---------------------------------------------------------------------------
def symmetry_eigenmode_decomp(
    ts_parsed: dict[str, Any],
    band_idx: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Tool 2: Project symmetric multiport networks onto U2 even/odd and/or C4 DFT eigenmodes."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_f, n_ports, _ = s_mat.shape
    idx = np.asarray(band_idx, dtype=int) if band_idx is not None else np.arange(n_f, dtype=int)
    if idx.size == 0:
        idx = np.arange(n_f, dtype=int)

    out: dict[str, Any] = {"tool": "tool_2_symmetry_eigenmodes", "n_ports": int(n_ports)}

    # Even/odd U2 decomposition on symmetric output/through pair
    if n_ports >= 2:
        u2 = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
        pair = (1, 2) if n_ports >= 3 else (0, 1)
        sub2 = s_mat[np.ix_(idx, pair, pair)]
        eo = np.einsum("ai,fij,jb->fab", np.conj(u2).T, sub2, u2)
        eo_coup = float(max(np.max(np.abs(eo[:, 0, 1])), np.max(np.abs(eo[:, 1, 0]))))
        out["even_odd_pair"] = list(pair)
        out["even_odd_coupling_max"] = round(eo_coup, 5)

    # C4 cyclic DFT for 4+ port networks (4-port arrays/couplers or 5-port 1-to-4 feed networks)
    if n_ports >= 4:
        f4 = _c4_dft_matrix()
        out_ports = (1, 2, 3, 4) if n_ports >= 5 else (0, 1, 2, 3)
        sub4 = s_mat[np.ix_(idx, out_ports, out_ports)]
        s_mode = np.einsum("ai,fij,jb->fab", np.conj(f4).T, sub4, f4)
        mask_offdiag = ~np.eye(4, dtype=bool)
        mode_conv_max = float(np.max(np.abs(s_mode[:, mask_offdiag])))

        # Normalize excitation column s_21 to unit norm only when independent feed port 0 exists (5+ ports)
        mid_k = int(idx.size // 2)
        if n_ports >= 5:
            exc_vec = s_mat[np.ix_(idx, out_ports, [0])][..., 0]
            norms = np.linalg.norm(exc_vec, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            c_modes = np.einsum("ai,fi->fa", np.conj(f4).T, exc_vec / norms)

            worst_ar: float | None = None
            worst_rho: float | None = None
            target_rhcp_center: float | None = float(abs(c_modes[mid_k, 1]))
            for r_k in range(c_modes.shape[0]):
                ar_info = axial_ratio_from_c4_modes(c_modes[r_k], already_mode_domain=True)
                if ar_info["ar_db"] is not None and (worst_ar is None or ar_info["ar_db"] > worst_ar):
                    worst_ar = ar_info["ar_db"]
                    worst_rho = ar_info["cross_ratio_rho"]
            ar_status = "ok" if worst_ar is not None else "no_circular_excitation"
        else:
            target_rhcp_center = None
            worst_rho = None
            worst_ar = None
            ar_status = "not_applicable_no_independent_feed_port"

        out["c4_eigenmode"] = {
            "domain": "port_dft_not_farfield",
            "output_ports": list(out_ports),
            "target_rhcp_mag": round(target_rhcp_center, 5) if target_rhcp_center is not None else None,
            "cross_lhcp_ratio": round(worst_rho, 6) if worst_rho is not None else None,
            "mode_conversion_max": round(mode_conv_max, 5),
            "implied_AR_dB": round(worst_ar, 4) if worst_ar is not None else None,
            "ar_status": ar_status,
            "center_freq_ghz": round(float(freqs[idx[mid_k]]), 4),
        }

    return out


# ---------------------------------------------------------------------------
# Tool 3: Exact SRF Feed-Array Cascade & Mutual-Coupling Perturbation
# ---------------------------------------------------------------------------
def cascade_feed_array_srf(
    feed_ts: dict[str, Any],
    array_ts: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Tool 3: Cascade (M+1)-port feed S_feed with M-port array S_A and compute Gamma_in & delta a_A."""
    freqs = np.asarray(feed_ts["freqs_ghz"], dtype=float)
    s_feed = np.asarray(feed_ts["S"], dtype=np.complex128)
    s_arr_raw = np.asarray(array_ts["S"], dtype=np.complex128)
    arr_freqs = np.asarray(array_ts["freqs_ghz"], dtype=float)
    feed_z0 = float(feed_ts.get("z0_ohm", 50.0))
    arr_z0 = float(array_ts.get("z0_ohm", 50.0))
    if abs(feed_z0 - arr_z0) > 1e-6:
        raise ValueError(f"Reference impedance mismatch between feed ({feed_z0} ohm) and array ({arr_z0} ohm)")

    ov_lo = max(float(freqs[0]), float(arr_freqs[0]))
    ov_hi = min(float(freqs[-1]), float(arr_freqs[-1]))
    if ov_lo > ov_hi + 1e-9:
        raise ValueError("Feed and array frequency sweeps do not overlap")

    n_feed = s_feed.shape[1]
    n_arr = s_arr_raw.shape[1]
    if n_feed < n_arr + 1:
        raise ValueError(f"Feed ports ({n_feed}) must be >= array ports + 1 ({n_arr + 1})")

    ov_mask = (freqs >= ov_lo - 1e-9) & (freqs <= ov_hi + 1e-9)
    ov_freqs = freqs[ov_mask]
    s_feed_ov = s_feed[ov_mask]
    s_arr = _interp_complex_s(arr_freqs, s_arr_raw, ov_freqs)
    idx, out_of_band = _band_indices_with_flag(ov_freqs, target_band_ghz)
    eye_m = np.eye(n_arr, dtype=np.complex128)

    iso_s11_db: list[float] = []
    casc_s11_db: list[float] = []
    pert_mags: list[float] = []
    ar_vals: list[float] = []
    singular_loop_count = 0

    for k in idx:
        s11 = s_feed_ov[k, 0, 0]
        s12 = s_feed_ov[k, 0, 1 : n_arr + 1]
        s21 = s_feed_ov[k, 1 : n_arr + 1, 0]
        s22 = s_feed_ov[k, 1 : n_arr + 1, 1 : n_arr + 1]
        sa = s_arr[k]

        loop_mat = eye_m - s22 @ sa
        try:
            a_arr = np.linalg.solve(loop_mat, s21)
        except np.linalg.LinAlgError:
            singular_loop_count += 1
            a_arr = np.linalg.lstsq(loop_mat, s21, rcond=None)[0]

        gamma_in = s11 + s12 @ (sa @ a_arr)
        delta_a = a_arr - s21

        iso_s11_db.append(_safe_db(abs(s11)))
        casc_s11_db.append(_safe_db(abs(gamma_in)))
        pert_mags.append(float(np.linalg.norm(delta_a)))
        if n_arr == 4:
            ar_k = axial_ratio_from_c4_modes(a_arr, already_mode_domain=False)["ar_db"]
            if ar_k is not None:
                ar_vals.append(ar_k)

    worst_iso = max(iso_s11_db)
    worst_casc = max(casc_s11_db)
    res: dict[str, Any] = {
        "tool": "tool_3_srf_cascade",
        "circuit_level_prediction_unverified_by_hfss": True,
        "status": "candidate_unverified_by_hfss",
        "array_ports": int(n_arr),
        "evaluated_points": int(idx.size),
        "out_of_band_fallback": out_of_band,
        "singular_loop_count": singular_loop_count,
        "worst_isolated_s11_db": round(float(worst_iso), 3),
        "worst_cascaded_s11_db": round(float(worst_casc), 3),
        "reflection_cancellation_db": round(float(worst_iso - worst_casc), 3),
        "max_coupling_perturbation_mag": round(float(max(pert_mags)), 5),
    }
    if ar_vals:
        res["worst_cascaded_ar_db"] = round(float(max(ar_vals)), 4)
        res["mean_cascaded_ar_db"] = round(float(sum(ar_vals) / len(ar_vals)), 4)
    return res


# ---------------------------------------------------------------------------
# Tool 4: Broadband Phase & Group-Delay Dispersion Decomposition
# ---------------------------------------------------------------------------
def group_delay_dispersion(
    ts_parsed: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    port_pair: tuple[int, int] = (1, 0),
    ref_pair: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Tool 4: Compute group delay tau_g (ps) and differential dispersion across the evaluation band."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    if freqs.size < 3:
        return {"tool": "tool_4_group_delay", "available": False, "reason": "insufficient_freq_points"}

    pi, pj = port_pair
    if pi >= n_ports or pj >= n_ports:
        pi, pj = (1, 0) if n_ports >= 2 else (0, 0)
    idx, out_of_band = _band_indices_with_flag(freqs, target_band_ghz)

    phi = np.unwrap(np.angle(s_mat[:, pi, pj]))
    dphi_df = np.gradient(phi, freqs)
    tau_g_ps = -(1000.0 / (2.0 * math.pi)) * dphi_df  # freqs in GHz -> ns * 1000 = ps
    band_tau = tau_g_ps[idx]

    out: dict[str, Any] = {
        "tool": "tool_4_group_delay",
        "available": True,
        "out_of_band_fallback": out_of_band,
        "port_pair": [int(pi), int(pj)],
        "mean_tau_g_ps": round(float(np.mean(band_tau)), 3),
        "max_tau_g_ps": round(float(np.max(band_tau)), 3),
        "tau_g_variation_ps": round(float(np.max(band_tau) - np.min(band_tau)), 3),
    }

    if ref_pair is None and n_ports >= 3 and (pi, pj) != (2, 0):
        ref_pair = (2, 0)
    if ref_pair is not None and max(ref_pair) < n_ports:
        ri, rj = ref_pair
        phi_ref = np.unwrap(np.angle(s_mat[:, ri, rj]))
        delta_phi = phi - phi_ref
        delta_tau_ps = -(1000.0 / (2.0 * math.pi)) * np.gradient(delta_phi, freqs)
        band_dphi_deg = np.degrees(delta_phi[idx])
        mid = int(band_dphi_deg.size // 2)
        out["ref_pair"] = [int(ri), int(rj)]
        out["group_delay_diff_ps"] = round(float(np.mean(delta_tau_ps[idx])), 3)
        out["phase_center_deg"] = round(float(((band_dphi_deg[mid] + 180.0) % 360.0) - 180.0), 3)
        out["band_edge_phase_spread_deg"] = round(float(np.max(band_dphi_deg) - np.min(band_dphi_deg)), 3)

    return out


# ---------------------------------------------------------------------------
# Tool 5: Bode-Fano Broadband Matching Limit
# ---------------------------------------------------------------------------
def bode_fano_limit(
    ts_parsed: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    s11_limit_db: float = -10.0,
    port_index: int = 0,
    load_q_override: float | None = None,
) -> dict[str, Any]:
    """Tool 5: Estimate loaded Q_L and theoretical Bode-Fano |Gamma_min| lower bound in target band."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    z0 = float(ts_parsed.get("z0_ohm", 50.0))
    idx, out_of_band = _band_indices_with_flag(freqs, target_band_ghz)
    if out_of_band:
        return {
            "tool": "tool_5_bode_fano",
            "available": False,
            "advisory_only": True,
            "circuit_level_prediction_unverified_by_hfss": True,
            "out_of_band": True,
            "out_of_band_fallback": False,
            "port_index": int(port_index),
            "reason": "no_sweep_points_in_target_band",
        }
    f_lo, f_hi = float(freqs[idx[0]]), float(freqs[idx[-1]])
    f0 = 0.5 * (f_lo + f_hi)
    fbw = max((f_hi - f_lo) / max(f0, 1e-6), 1e-4)

    sii = s_mat[:, port_index, port_index]
    is_heuristic = load_q_override is None or float(load_q_override) <= 0
    if not is_heuristic:
        q_est = float(load_q_override)
    else:
        # Estimate Q_L from reactance slope at center frequency: Q ~ (omega0 / 2R) |dX/domega|
        denom = np.where(np.abs(1.0 - sii) > 1e-6, 1.0 - sii, 1e-6)
        z_in = z0 * (1.0 + sii) / denom
        if freqs.size >= 3:
            dx_df = np.gradient(np.imag(z_in), freqs)
            r_in = np.maximum(np.abs(np.real(z_in)), 1.0)
            mid_global = int(np.argmin(np.abs(freqs - f0)))
            q_slope = (f0 / (2.0 * float(r_in[mid_global]))) * abs(float(dx_df[mid_global]))
        else:
            q_slope = 0.5
        s_mag_worst = float(np.max(np.abs(sii[idx])))
        if s_mag_worst < 0.1:
            q_est = max(0.5, min(200.0, q_slope))
        else:
            q_est = max(0.5, min(200.0, max(q_slope, 0.5 / max(fbw * max(1.0 - s_mag_worst, 0.05), 0.1))))

    gamma_min = math.exp(-math.pi / max(q_est * fbw, 1e-6))
    gamma_min_db = _safe_db(gamma_min)
    margin_db = float(s11_limit_db) - gamma_min_db  # Positive -> target is achievable above Bode-Fano floor
    near_lim = bool(margin_db < 1.5 and (not is_heuristic or float(np.max(np.abs(sii[idx]))) >= 0.1))
    return {
        "tool": "tool_5_bode_fano",
        "advisory_only": is_heuristic,
        "circuit_level_prediction_unverified_by_hfss": True,
        "out_of_band_fallback": out_of_band,
        "port_index": int(port_index),
        "center_ghz": round(f0, 4),
        "fbw": round(fbw, 4),
        "estimated_q_l": round(q_est, 3),
        "s11_limit_db": round(float(s11_limit_db), 3),
        "bode_fano_gamma_min_db": round(gamma_min_db, 3),
        "margin_to_bode_fano_db": round(margin_db, 3),
        "near_physical_limit": near_lim,
    }


# ---------------------------------------------------------------------------
# Tool 6: Normalized Impedance Quadrant & Deep-Notch Slope Robustness
# ---------------------------------------------------------------------------
def impedance_quadrant_and_notch_robustness(
    ts_parsed: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    port_index: int = 0,
) -> dict[str, Any]:
    """Tool 6: Classify normalized z = r + jx mismatch quadrant and flag steep >150 dB/GHz notches."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    idx, out_of_band = _band_indices_with_flag(freqs, target_band_ghz)
    sii = s_mat[:, port_index, port_index]
    i_worst = int(idx[int(np.argmax(np.abs(sii[idx])))])

    def _classify_point(k: int) -> dict[str, Any]:
        g = complex(sii[k])
        denom = 1.0 - g
        z_norm = (1.0 + g) / denom if abs(denom) > 1e-9 else complex(1e4, 0.0)
        r_v, x_v = float(z_norm.real), float(z_norm.imag)
        if abs(r_v - 1.0) <= 0.15 and abs(x_v) <= 0.15:
            tag, hint = "matched", "balanced"
        elif abs(x_v) <= 0.15:
            tag = "real_impedance_ratio_mismatch"
            if r_v > 1.15:
                hint = "z_real_high_adjust_z0_or_ratio"
            elif r_v < 0.85:
                hint = "z_real_low_adjust_z0_or_ratio"
            else:
                hint = "adjust_width_z0"
        elif x_v > 0.15:
            tag = "inductive_high_r" if r_v > 1.15 else ("inductive_low_r" if r_v < 0.85 else "inductive_mismatch")
            hint = "port_plane_inductive_heuristic_sign_depends_on_electrical_length"
        else:
            tag = "capacitive_high_r" if r_v > 1.15 else ("capacitive_low_r" if r_v < 0.85 else "capacitive_mismatch")
            hint = "port_plane_capacitive_heuristic_sign_depends_on_electrical_length"
        return {
            "port": f"P{port_index + 1}",
            "freq_ghz": round(float(freqs[k]), 4),
            "r_norm": round(r_v, 4),
            "x_norm": round(x_v, 4),
            "tag": tag,
            "directional_hint": hint,
        }

    center_k = int(idx[idx.size // 2])
    robustness_flags: list[dict[str, Any]] = []
    if freqs.size >= 3:
        pairs = [("S11", 0, 0)]
        if n_ports >= 2:
            pairs.append(("S21", 1, 0))
        if n_ports >= 3:
            pairs.append(("S31", 2, 0))
        for label, pi, pj in pairs:
            mag_db = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, pi, pj]), 1e-12))
            df_step = np.maximum(np.diff(freqs), 1e-9)
            fwd = np.abs(np.diff(mag_db) / df_step)
            slopes_fwd = np.concatenate([fwd, fwd[-1:]])
            slopes_bwd = np.concatenate([fwd[:1], fwd])
            slopes = np.maximum(np.abs(np.gradient(mag_db, freqs)), np.maximum(slopes_fwd, slopes_bwd))
            flagged = np.where((mag_db < -25.0) & (slopes > 150.0))[0]
            if flagged.size > 0:
                best_k = int(flagged[int(np.argmax(slopes[flagged]))])
                robustness_flags.append(
                    {
                        "param": label,
                        "freq_ghz": round(float(freqs[best_k]), 4),
                        "level_db": round(float(mag_db[best_k]), 2),
                        "slope_db_per_ghz": round(float(slopes[best_k]), 1),
                        "flag": "low_confidence_notch",
                    }
                )

    return {
        "tool": "tool_6_impedance_and_notch",
        "out_of_band_fallback": out_of_band,
        "impedance_center": _classify_point(center_k),
        "impedance_worst": _classify_point(i_worst),
        "robustness_flags": robustness_flags,
    }


# ---------------------------------------------------------------------------
# Tool 7: Windowed IFFT Time-Domain Reflectometry (TDR)
# ---------------------------------------------------------------------------
TDR_RESOLUTION_FRACTION = 0.3   # localize only when dz < 0.3 * device length


def tdr_impulse_response(
    ts_parsed: dict[str, Any],
    port_i: int = 0,
    port_j: int = 0,
    eps_eff: float = 2.5,
    window: str = "hann",
    device_length_mm: float | None = None,
) -> dict[str, Any]:
    """Tool 7: Compute windowed IFFT impulse response h_ij(t) and physical discontinuity distances (mm).

    Spatial resolution is dz = c / (2 sqrt(eps_eff) B) for reflection. A narrow sweep gives a
    dz larger than the structure, and the peaks are then window sidelobes, not faults. Peaks
    are reported as localizable only when dz < 0.3 * device_length_mm; without a device length
    the gate is unknown and the peaks must not be used to place a discontinuity.
    """
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    pi = min(max(0, port_i), n_ports - 1)
    pj = min(max(0, port_j), n_ports - 1)
    if freqs.size < 4:
        return {"tool": "tool_7_tdr_ifft", "available": False, "reason": "insufficient_freq_points"}

    s_ij = s_mat[:, pi, pj]
    f_uniform = np.linspace(float(freqs[0]), float(freqs[-1]), freqs.size)
    if not np.allclose(freqs, f_uniform, atol=1e-6):
        s_ij = np.interp(f_uniform, freqs, np.real(s_ij)) + 1j * np.interp(f_uniform, freqs, np.imag(s_ij))
        freqs_u = f_uniform
    else:
        freqs_u = freqs

    n_f = freqs_u.size
    win = np.kaiser(n_f, 6.0) if str(window).lower() == "kaiser" else np.hanning(n_f)
    win = win / max(float(np.mean(win)), 1e-12)
    n_fft = max(512, int(2 ** math.ceil(math.log2(max(n_f * 8, 64)))))
    h_t = np.fft.ifft(s_ij * win, n=n_fft)
    h_mag = np.abs(h_t)

    df_hz = max((float(freqs_u[-1]) - float(freqs_u[0])) * 1e9 / max(n_f - 1, 1), 1.0)
    bw_hz = max((float(freqs_u[-1]) - float(freqs_u[0])) * 1e9, 1.0)
    dt_s = 1.0 / (n_fft * df_hz)
    half_n = n_fft // 2
    round_trip = 2.0 if pi == pj else 1.0
    sqrt_eps = math.sqrt(max(float(eps_eff), 1.0))
    z_mm = np.arange(half_n, dtype=float) * dt_s * _C0_M_PER_S * 1000.0 / (round_trip * sqrt_eps)
    dz_mm = (_C0_M_PER_S * 1000.0) / (round_trip * bw_hz * sqrt_eps)

    mag_half = h_mag[:half_n]
    peak_indices = [
        k for k in range(1, half_n - 1) if mag_half[k] >= mag_half[k - 1] and mag_half[k] >= mag_half[k + 1]
    ]
    if 0 < half_n and (half_n == 1 or mag_half[0] >= mag_half[1]):
        peak_indices.insert(0, 0)
    peak_indices.sort(key=lambda k: float(mag_half[k]), reverse=True)

    top_peaks = [
        {"z_mm": round(float(z_mm[k]), 2), "t_ns": round(float(k * dt_s * 1e9), 4), "magnitude": round(float(mag_half[k]), 5)}
        for k in peak_indices[:3]
    ]

    e_total = float(np.sum(np.square(mag_half)))
    split_k = min(half_n - 1, max(1, int(0.45 * half_n)))
    e_late = float(np.sum(np.square(mag_half[split_k:])))
    late_ratio = e_late / max(e_total, 1e-18)

    if device_length_mm is None:
        gate = {"localizable": None, "reason": "device_length_mm not given; peaks are not localized"}
    else:
        limit = TDR_RESOLUTION_FRACTION * float(device_length_mm)
        ok = bool(dz_mm < limit)
        gate = {"localizable": ok, "limit_mm": round(limit, 2), "reason":
                "resolution finer than 0.3 x device length" if ok else
                f"dz={dz_mm:.1f} mm >= 0.3 x {float(device_length_mm):.1f} mm; widen the sweep or skip TDR"}
    return {
        "tool": "tool_7_tdr_ifft",
        "available": True,
        "port_pair": [int(pi), int(pj)],
        "eps_eff": float(eps_eff),
        "spatial_resolution_mm": round(float(dz_mm), 2),
        "resolution_gate": gate,
        # Peak positions are withheld when the resolution gate does not pass.
        "top_peaks": top_peaks if gate["localizable"] else [],
        "late_ringing_ratio": round(float(late_ratio), 4),
        "resonant_ringing_detected": bool(late_ratio > 0.12),
    }


# ---------------------------------------------------------------------------
# Tool 9: Parameter Sensitivity Jacobian Matrix SVD
# ---------------------------------------------------------------------------
def jacobian_sensitivity_svd(
    param_matrix: Any,
    metric_matrix: Any,
    param_names: list[str],
    metric_names: list[str],
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Tool 9: Estimate local Jacobian J = dm/dtheta and decompose via SVD for null space & dominant axis."""
    x = np.asarray(param_matrix, dtype=float)
    y = np.asarray(metric_matrix, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if x.shape[0] != y.shape[0]:
        return {"tool": "tool_9_jacobian_svd", "available": False, "reason": "parameter and metric rows differ"}
    # Cold-start gate: a full-rank local Jacobian with a residual needs N >= p + 2 solved samples.
    if x.shape[0] < x.shape[1] + 2:
        return {"tool": "tool_9_jacobian_svd", "available": False,
                "reason": f"needs at least p+2={x.shape[1] + 2} solved samples of the same topology, has {x.shape[0]}"}

    dx = x - np.mean(x, axis=0, keepdims=True)
    dy = y - np.mean(y, axis=0, keepdims=True)
    # Solve dx @ J^T ≈ dy with small ridge regularization
    xtx = dx.T @ dx + float(ridge) * np.eye(dx.shape[1])
    j_t = np.linalg.solve(xtx, dx.T @ dy)
    j_mat = j_t.T  # shape (q_metrics, p_params)

    u, svals, vt = np.linalg.svd(j_mat, full_matrices=True)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    rank_eff = int(np.sum(svals > 0.05 * max(s_max, 1e-12))) if svals.size > 0 else 0
    s_min_nz = float(svals[min(rank_eff - 1, svals.size - 1)]) if rank_eff > 0 else 0.0
    cond_num = (s_max / max(s_min_nz, 1e-12)) if rank_eff > 0 else float("inf")

    dom_vec = {param_names[idx]: round(float(vt[0, idx]), 4) for idx in range(len(param_names))} if vt.size > 0 else {}
    null_dirs: list[dict[str, float]] = []
    for k in range(rank_eff, vt.shape[0]):
        null_dirs.append({param_names[idx]: round(float(vt[k, idx]), 4) for idx in range(len(param_names))})

    # Left singular vectors beyond effective rank indicate uncontrollable metric directions
    q_m = len(metric_names)
    uncontrollable_ratio = float(max(0, q_m - rank_eff) / max(q_m, 1))
    uncontrollable_dirs = [
        {metric_names[idx]: round(float(u[idx, k]), 4) for idx in range(q_m)}
        for k in range(rank_eff, q_m)
    ]

    return {
        "tool": "tool_9_jacobian_svd",
        "available": True,
        "param_names": list(param_names),
        "metric_names": list(metric_names),
        "singular_values": [round(float(v), 6) for v in svals],
        "effective_rank": rank_eff,
        "condition_number": round(float(cond_num), 3) if math.isfinite(cond_num) else 1e9,
        "dominant_param_direction": dom_vec,
        "null_space_directions": null_dirs,
        "uncontrollable_metric_ratio": round(uncontrollable_ratio, 4),
        "uncontrollable_metric_directions": uncontrollable_dirs,
    }


# ---------------------------------------------------------------------------
# Tool 15: Characteristic Mode Analysis (CMA) on Impedance Matrix
# ---------------------------------------------------------------------------
def characteristic_mode_analysis(
    z_matrix_or_ts: Any,
    freq_index: int | None = None,
    z0_ohm: float = 50.0,
    reg: float = 1e-9,
) -> dict[str, Any]:
    """Tool 15: Solve generalized CMA eigenvalue equation X J_n = lambda_n R J_n over positive-R subspace."""
    if isinstance(z_matrix_or_ts, dict) and "S" in z_matrix_or_ts:
        freqs = np.asarray(z_matrix_or_ts["freqs_ghz"], dtype=float)
        s_all = np.asarray(z_matrix_or_ts["S"], dtype=np.complex128)
        z0 = float(z_matrix_or_ts.get("z0_ohm", z0_ohm))
        k = int(freqs.size // 2) if freq_index is None else int(freq_index)
        sf = s_all[k]
        eye = np.eye(sf.shape[0], dtype=np.complex128)
        inv_svals = np.linalg.svd(eye - sf, compute_uv=False)
        if inv_svals.size == 0 or float(np.min(inv_svals)) < 1e-6:
            return {
                "tool": "tool_15_cma",
                "available": False,
                "reason": "open_circuit_singularity",
                "freq_ghz": round(float(freqs[k]), 4),
                "eigenvalues": [],
                "modal_significance": [],
                "characteristic_angles_deg": [],
                "significant_mode_count": 0,
                "radiator_resonant": False,
            }
        z_mat = z0 * np.linalg.solve(eye - sf, eye + sf)
        freq_ghz = float(freqs[k])
    else:
        z_mat = np.asarray(z_matrix_or_ts, dtype=np.complex128)
        freq_ghz = None

    z_sym = 0.5 * (z_mat + z_mat.T)
    r_mat = np.real(z_sym)
    x_mat = np.imag(z_sym)
    r_evals, r_evecs = np.linalg.eigh(0.5 * (r_mat + r_mat.T))
    floor = max(float(reg) * max(float(np.max(np.abs(r_evals))), 1.0), 1e-9)
    pos = r_evals > floor
    if not np.any(pos):
        return {
            "tool": "tool_15_cma",
            "available": False,
            "reason": "non_positive_resistance_matrix",
            "freq_ghz": round(freq_ghz, 4) if freq_ghz is not None else None,
            "eigenvalues": [],
            "modal_significance": [],
            "characteristic_angles_deg": [],
            "significant_mode_count": 0,
            "radiator_resonant": False,
        }
    q_pos = r_evecs[:, pos]
    r_inv_half = q_pos / np.sqrt(r_evals[pos])

    a_sym = r_inv_half.T @ (0.5 * (x_mat + x_mat.T)) @ r_inv_half
    a_sym = 0.5 * (a_sym + a_sym.T)
    lambdas, _u = np.linalg.eigh(a_sym)
    order = np.argsort(np.abs(lambdas))
    lambdas = lambdas[order]

    ms = 1.0 / np.sqrt(1.0 + np.square(lambdas))
    char_angles = 180.0 - np.degrees(np.arctan(lambdas))
    sig_count = int(np.sum(ms >= 0.707))
    return {
        "tool": "tool_15_cma",
        "available": True,
        "freq_ghz": round(freq_ghz, 4) if freq_ghz is not None else None,
        "eigenvalues": [round(float(v), 5) for v in lambdas],
        "modal_significance": [round(float(v), 5) for v in ms],
        "characteristic_angles_deg": [round(float(v), 2) for v in char_angles],
        "significant_mode_count": sig_count,
        "radiator_resonant": bool(np.min(np.abs(lambdas)) <= 0.1),
    }


# ---------------------------------------------------------------------------
# Tool 16: Relaxed Vector Fitting Pole-Residue Extraction
# ---------------------------------------------------------------------------
def vector_fitting_poles(
    ts_parsed: dict[str, Any],
    port_i: int = 0,
    port_j: int = 0,
    n_poles: int = 4,
    n_iters: int = 3,
) -> dict[str, Any]:
    """Tool 16: Pure-NumPy relaxed Vector Fitting extracting dominant physical resonance poles."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    pi = min(max(0, port_i), n_ports - 1)
    pj = min(max(0, port_j), n_ports - 1)
    if freqs.size < max(6, n_poles + 2):
        return {"tool": "tool_16_vector_fitting", "available": False, "reason": "insufficient_freq_points"}

    f_vals = s_mat[:, pi, pj]
    s_vals = 1j * 2.0 * math.pi * freqs  # omega in Grad/s

    n_pairs = max(1, int(n_poles) // 2)
    f_span = np.linspace(float(freqs[0]), float(freqs[-1]), n_pairs + 2)[1:-1]
    poles = []
    for fc in f_span:
        om = 2.0 * math.pi * float(fc)
        alpha = 0.05 * max(om, 0.1)
        poles.extend([complex(-alpha, om), complex(-alpha, -om)])
    poles_arr = np.asarray(poles, dtype=np.complex128)
    m_p = poles_arr.size

    def _phi_cols(sv: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
        cols = np.empty((sv.size, p_arr.size), dtype=np.complex128)
        for idx_p, p in enumerate(p_arr):
            if abs(p.imag) < 1e-12:
                cols[:, idx_p] = 1.0 / (sv - p)
            else:
                cols[:, idx_p] = 1.0 / (sv - p)
        return cols

    for _ in range(max(1, int(n_iters))):
        phi = _phi_cols(s_vals, poles_arr)
        # Standard Sanathanan-Koerner / Gustavesen VF: sigma(inf) fixed at 1 -> [phi, 1, -diag(f)*phi] * [r; d; r_tilde] ≈ f
        n_f = s_vals.size
        a_sys = np.zeros((n_f, 2 * m_p + 1), dtype=np.complex128)
        a_sys[:, :m_p] = phi
        a_sys[:, m_p] = 1.0
        a_sys[:, m_p + 1 :] = -(f_vals[:, None]) * phi
        b_sys = f_vals

        sol, *_ = np.linalg.lstsq(a_sys, b_sys, rcond=None)
        c_tilde = sol[m_p + 1 :]
        h_mat = np.diag(poles_arr) - np.ones((m_p, 1), dtype=np.complex128) @ c_tilde.reshape(1, -1)
        new_poles = np.linalg.eigvals(h_mat)
        # Enforce strict left-half-plane causal poles
        new_poles = np.where(np.real(new_poles) >= -1e-4, -np.abs(np.real(new_poles)) - 1e-3 + 1j * np.imag(new_poles), new_poles)
        poles_arr = new_poles

    # Final residue fit: f(s) ≈ sum r_m / (s - p_m) + d
    phi_f = _phi_cols(s_vals, poles_arr)
    design = np.column_stack([phi_f, np.ones(s_vals.size, dtype=np.complex128)])
    coeff, *_ = np.linalg.lstsq(design, f_vals, rcond=None)
    f_hat = design @ coeff
    fit_rmse = float(np.sqrt(np.mean(np.square(np.abs(f_vals - f_hat)))))

    # Report positive-frequency / real poles cleanly
    unique_poles: list[dict[str, float]] = []
    for p, res in zip(poles_arr, coeff[:m_p]):
        if p.imag < -1e-9:
            continue
        omega_m = float(abs(p.imag))
        alpha_m = float(abs(p.real))
        f_ghz = omega_m / (2.0 * math.pi)
        q_loaded = (omega_m / (2.0 * max(alpha_m, 1e-9))) if omega_m > 1e-9 else 0.0
        unique_poles.append(
            {
                "freq_ghz": round(f_ghz, 4),
                "alpha_grad_s": round(alpha_m, 5),
                "q_loaded": round(q_loaded, 2),
                "residue_mag": round(float(abs(res)), 5),
            }
        )
    unique_poles.sort(key=lambda d: d["residue_mag"], reverse=True)
    return {
        "tool": "tool_16_vector_fitting",
        "available": True,
        "port_pair": [int(pi), int(pj)],
        "poles": unique_poles[:6],
        "fit_rmse": round(fit_rmse, 6),
    }


# ---------------------------------------------------------------------------
# Tool 17: In-Band Coupling Matrix & External-Q Summary
# ---------------------------------------------------------------------------
def coupling_matrix_inband_summary(
    ts_parsed: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Tool 17: Estimate external Q_e from S11 group delay and inter-resonator coupling k_12 from split dips."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    idx = _band_indices(freqs, target_band_ghz)
    if freqs.size < 4:
        return {"tool": "tool_17_coupling_matrix", "available": False}

    s11_all = s_mat[:, 0, 0]
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_all), 1e-12))
    tau_s11_ns = np.abs(-(1.0 / (2.0 * math.pi)) * np.gradient(np.unwrap(np.angle(s11_all)), freqs))
    band_tau = tau_s11_ns[idx]
    k_pk = int(idx[int(np.argmax(band_tau))])
    f0 = float(freqs[k_pk])
    qe_est = 0.5 * math.pi * f0 * float(tau_s11_ns[k_pk])

    band_s11 = s11_db[idx]
    dips = [
        float(freqs[idx[k]])
        for k in range(1, idx.size - 1)
        if band_s11[k] < band_s11[k - 1] and band_s11[k] <= band_s11[k + 1] and band_s11[k] < -5.0
    ]
    k12_est = None
    if len(dips) >= 2:
        f1, f2 = dips[0], dips[-1]
        k12_est = (f2 * f2 - f1 * f1) / max(f2 * f2 + f1 * f1, 1e-9)

    return {
        "tool": "tool_17_coupling_matrix",
        "available": True,
        "peak_delay_freq_ghz": round(f0, 4),
        "estimated_q_e": round(float(qe_est), 3),
        "in_band_reflection_dips_ghz": [round(v, 4) for v in dips[:4]],
        "estimated_k12": round(float(k12_est), 5) if k12_est is not None else None,
    }


# ---------------------------------------------------------------------------
# Tool 19: Active Scan Reflection & Total Active Reflection Coefficient (TARC)
# ---------------------------------------------------------------------------
def active_scan_reflection_and_tarc(
    ts_parsed: dict[str, Any],
    excitations: Any = None,
    target_band_ghz: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Tool 19: Compute per-port active reflection Gamma_m and TARC across target band."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    idx, out_of_band = _band_indices_with_flag(freqs, target_band_ghz)

    if excitations is None:
        if n_ports == 4:
            a_vec = np.array([1.0 + 0j, -1j, -1.0 + 0j, 1j], dtype=np.complex128)
        else:
            a_vec = np.ones(n_ports, dtype=np.complex128)
    else:
        a_vec = np.asarray(excitations, dtype=np.complex128).reshape(-1)
        if a_vec.size != n_ports:
            raise ValueError(f"Excitation length ({a_vec.size}) != n_ports ({n_ports})")

    a_norm = float(np.linalg.norm(a_vec))
    if a_norm <= 1e-12:
        raise ValueError("Excitation vector must be non-zero")

    tarc_vals = np.empty(idx.size, dtype=float)
    active_worst_db: dict[str, float] = {}
    for m in range(n_ports):
        if abs(a_vec[m]) > 1e-12:
            gamma_m = (s_mat[idx, m, :] @ a_vec) / a_vec[m]
            active_worst_db[f"P{m + 1}"] = round(_safe_db(float(np.max(np.abs(gamma_m)))), 3)
    for pos, k in enumerate(idx):
        b_vec = s_mat[k] @ a_vec
        tarc_vals[pos] = float(np.linalg.norm(b_vec) / a_norm)

    i_worst = int(idx[int(np.argmax(tarc_vals))])
    return {
        "tool": "tool_19_active_tarc",
        "out_of_band_fallback": out_of_band,
        "n_ports": int(n_ports),
        "worst_tarc": round(float(np.max(tarc_vals)), 5),
        "worst_tarc_db": round(_safe_db(float(np.max(tarc_vals))), 3),
        "worst_tarc_freq_ghz": round(float(freqs[i_worst]), 4),
        "active_reflection_worst_db": active_worst_db,
    }


# ---------------------------------------------------------------------------
# Tool 20: Kramers-Kronig Discrete Hilbert Causality Verification
# ---------------------------------------------------------------------------
def kramers_kronig_causality_check(
    ts_parsed: dict[str, Any],
    port_i: int = 0,
    port_j: int = 0,
) -> dict[str, Any]:
    """Tool 20: Check interior-band Im(S) vs Hilbert transform of Re(S) for fast-sweep non-causality."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    pi = min(max(0, port_i), n_ports - 1)
    pj = min(max(0, port_j), n_ports - 1)
    if freqs.size < 16:
        return {"tool": "tool_20_kramers_kronig", "available": False, "causality_ok": None, "reason": "insufficient_freq_points"}

    s_ij = s_mat[:, pi, pj]
    f_u = np.linspace(float(freqs[0]), float(freqs[-1]), freqs.size)
    if not np.allclose(freqs, f_u, atol=1e-6):
        s_ij = np.interp(f_u, freqs, np.real(s_ij)) + 1j * np.interp(f_u, freqs, np.imag(s_ij))

    n = s_ij.size
    re_s = np.real(s_ij)
    im_s = np.imag(s_ij)
    # Remove end-to-end linear ramp on Re(S) before periodic FFT Hilbert transform to avoid wrap-around spike
    ramp_re = np.linspace(float(re_s[0]), float(re_s[-1]), n)
    re_detrend = re_s - ramp_re
    spec = np.fft.fft(re_detrend)
    h_mult = np.zeros(n, dtype=np.complex128)
    if n % 2 == 0:
        h_mult[1 : n // 2] = -1j
        h_mult[n // 2 + 1 :] = 1j
    else:
        h_mult[1 : (n + 1) // 2] = -1j
        h_mult[(n + 1) // 2 :] = 1j
    # Under e^{+j w t} convention, causal LHP pole 1/(jw - p0) gives Re(S)=a/(a^2+u^2), Im(S)=-u/(a^2+u^2).
    # Note h_mult=-1j on positive DFT bins yields +H{Re(S)} = +u/(a^2+u^2), so causal Im(S) ≈ -H{Re(S)}.
    im_pred = -np.real(np.fft.ifft(spec * h_mult))
    lo_i, hi_i = max(2, n // 4), min(n - 2, (3 * n) // 4)
    # Fit constant/linear boundary baseline in interior so finite-aperture Hilbert term cancels cleanly
    t_int = np.linspace(-1.0, 1.0, hi_i - lo_i)
    re_int = re_s[lo_i:hi_i]
    im_int = im_s[lo_i:hi_i]
    rms_re = float(np.sqrt(np.mean(np.square(re_int - float(np.mean(re_int))))))
    rms_im = float(np.sqrt(np.mean(np.square(im_int - float(np.mean(im_int))))))
    sig_scale = max(rms_im, rms_re, float(np.max(np.abs(im_int))), float(np.max(np.abs(re_int))))
    if sig_scale < 1e-6:
        return {
            "tool": "tool_20_kramers_kronig",
            "available": True,
            "port_pair": [int(pi), int(pj)],
            "causality_residual": 0.0,
            "causality_ok": True,
            "reason": "near_zero_signal",
        }
    diff_int = im_int - im_pred[lo_i:hi_i]
    design = np.column_stack([np.ones_like(t_int), t_int])
    res_causal = float(np.sqrt(np.mean(np.square(diff_int - design @ np.linalg.lstsq(design, diff_int, rcond=None)[0]))))
    scale = max(rms_im, rms_re, 1e-6)
    residual = res_causal / scale

    return {
        "tool": "tool_20_kramers_kronig",
        "available": True,
        "port_pair": [int(pi), int(pj)],
        "causality_residual": round(float(residual), 5),
        "causality_ok": bool(residual <= 0.35),
    }


# ---------------------------------------------------------------------------
# Tool 21: Two-Port Fixture De-Embedding (T_DUT = T_L^-1 T_meas T_R^-1)
# ---------------------------------------------------------------------------
def _s_to_t_2port_checked(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    deg = np.abs(s21) <= 1e-9
    denom = np.where(deg, 1.0 + 0j, s21)
    t = np.empty_like(s, dtype=np.complex128)
    t[..., 0, 0] = (s12 * s21 - s11 * s22) / denom
    t[..., 0, 1] = s11 / denom
    t[..., 1, 0] = -s22 / denom
    t[..., 1, 1] = 1.0 / denom
    return t, deg


def _s_to_t_2port(s: np.ndarray) -> np.ndarray:
    t, _deg = _s_to_t_2port_checked(s)
    return t


def _t_to_s_2port_checked(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t11, t12, t21, t22 = t[..., 0, 0], t[..., 0, 1], t[..., 1, 0], t[..., 1, 1]
    deg = np.abs(t22) <= 1e-9
    denom = np.where(deg, 1.0 + 0j, t22)
    s = np.empty_like(t, dtype=np.complex128)
    s[..., 0, 0] = t12 / denom
    s[..., 0, 1] = (t11 * t22 - t12 * t21) / denom
    s[..., 1, 0] = 1.0 / denom
    s[..., 1, 1] = -t21 / denom
    return s, deg


def _t_to_s_2port(t: np.ndarray) -> np.ndarray:
    s, _deg = _t_to_s_2port_checked(t)
    return s


def deembed_two_port_fixtures(s_meas: Any, s_fix_left: Any, s_fix_right: Any) -> dict[str, Any]:
    """Tool 21: Exact 2-port cascade de-embedding returning intrinsic S_DUT array."""
    sm = np.asarray(s_meas, dtype=np.complex128)
    sl = np.asarray(s_fix_left, dtype=np.complex128)
    sr = np.asarray(s_fix_right, dtype=np.complex128)
    single = sm.ndim == 2
    if single:
        sm = sm[None, ...]
    if sm.shape[-2:] != (2, 2):
        raise ValueError(f"Expected (..., 2, 2) S matrices, got {sm.shape}")
    sl = np.broadcast_to(sl, sm.shape)
    sr = np.broadcast_to(sr, sm.shape)

    tm, deg_m = _s_to_t_2port_checked(sm)
    tl, deg_l = _s_to_t_2port_checked(sl)
    tr, deg_r = _s_to_t_2port_checked(sr)
    det_tl = tl[..., 0, 0] * tl[..., 1, 1] - tl[..., 0, 1] * tl[..., 1, 0]
    det_tr = tr[..., 0, 0] * tr[..., 1, 1] - tr[..., 0, 1] * tr[..., 1, 0]
    bad_tl = deg_l | (np.abs(det_tl) <= 1e-12) | ~np.all(np.isfinite(tl), axis=(-2, -1))
    bad_tr = deg_r | (np.abs(det_tr) <= 1e-12) | ~np.all(np.isfinite(tr), axis=(-2, -1))

    tl_safe = tl.copy()
    tr_safe = tr.copy()
    if np.any(bad_tl):
        tl_safe[bad_tl] = np.eye(2, dtype=np.complex128)
    if np.any(bad_tr):
        tr_safe[bad_tr] = np.eye(2, dtype=np.complex128)

    t_dut = np.linalg.inv(tl_safe) @ tm @ np.linalg.inv(tr_safe)
    s_dut, deg_t = _t_to_s_2port_checked(t_dut)
    deg_mask = deg_m | bad_tl | bad_tr | deg_t | ~np.all(np.isfinite(s_dut), axis=(-2, -1))
    if np.any(deg_mask):
        s_dut = s_dut.copy()
        s_dut[deg_mask] = complex(float("nan"), float("nan"))

    valid = ~deg_mask
    if np.any(valid):
        max_s21_mag = round(float(np.max(np.abs(s_dut[valid, 1, 0]))), 5)
        worst_s11_db = round(_safe_db(float(np.max(np.abs(s_dut[valid, 0, 0])))), 3)
    else:
        max_s21_mag = None
        worst_s11_db = None

    return {
        "tool": "tool_21_deembed_2port",
        "s_dut": s_dut[0] if single else s_dut,
        "degenerate": bool(np.any(deg_mask)),
        "degenerate_freq_indices": [int(i) for i in np.flatnonzero(deg_mask)],
        "max_s21_mag": max_s21_mag,
        "worst_s11_db": worst_s11_db,
    }


# ---------------------------------------------------------------------------
# Tool 22: Rollett Stability Factor K, mu-factor, MSG/MAG & Stability Circles
# ---------------------------------------------------------------------------
def rollett_stability_and_gain_circles(
    ts_parsed: dict[str, Any],
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    port_pair: tuple[int, int] = (0, 1),
) -> dict[str, Any]:
    """Tool 22: Compute Rollett K, |Delta|, Edwards-Sinsky mu, MSG/MAG (dB), and stability circles."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = s_mat.shape[1]
    if n_ports < 2 or max(port_pair) >= n_ports:
        return {"tool": "tool_22_rollett_stability", "available": False, "reason": "requires_at_least_2_ports"}

    p0, p1 = port_pair
    idx, out_of_band = _band_indices_with_flag(freqs, target_band_ghz)
    s11 = s_mat[idx, p0, p0]
    s12 = s_mat[idx, p0, p1]
    s21 = s_mat[idx, p1, p0]
    s22 = s_mat[idx, p1, p1]

    delta = s11 * s22 - s12 * s21
    num = 1.0 - np.square(np.abs(s11)) - np.square(np.abs(s22)) + np.square(np.abs(delta))
    s12s21_mag = np.abs(s12 * s21)
    is_uni = s12s21_mag < 1e-12
    unilateral = bool(np.all(is_uni))
    den = 2.0 * np.maximum(s12s21_mag, 1e-12)
    k_vals = np.where(~is_uni, num / den, np.inf)
    mu_vals = (1.0 - np.square(np.abs(s11))) / np.maximum(
        np.abs(s22 - delta * np.conj(s11)) + s12s21_mag, 1e-12
    )

    k_min_pos = int(np.argmin(k_vals))
    k_min_raw = float(k_vals[k_min_pos])
    k_min = None if not math.isfinite(k_min_raw) else round(k_min_raw, 4)
    delta_at_min = float(abs(delta[k_min_pos]))
    per_freq_uncond = np.where(
        is_uni,
        (np.abs(s11) < 1.0) & (np.abs(s22) < 1.0),
        (k_vals > 1.0) & (np.abs(delta) < 1.0),
    )
    uncond = bool(np.all(per_freq_uncond))

    mid = int(idx.size // 2)
    s12_m = float(abs(s12[mid]))
    s21_m = float(abs(s21[mid]))
    if s12_m < 1e-12:
        msg_db = None
        mag_db = None
    else:
        msg_db = 10.0 * math.log10(max(s21_m, 1e-12) / s12_m)
        k_mid = float(k_vals[mid])
        if math.isfinite(k_mid) and k_mid > 1.0 and float(abs(delta[mid])) < 1.0:
            # Numerically stable k - sqrt(k^2 - 1) = 1 / (k + sqrt(k^2 - 1))
            factor = 1.0 / (k_mid + math.sqrt(max(k_mid * k_mid - 1.0, 0.0)))
            mag_db = msg_db + 10.0 * math.log10(max(factor, 1e-12))
        else:
            mag_db = None

    # Load and source stability circles at worst-K point (guard degenerate denominator)
    d_l = float(np.square(abs(s22[k_min_pos])) - np.square(abs(delta[k_min_pos])))
    if abs(d_l) < 1e-12 or unilateral:
        load_circle = {"center": None, "radius": None, "degenerate": True}
    else:
        c_l = np.conj(s22[k_min_pos] - delta[k_min_pos] * np.conj(s11[k_min_pos])) / d_l
        r_l = float(abs(s12[k_min_pos] * s21[k_min_pos]) / abs(d_l))
        load_circle = {"center": [round(float(c_l.real), 4), round(float(c_l.imag), 4)], "radius": round(r_l, 4)}

    d_s = float(np.square(abs(s11[k_min_pos])) - np.square(abs(delta[k_min_pos])))
    if abs(d_s) < 1e-12 or unilateral:
        source_circle = {"center": None, "radius": None, "degenerate": True}
    else:
        c_s = np.conj(s11[k_min_pos] - delta[k_min_pos] * np.conj(s22[k_min_pos])) / d_s
        r_s = float(abs(s12[k_min_pos] * s21[k_min_pos]) / abs(d_s))
        source_circle = {"center": [round(float(c_s.real), 4), round(float(c_s.imag), 4)], "radius": round(r_s, 4)}

    return {
        "tool": "tool_22_rollett_stability",
        "available": True,
        "out_of_band_fallback": out_of_band,
        "unilateral": unilateral,
        "k_min": k_min,
        "k_min_freq_ghz": round(float(freqs[idx[k_min_pos]]), 4),
        "delta_mag_at_k_min": round(delta_at_min, 4),
        "mu_min": round(float(np.min(mu_vals)), 4),
        "unconditionally_stable": uncond,
        "msg_center_db": round(float(msg_db), 3) if msg_db is not None else None,
        "mag_center_db": round(float(mag_db), 3) if mag_db is not None else None,
        "load_stability_circle": load_circle,
        "source_stability_circle": source_circle,
    }


# ---------------------------------------------------------------------------
# Unified First-Principle Symptom Bus & Compact M1 Brief
# ---------------------------------------------------------------------------
def _clean_round(val: float, digits: int = 4) -> float:
    r = round(float(val), digits)
    return 0.0 if r == 0.0 else r


def _extract_matched_band_and_checkpoints(
    ts_parsed: dict[str, Any],
    *,
    target_band_ghz: tuple[float, float] | list[float] | None,
    f0_ghz: float,
    s11_limit_db: float,
    target_freqs_ghz: list[float] | tuple[float, ...] | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    """Extract device-aware matched band runs, scaling applicability, checkpoints, and per-port worst RL."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    n_ports = int(ts_parsed["n_ports"])
    n_f = int(freqs.size)
    s11_db_all = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, 0, 0]), 1e-12))

    idx = _band_indices(freqs, target_band_ghz)
    if target_band_ghz is not None and len(target_band_ghz) == 2:
        lo_t, hi_t = float(target_band_ghz[0]), float(target_band_ghz[1])
    else:
        lo_t, hi_t = float(freqs[0]), float(freqs[-1])
    f0 = float(f0_ghz)

    # Contiguous S11 <= s11_limit_db runs (len >= 2)
    matched_runs: list[dict[str, Any]] = []
    in_run = False
    start = 0
    for i in range(n_f):
        val = float(s11_db_all[i])
        if val <= float(s11_limit_db) and not in_run:
            in_run, start = True, i
        elif (val > float(s11_limit_db) or i == n_f - 1) and in_run:
            end = i - 1 if val > float(s11_limit_db) else i
            if end - start + 1 >= 2:
                seg = s11_db_all[start : end + 1]
                f_lo, f_hi = float(freqs[start]), float(freqs[end])
                k_local = int(np.argmin(seg))
                matched_runs.append(
                    {
                        "band_ghz": [_clean_round(f_lo, 4), _clean_round(f_hi, 4)],
                        "center_ghz": _clean_round(0.5 * (f_lo + f_hi), 4),
                        "truncated_low": bool(start == 0),
                        "truncated_high": bool(end == n_f - 1),
                        "min_s11_db": _clean_round(float(seg[k_local]), 3),
                        "min_s11_freq_ghz": _clean_round(float(freqs[start + k_local]), 4),
                    }
                )
            in_run = False

    t_freqs = [float(x) for x in (target_freqs_ghz or [])]
    multi_band = len(t_freqs) >= 2
    scale_hint_applicable = True
    unmatched_edge: str | None = None
    frequency_shift_note: str | None = None
    per_band_notches: list[dict[str, Any]] = []
    selected_run: dict[str, Any] | None = None

    if multi_band:
        scale_hint_applicable = False
        center_method = "multi_band_per_freq"
        f_obs = float(f0)
        scale_ratio = 1.0
        for ft in t_freqs:
            win_lo, win_hi = 0.75 * ft, 1.25 * ft
            w_idx = np.where((freqs >= win_lo - 1e-9) & (freqs <= win_hi + 1e-9))[0]
            if w_idx.size == 0:
                w_idx = np.arange(n_f, dtype=int)
            j_min = int(w_idx[int(np.argmin(s11_db_all[w_idx]))])
            f_notch = float(freqs[j_min])
            k_ft = int(np.argmin(np.abs(freqs - ft)))
            per_band_notches.append(
                {
                    "target_ghz": _clean_round(ft, 4),
                    "nearest_s11_notch_ghz": _clean_round(f_notch, 4),
                    "notch_shift_pct": _clean_round(100.0 * (f_notch - ft) / max(ft, 1e-6), 2),
                    "s11_at_target_db": _clean_round(float(s11_db_all[k_ft]), 2),
                }
            )
        frequency_shift_note = (
            "Multi-band device: evaluate each target frequency notch independently instead of single-band global length scaling."
        )
    elif n_ports >= 3:
        if matched_runs:
            def _overlap(r: dict[str, Any]) -> tuple[float, float]:
                r_lo, r_hi = float(r["band_ghz"][0]), float(r["band_ghz"][1])
                ov = max(0.0, min(r_hi, hi_t) - max(r_lo, lo_t))
                return (ov, -abs(float(r["center_ghz"]) - f0))

            selected_run = max(matched_runs, key=_overlap)
            if not selected_run["truncated_low"] and not selected_run["truncated_high"]:
                f_obs = float(selected_run["center_ghz"])
                scale_ratio = f_obs / max(f0, 1e-6)
                scale_hint_applicable = True
                center_method = "s11_matched_band"
            else:
                f_obs = float(selected_run["min_s11_freq_ghz"])
                scale_ratio = 1.0
                scale_hint_applicable = False
                center_method = "s11_matched_band_truncated"
                r_lo, r_hi = float(selected_run["band_ghz"][0]), float(selected_run["band_ghz"][1])
                low_fail = r_lo > lo_t + 1e-6
                high_fail = r_hi < hi_t - 1e-6
                if high_fail and not low_fail:
                    unmatched_edge = "high_band_edge"
                elif low_fail and not high_fail:
                    unmatched_edge = "low_band_edge"
                else:
                    unmatched_edge = "both_or_inband"
                frequency_shift_note = (
                    f"S11<={s11_limit_db:.1f} dB matched band {selected_run['band_ghz']} GHz is sweep-truncated "
                    f"(min S11={selected_run['min_s11_db']} dB @ {f_obs} GHz, failing {unmatched_edge}); "
                    "diagnose band-edge cutoff / mode transition or port taper mismatch rather than single-band global rescale."
                )
        else:
            i_min = int(np.argmin(s11_db_all))
            f_obs = float(freqs[i_min])
            scale_ratio = 1.0
            scale_hint_applicable = False
            center_method = "s11_min_fallback"
            frequency_shift_note = (
                f"No contiguous run meets S11<={s11_limit_db:.1f} dB; minimum S11 is {float(s11_db_all[i_min]):.2f} dB @ {f_obs:.4f} GHz."
            )
    elif n_ports == 2:
        s21_db_all = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, 1, 0]), 1e-12))
        pk_db = float(np.max(s21_db_all))
        k_pk = int(np.argmax(s21_db_all))
        inside = s21_db_all >= pk_db - 3.0
        lo_k = hi_k = k_pk
        while lo_k > 0 and inside[lo_k - 1]:
            lo_k -= 1
        while hi_k < len(inside) - 1 and inside[hi_k + 1]:
            hi_k += 1
        f_obs = 0.5 * (float(freqs[lo_k]) + float(freqs[hi_k]))
        scale_ratio = f_obs / max(f0, 1e-6)
        scale_hint_applicable = True
        center_method = "s21_3db_passband"
    else:
        if matched_runs:
            def _overlap_1p(r: dict[str, Any]) -> tuple[float, float, float]:
                r_lo, r_hi = float(r["band_ghz"][0]), float(r["band_ghz"][1])
                ov = max(0.0, min(r_hi, hi_t) - max(r_lo, lo_t))
                return (ov, r_hi - r_lo, -abs(float(r["center_ghz"]) - f0))

            selected_run = max(matched_runs, key=_overlap_1p)
            if not selected_run["truncated_low"] and not selected_run["truncated_high"]:
                f_obs = float(selected_run["center_ghz"])
                scale_ratio = f_obs / max(f0, 1e-6)
                scale_hint_applicable = True
                center_method = "s11_matched_band"
            else:
                f_obs = float(selected_run["min_s11_freq_ghz"])
                scale_ratio = 1.0
                scale_hint_applicable = False
                center_method = "s11_matched_band_truncated"
                r_lo, r_hi = float(selected_run["band_ghz"][0]), float(selected_run["band_ghz"][1])
                low_fail = r_lo > lo_t + 1e-6
                high_fail = r_hi < hi_t - 1e-6
                if high_fail and not low_fail:
                    unmatched_edge = "high_band_edge"
                elif low_fail and not high_fail:
                    unmatched_edge = "low_band_edge"
                else:
                    unmatched_edge = "both_or_inband"
                frequency_shift_note = (
                    f"S11<={s11_limit_db:.1f} dB matched band {selected_run['band_ghz']} GHz is sweep-truncated "
                    f"(min S11={selected_run['min_s11_db']} dB @ {f_obs} GHz, failing {unmatched_edge}); "
                    "diagnose port/cavity bandwidth mismatch rather than naive single-band rescale."
                )
        else:
            f_obs = float(freqs[int(np.argmin(s11_db_all))])
            scale_ratio = f_obs / max(f0, 1e-6)
            scale_hint_applicable = True
            center_method = "s11_min"

    # Multi-frequency S-parameter checkpoints
    cp_queries = list(t_freqs) if multi_band else [lo_t, f0, hi_t]
    cp_indices: list[int] = []
    for fq in cp_queries:
        k = int(np.argmin(np.abs(freqs - float(fq))))
        if k not in cp_indices:
            cp_indices.append(k)
    if not multi_band and idx.size > 0:
        i_worst = int(idx[int(np.argmax(np.abs(s_mat[idx, 0, 0])))])
        if all(abs(i_worst - existing) > 2 for existing in cp_indices):
            cp_indices.append(i_worst)
            cp_indices.sort()

    is_alazemi_like = bool(device_id and "alazemi" in device_id.lower())
    z0_cp = float(ts_parsed.get("z0_ohm", 50.0))
    band_checkpoints: list[dict[str, Any]] = []
    for k in cp_indices:
        g_in = complex(s_mat[k, 0, 0])
        denom_in = 1.0 - g_in
        z_in = z0_cp * (1.0 + g_in) / denom_in if abs(denom_in) > 1e-9 else complex(1e6, 0.0)
        row: dict[str, Any] = {
            "f_ghz": _clean_round(float(freqs[k]), 4),
            "s11_db": _clean_round(float(s11_db_all[k]), 2),
            "z11_r_ohm": _clean_round(float(z_in.real), 1),
            "z11_x_ohm": _clean_round(float(z_in.imag), 1),
        }
        if n_ports >= 2:
            s21_db = _safe_db(abs(s_mat[k, 1, 0]))
            row["s21_db"] = _clean_round(s21_db, 2)
        if n_ports >= 3:
            s31_db = _safe_db(abs(s_mat[k, 2, 0]))
            row["s31_db"] = _clean_round(s31_db, 2)
            row["split_s21_minus_s31_db"] = _clean_round(s21_db - s31_db, 2)
        if n_ports >= 4:
            s41_db = _safe_db(abs(s_mat[k, 3, 0]))
            row["s41_db"] = _clean_round(s41_db, 2)
            dphi = ((math.degrees(float(np.angle(s_mat[k, 2, 0] / (s_mat[k, 1, 0] + 1e-15)))) + 180.0) % 360.0) - 180.0
            row["phase_s31_minus_s21_deg"] = _clean_round(dphi, 1)
            if is_alazemi_like or (multi_band and abs(s_mat[k, 3, 0]) > abs(s_mat[k, 1, 0])):
                row["split_s41_minus_s31_db"] = _clean_round(s41_db - s31_db, 2)
                dphi43 = ((math.degrees(float(np.angle(s_mat[k, 3, 0] / (s_mat[k, 2, 0] + 1e-15)))) + 180.0) % 360.0) - 180.0
                row["phase_s41_minus_s31_deg"] = _clean_round(dphi43, 1)
        band_checkpoints.append(row)

    # Per-port worst in-band return loss
    rl_idx = np.asarray(cp_indices, dtype=int) if multi_band else idx
    if rl_idx.size == 0:
        rl_idx = np.arange(n_f, dtype=int)
    per_port_worst_rl_db: dict[str, dict[str, float]] = {}
    for p in range(n_ports):
        rl_vals = -20.0 * np.log10(np.maximum(np.abs(s_mat[rl_idx, p, p]), 1e-12))
        j_min = int(np.argmin(rl_vals))
        per_port_worst_rl_db[f"P{p + 1}"] = {
            "rl_db": _clean_round(float(rl_vals[j_min]), 2),
            "f_ghz": _clean_round(float(freqs[int(rl_idx[j_min])]), 4),
        }

    matched_band_analysis: dict[str, Any] = {
        "center_method": center_method,
        "s11_limit_db": _clean_round(float(s11_limit_db), 2),
        "multi_band": multi_band,
        "scale_hint_applicable": scale_hint_applicable,
        "s11_matched_runs_ghz": [r["band_ghz"] for r in matched_runs],
        "selected_matched_band_ghz": selected_run["band_ghz"] if selected_run else None,
        "truncated_low": bool(selected_run["truncated_low"]) if selected_run else False,
        "truncated_high": bool(selected_run["truncated_high"]) if selected_run else False,
        "unmatched_edge": unmatched_edge,
        "frequency_shift_note": frequency_shift_note,
    }
    if per_band_notches:
        matched_band_analysis["per_band_notches"] = per_band_notches

    return {
        "observed_center_ghz": _clean_round(f_obs, 4),
        "warm_start_length_scale_hint": _clean_round(scale_ratio, 5),
        "scale_hint_applicable": scale_hint_applicable,
        "multi_band": multi_band,
        "matched_band_analysis": matched_band_analysis,
        "band_checkpoints": band_checkpoints,
        "per_port_worst_rl_db": per_port_worst_rl_db,
    }


def _extract_2port_filter_pole_zero_summary(
    freqs: np.ndarray,
    s_mat: np.ndarray,
    lo_t: float,
    hi_t: float,
) -> dict[str, Any]:
    """Extract generic 2-port bandpass transmission zeros, in-band S11 poles, and group delay."""
    n_f = int(freqs.size)
    if n_f < 5:
        return {
            "lower_tz": [],
            "upper_tz": [],
            "s11_inband_poles_ghz": [],
            "passband_group_delay_ns": None,
        }
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, 1, 0]), 1e-12))
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, 0, 0]), 1e-12))
    bw = max(hi_t - lo_t, 0.05)

    def _local_minima(vals: np.ndarray, cutoff_db: float, f_min: float, f_max: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for i in range(1, n_f - 1):
            fv = float(freqs[i])
            if not (f_min <= fv <= f_max):
                continue
            v = float(vals[i])
            if v < cutoff_db and v <= float(vals[i - 1]) and v <= float(vals[i + 1]) and (v < float(vals[i - 1]) or v < float(vals[i + 1])):
                out.append((fv, v))
        return out

    lower_raw = _local_minima(s21_db, -28.0, float(freqs[0]), lo_t - 1e-6)
    lower_raw.sort(key=lambda item: -item[0])
    upper_raw = _local_minima(s21_db, -28.0, hi_t + 1e-6, float(freqs[-1]))
    upper_raw.sort(key=lambda item: item[0])
    poles_raw = _local_minima(s11_db, -6.0, lo_t - 0.5 * bw, hi_t + 0.5 * bw)
    poles_raw.sort(key=lambda item: item[0])

    gd_summary: dict[str, float] | None = None
    in_pb = np.where((freqs >= lo_t - 1e-6) & (freqs <= hi_t + 1e-6))[0]
    if in_pb.size >= 2 and np.all(np.diff(freqs) > 0):
        phi = np.unwrap(np.angle(s_mat[:, 1, 0]))
        gd_ns_all = -np.gradient(phi, freqs * 1e9) / (2.0 * math.pi) * 1e9
        seg = gd_ns_all[in_pb]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 1:
            gd_min = float(np.min(seg))
            gd_max = float(np.max(seg))
            gd_summary = {
                "min_ns": _clean_round(gd_min, 3),
                "max_ns": _clean_round(gd_max, 3),
                "ripple_ns": _clean_round(gd_max - gd_min, 3),
            }

    return {
        "lower_tz": [{"f_ghz": _clean_round(f, 4), "s21_db": _clean_round(v, 2)} for f, v in lower_raw[:4]],
        "upper_tz": [{"f_ghz": _clean_round(f, 4), "s21_db": _clean_round(v, 2)} for f, v in upper_raw[:4]],
        "s11_inband_poles_ghz": [{"f_ghz": _clean_round(f, 4), "s11_db": _clean_round(v, 2)} for f, v in poles_raw[:6]],
        "passband_group_delay_ns": gd_summary,
    }


_COLD_OR_VERBOSE_TOOL_KEYS: tuple[str, ...] = (
    "dissipation_svd",
    "symmetry_eigenmodes",
    "group_delay_dispersion",
    "bode_fano",
    "impedance_and_notch",
    "tdr_impulse",
    "cma",
    "vector_fitting",
    "coupling_matrix",
    "active_tarc",
    "kramers_kronig",
    "rollett_stability",
)

_SEVERITY_ORDER: dict[str, int] = {"critical": 0, "high": 1, "moderate": 2, "info": 3}


def _safe_clean_round(val: Any, digits: int = 4) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return _clean_round(f, digits)


_SHORT_TOOL_MAP: dict[str, str] = {
    "tool_1_dissipation_svd": "T1",
    "tool_2_symmetry_eigenmodes": "T2",
    "tool_4_group_delay": "T4",
    "tool_5_bode_fano": "T5",
    "tool_6_impedance_and_notch": "T6",
    "tool_7_tdr_ifft": "T7",
    "tool_15_cma": "T15",
    "tool_16_vector_fitting": "T16",
    "tool_17_coupling_matrix": "T17",
    "tool_19_active_tarc": "T19",
    "tool_20_kramers_kronig": "T20",
    "tool_22_rollett_stability": "T22",
}


def build_symptom_to_action_plan(raw_reduction: dict[str, Any]) -> list[dict[str, Any]]:
    """Map Tools 1-22 raw physics diagnostics into unified concise symptom -> parameter actions."""
    actions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(
        symptom_id: str,
        *,
        source_tools: list[str],
        severity: str,
        symptom: str,
        physical_cause: str,
        parameter_action: str,
        direction_hint: str,
        metrics: dict[str, Any],
    ) -> None:
        if symptom_id in seen_ids:
            return
        seen_ids.add(symptom_id)
        del physical_cause, metrics  # Folded into compact symptom/action guidance for token efficiency.
        short_codes = [_SHORT_TOOL_MAP.get(t, t) for t in source_tools]
        sym_txt = symptom if len(symptom) <= 72 else symptom[:69] + "..."
        act_txt = parameter_action if len(parameter_action) <= 96 else parameter_action[:93] + "..."
        actions.append(
            {
                "id": symptom_id,
                "tools": short_codes,
                "sev": severity,
                "dir": direction_hint,
                "symptom": sym_txt,
                "action": act_txt,
            }
        )

    f0 = _safe_clean_round(raw_reduction.get("target_center_ghz"), 4)
    f_obs = _safe_clean_round(raw_reduction.get("observed_center_ghz"), 4)
    scale_ratio = _safe_clean_round(raw_reduction.get("warm_start_length_scale_hint"), 5)
    scale_ok = bool(raw_reduction.get("scale_hint_applicable"))
    multi_band = bool(raw_reduction.get("multi_band"))
    n_ports = int(raw_reduction.get("n_ports") or 0)
    mba = raw_reduction.get("matched_band_analysis") or {}

    t1 = raw_reduction.get("dissipation_svd") or {}
    t2 = raw_reduction.get("symmetry_eigenmodes") or {}
    t4 = raw_reduction.get("group_delay_dispersion") or {}
    t5 = raw_reduction.get("bode_fano") or {}
    t6 = raw_reduction.get("impedance_and_notch") or {}
    t7 = raw_reduction.get("tdr_impulse") or {}
    t15 = raw_reduction.get("cma") or {}
    t16 = raw_reduction.get("vector_fitting") or {}
    t17 = raw_reduction.get("coupling_matrix") or {}
    t19 = raw_reduction.get("active_tarc") or {}
    t20 = raw_reduction.get("kramers_kronig") or {}
    t22 = raw_reduction.get("rollett_stability") or {}
    fpz = raw_reduction.get("filter_pole_zero_summary") or {}

    # 1. Passivity / Kramers-Kronig fast-sweep validity (Tools 1, 20)
    passivity_ok = t1.get("passivity_ok")
    causality_ok = t20.get("causality_ok")
    if (passivity_ok is False) or (causality_ok is False):
        _add(
            "passivity_or_kk_violation",
            source_tools=["tool_1_dissipation_svd", "tool_20_kramers_kronig"],
            severity="critical",
            symptom="S-parameter matrix violates passivity or Kramers-Kronig causality check",
            physical_cause="Interpolating sweep artifacts, overlapping port/waveport planes, or unconverged mesh",
            parameter_action="Re-run with denser discrete/interpolating sweep or tighten Delta-S and inspect port reference planes before geometry changes",
            direction_hint="re_run_dense_sweep_or_fix_port_setup",
            metrics={
                "passivity_ok": passivity_ok,
                "causality_ok": causality_ok,
                "lambda_max": t1.get("lambda_max"),
            },
        )

    # 2. Electrical length resonance shift (Band checkpoints + Tool 16 Vector Fitting)
    if scale_ok and f0 and f_obs and scale_ratio and abs(f_obs - f0) / max(f0, 1e-6) >= 0.015:
        pct = _clean_round((scale_ratio - 1.0) * 100.0, 2)
        verb = "Shorten" if scale_ratio < 1.0 else "Lengthen"
        _add(
            "electrical_length_detuning",
            source_tools=["tool_16_vector_fitting", "tool_17_coupling_matrix"],
            severity="high",
            symptom=f"Operating band centered at {f_obs:.4f} GHz instead of target {f0:.4f} GHz",
            physical_cause="Resonant cavity/patch/stub electrical length is misaligned with target center wavelength",
            parameter_action=f"{verb} dominant resonant or quarter-wave lengths proportionally by factor {scale_ratio:.4f} ({pct:+.2f}%)",
            direction_hint="scale_electrical_length",
            metrics={
                "observed_center_ghz": f_obs,
                "target_center_ghz": f0,
                "length_scale_factor": scale_ratio,
            },
        )
    elif (not scale_ok) and mba.get("unmatched_edge") in ("high_band_edge", "low_band_edge") and mba.get("frequency_shift_note"):
        edge = str(mba.get("unmatched_edge"))
        _add(
            "band_edge_cutoff_mismatch",
            source_tools=["tool_6_impedance_and_notch", "tool_17_coupling_matrix"],
            severity="high",
            symptom=f"Reflection degrades toward {edge} ({mba.get('frequency_shift_note')})",
            physical_cause="Upper/lower cutoff or matching transformer pole stops short of target band edge",
            parameter_action=(
                "Shorten resonant stubs/cavities or widen aperture coupling to push upper band edge higher"
                if edge == "high_band_edge"
                else "Lengthen resonant stubs/cavities or reduce high-pass cutoff to extend lower band edge downward"
            ),
            direction_hint="shift_band_edge_impedance_match",
            metrics={"unmatched_edge": edge},
        )

    # 3. Smith normalized impedance quadrant & deep-notch slope fragility (Tool 6)
    imp_w = t6.get("impedance_worst") or {}
    imp_tag = str(imp_w.get("tag") or "")
    r_norm = _safe_clean_round(imp_w.get("r_norm"), 4)
    x_norm = _safe_clean_round(imp_w.get("x_norm"), 4)
    if imp_tag and imp_tag != "matched":
        sub_actions: list[str] = []
        dir_hint = "tune_feed_width_z0"
        if r_norm is not None and r_norm > 1.15:
            sub_actions.append("normalized R > 1.15: widen feed/transformer trace (lower Z0) or tighten coupling tap")
            dir_hint = "widen_line_lower_z0"
        elif r_norm is not None and r_norm < 0.85:
            sub_actions.append("normalized R < 0.85: narrow feed/transformer trace (raise Z0) or loosen tap")
            dir_hint = "narrow_line_raise_z0"
        if x_norm is not None and x_norm > 0.15:
            sub_actions.append("excess +jX (inductive): shorten feed/stub length or add shunt capacitive step compensation")
            if dir_hint == "tune_feed_width_z0":
                dir_hint = "reduce_inductive_reactance"
        elif x_norm is not None and x_norm < -0.15:
            sub_actions.append("excess -jX (capacitive): widen coupling gap, trim open stub, or lengthen series inductive section")
            if dir_hint == "tune_feed_width_z0":
                dir_hint = "reduce_capacitive_reactance"
        if not sub_actions:
            sub_actions.append(str(imp_w.get("directional_hint") or "adjust feed transformer impedance/length"))
        _add(
            f"impedance_quadrant_{imp_tag}",
            source_tools=["tool_6_impedance_and_notch"],
            severity="high",
            symptom=f"Worst in-band mismatch is {imp_tag} at {imp_w.get('freq_ghz')} GHz (z_norm={r_norm}{x_norm:+.3f}j)" if (r_norm is not None and x_norm is not None) else f"Worst mismatch tag={imp_tag}",
            physical_cause="Port-plane characteristic impedance ratio or reactive parasitic offset shifts trajectory away from z0=50 ohm",
            parameter_action="; ".join(sub_actions),
            direction_hint=dir_hint,
            metrics={
                "freq_ghz": imp_w.get("freq_ghz"),
                "r_norm": r_norm,
                "x_norm": x_norm,
            },
        )
    rflags = t6.get("robustness_flags") or []
    if rflags:
        top_rf = rflags[0]
        _add(
            "steep_notch_fragility",
            source_tools=["tool_6_impedance_and_notch", "tool_4_group_delay"],
            severity="moderate",
            symptom=f"Steep narrowband notch on {top_rf.get('param')} ({top_rf.get('slope_db_per_ghz')} dB/GHz at {top_rf.get('freq_ghz')} GHz)",
            physical_cause="Accidental destructive cancellation or high-Q trapped pole sensitive to 0.1 mm fabrication grid",
            parameter_action="Increase coupling bandwidth or replace narrow stub resonance with multi-section tapered matching",
            direction_hint="widen_coupled_bandwidth",
            metrics={
                "freq_ghz": top_rf.get("freq_ghz"),
                "slope_db_per_ghz": top_rf.get("slope_db_per_ghz"),
            },
        )

    # 4. Coupling Matrix + Vector Fitting external Q_e & k12 + filter poles (Tools 16, 17)
    qe_est = _safe_clean_round(t17.get("estimated_q_e"), 3)
    k12_est = _safe_clean_round(t17.get("estimated_k12"), 5)
    cm_dips = list(t17.get("in_band_reflection_dips_ghz") or [])
    vf_poles = list(t16.get("poles") or [])
    if t17.get("available"):
        if qe_est is not None and qe_est > 25.0 and len(cm_dips) <= 1:
            _add(
                "high_external_qe_weak_feed",
                source_tools=["tool_17_coupling_matrix", "tool_16_vector_fitting"],
                severity="high",
                symptom=f"High external Q_e={qe_est} with <=1 in-band reflection dip ({cm_dips})",
                physical_cause="Input/output external feed coupling is under-coupled, compressing bandwidth below target",
                parameter_action="Strengthen external feed coupling (deeper tap inset, wider feed slot/aperture, or smaller input coupling gap) to lower Q_e",
                direction_hint="strengthen_external_coupling_lower_qe",
                metrics={"estimated_q_e": qe_est, "peak_delay_freq_ghz": t17.get("peak_delay_freq_ghz")},
            )
        if (k12_est is not None and k12_est < 0.015) or (fpz and len(fpz.get("s11_inband_poles_ghz") or []) >= 2 and not multi_band and (k12_est is None or k12_est < 0.01)):
            _add(
                "weak_inter_resonator_coupling",
                source_tools=["tool_17_coupling_matrix", "tool_16_vector_fitting"],
                severity="moderate",
                symptom=f"Under-coupled poles / narrow pole splitting (k12={k12_est}, dips={cm_dips})",
                physical_cause="Adjacent resonator coupling window is too narrow or gap spacing is too wide",
                parameter_action="Widen inter-resonator iris/window or decrease coupling gap to increase k12 toward required FBW",
                direction_hint="increase_inter_resonator_k12",
                metrics={"estimated_k12": k12_est, "dip_count": len(cm_dips)},
            )
    if vf_poles and f0 and not scale_ok and not multi_band:
        dom = vf_poles[0]
        f_pole = _safe_clean_round(dom.get("freq_ghz"), 4)
        if f_pole and f_pole > 0.1 and abs(f_pole - f0) / max(f0, 1e-6) >= 0.03:
            vf_scale = _clean_round(f_pole / f0, 4)
            _add(
                "vector_fitting_pole_detuned",
                source_tools=["tool_16_vector_fitting"],
                severity="moderate",
                symptom=f"Dominant VF pole at {f_pole:.4f} GHz deviates from f0={f0:.4f} GHz (Q_L={dom.get('q_loaded')})",
                physical_cause="Primary complex pole location sits outside target passband center",
                parameter_action=f"Scale primary resonant dimension by ~{vf_scale:.4f}x to pull dominant VF pole toward {f0:.4f} GHz",
                direction_hint="recenter_dominant_vf_pole",
                metrics={"pole_freq_ghz": f_pole, "q_loaded": dom.get("q_loaded"), "target_center_ghz": f0},
            )

    # 5. Bode-Fano matching bandwidth ceiling (Tool 5)
    if t5.get("near_physical_limit"):
        _add(
            "bode_fano_bandwidth_ceiling",
            source_tools=["tool_5_bode_fano"],
            severity="high",
            symptom=f"Target RL margin to Bode-Fano bound is tight ({t5.get('margin_to_bode_fano_db')} dB, Q_L={t5.get('estimated_q_l')})",
            physical_cause="Loaded Q of single-stage matching topology approaches physical reflection-bandwidth integral limit",
            parameter_action="Add a multi-section quarter-wave transformer, dual-stub branch, or thicker/lower-Q substrate topology rather than minor dimension tweaks",
            direction_hint="add_matching_section_or_lower_q",
            metrics={
                "margin_to_bode_fano_db": t5.get("margin_to_bode_fano_db"),
                "bode_fano_gamma_min_db": t5.get("bode_fano_gamma_min_db"),
                "estimated_q_l": t5.get("estimated_q_l"),
            },
        )

    # 6. Symmetry / C4 AR & Active TARC mutual coupling (Tools 2, 19)
    c4 = t2.get("c4_eigenmode") or {}
    ar_val = _safe_clean_round(c4.get("implied_AR_dB"), 3)
    mc_max = _safe_clean_round(c4.get("mode_conversion_max"), 4)
    if (ar_val is not None and ar_val > 3.0) or (mc_max is not None and mc_max > 0.2):
        _add(
            "quadrature_mode_imbalance",
            source_tools=["tool_2_symmetry_eigenmodes"],
            severity="high",
            symptom=f"C4 eigenmode asymmetry (implied_AR={ar_val} dB, mode_conv={mc_max})",
            physical_cause="Amplitude/phase imbalance or mutual mode conversion between quadrature output branches",
            parameter_action="Equalize branch physical lengths (~90 deg phase step) and balance branch impedance ratio to suppress cross-mode conversion",
            direction_hint="equalize_quadrature_balance",
            metrics={"implied_AR_dB": ar_val, "mode_conversion_max": mc_max},
        )
    worst_tarc_db = _safe_clean_round(t19.get("worst_tarc_db"), 3)
    if n_ports >= 3 and worst_tarc_db is not None and worst_tarc_db > -6.0 and not t19.get("out_of_band_fallback"):
        _add(
            "elevated_active_tarc",
            source_tools=["tool_19_active_tarc"],
            severity="moderate",
            symptom=f"Active multi-port TARC reaches {worst_tarc_db} dB at {t19.get('worst_tarc_freq_ghz')} GHz",
            physical_cause="Simultaneous port excitation exposes residual inter-port reflection or finite isolation",
            parameter_action="Tune isolation resistor/bridge, output branch matching, or decoupling path to lower simultaneous active reflection",
            direction_hint="improve_port_isolation_and_tarc",
            metrics={"worst_tarc_db": worst_tarc_db, "worst_tarc_freq_ghz": t19.get("worst_tarc_freq_ghz")},
        )

    # 7. Group-delay dispersion & branch phase skew (Tool 4)
    if t4.get("available"):
        spread_deg = _safe_clean_round(t4.get("band_edge_phase_spread_deg"), 3)
        tau_var = _safe_clean_round(t4.get("tau_g_variation_ps"), 3)
        gd_diff = _safe_clean_round(t4.get("group_delay_diff_ps"), 3)
        if (spread_deg is not None and spread_deg > 12.0) or (tau_var is not None and tau_var > 250.0):
            _add(
                "dispersion_or_phase_skew",
                source_tools=["tool_4_group_delay"],
                severity="moderate",
                symptom=f"High dispersion/phase skew across band (spread={spread_deg} deg, tau_var={tau_var} ps, dtau={gd_diff} ps)",
                physical_cause="Differential electrical length imbalance or sharp filter group-delay peaking near band edge",
                parameter_action="Trim differential branch meander/phase-delay length to cancel group_delay_diff_ps or widen band-edge pole spacing",
                direction_hint="equalize_branch_group_delay",
                metrics={
                    "band_edge_phase_spread_deg": spread_deg,
                    "tau_g_variation_ps": tau_var,
                    "group_delay_diff_ps": gd_diff,
                },
            )

    # 8. Dissipation SVD loss & TDR spatial fault / ringing (Tools 1, 7)
    lmax = _safe_clean_round(t1.get("lambda_max"), 4)
    if lmax is not None and lmax > 0.35:
        _add(
            "excess_dissipation_or_leakage",
            source_tools=["tool_1_dissipation_svd"],
            severity="moderate",
            symptom=f"High modal loss/radiation ({t1.get('lossiest_mode')}, lambda_max={lmax})",
            physical_cause="Surface-wave radiation leakage, dielectric/copper ohmic dissipation, or resistor power absorption in unmatched mode",
            parameter_action="Export Jsurf surface current to locate hot-spot current concentration, check via fence/airbox clearance, and minimize high-current narrow throats",
            direction_hint="check_dissipation_loss_path",
            metrics={"lossiest_mode": t1.get("lossiest_mode"), "lambda_max": lmax},
        )
    if t7.get("available"):
        gate_ok = bool((t7.get("resolution_gate") or {}).get("localizable"))
        peaks = list(t7.get("top_peaks") or [])
        if gate_ok and peaks:
            pk0 = peaks[0]
            if float(pk0.get("magnitude") or 0.0) >= 0.15:
                _add(
                    "localized_tdr_discontinuity",
                    source_tools=["tool_7_tdr_ifft"],
                    severity="moderate",
                    symptom=f"Localized TDR reflection peak at z={pk0.get('z_mm')} mm (|h|={pk0.get('magnitude')})",
                    physical_cause="Abrupt width step, bend miter, via transition, or port launch discontinuity",
                    parameter_action=f"Inspect and taper/miter the physical transition located ~{pk0.get('z_mm')} mm from Port 1",
                    direction_hint="taper_tdr_discontinuity",
                    metrics={"z_mm": pk0.get("z_mm"), "magnitude": pk0.get("magnitude")},
                )
        elif t7.get("resonant_ringing_detected"):
            _add(
                "tdr_late_ringing",
                source_tools=["tool_7_tdr_ifft"],
                severity="info",
                symptom=f"Elevated TDR late-time ringing (ratio={t7.get('late_ringing_ratio')})",
                physical_cause="Trapped high-Q standing wave or weakly damped parasitic resonance",
                parameter_action="Check stub/slot higher-order modes or load isolation resistor damping",
                direction_hint="damp_spurious_standing_wave",
                metrics={"late_ringing_ratio": t7.get("late_ringing_ratio")},
            )

    # 9. Characteristic Mode Analysis (Tool 15) & Rollett Stability (Tool 22)
    if t15.get("available") and not t15.get("radiator_resonant"):
        ms_list = list(t15.get("modal_significance") or [])
        lam_list = list(t15.get("eigenvalues") or [])
        _add(
            "cma_non_resonant_mode",
            source_tools=["tool_15_cma"],
            severity="info",
            symptom=f"Dominant CMA mode not at natural resonance at f_center (MS={ms_list[:2]}, lambda={lam_list[:2]})",
            physical_cause="Reactive modal energy (|lambda| > 0.1); capacitive if lambda<0, inductive if lambda>0 (applicable mainly to radiating elements)",
            parameter_action="For antennas/radiators: lengthen/slot radiator if lambda<0 or shrink/load capacitively if lambda>0 to bring MS>=0.707; ignore for closed guided-wave networks",
            direction_hint="tune_cma_mode_to_resonance",
            metrics={
                "significant_mode_count": t15.get("significant_mode_count"),
                "cma_top_ms": _safe_clean_round(ms_list[0], 4) if ms_list else None,
            },
        )
    if t22.get("available") and (t22.get("unconditionally_stable") is False):
        _add(
            "rollett_stability_alert",
            source_tools=["tool_22_rollett_stability"],
            severity="high",
            symptom=f"Rollett stability margin violated at {t22.get('k_min_freq_ghz')} GHz (K_min={t22.get('k_min')}, mu_min={t22.get('mu_min')})",
            physical_cause="Non-passive numerical swing (|S|>1) or active reflection excursion inside band",
            parameter_action="For passive networks verify sweep convergence/port renormalization; for active paths add source/load resistive stabilization outside circles",
            direction_hint="check_rollett_stability_margin",
            metrics={"k_min": t22.get("k_min"), "mu_min": t22.get("mu_min")},
        )

    high_pri = [a for a in actions if str(a.get("sev") or "info") != "info"]
    filtered = high_pri if high_pri else actions
    filtered.sort(key=lambda item: _SEVERITY_ORDER.get(str(item.get("sev") or "info"), 9))
    return filtered


def _build_compressed_tool_digest(raw_reduction: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact flat scalar-only digest covering cold tools 1-22."""
    t1 = raw_reduction.get("dissipation_svd") or {}
    t2 = raw_reduction.get("symmetry_eigenmodes") or {}
    c4 = t2.get("c4_eigenmode") or {}
    t4 = raw_reduction.get("group_delay_dispersion") or {}
    t5 = raw_reduction.get("bode_fano") or {}
    t6 = raw_reduction.get("impedance_and_notch") or {}
    t7 = raw_reduction.get("tdr_impulse") or {}
    t15 = raw_reduction.get("cma") or {}
    t16 = raw_reduction.get("vector_fitting") or {}
    t17 = raw_reduction.get("coupling_matrix") or {}
    t19 = raw_reduction.get("active_tarc") or {}
    t20 = raw_reduction.get("kramers_kronig") or {}
    t22 = raw_reduction.get("rollett_stability") or {}
    vf_poles = list(t16.get("poles") or [])
    dom_pole = vf_poles[0] if vf_poles else {}
    ms_list = list(t15.get("modal_significance") or [])
    imp_w = t6.get("impedance_worst") or {}

    flat = {
        "passivity_ok": t1.get("passivity_ok"),
        "kk_ok": t20.get("causality_ok"),
        "loss_max": _safe_clean_round(t1.get("lambda_max"), 3),
        "z_worst": imp_w.get("tag"),
        "bf_margin_db": _safe_clean_round(t5.get("margin_to_bode_fano_db"), 2),
        "vf_f0_ghz": _safe_clean_round(dom_pole.get("freq_ghz"), 4),
        "vf_q": _safe_clean_round(dom_pole.get("q_loaded"), 1),
        "cm_qe": _safe_clean_round(t17.get("estimated_q_e"), 2),
        "cm_k12": _safe_clean_round(t17.get("estimated_k12"), 5),
        "tarc_db": _safe_clean_round(t19.get("worst_tarc_db"), 2),
        "c4_ar_db": _safe_clean_round(c4.get("implied_AR_dB"), 2),
        "gd_var_ps": _safe_clean_round(t4.get("tau_g_variation_ps"), 1),
        "cma_ms": _safe_clean_round(ms_list[0], 3) if ms_list else None,
        "tdr_loc": (t7.get("resolution_gate") or {}).get("localizable"),
        "k_min": _safe_clean_round(t22.get("k_min"), 3),
    }
    return {k: v for k, v in flat.items() if v is not None}


def compress_physics_reduction(
    full_reduction: dict[str, Any],
    *,
    keep_raw: bool = False,
) -> dict[str, Any]:
    """Compress verbose raw Tools 1-22 outputs into unified symptom->action guidance + flat scalar digest."""
    baseline_keys = {
        k: v
        for k, v in full_reduction.items()
        if k not in ("symptom_to_action", "compressed_summary", "compression_stats", "circuit_level_prediction_unverified_by_hfss")
    }
    orig_raw_bytes = len(json.dumps(baseline_keys, ensure_ascii=False))
    actions = list(full_reduction.get("symptom_to_action") or build_symptom_to_action_plan(full_reduction))
    digest = _build_compressed_tool_digest(full_reduction)
    out = dict(full_reduction)
    collapsed_keys: list[str] = []
    if not keep_raw:
        for key in _COLD_OR_VERBOSE_TOOL_KEYS:
            if key in out:
                out.pop(key, None)
                collapsed_keys.append(key)
        actions = actions[:4]
        out["first_principle_symptoms"] = [
            {"axiom": s.get("axiom"), "severity": s.get("severity")}
            for s in (out.get("first_principle_symptoms") or [])[:4]
            if isinstance(s, dict)
        ]
    out["symptom_to_action"] = actions
    out["compressed_summary"] = digest
    out["circuit_level_prediction_unverified_by_hfss"] = True
    out["compression_stats"] = {
        "orig_raw_bytes": int(orig_raw_bytes),
        "compressed_bytes": 0,
        "bytes_saved": 0,
        "reduction_ratio": 0.0,
        "collapsed_count": len(collapsed_keys),
        "raw_tools_retained": bool(keep_raw),
    }
    comp_bytes = len(json.dumps(out, ensure_ascii=False))
    saved = max(0, int(orig_raw_bytes) - int(comp_bytes))
    ratio = _clean_round(saved / max(int(orig_raw_bytes), 1), 4)
    out["compression_stats"] = {
        "orig_raw_bytes": int(orig_raw_bytes),
        "compressed_bytes": int(comp_bytes),
        "bytes_saved": int(saved),
        "reduction_ratio": ratio,
        "collapsed_count": len(collapsed_keys),
        "raw_tools_retained": bool(keep_raw),
    }
    return out


def compile_first_principle_symptom_vector(
    ts_parsed: dict[str, Any],
    *,
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    f0_ghz: float | None = None,
    s11_limit_db: float = -10.0,
    eps_eff: float = 2.5,
    device_length_mm: float | None = None,
    target_freqs_ghz: list[float] | tuple[float, ...] | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    """Compile zero-cost M1 textbook first-principle symptoms across Tools 1,2,4,5,6,7,15,16,17,19,20,22."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    n_ports = int(ts_parsed["n_ports"])
    idx = _band_indices(freqs, target_band_ghz)
    f0 = float(f0_ghz) if f0_ghz is not None else float(0.5 * (freqs[idx[0]] + freqs[idx[-1]]))

    t1 = dissipation_eigenmodes(ts_parsed)
    t2 = symmetry_eigenmode_decomp(ts_parsed, band_idx=idx)
    t4 = group_delay_dispersion(ts_parsed, target_band_ghz=target_band_ghz)
    t5 = bode_fano_limit(ts_parsed, target_band_ghz=target_band_ghz, s11_limit_db=s11_limit_db)
    t6 = impedance_quadrant_and_notch_robustness(ts_parsed, target_band_ghz=target_band_ghz)
    t7 = tdr_impulse_response(ts_parsed, port_i=0, port_j=0, eps_eff=eps_eff, device_length_mm=device_length_mm)
    t15 = characteristic_mode_analysis(ts_parsed)
    t16 = vector_fitting_poles(ts_parsed, port_i=0, port_j=0)
    t17 = coupling_matrix_inband_summary(ts_parsed, target_band_ghz=target_band_ghz)
    t19 = active_scan_reflection_and_tarc(ts_parsed, target_band_ghz=target_band_ghz)
    t20 = kramers_kronig_causality_check(ts_parsed, port_i=0, port_j=0)
    t22 = rollett_stability_and_gain_circles(ts_parsed, target_band_ghz=target_band_ghz)

    mb_info = _extract_matched_band_and_checkpoints(
        ts_parsed,
        target_band_ghz=target_band_ghz,
        f0_ghz=f0,
        s11_limit_db=s11_limit_db,
        target_freqs_ghz=target_freqs_ghz,
        device_id=device_id,
    )
    f_obs = float(mb_info["observed_center_ghz"])
    scale_ratio = float(mb_info["warm_start_length_scale_hint"])
    scale_ok = bool(mb_info["scale_hint_applicable"])
    mba = mb_info["matched_band_analysis"]

    symptoms: list[dict[str, Any]] = []
    if not t1["passivity_ok"] or (t20.get("causality_ok") is False):
        symptoms.append({"axiom": "energy_conservation_and_causality", "severity": "critical", "detail": "passivity_or_kramers_kronig_violation"})
    if t1["lambda_max"] > 0.35:
        symptoms.append({"axiom": "energy_dissipation", "severity": "moderate", "detail": f"lossiest_mode={t1['lossiest_mode']} (lambda_max={t1['lambda_max']})"})
    imp_tag = t6["impedance_worst"]["tag"]
    if imp_tag != "matched":
        symptoms.append({"axiom": "transmission_line_impedance", "severity": "high", "detail": f"{imp_tag} -> {t6['impedance_worst']['directional_hint']}"})
    if scale_ok and abs(f_obs - f0) / max(f0, 1e-6) >= 0.015:
        symptoms.append({"axiom": "electrical_length_detuning", "severity": "high", "detail": f"f_obs={f_obs:.4f} vs f0={f0:.4f} GHz (scale={scale_ratio:.4f})"})
    if (not scale_ok) and mba.get("unmatched_edge") in ("high_band_edge", "low_band_edge") and mba.get("frequency_shift_note"):
        symptoms.append({"axiom": "band_edge_cutoff_or_mismatch", "severity": "high", "detail": mba["frequency_shift_note"]})
    if t5["near_physical_limit"]:
        symptoms.append({"axiom": "resonance_q_bode_fano", "severity": "high", "detail": f"near_bode_fano_limit (margin={t5['margin_to_bode_fano_db']} dB)"})
    ar_val = t2.get("c4_eigenmode", {}).get("implied_AR_dB")
    if ar_val is not None and ar_val > 3.0:
        symptoms.append({"axiom": "symmetry_eigenmode", "severity": "high", "detail": f"c4_implied_AR={ar_val} dB"})
    if not t15["radiator_resonant"]:
        symptoms.append({"axiom": "boundary_mode_purity", "severity": "info", "detail": "cma_non_resonant_at_center"})

    out = {
        "module": "M1_physics_reduction",
        "n_ports": n_ports,
        "target_center_ghz": _clean_round(f0, 4),
        "observed_center_ghz": _clean_round(f_obs, 4),
        "warm_start_length_scale_hint": _clean_round(scale_ratio, 5),
        "scale_hint_applicable": scale_ok,
        "multi_band": bool(mb_info["multi_band"]),
        "matched_band_analysis": mba,
        "band_checkpoints": mb_info["band_checkpoints"],
        "per_port_worst_rl_db": mb_info["per_port_worst_rl_db"],
        "first_principle_symptoms": symptoms,
        "dissipation_svd": t1,
        "symmetry_eigenmodes": t2,
        "group_delay_dispersion": t4,
        "bode_fano": t5,
        "impedance_and_notch": t6,
        "tdr_impulse": t7,
        "cma": t15,
        "vector_fitting": t16,
        "coupling_matrix": t17,
        "active_tarc": t19,
        "kramers_kronig": t20,
        "rollett_stability": t22,
    }
    if n_ports == 2 and not bool(mb_info["multi_band"]):
        lo_t, hi_t = (float(target_band_ghz[0]), float(target_band_ghz[1])) if (target_band_ghz is not None and len(target_band_ghz) == 2) else (float(freqs[idx[0]]), float(freqs[idx[-1]]))
        out["filter_pole_zero_summary"] = _extract_2port_filter_pole_zero_summary(
            freqs,
            np.asarray(ts_parsed["S"], dtype=np.complex128),
            lo_t,
            hi_t,
        )
    out["symptom_to_action"] = build_symptom_to_action_plan(out)
    return out


def compact_physics_brief(full_reduction: dict[str, Any]) -> dict[str, Any]:
    """Return a compact (<100-byte) HFSS-derived M1 reduction summary safe for m1_validity_gate."""
    t1 = full_reduction["dissipation_svd"]
    t6 = full_reduction["impedance_and_notch"]
    return {
        "lmin": _clean_round(float(t1["lambda_min"]), 4),
        "imp": t6["impedance_worst"]["tag"][:12],
        "scale": _clean_round(float(full_reduction["warm_start_length_scale_hint"]), 4),
        "scale_ok": bool(full_reduction.get("scale_hint_applicable", True)),
    }
