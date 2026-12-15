"""Shared S-parameter gate and physical consistency evaluator for prescreen, diagnose, and HFSS."""
from __future__ import annotations

from typing import Any

import numpy as np


def to_db(mag: np.ndarray | float) -> np.ndarray | float:
    """Convert linear magnitude array or scalar to dB with a -240 dB floor."""
    return 20.0 * np.log10(np.maximum(np.abs(mag), 1e-12))


def wrap_deg_180(deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle difference in degrees into [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


def _merge_band_gates(band: dict[str, Any]) -> dict[str, Any]:
    merged = dict(band)
    nested = band.get("gates")
    if isinstance(nested, dict):
        for k, v in nested.items():
            merged.setdefault(k, v)
    return merged


def _band_bounds(band: dict[str, Any]) -> tuple[float, float]:
    if "band_ghz" in band:
        lo, hi = band["band_ghz"]
        return float(lo), float(hi)
    if "f_min_ghz" in band and "f_max_ghz" in band:
        return float(band["f_min_ghz"]), float(band["f_max_ghz"])
    raise ValueError("Band requires band_ghz ([lo, hi]) or f_min_ghz/f_max_ghz")


def _gate_record(
    name: str,
    measured: float | None,
    limit: float,
    margin_native: float,
    margin_norm: float,
    unit: str,
    worst_ghz: float,
    worst_port: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "name": name,
        "measured": None if measured is None else round(float(measured), 4),
        "limit": round(float(limit), 4),
        "margin_native": round(float(margin_native), 4),
        "margin_norm": round(float(margin_norm), 4),
        "unit": unit,
        "worst_ghz": round(float(worst_ghz), 5),
        "passed": bool(margin_native >= -1e-9),
    }
    if worst_port is not None:
        rec["worst_port"] = worst_port
    if note is not None:
        rec["note"] = note
    return rec


def evaluate_s_bands(
    freqs_ghz: np.ndarray | list[float],
    s_mats: np.ndarray,
    bands: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate S-parameters against band specifications using a single shared metric definition."""
    freqs = np.asarray(freqs_ghz, dtype=float)
    s_arr = np.asarray(s_mats, dtype=np.complex128)
    if freqs.ndim != 1 or len(freqs) == 0:
        raise ValueError("freqs_ghz must be a non-empty 1D array")
    if s_arr.ndim != 3 or s_arr.shape[0] != len(freqs) or s_arr.shape[1] != s_arr.shape[2] or s_arr.shape[1] < 2:
        raise ValueError(f"s_mats shape {s_arr.shape} invalid for {len(freqs)} frequencies")
    n_ports = int(s_arr.shape[1])

    # Global physical consistency across the exported/computed sweep.
    sigmas = np.linalg.svd(s_arr, compute_uv=False)
    per_freq_max_sigma = np.max(sigmas, axis=1)
    max_sigma_idx = int(np.argmax(per_freq_max_sigma))
    max_sigma = float(per_freq_max_sigma[max_sigma_idx])
    max_asym = float(np.max(np.abs(s_arr - np.transpose(s_arr, (0, 2, 1)))))
    passivity = {
        "max_sigma": round(max_sigma, 5),
        "max_sigma_ghz": round(float(freqs[max_sigma_idx]), 5),
        "passive": bool(max_sigma <= 1.005),
    }
    reciprocity = {
        "max_asym": round(max_asym, 6),
        "reciprocal": bool(max_asym <= 1e-3),
    }

    band_reports: list[dict[str, Any]] = []
    all_gates: list[tuple[str, dict[str, Any]]] = []

    for b_idx, raw_band in enumerate(bands or []):
        band = _merge_band_gates(raw_band)
        lo, hi = _band_bounds(band)
        if hi < lo:
            raise ValueError(f"Invalid band bounds {[lo, hi]}")
        idx = np.where((freqs >= lo - 1e-9) & (freqs <= hi + 1e-9))[0]
        if not len(idx):
            raise ValueError(f"No frequency samples inside band {[lo, hi]}")
        s_b = s_arr[idx]
        f_b = freqs[idx]
        bname = str(band.get("name") or f"band_{b_idx + 1}")
        summary: dict[str, Any] = {
            "name": bname,
            "band_ghz": [lo, hi],
            "samples": int(len(idx)),
        }

        sii_stack = []
        sii_max_per_port = []
        for p in range(n_ports):
            sii_db = to_db(s_b[:, p, p])
            sii_stack.append(sii_db)
            sii_max = float(np.max(sii_db))
            sii_max_per_port.append(sii_max)
            summary[f"s{p + 1}{p + 1}_max_db"] = round(sii_max, 3)

        sii_mat = np.stack(sii_stack, axis=1)  # (F_b, N)
        worst_flat_idx = int(np.argmax(sii_mat))
        worst_f_i, worst_p_i = divmod(worst_flat_idx, n_ports)
        worst_rl_all = float(sii_mat[worst_f_i, worst_p_i])
        summary["worst_rl_all_ports_db"] = round(worst_rl_all, 3)
        summary["worst_rl_port"] = f"P{worst_p_i + 1}"
        summary["worst_rl_ghz"] = round(float(f_b[worst_f_i]), 5)
        summary["worst_s11_ghz"] = round(float(f_b[int(np.argmax(sii_mat[:, 0]))]), 5)

        for p in range(1, n_ports):
            sp1_db = to_db(s_b[:, p, 0])
            summary[f"s{p + 1}1_min_db"] = round(float(np.min(sp1_db)), 3)
            summary[f"s{p + 1}1_max_db"] = round(float(np.max(sp1_db)), 3)

        gates: list[dict[str, Any]] = []

        if "s11_max_db" in band:
            lim = float(band["s11_max_db"])
            j11 = int(np.argmax(sii_mat[:, 0]))
            meas = float(sii_mat[j11, 0])
            gates.append(_gate_record("s11_max_db", meas, lim, lim - meas, (lim - meas) / 1.0, "dB", float(f_b[j11]), "P1"))

        rl_all_key = "rl_all_ports_max_db" if "rl_all_ports_max_db" in band else (
            "all_port_sii_max_db" if "all_port_sii_max_db" in band else None
        )
        if rl_all_key is not None:
            lim = float(band[rl_all_key])
            gates.append(_gate_record(
                "rl_all_ports_max_db", worst_rl_all, lim, lim - worst_rl_all, (lim - worst_rl_all) / 1.0,
                "dB", float(f_b[worst_f_i]), f"P{worst_p_i + 1}",
            ))

        if "transmission_max_db" in band:
            lim = float(band["transmission_max_db"])
            s21_db_only = to_db(np.abs(s_b[:, 1, 0]))
            if n_ports >= 3:
                s31_db_only = to_db(np.abs(s_b[:, 2, 0]))
                trans_worst = np.maximum(s21_db_only, s31_db_only)
                jtr = int(np.argmax(trans_worst))
                meas = float(trans_worst[jtr])
                port_lbl = "P2" if s21_db_only[jtr] >= s31_db_only[jtr] else "P3"
            else:
                jtr = int(np.argmax(s21_db_only))
                meas = float(s21_db_only[jtr])
                port_lbl = "P2"
            summary["transmission_max_db"] = round(meas, 3)
            gates.append(_gate_record("transmission_max_db", meas, lim, lim - meas, (lim - meas) / 1.0, "dB", float(f_b[jtr]), port_lbl))

        if n_ports >= 3:
            s21_mag = np.abs(s_b[:, 1, 0])
            s31_mag = np.abs(s_b[:, 2, 0])
            s32_db = np.maximum(to_db(s_b[:, 2, 1]), to_db(s_b[:, 1, 2]))
            j32 = int(np.argmax(s32_db))
            summary["s32_max_db"] = round(float(s32_db[j32]), 3)

            ex_db = -10.0 * np.log10(np.maximum(s21_mag ** 2 + s31_mag ** 2, 1e-24))
            jex = int(np.argmax(ex_db))
            summary["excess_loss_23_max_db"] = round(float(ex_db[jex]), 3)

            ratio_db = 20.0 * np.log10(np.maximum(s21_mag, 1e-12) / np.maximum(s31_mag, 1e-12))
            summary["p2_over_p3_db_range"] = [round(float(np.min(ratio_db)), 3), round(float(np.max(ratio_db)), 3)]

            if n_ports >= 4:
                s41_db = np.maximum(to_db(s_b[:, 3, 0]), to_db(s_b[:, 0, 3]))
                j41 = int(np.argmax(s41_db))
                summary["s41_max_db"] = round(float(s41_db[j41]), 3)
                if "s41_max_db" in band:
                    lim = float(band["s41_max_db"])
                    meas = float(s41_db[j41])
                    gates.append(_gate_record("s41_max_db", meas, lim, lim - meas, (lim - meas) / 1.0, "dB", float(f_b[j41]), "P4-P1"))

            if "s32_max_db" in band:
                lim = float(band["s32_max_db"])
                meas = float(s32_db[j32])
                gates.append(_gate_record("s32_max_db", meas, lim, lim - meas, (lim - meas) / 1.0, "dB", float(f_b[j32]), "P3-P2"))

            if "excess_loss_max_db" in band:
                lim = float(band["excess_loss_max_db"])
                meas = float(ex_db[jex])
                gates.append(_gate_record("excess_loss_max_db", meas, lim, lim - meas, (lim - meas) / 1.0, "dB", float(f_b[jex]), "P2+P3"))

            if "ratio_target_db" in band and "ratio_tol_db" in band:
                target = float(band["ratio_target_db"])
                tol = max(float(band["ratio_tol_db"]), 1e-6)
                abs_err = np.abs(ratio_db - target)
                jrat = int(np.argmax(abs_err))
                meas = float(abs_err[jrat])
                summary["ratio_err_max_db"] = round(meas, 3)
                gates.append(_gate_record("ratio_err_max_db", meas, tol, tol - meas, (tol - meas) / tol, "dB", float(f_b[jrat]), "P2:P3"))

            min_trans = np.minimum(s21_mag, s31_mag)
            valid_phase = min_trans >= 1e-6
            if np.all(valid_phase):
                phase_diff = wrap_deg_180(np.angle(s_b[:, 2, 0] / s_b[:, 1, 0], deg=True))
                summary["arg_s31_over_s21_deg_range"] = [round(float(np.min(phase_diff)), 2), round(float(np.max(phase_diff)), 2)]
                if "phase_target_deg" in band and "phase_tol_deg" in band:
                    target_p = float(band["phase_target_deg"])
                    tol_p = max(float(band["phase_tol_deg"]), 1e-6)
                    perr_arr = np.abs(wrap_deg_180(phase_diff - target_p))
                    jp = int(np.argmax(perr_arr))
                    perr = float(perr_arr[jp])
                    summary["phase_err_max_deg"] = round(perr, 2)
                    gates.append(_gate_record("phase_err_max_deg", perr, tol_p, tol_p - perr, (tol_p - perr) / tol_p, "deg", float(f_b[jp]), "S31/S21"))
            else:
                summary["arg_s31_over_s21_deg_range"] = None
                if "phase_target_deg" in band and "phase_tol_deg" in band:
                    jzero = int(np.argmin(min_trans))
                    tol_p = max(float(band["phase_tol_deg"]), 1e-6)
                    summary["phase_err_max_deg"] = None
                    gates.append(_gate_record(
                        "phase_err_max_deg", None, tol_p, -tol_p * 10.0, -10.0, "deg", float(f_b[jzero]), "S31/S21",
                        note="phase_undefined_near_zero_transmission",
                    ))

        if gates:
            worst_gate = min(gates, key=lambda g: g["margin_norm"])
            summary["gates"] = gates
            summary["worst_norm_margin"] = worst_gate["margin_norm"]
            summary["worst_gate_name"] = worst_gate["name"]
            summary["passed"] = bool(all(g["passed"] for g in gates))
            for g in gates:
                all_gates.append((bname, g))
        else:
            summary["gates"] = []
            summary["worst_norm_margin"] = None
            summary["worst_gate_name"] = None
            summary["passed"] = None

        band_reports.append(summary)

    total_gates = len(all_gates)
    gates_passed = sum(1 for _, g in all_gates if g["passed"])
    if all_gates:
        worst_bname, worst_g = min(all_gates, key=lambda item: item[1]["margin_norm"])
        all_passed: bool | None = bool(gates_passed == total_gates)
        worst_norm_margin: float | None = worst_g["margin_norm"]
        worst_gate_name: str | None = f"{worst_bname}:{worst_g['name']}"
    else:
        all_passed = None
        worst_norm_margin = None
        worst_gate_name = None

    return {
        "bands": band_reports,
        "all_passed": all_passed,
        "gates_passed": gates_passed,
        "total_gates": total_gates,
        "worst_norm_margin": worst_norm_margin,
        "worst_gate_name": worst_gate_name,
        "passivity": passivity,
        "reciprocity": reciprocity,
    }
