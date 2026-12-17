"""M2 Causal Routing, M3 Fast Co-Optimization, M4 EIG Scheduler, L4 Realizability & Dual-Loop Preflight.

Covers Tools 10-14, Tool 18, signed L0-L4 causal chains, Premise Collapse conflict rollback,
Section 4.4 NAACL metrics (DCF/ZCPR/RPR/Budget-Normalized Gain), and Section 9.1-9.3
Shapely constraint-graph invariants + 4 textbook pre-solve EM gates.

Pure NumPy + Shapely + Python stdlib (no scipy / skrf dependencies).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from shapely.geometry import box

from .physics_reduction import _band_indices, _safe_db, bode_fano_limit

_C0_MM_PER_GHZ = 299.792458
_UNVERIFIED_TAG = {
    "circuit_level_prediction_unverified_by_hfss": True,
    "status": "candidate_unverified_by_hfss",
}


def _snap_grid(val: float, grid: float) -> float:
    if grid <= 0:
        return round(float(val), 6)
    return round(round(float(val) / grid) * grid, 6)


# ---------------------------------------------------------------------------
# Tool 10: Cost-Normalized Expected Information Gain (EIG) Selector
# ---------------------------------------------------------------------------
def cost_normalized_eig_select(
    hypotheses: list[dict[str, Any]] | list[str],
    candidate_actions: list[dict[str, Any]],
    epsilon: float = 1e-3,
) -> dict[str, Any]:
    """Tool 10: Rank candidate actions by EIG(a) / (Cost(a) + epsilon), prioritizing Cost=0 checks."""
    h_ids = [
        str(h["hypothesis_id"] if isinstance(h, dict) else h)
        for h in hypotheses
        if not (isinstance(h, dict) and h.get("status") == "contradicted")
    ]
    n_h = len(h_ids)
    h_set = set(h_ids)
    h_prior = math.log2(n_h) if n_h > 1 else 0.0

    ranked: list[dict[str, Any]] = []
    for act in candidate_actions:
        aid = str(act.get("action_id", "unknown_action"))
        cost = max(0.0, float(act.get("cost", 1.0)))
        partitions = act.get("partitions")
        if partitions is None and act.get("discriminates"):
            disc = set(str(x) for x in act["discriminates"]) & h_set
            rem = h_set - disc
            partitions = [sorted(disc), sorted(rem)]
        elif partitions is None:
            # Default heuristic: action isolates 1 hypothesis vs remainder when >= 2 hypotheses exist
            target_h = act.get("target_hypothesis_id")
            if target_h and str(target_h) in h_set and n_h >= 2:
                partitions = [[str(target_h)], sorted(h_set - {str(target_h)})]
            else:
                partitions = [sorted(h_set)]

        cond_entropy = 0.0
        if n_h > 1:
            covered: set[str] = set()
            clean_groups: list[list[str]] = []
            for grp in partitions:
                g_clean = [x for x in (str(v) for v in grp) if x in h_set and x not in covered]
                covered.update(g_clean)
                if g_clean:
                    clean_groups.append(g_clean)
            leftover = sorted(h_set - covered)
            if leftover:
                clean_groups.append(leftover)
            for grp in clean_groups:
                p_y = len(grp) / n_h
                cond_entropy += p_y * math.log2(len(grp))

        eig = max(0.0, h_prior - cond_entropy)
        score = eig / (cost + float(epsilon))
        ranked.append(
            {
                "action_id": aid,
                "action_type": act.get("action_type", "unknown"),
                "cost": round(cost, 4),
                "eig_bits": round(eig, 6),
                "cost_normalized_score": round(score, 4),
                "payload": act.get("payload"),
            }
        )

    ranked.sort(key=lambda r: (r["cost_normalized_score"], r["eig_bits"], -r["cost"]), reverse=True)
    return {
        "tool": "tool_10_cost_normalized_eig",
        "surviving_count": n_h,
        "prior_entropy_bits": round(h_prior, 6),
        "selected": ranked[0] if ranked else None,
        "ranked_actions": ranked,
    }


# ---------------------------------------------------------------------------
# Signed L0-L4 Causal Chain Validator & Premise Collapse Conflict Detector
# ---------------------------------------------------------------------------
def validate_signed_causal_chain(chain_entry: dict[str, Any]) -> dict[str, Any]:
    """Validate strict L4->L3->L2->L1 causal chain schema (blocks L4->L1 skipping)."""
    errors: list[str] = []
    if not isinstance(chain_entry, dict):
        return {"valid": False, "errors": ["chain_entry must be a dict"]}

    cc = chain_entry.get("causal_chain")
    if not isinstance(cc, dict):
        errors.append("missing causal_chain block (L4->L3->L2->L1 required)")
    else:
        for req_layer in ("L4_root_cause", "L3_field_mechanism", "L2_circuit_signature", "L1_metric_effect"):
            val = cc.get(req_layer)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"missing or empty {req_layer} (L4->L1 skip prohibited)")

        edge_signs = cc.get("edge_signs")
        if edge_signs is not None:
            if not isinstance(edge_signs, (list, tuple)) or len(edge_signs) != 3:
                errors.append("edge_signs must contain 3 directional signs [+1/-1/0] for L4->L3->L2->L1")
            elif not all(s in (-1, 0, 1, "-", "+", "0") for s in edge_signs):
                errors.append("edge_signs values must be in {-1, 0, +1, '-', '+', '0'}")

    zcf = chain_entry.get("zero_cost_falsification")
    if not isinstance(zcf, dict) or not str(zcf.get("secondary_observable", "")).strip():
        errors.append("missing zero_cost_falsification.secondary_observable")

    mc = chain_entry.get("monotonicity_check")
    if not isinstance(mc, dict) or str(mc.get("expected_sign", "")) not in ("+", "-", "0", "1", "-1"):
        errors.append("missing or invalid monotonicity_check.expected_sign")
    elif not str(mc.get("premise_collapse_action", "")).strip():
        errors.append("missing monotonicity_check.premise_collapse_action")

    rc = chain_entry.get("realizability_check")
    if not isinstance(rc, dict) or rc.get("parasitic_and_tolerance_checked") is not True:
        errors.append("realizability_check.parasitic_and_tolerance_checked must be True")

    return {"valid": len(errors) == 0, "errors": errors}


def check_monotonicity_conflict(
    comparisons: list[dict[str, Any]],
    expected_signs: dict[str, str] | None = None,
    *,
    noise_pvs: float = 0.005,
    noise_db: float = 0.3,
) -> dict[str, Any]:
    """Section 4.3: Detect qualitative monotonicity conflicts and trigger Premise Collapse rollback."""
    conflicts: list[dict[str, Any]] = []
    if not expected_signs:
        return {"premise_collapse": False, "rollback_layer": None, "conflicts": []}

    for comp in comparisons:
        t_verdict = str(comp.get("trial_gate_verdict") or "")
        if t_verdict.startswith("INVALID") or comp.get("provenance_verified") is False:
            continue
        changed = comp.get("changed_parameters") or {}
        if len(changed) != 1:
            continue
        pname, pinfo = next(iter(changed.items()))
        dp = float(pinfo.get("delta") or 0.0)
        if not math.isfinite(dp) or abs(dp) <= 1e-12:
            continue
        dp_sign = 1 if dp > 0 else -1

        # Check PVS directional expectation if registered as f"{pname}:pvs" or pname
        pvs_key = f"{pname}:pvs" if f"{pname}:pvs" in expected_signs else (pname if pname in expected_signs else None)
        obs_pvs = comp.get("delta_pvs")
        if pvs_key is not None and obs_pvs is not None:
            obs_pvs_f = float(obs_pvs)
            if math.isfinite(obs_pvs_f) and abs(obs_pvs_f) > noise_pvs:
                raw_exp = str(expected_signs[pvs_key]).strip()
                exp_s = 1 if raw_exp in ("+", "1") else (-1 if raw_exp in ("-", "-1") else 0)
                obs_s = 1 if obs_pvs_f > 0 else -1
                if (exp_s == 0) or (obs_s == -(dp_sign * exp_s)):
                    conflicts.append(
                        {
                            "comparison_id": comp.get("comparison_id"),
                            "parameter": pname,
                            "observable": "pvs",
                            "delta_param": dp,
                            "delta_obs": obs_pvs_f,
                            "expected_product_sign": 0 if exp_s == 0 else (dp_sign * exp_s),
                            "observed_sign": obs_s,
                        }
                    )

        # Check metric deltas registered as f"{pname}:{metric}"
        for mname, minfo in (comp.get("metric_deltas") or {}).items():
            key_m = f"{pname}:{mname}"
            if key_m in expected_signs and isinstance(minfo, dict):
                raw_dv = minfo.get("delta_worst_value")
                if raw_dv is None:
                    raw_dv = minfo.get("delta")
                if raw_dv is None:
                    continue
                d_val = float(raw_dv)
                if not math.isfinite(d_val) or abs(d_val) <= noise_db:
                    continue
                raw_exp_m = str(expected_signs[key_m]).strip()
                exp_s = 1 if raw_exp_m in ("+", "1") else (-1 if raw_exp_m in ("-", "-1") else 0)
                obs_s = 1 if d_val > 0 else -1
                if (exp_s == 0) or (obs_s == -(dp_sign * exp_s)):
                    conflicts.append(
                        {
                            "comparison_id": comp.get("comparison_id"),
                            "parameter": pname,
                            "observable": mname,
                            "delta_param": dp,
                            "delta_obs": d_val,
                            "expected_product_sign": 0 if exp_s == 0 else (dp_sign * exp_s),
                            "observed_sign": obs_s,
                        }
                    )

    if conflicts:
        return {
            "premise_collapse": True,
            "rollback_layer": "L3",
            "reason": "Qualitative monotonicity sign conflict above solver noise; freeze local tuning and inspect L0/L3 physics.",
            "conflicts": conflicts,
        }
    return {"premise_collapse": False, "rollback_layer": None, "conflicts": []}


# ---------------------------------------------------------------------------
# Tool 11: Frozen EM + Lossless Port-Extension ABCD Co-Optimization
# ---------------------------------------------------------------------------
def port_extension_coopt(
    ts_parsed: dict[str, Any],
    *,
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    eps_eff: float = 2.5,
    z0_ohm: float = 50.0,
    s11_limit_db: float = -10.0,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Tool 11: Fast vectorized ABCD series-line + shunt-open-stub search on frozen .sNp S11(f)."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    idx = _band_indices(freqs, target_band_ghz)
    f_band = freqs[idx]
    gamma_l = s_mat[idx, 0, 0]
    z0 = float(ts_parsed.get("z0_ohm", z0_ohm))
    sqrt_eps = math.sqrt(max(float(eps_eff), 1.0))
    beta = (2.0 * math.pi * f_band * sqrt_eps) / _C0_MM_PER_GHZ  # rad/mm

    base_worst_db = _safe_db(float(np.max(np.abs(gamma_l))))

    # Compact vectorized search space (grid-snapped)
    f_mid = float(0.5 * (f_band[0] + f_band[-1]))
    lam_mid_mm = _C0_MM_PER_GHZ / (max(f_mid, 0.1) * sqrt_eps)
    d_vals = np.unique([_snap_grid(v, grid_mm) for v in np.linspace(0.0, 0.5 * lam_mid_mm, 21)])
    l_stub_vals = np.unique([_snap_grid(v, grid_mm) for v in np.linspace(0.05 * lam_mid_mm, 0.45 * lam_mid_mm, 21)])
    z_stub_vals = np.array([30.0, 40.0, 50.0, 65.0, 80.0], dtype=float)

    # Vectorize over (D, L, Z_s, F)
    # After series line d: Gamma_1 = Gamma_L * exp(-2j * beta * d)
    theta_d = d_vals[:, None] * beta[None, :]  # (D, F)
    gamma_1 = gamma_l[None, :] * np.exp(-2j * theta_d)  # (D, F)
    y_1_norm = (1.0 - gamma_1) / np.where(np.abs(1.0 + gamma_1) > 1e-9, 1.0 + gamma_1, 1e-9 + 0j)  # (D, F)

    theta_l = l_stub_vals[:, None] * beta[None, :]  # (L, F)
    # Clamp near pi/2 singularity cleanly
    tan_tl = np.tan(theta_l)
    tan_tl = np.clip(tan_tl, -1e4, 1e4)
    y_stub_norm = 1j * (z0 / z_stub_vals[None, :, None]) * tan_tl[:, None, :]  # (L, Z, F)

    y_tot = y_1_norm[:, None, None, :] + y_stub_norm[None, :, :, :]  # (D, L, Z, F)
    gamma_in = (1.0 - y_tot) / np.where(np.abs(1.0 + y_tot) > 1e-9, 1.0 + y_tot, 1e-9 + 0j)
    worst_mag = np.max(np.abs(gamma_in), axis=-1)  # (D, L, Z)

    best_flat = int(np.argmin(worst_mag))
    id_d, id_l, id_z = np.unravel_index(best_flat, worst_mag.shape)
    best_worst_db = _safe_db(float(worst_mag[id_d, id_l, id_z]))

    return {
        "tool": "tool_11_port_extension_coopt",
        **_UNVERIFIED_TAG,
        "eps_eff": float(eps_eff),
        "baseline_worst_s11_db": round(base_worst_db, 3),
        "predicted_worst_s11_db": round(best_worst_db, 3),
        "predicted_improvement_db": round(base_worst_db - best_worst_db, 3),
        "predicted_meets_limit": bool(best_worst_db <= float(s11_limit_db)),
        "recommended_port_extension": {
            "d_series_mm": float(d_vals[id_d]),
            "l_stub_mm": float(l_stub_vals[id_l]),
            "z_stub_ohm": float(z_stub_vals[id_z]),
        },
        "candidates_evaluated": int(worst_mag.size),
    }


# ---------------------------------------------------------------------------
# Tool 12: Bandler Space Mapping (Broyden Rank-1 Update)
# ---------------------------------------------------------------------------
def space_mapping_broyden_step(
    x_fine_history: Any,
    x_coarse_history: Any,
    x_coarse_opt: Any,
    *,
    bounds: list[tuple[float, float]] | None = None,
    grid_mm: float = 0.1,
    trust_radius: float | None = None,
) -> dict[str, Any]:
    """Tool 12: Broyden Space Mapping fine-parameter step x_f^(k+1) = x_f^(k) + B_k^-1 (x_c* - x_c^(k))."""
    xf = np.asarray(x_fine_history, dtype=float)
    xc = np.asarray(x_coarse_history, dtype=float)
    xc_opt = np.asarray(x_coarse_opt, dtype=float).reshape(-1)
    if xf.ndim == 1:
        xf = xf[None, :]
    if xc.ndim == 1:
        xc = xc[None, :]
    if xf.shape != xc.shape or xf.shape[1] != xc_opt.size:
        raise ValueError("x_fine_history, x_coarse_history, and x_coarse_opt dimensions must match")

    dim = xf.shape[1]
    b_mat = np.eye(dim, dtype=float)
    for k in range(1, xf.shape[0]):
        dx = xf[k] - xf[k - 1]
        dy = xc[k] - xc[k - 1]
        denom = float(dx @ dx)
        if denom > 1e-12:
            b_mat = b_mat + np.outer(dy - b_mat @ dx, dx) / denom

    residual = xc_opt - xc[-1]
    # Damped solve in case Broyden update becomes ill-conditioned
    b_reg = b_mat.T @ b_mat + 1e-6 * np.eye(dim)
    step = np.linalg.solve(b_reg, b_mat.T @ residual)

    if trust_radius is not None and trust_radius > 0:
        snorm = float(np.linalg.norm(step))
        if snorm > float(trust_radius):
            step = step * (float(trust_radius) / snorm)

    x_next = xf[-1] + step
    x_snapped = np.array([_snap_grid(float(v), grid_mm) for v in x_next], dtype=float)
    if bounds is not None:
        for i, (lo, hi) in enumerate(bounds):
            lo_f, hi_f = float(lo), float(hi)
            if x_snapped[i] < lo_f:
                x_snapped[i] = round(math.ceil(lo_f / max(grid_mm, 1e-9)) * grid_mm, 6) if grid_mm > 0 else lo_f
            elif x_snapped[i] > hi_f:
                x_snapped[i] = round(math.floor(hi_f / max(grid_mm, 1e-9)) * grid_mm, 6) if grid_mm > 0 else hi_f
            x_snapped[i] = min(hi_f, max(lo_f, float(x_snapped[i])))
    grid_infeasible = False
    if trust_radius is not None and trust_radius > 0 and float(np.linalg.norm(x_snapped - xf[-1])) > float(trust_radius):
        delta = x_snapped - xf[-1]
        scaled = xf[-1] + delta * (float(trust_radius) / float(np.linalg.norm(delta)))
        # Snap toward xf[-1] so trust radius is not exceeded after snapping
        if grid_mm > 0:
            x_cand = np.array(
                [
                    (
                        round(math.floor(float(scaled[i]) / grid_mm) * grid_mm, 6)
                        if scaled[i] >= xf[-1, i]
                        else round(math.ceil(float(scaled[i]) / grid_mm) * grid_mm, 6)
                    )
                    for i in range(dim)
                ],
                dtype=float,
            )
            if bounds is not None:
                for i, (lo, hi) in enumerate(bounds):
                    x_cand[i] = min(float(hi), max(float(lo), float(x_cand[i])))
            if float(np.linalg.norm(x_cand - xf[-1])) <= float(trust_radius) + 1e-12:
                x_snapped = x_cand
            else:
                x_snapped = scaled.copy()
                if bounds is not None:
                    for i, (lo, hi) in enumerate(bounds):
                        x_snapped[i] = min(float(hi), max(float(lo), float(x_snapped[i])))
                grid_infeasible = True
        else:
            x_snapped = scaled.copy()
            if bounds is not None:
                for i, (lo, hi) in enumerate(bounds):
                    x_snapped[i] = min(float(hi), max(float(lo), float(x_snapped[i])))

    out = {
        "tool": "tool_12_space_mapping_broyden",
        **_UNVERIFIED_TAG,
        "next_x_fine": [float(v) for v in x_snapped],
        "coarse_residual_norm": round(float(np.linalg.norm(residual)), 6),
        "step_norm": round(float(np.linalg.norm(x_snapped - xf[-1])), 6),
        "b_matrix": [[round(float(v), 5) for v in row] for row in b_mat],
    }
    if grid_infeasible:
        out["grid_infeasible_within_trust_radius"] = True
    return out


# ---------------------------------------------------------------------------
# Tool 13: Co-Calibrated Internal Port Partitioning (Schur / Redheffer)
# ---------------------------------------------------------------------------
def internal_port_partition_coopt(
    s_em_parsed: dict[str, Any],
    external_ports: list[int],
    internal_ports: list[int],
    candidate_terminations: list[dict[str, Any]],
    *,
    target_band_ghz: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Tool 13: Freeze multiport EM network and rapidly score internal port terminations via Schur reduction."""
    freqs = np.asarray(s_em_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(s_em_parsed["S"], dtype=np.complex128)
    n_ports = int(s_mat.shape[1])
    z0 = float(s_em_parsed.get("z0_ohm", 50.0))
    idx = _band_indices(freqs, target_band_ghz)
    ext = [int(p) for p in external_ports]
    intp = [int(p) for p in internal_ports]
    if not ext or not intp:
        raise ValueError("external_ports and internal_ports must both be non-empty")
    if len(set(ext)) != len(ext) or len(set(intp)) != len(intp):
        raise ValueError("Duplicate port indices in external_ports or internal_ports")
    if set(ext) & set(intp):
        raise ValueError(f"external_ports ({ext}) and internal_ports ({intp}) must be disjoint")
    if any(p < 0 or p >= n_ports for p in ext + intp):
        raise ValueError(f"Port indices must lie in [0, {n_ports - 1}]")
    n_int = len(intp)
    eye_i = np.eye(n_int, dtype=np.complex128)

    results: list[dict[str, Any]] = []
    for cand in candidate_terminations:
        cid = str(cand.get("id", f"cand_{len(results) + 1}"))
        ctype = str(cand.get("type", "shunt_c"))
        worst_ext_refl = -1.0
        for k in idx:
            f_hz = float(freqs[k]) * 1e9
            w = 2.0 * math.pi * f_hz
            if "s_matrix" in cand:
                s_term = np.asarray(cand["s_matrix"], dtype=np.complex128)
            else:
                diag_gamma = np.zeros(n_int, dtype=np.complex128)
                if ctype == "shunt_c":
                    c_pf = float(cand.get("c_pf", 1.0))
                    y = 1j * w * (c_pf * 1e-12)
                    g = (1.0 - z0 * y) / (1.0 + z0 * y)
                    diag_gamma[:] = g
                elif ctype == "series_l":
                    l_nh = float(cand.get("l_nh", 1.0))
                    r_ser = float(cand.get("r_ohm", 0.0))
                    z_t = z0 + r_ser + 1j * w * (l_nh * 1e-9)
                    diag_gamma[:] = (z_t - z0) / (z_t + z0)
                else:
                    # Matched or general gamma list
                    gamma_val = complex(cand.get("gamma", 0.0))
                    diag_gamma[:] = gamma_val
                s_term = np.diag(diag_gamma)

            see = s_mat[np.ix_([k], ext, ext)][0]
            sei = s_mat[np.ix_([k], ext, intp)][0]
            sie = s_mat[np.ix_([k], intp, ext)][0]
            sii = s_mat[np.ix_([k], intp, intp)][0]
            s_eff = see + sei @ s_term @ np.linalg.solve(eye_i - sii @ s_term + 1e-12 * eye_i, sie)
            refl = float(np.max(np.abs(np.diag(s_eff))))
            worst_ext_refl = max(worst_ext_refl, refl)

        results.append(
            {
                "candidate_id": cid,
                "type": ctype,
                "params": {k: v for k, v in cand.items() if k not in ("s_matrix",)},
                "predicted_worst_ext_sii_db": round(_safe_db(worst_ext_refl), 3),
            }
        )

    results.sort(key=lambda r: r["predicted_worst_ext_sii_db"])
    return {
        "tool": "tool_13_internal_port_coopt",
        **_UNVERIFIED_TAG,
        "external_ports": ext,
        "internal_ports": intp,
        "best_termination": results[0] if results else None,
        "ranked_terminations": results,
    }


# ---------------------------------------------------------------------------
# Tool 14: Simplified Real Frequency Technique (SRFT) Lossless Matching
# ---------------------------------------------------------------------------
def srft_matching_synthesis(
    ts_parsed: dict[str, Any],
    *,
    target_band_ghz: tuple[float, float] | list[float] | None = None,
    z0_ohm: float = 50.0,
) -> dict[str, Any]:
    """Tool 14: Synthesize lossless L-section matching elements maximizing worst in-band TPG."""
    freqs = np.asarray(ts_parsed["freqs_ghz"], dtype=float)
    s_mat = np.asarray(ts_parsed["S"], dtype=np.complex128)
    idx = _band_indices(freqs, target_band_ghz)
    f_band = freqs[idx]
    f0 = float(0.5 * (f_band[0] + f_band[-1]))
    omega_ratio = f_band / max(f0, 1e-6)
    gamma_l = s_mat[idx, 0, 0]
    z0 = float(ts_parsed.get("z0_ohm", z0_ohm))
    y0 = 1.0 / z0
    z_l = z0 * (1.0 + gamma_l) / np.where(np.abs(1.0 - gamma_l) > 1e-9, 1.0 - gamma_l, 1e-9 + 0j)
    y_l = 1.0 / np.where(np.abs(z_l) > 1e-9, z_l, 1e-9 + 0j)

    base_tpg = 1.0 - np.square(np.abs(gamma_l))
    base_min_tpg = float(np.min(base_tpg))

    # Normalized susceptance b0 and reactance x0 at f0 (positive -> L-type or C-type dispersion)
    x_grid = np.linspace(-2.5, 2.5, 51)
    b_grid = np.linspace(-2.5, 2.5, 51)
    # Frequency-dispersive reactive behavior: +reactance scales with w, -reactance scales with 1/w
    x_disp = np.where(x_grid[:, None] >= 0, x_grid[:, None] * omega_ratio[None, :], x_grid[:, None] / omega_ratio[None, :])  # (X, F)
    b_disp = np.where(b_grid[:, None] >= 0, b_grid[:, None] * omega_ratio[None, :], b_grid[:, None] / omega_ratio[None, :])  # (B, F)

    # Topology A: Shunt jB at load, then Series jX toward source
    y_after_shunt = y_l[None, :] + 1j * y0 * b_disp  # (B, F)
    z_after_shunt = 1.0 / np.where(np.abs(y_after_shunt) > 1e-9, y_after_shunt, 1e-9 + 0j)
    z_tot_a = z_after_shunt[None, :, :] + 1j * z0 * x_disp[:, None, :]  # (X, B, F)
    gamma_a = (z_tot_a - z0) / np.where(np.abs(z_tot_a + z0) > 1e-9, z_tot_a + z0, 1e-9 + 0j)
    min_tpg_a = np.min(1.0 - np.square(np.abs(gamma_a)), axis=-1)

    # Topology B: Series jX at load, then Shunt jB toward source
    z_after_ser = z_l[None, :] + 1j * z0 * x_disp  # (X, F)
    y_after_ser = 1.0 / np.where(np.abs(z_after_ser) > 1e-9, z_after_ser, 1e-9 + 0j)
    y_tot_b = y_after_ser[:, None, :] + 1j * y0 * b_disp[None, :, :]  # (X, B, F)
    gamma_b = (y0 - y_tot_b) / np.where(np.abs(y0 + y_tot_b) > 1e-9, y0 + y_tot_b, 1e-9 + 0j)
    min_tpg_b = np.min(1.0 - np.square(np.abs(gamma_b)), axis=-1)

    best_a_val = float(np.max(min_tpg_a))
    best_b_val = float(np.max(min_tpg_b))
    if best_a_val >= best_b_val:
        topo = "shunt_then_series"
        ix, ib = np.unravel_index(int(np.argmax(min_tpg_a)), min_tpg_a.shape)
        best_tpg = best_a_val
    else:
        topo = "series_then_shunt"
        ix, ib = np.unravel_index(int(np.argmax(min_tpg_b)), min_tpg_b.shape)
        best_tpg = best_b_val

    bf = bode_fano_limit(ts_parsed, target_band_ghz=target_band_ghz)
    return {
        "tool": "tool_14_srft_matching",
        **_UNVERIFIED_TAG,
        "topology": topo,
        "norm_series_x0": round(float(x_grid[ix]), 4),
        "norm_shunt_b0": round(float(b_grid[ib]), 4),
        "baseline_min_tpg": round(max(0.0, base_min_tpg), 5),
        "predicted_min_tpg": round(max(0.0, best_tpg), 5),
        "baseline_min_tpg_db": round(float(10.0 * math.log10(max(base_min_tpg, 1e-12))), 3),
        "predicted_min_tpg_db": round(float(10.0 * math.log10(max(best_tpg, 1e-12))), 3),
        "bode_fano_reference": bf,
    }


# ---------------------------------------------------------------------------
# Tool 18: Multi-Fidelity Gaussian Process / Co-Kriging Surrogate
# ---------------------------------------------------------------------------
def _rbf_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float) -> np.ndarray:
    d2 = np.sum(np.square(x1[:, None, :] - x2[None, :, :]), axis=-1)
    return np.exp(-0.5 * d2 / max(float(length_scale) ** 2, 1e-8))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def multi_fidelity_gp_predict(
    x_fine: Any,
    y_fine: Any,
    x_candidates: Any,
    *,
    x_coarse: Any = None,
    y_coarse: Any = None,
    length_scale: float = 1.0,
    noise: float = 1e-4,
    minimize: bool = False,
) -> dict[str, Any]:
    """Tool 18: Pure-NumPy RBF GP / 2-level Kennedy-O'Hagan Co-Kriging predicting mean, std, and EI."""
    xf = np.asarray(x_fine, dtype=float)
    yf = np.asarray(y_fine, dtype=float).reshape(-1)
    xcand = np.asarray(x_candidates, dtype=float)
    if xf.ndim == 1:
        xf = xf[:, None]
    if xcand.ndim == 1:
        xcand = xcand[:, None]

    # Normalize coordinates by fine sample span for numerical stability
    span = np.maximum(np.ptp(np.vstack([xf, xcand]), axis=0), 1e-6)
    xf_n = xf / span
    xcand_n = xcand / span

    rho = 0.0
    var_c = np.zeros(xcand_n.shape[0], dtype=float)
    if x_coarse is not None and y_coarse is not None:
        xc = np.asarray(x_coarse, dtype=float)
        yc = np.asarray(y_coarse, dtype=float).reshape(-1)
        if xc.ndim == 1:
            xc = xc[:, None]
        xc_n = xc / span
        kc = _rbf_kernel(xc_n, xc_n, length_scale) + float(noise) * np.eye(xc_n.shape[0])
        l_chol_c = np.linalg.cholesky(kc)
        alpha_c = np.linalg.solve(l_chol_c.T, np.linalg.solve(l_chol_c, yc))
        yc_at_f = _rbf_kernel(xf_n, xc_n, length_scale) @ alpha_c
        yc_at_cand = _rbf_kernel(xcand_n, xc_n, length_scale) @ alpha_c
        # Fit y_f ≈ rho * yc_at_f + delta(x)
        denom = float(yc_at_f @ yc_at_f)
        rho = float((yc_at_f @ yf) / denom) if denom > 1e-9 else 1.0
        target_f = yf - rho * yc_at_f
        base_cand = rho * yc_at_cand
        v_c = np.linalg.solve(l_chol_c, _rbf_kernel(xcand_n, xc_n, length_scale).T)
        sig_c2 = max(float(np.var(yc)), 1.0)
        var_c = sig_c2 * np.maximum(1.0 - np.sum(np.square(v_c), axis=0), 0.0)
    else:
        target_f = yf
        base_cand = np.zeros(xcand_n.shape[0], dtype=float)

    mean_f = float(np.mean(target_f))
    sig_f2 = max(float(np.var(target_f)), 1.0)
    kf = _rbf_kernel(xf_n, xf_n, length_scale) + float(noise) * np.eye(xf_n.shape[0])
    l_chol = np.linalg.cholesky(kf)
    alpha_f = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, target_f - mean_f))

    k_star = _rbf_kernel(xcand_n, xf_n, length_scale)
    mu = base_cand + mean_f + k_star @ alpha_f
    v_mat = np.linalg.solve(l_chol, k_star.T)
    var_delta = sig_f2 * np.maximum(1.0 - np.sum(np.square(v_mat), axis=0), 1e-9)
    var = np.maximum(var_delta + (rho ** 2) * var_c, 1e-9)
    std = np.sqrt(var)

    y_best = float(np.min(yf)) if minimize else float(np.max(yf))
    ei = np.zeros(xcand_n.shape[0], dtype=float)
    for i in range(xcand_n.shape[0]):
        s_i = float(std[i])
        if s_i > 1e-9:
            imp = (y_best - float(mu[i])) if minimize else (float(mu[i]) - y_best)
            z = imp / s_i
            ei[i] = max(0.0, imp * _norm_cdf(z) + s_i * _norm_pdf(z))

    best_idx = int(np.argmax(ei)) if float(np.max(ei)) > 0 else (int(np.argmin(mu)) if minimize else int(np.argmax(mu)))
    return {
        "tool": "tool_18_co_kriging_gp",
        **_UNVERIFIED_TAG,
        "co_kriging_rho": round(rho, 4) if x_coarse is not None else None,
        "best_candidate_idx": best_idx,
        "best_candidate": [round(float(v), 6) for v in xcand[best_idx]],
        "predicted_mean": [round(float(v), 6) for v in mu],
        "predicted_std": [round(float(v), 6) for v in std],
        "expected_improvement": [round(float(v), 6) for v in ei],
    }


# ---------------------------------------------------------------------------
# L4 Realizability Gate & Section 9.1-9.3 Constraint Graph / Pre-Solve Physics Gate
# ---------------------------------------------------------------------------
def l4_realizability_gate(
    params: dict[str, float],
    *,
    var_meta: dict[str, dict[str, Any]] | None = None,
    grid_mm: float | None = 0.1,
    min_trace_mm: float = 0.15,
    min_gap_mm: float = 0.15,
    lumped_elements: list[dict[str, Any]] | None = None,
    f0_ghz: float = 3.5,
    tau_g_ps: float = 0.0,
    q_eff: float = 45.0,
    tol_pct: float = 0.03,
    mc_samples: int = 400,
    seed: int = 42,
    phase_margin_deg: float | None = None,
    bode_fano_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """L4 & T2.5 Realizability Gate: DFM bounds, manufacturing grid, finite-Q loss, Bode-Fano limit, MC yield."""
    dfm_violations: list[str] = []
    grid_violations: list[str] = []
    active_grid = float(grid_mm) if (grid_mm is not None and float(grid_mm) > 0) else 0.1
    for k, val in params.items():
        f_val = float(val)
        if not math.isfinite(f_val):
            dfm_violations.append(f"{k}:non_finite_value")
            continue
        k_low = k.lower()
        is_width_or_gap = (
            bool(re.search(r"(?:^|_)(?:w\d*|w50|trace|gap|slot)(?:_|$)", k_low))
            and not any(tok in k_low for tok in ("ohm", "ghz", "len", "freq", "angle", "deg"))
        ) or k_low.startswith(("w_", "w50", "trace", "gap", "s_")) and "ohm" not in k_low
        if is_width_or_gap and f_val < (min_gap_mm if ("gap" in k_low or "slot" in k_low) else min_trace_mm):
            dfm_violations.append(f"{k}={val} < min_feature")
        if var_meta and k in var_meta:
            lo, hi = var_meta[k].get("bounds", (None, None))
            if lo is not None and f_val < float(lo):
                dfm_violations.append(f"{k}={val} < lower_bound={lo}")
            if hi is not None and f_val > float(hi):
                dfm_violations.append(f"{k}={val} > upper_bound={hi}")
            unit = str(var_meta[k].get("unit", "mm")).lower()
        else:
            is_non_mm = any(tok in k_low for tok in ("ohm", "ghz", "deg", "angle", "pf", "nh", "db", "count", "ratio", "_er", "eps"))
            unit = "non_mm" if is_non_mm else "mm"
        if unit == "mm":
            steps = f_val / active_grid
            if abs(steps - round(steps)) > 1e-6:
                grid_violations.append(f"{k}={val} off {active_grid}mm grid")

    bode_advisory = bool((bode_fano_info or {}).get("advisory_only", False))
    bode_ok = True if bode_advisory else (not bool((bode_fano_info or {}).get("near_physical_limit", False)))

    # Incorporate element-level Q & dimensionless parasitic reactance ratio omega0 * C_p * Z0
    if lumped_elements:
        qs = [float(el.get("q_factor", q_eff)) for el in lumped_elements if isinstance(el, dict)]
        eff_q = max(min(qs) if qs else float(q_eff), 1.0)
        parasitic_ratio = sum(
            2.0 * math.pi * float(f0_ghz) * (max(float(el.get("parasitic_pf", 0.0)), 0.0) * 1e-3) * 50.0
            for el in lumped_elements
            if isinstance(el, dict)
        )
    else:
        eff_q = max(float(q_eff), 1.0)
        parasitic_ratio = 0.0
    finite_q_il_db = 8.686 * math.pi * float(f0_ghz) * (float(tau_g_ps) / 1000.0) / eff_q
    mc_pass_rate = 1.0
    lumped_warnings: list[str] = []
    if lumped_elements:
        rng = np.random.default_rng(int(seed))
        tau_comp_ns = float(tau_g_ps) / 1000.0 if tau_g_ps > 0 else 0.0714
        omega0 = 2.0 * math.pi * float(f0_ghz)
        margin_deg = float(phase_margin_deg) if phase_margin_deg is not None else 3.0
        n_el = len(lumped_elements)
        # Weight each element by its individual tol_pct and normalized magnitude + dimensionless parasitic susceptance ratio
        vals = [max(abs(float(el.get("value", 1.0))), 1e-6) if isinstance(el, dict) else 1.0 for el in lumped_elements]
        val_mean = sum(vals) / max(len(vals), 1)
        weights = np.array([math.sqrt(v / max(val_mean, 1e-6)) for v in vals], dtype=float)
        weights = weights / max(float(np.linalg.norm(weights)), 1e-9)
        tols = np.array(
            [abs(float(el.get("tol_pct", tol_pct))) if isinstance(el, dict) else abs(float(tol_pct)) for el in lumped_elements],
            dtype=float,
        )
        draws = rng.uniform(-tols, tols, size=(max(1, int(mc_samples)), n_el))
        sens_deg = math.degrees(omega0 * tau_comp_ns) * (1.0 + min(parasitic_ratio, 5.0)) * weights
        phase_err_deg = np.abs(np.sum(draws * sens_deg[None, :], axis=1))
        mc_pass_rate = float(np.mean(phase_err_deg <= margin_deg))
        if finite_q_il_db > 1.0:
            lumped_warnings.append(f"finite_Q={eff_q:.1f} adds ~{finite_q_il_db:.2f} dB IL")
        if mc_pass_rate < 0.8:
            lumped_warnings.append(f"MC tolerance yield {mc_pass_rate:.1%} < 80% under +-{tol_pct:.1%}")

    if dfm_violations or grid_violations:
        classification = "REALIZABILITY_FAIL"
    elif (not bode_ok) or (lumped_elements and mc_pass_rate < 0.8):
        classification = "theoretical_upper_bound"
    else:
        classification = "REALIZABLE_PASS"

    return {
        "tool": "l4_realizability_gate",
        **_UNVERIFIED_TAG,
        "classification": classification,
        "dfm_passed": len(dfm_violations) == 0,
        "grid_mm": active_grid,
        "grid_passed": len(grid_violations) == 0,
        "realizable": classification == "REALIZABLE_PASS",
        "dfm_violations": dfm_violations,
        "grid_violations": grid_violations,
        "bode_fano_ok": bode_ok,
        "finite_q_il_db": round(float(finite_q_il_db), 3),
        "mc_pass_rate": round(float(mc_pass_rate), 4),
        "warnings": lumped_warnings,
    }


def validate_constraint_graph_invariants(
    nodes: dict[str, tuple[float, float, float, float]],
    conn_edges: list[tuple[Any, ...]],
    substrate_bbox: tuple[float, float, float, float],
    *,
    min_spacing_mm: float = 0.15,
    margin_mm: float = 0.0,
    expected_components: int = 1,
    area_tol: float = 1e-9,
) -> dict[str, Any]:
    """Section 9.1: Check 3 Shapely geometric invariants (face-contact connectivity, containment, non-short spacing)."""
    x0, y0, x1, y1 = float(substrate_bbox[0]), float(substrate_bbox[1]), float(substrate_bbox[2]), float(substrate_bbox[3])
    sx0, sy0, sx1, sy1 = x0 + float(margin_mm), y0 + float(margin_mm), x1 - float(margin_mm), y1 - float(margin_mm)
    if sx0 >= sx1 or sy0 >= sy1:
        return {
            "tool": "constraint_graph_invariants",
            "passed": False,
            "connectivity_failures": [],
            "containment_failures": ["inverted_substrate_bbox_margin"],
            "spacing_failures": [],
        }

    polys = {name: box(float(nx0), float(ny0), float(nx1), float(ny1)) for name, (nx0, ny0, nx1, ny1) in nodes.items()}
    sub = box(sx0, sy0, sx1, sy1)
    conn_set: set[tuple[str, str]] = set()
    parsed_edges: list[tuple[str, str, str]] = []
    for edge in conn_edges:
        if len(edge) < 2 or len(edge) > 3:
            raise ValueError(f"Invalid conn_edge format: {edge}")
        su, sv = str(edge[0]), str(edge[1])
        rel = str(edge[2]).strip().lower() if len(edge) == 3 else "face_contact"
        if rel not in ("face_contact", "edge_contact"):
            raise ValueError(f"Unsupported connection relation type {rel!r} on edge {su}-{sv}")
        conn_set.add(tuple(sorted((su, sv))))
        parsed_edges.append((su, sv, rel))

    inv1_failures: list[str] = []
    connected_nodes: set[str] = set()
    adj: dict[str, set[str]] = {name: set() for name in polys}
    for su, sv, rel in parsed_edges:
        connected_nodes.update((su, sv))
        if su not in polys or sv not in polys:
            inv1_failures.append(f"missing_node:{su}-{sv}")
            continue
        inter = polys[su].intersection(polys[sv])
        if rel == "face_contact":
            if inter.area <= float(area_tol):
                if inter.length > 1e-9:
                    inv1_failures.append(f"edge_only_contact:{su}-{sv}")
                else:
                    inv1_failures.append(f"disconnected:{su}-{sv}")
            else:
                adj[su].add(sv)
                adj[sv].add(su)
        else:
            if inter.area <= float(area_tol) and inter.length <= 1e-9:
                inv1_failures.append(f"disconnected:{su}-{sv}")
            else:
                adj[su].add(sv)
                adj[sv].add(su)
    if len(polys) > 1:
        for iso in sorted(set(polys) - connected_nodes):
            inv1_failures.append(f"isolated_node:{iso}")
        # Check global connected components via BFS
        visited: set[str] = set()
        components = 0
        for root in sorted(polys):
            if root in visited:
                continue
            components += 1
            stack = [root]
            visited.add(root)
            while stack:
                cur = stack.pop()
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
        if components != max(1, int(expected_components)):
            inv1_failures.append(f"disconnected_components:{components}!=expected:{int(expected_components)}")

    inv2_failures = [name for name, poly in polys.items() if not sub.covers(poly)]

    inv3_failures: list[str] = []
    names = sorted(polys)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            u, v = names[i], names[j]
            if tuple(sorted((u, v))) in conn_set:
                continue
            inter = polys[u].intersection(polys[v])
            dist = float(polys[u].distance(polys[v]))
            if inter.area > 1e-12 or dist < float(min_spacing_mm) - 1e-9:
                inv3_failures.append(f"spacing_violation:{u}-{v}={dist:.4f}<{min_spacing_mm}")

    passed = not (inv1_failures or inv2_failures or inv3_failures)
    return {
        "tool": "constraint_graph_invariants",
        "passed": passed,
        "connectivity_failures": inv1_failures,
        "containment_failures": inv2_failures,
        "spacing_failures": inv3_failures,
    }


def presolve_physics_gate(
    *,
    eps_r: float,
    h_mm: float,
    z0_ohm: float = 50.0,
    actual_w_mm: float | None = None,
    f_min_ghz: float | None = None,
    f_max_ghz: float | None = None,
    wave_port_w_mm: float | None = None,
    airbox_dist_mm: float | None = None,
    via_pitch_mm: float | None = None,
) -> dict[str, Any]:
    """Section 9.2: Check Hammerstad-Jensen W_theory, port cutoff, lambda_0/4 airbox, lambda_g/10 via pitch."""
    # Hammerstad-Jensen microstrip synthesis W/h
    a_coef = (float(z0_ohm) / 60.0) * math.sqrt((float(eps_r) + 1.0) / 2.0) + (
        (float(eps_r) - 1.0) / (float(eps_r) + 1.0)
    ) * (0.23 + 0.11 / float(eps_r))
    b_coef = 377.0 * math.pi / (2.0 * float(z0_ohm) * math.sqrt(float(eps_r)))
    w_over_h_narrow = (8.0 * math.exp(a_coef)) / max(math.exp(2.0 * a_coef) - 2.0, 1e-9)
    if w_over_h_narrow <= 2.0:
        w_over_h = w_over_h_narrow
    else:
        w_over_h = (2.0 / math.pi) * (
            b_coef - 1.0 - math.log(max(2.0 * b_coef - 1.0, 1e-9))
            + ((float(eps_r) - 1.0) / (2.0 * float(eps_r))) * (math.log(max(b_coef - 1.0, 1e-9)) + 0.39 - 0.61 / float(eps_r))
        )
    w_theory_mm = w_over_h * float(h_mm)
    eps_eff = 0.5 * (float(eps_r) + 1.0) + 0.5 * (float(eps_r) - 1.0) / math.sqrt(1.0 + 12.0 / max(w_over_h, 1e-6))

    checks: dict[str, Any] = {
        "w_theory_mm": round(w_theory_mm, 4),
        "eps_eff": round(eps_eff, 4),
    }
    failures: list[str] = []

    if actual_w_mm is not None:
        rel_err = abs(float(actual_w_mm) - w_theory_mm) / max(w_theory_mm, 1e-9)
        checks["line_width_rel_err"] = round(rel_err, 4)
        if rel_err > 0.15:
            failures.append(f"microstrip_width_mismatch:{rel_err:.1%}>15%")

    if wave_port_w_mm is not None and f_max_ghz is not None:
        fc_ghz = _C0_MM_PER_GHZ / (2.0 * math.sqrt(max(eps_eff, 1.0)) * max(float(wave_port_w_mm), 1e-6))
        checks["port_cutoff_ghz"] = round(fc_ghz, 3)
        if float(f_max_ghz) >= fc_ghz:
            failures.append(f"wave_port_higher_order_mode:f_max={f_max_ghz}>=fc={fc_ghz:.2f}")

    if airbox_dist_mm is not None and f_min_ghz is not None:
        min_box_mm = _C0_MM_PER_GHZ / (4.0 * max(float(f_min_ghz), 1e-6))
        checks["min_airbox_quarter_wave_mm"] = round(min_box_mm, 3)
        if float(airbox_dist_mm) < min_box_mm:
            failures.append(f"airbox_too_close:{airbox_dist_mm}<{min_box_mm:.2f}")

    if via_pitch_mm is not None and f_max_ghz is not None:
        max_pitch_mm = _C0_MM_PER_GHZ / (10.0 * max(float(f_max_ghz), 1e-6) * math.sqrt(max(eps_eff, 1.0)))
        checks["max_via_pitch_mm"] = round(max_pitch_mm, 3)
        if float(via_pitch_mm) > max_pitch_mm:
            failures.append(f"via_pitch_too_sparse:{via_pitch_mm}>{max_pitch_mm:.2f}")

    return {"tool": "presolve_physics_gate", "passed": len(failures) == 0, "checks": checks, "failures": failures}


def run_dual_loop_preflight(
    *,
    graph_inputs: dict[str, Any] | None = None,
    presolve_inputs: dict[str, Any] | None = None,
    realizability_inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Section 9.3: Inner-loop modeling self-check gate guarding entry into HFSS outer loop (fail-closed if any gate missing)."""
    has_real = bool(
        realizability_inputs
        and (realizability_inputs.get("params") or realizability_inputs.get("lumped_elements"))
    )
    if not graph_inputs and not presolve_inputs and not has_real:
        return {
            "tool": "dual_loop_preflight",
            "allow_hfss_outer_loop": False,
            "reason": "no_geometry_or_em_inputs_provided",
            "constraint_graph": {"passed": False, "reason": "missing_inputs"},
            "presolve_physics": {"passed": False, "reason": "missing_inputs"},
            "l4_realizability": {"realizable": False, "dfm_passed": False, "classification": "NOT_PROVIDED"},
        }
    res_graph = validate_constraint_graph_invariants(**graph_inputs) if graph_inputs else {"passed": False, "status": "NOT_PROVIDED", "reason": "missing_constraint_graph"}
    res_pre = presolve_physics_gate(**presolve_inputs) if presolve_inputs else {"passed": False, "status": "NOT_PROVIDED", "reason": "missing_presolve_inputs"}
    res_l4 = l4_realizability_gate(**realizability_inputs) if has_real else {"realizable": False, "dfm_passed": False, "grid_passed": False, "classification": "NOT_PROVIDED", "reason": "missing_realizability_inputs"}

    allow = bool(
        res_graph["passed"]
        and res_pre["passed"]
        and res_l4.get("dfm_passed", False)
        and res_l4.get("grid_passed", True)
    )
    return {
        "tool": "dual_loop_preflight",
        "allow_hfss_outer_loop": allow,
        "constraint_graph": res_graph,
        "presolve_physics": res_pre,
        "l4_realizability": res_l4,
    }


# ---------------------------------------------------------------------------
# Section 4.4: NAACL Reasoning Metrics (DCF / ZCPR / RPR / Budget Gain)
# ---------------------------------------------------------------------------
def compute_naacl_reasoning_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Section 4.4 NAACL faithfulness, zero-cost pruning, realizability, and budget-gain metrics."""
    n = len(records)
    if n == 0:
        return {"n": 0, "dcf": 0.0, "zcpr": 0.0, "rpr": 0.0, "budget_normalized_gain": 0.0}
    dcf = sum(float(r.get("supported_intermediate_rate", 0.0)) for r in records) / n
    zcpr = sum(float(r.get("zero_cost_pruned_rate", 0.0)) for r in records) / n
    rpr = sum(1.0 for r in records if r.get("realizable", False)) / n
    gains = [
        float(r.get("delta_pvs", 0.0)) / max(float(r.get("hfss_solves", 1.0)), 1.0)
        for r in records
    ]
    bng = sum(gains) / n
    return {
        "n": n,
        "dcf": round(dcf, 4),
        "zcpr": round(zcpr, 4),
        "rpr": round(rpr, 4),
        "budget_normalized_gain": round(bng, 5),
    }


# ---------------------------------------------------------------------------
# M4 Deterministic Routing State Machine + Warm-Start / Jacobian Trial Advisor
# ---------------------------------------------------------------------------
def _symptom_hypothesis_adjustments(
    hypotheses: list[dict[str, Any]],
    m1_report: dict[str, Any] | None,
    physics_reduction: dict[str, Any] | None,
) -> tuple[dict[str, int], set[str]]:
    """Rank and filter hypotheses using measured EM symptoms so M2 aligns with tightest physics."""
    m1 = m1_report or {}
    sc = m1.get("spec_compliance") or {}
    tightest = (m1.get("engineering_diagnostics") or {}).get("tightest_metric") or {}
    t_name = str(tightest.get("metric") or "").lower()
    raw_margin = tightest.get("margin")
    t_margin = float(raw_margin) if isinstance(raw_margin, (int, float)) and not isinstance(raw_margin, bool) else 0.0
    scale_ok = bool((physics_reduction or {}).get("scale_hint_applicable", True))
    scale_hint = float((physics_reduction or {}).get("warm_start_length_scale_hint") or 1.0) if scale_ok else 1.0
    mba = (physics_reduction or {}).get("matched_band_analysis") or {}
    hyp_ids = {str(h.get("hypothesis_id") or "") for h in hypotheses}
    failing_low = " ".join(str(x).lower() for x in (sc.get("failing_metrics") or []))

    bonuses: dict[str, int] = {}
    blocked: set[str] = set()

    # SIW coupler: upper-edge cutoff collapse (truncated_low & severe RL failure) targets aperture/width before taper.
    if (
        "H_ap_split" in hyp_ids
        and bool(mba.get("truncated_low"))
        and mba.get("unmatched_edge") == "high_band_edge"
        and t_margin < -5.0
    ):
        bonuses["H_ap_split"] = 45
    elif any(tok in t_name for tok in ("rl", "s11", "iso")):
        bonuses["H_taper_iso"] = 40
    elif any(tok in t_name for tok in ("balance", "phase", "split")):
        bonuses["H_ap_split"] = 30

    # SIW BPF: never spend scarce solves trimming port tapers while cavity passband/dip/stopband is >3 dB off.
    if t_margin < -3.0 or abs(scale_hint - 1.0) >= 0.02 or any(tok in t_name for tok in ("s21", "dip", "peak", "stop")):
        blocked.add("H_taper_trans")
        bonuses["H_taper_trans"] = -60
        if abs(scale_hint - 1.0) >= 0.015 or "s21" in t_name or "peak" in t_name or "stop" in failing_low:
            bonuses["H_cav_res"] = bonuses.get("H_cav_res", 0) + 25
        if "dip" in t_name or "s11" in t_name:
            bonuses["H_iris_coup"] = bonuses.get("H_iris_coup", 0) + 15

    return bonuses, blocked


def _propose_trial_overrides(
    physics_reduction: dict[str, Any] | None,
    hypotheses: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    machine_comps: list[dict[str, Any]],
    *,
    target_hypothesis_id: str | None = None,
    var_meta: dict[str, dict[str, Any]] | None = None,
    current_params: dict[str, float] | None = None,
    grid_mm: float = 0.1,
    baseline_pvs: float | None = None,
    m1_report: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not current_params:
        return None
    meta = var_meta or {}
    untested_hyps = {
        v["hypothesis_id"]
        for v in verifications
        if v.get("classification") in ("not_tested", "indeterminate")
    }
    target_hyp = (
        next((h for h in hypotheses if h.get("hypothesis_id") == target_hypothesis_id), None)
        if target_hypothesis_id
        else None
    )
    if target_hyp is None:
        target_hyp = next((h for h in hypotheses if h.get("hypothesis_id") in untested_hyps), hypotheses[0] if hypotheses else None)
    if target_hyp is None:
        return None

    scale_ok = bool((physics_reduction or {}).get("scale_hint_applicable", True))
    scale_hint = float((physics_reduction or {}).get("warm_start_length_scale_hint", 1.0)) if scale_ok else 1.0
    imp_tag = str(((physics_reduction or {}).get("impedance_and_notch") or {}).get("impedance_worst", {}).get("tag", "matched"))

    # If we already have a verified single-variable trial where PVS improved, extrapolate along that single parameter
    valid_comps = [
        c
        for c in (machine_comps or [])
        if c.get("is_single_variable") is True
        and c.get("provenance_verified") is True
        and float(c.get("delta_pvs") or 0.0) > 0.02
        and c.get("changed_parameters")
    ]
    if valid_comps:
        best_comp = max(valid_comps, key=lambda c: float(c.get("delta_pvs") or -999.0))
        pname, pinfo = next(iter(best_comp["changed_parameters"].items()))
        anchor_v = float(pinfo["trial"]) if pinfo.get("trial") is not None else float(current_params.get(pname, 0.0))
        step = float(pinfo.get("delta") or grid_mm)
        trial_v = _snap_grid(anchor_v + step, grid_mm)
        if pname in meta and "bounds" in meta[pname]:
            lo, hi = meta[pname]["bounds"]
            trial_v = min(float(hi), max(float(lo), trial_v))
        if abs(trial_v - anchor_v) > 1e-9:
            return {
                **_UNVERIFIED_TAG,
                "strategy": "empirical_improving_extrapolation",
                "parameter_overrides": {pname: trial_v},
            }

    # Frequency-ratio physics warm start on electrical length / resonator parameters
    candidate_params = list(target_hyp.get("suspected_parameters") or [])
    if not candidate_params:
        return None
    chosen = candidate_params[0]
    if imp_tag == "real_impedance_ratio_mismatch":
        for p in candidate_params:
            if p.startswith(("w_", "iris_", "gap_")):
                chosen = p
                break
    elif abs(scale_hint - 1.0) >= 0.015:
        for p in candidate_params:
            if "taper" not in p and any(tok in p for tok in ("len", "arm", "sec", "radius", "stub")):
                chosen = p
                break

    if chosen not in current_params:
        return None
    cur_v = float(current_params[chosen])
    chosen_meta = meta.get(chosen) if isinstance(meta.get(chosen), dict) else {}
    chosen_unit = str(chosen_meta.get("unit", "mm")).lower()
    default_step = 5.0 if chosen_unit == "ohm" else float(grid_mm)
    step_grid = float(chosen_meta.get("grid_mm", default_step))
    step_dir = 1.0 if (chosen == "taper_len_mm" or scale_hint >= 1.0) else -1.0
    if (
        "taper" not in chosen
        and abs(scale_hint - 1.0) < 0.015
        and any(tok in chosen for tok in ("len", "arm", "sec", "radius", "stub"))
        and m1_report is not None
    ):
        tightest = (m1_report.get("engineering_diagnostics") or {}).get("tightest_metric") or {}
        worst_f = (
            tightest.get("worst_frequency_ghz")
            if tightest.get("worst_frequency_ghz") is not None
            else tightest.get("freq_ghz")
        )
        target_c = (physics_reduction or {}).get("target_center_ghz")
        if (
            isinstance(worst_f, (int, float))
            and not isinstance(worst_f, bool)
            and isinstance(target_c, (int, float))
            and not isinstance(target_c, bool)
        ):
            if float(worst_f) > float(target_c) + 0.05:
                step_dir = -1.0
            elif float(worst_f) < float(target_c) - 0.05:
                step_dir = 1.0

    if chosen_unit == "ohm":
        if baseline_pvs is None or float(baseline_pvs) < 0.70:
            exp_step = max(step_grid, round((0.30 * abs(cur_v)) / step_grid) * step_grid)
        else:
            exp_step = step_grid
    elif baseline_pvs is None:
        exp_step = step_grid
    else:
        pvs_f = float(baseline_pvs)
        if pvs_f < 0.35:
            mult, cap_frac = 3, 0.12
        elif pvs_f < 0.70:
            mult, cap_frac = 2, 0.08
        else:
            mult, cap_frac = 1, 1.0
        if mult == 1:
            exp_step = step_grid
        else:
            capped = min(mult * step_grid, max(step_grid, cap_frac * abs(cur_v)))
            exp_step = max(step_grid, _snap_grid(capped, step_grid))

    if "taper" not in chosen and abs(scale_hint - 1.0) >= 0.015 and any(tok in chosen for tok in ("len", "arm", "sec", "radius", "stub")):
        raw_v = cur_v * scale_hint
    else:
        raw_v = cur_v + step_dir * exp_step
    new_v = round(raw_v, 4) if chosen_unit == "ohm" else _snap_grid(raw_v, step_grid)
    if abs(new_v - cur_v) < 1e-9:
        fallback_raw = cur_v + step_dir * exp_step
        new_v = round(fallback_raw, 4) if chosen_unit == "ohm" else _snap_grid(fallback_raw, step_grid)
    if chosen in meta and "bounds" in meta[chosen]:
        lo, hi = meta[chosen]["bounds"]
        new_v = min(float(hi), max(float(lo), new_v))
        if abs(new_v - cur_v) < 1e-9:
            alt_raw = cur_v - step_grid
            alt_v = round(alt_raw, 4) if chosen_unit == "ohm" else _snap_grid(alt_raw, step_grid)
            if float(lo) <= alt_v <= float(hi):
                new_v = alt_v

    return {
        **_UNVERIFIED_TAG,
        "strategy": "physics_warm_start_frequency_or_impedance" if abs(scale_hint - 1.0) >= 0.015 else "single_variable_eig_step",
        "parameter_overrides": {chosen: new_v},
    }


def m4_route_decision(
    *,
    m1_report: dict[str, Any],
    physics_reduction: dict[str, Any] | None,
    hypotheses: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    machine_comps: list[dict[str, Any]],
    solve_budget: int,
    solves_used: int,
    var_meta: dict[str, dict[str, Any]] | None = None,
    current_params: dict[str, float] | None = None,
    grid_mm: float = 0.1,
    expected_signs: dict[str, str] | None = None,
    zero_cost_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Section 6.1: Deterministic M4 global budget & EIG routing state machine."""
    mv_status = (m1_report.get("model_validity") or {}).get("status", "UNKNOWN")
    pc_status = (m1_report.get("physical_consistency") or {}).get("status", "UNKNOWN")
    sc = m1_report.get("spec_compliance") or {}
    solves_remaining = max(0, int(solve_budget) - int(solves_used))
    kk_val = ((physics_reduction or {}).get("kramers_kronig") or {}).get("causality_ok")
    kk_ok = kk_val is not False

    if mv_status == "UNKNOWN":
        return {
            "decision_token": "BLOCK_L0_INVALID",
            "selected_tool": "rf_m4_submit_audit_3d",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "rationale": "L0 model validity is UNKNOWN; run zero-solve 3D audit before attributing faults.",
            "next_recommended_trial": None,
        }
    if mv_status == "FAIL" or pc_status in ("FAIL", "UNKNOWN"):
        return {
            "decision_token": "BLOCK_L0_INVALID",
            "selected_tool": "rf_m1_validity_gate",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": f"L0 model validity ({mv_status}) or physical consistency ({pc_status}) did not PASS; repair or re-check before tuning.",
            "next_recommended_trial": None,
        }
    if mv_status == "PASS" and pc_status == "PASS" and sc.get("status") == "PASS":
        return {
            "decision_token": "STOP_PASS",
            "selected_tool": "none",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": "All M1 validity, physical consistency, and specification constraints PASS.",
            "next_recommended_trial": None,
        }

    mono = check_monotonicity_conflict(machine_comps, expected_signs=expected_signs)
    if mono["premise_collapse"]:
        return {
            "decision_token": "PREMISE_COLLAPSE",
            "selected_tool": "rf_m1_physics_reduce",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": mono["reason"],
            "monotonicity_conflicts": mono["conflicts"],
            "next_recommended_trial": None,
        }

    bf_block = (physics_reduction or {}).get("bode_fano") or {}
    bode_near = bool(bf_block.get("near_physical_limit", False))
    bode_confirmed = (
        (not bf_block.get("advisory_only", True))
        and int(solves_used) >= 2
        and all(float(c.get("delta_pvs") or 0.0) <= 0.02 for c in machine_comps)
    )
    if bode_near and len(machine_comps) >= 1 and bode_confirmed:
        return {
            "decision_token": "TOPOLOGY_UPGRADE",
            **_UNVERIFIED_TAG,
            "advisory_only": True,
            "selected_tool": "rf_m4_realizability_gate",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": "Measured response lies within 1.5 dB of non-advisory Bode-Fano limit with no further gain; consider topology upgrade.",
            "next_recommended_trial": None,
        }

    # Build EIG candidate pool (include zero-cost observables first if provided)
    bonuses, blocked_hyps = _symptom_hypothesis_adjustments(hypotheses, m1_report, physics_reduction)
    actions = list(zero_cost_actions or [])
    trial_actions: list[dict[str, Any]] = []
    for h in hypotheses:
        hid = str(h.get("hypothesis_id") or "")
        if hid in blocked_hyps:
            continue
        if any(v.get("hypothesis_id") == hid and v.get("classification") == "not_tested" for v in verifications):
            trial_actions.append(
                {
                    "action_id": f"trial:{(h.get('suspected_parameters') or ['param'])[0]}",
                    "action_type": "controlled_hfss_trial",
                    "cost": 1.0,
                    "target_hypothesis_id": hid,
                    "payload": {"target_hypothesis_id": hid},
                }
            )
    if trial_actions:
        top_bonus = max(bonuses.get(str(a["target_hypothesis_id"]), 0) for a in trial_actions)
        if top_bonus > 0:
            trial_actions = [a for a in trial_actions if bonuses.get(str(a["target_hypothesis_id"]), 0) == top_bonus]
        actions.extend(trial_actions)
    eig_res = cost_normalized_eig_select(hypotheses, actions)
    sel = eig_res.get("selected")

    if sel and sel["cost"] == 0.0 and sel["eig_bits"] > 0.0:
        return {
            "decision_token": "ZERO_COST_FALSIFY",
            "selected_tool": "rf_m1_physics_reduce",
            "eig_score": sel["eig_bits"],
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": f"Zero-cost cached discriminator ({sel['action_id']}) strictly dominates new HFSS solve under EIG/(cost+eps).",
            "next_recommended_trial": None,
        }

    if solves_remaining <= 0:
        return {
            "decision_token": "STOP_BUDGET_EXHAUSTED",
            "selected_tool": "none",
            "eig_score": 0.0,
            "estimated_hfss_cost": 0,
            "causality_warning": not kk_ok,
            "rationale": f"Solve budget exhausted ({solves_used}/{solve_budget}); remaining competing hypotheses are unresolved.",
            "next_recommended_trial": None,
        }

    sel_hyp_id = (sel.get("payload") or {}).get("target_hypothesis_id") if sel and isinstance(sel.get("payload"), dict) else None
    if sel_hyp_id is None and hypotheses:
        non_blocked = [h for h in hypotheses if str(h.get("hypothesis_id") or "") not in blocked_hyps]
        pool = non_blocked or list(hypotheses)
        best_h = max(
            enumerate(pool),
            key=lambda pair: (bonuses.get(str(pair[1].get("hypothesis_id") or ""), 0), -pair[0]),
        )[1]
        sel_hyp_id = str(best_h.get("hypothesis_id") or "")
    rec = _propose_trial_overrides(
        physics_reduction,
        hypotheses,
        verifications,
        machine_comps,
        target_hypothesis_id=sel_hyp_id,
        var_meta=var_meta,
        current_params=current_params,
        grid_mm=grid_mm,
        baseline_pvs=sc.get("pvs"),
        m1_report=m1_report,
    )
    imp_tag = str(((physics_reduction or {}).get("impedance_and_notch") or {}).get("impedance_worst", {}).get("tag", "matched"))
    failing = list(sc.get("failing_metrics") or [])
    can_coopt = len(failing) == 1 and "s11" in failing[0].lower() and imp_tag != "matched"
    return {
        "decision_token": "ALLOW_M3_COOPT" if can_coopt else "RUN_CONTROLLED_TRIAL",
        **_UNVERIFIED_TAG,
        "advisory_only": True,
        "selected_tool": "rf_m3_coopt_propose" if can_coopt else "rf_m4_submit_trial",
        "eig_score": sel["eig_bits"] if sel else 0.0,
        "estimated_hfss_cost": 1,
        "causality_warning": not kk_ok,
        "rationale": "Physical validity passed; execute highest-EIG controlled perturbation or fast co-optimization check.",
        "next_recommended_trial": rec,
    }


def build_stagnation_field_linkage(
    baseline_archive_dir: str | Path | None,
    current_archive_dir: str | Path | None,
    *,
    device_id: str | None = None,
    physics_reduction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve AGENTS.md §6 surface-current / field diagnosis actions when 2 rounds stagnate."""
    def _inspect_dir(raw_path: str | Path | None) -> dict[str, Any]:
        if raw_path is None or not str(raw_path).strip():
            return {"exists": False}
        p = Path(str(raw_path))
        if not p.is_dir():
            return {"exists": False, "path": str(raw_path)}
        has_samples = (p / "field_samples.json").is_file()
        aedt_files = sorted(p.glob("*.aedt"))
        results_dirs = [c for c in p.iterdir() if c.is_dir() and c.name.endswith(".aedtresults")]
        spec: dict[str, Any] = {}
        preflight: dict[str, Any] = {}
        for name, target in (("spec.json", spec), ("preflight.json", preflight)):
            fp = p / name
            if fp.is_file():
                try:
                    loaded = json.loads(fp.read_text(encoding="utf-8-sig"))
                    if isinstance(loaded, dict):
                        target.update(loaded)
                except Exception:
                    pass
        return {
            "exists": True,
            "path": str(p),
            "has_samples": has_samples,
            "has_saved_fields": bool(aedt_files and results_dirs),
            "spec": spec,
            "preflight": preflight,
        }

    base_info = _inspect_dir(baseline_archive_dir)
    curr_info = _inspect_dir(current_archive_dir)

    if base_info.get("has_samples") and curr_info.get("has_samples"):
        return {
            "rule": "AGENTS.md §6",
            "field_status": "READY_TO_COMPARE",
            "recommended_field_tool": "rf_field_compare",
            "cost_solves": 0,
            "compare_args": {
                "archive_dir": base_info["path"],
                "compare_dir": curr_info["path"],
                "limit": 8,
            },
            "action": "Compare baseline vs current Jsurf surface currents on identical coordinates (0 HFSS solves).",
        }

    export_candidates = [
        info for info in (base_info, curr_info)
        if info.get("exists") and info.get("has_saved_fields") and not info.get("has_samples")
    ]
    if export_candidates:
        from .field_job import auto_generate_probe_points

        fallback_freq = float((physics_reduction or {}).get("target_center_ghz") or 3.5)
        export_requests: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for info in export_candidates:
            p_str = str(info["path"])
            if p_str in seen_paths:
                continue
            seen_paths.add(p_str)
            spec = info.get("spec") or {}
            preflight = info.get("preflight") or {}
            freq_val = ((spec.get("meta") or {}).get("center_ghz")) or ((spec.get("freq_cfg") or [None])[0]) or fallback_freq
            ports = preflight.get("ports") if isinstance(preflight.get("ports"), dict) else {}
            first_port = next(iter(ports.keys()), "P1")
            pts = auto_generate_probe_points(p_str, max_points=16)
            req: dict[str, Any] = {
                "archive_dir": p_str,
                "quantity": "Jsurf",
                "solution": "Setup1 : LastAdaptive",
                "frequency_ghz": round(float(freq_val), 4),
                "excitation_hint": first_port,
                "component": "x",
                "probe_point_count": len(pts),
                "sample_points_preview": pts[:4],
                "cost_solves": 0,
            }
            export_requests.append(req)
        return {
            "rule": "AGENTS.md §6",
            "field_status": "NEEDS_EXPORT_WITH_SAVED_FIELDS",
            "recommended_field_tool": "rf_field_export",
            "followup_tool": "rf_field_compare",
            "cost_solves": 0,
            "export_requests": export_requests,
            "action": "Export zero-solve Jsurf field samples on identical coordinates from archived .aedtresults, then call rf_field_compare.",
        }

    return {
        "rule": "AGENTS.md §6",
        "field_status": "SAVED_FIELDS_UNAVAILABLE",
        "recommended_field_tool": "rf_m1_physics_reduce",
        "cost_solves": 0,
        "required_export_spec": {
            "quantity": "Jsurf",
            "solution": "Setup1 : LastAdaptive",
            "component": "x",
            "termination": "matched",
            "normalization": "1W incident, 0deg",
        },
        "action": (
            f"Saved .aedtresults fields are unavailable for {device_id or 'current archives'}; "
            "run physical M1/Smith/TDR diagnosis first and preserve fields on the next comparable HFSS run."
        ),
    }


def build_rf_task_plan_loop(
    *,
    m1_result: dict[str, Any],
    physics_reduction: dict[str, Any] | None,
    m2_diagnosis: dict[str, Any],
    var_meta: dict[str, dict[str, Any]] | None = None,
    grid_mm: float | None = None,
    solve_budget: int = 3,
    solves_used: int = 0,
    objective: str | None = None,
    physics_status: str = "OK",
) -> dict[str, Any]:
    """Build deterministic task decomposition, budgeted execution plan, and closed-loop state."""
    mv_status = str((m1_result.get("model_validity") or {}).get("status", "UNKNOWN"))
    pc_status = str((m1_result.get("physical_consistency") or {}).get("status", "UNKNOWN"))
    sc = m1_result.get("spec_compliance") or {}
    sc_status = str(sc.get("status", "UNKNOWN"))
    failing = [str(x) for x in (sc.get("failing_metrics") or [])]
    budget = max(0, int(solve_budget))
    used = max(0, int(solves_used))
    remaining = max(0, budget - used)
    active_grid = float(grid_mm) if (grid_mm is not None and float(grid_mm) > 0) else 0.1

    if mv_status != "PASS" or pc_status != "PASS":
        overall_status = "BLOCKED_VALIDITY"
    elif sc_status == "PASS":
        overall_status = "VALID_PASS"
    elif sc_status == "UNKNOWN":
        overall_status = "VALID_SPEC_UNKNOWN"
    else:
        overall_status = "VALID_FAIL"

    phys = physics_reduction or {}
    lossiest_mode = str(((phys.get("dissipation_svd") or {}).get("lossiest_mode")) or "")
    scale_ok = bool(phys.get("scale_hint_applicable", True))
    scale_hint = float(phys.get("warm_start_length_scale_hint") or 1.0) if scale_ok else 1.0
    verif_by_id = {
        str(v.get("hypothesis_id")): str(v.get("classification", "not_tested"))
        for v in (m2_diagnosis.get("deterministic_verification") or [])
    }

    # Infer failing metric directions strictly from numeric worst_value vs threshold (P1-1)
    expected_metric_directions: dict[str, str] = {}
    for m_row in (sc.get("metrics") or []):
        mname = str(m_row.get("metric") or "")
        if not mname or m_row.get("passed") is not False:
            continue
        wv, th = m_row.get("worst_value"), m_row.get("threshold")
        if isinstance(wv, (int, float)) and isinstance(th, (int, float)):
            expected_metric_directions[mname] = "increase" if float(wv) < float(th) else ("decrease" if float(wv) > float(th) else "improve")
        else:
            expected_metric_directions[mname] = "improve"

    subtasks: list[dict[str, Any]] = []
    if overall_status == "BLOCKED_VALIDITY":
        blocker_tool = "rf_m4_submit_audit_3d" if mv_status == "UNKNOWN" else "rf_m1_validity_gate"
        subtasks.append(
            {
                "subtask_id": "ST0_VALIDITY_GATE",
                "priority": 0,
                "category": "model_and_physics_validity",
                "status": "blocked",
                "failing_metrics": failing,
                "control_variables": [],
                "grid_mm": active_grid,
                "recommended_tool": blocker_tool,
                "rationale": f"Resolve L0/L1 gate before tuning (model_validity={mv_status}, physical_consistency={pc_status}).",
            }
        )
    elif overall_status == "VALID_SPEC_UNKNOWN":
        subtasks.append(
            {
                "subtask_id": "ST0_SPEC_EVIDENCE",
                "priority": 0,
                "category": "spec_compliance_evidence",
                "status": "blocked",
                "failing_metrics": [],
                "control_variables": [],
                "grid_mm": active_grid,
                "recommended_tool": "rf_m1_validity_gate",
                "rationale": "Model and physics passed, but spec_compliance is UNKNOWN; collect missing observables before tuning.",
            }
        )

    hyp_list = [
        h for h in (m2_diagnosis.get("hypotheses") or [])
        if str(h.get("hypothesis_id")) != "H_model_validity"
    ]
    bonuses, _ = _symptom_hypothesis_adjustments(hyp_list, m1_result, physics_reduction)
    scored_hyps: list[tuple[int, dict[str, Any]]] = []
    for idx, h in enumerate(hyp_list):
        hid = str(h.get("hypothesis_id") or f"H_{idx + 1}")
        params_list = [str(p) for p in (h.get("suspected_parameters") or [])]
        mech = str(h.get("mechanism") or "electromagnetic_tuning")
        vstat = verif_by_id.get(hid, "not_tested")
        score = 100 - idx + bonuses.get(hid, 0)
        if vstat == "sensitive":
            score += 25
        elif vstat == "not_tested":
            score += 20
        elif vstat == "contradicted":
            score -= 50
        if lossiest_mode == "odd_anti_phase" and any(
            any(tok in p.lower() for tok in ("r1", "r2", "iso", "res")) for p in params_list
        ):
            score += 15
        if abs(scale_hint - 1.0) >= 0.015 and any(
            "taper" not in p.lower() and any(tok in p.lower() for tok in ("len", "sec", "cav", "arm", "stub"))
            for p in params_list
        ):
            score += 15
        scored_hyps.append((score, {"hid": hid, "params": params_list, "mech": mech, "h": h, "vstat": vstat}))

    scored_hyps.sort(key=lambda item: item[0], reverse=True)
    for rank, (_, item) in enumerate(scored_hyps, 1):
        vstat = item["vstat"]
        if overall_status == "VALID_PASS":
            st_status = "resolved_pass"
        elif vstat in ("matched", "contradicted"):
            st_status = "verified"
        else:
            st_status = "active"
        subtasks.append(
            {
                "subtask_id": f"ST{rank}_{item['hid']}",
                "priority": rank,
                "category": item["mech"],
                "verification_status": vstat,
                "status": st_status,
                "control_variables": item["params"],
                "rationale": f"Tune {item['params']} for {item['mech']}.",
            }
        )

    active_subtasks = [s for s in subtasks if s["status"] == "active"]
    actionable_subtasks = [s for s in active_subtasks if s.get("control_variables")]
    if len(active_subtasks) >= 2:
        has_odd_r = any(any("ohm" in str((var_meta or {}).get(p, {}).get("unit", "")).lower() or p.startswith("r") for p in s["control_variables"]) for s in active_subtasks)
        coupling_note = (
            "Hypothesis (unverified): even/odd-mode groups present (geometry vs resistors); orthogonality_verified=False until controlled trials verify."
            if has_odd_r
            else "Multiple coupled RF mechanisms (dispersion/stubs); orthogonality_verified=False; check cross-sensitivity before joint edits."
        )
    else:
        coupling_note = "Single dominant RF mechanism or no remaining active failure subtask."

    # Build comparable, valid, converged trajectory and step-to-step stagnation check (AGENTS.md §6, Codex II-2, P1-c)
    base_pvs = sc.get("pvs")
    base_pvs_f = float(base_pvs) if (isinstance(base_pvs, (int, float)) and not isinstance(base_pvs, bool) and math.isfinite(float(base_pvs))) else None
    trajectory: list[dict[str, Any]] = [
        {
            "label": "baseline",
            "pvs": base_pvs_f,
            "step_delta_pvs": 0.0,
            "delta_pvs_from_baseline": 0.0,
            "delta_pvs": 0.0,
            "archive_dir": m1_result.get("archive_dir"),
        }
    ]
    comparable_trials: list[dict[str, Any]] = []
    invalid_trials: list[dict[str, Any]] = []
    running_best_pvs = base_pvs_f
    for comp in (m2_diagnosis.get("archive_comparisons") or []):
        t_verdict = str(comp.get("trial_gate_verdict") or "")
        t_reason = str(comp.get("reason") or "")
        tpvs = comp.get("trial_pvs")
        tpvs_ok = isinstance(tpvs, (int, float)) and not isinstance(tpvs, bool) and math.isfinite(float(tpvs))
        excl_reason: str | None = None
        if comp.get("provenance_verified") is not True:
            excl_reason = "provenance_unverified"
        elif t_verdict not in {"VALID_PASS", "VALID_FAIL"}:
            excl_reason = f"invalid_or_unknown_gate_verdict:{t_verdict or 'missing'}"
        elif comp.get("trial_valid") is not True or t_reason.endswith("_not_pass"):
            excl_reason = f"invalid_model_or_physics:{t_reason or comp.get('trial_valid')}"
        elif comp.get("trial_converged") is not True:
            excl_reason = "trial_not_converged"
        elif not tpvs_ok:
            excl_reason = "missing_trial_pvs"
        if excl_reason is not None:
            invalid_trials.append(
                {
                    "label": str(comp.get("trial_name") or comp.get("comparison_id") or "trial"),
                    "archive_dir": comp.get("trial_archive_dir"),
                    "trial_gate_verdict": t_verdict or None,
                    "pvs": float(tpvs) if tpvs_ok else None,
                    "exclusion_reason": excl_reason,
                }
            )
            continue

        tpvs_f = float(tpvs)
        base_dpvs = round(tpvs_f - base_pvs_f, 6) if base_pvs_f is not None else (
            float(comp["delta_pvs"]) if isinstance(comp.get("delta_pvs"), (int, float)) else None
        )
        step_dpvs = round(tpvs_f - running_best_pvs, 6) if running_best_pvs is not None else base_dpvs
        running_best_pvs = tpvs_f if running_best_pvs is None else max(running_best_pvs, tpvs_f)
        entry = {
            "label": str(comp.get("trial_name") or comp.get("comparison_id") or "trial"),
            "pvs": tpvs_f,
            "step_delta_pvs": step_dpvs,
            "delta_pvs_from_baseline": base_dpvs,
            "delta_pvs": step_dpvs,
            "is_single_variable": bool(comp.get("is_single_variable", True)),
            "archive_dir": comp.get("trial_archive_dir"),
        }
        trajectory.append(entry)
        comparable_trials.append(entry)

    pvs_candidates = [t for t in trajectory if isinstance(t.get("pvs"), (int, float))]
    best_entry = max(pvs_candidates, key=lambda t: float(t["pvs"])) if pvs_candidates else trajectory[0]
    last_delta_pvs = comparable_trials[-1]["step_delta_pvs"] if comparable_trials else None
    single_var_comps = [t for t in comparable_trials if t.get("is_single_variable", True)]
    stag_source = single_var_comps if len(single_var_comps) >= 2 else comparable_trials
    stagnation_detected = bool(
        overall_status == "VALID_FAIL"
        and len(stag_source) >= 2
        and all((t.get("step_delta_pvs") is not None and float(t["step_delta_pvs"]) <= 0.02) for t in stag_source[-2:])
    )

    field_linkage: dict[str, Any] | None = None
    if overall_status == "BLOCKED_VALIDITY":
        loop_action = "BLOCK_FIX_VALIDITY"
        recommended_tool = "rf_m4_submit_audit_3d" if mv_status == "UNKNOWN" else "rf_m1_validity_gate"
    elif overall_status == "VALID_SPEC_UNKNOWN":
        loop_action = "BLOCK_SPEC_UNKNOWN"
        recommended_tool = "rf_m1_validity_gate"
    elif overall_status == "VALID_PASS":
        loop_action = "DONE_VERIFY_AND_CLOSE"
        recommended_tool = "rf_m3_eval_audit"
    elif remaining <= 0:
        loop_action = "STOP_BUDGET_EXHAUSTED"
        recommended_tool = "rf_m3_eval_audit"
    elif stagnation_detected:
        loop_action = "SWITCH_DIAGNOSIS_STAGNATED"
        prev_arch = (
            stag_source[-2].get("archive_dir")
            if len(stag_source) >= 2
            else (trajectory[0].get("archive_dir") if trajectory else m1_result.get("archive_dir"))
        )
        curr_arch = (
            stag_source[-1].get("archive_dir")
            if stag_source
            else (trajectory[-1].get("archive_dir") if trajectory else m1_result.get("archive_dir"))
        )
        field_linkage = build_stagnation_field_linkage(
            prev_arch,
            curr_arch,
            device_id=m1_result.get("device_id"),
            physics_reduction=physics_reduction,
        )
        recommended_tool = str(field_linkage["recommended_field_tool"])
    elif not actionable_subtasks:
        loop_action = "BLOCK_NO_ACTIVE_HYPOTHESIS"
        recommended_tool = "rf_m1_physics_reduce"
    else:
        loop_action = "EXECUTE_NEXT_TRIAL"
        recommended_tool = "rf_m4_submit_trial"

    plan_steps: list[dict[str, Any]] = [
        {
            "step_id": "S0_M1_PHYSICS_M2",
            "subtask_id": (
                subtasks[0]["subtask_id"]
                if overall_status in ("BLOCKED_VALIDITY", "VALID_SPEC_UNKNOWN") and subtasks
                else (actionable_subtasks[0]["subtask_id"] if actionable_subtasks else "ALL")
            ),
            "cost_solves": 0,
            "status": "completed",
            "tool": "rf_m1_validity_gate + rf_m1_physics_reduce + rf_m2_diagnose",
            "description": "Zero-cost validity, symptom vector, and hypothesis framing.",
        }
    ]
    if overall_status == "BLOCKED_VALIDITY":
        plan_steps.append(
            {
                "step_id": "S1_UNBLOCK_VALIDITY",
                "subtask_id": "ST0_VALIDITY_GATE",
                "cost_solves": 0,
                "status": "pending",
                "tool": recommended_tool,
                "description": "Resolve UNKNOWN/FAIL model validity gate before spending HFSS solve budget.",
            }
        )
    elif overall_status == "VALID_SPEC_UNKNOWN":
        plan_steps.append(
            {
                "step_id": "S1_COMPLETE_SPEC_EVIDENCE",
                "subtask_id": "ST0_SPEC_EVIDENCE",
                "cost_solves": 0,
                "status": "pending",
                "tool": "rf_m1_validity_gate",
                "description": "Complete missing specification observables or archive artifacts before spending HFSS solve budget.",
            }
        )
    elif loop_action == "SWITCH_DIAGNOSIS_STAGNATED":
        plan_steps.append(
            {
                "step_id": "S1_SWITCH_DIAGNOSIS",
                "subtask_id": "DIAG_STAGNATED",
                "cost_solves": 0,
                "status": "pending",
                "tool": "rf_m1_physics_reduce",
                "description": "Two consecutive comparable HFSS trials had step_delta_pvs <= 0.02; pause sweeps and run physical input-impedance/port/current diagnosis (AGENTS.md §6).",
            }
        )
        if field_linkage is not None:
            plan_steps.append(
                {
                    "step_id": "S2_FIELD_CURRENT_DIAGNOSIS",
                    "subtask_id": "DIAG_FIELD_CURRENT",
                    "cost_solves": 0,
                    "status": "pending",
                    "tool": field_linkage["recommended_field_tool"],
                    "field_status": field_linkage["field_status"],
                    "description": field_linkage["action"],
                }
            )
    elif loop_action == "BLOCK_NO_ACTIVE_HYPOTHESIS":
        plan_steps.append(
            {
                "step_id": "S1_REDIAGNOSE_HYPOTHESES",
                "subtask_id": "DIAG_NO_ACTIVE_HYPOTHESIS",
                "cost_solves": 0,
                "status": "pending",
                "tool": "rf_m1_physics_reduce",
                "description": "No active hypothesis with actionable control variables remains; inspect physics reduction and propose a new falsifiable hypothesis before further HFSS solves.",
            }
        )
    elif loop_action == "EXECUTE_NEXT_TRIAL":
        n_outer = min(remaining, len(actionable_subtasks))
        for idx in range(n_outer):
            st = actionable_subtasks[idx % len(actionable_subtasks)]
            primary_var = str(st["control_variables"][0])
            followup_vars = [str(v) for v in st["control_variables"][1:]]
            hyp_id = st["subtask_id"].split("_", 1)[1] if "_" in st["subtask_id"] else st["subtask_id"]
            plan_steps.append(
                {
                    "step_id": f"S{idx + 1}_HFSS_TRIAL",
                    "subtask_id": st["subtask_id"],
                    "target_hypothesis_id": hyp_id,
                    "trial_mode": "single_variable_controlled",
                    "controlled_variable": primary_var,
                    "control_variables": [primary_var],
                    "cost_solves": 1,
                    "status": "pending",
                    "tool": "rf_m4_submit_trial",
                    "circuit_level_prediction_unverified_by_hfss": True,
                    **(
                        {
                            "falsifiable_prediction": (
                                f"Adjusting {primary_var} improves {failing[:3]} > PVS {best_entry.get('pvs')}."
                            ),
                            "stop_condition": "PVS==1.0 or 2 flat trials (AGENTS §6)",
                        }
                        if idx == 0
                        else {}
                    ),
                }
            )
    plan_steps.append(
        {
            "step_id": "S_CLOSE_AUDIT",
            "subtask_id": "CLOSURE",
            "cost_solves": 0,
            "status": "pending",
            "tool": "rf_m4_submit_audit_3d + rf_m3_eval_audit",
            "description": "Verify final .aedt/.sNp provenance, 3D audit, and claims.",
        }
    )

    first_pending = next((s for s in plan_steps if s["status"] == "pending"), plan_steps[-1])
    next_step_id = str(first_pending["step_id"])

    # Derive next_trial_hint directly from first pending HFSS step so hypothesis and controlled variable match (P1-3)
    next_trial_hint: dict[str, Any] | None = None
    if loop_action == "EXECUTE_NEXT_TRIAL" and first_pending.get("controlled_variable"):
        cur_params = (m1_result.get("engineering_diagnostics") or {}).get("current_parameters")
        if isinstance(cur_params, dict):
            cvar = str(first_pending["controlled_variable"])
            hid = str(first_pending.get("target_hypothesis_id") or "")
            raw_comps = m2_diagnosis.get("archive_comparisons") or []
            single_var_hist = [c for c in raw_comps if set(c.get("changed_parameter_names") or []) == {cvar}]
            scoped_hyp = {"hypothesis_id": hid, "suspected_parameters": [cvar]}
            scoped_verif = [{"hypothesis_id": hid, "classification": verif_by_id.get(hid, "not_tested")}]
            derived = _propose_trial_overrides(
                physics_reduction,
                [scoped_hyp],
                scoped_verif,
                single_var_hist,
                target_hypothesis_id=hid,
                var_meta=var_meta,
                current_params=cur_params,
                grid_mm=active_grid,
                baseline_pvs=(trajectory[-1].get("pvs") if trajectory else None),
                m1_report=m1_result,
            )
            if isinstance(derived, dict):
                derived["target_hypothesis_id"] = hid
                derived["controlled_variable"] = cvar
                next_trial_hint = derived

    return {
        "advisory_only": True,
        "hfss_evidence_grounded": True,
        "physics_status": physics_status,
        "decomposition": {
            "overall_status": overall_status,
            "objective": str(objective) if objective else f"Diagnose and repair {m1_result.get('device_id')} within {budget} HFSS solves.",
            "failing_metrics": failing,
            "expected_metric_directions": expected_metric_directions,
            "orthogonality_verified": False,
            "subtasks": subtasks,
            "coupling_note": coupling_note,
        },
        "plan": {
            "solve_budget": budget,
            "solves_used": used,
            "remaining_budget": remaining,
            "steps": plan_steps,
        },
        "loop": {
            "iteration": used,
            "remaining_budget": remaining,
            "hfss_evidence_grounded": True,
            "baseline_pvs": trajectory[0]["pvs"],
            "best_pvs": best_entry.get("pvs"),
            "best_archive_dir": best_entry.get("archive_dir"),
            "pvs_trajectory": trajectory,
            "invalid_trials": invalid_trials,
            "last_delta_pvs": last_delta_pvs,
            "stagnation_detected": stagnation_detected,
            **({"stagnation_field_linkage": field_linkage} if field_linkage is not None else {}),
            "loop_action": loop_action,
            "next_step_id": next_step_id,
            "recommended_tool": recommended_tool,
            "next_trial_hint": next_trial_hint,
        },
    }
