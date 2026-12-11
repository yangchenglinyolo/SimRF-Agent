"""Structured episodic sensitivity memory and best-state branching for RF tuning.

Tracks verified HFSS simulation states along a tuning trajectory, identifies
regressions against the best verified state, extracts single-parameter secant
sensitivities and bracket intervals, and computes a strictly gated, grid-snapped,
trust-region-bounded linear candidate step (labeled unverified by HFSS).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_UNVERIFIED_NOTICE = "电路级预测，未经 HFSS 验证；仅用于筛选下一步候选，严禁作为结论"


def _snap_to_grid(val: float, grid_mm: float, bounds: tuple[float, float] | None = None) -> float:
    if grid_mm > 0:
        snapped = round(round(val / grid_mm) * grid_mm, 6)
    else:
        snapped = round(val, 6)
    if bounds is not None:
        lo, hi = bounds
        if snapped < lo - 1e-9:
            snapped = round(math.ceil((lo - 1e-9) / grid_mm) * grid_mm, 6) if grid_mm > 0 else round(lo, 6)
        if snapped > hi + 1e-9:
            snapped = round(math.floor((hi + 1e-9) / grid_mm) * grid_mm, 6) if grid_mm > 0 else round(hi, 6)
        snapped = min(max(snapped, lo), hi)
    return round(float(snapped), 6)


def _valid_numeric_margins(margins: Any) -> dict[str, float] | None:
    if not isinstance(margins, dict) or not margins:
        return None
    out: dict[str, float] = {}
    for k, v in margins.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        out[str(k)] = fv
    return out


def _score_node(index: int, step_index: int | None, job: str | None, params: dict[str, float],
                margins: dict[str, float]) -> dict[str, Any]:
    vals = list(margins.values())
    return {
        "index": index,
        "step_index": step_index,
        "job": job,
        "params": dict(params),
        "margins": dict(margins),
        "worst_margin": float(min(vals)),
        "sum_negative_margin": float(sum(min(0.0, v) for v in vals)),
        "n_passing": int(sum(1 for v in vals if v >= 0.0)),
    }


def _params_signature(params: dict[str, float], editable_params: list[str]) -> tuple[float, ...]:
    return tuple(round(float(params[p]), 6) for p in editable_params)


def _other_params_signature(params: dict[str, float], editable_params: list[str], target_p: str) -> tuple[float, ...]:
    return tuple(round(float(params[p]), 6) for p in editable_params if p != target_p)


def _extract_single_param_sensitivities(
    nodes: list[dict[str, Any]],
    editable_params: list[str],
    metric_names: list[str],
    *,
    grid_mm: float,
    min_delta_param: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    sensitivities: dict[str, dict[str, Any]] = {}
    max_observed_step: dict[str, float] = {}

    for p in editable_params:
        # Group nodes by identical non-p editable parameters so comparisons vary only p.
        slices: dict[tuple[float, ...], dict[float, dict[str, Any]]] = {}
        for node in nodes:
            key = _other_params_signature(node["params"], editable_params, p)
            val = round(float(node["params"][p]), 6)
            slices.setdefault(key, {})[val] = node

        # Collect chronological step transitions differing solely in p to determine latest slope.
        chrono_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for idx in range(len(nodes) - 1):
            a, b = nodes[idx], nodes[idx + 1]
            diff_p = [
                q for q in editable_params if abs(a["params"][q] - b["params"][q]) >= min_delta_param
            ]
            if diff_p == [p]:
                chrono_pairs.append((a, b))

        # Build local consecutive pairs within each slice plus any cross-node single-p pairs.
        pair_records: list[tuple[float, float, dict[str, Any], dict[str, Any]]] = []
        for slice_map in slices.values():
            if len(slice_map) < 2:
                continue
            sorted_vals = sorted(slice_map.keys())
            for i in range(len(sorted_vals) - 1):
                v_lo, v_hi = sorted_vals[i], sorted_vals[i + 1]
                if v_hi - v_lo < min_delta_param:
                    continue
                pair_records.append((v_lo, v_hi, slice_map[v_lo], slice_map[v_hi]))
                max_observed_step[p] = max(max_observed_step.get(p, 0.0), v_hi - v_lo)

        if not pair_records:
            continue

        by_metric: dict[str, Any] = {}
        for m in metric_names:
            slopes_list: list[dict[str, Any]] = []
            for v_lo, v_hi, n_lo, n_hi in pair_records:
                dp = float(v_hi - v_lo)
                dm = float(n_hi["margins"][m] - n_lo["margins"][m])
                slope = dm / dp
                slopes_list.append({
                    "from_val": float(v_lo),
                    "to_val": float(v_hi),
                    "dp": round(dp, 6),
                    "dm": round(dm, 6),
                    "slope_per_mm": float(slope),
                    "slope_per_grid": float(slope * grid_mm),
                })

            # Choose latest chronological single-p slope if available, else last adjacent pair.
            if chrono_pairs:
                ca, cb = chrono_pairs[-1]
                cdp = float(cb["params"][p] - ca["params"][p])
                cdm = float(cb["margins"][m] - ca["margins"][m])
                latest_slope = cdm / cdp
            else:
                latest_slope = slopes_list[-1]["slope_per_mm"]

            bracket_detected = False
            bracket_interval: list[float] | None = None
            # 1) Sign change in slopes across adjacent intervals in the same slice -> local optimum bracket.
            for slice_map in slices.values():
                if len(slice_map) < 3:
                    continue
                svals = sorted(slice_map.keys())
                for i in range(len(svals) - 2):
                    v0, v1, v2 = svals[i], svals[i + 1], svals[i + 2]
                    if (v1 - v0) < min_delta_param or (v2 - v1) < min_delta_param:
                        continue
                    s_first = (slice_map[v1]["margins"][m] - slice_map[v0]["margins"][m]) / (v1 - v0)
                    s_second = (slice_map[v2]["margins"][m] - slice_map[v1]["margins"][m]) / (v2 - v1)
                    if s_first * s_second < -1e-12:
                        bracket_detected = True
                        bracket_interval = [float(v0), float(v2)]
                        break
                if bracket_detected:
                    break

            # 2) Zero-crossing of a metric across a single-parameter interval.
            if not bracket_detected:
                for v_lo, v_hi, n_lo, n_hi in pair_records:
                    m_lo, m_hi = n_lo["margins"][m], n_hi["margins"][m]
                    if (m_lo < 0.0 <= m_hi) or (m_hi < 0.0 <= m_lo):
                        bracket_detected = True
                        bracket_interval = [float(v_lo), float(v_hi)]
                        break

            by_metric[m] = {
                "slopes": slopes_list,
                "latest_slope_per_mm": float(latest_slope),
                "bracket_detected": bracket_detected,
                "bracket_interval": bracket_interval,
            }

        sensitivities[p] = by_metric

    return sensitivities, max_observed_step


def _abstain_estimate(anchor_index: int, reason: str, **extra: Any) -> dict[str, Any]:
    out = {
        "status": "ABSTAIN",
        "reason": reason,
        "circuit_level_prediction_unverified_by_hfss": True,
        "notice": _UNVERIFIED_NOTICE,
        "anchor_node_index": anchor_index,
        "proposed_edit_from_best": {},
        "predicted_margins": {},
        "predicted_worst_margin": None,
        "predicted_gain_over_best": 0.0,
        "trust_region_clamped": False,
        "parameters_used": [],
    }
    out.update(extra)
    return out


def _estimate_multi_param_jacobian(
    nodes: list[dict[str, Any]],
    best_node: dict[str, Any],
    editable_params: list[str],
    metric_names: list[str],
    sensitivities: dict[str, dict[str, Any]],
    *,
    min_delta_param: float,
) -> tuple[list[str], np.ndarray | None, dict[str, float]]:
    # Prefer parameters with clean single-parameter empirical secant slopes; pick slope closest to best_node.
    p_single = [p for p in editable_params if p in sensitivities]
    max_step: dict[str, float] = {}
    for idx in range(len(nodes) - 1):
        for q in editable_params:
            dp = abs(nodes[idx + 1]["params"][q] - nodes[idx]["params"][q])
            if dp >= min_delta_param:
                max_step[q] = max(max_step.get(q, 0.0), dp)

    if p_single:
        j_mat = np.zeros((len(metric_names), len(p_single)), dtype=float)
        for col, p in enumerate(p_single):
            p_best = best_node["params"][p]
            for row, m in enumerate(metric_names):
                slopes = sensitivities[p][m]["slopes"]
                # Prefer interval touching or closest to best_node[p].
                closest = min(
                    slopes,
                    key=lambda s: min(abs(s["from_val"] - p_best), abs(s["to_val"] - p_best)),
                )
                j_mat[row, col] = closest["slope_per_mm"]
        return p_single, j_mat, max_step

    # Fallback: full least-squares fit from multi-parameter consecutive transitions if enough rank.
    active_cols = [p for p in editable_params if p in max_step]
    if not active_cols:
        return [], None, max_step
    rows_x: list[list[float]] = []
    rows_y: list[list[float]] = []
    for idx in range(len(nodes) - 1):
        a, b = nodes[idx], nodes[idx + 1]
        dx = [float(b["params"][p] - a["params"][p]) for p in active_cols]
        if any(abs(v) >= min_delta_param for v in dx):
            rows_x.append(dx)
            rows_y.append([float(b["margins"][m] - a["margins"][m]) for m in metric_names])
    if len(rows_x) < len(active_cols):
        return [], None, max_step
    x_arr = np.asarray(rows_x, dtype=float)
    y_arr = np.asarray(rows_y, dtype=float)
    if np.linalg.matrix_rank(x_arr) < len(active_cols):
        return [], None, max_step
    j_t, _, _, _ = np.linalg.lstsq(x_arr, y_arr, rcond=None)
    return active_cols, j_t.T, max_step


def _solve_coupled_linear_step(
    best_node: dict[str, Any],
    nodes: list[dict[str, Any]],
    editable_params: list[str],
    metric_names: list[str],
    sensitivities: dict[str, dict[str, Any]],
    *,
    param_bounds: dict[str, tuple[float, float]] | None,
    grid_mm: float,
    trust_radius_factor: float,
    min_delta_param: float,
) -> dict[str, Any]:
    best_margins = best_node["margins"]
    failing = [m for m in metric_names if best_margins[m] < 0.0]
    if not failing:
        return _abstain_estimate(best_node["index"], "all_margins_already_pass")

    p_used, j_mat, max_step = _estimate_multi_param_jacobian(
        nodes, best_node, editable_params, metric_names, sensitivities, min_delta_param=min_delta_param
    )
    if not p_used or j_mat is None:
        return _abstain_estimate(best_node["index"], "insufficient_empirical_sensitivity_data")

    # Check conditioning on full active Jacobian and failing-metric sub-Jacobian.
    fail_idx = [metric_names.index(m) for m in failing]
    j_sub = j_mat[fail_idx, :]
    s_vals = np.linalg.svd(j_sub, compute_uv=False)
    rank = int(np.sum(s_vals > 1e-10))
    if rank == 0:
        return _abstain_estimate(best_node["index"], "zero_rank_jacobian", parameters_used=p_used)
    if len(p_used) > 1 and j_sub.shape[0] >= len(p_used):
        cond = float(s_vals[0] / s_vals[-1]) if s_vals[-1] > 1e-12 else float("inf")
        if not math.isfinite(cond) or cond > 1e4:
            return _abstain_estimate(best_node["index"], f"ill_conditioned_jacobian (cond={cond:.2g})", parameters_used=p_used)

    # First pass: solve for failing metrics aiming at +0.2 dB/deg margin.
    # If passing metrics would dip negative, re-solve with weighted constraint keeping them >= +0.1.
    def _solve_weighted(active_rows: list[int], weights: list[float], targets: list[float]) -> np.ndarray:
        w = np.sqrt(np.asarray(weights, dtype=float))[:, None]
        a_mat = j_mat[active_rows, :] * w
        b_vec = np.asarray(targets, dtype=float) * w[:, 0]
        lam = 1e-5 * max(1.0, float(np.max(np.abs(a_mat))))
        ata = a_mat.T @ a_mat + lam * np.eye(len(p_used))
        atb = a_mat.T @ b_vec
        return np.linalg.solve(ata, atb)

    active_rows = list(fail_idx)
    weights = [1.0 for _ in fail_idx]
    targets = [0.2 - best_margins[metric_names[i]] for i in fail_idx]
    delta = _solve_weighted(active_rows, weights, targets)

    pred_pass1 = {m: float(best_margins[m] + j_mat[i, :] @ delta) for i, m in enumerate(metric_names)}
    violated_passing = [
        i for i, m in enumerate(metric_names) if i not in active_rows and pred_pass1[m] < 0.0
    ]
    if violated_passing:
        for i in violated_passing:
            active_rows.append(i)
            weights.append(0.8)
            targets.append(0.1 - best_margins[metric_names[i]])
        delta = _solve_weighted(active_rows, weights, targets)

    # Apply trust-region clamping, bounds clamping, and grid_mm snapping.
    clamped = False
    proposed_edit: dict[str, float] = {}
    delta_snapped = np.zeros(len(p_used), dtype=float)
    for col, p in enumerate(p_used):
        base_val = float(best_node["params"][p])
        step_cap = trust_radius_factor * max(max_step.get(p, grid_mm), grid_mm)
        raw_d = float(delta[col])
        if abs(raw_d) > step_cap + 1e-9:
            raw_d = math.copysign(step_cap, raw_d)
            clamped = True
        target_val = base_val + raw_d
        bounds = param_bounds.get(p) if param_bounds else None
        snapped_val = _snap_to_grid(target_val, grid_mm, bounds)
        dp_snapped = snapped_val - base_val
        delta_snapped[col] = dp_snapped
        if abs(dp_snapped) > 1e-9:
            proposed_edit[p] = snapped_val

    if not proposed_edit:
        return _abstain_estimate(
            best_node["index"],
            "no_strict_improvement_after_grid_and_trust_region",
            parameters_used=p_used,
            trust_region_clamped=clamped,
        )

    pred_margins = {
        m: round(float(best_margins[m] + j_mat[i, :] @ delta_snapped), 6)
        for i, m in enumerate(metric_names)
    }
    pred_worst = float(min(pred_margins.values()))
    pred_gain = float(pred_worst - best_node["worst_margin"])
    if pred_gain <= 1e-9:
        return _abstain_estimate(
            best_node["index"],
            "no_strict_improvement_after_grid_and_trust_region",
            parameters_used=p_used,
            predicted_margins=pred_margins,
            predicted_worst_margin=pred_worst,
            predicted_gain_over_best=pred_gain,
            trust_region_clamped=clamped,
        )

    return {
        "status": "CANDIDATE",
        "circuit_level_prediction_unverified_by_hfss": True,
        "notice": _UNVERIFIED_NOTICE,
        "anchor_node_index": best_node["index"],
        "proposed_edit_from_best": proposed_edit,
        "predicted_margins": pred_margins,
        "predicted_worst_margin": pred_worst,
        "predicted_gain_over_best": pred_gain,
        "trust_region_clamped": clamped,
        "parameters_used": p_used,
    }


def build_episodic_memory(
    baseline_params: dict[str, float],
    baseline_margins: dict[str, float],
    steps: list[dict[str, Any]],
    editable_params: list[str],
    *,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    grid_mm: float = 0.1,
    trust_radius_factor: float = 1.5,
    min_delta_param: float = 1e-6,
) -> dict[str, Any]:
    """Build structured episodic sensitivity memory and best-state rollback advice."""
    base_margins_clean = _valid_numeric_margins(baseline_margins)
    if base_margins_clean is None:
        raise ValueError("baseline_margins must be a non-empty dict of finite numbers")

    metric_names = list(base_margins_clean.keys())
    current_params = {k: float(v) for k, v in baseline_params.items()}
    root = _score_node(0, None, None, current_params, base_margins_clean)
    nodes: list[dict[str, Any]] = [root]
    failed_attempts: list[dict[str, Any]] = []
    seen_signatures: dict[tuple[float, ...], int] = {_params_signature(current_params, editable_params): 0}
    duplicate_edits: list[dict[str, Any]] = []

    for step_idx, step in enumerate(steps, start=1):
        state = step.get("state")
        decision = step.get("decision") or {}
        edit = decision.get("edit") or {}
        margins = _valid_numeric_margins(step.get("margins"))

        if state != "completed" or margins is None:
            failed_attempts.append({
                "step_index": step_idx,
                "job": step.get("job"),
                "state": state,
                "edit": dict(edit),
            })
            continue

        next_params = dict(current_params)
        for k, v in edit.items():
            if not isinstance(v, bool) and isinstance(v, (int, float)):
                next_params[k] = float(v)
        current_params = next_params

        node = _score_node(len(nodes), step_idx, step.get("job"), current_params, margins)
        sig = _params_signature(current_params, editable_params)
        if sig in seen_signatures:
            duplicate_edits.append({
                "step_index": step_idx,
                "node_index": node["index"],
                "job": step.get("job"),
                "matches_node_index": seen_signatures[sig],
                "params": {p: round(current_params[p], 6) for p in editable_params},
            })
        else:
            seen_signatures[sig] = node["index"]
        nodes.append(node)

    best_node = max(
        nodes,
        key=lambda n: (n["worst_margin"], n["sum_negative_margin"], n["n_passing"], -n["index"]),
    )
    current_node = nodes[-1]
    regressed = bool(
        current_node["index"] != best_node["index"]
        and current_node["worst_margin"] < best_node["worst_margin"] - 1e-9
    )
    rollback_edit = {
        p: round(best_node["params"][p], 6)
        for p in editable_params
        if abs(best_node["params"][p] - current_node["params"][p]) > 1e-9
    }

    parameter_coverage: dict[str, Any] = {}
    for p in editable_params:
        n_edits = sum(
            1
            for i in range(len(nodes) - 1)
            if abs(nodes[i + 1]["params"][p] - nodes[i]["params"][p]) >= min_delta_param
        )
        tested_values = sorted({round(float(n["params"][p]), 6) for n in nodes})
        cur_val = round(float(current_node["params"][p]), 6)
        at_bound = False
        if param_bounds and p in param_bounds:
            lo, hi = param_bounds[p]
            at_bound = bool(cur_val <= lo + 1e-6 or cur_val >= hi - 1e-6)
        parameter_coverage[p] = {
            "n_edits": n_edits,
            "tested_values": tested_values,
            "best_value": round(float(best_node["params"][p]), 6),
            "current_value": cur_val,
            "unexplored": n_edits == 0,
            "at_bound": at_bound,
        }

    sensitivities, _ = _extract_single_param_sensitivities(
        nodes, editable_params, metric_names, grid_mm=grid_mm, min_delta_param=min_delta_param
    )

    protected_headroom = [
        {"metric": m, "margin": float(best_node["margins"][m])}
        for m in metric_names
        if 0.0 <= best_node["margins"][m] < 0.5
    ]

    coupled_est = _solve_coupled_linear_step(
        best_node,
        nodes,
        editable_params,
        metric_names,
        sensitivities,
        param_bounds=param_bounds,
        grid_mm=grid_mm,
        trust_radius_factor=trust_radius_factor,
        min_delta_param=min_delta_param,
    )

    already_evaluated = [
        {p: round(float(n["params"][p]), 6) for p in editable_params}
        for n in nodes
    ]

    return {
        "nodes": nodes,
        "failed_attempts": failed_attempts,
        "best_node": best_node,
        "current_node": current_node,
        "regressed_from_best": regressed,
        "rollback_to_best_edit": rollback_edit if regressed else {},
        "already_evaluated_editable_states": already_evaluated,
        "rollback_policy": (
            "NEVER submit rollback_to_best_edit alone (it re-evaluates an already-solved HFSS state). "
            "When regressed_from_best is true, merge rollback_to_best_edit with at least one new forward "
            "parameter change in ONE combined edit."
        ),
        "parameter_coverage": parameter_coverage,
        "duplicate_or_oscillating_edits": duplicate_edits,
        "empirical_sensitivities": sensitivities,
        "protected_headroom": protected_headroom,
        "coupled_linear_estimate": coupled_est,
    }
