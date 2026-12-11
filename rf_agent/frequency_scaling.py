"""Constrained Maxwell frequency scaling of a solved geometry (field feedback item 2).

When a solved structure has the right shape of response at the wrong frequency, scaling
every free planar dimension by s = f_observed / f_target moves the response by about
1/s. Process-locked quantities (substrate height, copper thickness, connector or 50 ohm
feed widths, fixed screw holes) are not scaled, so the shift is approximate; the result
is a candidate that needs a new HFSS solve.

The observed frequency comes from the exported samples only: the centre of the longest
contiguous run below the reflection limit, never an isolated dip.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .devices_v4.common_v4 import longest_contiguous_span

NOTICE = "电路级预测，未经 HFSS 验证"


def _runs(f: np.ndarray, ok: np.ndarray) -> list[tuple[float, float]]:
    runs, start = [], None
    for i, flag in enumerate(list(ok) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - 1 > start:                       # a single sample is an isolated dip, not a band
                runs.append((float(f[start]), float(f[i - 1])))
            start = None
    return runs


def observed_center_ghz(freqs_ghz, s11, limit_db: float, target_ghz: float | None = None) -> dict[str, Any]:
    """Centre of the contiguous |S11| <= limit run that belongs to the target band.

    With target_ghz, the run containing the target is used, else the run whose centre is
    nearest the target, so a multi-band device is not scaled toward its other band.
    Without a target, the longest run is used. Single-sample dips are ignored.
    Flags sweep-boundary truncation so edge-clipped bands are not mistaken for true centres.
    """
    f = np.asarray(freqs_ghz, float)
    db = 20 * np.log10(np.maximum(np.abs(np.asarray(s11)), 1e-15))
    runs = _runs(f, db <= limit_db)
    if not runs:
        raise ValueError(f"No contiguous run below {limit_db} dB in the sweep; scaling has no reference")
    if target_ghz is None:
        lo, hi = max(runs, key=lambda r: r[1] - r[0])
        basis = "longest run"
    else:
        inside = [r for r in runs if r[0] - 1e-9 <= target_ghz <= r[1] + 1e-9]
        lo, hi = inside[0] if inside else min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - target_ghz))
        basis = "run containing the target" if inside else "run nearest the target"
    f_lo, f_hi = float(f[0]), float(f[-1])
    trunc_lo = bool(lo <= f_lo + 1e-7)
    trunc_hi = bool(hi >= f_hi - 1e-7)
    trunc = bool(trunc_lo or trunc_hi)
    run_mask = (f >= lo - 1e-9) & (f <= hi + 1e-9)
    f_run = f[run_mask]
    db_run = db[run_mask]
    min_i = int(np.argmin(db_run))
    min_ghz = float(f_run[min_i])
    min_db = float(db_run[min_i])
    if trunc_lo and trunc_hi:
        bound = "covers_entire_sweep"
    elif trunc_hi:
        bound = "lower_bound"
    elif trunc_lo:
        bound = "upper_bound"
    else:
        bound = "interior"
    return {
        "center_ghz": 0.5 * (lo + hi),
        "run_ghz": [lo, hi],
        "sweep_ghz": [f_lo, f_hi],
        "limit_db": limit_db,
        "basis": basis,
        "other_runs_ghz": [list(r) for r in runs if r != (lo, hi)],
        "truncated": trunc,
        "truncated_low": trunc_lo,
        "truncated_high": trunc_hi,
        "center_bound": bound,
        "min_s11_ghz": min_ghz,
        "min_s11_db": round(min_db, 3),
    }


def scale_parameters(
    params: dict[str, float],
    factor: float,
    locked: set[str] | list[str],
    *,
    grid_mm: float = 0.1,
    origins: dict[str, float] | None = None,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Scale free length parameters by `factor` (optionally relative to `origins` and clamped to `bounds`), keep `locked`, snap."""
    if not 0.5 <= factor <= 2.0:
        raise ValueError(f"Scale factor {factor:.4f} is outside 0.5-2.0; the response is not just shifted")
    locked = set(locked)
    unknown = locked - set(params)
    if unknown:
        raise ValueError(f"Locked names not among the parameters: {sorted(unknown)}")
    origins = dict(origins or {})
    unknown_orig = set(origins) - set(params)
    if unknown_orig:
        raise ValueError(f"Origin names not among the parameters: {sorted(unknown_orig)}")
    bounds = dict(bounds or {})
    unknown_bounds = set(bounds) - set(params)
    if unknown_bounds:
        raise ValueError(f"Bound names not among the parameters: {sorted(unknown_bounds)}")
    scaled, rows = {}, []
    for name, value in params.items():
        if name in locked:
            scaled[name] = value
            rows.append({"name": name, "from": value, "to": value, "locked": True})
            continue
        x0 = origins.get(name)
        raw = float(value) * factor if x0 is None else (float(value) - float(x0)) * factor + float(x0)
        new = round(round(raw / grid_mm) * grid_mm, 6)
        clamped = False
        if name in bounds:
            lo, hi = float(bounds[name][0]), float(bounds[name][1])
            if new < lo:
                new = round(math.ceil((lo - 1e-9) / grid_mm) * grid_mm, 6)
                clamped = True
            elif new > hi:
                new = round(math.floor((hi + 1e-9) / grid_mm) * grid_mm, 6)
                clamped = True
        scaled[name] = new
        row = {"name": name, "from": value, "to": new, "locked": False}
        if x0 is not None:
            row["origin_mm"] = float(x0)
        if clamped:
            row["clamped"] = True
            row["bounds"] = [float(bounds[name][0]), float(bounds[name][1])]
        rows.append(row)
    return {"parameters": scaled, "changes": rows}


_WIDTH_OR_GAP_RE = re.compile(r"(^|_)(w\d+|width|w_ser|w_shunt|gap|ysep)(_|$)", re.I)
_COORD_WITHOUT_ORIGIN_RE = re.compile(r"_(x|y)_mm$", re.I)


def propose_frequency_scaling(
    ts: dict[str, Any],
    params: dict[str, float],
    *,
    target_center_ghz: float,
    locked: list[str],
    limit_db: float = -10.0,
    grid_mm: float = 0.1,
    min_shift_fraction: float = 0.005,
    origins: dict[str, float] | None = None,
    bounds: dict[str, tuple[float, float]] | None = None,
    allow_truncated: bool = False,
) -> dict[str, Any]:
    """Scale factor from the observed matched band and a scaled candidate parameter set."""
    obs = observed_center_ghz(ts["freqs_ghz"], np.asarray(ts["S"])[:, 0, 0], limit_db, target_center_ghz)
    factor = obs["center_ghz"] / float(target_center_ghz)
    shift = abs(factor - 1)
    out = {
        "status": "CANDIDATE",
        "notice": NOTICE,
        "observed": obs,
        "target_center_ghz": float(target_center_ghz),
        "scale_factor": round(factor, 5),
        "locked": sorted(locked),
    }
    if obs["truncated"] and not allow_truncated:
        min_scale = obs["min_s11_ghz"] / float(target_center_ghz)
        bound = obs["center_bound"]
        if bound == "lower_bound":
            reason = (
                f"Matched run {obs['run_ghz']} hits the upper sweep bound ({obs['sweep_ghz'][1]:g} GHz); "
                f"observed midpoint {obs['center_ghz']:.3f} GHz is a lower bound, true resonance is >= {obs['min_s11_ghz']:.3f} GHz."
            )
            action = (
                f"Do not apply midpoint scale {factor:.4f} (it undershoots); "
                f"scale true electrical lengths by at least {min_scale:.4f} or widen the sweep upward."
            )
        elif bound == "upper_bound":
            reason = (
                f"Matched run {obs['run_ghz']} hits the lower sweep bound ({obs['sweep_ghz'][0]:g} GHz); "
                f"observed midpoint {obs['center_ghz']:.3f} GHz is an upper bound, true resonance is <= {obs['min_s11_ghz']:.3f} GHz."
            )
            action = (
                f"Do not apply midpoint scale {factor:.4f} (it undershoots); "
                f"shorten resonant electrical lengths beyond {min_scale:.4f} or widen the sweep downward."
            )
        else:
            reason = (
                f"Matched run {obs['run_ghz']} spans the full sweep {obs['sweep_ghz']}; "
                "reflection band edges are outside the exported sweep."
            )
            action = "Use impedance/split/isolation diagnostics rather than reflection-midpoint frequency scaling."
        out.update(
            status="TRUNCATED_BAND",
            midpoint_scale_factor=round(factor, 5),
            min_s11_scale_factor=round(min_scale, 5),
            reason=reason,
            next_action=action,
        )
        return out
    if shift < min_shift_fraction:
        out.update(status="NO_CHANGE", reason=f"Band centre is within {min_shift_fraction:.1%} of the target")
        return out
    scaled = scale_parameters(params, factor, locked, grid_mm=grid_mm, origins=origins, bounds=bounds)
    free = [r for r in scaled["changes"] if not r["locked"]]
    if not any(r["to"] != r["from"] for r in free):
        out.update(status="NO_CHANGE", reason="Every scaled dimension rounds back to its grid value")
        return out
    warnings: list[str] = []
    orig_map = origins or {}
    for row in free:
        name = row["name"]
        if _WIDTH_OR_GAP_RE.search(name):
            warnings.append(f"{name}: scaling a line width/gap changes Z0 or coupled spacing; consider adding to locked.")
        if _COORD_WITHOUT_ORIGIN_RE.search(name) and name not in orig_map:
            warnings.append(f"{name}: scaled as an absolute coordinate without origins; may over-scale relative to feed start.")
        if row.get("clamped"):
            warnings.append(f"{name}: clamped to editable bounds {row['bounds']}; full target shift may not be reached.")
    out.update(
        parameters=scaled["parameters"],
        changes=scaled["changes"],
        expected_effect=(
            f"response shifts toward target (up to 1/{factor:.4f}); locked dimensions (e.g. fixed bends/widths) keep part of the error"
        ),
        next_action="Solve the scaled candidate in HFSS and compare the contiguous band centre",
    )
    if warnings:
        out["warnings"] = warnings
    return out


def tdr_applicable(freqs_ghz, eps_eff: float, device_length_mm: float, fraction: float = 0.3) -> dict[str, Any]:
    """Whether a reflection TDR on this sweep can resolve features of the device."""
    f = np.asarray(freqs_ghz, float)
    bandwidth_hz = (f.max() - f.min()) * 1e9
    dz_mm = 299.792458e9 / (2 * math.sqrt(max(eps_eff, 1.0)) * bandwidth_hz)
    return {"spatial_resolution_mm": float(dz_mm), "limit_mm": fraction * device_length_mm,
            "applicable": bool(dz_mm < fraction * device_length_mm)}
