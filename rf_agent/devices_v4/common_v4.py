"""Shared evaluators, candidate runner, and layout geometry sanity checker for v4."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from rf_agent.evidence_reliability import parse_touchstone
from tools.hfss import hfss_common as hf

from .parametric_hfss_v4 import (
    ARCHIVE_V4,
    SUBSTRATE_PRESETS,
    SubstrateSpec,
    build_and_solve_parametric_v4,
)


def _db_arr(vals: Any) -> list[float]:
    return [20.0 * math.log10(max(abs(z), 1e-15)) for z in vals]


def _score_rows(defs: list[tuple[str, float, float, float, str, str]], band: Any) -> dict[str, Any]:
    rows, vsum = [], 0.0
    for name, val, fw, th, unit, direction in defs:
        val_f = float(val)
        th_f = float(th)
        viol = float(max(0.0, th_f - val_f) if direction == "gte" else max(0.0, val_f - th_f))
        vsum += viol / max(abs(th_f), 1.0)
        rows.append(
            {
                "metric": str(name),
                "worst_value": val_f,
                "worst_frequency_ghz": float(fw),
                "threshold": th_f,
                "unit": str(unit),
                "passed": bool(viol <= 1e-12),
                "violation": viol,
            }
        )
    return {
        "evaluation_band_ghz": [float(band[0]), float(band[1])],
        "all_constraints_passed": bool(all(r["passed"] for r in rows)),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
    }


def fixed_point_index(freqs: Any, target_ghz: float, tol_ghz: float = 1e-6) -> int:
    """Index of the single exported sample at a predetermined frequency.

    Scoring never re-selects a frequency inside a window: a missing or duplicated
    sample is an error, not a reason to take a neighbour.
    """
    hits = [i for i, fv in enumerate(freqs) if abs(float(fv) - float(target_ghz)) <= tol_ghz]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one exported sample at {target_ghz} GHz, found {len(hits)}")
    return hits[0]


def longest_contiguous_span(
    freqs: Any, ok: Any, *, containing_ghz: float | None = None
) -> tuple[float, float, float]:
    """(width, lo, hi) in the unit of freqs for the longest run of adjacent passing samples.

    Samples must be in ascending frequency order. A run is broken by any failing
    sample, so disjoint passing intervals are never merged. With containing_ghz the
    run must include that frequency; the result is zero when that sample fails.
    """
    fl = [float(v) for v in freqs]
    flags = [bool(v) for v in ok]
    if len(fl) != len(flags):
        raise ValueError("freqs and ok must have equal length")
    if any(b <= a for a, b in zip(fl, fl[1:])):
        raise ValueError("freqs must be strictly ascending")
    best = (0.0, 0.0, 0.0)
    start = None
    for i, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            lo, hi = fl[start], fl[i - 1]
            inside = containing_ghz is None or lo - 1e-9 <= float(containing_ghz) <= hi + 1e-9
            if inside and hi - lo > best[0]:
                best = (hi - lo, lo, hi)
            start = None
    return best


def _update_metrics(final: Path, metrics: dict[str, Any]) -> None:
    hf.write_json(final / "metrics.json", metrics)
    ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
    ev["metrics"] = metrics
    hf.write_json(final / "evidence.json", ev)


def _passband_split_dip_db(
    f: Any,
    s_db: list[float],
    lo_ghz: float,
    hi_ghz: float,
    peak_floor_db: float = -6.0,
) -> tuple[float, float]:
    """Detect overcoupled double-hump splitting and return the in-band dip depth (dB)."""
    idxs = [i for i, fv in enumerate(f) if lo_ghz - 1e-7 <= float(fv) <= hi_ghz + 1e-7]
    if len(idxs) < 3:
        return 0.0, 0.5 * (lo_ghz + hi_ghz)
    peaks = [
        i
        for i in idxs[1:-1]
        if s_db[i] >= s_db[i - 1] and s_db[i] >= s_db[i + 1] and s_db[i] >= peak_floor_db
    ]
    if len(peaks) >= 2:
        p_lo, p_hi = peaks[0], peaks[-1]
        valley_i = min(range(p_lo, p_hi + 1), key=lambda i: s_db[i])
        dip = max(0.0, max(s_db[p_lo], s_db[p_hi]) - s_db[valley_i])
        return float(dip), float(f[valley_i])
    i_best = max(idxs, key=lambda i: s_db[i])
    return 0.0, float(f[i_best])


def dry_check_layout(
    layout: dict[str, Any],
    *,
    expect_connected: bool = True,
    expected_islands: int | None = None,
    case_id: str = "layout",
) -> dict[str, Any]:
    """Validate geometric sanity of a 2D planar/SIW layout using Shapely before launching HFSS."""
    shapes = []
    for x0, y0, dx, dy in layout.get("rects", []):
        if dx <= 0 or dy <= 0:
            raise ValueError(f"{case_id}: degenerate rect {(x0, y0, dx, dy)}")
        rx0, ry0 = round(float(x0), 6), round(float(y0), 6)
        rx1, ry1 = round(float(x0) + float(dx), 6), round(float(y0) + float(dy), 6)
        shapes.append(box(rx0, ry0, rx1, ry1))
    for pts in layout.get("polygons", []):
        p = Polygon([(round(float(x), 6), round(float(y), 6)) for x, y in pts])
        if not p.is_valid or p.area <= 1e-6:
            raise ValueError(f"{case_id}: invalid or self-intersecting polygon (area={p.area})")
        shapes.append(p)
    copper = unary_union(shapes)
    if expect_connected and copper.geom_type != "Polygon":
        buffered = unary_union([s.buffer(1e-6, join_style=2) for s in shapes])
        if buffered.geom_type == "Polygon":
            copper = buffered.buffer(-1e-6, join_style=2)
        else:
            geoms = list(getattr(copper, "geoms", [copper]))
            min_gap = min(
                geoms[i].distance(geoms[j])
                for i in range(len(geoms))
                for j in range(i + 1, len(geoms))
            ) if len(geoms) > 1 else 0.0
            bboxes = [tuple(round(v, 4) for v in g.bounds) for g in geoms[:4]]
            raise ValueError(
                f"{case_id}: expected 1 connected copper Polygon, got {copper.geom_type} "
                f"(islands={len(geoms)}, min_gap_mm={min_gap:.4f}, bboxes={bboxes})"
            )
    n_islands = 1 if copper.geom_type == "Polygon" else len(copper.geoms)
    if expected_islands is not None and n_islands != expected_islands:
        raise ValueError(f"{case_id}: expected {expected_islands} copper islands, got {n_islands}")

    xmin, ymin, xmax, ymax = (float(v) for v in layout["board_mm"])
    cminx, cminy, cmaxx, cmaxy = copper.bounds
    if cminx < xmin - 1e-6 or cminy < ymin - 1e-6 or cmaxx > xmax + 1e-6 or cmaxy > ymax + 1e-6:
        raise ValueError(f"{case_id}: copper bounds {copper.bounds} exceed board {layout['board_mm']}")

    for res in layout.get("resistors", []):
        rbox = box(float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"]))
        inter = copper.intersection(rbox)
        if inter.is_empty or inter.area <= 1e-3:
            raise ValueError(f"{case_id}: resistor {res['name']} has no copper pad overlap")
        if inter.geom_type == "Polygon":
            # A valid resistor spans an open gap and hits TWO disjoint pad faces!
            raise ValueError(f"{case_id}: resistor {res['name']} copper overlap is 1 polygon (shorted gap?)")

    for port in layout.get("ports", []):
        axis = str(port.get("axis", "X")).upper()
        px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
        if axis == "X" and not (math.isclose(px, xmin, abs_tol=1e-4) or math.isclose(px, xmax, abs_tol=1e-4)):
            raise ValueError(f"{case_id}: port {port['name']} x={px} not flush with board")
        if axis == "Y" and not (math.isclose(py, ymin, abs_tol=1e-4) or math.isclose(py, ymax, abs_tol=1e-4)):
            raise ValueError(f"{case_id}: port {port['name']} y={py} not flush with board")
        if pw <= 0:
            raise ValueError(f"{case_id}: non-positive port width {pw}")

    return {"case_id": case_id, "copper_area_mm2": round(copper.area, 4), "geom_type": copper.geom_type, "ok": True}


def _run_candidates_v4(
    case_id: str,
    family_id: str,
    topology: str,
    design_name: str,
    layout_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    var_meta: dict[str, dict[str, str]],
    freq_cfg: tuple[float, float, float, int],
    cands: list[dict[str, Any]],
    eval_fn: Callable[..., dict[str, Any]],
    n_ports: int,
    *,
    substrate: SubstrateSpec | None = None,
    grid_mm: float | None = 0.1,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    adaptive_freqs_ghz: list[float] | None = None,
    solve_farfield: bool = False,
    solve_cp_farfield: bool = False,
    rad_sweep_cfg: tuple[float, float, int] | None = None,
    sweep_type: str = "Interpolating",
    custom_3d_builder: Callable[..., dict[str, Any]] | None = None,
    airbox_margin_xy_mm: float = 35.0,
    airbox_margin_z_mm: float = 35.0,
    farfield_phi_step_deg: int = 5,
    farfield_theta_step_deg: int = 5,
    farfield_sources: dict[str, tuple[str, str]] | None = None,
    archive_root: Path = ARCHIVE_V4,
    work_root: Path | None = None,
    force_resolve: bool = False,
    touchstone_renormalize: bool = True,
) -> dict[str, Any]:
    sub = substrate or SUBSTRATE_PRESETS["RO4350B_0762"]
    meta = {
        "case_id": case_id,
        "family_id": family_id,
        "topology": topology,
        "design_name": design_name,
        "n_ports": n_ports,
        "center_ghz": freq_cfg[0],
        "start_ghz": freq_cfg[1],
        "stop_ghz": freq_cfg[2],
        "points": freq_cfg[3],
        "airbox_margin_xy_mm": airbox_margin_xy_mm,
        "airbox_margin_z_mm": airbox_margin_z_mm,
        "farfield_phi_step_deg": farfield_phi_step_deg,
        "farfield_theta_step_deg": farfield_theta_step_deg,
        "farfield_sources": farfield_sources,
    }
    ts_name = f"native.s{n_ports}p"
    best: dict[str, Any] | None = None
    best_cand: dict[str, Any] | None = None
    for idx, cand in enumerate(cands):
        final = build_and_solve_parametric_v4(
            layout_fn,
            cand,
            var_meta,
            meta,
            substrate=sub,
            grid_mm=grid_mm,
            max_delta_s=max_delta_s,
            max_passes=max_passes,
            adaptive_freqs_ghz=adaptive_freqs_ghz,
            solve_farfield=solve_farfield,
            solve_cp_farfield=solve_cp_farfield,
            rad_sweep_cfg=rad_sweep_cfg,
            sweep_type=sweep_type,
            custom_3d_builder=custom_3d_builder,
            archive_root=archive_root,
            work_root=work_root,
            force_resolve=force_resolve,
            touchstone_renormalize=touchstone_renormalize,
        )
        ts = parse_touchstone(final / ts_name, n_ports=n_ports)
        if solve_farfield or solve_cp_farfield:
            ff = json.loads((final / "far_field_summary.json").read_text(encoding="utf-8-sig"))
            m = eval_fn(ts, ff)
        else:
            m = eval_fn(ts)
        _update_metrics(final, m)
        rec = {
            "case_id": case_id,
            "family_id": family_id,
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "extra": m.get("extra"),
            "candidate_index": idx,
            "params": cand,
            "archive": str(final),
        }
        if best is None or rec["pvs"] > best["pvs"]:
            best = rec
            best_cand = cand
        if rec["passed"]:
            break
    if best is not None and not best["passed"] and best_cand is not None and len(cands) > 1:
        final = build_and_solve_parametric_v4(
            layout_fn,
            best_cand,
            var_meta,
            meta,
            substrate=sub,
            grid_mm=grid_mm,
            max_delta_s=max_delta_s,
            max_passes=max_passes,
            adaptive_freqs_ghz=adaptive_freqs_ghz,
            solve_farfield=solve_farfield,
            solve_cp_farfield=solve_cp_farfield,
            rad_sweep_cfg=rad_sweep_cfg,
            sweep_type=sweep_type,
            custom_3d_builder=custom_3d_builder,
            archive_root=archive_root,
            work_root=work_root,
            force_resolve=force_resolve,
            touchstone_renormalize=touchstone_renormalize,
        )
        ts = parse_touchstone(final / ts_name, n_ports=n_ports)
        if solve_farfield or solve_cp_farfield:
            ff = json.loads((final / "far_field_summary.json").read_text(encoding="utf-8-sig"))
            _update_metrics(final, eval_fn(ts, ff))
        else:
            _update_metrics(final, eval_fn(ts))
    assert best is not None
    return best
