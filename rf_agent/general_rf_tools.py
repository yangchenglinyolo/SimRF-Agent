"""General-purpose, read-only RF sizing, layout preflight, circuit prescreen, and HFSS Touchstone diagnosis."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from .coupled_line import _coupled_ze_zo, _eeff_single, _z0_single
from .evidence_reliability import parse_touchstone, sha256_file
from . import layout_circuit_25d
from .rf_metrics import evaluate_s_bands, to_db, wrap_deg_180

_C_MM_GHZ = 299.792458
_CIRCUIT_DISCLAIMER = "电路级预测，未经 HFSS 验证"
_EXTRAP_DISCLAIMER = "外推预测，未经 HFSS 验证"
GENERAL_RF_TOOL_SET = ("rf_design_assist",)


def _snap(value: float, grid_mm: float = 0.1) -> float:
    return round(round(float(value) / grid_mm) * grid_mm, 6)


def _on_grid(value: float, grid_mm: float = 0.1, tol_mm: float = 1e-5) -> bool:
    snapped = round(float(value) / grid_mm) * grid_mm
    return abs(float(value) - snapped) <= tol_mm


def _effective_u_thickness(u: float, er: float, copper_mm: float, h_mm: float) -> float:
    """Apply consistent Hammerstad-Jensen finite conductor thickness width correction."""
    if copper_mm <= 0.0:
        return max(u, 1e-4)
    t_over_h = copper_mm / h_mm
    arg = math.sqrt(6.517 * max(u, 1e-4))
    coth_sq = (1.0 / math.tanh(min(arg, 20.0))) ** 2
    du1 = (t_over_h / math.pi) * math.log(1.0 + 4.0 * math.e / (t_over_h * coth_sq))
    du = 0.5 * du1 * (1.0 + 1.0 / math.cosh(math.sqrt(max(er - 1.0, 0.0))))
    return max(u + du, 1e-4)


def _kj_eps_eff(u: float, er: float, freq_ghz: float, h_mm: float, eeff0: float) -> tuple[float, bool]:
    """Compute Kirschning-Jansen (1982) dispersive effective permittivity and range flag."""
    fn = max(float(freq_ghz), 0.0) * (float(h_mm) / 10.0)  # f[GHz] * h[cm]
    in_range = (0.1 <= u <= 100.0) and (1.0 <= er <= 20.0) and (fn <= 1.3)
    if fn <= 1e-12:
        return eeff0, in_range
    p1 = (
        0.27488
        + (0.6315 + 0.525 / ((1.0 + 0.157 * fn) ** 20)) * u
        - 0.065683 * math.exp(-8.7513 * u)
    )
    p2 = 0.33622 * (1.0 - math.exp(-0.03442 * er))
    p3 = 0.0363 * math.exp(-4.6 * u) * (1.0 - math.exp(-((fn / 3.87) ** 4.97)))
    p4 = 1.0 + 2.751 * (1.0 - math.exp(-((er / 15.916) ** 8)))
    p = max(0.0, p1 * p2 * (((0.1844 + p3 * p4) * 10.0 * fn) ** 1.5763))
    return float(er - (er - eeff0) / (1.0 + p)), in_range


def _open_end_extension_mm(u: float, er: float, h_mm: float, eeff: float) -> float:
    """Compute Kirschning-Jansen-Koster open-end microstrip fringing extension (mm)."""
    xi1 = (
        0.434907
        * ((eeff ** 0.81 + 0.26) / (eeff ** 0.81 - 0.189))
        * ((u ** 0.8544 + 0.236) / (u ** 0.8544 + 0.87))
    )
    xi2 = 1.0 + (u ** 0.371) / (2.358 * er + 1.0)
    xi3 = 1.0 + (0.5274 * math.atan(0.084 * (u ** (1.9413 / xi2)))) / (eeff ** 0.9236)
    xi4 = 1.0 + 0.0377 * math.atan(0.067 * (u ** 1.456)) * (6.0 - 5.0 * math.exp(0.036 * (1.0 - er)))
    xi5 = 1.0 - 0.218 * math.exp(-7.5 * u)
    return float(h_mm * xi1 * xi3 * xi5 / max(xi4, 1e-9))


def _microstrip_metrics(
    width_mm: float,
    *,
    er: float,
    tand: float,
    h_mm: float,
    copper_mm: float,
    freq_ghz: float,
) -> dict[str, Any]:
    """Compute microstrip impedance, dispersive permittivity, open-end fringing, wavelength, and loss."""
    u_raw = float(width_mm) / float(h_mm)
    if u_raw < 0.05 or u_raw > 100.0:
        raise ValueError(
            f"width_mm/h_mm={u_raw:.4f} outside Kirschning-Jansen supported range [0.1, 100] (hard floor 0.05)"
        )
    u_eff = _effective_u_thickness(u_raw, float(er), float(copper_mm), float(h_mm))
    eeff0 = float(_eeff_single(u_eff, float(er)))
    z0 = float(_z0_single(u_eff, float(er)))
    eeff_f, kj_ok = _kj_eps_eff(u_raw, float(er), float(freq_ghz), float(h_mm), eeff0)
    dl_open = _open_end_extension_mm(u_raw, float(er), float(h_mm), eeff_f)
    lam_g_mm = _C_MM_GHZ / max(float(freq_ghz), 1e-6) / math.sqrt(eeff_f)
    dtheta_open = 360.0 * dl_open / lam_g_mm

    alpha_d = (
        8.685889638
        * (math.pi * float(freq_ghz) / _C_MM_GHZ)
        * (float(er) * (eeff_f - 1.0) * float(tand))
        / max((float(er) - 1.0) * math.sqrt(eeff_f), 1e-9)
    )
    rs = math.sqrt(math.pi * max(float(freq_ghz), 1e-6) * 1e9 * 4e-7 * math.pi / 5.8e7)
    alpha_c = 8.685889638 * rs / max(z0 * float(width_mm), 1e-6)

    warnings: list[str] = []
    if float(width_mm) < 0.2 - 1e-9:
        warnings.append(f"width_mm={width_mm:.4f} is below standard 0.2 mm minimum trace rule")
    if not kj_ok:
        warnings.append("valid_range_exceeded: Kirschning-Jansen dispersion outside 0.1<=W/h<=100 or f*h<=13 GHz*mm")

    return {
        "width_mm": round(float(width_mm), 4),
        "z0_ohm": round(z0, 3),
        "z0_model": "quasi_static_hammerstad_jensen_thickness",
        "eps_eff_static": round(eeff0, 4),
        "eps_eff": round(eeff_f, 4),
        "dispersion_model": "kirschning_jansen_1982",
        "valid_range_exceeded": not kj_ok,
        "lambda_g_mm": round(lam_g_mm, 4),
        "quarter_wave_mm": round(lam_g_mm / 4.0, 4),
        "half_wave_mm": round(lam_g_mm / 2.0, 4),
        "open_end_dl_mm": round(dl_open, 4),
        "open_end_dtheta_deg": round(dtheta_open, 2),
        "loss_db_per_mm": round(alpha_d + alpha_c, 5),
        "warnings": warnings,
    }


def _solve_z0_to_w(
    target_z0: float, *, er: float, tand: float, h_mm: float, copper_mm: float, freq_ghz: float, grid_mm: float
) -> dict[str, Any]:
    if not 5.0 <= target_z0 <= 220.0:
        raise ValueError(f"z0_ohm={target_z0} outside physical microstrip range [5, 220] ohm")
    lo, hi = max(0.05 * h_mm, 0.04), min(100.0 * h_mm, 40.0)
    z_at_lo = _z0_single(_effective_u_thickness(lo / h_mm, er, copper_mm, h_mm), er)
    z_at_hi = _z0_single(_effective_u_thickness(hi / h_mm, er, copper_mm, h_mm), er)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        z_mid = _z0_single(_effective_u_thickness(mid / h_mm, er, copper_mm, h_mm), er)
        if z_mid > target_z0:
            lo = mid
        else:
            hi = mid
    w = 0.5 * (lo + hi)
    snapped_w = max(grid_mm, _snap(w, grid_mm))
    warnings: list[str] = []
    if target_z0 > z_at_lo + 0.5 or target_z0 < z_at_hi - 0.5:
        warnings.append(f"target_z0={target_z0} ohm clamped near substrate limit [{z_at_hi:.1f}, {z_at_lo:.1f}] ohm")
    # Also compute explicit W=0.2 mm floor impedance warning if target exceeds W=0.2 mm capability.
    if 0.2 / h_mm >= 0.05:
        z_at_02 = _z0_single(_effective_u_thickness(0.2 / h_mm, er, copper_mm, h_mm), er)
        if target_z0 > z_at_02 + 0.25:
            warnings.append(f"target_z0={target_z0:.1f} ohm exceeds W=0.2 mm limit (~{z_at_02:.1f} ohm)")
    cont = _microstrip_metrics(w, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=freq_ghz)
    snap = _microstrip_metrics(snapped_w, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=freq_ghz)
    if warnings:
        cont["warnings"] = list(dict.fromkeys(cont["warnings"] + warnings))
    return {"continuous": cont, "snapped": snap}


def _solve_w_to_z0(
    width_mm: float, *, er: float, tand: float, h_mm: float, copper_mm: float, freq_ghz: float, grid_mm: float
) -> dict[str, Any]:
    w = float(width_mm)
    snapped_w = max(grid_mm, _snap(w, grid_mm))
    return {
        "continuous": _microstrip_metrics(w, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=freq_ghz),
        "snapped": _microstrip_metrics(snapped_w, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=freq_ghz),
    }


def _stub_table(
    width_mm: float,
    length_mm: float,
    freqs_ghz: list[float],
    *,
    er: float,
    tand: float,
    h_mm: float,
    copper_mm: float,
) -> list[dict[str, Any]]:
    if len(freqs_ghz) > 32:
        raise ValueError("freqs_ghz for multi-frequency stub table must have <= 32 entries")
    rows: list[dict[str, Any]] = []
    for fg in freqs_ghz:
        m = _microstrip_metrics(width_mm, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=float(fg))
        lam = m["lambda_g_mm"]
        z0 = m["z0_ohm"]
        l_open_eff = float(length_mm) + m["open_end_dl_mm"]
        bl_open = 2.0 * math.pi * l_open_eff / lam
        bl_short = 2.0 * math.pi * float(length_mm) / lam

        if abs(math.sin(bl_open)) < 1e-4:
            open_stub = {"status": "OPEN_LIMIT", "x_ohm": None}
        elif abs(math.cos(bl_open)) < 1e-4:
            open_stub = {"status": "SHORT_LIMIT", "x_ohm": 0.0}
        else:
            open_stub = {"status": "OK", "x_ohm": round(-z0 / math.tan(bl_open), 2)}

        if abs(math.cos(bl_short)) < 1e-4:
            short_stub = {"status": "OPEN_LIMIT", "x_ohm": None}
        elif abs(math.sin(bl_short)) < 1e-4:
            short_stub = {"status": "SHORT_LIMIT", "x_ohm": 0.0}
        else:
            short_stub = {"status": "OK", "x_ohm": round(z0 * math.tan(bl_short), 2)}

        rows.append({
            "freq_ghz": round(float(fg), 5),
            "eps_eff": m["eps_eff"],
            "theta_phys_deg": round(360.0 * float(length_mm) / lam, 2),
            "theta_open_eff_deg": round(360.0 * l_open_eff / lam, 2),
            "open_stub": open_stub,
            "short_stub": short_stub,
        })
    return rows


def microstrip_calc(args: dict[str, Any]) -> dict[str, Any]:
    """Calculate single, batch, multi-frequency stub, or edge-coupled microstrip properties."""
    er = float(args.get("er", 3.66))
    tand = float(args.get("tand", 0.0037))
    h_mm = float(args.get("h_mm", args.get("height_mm", 0.762)))
    copper_mm = float(args.get("copper_mm", args.get("copper_thickness_mm", args.get("t_mm", 0.035))))
    freq_ghz = float(args.get("freq_ghz", 3.5))
    grid_mm = float(args.get("grid_mm", 0.1))

    if er < 1.0 or h_mm <= 0.0 or grid_mm <= 0.0:
        raise ValueError("Require er >= 1.0, h_mm > 0, grid_mm > 0")

    if "mode" in args:
        mode = str(args["mode"])
    elif "z0e_ohm" in args or "z0o_ohm" in args:
        mode = "coupled_ze_zo"
    elif "length_mm" in args and "freqs_ghz" in args and ("width_mm" in args or "z0_ohm" in args):
        mode = "stub_multifreq"
    elif ("width_mm" in args or "widths_mm" in args) and "z0_ohm" not in args:
        mode = "w_to_z0"
    else:
        mode = "z0_to_w"

    kw = dict(er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm, freq_ghz=freq_ghz, grid_mm=grid_mm)
    has_batch_z0 = isinstance(args.get("z0_ohm"), (list, tuple))
    has_batch_w = "widths_mm" in args or isinstance(args.get("width_mm"), (list, tuple))
    if mode != "stub_multifreq" and (has_batch_z0 or has_batch_w):
        z_raw = args.get("z0_ohm")
        w_raw = args.get("widths_mm", args.get("width_mm"))
        z_list = list(z_raw) if isinstance(z_raw, (list, tuple)) else ([z_raw] if z_raw is not None else [])
        w_list = list(w_raw) if isinstance(w_raw, (list, tuple)) else ([w_raw] if w_raw is not None else [])
        items: list[dict[str, Any]] = []
        for z in z_list:
            items.append({"query": {"z0_ohm": float(z)}, **_solve_z0_to_w(float(z), **kw)})
        for w in w_list:
            items.append({"query": {"width_mm": float(w)}, **_solve_w_to_z0(float(w), **kw)})
        if not items:
            raise ValueError("Provide non-empty z0_ohm or width_mm/widths_mm list")
        return {"status": "CANDIDATE", "mode": "batch", "disclaimer": _CIRCUIT_DISCLAIMER, "items": items}

    if mode == "stub_multifreq":
        length_mm = float(args["length_mm"])
        freqs = [float(x) for x in args["freqs_ghz"]]
        if not freqs:
            raise ValueError("freqs_ghz must be non-empty")
        if "width_mm" in args:
            w_solve = _solve_w_to_z0(float(args["width_mm"]), **kw)
        elif "z0_ohm" in args:
            w_solve = _solve_z0_to_w(float(args["z0_ohm"]), **kw)
        else:
            raise ValueError("stub_multifreq requires width_mm or z0_ohm alongside length_mm and freqs_ghz")
        w_used = float(w_solve["snapped"]["width_mm"])
        return {
            "status": "CANDIDATE",
            "mode": "stub_multifreq",
            "disclaimer": _CIRCUIT_DISCLAIMER,
            "length_mm": length_mm,
            "open_end_dl_mm": w_solve["snapped"]["open_end_dl_mm"],
            "l_eff_open_formula": "length_mm + open_end_dl_mm",
            "snapped": w_solve["snapped"],
            "table": _stub_table(w_used, length_mm, freqs, er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm),
        }

    if mode == "w_to_z0":
        w_val = args.get("width_mm")
        if w_val is None:
            raise ValueError("mode='w_to_z0' requires width_mm (or widths_mm)")
        out = {"status": "CANDIDATE", "mode": mode, "disclaimer": _CIRCUIT_DISCLAIMER, **_solve_w_to_z0(float(w_val), **kw)}
        if "length_mm" in args and "freqs_ghz" in args:
            out["stub_table"] = _stub_table(
                float(out["snapped"]["width_mm"]),
                float(args["length_mm"]),
                [float(x) for x in args["freqs_ghz"]],
                er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm,
            )
        return out

    if mode == "z0_to_w":
        z_val = args.get("z0_ohm")
        if z_val is None:
            raise ValueError("mode='z0_to_w' requires z0_ohm (number or list)")
        out = {"status": "CANDIDATE", "mode": mode, "disclaimer": _CIRCUIT_DISCLAIMER, **_solve_z0_to_w(float(z_val), **kw)}
        if "length_mm" in args and "freqs_ghz" in args:
            out["stub_table"] = _stub_table(
                float(out["snapped"]["width_mm"]),
                float(args["length_mm"]),
                [float(x) for x in args["freqs_ghz"]],
                er=er, tand=tand, h_mm=h_mm, copper_mm=copper_mm,
            )
        return out

    if mode == "coupled_ze_zo":
        ze_t = float(args["z0e_ohm"])
        zo_t = float(args["z0o_ohm"])
        if ze_t <= zo_t:
            raise ValueError("z0e_ohm must be strictly greater than z0o_ohm")
        min_gap = float(args.get("min_gap_mm", 0.1))
        min_w = float(args.get("min_width_mm", 0.1))
        w_grid = np.round(np.arange(max(min_w, grid_mm), 6.0 + 1e-9, grid_mm), 4)
        s_grid = np.round(np.arange(max(min_gap, grid_mm), 4.0 + 1e-9, grid_mm), 4)
        best = None
        for w in w_grid:
            for s in s_grid:
                ze, zo = _coupled_ze_zo(float(w), float(s), h_mm, er)
                err = (ze - ze_t) ** 2 + (zo - zo_t) ** 2
                if best is None or err < best[0]:
                    best = (err, float(w), float(s), float(ze), float(zo))
        _, w_b, s_b, ze_b, zo_b = best
        eeff0_avg = 0.5 * (_eeff_single(w_b / h_mm, er) + _eeff_single((w_b + s_b) / h_mm, er))
        eeff_avg, _ = _kj_eps_eff(w_b / h_mm, er, freq_ghz, h_mm, eeff0_avg)
        lam_g_mm = _C_MM_GHZ / freq_ghz / math.sqrt(eeff_avg)
        c_db = -20.0 * math.log10(max((ze_t - zo_t) / (ze_t + zo_t), 1e-6))
        warnings: list[str] = ["coupled_ze_zo uses quasi-static Garg/Bahl even/odd model (zero copper thickness)"]
        if w_b < 0.2 - 1e-9 or s_b < 0.2 - 1e-9:
            warnings.append("snapped width_mm or gap_mm < 0.2 mm (tight edge coupling may not meet 0.2 mm fabrication rule)")
        return {
            "status": "CANDIDATE",
            "mode": mode,
            "target": {"z0e_ohm": ze_t, "z0o_ohm": zo_t, "approx_coupling_db": round(c_db, 2)},
            "disclaimer": _CIRCUIT_DISCLAIMER,
            "warnings": warnings,
            "snapped": {
                "width_mm": _snap(w_b, grid_mm),
                "gap_mm": _snap(s_b, grid_mm),
                "z0e_ohm": round(ze_b, 3),
                "z0o_ohm": round(zo_b, 3),
                "quarter_wave_mm": round(lam_g_mm / 4.0, 4),
                "snapped_quarter_wave_mm": _snap(lam_g_mm / 4.0, grid_mm),
            },
        }

    raise ValueError(f"Unsupported mode: {mode}")


def _span_box(x0: float, y0: float, x1: float, y1: float, w: float, axis_hint: str | None = None) -> tuple[float, float, float, float, str]:
    if abs(y0 - y1) < 1e-7 and abs(x0 - x1) > 1e-7:
        return min(x0, x1), y0 - w / 2.0, max(x0, x1), y0 + w / 2.0, "X"
    if abs(x0 - x1) < 1e-7 and abs(y0 - y1) > 1e-7:
        return x0 - w / 2.0, min(y0, y1), x0 + w / 2.0, max(y0, y1), "Y"
    if abs(x1 - x0) > 1e-7 and abs(y1 - y0) > 1e-7:
        axis = str(axis_hint or ("X" if abs(x1 - x0) >= abs(y1 - y0) else "Y")).upper()
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), axis
    raise ValueError("Degenerate zero-length lumped element")


def _element_box(elem: dict[str, Any], default_w: float = 0.4) -> tuple[float, float, float, float, str]:
    w = float(elem.get("width_mm", elem.get("pad_width_mm", default_w)))
    if all(k in elem for k in ("x0", "y0", "x1", "y1")):
        return _span_box(float(elem["x0"]), float(elem["y0"]), float(elem["x1"]), float(elem["y1"]), w, elem.get("axis"))
    if all(k in elem for k in ("x1", "y1", "x2", "y2")):
        return _span_box(float(elem["x1"]), float(elem["y1"]), float(elem["x2"]), float(elem["y2"]), w, elem.get("axis"))
    if "x" in elem and (("y0" in elem and "y1" in elem) or ("y1" in elem and "y2" in elem)):
        y0 = float(elem["y0"] if "y0" in elem else elem["y1"])
        y1 = float(elem["y1"] if "y0" in elem else elem["y2"])
        return _span_box(float(elem["x"]), y0, float(elem["x"]), y1, w, "Y")
    if "y" in elem and (("x0" in elem and "x1" in elem) or ("x1" in elem and "x2" in elem)):
        x0 = float(elem["x0"] if "x0" in elem else elem["x1"])
        x1 = float(elem["x1"] if "x0" in elem else elem["x2"])
        return _span_box(x0, float(elem["y"]), x1, float(elem["y"]), w, "X")
    pts = elem.get("ends") or ([elem["p1"], elem["p2"]] if ("p1" in elem and "p2" in elem) else [])
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        return _span_box(float(x0), float(y0), float(x1), float(y1), w, elem.get("axis"))
    raise ValueError(f"Lumped element must specify x0/y0/x1/y1 or axis-aligned ends: {elem.get('name')}")


def _add_hint(
    hints: list[dict[str, Any]],
    code: str,
    target: str,
    measured: Any,
    required: Any,
    suggested_fix: Any,
    *,
    may_conflict: bool = False,
) -> None:
    hints.append({
        "code": code,
        "target": target,
        "measured": measured,
        "required": required,
        "suggested_fix": suggested_fix,
        "may_conflict": may_conflict,
    })


def _uf_find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _uf_union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _uf_find(parent, a), _uf_find(parent, b)
    if ra != rb:
        parent[rb] = ra


def layout_preflight(args: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic Shapely preflight checks with machine-readable fix_hints (never mutates JSON)."""
    if args.get("components") and not (args.get("traces") or args.get("polygons")):
        from rf_agent.modeling.compiler_2d import compile_planar_graph

        compiled = compile_planar_graph(args)
        args = {**args, **compiled.legacy_layout}

    raw_board = [float(v) for v in args["board_mm"]]
    board = [0.0, 0.0, raw_board[0], raw_board[1]] if len(raw_board) == 2 else raw_board
    if len(board) != 4 or board[2] <= board[0] or board[3] <= board[1]:
        raise ValueError("board_mm must be [xmin, ymin, xmax, ymax] or [w, h] with xmax > xmin and ymax > ymin")
    bx0, by0, bx1, by1 = board
    grid_mm = float(args.get("grid_mm", 0.1))
    min_gap_mm = float(args.get("min_gap_mm", 0.2))
    issues: list[str] = []
    warnings: list[str] = []
    hints: list[dict[str, Any]] = []

    polys = []
    trace_polys: list[tuple[str, Any]] = []
    trace_endpoints: list[tuple[Any, list[tuple[float, float]]]] = []
    for idx, tr in enumerate(args.get("traces") or []):
        name = str(tr.get("name", f"trace_{idx}"))
        w = float(tr["width_mm"])
        pts = [[float(c) for c in pt] for pt in tr["points"]]
        if len(pts) < 2:
            issues.append(f"trace {name} needs at least 2 points")
            _add_hint(hints, "TRACE_TOO_FEW_POINTS", name, len(pts), ">=2", "provide >=2 [x,y] points")
            continue
        if not _on_grid(w, grid_mm):
            issues.append(f"trace {name} has off-grid coordinates or width (grid={grid_mm} mm)")
            _add_hint(hints, "OFF_GRID_WIDTH", name, w, f"multiple of {grid_mm}", _snap(w, grid_mm), may_conflict=True)
        off_pts = [[_snap(pt[0], grid_mm), _snap(pt[1], grid_mm)] for pt in pts]
        if any(not _on_grid(c, grid_mm) for pt in pts for c in pt):
            msg = f"trace {name} has off-grid coordinates or width (grid={grid_mm} mm)"
            if msg not in issues:
                issues.append(msg)
            _add_hint(hints, "OFF_GRID_COORD", name, pts, f"multiple of {grid_mm}", off_pts, may_conflict=True)
        if w < min_gap_mm - 1e-6:
            issues.append(f"trace {name} width {w} mm is below min_gap_mm {min_gap_mm} mm")
            _add_hint(hints, "MIN_WIDTH_VIOLATION", name, w, f">={min_gap_mm}", max(min_gap_mm, _snap(w, grid_mm)), may_conflict=True)
        poly = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2)
        polys.append(poly)
        trace_polys.append((name, poly))
        trace_endpoints.append((poly, [(pts[0][0], pts[0][1]), (pts[-1][0], pts[-1][1])]))

    for idx, pcoords in enumerate(args.get("polygons") or []):
        poly = Polygon(pcoords)
        if poly.is_valid and poly.area > 1e-6:
            polys.append(poly)
            trace_polys.append((f"poly_{idx}", poly))

    vias_checked = 0
    via_records: list[tuple[str, float, float]] = []
    via_meta: list[dict[str, Any]] = []
    for idx, v in enumerate(args.get("vias") or []):
        vname = str(v.get("name", f"via_{idx}"))
        vx, vy = float(v["x"]), float(v["y"])
        role = str(v.get("role", "")).lower().strip()
        drill_raw = v.get("drill_mm")
        drill_d = float(drill_raw) if drill_raw is not None else 0.3
        explicit_pad_raw = v.get("pad_diameter_mm", v.get("pad_mm"))
        pad_d = float(explicit_pad_raw) if explicit_pad_raw is not None else drill_d
        if not (_on_grid(vx, grid_mm) and _on_grid(vy, grid_mm)):
            issues.append(f"via {vname} center ({vx}, {vy}) is off {grid_mm} mm grid")
            _add_hint(hints, "OFF_GRID_COORD", vname, [vx, vy], f"multiple of {grid_mm}", [_snap(vx, grid_mm), _snap(vy, grid_mm)], may_conflict=True)
        if explicit_pad_raw is not None and drill_raw is not None and pad_d < drill_d + 0.2 - 1e-6:
            issues.append(
                f"via {vname} pad diameter {pad_d:.2f} mm < drill {drill_d:.2f} + 0.20 mm (annular ring < 0.10 mm)"
            )
            _add_hint(
                hints,
                "VIA_ANNULAR_RING_VIOLATION",
                vname,
                {"pad_mm": round(pad_d, 3), "drill_mm": round(drill_d, 3)},
                f"pad_mm >= {drill_d + 0.2:.2f} (annular ring >= 0.10 mm)",
                round(_snap(drill_d + 0.2, grid_mm), 3),
                may_conflict=True,
            )
        if role not in ("gnd_stitch", "shield", "fence"):
            polys.append(Point(vx, vy).buffer(pad_d / 2.0, quad_segs=16))
        via_records.append((vname, vx, vy))
        via_meta.append({"name": vname, "x": vx, "y": vy, "drill_mm": drill_d, "pad_mm": pad_d, "role": role})
        vias_checked += 1

    if not polys:
        return {"passed": False, "issues": issues + ["No valid copper traces provided"], "warnings": warnings, "fix_hints": hints, "metrics": {}}

    cu = unary_union(polys)
    if not cu.is_valid:
        issues.append("Combined copper geometry is invalid")
        _add_hint(hints, "INVALID_COPPER_GEOM", "top_copper", "invalid", "valid polygon", "remove self-intersections")
    if not box(bx0, by0, bx1, by1).buffer(1e-7).covers(cu):
        issues.append("Copper extends outside board_mm")
        _add_hint(hints, "OUT_OF_BOARD", "top_copper", [round(c, 3) for c in cu.bounds], [bx0, by0, bx1, by1], "clip or move traces inside board_mm")

    geoms = list(cu.geoms) if hasattr(cu, "geoms") else [cu]
    island_bboxes = [[round(c, 3) for c in g.bounds] for g in geoms]
    actual_min_gap = None
    if len(geoms) > 1:
        best_pair: tuple[float, int, int] | None = None
        for i in range(len(geoms)):
            for j in range(i + 1, len(geoms)):
                d = float(geoms[i].distance(geoms[j]))
                if best_pair is None or d < best_pair[0]:
                    best_pair = (d, i, j)
        actual_min_gap = best_pair[0]
        if actual_min_gap < min_gap_mm - 1e-6:
            issues.append(f"Minimum gap between isolated copper nets is {actual_min_gap:.4f} mm < {min_gap_mm} mm")
            i, j = best_pair[1], best_pair[2]
            names_i = [nm for nm, tp in trace_polys if tp.intersects(geoms[i])]
            names_j = [nm for nm, tp in trace_polys if tp.intersects(geoms[j])]
            _add_hint(
                hints, "MIN_GAP_VIOLATION",
                f"island_{i}<->island_{j}",
                round(actual_min_gap, 4), f">={min_gap_mm}",
                {"increase_gap_by_mm": _snap(min_gap_mm - actual_min_gap, grid_mm), "traces_a": names_i[:4], "traces_b": names_j[:4]},
                may_conflict=True,
            )

    port_island_idx: dict[str, int] = {}
    for p in args.get("ports") or []:
        pname = str(p.get("name", "port"))
        raw_axis = str(p.get("axis", "X")).upper()
        axis_norm = raw_axis.lstrip("+-").rstrip("+-")
        px, py = float(p["x"]), float(p["y"])
        pw = float(p.get("width", 1.6))
        if raw_axis not in ("X", "Y"):
            issues.append(f"Port {pname} has unsupported axis {raw_axis}")
            sugg = axis_norm if axis_norm in ("X", "Y") else ("X" if min(abs(px - bx0), abs(px - bx1)) <= min(abs(py - by0), abs(py - by1)) else "Y")
            _add_hint(hints, "UNSUPPORTED_PORT_AXIS", pname, raw_axis, "X or Y", sugg)
            continue
        if raw_axis == "X":
            on_edge = math.isclose(px, bx0, abs_tol=1e-5) or math.isclose(px, bx1, abs_tol=1e-5)
            flush_coord = bx0 if abs(px - bx0) <= abs(px - bx1) else bx1
            span = LineString([(px, py - pw / 2.0), (px, py + pw / 2.0)])
        else:
            on_edge = math.isclose(py, by0, abs_tol=1e-5) or math.isclose(py, by1, abs_tol=1e-5)
            flush_coord = by0 if abs(py - by0) <= abs(py - by1) else by1
            span = LineString([(px - pw / 2.0, py), (px + pw / 2.0, py)])
        if not on_edge:
            issues.append(f"Port {pname} at ({px}, {py}) is not flush with board_mm edge")
            sugg_xy = [flush_coord, py] if raw_axis == "X" else [px, flush_coord]
            _add_hint(hints, "PORT_NOT_FLUSH", pname, [px, py], f"{raw_axis} on board edge", sugg_xy, may_conflict=True)
        span_buf = span.buffer(1e-5)
        for isl_i, g in enumerate(geoms):
            if g.intersects(span_buf):
                port_island_idx[pname] = isl_i
                break
        if not cu.buffer(1e-6).covers(span):
            issues.append(f"Port {pname} span width {pw} mm is not fully covered by top copper")
            _add_hint(hints, "PORT_UNCOVERED", pname, {"pos": [px, py], "width": pw}, "covered by top copper", "extend port trace to board edge at matching width")
        sub_dict = args.get("substrate")
        if (
            isinstance(sub_dict, dict)
            and p.get("impedance") is not None
            and str(p.get("type", "lumped")).lower() in ("lumped", "sma")
            and pw > 0.0
        ):
            sub_er = float(sub_dict.get("er", 3.66))
            sub_tand = float(sub_dict.get("tand", 0.0037))
            sub_h = float(sub_dict.get("height_mm", sub_dict.get("h_mm", 0.762)))
            sub_t = float(sub_dict.get("copper_thickness_mm", sub_dict.get("t_mm", 0.035)))
            z_port = float(p["impedance"])
            if sub_er >= 1.0 and sub_h > 0.0 and z_port > 0.0:
                z_est = float(
                    _microstrip_metrics(pw, er=sub_er, tand=sub_tand, h_mm=sub_h, copper_mm=sub_t, freq_ghz=3.0)["z0_ohm"]
                )
                if abs(z_est - z_port) / max(z_port, 1.0) > 0.28:
                    w_sugg = float(
                        _solve_z0_to_w(
                            z_port, er=sub_er, tand=sub_tand, h_mm=sub_h, copper_mm=sub_t, freq_ghz=3.0, grid_mm=grid_mm
                        )["snapped"]["width_mm"]
                    )
                    issues.append(
                        f"Port {pname} width {pw:.2f} mm implies Z0~{z_est:.1f} ohm "
                        f"(>28% mismatch vs declared {z_port:.1f} ohm; add a {w_sugg:.1f} mm feedline)"
                    )
                    _add_hint(
                        hints,
                        "PORT_IMPEDANCE_WIDTH_MISMATCH",
                        pname,
                        {"width_mm": pw, "estimated_z0_ohm": round(z_est, 1), "declared_impedance_ohm": z_port},
                        f"feedline width ~{w_sugg:.1f} mm for {z_port:g} ohm",
                        {
                            "suggested_width_mm": w_sugg,
                            "suggested_action": f"add a {w_sugg:.1f} mm {z_port:g} ohm microstrip launch/feedline at {pname}",
                        },
                        may_conflict=True,
                    )

    dc_parent = list(range(len(geoms)))
    raw_resistors = list(args.get("resistors") or [])
    res_ids = {id(r) for r in raw_resistors}
    lumped = list(args.get("lumped_elements") or []) + raw_resistors + list(args.get("components") or [])
    for elem in lumped:
        ename = str(elem.get("name", "lumped"))
        is_res = id(elem) in res_ids
        try:
            x0, y0, x1, y1, axis = _element_box(elem)
        except ValueError as exc:
            issues.append(str(exc))
            _add_hint(hints, "LUMPED_BAD_SPEC", ename, elem, "x0,y0,x1,y1", "specify axis-aligned x0,y0,x1,y1")
            continue
        body = box(x0, y0, x1, y1)
        overlap = cu.intersection(body)
        ov_geoms = [
            g for g in (list(overlap.geoms) if hasattr(overlap, "geoms") else [overlap])
            if not g.is_empty and g.area > 1e-7
        ]
        if not ov_geoms:
            issues.append(f"Lumped element {ename} has zero face-overlap area with copper")
            _add_hint(
                hints, "LUMPED_NO_CONTACT", ename, [x0, y0, x1, y1], "overlap >=2 copper pads",
                {
                    "island_bboxes": island_bboxes[:6],
                    "suggested_action": "extend element ends along axis so each end overlaps >=0.1 mm of copper across a >=0.2 mm substrate gap",
                },
            )
            continue
        if len(ov_geoms) < 2:
            issues.append(f"Lumped element {ename} touches only {len(ov_geoms)} copper pad(s) (possible short)")
            _add_hint(
                hints, "LUMPED_SINGLE_PAD_SHORT", ename,
                {"box": [x0, y0, x1, y1], "overlap_pads": len(ov_geoms)},
                "bridge 2 distinct copper pads separated by a substrate gap",
                {
                    "island_bboxes": island_bboxes[:6],
                    "suggested_action": "extend element ends along axis so each end overlaps >=0.1 mm of copper across a >=0.2 mm substrate gap",
                },
            )
            continue
        gap_area = float(body.difference(cu).area)
        if gap_area <= 1e-6:
            issues.append(f"Lumped element {ename} has no substrate gap separating its bridged pads (possible short)")
            _add_hint(
                hints, "LUMPED_NO_GAP_SHORT", ename,
                {"box": [x0, y0, x1, y1], "gap_area_mm2": round(gap_area, 6)},
                "positive substrate gap between bridged pads",
                {"island_bboxes": island_bboxes[:6]},
            )
            continue
        if is_res:
            exposed_frac = gap_area / max(float(body.area), 1e-9)
            if exposed_frac < 0.65:
                warnings.append({
                    "code": "RESISTOR_COPPER_OVERLAP",
                    "target": ename,
                    "exposed_frac": round(exposed_frac, 3),
                    "message": (
                        f"Resistor {ename} exposed_frac={exposed_frac:.3f} (<0.65): HFSS shorts overlapped copper, "
                        f"scaling R_eff ~ {exposed_frac:.2f}x R_nom; shorten sheet to bridge the clear gap with ~0.1-0.2 mm pad overlap."
                    ),
                })
        # Physical EIA SMD footprint & board-edge clearance DFM checks
        from rf_agent.modeling.ir import validate_smd_footprint

        body_len = (x1 - x0) if axis == "X" else (y1 - y0)
        body_w = (y1 - y0) if axis == "X" else (x1 - x0)
        clear_gap = gap_area / max(body_w, 1e-6)
        smd_ok, smd_reasons, smd_match = validate_smd_footprint(
            body_len, body_w, clear_gap, smd_package=elem.get("smd_package")
        )
        if not smd_ok:
            issues.append(
                f"Lumped element {ename} ({body_len:.2f}x{body_w:.2f} mm, gap={clear_gap:.2f} mm) is not a realizable SMD footprint: {'; '.join(smd_reasons)}"
            )
            _add_hint(
                hints,
                "LUMPED_UNREALISTIC_FOOTPRINT",
                ename,
                {"body_mm": [round(body_len, 2), round(body_w, 2)], "clear_gap_mm": round(clear_gap, 2)},
                "standard EIA SMD (0402: 1.0x0.5, 0603: 1.6x0.8, 0805: 2.0x1.25, 1206: 3.2x1.6 mm)",
                {
                    "standard_packages_mm": {"0402": [1.0, 0.5], "0603": [1.6, 0.8], "0805": [2.0, 1.25], "1206": [3.2, 1.6]},
                    "suggested_action": "shrink arm spacing at resistor bridge or add shunt landing pads + output 50-ohm feeds so R bridges a 0.5-1.8 mm gap cleanly",
                },
            )
        edge_clr = min(x0 - bx0, bx1 - x1, y0 - by0, by1 - y1)
        if edge_clr < 0.3 - 1e-6:
            issues.append(
                f"Lumped element {ename} sits within {edge_clr:.2f} mm (<0.30 mm) of board perimeter edge"
            )
            _add_hint(
                hints,
                "LUMPED_EDGE_CLEARANCE",
                ename,
                round(edge_clr, 3),
                ">=0.30 mm from board_mm perimeter",
                "add >=1.0 mm output feedlines or move SMD bridge inboard from board edge",
            )
        elif edge_clr < 1.0 - 1e-6:
            warnings.append({
                "code": "LUMPED_NEAR_BOARD_EDGE",
                "target": ename,
                "edge_clearance_mm": round(edge_clr, 3),
                "message": f"Lumped element {ename} is only {edge_clr:.2f} mm from board perimeter (<1.0 mm launch margin).",
            })
        # Valid lumped bridge across a substrate gap connects its touched islands electrically.
        touched_islands = [idx for idx, g in enumerate(geoms) if not g.intersection(body).is_empty and g.intersection(body).area > 1e-7]
        for ti in touched_islands[1:]:
            _uf_union(dc_parent, touched_islands[0], ti)
        # Verify positive pad overlap length on each bridged pad (>= 0.05 mm with 1e-4 mm binary float tolerance).
        span_w = max((y1 - y0) if axis == "X" else (x1 - x0), 1e-6)
        min_pad_ov = min(float(g.area) / span_w for g in ov_geoms)
        if min_pad_ov < 0.05 - 1e-4:
            if axis == "X":
                sugg_box = [round(max(bx0, _snap(x0 - grid_mm, grid_mm)), 4), round(y0, 4), round(min(bx1, _snap(x1 + grid_mm, grid_mm)), 4), round(y1, 4)]
            else:
                sugg_box = [round(x0, 4), round(max(by0, _snap(y0 - grid_mm, grid_mm)), 4), round(x1, 4), round(min(by1, _snap(y1 + grid_mm, grid_mm)), 4)]
            issues.append(f"Lumped element {ename} pad overlap length {min_pad_ov:.4f} mm < 0.05 mm")
            _add_hint(
                hints, "LUMPED_MIN_OVERLAP", ename, round(min_pad_ov, 4), ">=0.1 mm per pad",
                {"suggested_action": "extend resistor/LC ends by 0.1 mm into each pad", "suggested_box": sugg_box},
            )

    # Port connectivity graph: distinguish open circuits from intentional EM gap coupling (<=1.5 mm).
    em_parent = list(dc_parent)
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            if float(geoms[i].distance(geoms[j])) <= 1.5 + 1e-6:
                _uf_union(em_parent, i, j)
    dc_connected_ports = True
    em_connected_ports = True
    if len(port_island_idx) >= 2:
        ref_port = "P1" if "P1" in port_island_idx else next(iter(port_island_idx))
        ref_dc = _uf_find(dc_parent, port_island_idx[ref_port])
        ref_em = _uf_find(em_parent, port_island_idx[ref_port])
        for pname, p_isl in port_island_idx.items():
            if pname == ref_port:
                continue
            if _uf_find(em_parent, p_isl) != ref_em:
                em_connected_ports = False
                dc_connected_ports = False
                issues.append(
                    f"Port {pname} has no copper, lumped, or EM-proximity (<=1.5 mm) path to {ref_port} (open circuit)"
                )
                _add_hint(
                    hints, "PORT_DISCONNECTED", pname,
                    {"island": p_isl, "ref_port": ref_port, "ref_island": port_island_idx[ref_port]},
                    "connected path via copper, lumped element, or <=1.5 mm coupling gap",
                    "connect isolated island with a trace, lumped bridge, or coupled gap <=1.5 mm",
                )
            elif _uf_find(dc_parent, p_isl) != ref_dc:
                dc_connected_ports = False
                warnings.append(
                    f"Port {pname} is DC-isolated from {ref_port} (relies on EM gap coupling <=1.5 mm); verify intentional"
                )

    # Non-blocking via placement advisory when placed mid-trace far (>1.5 mm) from stub endpoints.
    for vname, vx, vy in via_records:
        vpt = Point(vx, vy)
        intersecting_ends = [pt for tp, ends in trace_endpoints if tp.buffer(1e-5).intersects(vpt) for pt in ends]
        if intersecting_ends and any(tp.covers(vpt) for tp, _ in trace_endpoints):
            min_end_d = min(math.hypot(vx - ex, vy - ey) for ex, ey in intersecting_ends)
            if min_end_d > 1.5:
                warnings.append(
                    f"Via {vname} at ({vx}, {vy}) sits mid-trace (min_end_dist={min_end_d:.2f} mm > 1.5 mm); verify it does not unintentionally short the signal path to ground"
                )

    # Ground-stitching / shield via clearance to signal traces (drill edge clearance >= 0.20 mm)
    cu_traces = unary_union([tp for _, tp in trace_polys]) if trace_polys else None
    if cu_traces is not None:
        for vm in via_meta:
            if vm["role"] not in ("gnd_stitch", "shield", "fence"):
                continue
            vpt = Point(vm["x"], vm["y"])
            if not cu_traces.covers(vpt):
                if cu_traces.intersects(vpt.buffer(vm["drill_mm"] / 2.0 + 0.19)):
                    dist_to_cu = float(cu_traces.distance(vpt)) - vm["drill_mm"] / 2.0
                    issues.append(
                        f"GND via {vm['name']} at ({vm['x']}, {vm['y']}) violates 0.20 mm drill-to-signal clearance (clearance={dist_to_cu:.3f} mm)"
                    )
                    _add_hint(
                        hints,
                        "GND_VIA_SIGNAL_CLEARANCE",
                        vm["name"],
                        {"pos": [vm["x"], vm["y"]], "clearance_mm": round(dist_to_cu, 3)},
                        "drill edge >= 0.20 mm away from SignalCopper traces",
                        "shift shielding/stitching via outward from signal copper by >= 0.20 mm + drill_mm/2",
                        may_conflict=True,
                    )

    # SIW via-fence pitch/leakage verification
    if args.get("via_fences"):
        from rf_agent.devices_v4.unified_planar_builder import expand_via_fences

        try:
            _, fence_audits = expand_via_fences(args.get("via_fences"), board, {"SignalCopper": cu})
        except ValueError as exc:
            issues.append(str(exc))
            _add_hint(
                hints,
                "GND_VIA_SIGNAL_CLEARANCE",
                "via_fences",
                str(exc),
                "maintain >= clearance_mm from signal traces and stay inside board_mm",
                "move via fence away from signal copper or adjust clearance_mm",
                may_conflict=True,
            )
            fence_audits = []
        for fa in fence_audits:
            if not bool(fa.get("siw_leakage_ok", True)):
                fname = str(fa.get("name", "siw_fence"))
                pitch_mm = fa.get("effective_pitch_mm")
                drill_f = float(fa.get("drill_mm", 0.5))
                p_to_d = fa.get("pitch_to_diameter")
                p_to_lam = fa.get("pitch_to_lambda_g")
                issues.append(
                    f"SIW via fence {fname} leakage check failed (pitch={pitch_mm} mm, pitch/d={p_to_d}, pitch/lambda_g={p_to_lam})"
                )
                _add_hint(
                    hints,
                    "SIW_LEAKAGE_VIOLATION",
                    fname,
                    {"effective_pitch_mm": pitch_mm, "pitch_to_diameter": p_to_d, "pitch_to_lambda_g": p_to_lam},
                    f"pitch_mm <= {2.0 * drill_f:.2f} mm (<=2.0*drill_mm) and <= 0.10*lambda_g",
                    round(min(2.0 * drill_f, float(pitch_mm or 2.0 * drill_f) * 0.5), 2),
                    may_conflict=True,
                )

    hints_sorted = sorted(hints, key=lambda h: (h["code"], h["target"]))
    truncated = len(hints_sorted) > 20
    if truncated:
        hints_sorted = hints_sorted[:20]

    result: dict[str, Any] = {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "fix_hints": hints_sorted,
        "fix_hints_truncated": truncated,
        "metrics": {
            "connected_islands": len(geoms),
            "island_bboxes_mm": island_bboxes[:8],
            "copper_area_mm2": round(float(cu.area), 4),
            "min_gap_mm": round(actual_min_gap, 5) if actual_min_gap is not None else None,
            "vias_checked": vias_checked,
            "lumped_checked": len(lumped),
            "dc_connected_ports": dc_connected_ports,
            "em_connected_ports": em_connected_ports,
        },
    }
    if args.get("render_3d"):
        import hashlib as _hashlib
        import tempfile as _tempfile
        from .visual_self_check import render_preflight_multiview, run_vision_self_check

        repo_root = Path(__file__).resolve().parents[1]
        runs_root = (repo_root / "runs").resolve()
        tmp_root = Path(_tempfile.gettempdir()).resolve()
        raw_out = args.get("output_dir")
        if raw_out:
            cand = Path(str(raw_out))
            out_dir = (cand if cand.is_absolute() else repo_root / cand).resolve()
            if not (out_dir.is_relative_to(runs_root) or out_dir.is_relative_to(tmp_root)):
                raise ValueError("preflight render output_dir must reside under runs/ or system temp")
        else:
            key = _hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
            out_dir = (tmp_root / f"rf_pf_3d_{key}").resolve()
        rendered = render_preflight_multiview(args, out_dir, title=str(args.get("title") or "Pre-Submit 3D Preflight"))
        vsc = run_vision_self_check(
            rendered["contact_sheet_png"],
            deterministic_checks=rendered["integrity_checks"],
            stage="pre_submit",
            roi_zoom_png=rendered.get("roi_zoom_png"),
            polygon_audit=rendered.get("polygon_audit"),
        )
        result["visual_self_check"] = {
            "stage": vsc["stage"],
            "contact_sheet_png": vsc["contact_sheet_png"],
            "image_sha256": vsc["image_sha256"],
            "roi_zoom_png": vsc.get("roi_zoom_png"),
            "deterministic_passed": vsc["deterministic_passed"],
            "overall_visual_passed": vsc["overall_visual_passed"],
            "defects": vsc["defects"][:8],
            "repair_hints": vsc.get("repair_hints") or [],
            "marks": vsc.get("marks") or [],
            "vision_mode": vsc["vision_mode"],
            "multimodal_prompt": vsc["multimodal_prompt"],
        }
        if not vsc["overall_visual_passed"]:
            result["passed"] = False
            for d in list(vsc["defects"] or [])[:6]:
                msg = f"visual_self_check:{d}"
                if msg not in result["issues"]:
                    result["issues"].append(msg)
            for h in list(vsc.get("repair_hints") or [])[:4]:
                if h not in result["fix_hints"]:
                    result["fix_hints"].append(h)
            result["fix_hints"] = result["fix_hints"][:20]
        if len(json.dumps(result, ensure_ascii=False)) > 3950:
            result["visual_self_check"].pop("multimodal_prompt", None)
        if len(json.dumps(result, ensure_ascii=False)) > 3950:
            result["visual_self_check"].pop("marks", None)
    return result


def _add_two_port(Y: np.ndarray, a: int, b: int, y_sub: np.ndarray) -> None:
    Y[a, a] += y_sub[0, 0]
    Y[a, b] += y_sub[0, 1]
    Y[b, a] += y_sub[1, 0]
    Y[b, b] += y_sub[1, 1]


def _tline_gamma_l(elem: dict[str, Any], f_ghz: float) -> tuple[complex, float]:
    z0 = float(elem["z0_ohm"])
    if "length_mm" in elem:
        eeff = float(elem.get("eps_eff", 1.0))
        length_mm = float(elem["length_mm"])
        beta_l = 2.0 * math.pi * f_ghz * math.sqrt(eeff) * length_mm / _C_MM_GHZ
        alpha_l = float(elem.get("loss_db_per_mm", 0.0)) * length_mm / 8.685889638
    else:
        f0 = float(elem.get("f0_ghz", f_ghz))
        beta_l = math.radians(float(elem["elec_deg"])) * (f_ghz / max(f0, 1e-9))
        alpha_l = float(elem.get("loss_db", 0.0)) / 8.685889638
    return complex(max(alpha_l, 1e-7), beta_l), z0


def _component_admittance(elem: dict[str, Any], w: float) -> complex:
    typ = str(elem["type"])
    if typ == "resistor":
        return complex(1.0 / float(elem["ohm"]), 0.0)
    if typ == "inductor":
        ind = float(elem["nH"]) * 1e-9
        q = elem.get("q")
        r_s = (w * ind / float(q)) if q else float(elem.get("esr_ohm", 0.0))
        y_l = 1.0 / complex(r_s, w * ind)
        srf = elem.get("srf_ghz")
        if srf:
            c_p = 1.0 / ((2.0 * math.pi * float(srf) * 1e9) ** 2 * ind)
            return y_l + complex(0.0, w * c_p)
        return y_l
    if typ == "capacitor":
        cap = float(elem["pF"]) * 1e-12
        q = elem.get("q")
        r_s = (1.0 / (w * cap * float(q))) if q else float(elem.get("esr_ohm", 0.0))
        srf = elem.get("srf_ghz")
        l_s = (1.0 / ((2.0 * math.pi * float(srf) * 1e9) ** 2 * cap)) if srf else 0.0
        return 1.0 / complex(r_s, w * l_s - 1.0 / max(w * cap, 1e-30))
    r = float(elem.get("ohm", 0.0))
    ind = float(elem.get("nH", 0.0)) * 1e-9
    cap = float(elem.get("pF", 0.0)) * 1e-12
    if typ == "series_rlc":
        x = (w * ind if ind else 0.0) - (1.0 / (w * cap) if cap else 0.0)
        return 1.0 / complex(max(r, 1e-12), x)
    if typ == "parallel_rlc":
        g = (1.0 / r) if r > 0 else 0.0
        b = (w * cap if cap else 0.0) - (1.0 / (w * ind) if ind else 0.0)
        return complex(g, b)
    raise ValueError(f"Unsupported circuit element type: {typ}")


def _solve_s_at_freq(n_ports: int, elements: list[dict[str, Any]], f_ghz: float, z_ref: float) -> np.ndarray:
    node_map: dict[str, int] = {str(i): i - 1 for i in range(1, n_ports + 1)}
    for elem in elements:
        for key in ("n1", "n2"):
            if key in elem and elem[key] is not None:
                lbl = str(elem[key])
                if lbl != "0" and lbl not in node_map:
                    node_map[lbl] = len(node_map)
    n_nodes = len(node_map)
    Y = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
    w = 2.0 * math.pi * f_ghz * 1e9

    for elem in elements:
        typ = str(elem["type"])
        n1 = str(elem["n1"])
        n2 = str(elem.get("n2", "0"))
        i1 = None if n1 == "0" else node_map[n1]
        i2 = None if n2 == "0" else node_map[n2]

        if typ == "tline":
            gl, z0 = _tline_gamma_l(elem, f_ghz)
            csch = 1.0 / np.sinh(gl)
            coth = np.cosh(gl) * csch
            y0 = 1.0 / z0
            if i1 is not None and i2 is not None:
                _add_two_port(Y, i1, i2, np.array([[y0 * coth, -y0 * csch], [-y0 * csch, y0 * coth]]))
            elif i1 is not None:
                Y[i1, i1] += y0 * coth
            elif i2 is not None:
                Y[i2, i2] += y0 * coth
        elif typ == "open_stub":
            gl, z0 = _tline_gamma_l(elem, f_ghz)
            if i1 is not None:
                Y[i1, i1] += np.tanh(gl) / z0
        elif typ == "short_stub":
            gl, z0 = _tline_gamma_l(elem, f_ghz)
            if i1 is not None:
                Y[i1, i1] += 1.0 / (z0 * np.tanh(gl))
        else:
            y_val = _component_admittance(elem, w)
            if i1 is not None:
                Y[i1, i1] += y_val
            if i2 is not None:
                Y[i2, i2] += y_val
            if i1 is not None and i2 is not None:
                Y[i1, i2] -= y_val
                Y[i2, i1] -= y_val

    if n_nodes > n_ports:
        y_pp = Y[:n_ports, :n_ports]
        y_pi = Y[:n_ports, n_ports:]
        y_ip = Y[n_ports:, :n_ports]
        y_ii = Y[n_ports:, n_ports:]
        if float(np.linalg.cond(y_ii)) > 1e12:
            raise ValueError(f"Singular or floating internal node in circuit Y matrix at {f_ghz} GHz")
        y_port = y_pp - y_pi @ np.linalg.solve(y_ii, y_ip)
    else:
        y_port = Y

    eye = np.eye(n_ports, dtype=np.complex128)
    denom = eye + z_ref * y_port
    if float(np.linalg.cond(denom)) > 1e12:
        raise ValueError(f"Ill-conditioned port scattering conversion at {f_ghz} GHz")
    return np.linalg.solve(denom, eye - z_ref * y_port)


_ALLOWED_PARAM_FIELDS = ("length_mm", "z0_ohm", "ohm", "nH", "pF", "elec_deg", "eps_eff")


def _detect_sign_inversions(bands_in: list[dict[str, Any]], ev_bands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect phase-sign inversion or split-ratio inversion from evaluated band summaries."""
    alerts: list[dict[str, Any]] = []
    for raw_b, b_ev in zip(bands_in, ev_bands):
        merged = dict(raw_b)
        if isinstance(raw_b.get("gates"), dict):
            for k, v in raw_b["gates"].items():
                merged.setdefault(k, v)
        bname = b_ev.get("name", "band")
        if "phase_target_deg" in merged and "phase_tol_deg" in merged:
            target_p = float(merged["phase_target_deg"])
            tol_p = max(float(merged["phase_tol_deg"]), 1e-6)
            prange = b_ev.get("arg_s31_over_s21_deg_range")
            perr = b_ev.get("phase_err_max_deg")
            if abs(target_p) >= 30.0 and isinstance(prange, (list, tuple)) and len(prange) == 2 and perr is not None and float(perr) > 120.0:
                opp_dev = max(
                    abs(float(wrap_deg_180(float(prange[0]) + target_p))),
                    abs(float(wrap_deg_180(float(prange[1]) + target_p))),
                )
                if opp_dev <= max(25.0, 3.0 * tol_p):
                    alerts.append({
                        "code": "PHASE_SIGN_OR_PORT_SWAP",
                        "band": bname,
                        "measured_deg_range": list(prange),
                        "expected_deg": round(target_p, 2),
                        "hint": "arg(S31/S21) matches -target instead of +target; verify P2/P3 port labeling or coupler branch orientation",
                    })
        if "ratio_target_db" in merged and "ratio_tol_db" in merged:
            target_r = float(merged["ratio_target_db"])
            tol_r = max(float(merged["ratio_tol_db"]), 1e-6)
            rrange = b_ev.get("p2_over_p3_db_range")
            rerr = b_ev.get("ratio_err_max_db")
            if abs(target_r) >= 1.0 and isinstance(rrange, (list, tuple)) and len(rrange) == 2 and rerr is not None and float(rerr) > tol_r:
                mid_r = 0.5 * (float(rrange[0]) + float(rrange[1]))
                if abs(mid_r + target_r) <= max(1.0, 2.0 * tol_r):
                    alerts.append({
                        "code": "SPLIT_RATIO_SIGN_INVERTED",
                        "band": bname,
                        "measured_ratio_db_range": list(rrange),
                        "expected_db": round(target_r, 3),
                        "hint": "20*log10(|S21|/|S31|) matches -target instead of +target; verify P2 vs P3 unequal split arm assignment",
                    })
    return alerts


def _prescreen_score(ev: dict[str, Any]) -> float:
    if ev.get("worst_norm_margin") is not None:
        return float(ev["worst_norm_margin"])
    rl = [float(b["worst_rl_all_ports_db"]) for b in (ev.get("bands") or []) if b.get("worst_rl_all_ports_db") is not None]
    return -max(rl) if rl else 0.0


def _downsample_opt_freqs(freqs: np.ndarray, bands: list[dict[str, Any]], max_evals: int) -> np.ndarray:
    if max_evals * len(freqs) <= 12000:
        return freqs
    n_opt = max(21, min(len(freqs), 12000 // max(max_evals, 1)))
    idxs = set(int(i) for i in np.linspace(0, len(freqs) - 1, n_opt, dtype=int))
    for band in bands:
        lo, hi = _band_bounds_safe(band)
        bidx = np.where((freqs >= lo - 1e-9) & (freqs <= hi + 1e-9))[0]
        if len(bidx) > 0:
            idxs.add(int(bidx[0]))
            idxs.add(int(bidx[len(bidx) // 2]))
            idxs.add(int(bidx[-1]))
    return freqs[sorted(idxs)]


def _snap_to_var(val: float, lo: float, hi: float, step: float) -> float:
    clamped = max(lo, min(hi, float(val)))
    snapped = lo + round((clamped - lo) / step) * step
    return round(max(lo, min(hi, snapped)), 6)


def _run_prescreen_optimize(
    *,
    n_ports: int,
    elements: list[dict[str, Any]],
    freqs: np.ndarray,
    bands: list[dict[str, Any]],
    z_ref: float,
    opt_cfg: dict[str, Any],
    base_ev: dict[str, Any],
) -> dict[str, Any]:
    raw_vars = list(opt_cfg.get("vars") or [])
    if not 1 <= len(raw_vars) <= 4:
        raise ValueError("optimize.vars must contain 1..4 parameters")
    max_evals = int(opt_cfg.get("max_evals", 40))
    if not 1 <= max_evals <= 60:
        raise ValueError("optimize.max_evals must be in 1..60")

    spec_vars: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, str]] = set()
    for rv in raw_vars:
        el_idx = int(rv["element_index"])
        field = str(rv["field"])
        lo = float(rv["min"])
        hi = float(rv["max"])
        step = float(rv["step"])
        if not 0 <= el_idx < len(elements):
            raise ValueError(f"optimize element_index={el_idx} out of range 0..{len(elements) - 1}")
        if field not in _ALLOWED_PARAM_FIELDS:
            raise ValueError(f"Unsupported optimize field {field!r}")
        if lo >= hi or step <= 0.0:
            raise ValueError(f"optimize var ({el_idx}, {field}) requires min < max and step > 0")
        if (el_idx, field) in seen_pairs:
            raise ValueError(f"Duplicate optimize target ({el_idx}, {field})")
        seen_pairs.add((el_idx, field))
        init_v = float(elements[el_idx].get(field, 0.5 * (lo + hi)))
        spec_vars.append({
            "element_index": el_idx,
            "field": field,
            "min": lo,
            "max": hi,
            "step": step,
            "init": _snap_to_var(init_v, lo, hi, step),
        })

    freqs_opt = _downsample_opt_freqs(freqs, bands, max_evals)
    memo: dict[tuple[float, ...], float] = {}
    evals_used = 0

    def eval_vec(vec: list[float]) -> float | None:
        nonlocal evals_used
        key = tuple(round(v, 6) for v in vec)
        if key in memo:
            return memo[key]
        if evals_used >= max_evals:
            return None
        cand = [dict(e) for e in elements]
        for sv, val in zip(spec_vars, vec):
            cand[sv["element_index"]][sv["field"]] = val
        s_sw = np.stack([_solve_s_at_freq(n_ports, cand, float(fg), z_ref) for fg in freqs_opt], axis=0)
        ev_sw = evaluate_s_bands(freqs_opt, s_sw, bands)
        evals_used += 1
        sc = _prescreen_score(ev_sw)
        memo[key] = sc
        return sc

    cur_vec = [sv["init"] for sv in spec_vars]
    cur_score = eval_vec(cur_vec)
    if cur_score is None:
        cur_score = _prescreen_score(base_ev)

    for scale_frac in (1.0 / 6.0, 1.0 / 18.0, 0.0):
        if evals_used >= max_evals:
            break
        improved_pass = True
        while improved_pass and evals_used < max_evals:
            improved_pass = False
            for vi, sv in enumerate(spec_vars):
                if evals_used >= max_evals:
                    break
                span = sv["max"] - sv["min"]
                raw_step = sv["step"] if scale_frac <= 0.0 else max(sv["step"], round((span * scale_frac) / sv["step"]) * sv["step"])
                best_cand_vec = None
                best_cand_score = cur_score
                for direction in (1.0, -1.0):
                    if evals_used >= max_evals:
                        break
                    trial_val = _snap_to_var(cur_vec[vi] + direction * raw_step, sv["min"], sv["max"], sv["step"])
                    if abs(trial_val - cur_vec[vi]) <= 1e-9:
                        continue
                    trial_vec = list(cur_vec)
                    trial_vec[vi] = trial_val
                    sc = eval_vec(trial_vec)
                    if sc is None:
                        break
                    if sc > best_cand_score + 1e-9:
                        best_cand_score = sc
                        best_cand_vec = trial_vec
                if best_cand_vec is not None:
                    cur_vec = best_cand_vec
                    cur_score = best_cand_score
                    improved_pass = True

    opt_elements = [dict(e) for e in elements]
    for sv, val in zip(spec_vars, cur_vec):
        opt_elements[sv["element_index"]][sv["field"]] = val
    s_final = np.stack([_solve_s_at_freq(n_ports, opt_elements, float(fg), z_ref) for fg in freqs], axis=0)
    ev_final = evaluate_s_bands(freqs, s_final, bands)
    return {
        "status": "CANDIDATE",
        "disclaimer": _CIRCUIT_DISCLAIMER,
        "evals_used": evals_used,
        "search_freq_points": int(len(freqs_opt)),
        "initial_worst_norm_margin": base_ev["worst_norm_margin"],
        "optimized_worst_norm_margin": ev_final["worst_norm_margin"],
        "optimized_circuit_passed": ev_final["all_passed"],
        "optimized_worst_gate_name": ev_final["worst_gate_name"],
        "optimized_params": [
            {"element_index": sv["element_index"], "field": sv["field"], "value": val}
            for sv, val in zip(spec_vars, cur_vec)
        ],
        "optimized_bands": ev_final["bands"],
    }


def circuit_prescreen(args: dict[str, Any]) -> dict[str, Any]:
    """Run circuit-level nodal Y->S prescreening (1D elements, 2.5D layout geometry, or synthesis; never replaces HFSS)."""
    synth_kind = str(args.get("synthesize", "")).lower().strip()
    if synth_kind == "siw_bpf":
        from .waveguide_siw_physics import synthesize_siw_bpf_initial

        f0 = float(args["f0_ghz"])
        return synthesize_siw_bpf_initial(
            f0_ghz=f0,
            bw_ghz=float(args.get("bw_ghz", 0.04 * f0)),
            n_cavities=int(args.get("n_cavities", 3)),
            substrate=args.get("substrate") if isinstance(args.get("substrate"), dict) else None,
            siw_width_mm=float(args["siw_width_mm"]) if args.get("siw_width_mm") is not None else None,
            wall_pitch_mm=float(args["wall_pitch_mm"]) if args.get("wall_pitch_mm") is not None else None,
            wall_drill_mm=float(args["wall_drill_mm"]) if args.get("wall_drill_mm") is not None else None,
            iris_drill_mm=float(args["iris_drill_mm"]) if args.get("iris_drill_mm") is not None else None,
        )
    if synth_kind in ("wr34_hplane_tee", "waveguide_hplane_tee"):
        from .waveguide_siw_physics import synthesize_waveguide_hplane_tee_initial

        return synthesize_waveguide_hplane_tee_initial(
            f0_ghz=float(args["f0_ghz"]),
            a_mm=float(args.get("a_mm", 8.636)),
            b_mm=float(args.get("b_mm", 4.318)),
            w_sep_mm=float(args.get("w_sep_mm", 1.2)),
            t_iris_mm=float(args.get("t_iris_mm", 1.2)),
            fillet_mm=float(args.get("fillet_mm", 0.35)),
        )
    if args.get("synthesize") or isinstance(args.get("synthesis"), dict):
        from . import dual_band_divider_synthesis

        return dual_band_divider_synthesis.synthesize_dual_band_divider(args)
    if isinstance(args.get("geometry"), dict) and "elements" not in args:
        return layout_circuit_25d.simulate_layout_25d(args)
    n_ports = int(args["n_ports"])
    if not 2 <= n_ports <= 6:
        raise ValueError("n_ports must be between 2 and 6")
    z_ref = float(args.get("z_ref_ohm", 50.0))
    elements = [dict(e) for e in args["elements"]]
    if len(elements) > 48:
        raise ValueError("elements count must be <= 48")

    if "freqs_ghz" in args:
        freqs = np.array([float(v) for v in args["freqs_ghz"]], dtype=float)
    else:
        freqs = np.linspace(float(args["start_ghz"]), float(args["stop_ghz"]), int(args.get("points", 201)))
    if len(freqs) > 1001:
        raise ValueError("frequency sample count must be <= 1001")

    bands = list(args.get("bands") or [])
    s_mats = np.stack([_solve_s_at_freq(n_ports, elements, float(fg), z_ref) for fg in freqs], axis=0)
    ev = evaluate_s_bands(freqs, s_mats, bands)

    sweep_results = None
    best_sweep_value = None
    if isinstance(args.get("sweep"), dict):
        sw = args["sweep"]
        el_idx = int(sw["element_index"])
        field = str(sw["field"])
        vals = [float(v) for v in sw["values"]]
        if not 0 <= el_idx < len(elements):
            raise ValueError(f"sweep element_index={el_idx} out of range 0..{len(elements) - 1}")
        if field not in _ALLOWED_PARAM_FIELDS:
            raise ValueError(f"Unsupported sweep field {field!r}")
        if not 1 <= len(vals) <= 25:
            raise ValueError("sweep.values must contain 1..25 values")
        if len(vals) * len(freqs) > 2500:
            raise ValueError("sweep budget exceeded: len(values)*len(freqs) must be <= 2500")
        sweep_results = []
        for val in vals:
            cand_els = [dict(e) for e in elements]
            cand_els[el_idx][field] = val
            s_sw = np.stack([_solve_s_at_freq(n_ports, cand_els, float(fg), z_ref) for fg in freqs], axis=0)
            ev_sw = evaluate_s_bands(freqs, s_sw, bands)
            worst_rl = max((b["worst_rl_all_ports_db"] for b in ev_sw["bands"]), default=None)
            sweep_results.append({
                "value": val,
                "circuit_passed": ev_sw["all_passed"],
                "worst_norm_margin": ev_sw["worst_norm_margin"],
                "worst_gate_name": ev_sw["worst_gate_name"],
                "worst_rl_all_ports_db": worst_rl,
            })
        ranked = [r for r in sweep_results if r["worst_norm_margin"] is not None]
        if ranked:
            best_sweep_value = max(ranked, key=lambda r: r["worst_norm_margin"])["value"]

    opt_res = None
    if isinstance(args.get("optimize"), dict):
        opt_res = _run_prescreen_optimize(
            n_ports=n_ports,
            elements=elements,
            freqs=freqs,
            bands=bands,
            z_ref=z_ref,
            opt_cfg=args["optimize"],
            base_ev=ev,
        )

    samples = []
    sample_idx = np.linspace(0, len(freqs) - 1, min(7, len(freqs)), dtype=int)
    for j in sample_idx:
        samples.append({
            "freq_ghz": round(float(freqs[j]), 5),
            "s_mag_db": np.round(to_db(np.abs(s_mats[j])), 2).tolist(),
        })

    unmodeled = [
        "1D nodal circuit neglects T-junction/step/bend discontinuities, resistor/LC pad parasitics, via inductance, and adjacent trace coupling"
    ]
    sign_source = opt_res["optimized_bands"] if opt_res is not None else ev["bands"]
    for adv in _detect_sign_inversions(bands, sign_source):
        unmodeled.append(f"{adv['code']} ({adv['band']}): {adv['hint']}")

    out: dict[str, Any] = {
        "status": "CANDIDATE",
        "disclaimer": _CIRCUIT_DISCLAIMER,
        "circuit_passed": ev["all_passed"],
        "gates_passed": ev["gates_passed"],
        "total_gates": ev["total_gates"],
        "worst_norm_margin": ev["worst_norm_margin"],
        "worst_gate_name": ev["worst_gate_name"],
        "bands": ev["bands"],
        "passivity": ev["passivity"],
        "reciprocity": ev["reciprocity"],
        "samples": samples,
        "unmodeled_warnings": unmodeled,
    }
    if sweep_results is not None:
        out["sweep_results"] = sweep_results
        out["best_sweep_value"] = best_sweep_value
    if opt_res is not None:
        out["optimize_result"] = opt_res
    return out


def _reject_unsafe_raw_path(raw: str) -> None:
    if not raw or "\x00" in raw:
        raise ValueError("Invalid Touchstone artifact reference")
    if ".." in raw or "~" in raw or raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError("Rejected relative traversal, short-name, or UNC Touchstone path")
    # Reject NTFS alternate data stream colons beyond drive letter C:
    colon_idx = raw.find(":")
    if colon_idx != -1 and (colon_idx != 1 or ":" in raw[2:]):
        raise ValueError("Rejected alternate data stream or invalid colon in path")


def _has_reparse_inside(base_real: Path, target_real: Path) -> bool:
    rel = target_real.relative_to(base_real)
    cur = base_real
    for part in rel.parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            return True
        if os.path.islink(cur) or (getattr(st, "st_file_attributes", 0) & 0x400):
            return True
    return False


def _resolve_isolated_touchstone(args: dict[str, Any]) -> tuple[Path, str]:
    allowed_dir_raw = str(os.environ.get("RF_DIAGNOSE_ALLOWED_DIR", "")).strip()
    manifest_raw = str(os.environ.get("RF_DIAGNOSE_MANIFEST_JSON", "")).strip()
    if not allowed_dir_raw and not manifest_raw:
        raise ValueError("diagnose unavailable: active trial scope not configured (fail closed)")

    manifest_entries: dict[str, dict[str, Any]] = {}
    if manifest_raw:
        mpath = Path(os.path.realpath(manifest_raw))
        if not mpath.is_file():
            raise ValueError("diagnose manifest unavailable")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        for row in (data if isinstance(data, list) else data.get("artifacts", [])):
            if isinstance(row, dict) and row.get("path"):
                manifest_entries[os.path.normcase(os.path.realpath(row["path"]))] = row
                if row.get("artifact_id"):
                    manifest_entries[f"id:{row['artifact_id']}"] = row

    artifact_id = args.get("artifact_id")
    raw_path = args.get("touchstone_path")
    chosen_row: dict[str, Any] | None = None
    if artifact_id is not None:
        key = f"id:{artifact_id}"
        if key not in manifest_entries:
            raise ValueError("Requested artifact_id is not registered in active trial")
        chosen_row = manifest_entries[key]
        raw_path = str(chosen_row["path"])
    if not isinstance(raw_path, str):
        raise ValueError("Provide touchstone_path or artifact_id")
    _reject_unsafe_raw_path(raw_path)

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        if not allowed_dir_raw:
            raise ValueError("Relative path requires active trial directory")
        candidate = Path(allowed_dir_raw) / candidate

    target_real = Path(os.path.realpath(candidate))
    if allowed_dir_raw:
        allowed_real = Path(os.path.realpath(allowed_dir_raw))
        try:
            common = os.path.commonpath([os.path.normcase(str(allowed_real)), os.path.normcase(str(target_real))])
        except ValueError as exc:
            raise ValueError("Touchstone file is outside active trial directory") from exc
        if common != os.path.normcase(str(allowed_real)):
            raise ValueError("Touchstone file is outside active trial directory")
        if _has_reparse_inside(allowed_real, target_real):
            raise ValueError("Rejected symlink or junction inside active trial directory")

    norm_key = os.path.normcase(str(target_real))
    if manifest_entries:
        chosen_row = chosen_row or manifest_entries.get(norm_key)
        if chosen_row is None:
            raise ValueError("Touchstone file is not in registered trial manifest")
        if chosen_row.get("sha256") and sha256_file(target_real) != chosen_row["sha256"]:
            raise ValueError("Touchstone SHA-256 verification failed against immutable manifest")

    if not target_real.is_file():
        raise ValueError("Touchstone file not found in active trial scope")
    label = str(chosen_row.get("artifact_id")) if (chosen_row and chosen_row.get("artifact_id")) else target_real.name
    return target_real, label


def _canonicalize_ports(ts: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    s_mats = np.asarray(ts["S"], dtype=np.complex128)
    n_ports = int(s_mats.shape[1])
    raw_map = ts.get("port_map_raw")
    port_list = ts.get("port_names") or []
    if not raw_map and not port_list:
        return s_mats, [f"P{i}" for i in range(1, n_ports + 1)]
    if isinstance(raw_map, dict):
        if len(raw_map) != n_ports:
            raise ValueError("Incomplete Touchstone port comments (! Port[n] = ...)")
        labels = [str(raw_map.get(pos, "")) for pos in range(1, n_ports + 1)]
    elif isinstance(port_list, list):
        if len(port_list) != n_ports:
            raise ValueError("Incomplete Touchstone port comments (! Port[n] = ...)")
        labels = [str(lbl) for lbl in port_list]
    else:
        raise ValueError("Invalid Touchstone port metadata")
    idx_to_canon: dict[int, int] = {}
    for pos_0based, lbl in enumerate(labels):
        digits = "".join(ch for ch in lbl if ch.isdigit())
        if not digits or (lbl.upper() not in (f"P{digits}", f"PORT{digits}", digits)):
            raise ValueError(f"Ambiguous Touchstone port name {lbl!r}; cannot verify canonical P1..Pn mapping")
        pnum = int(digits)
        if not 1 <= pnum <= n_ports or pnum - 1 in idx_to_canon.values():
            raise ValueError(f"Invalid or duplicate Touchstone port index in comment {lbl!r}")
        idx_to_canon[pos_0based] = pnum - 1
    perm = [None] * n_ports
    for raw_i, canon_i in idx_to_canon.items():
        perm[canon_i] = raw_i
    if any(v is None for v in perm):
        raise ValueError("Cannot build unique port permutation")
    s_reordered = s_mats[:, perm, :][:, :, perm]
    return s_reordered, [f"P{i}" for i in range(1, n_ports + 1)]


def _find_dips(freqs: np.ndarray, curve_db: np.ndarray, *, min_prom_db: float = 3.0, top_k: int = 3) -> list[dict[str, Any]]:
    if len(freqs) < 3:
        return []
    win = max(2, min(8, len(freqs) // 10))
    dips: list[dict[str, Any]] = []
    for i in range(len(freqs)):
        is_min = (i == 0 and curve_db[0] < curve_db[1]) or (i == len(freqs) - 1 and curve_db[-1] < curve_db[-2]) or (
            0 < i < len(freqs) - 1 and curve_db[i] <= curve_db[i - 1] and curve_db[i] <= curve_db[i + 1]
        )
        if not is_min:
            continue
        left_peak = float(np.max(curve_db[max(0, i - win) : i])) if i > 0 else float(curve_db[i])
        right_peak = float(np.max(curve_db[i + 1 : min(len(freqs), i + win + 1)])) if i + 1 < len(freqs) else float(curve_db[i])
        prom = (max(left_peak, right_peak) if (i == 0 or i == len(freqs) - 1) else min(left_peak, right_peak)) - float(curve_db[i])
        if prom >= min_prom_db:
            dips.append({
                "freq_ghz": round(float(freqs[i]), 4),
                "level_db": round(float(curve_db[i]), 2),
                "prominence_db": round(prom, 2),
                "at_sweep_edge": bool(i == 0 or i == len(freqs) - 1),
            })
    dips.sort(key=lambda d: d["level_db"])
    return dips[:top_k]


def _port_zin(s_mat_freq: np.ndarray, z0_ohm: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in range(s_mat_freq.shape[0]):
        sp = complex(s_mat_freq[p, p])
        denom = 1.0 - sp
        if abs(denom) < 1e-4:
            out[f"P{p + 1}"] = {"status": "SINGULAR_OPEN", "r_ohm": None, "x_ohm": None}
        else:
            zin = z0_ohm * (1.0 + sp) / denom
            out[f"P{p + 1}"] = {"r_ohm": round(float(zin.real), 2), "x_ohm": round(float(zin.imag), 2)}
    return out


def _band_bounds_safe(band: dict[str, Any]) -> tuple[float, float]:
    if "band_ghz" in band:
        return float(band["band_ghz"][0]), float(band["band_ghz"][1])
    return float(band["f_min_ghz"]), float(band["f_max_ghz"])


def _try_waveguide_siw_diagnose(args: dict[str, Any], tpath: Path, artifact_label: str) -> dict[str, Any] | None:
    topo = str(args.get("topology_kind", "")).lower().strip()
    cur_p = dict(args.get("current_params") or (args.get("geometry") if isinstance(args.get("geometry"), dict) else {}))
    if not topo:
        if "L_cav_mm" in cur_p:
            topo = "siw_bpf"
        elif "d_sep_mm" in cur_p and "x_iris_mm" in cur_p:
            topo = "wr34_hplane_tee"
    if topo not in ("siw_bpf", "wr34_hplane_tee", "waveguide_hplane_tee"):
        return None

    prev_tpath = None
    if args.get("prev_touchstone_path"):
        prev_tpath, _ = _resolve_isolated_touchstone({"touchstone_path": args["prev_touchstone_path"]})
    bands = list(args.get("bands") or [])

    if topo == "siw_bpf":
        from .waveguide_siw_physics import diagnose_siw_bpf_touchstone

        pb = args.get("passband_ghz")
        sb_lo = args.get("stopband_lo_ghz")
        sb_hi = args.get("stopband_hi_ghz")
        if pb is None and bands:
            pb_b = next((b for b in bands if "pass" in str(b.get("name", "")).lower() or "pb" in str(b.get("name", "")).lower()), bands[0])
            pb = list(_band_bounds_safe(pb_b))
            for b in bands:
                bn = str(b.get("name", "")).lower()
                if "lo" in bn and sb_lo is None:
                    sb_lo = list(_band_bounds_safe(b))
                elif "hi" in bn and sb_hi is None:
                    sb_hi = list(_band_bounds_safe(b))
        if not pb or len(pb) != 2:
            raise ValueError("siw_bpf diagnose requires passband_ghz=[lo,hi] or bands")
        out = diagnose_siw_bpf_touchstone(
            tpath,
            pb,
            cur_p,
            stopband_lo_ghz=sb_lo,
            stopband_hi_ghz=sb_hi,
            substrate=args.get("substrate") if isinstance(args.get("substrate"), dict) else None,
            prev_params=args.get("prev_params") if isinstance(args.get("prev_params"), dict) else None,
            prev_touchstone_path=prev_tpath,
        )
        out["artifact"] = artifact_label
        return out

    from .waveguide_siw_physics import diagnose_waveguide_hplane_tee_touchstone

    bg = args.get("band_ghz")
    if bg is None and bands:
        bg = list(_band_bounds_safe(bands[0]))
    if not bg or len(bg) != 2:
        raise ValueError("wr34_hplane_tee diagnose requires band_ghz=[lo,hi] or bands")
    out = diagnose_waveguide_hplane_tee_touchstone(
        tpath,
        bg,
        cur_p,
        prev_params=args.get("prev_params") if isinstance(args.get("prev_params"), dict) else None,
        prev_touchstone_path=prev_tpath,
    )
    out["artifact"] = artifact_label
    return out


def _interp_2port_s_matrix(
    freqs_src: np.ndarray,
    s_src: np.ndarray,
    freqs_dst: np.ndarray,
) -> np.ndarray:
    if len(freqs_src) == len(freqs_dst) and np.max(np.abs(freqs_src - freqs_dst)) <= 1e-6:
        return s_src
    out = np.empty((len(freqs_dst), 2, 2), dtype=np.complex128)
    for r in range(2):
        for c in range(2):
            re = np.interp(freqs_dst, freqs_src, s_src[:, r, c].real)
            im = np.interp(freqs_dst, freqs_src, s_src[:, r, c].imag)
            out[:, r, c] = re + 1j * im
    return out


def _write_2port_s2p(path: Path, freqs_ghz: np.ndarray, s_mat: np.ndarray, comment: str) -> None:
    lines = [f"! {comment}", "# GHz S RI R 50"]
    for f, sm in zip(freqs_ghz, s_mat):
        lines.append(
            f"{float(f):.6f} "
            f"{sm[0, 0].real:.8e} {sm[0, 0].imag:.8e} "
            f"{sm[1, 0].real:.8e} {sm[1, 0].imag:.8e} "
            f"{sm[0, 1].real:.8e} {sm[0, 1].imag:.8e} "
            f"{sm[1, 1].real:.8e} {sm[1, 1].imag:.8e}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _try_deembed_2port_diagnose(args: dict[str, Any], tpath: Path, artifact_label: str) -> dict[str, Any] | None:
    raw_fix_l = args.get("fixture_left_touchstone_path")
    if not raw_fix_l:
        return None
    from rf_agent.physics_reduction import deembed_two_port_fixtures

    fix_l_path, fix_l_label = _resolve_isolated_touchstone({"touchstone_path": str(raw_fix_l)})
    ts_m = parse_touchstone(tpath, n_ports=2)
    s_m, _ = _canonicalize_ports(ts_m)
    f_m = np.asarray(ts_m["freqs_ghz"], dtype=float)
    if len(f_m) >= 2 and np.any(np.diff(f_m) <= 0):
        order = np.argsort(f_m)
        f_m = f_m[order]
        s_m = s_m[order]

    ts_l = parse_touchstone(fix_l_path, n_ports=2)
    s_l_raw, _ = _canonicalize_ports(ts_l)
    f_l = np.asarray(ts_l["freqs_ghz"], dtype=float)
    if len(f_l) >= 2 and np.any(np.diff(f_l) <= 0):
        order = np.argsort(f_l)
        f_l = f_l[order]
        s_l_raw = s_l_raw[order]
    s_l = _interp_2port_s_matrix(f_l, s_l_raw, f_m)

    raw_fix_r = args.get("fixture_right_touchstone_path")
    if raw_fix_r:
        fix_r_path, fix_r_label = _resolve_isolated_touchstone({"touchstone_path": str(raw_fix_r)})
        ts_r = parse_touchstone(fix_r_path, n_ports=2)
        s_r_raw, _ = _canonicalize_ports(ts_r)
        f_r = np.asarray(ts_r["freqs_ghz"], dtype=float)
        if len(f_r) >= 2 and np.any(np.diff(f_r) <= 0):
            order = np.argsort(f_r)
            f_r = f_r[order]
            s_r_raw = s_r_raw[order]
        s_r = _interp_2port_s_matrix(f_r, s_r_raw, f_m)
    else:
        fix_r_label = f"mirrored({fix_l_label})"
        s_r = np.empty_like(s_l)
        s_r[:, 0, 0] = s_l[:, 1, 1]
        s_r[:, 1, 1] = s_l[:, 0, 0]
        s_r[:, 0, 1] = s_l[:, 1, 0]
        s_r[:, 1, 0] = s_l[:, 0, 1]

    de = deembed_two_port_fixtures(s_m, s_l, s_r)
    s_dut = np.asarray(de["s_dut"], dtype=np.complex128)

    pb = args.get("passband_ghz")
    if not pb and isinstance(args.get("bands"), list) and args["bands"]:
        lo, hi = _band_bounds_safe(args["bands"][0])
        pb = [lo, hi]
    if pb and len(pb) == 2:
        f_lo, f_hi = float(pb[0]), float(pb[1])
        mask = (f_m >= f_lo - 1e-6) & (f_m <= f_hi + 1e-6)
    else:
        mask = np.ones(len(f_m), dtype=bool)
        f_lo, f_hi = float(f_m[0]), float(f_m[-1])
    if not np.any(mask):
        mask = np.ones(len(f_m), dtype=bool)
    f0 = 0.5 * (f_lo + f_hi)
    ic = int(np.argmin(np.abs(f_m - f0)))

    def _s_summary(mat: np.ndarray) -> dict[str, float]:
        s11 = 20.0 * np.log10(np.maximum(np.abs(mat[mask, 0, 0]), 1e-12))
        s21 = 20.0 * np.log10(np.maximum(np.abs(mat[mask, 1, 0]), 1e-12))
        return {
            "max_s11_db": round(float(np.nanmax(s11)), 3),
            "min_s21_db": round(float(np.nanmin(s21)), 3),
            "s21_center_db": round(float(20.0 * np.log10(max(abs(mat[ic, 1, 0]), 1e-12))), 3),
        }

    out: dict[str, Any] = {
        "status": "HFSS_DEEMBEDDED",
        "tool": "tool_21_deembed_2port",
        "artifact": artifact_label,
        "fixture_left": fix_l_label,
        "fixture_right": fix_r_label,
        "band_ghz": [f_lo, f_hi],
        "degenerate": bool(de["degenerate"]),
        "measured_with_fixture": _s_summary(s_m),
        "deembedded_dut": _s_summary(s_dut),
    }

    raw_ref = args.get("reference_dut_touchstone_path")
    if raw_ref:
        ref_path, ref_label = _resolve_isolated_touchstone({"touchstone_path": str(raw_ref)})
        ts_ref = parse_touchstone(ref_path, n_ports=2)
        s_ref_raw, _ = _canonicalize_ports(ts_ref)
        f_ref = np.asarray(ts_ref["freqs_ghz"], dtype=float)
        if len(f_ref) >= 2 and np.any(np.diff(f_ref) <= 0):
            order = np.argsort(f_ref)
            f_ref = f_ref[order]
            s_ref_raw = s_ref_raw[order]
        s_ref = _interp_2port_s_matrix(f_ref, s_ref_raw, f_m)
        s21_de = 20.0 * np.log10(np.maximum(np.abs(s_dut[mask, 1, 0]), 1e-12))
        s21_rf = 20.0 * np.log10(np.maximum(np.abs(s_ref[mask, 1, 0]), 1e-12))
        s11_de = 20.0 * np.log10(np.maximum(np.abs(s_dut[mask, 0, 0]), 1e-12))
        s11_rf = 20.0 * np.log10(np.maximum(np.abs(s_ref[mask, 0, 0]), 1e-12))
        out["reference_dut"] = {
            "artifact": ref_label,
            **_s_summary(s_ref),
            "s21_rms_err_db": round(float(np.sqrt(np.mean((s21_de - s21_rf) ** 2))), 5),
            "s21_max_err_db": round(float(np.max(np.abs(s21_de - s21_rf))), 5),
            "s11_rms_err_db": round(float(np.sqrt(np.mean((s11_de - s11_rf) ** 2))), 5),
        }

    raw_out_s2p = args.get("output_s2p_path")
    if raw_out_s2p:
        _reject_unsafe_raw_path(str(raw_out_s2p))
        allowed_dir_raw = os.environ.get("RF_DIAGNOSE_ALLOWED_DIR")
        cand = Path(str(raw_out_s2p))
        if not cand.is_absolute():
            cand = (Path(allowed_dir_raw) if allowed_dir_raw else tpath.parent) / cand
        out_real = Path(os.path.realpath(cand))
        if allowed_dir_raw:
            allowed_real = Path(os.path.realpath(allowed_dir_raw))
            common = os.path.commonpath([os.path.normcase(str(allowed_real)), os.path.normcase(str(out_real))])
            if common != os.path.normcase(str(allowed_real)):
                raise ValueError("output_s2p_path is outside active trial directory")
        out_real.parent.mkdir(parents=True, exist_ok=True)
        _write_2port_s2p(out_real, f_m, s_dut, f"Tool 21 de-embedded DUT from {artifact_label}")
        out["deembedded_s2p_path"] = str(out_real)

    return out


def touchstone_diagnose(args: dict[str, Any]) -> dict[str, Any]:
    """Read an active-trial HFSS Touchstone file and return separated HFSS-measured vs extrapolated readout."""
    tpath, artifact_label = _resolve_isolated_touchstone(args)
    de_out = _try_deembed_2port_diagnose(args, tpath, artifact_label)
    if de_out is not None:
        return de_out
    wg_siw_out = _try_waveguide_siw_diagnose(args, tpath, artifact_label)
    if wg_siw_out is not None:
        return wg_siw_out
    ts = parse_touchstone(tpath)
    z0_ohm = float(ts["z0_ohm"])
    if abs(z0_ohm - 50.0) > 1e-6:
        raise ValueError(f"Touchstone must be 50-ohm renormalized (# ... R 50), got R={z0_ohm}")
    freqs = np.asarray(ts["freqs_ghz"], dtype=float)
    s_mats, port_order = _canonicalize_ports(ts)
    if len(freqs) >= 2 and np.any(np.diff(freqs) <= 0):
        order = np.argsort(freqs)
        freqs = freqs[order]
        s_mats = s_mats[order]

    bands = list(args.get("bands") or [])
    ev = evaluate_s_bands(freqs, s_mats, bands)
    n_ports = int(s_mats.shape[1])

    # Port Zin at each band center + overall worst-RL frequency inside bands.
    zin_samples: list[dict[str, Any]] = []
    for b_idx, band in enumerate(bands):
        lo, hi = _band_bounds_safe(band)
        f0 = 0.5 * (lo + hi)
        j0 = int(np.argmin(np.abs(freqs - f0)))
        zin_samples.append({
            "label": f"{ev['bands'][b_idx]['name']}@center",
            "freq_ghz": round(float(freqs[j0]), 4),
            "zin": _port_zin(s_mats[j0], z0_ohm),
        })
        w_ghz = ev["bands"][b_idx].get("worst_rl_ghz")
        if w_ghz is not None and abs(float(w_ghz) - float(freqs[j0])) > 1e-4:
            jw = int(np.argmin(np.abs(freqs - float(w_ghz))))
            zin_samples.append({
                "label": f"{ev['bands'][b_idx]['name']}@worst_rl",
                "freq_ghz": round(float(freqs[jw]), 4),
                "zin": _port_zin(s_mats[jw], z0_ohm),
            })

    s11_db = to_db(np.abs(s_mats[:, 0, 0]))
    worst_sii_db = np.max(np.stack([to_db(np.abs(s_mats[:, p, p])) for p in range(n_ports)], axis=1), axis=1)
    dips_s11 = _find_dips(freqs, s11_db, min_prom_db=3.0, top_k=3)
    dips_all = _find_dips(freqs, worst_sii_db, min_prom_db=3.0, top_k=3)
    notches_s21 = _find_dips(freqs, to_db(np.abs(s_mats[:, 1, 0])), min_prom_db=3.0, top_k=2)
    dips_s32 = (
        _find_dips(freqs, np.maximum(to_db(np.abs(s_mats[:, 2, 1])), to_db(np.abs(s_mats[:, 1, 2]))), min_prom_db=3.0, top_k=2)
        if n_ports >= 3 else []
    )
    dips_s41 = (
        _find_dips(freqs, np.maximum(to_db(np.abs(s_mats[:, 3, 0])), to_db(np.abs(s_mats[:, 0, 3]))), min_prom_db=3.0, top_k=2)
        if n_ports >= 4 else []
    )

    band_summaries: list[dict[str, Any]] = []
    for b in ev["bands"]:
        bsum: dict[str, Any] = {
            "name": b["name"],
            "worst_rl_all_ports_db": b["worst_rl_all_ports_db"],
            "worst_rl_port": b["worst_rl_port"],
            "worst_rl_ghz": b["worst_rl_ghz"],
            "worst_norm_margin": b["worst_norm_margin"],
            "failing_gates": [g for g in b["gates"] if not g["passed"]],
        }
        if "s21_min_db" in b and "s21_max_db" in b:
            bsum["s21_db_range"] = [b["s21_min_db"], b["s21_max_db"]]
        if "s31_min_db" in b and "s31_max_db" in b:
            bsum["s31_db_range"] = [b["s31_min_db"], b["s31_max_db"]]
        for extra_k in (
            "s32_max_db", "s41_max_db", "excess_loss_23_max_db",
            "p2_over_p3_db_range", "arg_s31_over_s21_deg_range", "transmission_max_db",
        ):
            if b.get(extra_k) is not None:
                bsum[extra_k] = b[extra_k]
        band_summaries.append(bsum)

    physical_alerts = _detect_sign_inversions(bands, ev["bands"])
    for raw_b, b_ev in zip(bands, ev["bands"]):
        has_stop_gate = ("transmission_max_db" in raw_b) or ("transmission_max_db" in (raw_b.get("gates") or {}))
        ex_max = b_ev.get("excess_loss_23_max_db")
        if not has_stop_gate and ex_max is not None and float(ex_max) > 10.0:
            physical_alerts.append({
                "code": "EXTREME_INSERTION_LOSS",
                "band": b_ev.get("name", "band"),
                "excess_loss_23_max_db": ex_max,
                "hint": "Severe passband power loss (>10 dB); check for disconnected trace or unintended ground-via short on signal path",
            })

    # Candidate extrapolated frequency-shift check (strictly G2-labeled & non-extrapolated outside span).
    passbands = [b for b in bands if "transmission_max_db" not in b and "transmission_max_db" not in (b.get("gates") or {})]
    per_band_rf: list[dict[str, Any]] = []
    rf_candidates: list[float] = []
    for band in passbands:
        lo, hi = _band_bounds_safe(band)
        f0 = 0.5 * (lo + hi)
        bname = str(band.get("name") or f"{lo}-{hi}GHz")
        if not dips_s11:
            per_band_rf.append({"band": bname, "f0_ghz": round(f0, 4), "status": "INCONCLUSIVE"})
            continue
        nearest = min(dips_s11, key=lambda d: abs(d["freq_ghz"] - f0))
        rf = float(nearest["freq_ghz"]) / f0
        rf_candidates.append(rf)
        per_band_rf.append({
            "band": bname,
            "f0_ghz": round(f0, 4),
            "f_obs_ghz": nearest["freq_ghz"],
            "r_f": round(rf, 4),
            "status": "ESTIMATED",
        })

    if not rf_candidates or not bands:
        shift_check: dict[str, Any] = {"status": "INCONCLUSIVE", "reason": "no prominent S11 dip (>=3 dB) or no target bands"}
    else:
        rf_use = float(np.exp(np.mean(np.log(np.array(rf_candidates)))))
        f_min_sw, f_max_sw = float(freqs[0]), float(freqs[-1])
        req_lo = min(_band_bounds_safe(b)[0] for b in bands) * rf_use
        req_hi = max(_band_bounds_safe(b)[1] for b in bands) * rf_use
        if req_lo < f_min_sw - 1e-6 or req_hi > f_max_sw + 1e-6:
            shift_check = {
                "status": "INSUFFICIENT_SPAN",
                "r_f": round(rf_use, 4),
                "required_span_ghz": [round(req_lo, 4), round(req_hi, 4)],
                "measured_span_ghz": [round(f_min_sw, 4), round(f_max_sw, 4)],
            }
        else:
            # Interpolate complex S(r_f * f) onto each declared band sample grid inside sweep.
            in_masks = np.zeros(len(freqs), dtype=bool)
            for band in bands:
                lo, hi = _band_bounds_safe(band)
                in_masks |= (freqs >= lo - 1e-9) & (freqs <= hi + 1e-9)
            f_eval = freqs[in_masks]
            f_query = f_eval * rf_use
            s_hyp = np.empty((len(f_eval), n_ports, n_ports), dtype=np.complex128)
            for i in range(n_ports):
                for j in range(n_ports):
                    s_hyp[:, i, j] = np.interp(f_query, freqs, s_mats[:, i, j].real) + 1j * np.interp(
                        f_query, freqs, s_mats[:, i, j].imag
                    )
            ev_hyp = evaluate_s_bands(f_eval, s_hyp, bands)
            shift_check = {
                "status": "FEASIBLE" if ev_hyp["all_passed"] else "NOT_FEASIBLE",
                "r_f": round(rf_use, 4),
                "hyp_gates_passed": ev_hyp["gates_passed"],
                "total_gates": ev_hyp["total_gates"],
                "hyp_worst_norm_margin": ev_hyp["worst_norm_margin"],
                "caveat": "Uniform frequency scaling ignores dispersion, open-end dl, discontinuities, and dual-band distortion",
            }

    measured_sec: dict[str, Any] = {
        "all_passed": ev["all_passed"],
        "gates_passed": ev["gates_passed"],
        "total_gates": ev["total_gates"],
        "worst_norm_margin": ev["worst_norm_margin"],
        "worst_gate_name": ev["worst_gate_name"],
        "passivity": ev["passivity"],
        "reciprocity": ev["reciprocity"],
        "bands": band_summaries,
        "physical_alerts": physical_alerts,
        "zin_convention": "50ohm_terminated_other_ports",
        "port_zin_ohm": zin_samples[:6],
        "observed_dips_s11": dips_s11,
        "observed_dips_all_port": dips_all,
        "notches_s21": notches_s21,
    }
    if n_ports >= 3:
        measured_sec["observed_dips_s32"] = dips_s32
    if n_ports >= 4:
        measured_sec["observed_dips_s41"] = dips_s41

    stagnation_trigger: dict[str, Any] | None = None
    raw_margins = args.get("recent_margins")
    if (not ev["all_passed"]) and isinstance(raw_margins, list):
        margins_f: list[float] = []
        for mv in raw_margins:
            try:
                fm = float(mv)
                if math.isfinite(fm):
                    margins_f.append(fm)
            except (TypeError, ValueError):
                continue
        cur_margin = ev.get("worst_norm_margin")
        if len(margins_f) == 2 and isinstance(cur_margin, (int, float)) and math.isfinite(float(cur_margin)):
            margins_f.append(float(cur_margin))
        if len(margins_f) >= 3:
            d1 = margins_f[-2] - margins_f[-3]
            d2 = margins_f[-1] - margins_f[-2]
            if d1 <= 0.02 and d2 <= 0.02:
                from .m3_coopt_and_routing import build_stagnation_field_linkage

                base_arch = args.get("baseline_archive_dir") or args.get("compare_archive_dir")
                curr_arch = args.get("archive_dir") or str(tpath.parent)
                linkage = build_stagnation_field_linkage(base_arch, curr_arch)
                stagnation_trigger = {
                    "stagnation_detected": True,
                    "rule": "AGENTS.md §6",
                    "recent_deltas": [round(d1, 4), round(d2, 4)],
                    "field_status": linkage["field_status"],
                    "recommended_tool": linkage["recommended_field_tool"],
                    "action": str(linkage["action"])[:140],
                    "cost_solves": 0,
                }

    out: dict[str, Any] = {
        "status": "HFSS_DIAGNOSTIC",
        "artifact": artifact_label,
        "port_order": port_order,
        "z0_ohm": z0_ohm,
        "freq_range_ghz": [round(float(freqs[0]), 4), round(float(freqs[-1]), 4)],
        "hfss_measured": measured_sec,
        **({"stagnation_field_trigger": stagnation_trigger} if stagnation_trigger is not None else {}),
        "extrapolated_candidate": {
            "status": "CANDIDATE",
            "disclaimer": _EXTRAP_DISCLAIMER,
            "per_band_rf_shift": per_band_rf,
            "uniform_shift_check": shift_check,
        },
    }

    # Enforce strict <= 4000-char compact output budget (AGENTS.md Rule 7), preserving physical_alerts and isolation dips.
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        out["hfss_measured"]["port_zin_ohm"] = zin_samples[:3]
        out["hfss_measured"]["observed_dips_all_port"] = dips_all[:2]
        out["hfss_measured"]["notches_s21"] = notches_s21[:1]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        for b in out["hfss_measured"]["bands"]:
            b["failing_gates"] = b["failing_gates"][:3]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        out["hfss_measured"]["observed_dips_all_port"] = []
        out["hfss_measured"]["notches_s21"] = []
        out["hfss_measured"]["port_zin_ohm"] = zin_samples[:2]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        for b in out["hfss_measured"]["bands"]:
            b["failing_gates"] = b["failing_gates"][:1]
        out["hfss_measured"]["port_zin_ohm"] = zin_samples[:1]
        if isinstance(out.get("stagnation_field_trigger"), dict):
            out["stagnation_field_trigger"].pop("action", None)
    return out


def touchstone_calibrate(args: dict[str, Any]) -> dict[str, Any]:
    """Fit HFSS-calibrated 2.5D Space-Mapping surrogate and return physics-grounded candidate tuning advice."""
    tpath, artifact_label = _resolve_isolated_touchstone(args)
    wg_siw_out = _try_waveguide_siw_diagnose(args, tpath, artifact_label)
    if wg_siw_out is not None:
        return wg_siw_out
    geom = args.get("geometry")
    if not isinstance(geom, dict):
        raise ValueError("calibrate requires geometry dict matching the solved layout")
    bands = list(args.get("bands") or [])
    substrate = args.get("substrate") if isinstance(args.get("substrate"), dict) else None
    out = layout_circuit_25d.calibrate_from_hfss(geom, str(tpath), bands, substrate=substrate)
    out["artifact"] = artifact_label
    # Enforce compact <= 4000-char tool-output budget for low-latency DSH context turns.
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        out["top_gate_sensitivities"] = list(out.get("top_gate_sensitivities") or [])[:3]
        out["recommended_adjustments"] = list(out.get("recommended_adjustments") or [])[:4]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        out["geometry_warnings"] = list(out.get("geometry_warnings") or [])[:2]
        out["recommended_adjustments"] = list(out.get("recommended_adjustments") or [])[:2]
        out["top_gate_sensitivities"] = list(out.get("top_gate_sensitivities") or [])[:2]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        out["geometry_warnings"] = []
    return out


_COMPILE_TOPOLOGY_SCHEMA_HINT = (
    "Templates: wilkinson(...) | wilkinson_1to4(f0_ghz?,...) | wilkinson_unequal(...) | branchline(...) | rat_race(f0_ghz=3.5,...) | "
    "siw_bpf(...) | siw_coupler(f0_ghz=10.0,...) | coupled_line_bpf(f0_ghz?|section_*,...) | hairpin_bpf(f0_ghz?,...) | "
    "patch_array_2x2(f0_ghz=5.8,...) | wr34_hplane_tee(...) | waveguide_iris_filter(...). "
    "All planar templates & PlanarGraphIR accept attach_sma_connectors=true and export_fab=true (DXF/STEP/BOM). "
    "Also accepts PlanarGraphIR OR Solid3DIR. Call {'describe_schema':true} for full JSON schema."
)


def _compile_topology_schema_dict() -> dict[str, Any]:
    """Return compact self-describing schema for 2D/2.5D templates, PlanarGraphIR, PCells, and 3D Solid3DIR."""
    return {
        "templates": {
            "wilkinson": {
                "required": ["w50_mm", "w_arm_mm", "l_arm_mm"],
                "optional": {"smd_package": "0603 (0402|0603|0805|1206)", "gap_mm": "auto per smd_package", "feed_l_mm": 6.0, "r_ohm": 100.0, "attach_sma_connectors": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "wilkinson_1to4": {
                "required": [],
                "optional": {"f0_ghz": "auto-sizes w50/w70/l_arm", "w50_mm": 1.6, "w70_mm": 0.9, "l_arm_mm": 12.9, "smd_package": "0603", "r_ohm": 100.0, "jog_v_mm": 3.2, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "wilkinson_unequal": {
                "required": [],
                "optional": {"w50_mm": 1.6, "w_arm_hi_mm": 0.6, "w_arm_lo_mm": 1.2, "l_arm_mm": 13.0, "r_ohm": 120.0, "w_match_hi_mm": None, "w_match_lo_mm": None, "l_match_mm": 0.0, "smd_package": "0603", "gap_mm": None, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "branchline": {
                "required": ["w_series_mm", "w_shunt_mm", "l_series_mm", "l_shunt_mm"],
                "optional": {"feed_w_mm": 1.6, "feed_l_mm": 6.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "rat_race": {
                "required": [],
                "optional": {"f0_ghz": 3.5, "w50_mm": None, "w_ring_mm": None, "radius_mm": None, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "patch_array_2x2": {
                "required": [],
                "optional": {"f0_ghz": 5.8, "patch_l_mm": None, "patch_w_mm": None, "elem_spacing_mm": None, "inset_depth_mm": None, "inset_gap_mm": None, "w50_mm": None, "w70_mm": None, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "siw_coupler": {
                "required": [],
                "optional": {"f0_ghz": 10.0, "L_slot_mm": None, "siw_ch_width_mm": None, "w_taper_end_mm": None, "w50_mm": None, "feed_l_mm": 4.0, "taper_l_mm": 4.0, "wall_pitch_mm": 0.95, "wall_drill_mm": 0.5, "siw_max_freq_ghz": None, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "siw_bpf": {
                "required": ["L_cav_mm", "y_io_mm", "y_mid_mm", "w_taper_end_mm"],
                "optional": {
                    "n_cavities": 3,
                    "L_mid_mm": "defaults to L_cav_mm",
                    "siw_width_mm": 12.6,
                    "w50_mm": 1.6,
                    "wall_pitch_mm": 0.95,
                    "wall_drill_mm": 0.5,
                    "iris_drill_mm": 0.6,
                    "siw_max_freq_ghz": 12.0,
                    "attach_sma_connectors": False,
                    "export_fab": False,
                    "grid_mm": 0.1,
                    "substrate": "dict",
                },
            },
            "coupled_line_bpf": {
                "required": [],
                "optional": {"f0_ghz": "auto-sizes 3 sections", "section_widths_mm": None, "section_gaps_mm": None, "section_lengths_mm": None, "n_sections": 3, "fbw": 0.10, "w50_mm": None, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "hairpin_bpf": {
                "required": [],
                "optional": {"f0_ghz": "auto-sizes resonator/tap", "n_resonators": 3, "res_length_mm": None, "res_width_mm": None, "arm_gap_mm": 1.0, "coupling_gaps_mm": "list[float]", "tap_offset_mm": None, "w50_mm": None, "feed_l_mm": 5.0, "attach_sma_connectors": False, "export_fab": False, "grid_mm": 0.1, "substrate": "dict"},
            },
            "wr34_hplane_tee": {
                "required": ["d_sep_mm", "x_iris_mm", "p_iris_mm"],
                "optional": {"w_sep_mm": 1.2, "t_iris_mm": 1.2, "fillet_mm": 0.35, "a_mm": 8.636, "b_mm": 4.318},
            },
            "waveguide_iris_filter": {
                "required": ["cav_lengths_mm", "iris_widths_mm"],
                "optional": {"iris_thickness_mm": 1.2, "a_mm": 8.636, "b_mm": 4.318, "feed_l_mm": 6.0, "fillet_mm": 0.25},
            },
        },
        "planar_graph_ir": {
            "components": "[{id, pcell, params, anchor?: {x, y, angle_deg}}]",
            "connections": "[{src: '<id>.<port>', dst: '<id>.<port>', offset_mm?: [dx, dy]}]",
            "ports": "[{name, target: '<id>.<port>', port_type: 'lumped'|'wave'|'sma', extend_to_board_edge: true}]",
            "resistors": "[{name, p1: '<id>.<port>', p2: '<id>.<port>', resistance_ohm, width_mm: 0.8, overlap_mm: 0.2, smd_package?: '0603'}]",
            "vias": "[{name, x, y, drill_mm, solid: true}]",
            "via_fences": "[{name, role:'siw_wall', points:[[x0,y0],[x1,y1]], pitch_mm, drill_mm, siw_max_freq_ghz, er}]",
            "attach_sma_connectors": "bool (auto-assemble 3D edge-launch SMA connectors in HFSS)",
            "substrate": "{name, er, tand, height_mm, copper_thickness_mm}",
            "options": {"board_mm": "optional", "board_margin_mm": 6.0, "grid_mm": 0.1, "render_3d": False, "output_dir": "optional"},
        },
        "solid_3d_ir": {
            "name": "str (ASCII, default RF_Solid3D)",
            "material": "vacuum|air|...",
            "er": 1.0,
            "fillet_edges_mm": 0.0,
            "ops": "[{name, op:'union'|'subtract', shape:'box'|'cylinder'|'loft_rect', origin_mm:[x,y,z], size_mm?:[dx,dy,dz], radius_mm?, height_mm?, axis?:'X'|'Y'|'Z'}]",
            "ports": "[{name, axis:'X'|'Y'|'Z', coord_mm, center_mm:[x,y,z], a_mm, b_mm, e_field_axis?:'Z', modes?:1|2}]",
            "options": {"output_dir": "optional"},
        },
        "pcells": {
            "straight": {"params": ["length_mm", "width_mm"], "ports": ["o1", "o2"]},
            "bend90": {"params": ["width_mm", "direction('left'|'right')", "miter_frac=0.0", "ext_mm=0.0"], "ports": ["o1", "o2"]},
            "taper": {"params": ["length_mm", "w1_mm", "w2_mm"], "ports": ["o1", "o2"]},
            "tee": {
                "params": ["w_in_mm", "w_left_mm?", "w_right_mm?", "style('shunt'|'split')", "direction('left'|'right')", "stem_mm=0.0"],
                "ports": ["o1", "o2", "o3"],
                "note": "shunt: o1(-X)->o3(+X), o2(+Y/-Y); split: o1(-X)->o2(+Y),o3(-Y)",
            },
            "cross": {"params": ["w_h_mm", "w_v_mm", "arm_mm=0.0"], "ports": ["o1", "o2", "o3", "o4"]},
            "open_stub": {"params": ["length_mm", "width_mm"], "ports": ["o1"]},
            "coupled_line": {"params": ["length_mm", "width_mm", "gap_mm"], "ports": ["o1", "o2", "o3", "o4"]},
            "patch": {"params": ["length_mm", "width_mm", "inset_depth_mm=0.0", "inset_gap_mm=0.0", "feed_width_mm=0.0"], "ports": ["o1"]},
            "pad": {"params": ["length_mm", "width_mm"], "ports": ["o1", "o2"]},
        },
    }


_ACTION_HINTS = {
    "microstrip": "payload needs freq_ghz and z0_ohm (number/list) or width_mm/widths_mm or (z0e_ohm, z0o_ohm) or (length_mm, freqs_ghz); optional er, h_mm, t_mm, tand",
    "preflight": "payload needs board_mm ([xmin,ymin,xmax,ymax] or [w,h]), traces ([{name,width_mm,points}]), ports ([{name,axis,x,y,width}]) OR port-snapping PlanarGraphIR ({components,connections,ports})",
    "compile_topology": _COMPILE_TOPOLOGY_SCHEMA_HINT,
    "prescreen": "payload accepts 1D elements (n_ports, elements, start_ghz, stop_ghz, points), 2.5D geometry ({geometry:{board_mm,traces,ports,...}, ...}), OR synthesis ({synthesize:'dual_band_unequal_wilkinson'|'dual_band_stub_unequal'|'siw_bpf'|'wr34_hplane_tee', ...})",
    "diagnose": "payload needs touchstone_path (or artifact_id) inside active trial directory, and bands ([{name, band_ghz:[lo,hi], ...gates}]) or topology_kind='siw_bpf'|'wr34_hplane_tee' with current_params",
    "calibrate": "payload needs touchstone_path (or artifact_id), geometry ({board_mm,traces,ports,...}), and bands ([{name, band_ghz:[lo,hi], ...gates}]); optional substrate",
}


def _resolve_compile_out_dir(args: dict[str, Any], key_obj: Any, prefix: str = "rf_compiled") -> Path:
    import hashlib as _hashlib
    import tempfile as _tempfile

    repo_root = Path(__file__).resolve().parents[1]
    runs_root = (repo_root / "runs").resolve()
    tmp_root = Path(_tempfile.gettempdir()).resolve()
    raw_out = args.get("output_dir")
    if raw_out:
        cand = Path(str(raw_out))
        spill_dir = (cand if cand.is_absolute() else repo_root / cand).resolve()
        if not (spill_dir.is_relative_to(runs_root) or spill_dir.is_relative_to(tmp_root)):
            key = _hashlib.sha256(json.dumps({"out": str(cand), "key": key_obj}, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
            spill_dir = tmp_root / f"{prefix}_{key}"
    else:
        key = _hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
        spill_dir = tmp_root / f"{prefix}_{key}"
    spill_dir.mkdir(parents=True, exist_ok=True)
    return spill_dir


def compile_topology_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Compile a declarative 2D/2.5D PlanarGraphIR or 3D Solid3DIR (or template) with preflight & B-Rep audit."""
    from rf_agent.modeling.compiler_2d import compile_planar_graph
    from rf_agent.modeling.pcells import (
        build_branchline_graph,
        build_coupled_line_bpf_graph,
        build_hairpin_bpf_graph,
        build_patch_array_2x2_graph,
        build_rat_race_graph,
        build_siw_bpf_graph,
        build_siw_coupler_graph,
        build_unequal_wilkinson_graph,
        build_wilkinson_1to4_graph,
        build_wilkinson_graph,
    )

    if args.get("describe_schema"):
        return {"status": "SCHEMA", "schema": _compile_topology_schema_dict()}

    tmpl = str(args.get("template", "")).lower().strip()
    is_solid_3d = tmpl in ("wr34_hplane_tee", "waveguide_iris_filter") or ("ops" in args and "components" not in args)
    if is_solid_3d:
        from rf_agent.modeling.compiler_3d import (
            build_waveguide_iris_filter_ir,
            build_wr34_hplane_tee_ir,
            compile_solid_3d,
        )
        from rf_agent.modeling.ir import Solid3DIR

        if tmpl == "wr34_hplane_tee":
            ir3d = build_wr34_hplane_tee_ir(
                d_sep_mm=float(args["d_sep_mm"]),
                x_iris_mm=float(args["x_iris_mm"]),
                p_iris_mm=float(args["p_iris_mm"]),
                w_sep_mm=float(args.get("w_sep_mm", 1.2)),
                t_iris_mm=float(args.get("t_iris_mm", 1.2)),
                fillet_mm=float(args.get("fillet_mm", 0.35)),
                a_mm=float(args.get("a_mm", 8.636)),
                b_mm=float(args.get("b_mm", 4.318)),
                name=str(args.get("name", "wr34_hplane_tee")),
            )
        elif tmpl == "waveguide_iris_filter":
            ir3d = build_waveguide_iris_filter_ir(
                cav_lengths_mm=[float(x) for x in args["cav_lengths_mm"]],
                iris_widths_mm=[float(x) for x in args["iris_widths_mm"]],
                iris_thickness_mm=float(args.get("iris_thickness_mm", 1.2)),
                a_mm=float(args.get("a_mm", 8.636)),
                b_mm=float(args.get("b_mm", 4.318)),
                feed_l_mm=float(args.get("feed_l_mm", 6.0)),
                fillet_mm=float(args.get("fillet_mm", 0.25)),
                name=str(args.get("name", "wg_iris_filter")),
            )
        else:
            ir3d = Solid3DIR.model_validate(args)

        out_dir = _resolve_compile_out_dir(args, ir3d.model_dump(), prefix="rf_solid3d")
        try:
            compiled_3d = compile_solid_3d(ir3d, out_dir / f"{ir3d.name}.step")
        except (ValueError, RuntimeError) as exc:
            return {
                "status": "FAILED",
                "kind": "solid_3d",
                "passed": False,
                "error": str(exc),
                "fix_hint": "Check port axis/coord_mm/center_mm align with an external planar face and Boolean ops produce 1 manifold solid.",
            }
        solid_payload = {
            "kind": "solid_3d",
            "step_path": compiled_3d.step_path,
            "solid_3d_ir": ir3d.model_dump(),
            "brep_audit": compiled_3d.brep_audit,
            "expected_volumes_mm3": compiled_3d.expected_volumes_mm3,
            "ports": compiled_3d.legacy_layout.get("ports") or [],
        }
        solid_json = out_dir / "compiled_solid_3d.json"
        solid_json.write_text(json.dumps(solid_payload, indent=2), encoding="utf-8")
        out_s3d = {
            "status": "COMPILED",
            "kind": "solid_3d",
            "passed": True,
            "step_path": compiled_3d.step_path,
            "compiled_layout_path": str(solid_json),
            "brep_audit": {k: v for k, v in compiled_3d.brep_audit.items() if k != "grounded_ports"},
            "expected_volumes_mm3": compiled_3d.expected_volumes_mm3,
            "port_count": len(compiled_3d.port_anchors),
        }
        if args.get("export_fab"):
            from rf_agent.modeling.fab_export import export_manufacturing_package

            out_s3d["fab_package"] = export_manufacturing_package(
                compiled_3d,
                out_dir / "fab",
                device_name=str(args.get("name") or tmpl or "rf_solid3d"),
            )
        return out_s3d

    if tmpl == "branchline":
        graph = build_branchline_graph(
            w_series_mm=float(args["w_series_mm"]),
            w_shunt_mm=float(args["w_shunt_mm"]),
            l_series_mm=float(args["l_series_mm"]),
            l_shunt_mm=float(args["l_shunt_mm"]),
            feed_w_mm=float(args.get("feed_w_mm", 1.6)),
            feed_l_mm=float(args.get("feed_l_mm", 6.0)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "wilkinson":
        graph = build_wilkinson_graph(
            w50_mm=float(args["w50_mm"]),
            w_arm_mm=float(args["w_arm_mm"]),
            l_arm_mm=float(args["l_arm_mm"]),
            gap_mm=float(args["gap_mm"]) if args.get("gap_mm") is not None else None,
            smd_package=str(args["smd_package"]) if args.get("smd_package") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 6.0)),
            r_ohm=float(args.get("r_ohm", 100.0)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "siw_bpf":
        graph = build_siw_bpf_graph(
            L_cav_mm=float(args["L_cav_mm"]),
            y_io_mm=float(args["y_io_mm"]),
            y_mid_mm=float(args["y_mid_mm"]),
            w_taper_end_mm=float(args["w_taper_end_mm"]),
            n_cavities=int(args.get("n_cavities", 3)),
            L_mid_mm=float(args["L_mid_mm"]) if args.get("L_mid_mm") is not None else None,
            siw_width_mm=float(args.get("siw_width_mm", 12.6)),
            w50_mm=float(args.get("w50_mm", 1.6)),
            feed_l_mm=float(args.get("feed_l_mm", 4.0)),
            taper_l_mm=float(args.get("taper_l_mm", 4.0)),
            wall_pitch_mm=float(args.get("wall_pitch_mm", 0.95)),
            wall_drill_mm=float(args.get("wall_drill_mm", 0.5)),
            iris_drill_mm=float(args.get("iris_drill_mm", 0.6)),
            siw_max_freq_ghz=float(args.get("siw_max_freq_ghz", 12.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "wilkinson_1to4":
        graph = build_wilkinson_1to4_graph(
            f0_ghz=float(args["f0_ghz"]) if args.get("f0_ghz") is not None else None,
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            w70_mm=float(args["w70_mm"]) if args.get("w70_mm") is not None else None,
            l_arm_mm=float(args["l_arm_mm"]) if args.get("l_arm_mm") is not None else None,
            smd_package=str(args.get("smd_package", "0603")),
            r_ohm=float(args.get("r_ohm", 100.0)),
            jog_v_mm=float(args.get("jog_v_mm", 3.2)),
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "coupled_line_bpf":
        graph = build_coupled_line_bpf_graph(
            section_widths_mm=[float(x) for x in args["section_widths_mm"]] if args.get("section_widths_mm") is not None else None,
            section_gaps_mm=[float(x) for x in args["section_gaps_mm"]] if args.get("section_gaps_mm") is not None else None,
            section_lengths_mm=[float(x) for x in args["section_lengths_mm"]] if args.get("section_lengths_mm") is not None else None,
            f0_ghz=float(args["f0_ghz"]) if args.get("f0_ghz") is not None else None,
            n_sections=int(args.get("n_sections", 3)),
            fbw=float(args.get("fbw", 0.10)),
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "hairpin_bpf":
        graph = build_hairpin_bpf_graph(
            f0_ghz=float(args["f0_ghz"]) if args.get("f0_ghz") is not None else None,
            n_resonators=int(args.get("n_resonators", 3)),
            res_length_mm=float(args["res_length_mm"]) if args.get("res_length_mm") is not None else None,
            res_width_mm=float(args["res_width_mm"]) if args.get("res_width_mm") is not None else None,
            arm_gap_mm=float(args.get("arm_gap_mm", 1.0)),
            coupling_gaps_mm=[float(x) for x in args["coupling_gaps_mm"]] if args.get("coupling_gaps_mm") is not None else None,
            tap_offset_mm=float(args["tap_offset_mm"]) if args.get("tap_offset_mm") is not None else None,
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "rat_race":
        graph = build_rat_race_graph(
            f0_ghz=float(args.get("f0_ghz", 3.5)),
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            w_ring_mm=float(args["w_ring_mm"]) if args.get("w_ring_mm") is not None else None,
            radius_mm=float(args["radius_mm"]) if args.get("radius_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "patch_array_2x2":
        graph = build_patch_array_2x2_graph(
            f0_ghz=float(args.get("f0_ghz", 5.8)),
            patch_l_mm=float(args["patch_l_mm"]) if args.get("patch_l_mm") is not None else None,
            patch_w_mm=float(args["patch_w_mm"]) if args.get("patch_w_mm") is not None else None,
            elem_spacing_mm=float(args["elem_spacing_mm"]) if args.get("elem_spacing_mm") is not None else None,
            inset_depth_mm=float(args["inset_depth_mm"]) if args.get("inset_depth_mm") is not None else None,
            inset_gap_mm=float(args["inset_gap_mm"]) if args.get("inset_gap_mm") is not None else None,
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            w70_mm=float(args["w70_mm"]) if args.get("w70_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "siw_coupler":
        graph = build_siw_coupler_graph(
            f0_ghz=float(args.get("f0_ghz", 10.0)),
            L_slot_mm=float(args["L_slot_mm"]) if args.get("L_slot_mm") is not None else None,
            siw_ch_width_mm=float(args["siw_ch_width_mm"]) if args.get("siw_ch_width_mm") is not None else None,
            w_taper_end_mm=float(args["w_taper_end_mm"]) if args.get("w_taper_end_mm") is not None else None,
            w50_mm=float(args["w50_mm"]) if args.get("w50_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 4.0)),
            taper_l_mm=float(args.get("taper_l_mm", 4.0)),
            wall_pitch_mm=float(args.get("wall_pitch_mm", 0.95)),
            wall_drill_mm=float(args.get("wall_drill_mm", 0.5)),
            siw_max_freq_ghz=float(args["siw_max_freq_ghz"]) if args.get("siw_max_freq_ghz") is not None else None,
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    elif tmpl == "wilkinson_unequal":
        graph = build_unequal_wilkinson_graph(
            w50_mm=float(args.get("w50_mm", 1.6)),
            w_arm_hi_mm=float(args.get("w_arm_hi_mm", 0.6)),
            w_arm_lo_mm=float(args.get("w_arm_lo_mm", 1.2)),
            l_arm_mm=float(args.get("l_arm_mm", 13.0)),
            r_ohm=float(args.get("r_ohm", 120.0)),
            w_match_hi_mm=float(args["w_match_hi_mm"]) if args.get("w_match_hi_mm") is not None else None,
            w_match_lo_mm=float(args["w_match_lo_mm"]) if args.get("w_match_lo_mm") is not None else None,
            l_match_mm=float(args.get("l_match_mm", 0.0)),
            smd_package=str(args.get("smd_package", "0603")),
            gap_mm=float(args["gap_mm"]) if args.get("gap_mm") is not None else None,
            feed_l_mm=float(args.get("feed_l_mm", 5.0)),
            attach_sma_connectors=bool(args.get("attach_sma_connectors", False)),
            substrate=args.get("substrate"),
            grid_mm=float(args.get("grid_mm", 0.1)),
        )
    else:
        graph = args

    if "attach_sma_connectors" in args:
        if isinstance(graph, dict):
            graph = {**graph, "attach_sma_connectors": bool(args["attach_sma_connectors"])}
        else:
            graph.attach_sma_connectors = bool(args["attach_sma_connectors"])

    compiled = compile_planar_graph(graph)
    pf = layout_preflight({
        **compiled.legacy_layout,
        "render_3d": bool(args.get("render_3d", False)),
        **({"output_dir": args["output_dir"]} if args.get("output_dir") else {}),
    })
    siw_ok = all(
        bool(a.get("siw_leakage_ok", True))
        for a in (compiled.via_fence_audits or [])
        if a.get("role") == "siw_wall"
    )
    out: dict[str, Any] = {
        "status": "COMPILED",
        "kind": compiled.kind,
        "board_mm": compiled.board_mm,
        "layer_areas_mm2": compiled.layer_areas_mm2,
        "expected_volumes_mm3": compiled.expected_volumes_mm3,
        "port_count": len(compiled.port_anchors),
        "resistor_count": len(compiled.resistors),
        "passed": bool(pf["passed"] and compiled.drc_summary.get("passed", True) and siw_ok),
        "drc": compiled.drc_summary,
        "legacy_layout": compiled.legacy_layout,
    }
    if compiled.via_fence_audits:
        out["via_fence_audits"] = compiled.via_fence_audits
        out["vias_total"] = len(compiled.vias) + sum(int(a.get("count", 0)) for a in compiled.via_fence_audits)
    if args.get("export_fab"):
        from rf_agent.modeling.fab_export import export_manufacturing_package

        fab_dir = _resolve_compile_out_dir(args, compiled.legacy_layout) / "fab"
        out["fab_package"] = export_manufacturing_package(
            compiled,
            fab_dir,
            device_name=str(args.get("name") or tmpl or "rf_device"),
        )
    if "visual_self_check" in pf:
        out["visual_self_check"] = pf["visual_self_check"]
    if len(json.dumps(out, ensure_ascii=False)) > 3950:
        spill_dir = _resolve_compile_out_dir(args, compiled.legacy_layout)
        lay_file = spill_dir / "compiled_layout.json"
        lay_file.write_text(json.dumps(compiled.legacy_layout, indent=2), encoding="utf-8")
        out.pop("legacy_layout", None)
        out["compiled_layout_path"] = str(lay_file)
    if len(json.dumps(out, ensure_ascii=False)) > 3950 and isinstance(out.get("visual_self_check"), dict):
        out["visual_self_check"].pop("multimodal_prompt", None)
        out["visual_self_check"].pop("marks", None)
    return out


def design_assist(args: dict[str, Any]) -> dict[str, Any]:
    """Single fused RF design assistant routing microstrip sizing, layout preflight, compile_topology, prescreen, diagnose, and calibrate."""
    action = str(args.get("action", ""))
    if action not in _ACTION_HINTS:
        raise ValueError(
            f"Unsupported rf_design_assist action={action!r}; choose 'microstrip', 'preflight', 'compile_topology', 'prescreen', 'diagnose', or 'calibrate'"
        )
    payload = args.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(f"rf_design_assist(action={action!r}) requires dict payload: {_ACTION_HINTS[action]}")
    try:
        if action == "microstrip":
            out = microstrip_calc(payload)
        elif action == "preflight":
            out = layout_preflight(payload)
            out.setdefault("status", "PASSED" if out.get("passed") else "FAILED")
        elif action == "compile_topology":
            out = compile_topology_tool(payload)
        elif action == "prescreen":
            out = circuit_prescreen(payload)
        elif action == "diagnose":
            out = touchstone_diagnose(payload)
        else:
            out = touchstone_calibrate(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{action} invalid input ({exc!s}). Expected: {_ACTION_HINTS[action]}") from exc
    out["action"] = action
    return out


def handle_design_assist(policy: Any, **kwargs: Any) -> dict[str, Any]:
    return design_assist(kwargs)
