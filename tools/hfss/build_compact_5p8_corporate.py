"""Compact 5.8 GHz 1-to-4 folded corporate Wilkinson divider builder & HFSS solver."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hfss_common import (
    SUBSTRATE,
    assert_ascii_short_path,
    configure_setup,
    create_airbox,
    create_non_model_mesh_box,
    ensure_substrate,
    launch_hfss,
    long_path,
    publish_artifacts,
    solve_and_export,
)
from rf_agent.devices_v3.parametric_hfss import fillet_path, trace_polygon


def _path_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _check_grid(name: str, value: float) -> None:
    if abs(value * 10.0 - round(value * 10.0)) > 1e-8:
        raise ValueError(f"{name}={value} is not on the 0.1 mm grid")


def build_geometry_spec(args: argparse.Namespace) -> dict:
    """Construct all 2D routes, pads, resistors, ports, and clearances on the 0.1 mm grid."""
    for field in (
        "w50",
        "w70",
        "r50",
        "r70",
        "half_sep",
        "parent_fold_x",
        "parent_fold_y_off",
        "parent_arm_rise",
        "child_fold_x",
        "child_fold_y_off",
        "child_arm_rise",
        "parent_res_off",
        "child_res_off",
        "x_child",
        "board_half_x",
        "y_in",
        "y_tee1",
        "y_bend",
        "y_tee2",
        "y_out",
        "taper",
    ):
        _check_grid(field, getattr(args, field))

    w50 = round(args.w50, 3)
    w70 = round(args.w70, 3)
    r50 = round(max(args.r50, math.ceil((w50 / 2.0 + 0.1) * 10.0) / 10.0), 3)
    r70 = round(max(args.r70, math.ceil((w70 / 2.0 + 0.1) * 10.0) / 10.0), 3)
    half_sep = round(args.half_sep, 3)

    y_in = round(args.y_in, 3)
    y_tee1 = round(args.y_tee1, 3)
    y_end1 = round(y_tee1 + args.parent_arm_rise, 3)
    y_bend = round(args.y_bend, 3)
    y_tee2 = round(args.y_tee2, 3)
    y_end2 = round(y_tee2 + args.child_arm_rise, 3)
    y_out = round(args.y_out, 3)
    x_child = round(args.x_child, 3)
    board_half_x = round(args.board_half_x, 3)
    taper = round(args.taper, 3)

    routes: dict[str, dict] = {}
    taper_polys: list[dict] = []
    shapely_routes: dict[str, Polygon] = {}
    shapely_pads: dict[str, Polygon] = {}

    def add_route(tag: str, pts: list[tuple[float, float]], width: float, radius: float = 0.0) -> None:
        xy = fillet_path(pts, radius) if len(pts) > 2 and radius > 0 else pts
        outline = trace_polygon(xy, width)
        poly = Polygon(outline)
        if not poly.is_valid:
            raise ValueError(f"Invalid trace polygon for {tag}")
        shapely_routes[tag] = poly
        routes[tag] = {
            "path_mm": [[round(p[0], 4), round(p[1], 4)] for p in pts],
            "width_mm": width,
            "bend_radius_mm": radius if len(pts) > 2 else 0.0,
            "filleted_length_mm": round(_path_length(xy), 4),
            "outline_mm": [[round(p[0], 4), round(p[1], 4)] for p in outline],
        }

    # Input 50-ohm line
    add_route("InputFeed", [(0.0, y_in), (0.0, round(y_tee1 + 0.1, 3))], w50, 0.0)

    resistors: list[dict] = []
    pads: list[dict] = []

    def add_resistor(tag: str, cx: float, y_end: float, res_off: float) -> None:
        y_res = round(y_end + res_off, 3)
        y0 = round(y_res - 0.3, 3)
        y1 = round(y_res + 0.3, 3)
        for side, pname in ((-1, "N"), (1, "P")):
            x_a = round(cx + side * 0.2, 3)
            x_b = round(cx + side * 0.8, 3)
            px0, px1 = min(x_a, x_b), max(x_a, x_b)
            pad_name = f"{tag}Pad{pname}"
            pads.append({"name": pad_name, "x0": px0, "y0": y0, "x1": px1, "y1": y1})
            shapely_pads[pad_name] = box(px0, y0, px1, y1)
        resistors.append(
            {
                "name": tag,
                "x0": round(cx - 0.3, 3),
                "y0": y0,
                "x1": round(cx + 0.3, 3),
                "y1": y1,
                "center_mm": [cx, y_res],
                "resistance_ohm": 100.0,
                "footprint": "0402 F",
            }
        )

    # Stage 1 (Parent cell)
    p_fold_y = round(y_tee1 + args.parent_fold_y_off, 3)
    inter_start_y = round(y_end1 + taper - 0.1, 3) if taper > 0 else round(y_end1 - 0.1, 3)
    for sx, suffix in ((-1, "L"), (1, "R")):
        add_route(
            f"ParentArm{suffix}",
            [
                (0.0, y_tee1),
                (round(sx * args.parent_fold_x, 3), y_tee1),
                (round(sx * args.parent_fold_x, 3), p_fold_y),
                (round(sx * half_sep, 3), p_fold_y),
                (round(sx * half_sep, 3), round(y_end1 + 0.1, 3)),
            ],
            w70,
            r70,
        )
        if taper > 0:
            xc = round(sx * half_sep, 3)
            pts_t = [
                (round(xc - w70 / 2.0, 4), round(y_end1 - 0.1, 4)),
                (round(xc + w70 / 2.0, 4), round(y_end1 - 0.1, 4)),
                (round(xc + w50 / 2.0, 4), round(y_end1 + taper, 4)),
                (round(xc - w50 / 2.0, 4), round(y_end1 + taper, 4)),
            ]
            taper_polys.append({"name": f"ParentTaper{suffix}", "outline_mm": pts_t})
            shapely_routes[f"ParentTaper{suffix}"] = Polygon(pts_t)

        add_route(
            f"InterStage{suffix}",
            [
                (round(sx * half_sep, 3), inter_start_y),
                (round(sx * half_sep, 3), y_bend),
                (round(sx * x_child, 3), y_bend),
                (round(sx * x_child, 3), round(y_tee2 + 0.1, 3)),
            ],
            w50,
            r50,
        )
    add_resistor("Riso1", 0.0, y_end1, args.parent_res_off)

    # Stage 2 (Left & Right Child cells)
    c_fold_y = round(y_tee2 + args.child_fold_y_off, 3)
    out_start_y = round(y_end2 + taper - 0.1, 3) if taper > 0 else round(y_end2 - 0.1, 3)
    ports: list[dict] = [{"name": "P1", "x": 0.0, "y": y_in, "width_mm": w50, "role": "input"}]
    output_defs = [
        ("L", -1, -1, "P2"),  # Left-Outer: x = -x_child - half_sep
        ("L", -1, +1, "P3"),  # Left-Inner: x = -x_child + half_sep
        ("R", +1, -1, "P4"),  # Right-Inner: x = +x_child - half_sep
        ("R", +1, +1, "P5"),  # Right-Outer: x = +x_child + half_sep
    ]
    for suffix, sx_parent, sx_local, port_name in output_defs:
        xc_base = round(sx_parent * x_child, 3)
        x_out = round(xc_base + sx_local * half_sep, 3)
        x_fold = round(xc_base + sx_local * args.child_fold_x, 3)
        sub_tag = "O" if sx_parent == sx_local else "I"
        add_route(
            f"ChildArm{suffix}{sub_tag}",
            [
                (xc_base, y_tee2),
                (x_fold, y_tee2),
                (x_fold, c_fold_y),
                (x_out, c_fold_y),
                (x_out, round(y_end2 + 0.1, 3)),
            ],
            w70,
            r70,
        )
        if taper > 0:
            pts_t = [
                (round(x_out - w70 / 2.0, 4), round(y_end2 - 0.1, 4)),
                (round(x_out + w70 / 2.0, 4), round(y_end2 - 0.1, 4)),
                (round(x_out + w50 / 2.0, 4), round(y_end2 + taper, 4)),
                (round(x_out - w50 / 2.0, 4), round(y_end2 + taper, 4)),
            ]
            taper_polys.append({"name": f"ChildTaper{suffix}{sub_tag}", "outline_mm": pts_t})
            shapely_routes[f"ChildTaper{suffix}{sub_tag}"] = Polygon(pts_t)
        add_route(f"Output{suffix}{sub_tag}", [(x_out, out_start_y), (x_out, y_out)], w50, 0.0)
        ports.append({"name": port_name, "x": x_out, "y": y_out, "width_mm": w50, "role": "output"})

    add_resistor("RisoL", round(-x_child, 3), y_end2, args.child_res_off)
    add_resistor("RisoR", round(+x_child, 3), y_end2, args.child_res_off)

    # Connectivity & Clearance verification
    all_copper = unary_union(list(shapely_routes.values()) + list(shapely_pads.values()))
    if not all_copper.is_valid or all_copper.geom_type != "Polygon":
        raise ValueError(f"Expected single connected Polygon, got {all_copper.geom_type} (valid={all_copper.is_valid})")

    minx, miny, maxx, maxy = (round(v, 4) for v in all_copper.bounds)
    if minx <= -board_half_x + 0.4 or maxx >= board_half_x - 0.4:
        raise ValueError(f"Copper too close to board X edge: [{minx}, {maxx}] vs ±{board_half_x}")
    if abs(miny - y_in) > 1e-4 or abs(maxy - y_out) > 1e-4:
        raise ValueError(f"Port Y edges mismatch copper bounds: [{miny}, {maxy}] vs [{y_in}, {y_out}]")

    clearances = {
        "child_inner_fold_gap_mm": round(shapely_routes["ChildArmLI"].distance(shapely_routes["ChildArmRI"]), 4),
        "output_same_cell_gap_mm": round(shapely_routes["OutputLO"].distance(shapely_routes["OutputLI"]), 4),
        "output_inner_cell_gap_mm": round(shapely_routes["OutputLI"].distance(shapely_routes["OutputRI"]), 4),
        "edge_margin_x_mm": round(board_half_x - maxx, 4),
        "riso1_to_parent_fold_y_gap_mm": round((y_end1 + args.parent_res_off - 0.3) - (p_fold_y + w70 / 2.0), 4),
        "riso1_to_bend_y_gap_mm": round((y_bend - w50 / 2.0) - (y_end1 + args.parent_res_off + 0.3), 4),
        "bend_to_child_tee_y_gap_mm": round((y_tee2 - w70 / 2.0) - (y_bend + w50 / 2.0), 4),
        "risol_to_child_fold_y_gap_mm": round((y_end2 + args.child_res_off - 0.3) - (c_fold_y + w70 / 2.0), 4),
    }
    for k, v in clearances.items():
        if v < 0.4:
            raise ValueError(f"Clearance {k} too small: {v} mm (< 0.4 mm)")

    board_x = round(2.0 * board_half_x, 3)
    board_y = round(y_out - y_in, 3)
    return {
        "topology": "folded",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [board_x, board_y],
        "board_bounds_mm": {"x0": -board_half_x, "x1": board_half_x, "y0": y_in, "y1": y_out},
        "copper_bounds_mm": {"x0": minx, "x1": maxx, "y0": miny, "y1": maxy},
        "params": {
            "w50_mm": w50,
            "w70_mm": w70,
            "r50_mm": r50,
            "r70_mm": r70,
            "half_sep_mm": half_sep,
            "parent_fold_x_mm": args.parent_fold_x,
            "parent_fold_y_off_mm": args.parent_fold_y_off,
            "parent_arm_rise_mm": args.parent_arm_rise,
            "child_fold_x_mm": args.child_fold_x,
            "child_fold_y_off_mm": args.child_fold_y_off,
            "child_arm_rise_mm": args.child_arm_rise,
            "parent_res_off_mm": args.parent_res_off,
            "child_res_off_mm": args.child_res_off,
            "x_child_mm": x_child,
            "y_in_mm": y_in,
            "y_tee1_mm": y_tee1,
            "y_end1_mm": y_end1,
            "y_bend_mm": y_bend,
            "y_tee2_mm": y_tee2,
            "y_end2_mm": y_end2,
            "y_out_mm": y_out,
            "taper_mm": taper,
            "max_mesh_mm": args.max_mesh_mm,
            "max_delta_s": args.max_delta_s,
            "max_passes": args.max_passes,
        },
        "sweep": {
            "start_ghz": args.start_ghz,
            "stop_ghz": args.stop_ghz,
            "points": args.sweep_points,
            "sweep_type": args.sweep_type,
        },
        "clearances_mm": clearances,
        "routes": routes,
        "taper_polygons": taper_polys,
        "pads": pads,
        "resistors": resistors,
        "ports": ports,
    }


def _fillet_any(pts: list[tuple[float, float]], radius: float, n_arc: int = 8) -> list[tuple[float, float]]:
    """Fillet a 2D polyline with arbitrary corner angles using circular arcs."""
    arr = [np.array(p, dtype=float) for p in pts]
    out = [arr[0]]
    for i in range(1, len(arr) - 1):
        p0, p1, p2 = arr[i - 1], arr[i], arr[i + 1]
        v1 = p0 - p1
        v2 = p2 - p1
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        u1 = v1 / l1
        u2 = v2 / l2
        ang = math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0)))
        if abs(ang - math.pi) < 1e-6 or radius <= 0:
            out.append(p1)
            continue
        trim = radius / math.tan(ang / 2.0)
        if trim >= min(l1, l2) * 0.99:
            raise ValueError(f"Fillet radius {radius} too large for corner {i} (trim={trim:.3f}, seg={min(l1,l2):.3f})")
        t1 = p1 + u1 * trim
        t2 = p1 + u2 * trim
        bis = u1 + u2
        bis /= np.linalg.norm(bis)
        center = p1 + bis * (radius / math.sin(ang / 2.0))
        a1 = math.atan2(t1[1] - center[1], t1[0] - center[0])
        a2 = math.atan2(t2[1] - center[1], t2[0] - center[0])
        da = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
        for k in range(n_arc + 1):
            a = a1 + da * (k / n_arc)
            out.append(center + radius * np.array([math.cos(a), math.sin(a)]))
    out.append(arr[-1])
    return [(float(p[0]), float(p[1])) for p in out]


def build_smooth_geometry_spec(args: argparse.Namespace) -> dict:
    """Construct compact 1-to-4 divider using wk_5.8_smooth single-bend cells + 45-deg S-bends."""
    for field in (
        "w50",
        "w70",
        "half_sep",
        "arm_len",
        "taper",
        "res_off",
        "s_bend_radius",
        "x_child",
        "board_half_x",
        "y_in",
        "y_tee1",
        "y_tee2",
        "y_out",
    ):
        _check_grid(field, getattr(args, field))

    w50 = round(args.w50, 3)
    w70 = round(args.w70, 3)
    half_sep = round(args.half_sep, 3)
    arm_len = round(args.arm_len, 3)
    taper = round(args.taper, 3)
    res_off = round(args.res_off, 3)
    s_rad = round(args.s_bend_radius, 3)
    x_child = round(args.x_child, 3)
    board_half_x = round(args.board_half_x, 3)
    y_in = round(args.y_in, 3)
    y_tee1 = round(args.y_tee1, 3)
    y_end1 = round(y_tee1 + arm_len, 3)
    y_tee2 = round(args.y_tee2, 3)
    y_end2 = round(y_tee2 + arm_len, 3)
    y_out = round(args.y_out, 3)

    routes: dict[str, dict] = {}
    taper_polys: list[dict] = []
    pads: list[dict] = []
    resistors: list[dict] = []
    shapely_routes: dict[str, Polygon] = {}
    shapely_pads: dict[str, Polygon] = {}

    def add_route(tag: str, pts: list[tuple[float, float]], width: float, radius: float = 0.0) -> None:
        xy = _fillet_any(pts, radius) if len(pts) > 2 and radius > 0 else pts
        outline = trace_polygon(xy, width)
        poly = Polygon(outline)
        if not poly.is_valid:
            raise ValueError(f"Invalid trace polygon for {tag}")
        shapely_routes[tag] = poly
        routes[tag] = {
            "path_mm": [[round(p[0], 4), round(p[1], 4)] for p in pts],
            "width_mm": width,
            "bend_radius_mm": radius if len(pts) > 2 else 0.0,
            "filleted_length_mm": round(_path_length(xy), 4),
            "outline_mm": [[round(p[0], 4), round(p[1], 4)] for p in outline],
        }

    def add_box_route(tag: str, x0: float, y0: float, x1: float, y1: float, width: float, eff_len: float) -> None:
        outline = [(round(x0, 4), round(y0, 4)), (round(x1, 4), round(y0, 4)), (round(x1, 4), round(y1, 4)), (round(x0, 4), round(y1, 4))]
        poly = box(x0, y0, x1, y1)
        shapely_routes[tag] = poly
        routes[tag] = {
            "path_mm": [[round(0.5 * (x0 + x1), 4), round(y0, 4)], [round(0.5 * (x0 + x1), 4), round(y1, 4)]],
            "width_mm": width,
            "bend_radius_mm": 0.0,
            "filleted_length_mm": round(eff_len, 4),
            "outline_mm": [[p[0], p[1]] for p in outline],
        }

    def add_smooth_cell(cell_tag: str, cx: float, y_tee: float, y_end: float, arm_names: tuple[str, str], res_name: str) -> None:
        add_box_route(
            f"{cell_tag}SplitBar",
            cx - (half_sep + w70 / 2.0),
            y_tee - w70 / 2.0,
            cx + (half_sep + w70 / 2.0),
            y_tee + w70 / 2.0,
            w70,
            2.0 * half_sep,
        )
        for side, arm_name in zip((-1, 1), arm_names):
            if not args.no_corner_fills:
                # 45-deg inside corner fill matching wk_5.8_smooth
                fill_pts = [
                    (round(cx + side * (w50 / 2.0 - 0.1), 4), round(y_tee - w70 / 2.0 - 0.5, 4)),
                    (round(cx + side * (w50 / 2.0 + 0.5), 4), round(y_tee - w70 / 2.0 + 0.1, 4)),
                    (round(cx + side * (w50 / 2.0 - 0.1), 4), round(y_tee - w70 / 2.0 + 0.1, 4)),
                ]
                taper_polys.append({"name": f"{arm_name}CornerFill", "outline_mm": fill_pts})
                shapely_routes[f"{arm_name}CornerFill"] = Polygon(fill_pts)

            xc = round(cx + side * half_sep, 4)
            add_box_route(arm_name, xc - w70 / 2.0, y_tee - w70 / 2.0, xc + w70 / 2.0, y_end, w70, arm_len + half_sep)

            if taper > 0:
                taper_pts = [
                    (round(xc - w70 / 2.0, 4), round(y_end - 0.1, 4)),
                    (round(xc + w70 / 2.0, 4), round(y_end - 0.1, 4)),
                    (round(xc + w50 / 2.0, 4), round(y_end + taper, 4)),
                    (round(xc - w50 / 2.0, 4), round(y_end + taper, 4)),
                ]
                taper_polys.append({"name": f"{arm_name}Taper", "outline_mm": taper_pts})
                shapely_routes[f"{arm_name}Taper"] = Polygon(taper_pts)

        if args.resistor_style == "direct":
            ry0 = round(y_end - 0.1, 3)
            ry1 = round(y_end + 0.7, 3)
            rx_half = round(half_sep - w50 / 2.0 + 0.1, 3)
            resistors.append(
                {
                    "name": res_name,
                    "x0": round(cx - rx_half, 3),
                    "y0": ry0,
                    "x1": round(cx + rx_half, 3),
                    "y1": ry1,
                    "center_mm": [cx, round(0.5 * (ry0 + ry1), 3)],
                    "resistance_ohm": 100.0,
                    "footprint": "0603 direct",
                }
            )
        else:
            y_res = round(y_end + res_off, 3)
            y0, y1 = round(y_res - 0.3, 3), round(y_res + 0.3, 3)
            for side, pname in ((-1, "N"), (1, "P")):
                xa, xb = round(cx + side * 0.2, 3), round(cx + side * args.pad_outer, 3)
                px0, px1 = min(xa, xb), max(xa, xb)
                pad_name = f"{res_name}Pad{pname}"
                pads.append({"name": pad_name, "x0": px0, "y0": y0, "x1": px1, "y1": y1})
                shapely_pads[pad_name] = box(px0, y0, px1, y1)
            resistors.append(
                {
                    "name": res_name,
                    "x0": round(cx - 0.3, 3),
                    "y0": y0,
                    "x1": round(cx + 0.3, 3),
                    "y1": y1,
                    "center_mm": [cx, y_res],
                    "resistance_ohm": 100.0,
                    "footprint": "0402 F",
                }
            )

    add_route("InputFeed", [(0.0, y_in), (0.0, round(y_tee1 + 0.1, 3))], w50, 0.0)
    add_smooth_cell("Parent", 0.0, y_tee1, y_end1, ("ParentArmL", "ParentArmR"), "Riso1")

    ports: list[dict] = [{"name": "P1", "x": 0.0, "y": y_in, "width_mm": w50, "role": "input"}]
    dx_stage = round(x_child - half_sep, 3)
    y_s_mid = round(0.5 * (y_end1 + taper + y_tee2), 1)
    y_s1 = round(y_s_mid - 0.5 * dx_stage, 1)
    y_s2 = round(y_s_mid + 0.5 * dx_stage, 1)

    for sx, suffix in ((-1, "L"), (1, "R")):
        add_route(
            f"InterStage{suffix}",
            [
                (round(sx * half_sep, 3), round(y_end1 + taper - 0.1, 3)),
                (round(sx * half_sep, 3), y_s1),
                (round(sx * x_child, 3), y_s2),
                (round(sx * x_child, 3), round(y_tee2 + 0.1, 3)),
            ],
            w50,
            s_rad,
        )
        add_smooth_cell(
            f"Child{suffix}",
            round(sx * x_child, 3),
            y_tee2,
            y_end2,
            (f"ChildArm{suffix}O", f"ChildArm{suffix}I") if sx < 0 else (f"ChildArm{suffix}I", f"ChildArm{suffix}O"),
            f"Riso{suffix}",
        )

    output_defs = [
        ("L", -1, -1, "O", "P2"),
        ("L", -1, +1, "I", "P3"),
        ("R", +1, -1, "I", "P4"),
        ("R", +1, +1, "O", "P5"),
    ]
    for suffix, sx_parent, sx_local, sub_tag, port_name in output_defs:
        xo = round(sx_parent * x_child + sx_local * half_sep, 3)
        add_route(f"Output{suffix}{sub_tag}", [(xo, round(y_end2 + taper - 0.1, 3)), (xo, y_out)], w50, 0.0)
        ports.append({"name": port_name, "x": xo, "y": y_out, "width_mm": w50, "role": "output"})

    all_copper = unary_union(list(shapely_routes.values()) + list(shapely_pads.values()))
    if not all_copper.is_valid or all_copper.geom_type != "Polygon":
        raise ValueError(f"Expected single connected Polygon, got {all_copper.geom_type} (valid={all_copper.is_valid})")

    minx, miny, maxx, maxy = (round(v, 4) for v in all_copper.bounds)
    if minx <= -board_half_x + 0.4 or maxx >= board_half_x - 0.4:
        raise ValueError(f"Copper too close to board X edge: [{minx}, {maxx}] vs ±{board_half_x}")
    if abs(miny - y_in) > 1e-4 or abs(maxy - y_out) > 1e-4:
        raise ValueError(f"Port Y edges mismatch copper bounds: [{miny}, {maxy}] vs [{y_in}, {y_out}]")

    riso1_y1 = resistors[0]["y1"]
    clearances = {
        "child_split_gap_mm": round(shapely_routes["ChildLSplitBar"].distance(shapely_routes["ChildRSplitBar"]), 4),
        "interstage_l_to_r_gap_mm": round(shapely_routes["InterStageL"].distance(shapely_routes["InterStageR"]), 4),
        "output_same_cell_gap_mm": round(shapely_routes["OutputLO"].distance(shapely_routes["OutputLI"]), 4),
        "output_inner_cell_gap_mm": round(shapely_routes["OutputLI"].distance(shapely_routes["OutputRI"]), 4),
        "edge_margin_x_mm": round(board_half_x - maxx, 4),
        "riso1_to_bend_y_gap_mm": round((y_s1 - s_rad * math.tan(math.pi / 8.0)) - riso1_y1, 4),
    }
    for k, v in clearances.items():
        if v < 0.4:
            raise ValueError(f"Clearance {k} too small: {v} mm (< 0.4 mm)")

    board_x = round(2.0 * board_half_x, 3)
    board_y = round(y_out - y_in, 3)
    return {
        "topology": "smooth",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [board_x, board_y],
        "board_bounds_mm": {"x0": -board_half_x, "x1": board_half_x, "y0": y_in, "y1": y_out},
        "copper_bounds_mm": {"x0": minx, "x1": maxx, "y0": miny, "y1": maxy},
        "params": {
            "w50_mm": w50,
            "w70_mm": w70,
            "half_sep_mm": half_sep,
            "arm_len_mm": arm_len,
            "taper_mm": taper,
            "res_off_mm": res_off,
            "s_bend_radius_mm": s_rad,
            "resistor_style": args.resistor_style,
            "no_corner_fills": bool(args.no_corner_fills),
            "x_child_mm": x_child,
            "y_in_mm": y_in,
            "y_tee1_mm": y_tee1,
            "y_end1_mm": y_end1,
            "y_tee2_mm": y_tee2,
            "y_end2_mm": y_end2,
            "y_out_mm": y_out,
            "max_mesh_mm": args.max_mesh_mm,
            "max_delta_s": args.max_delta_s,
            "max_passes": args.max_passes,
        },
        "sweep": {
            "start_ghz": args.start_ghz,
            "stop_ghz": args.stop_ghz,
            "points": args.sweep_points,
            "sweep_type": args.sweep_type,
        },
        "clearances_mm": clearances,
        "routes": routes,
        "taper_polygons": taper_polys,
        "pads": pads,
        "resistors": resistors,
        "ports": ports,
    }


def _concave_fillet_poly(cx: float, side: int, x_edge: float, y_edge: float, r_f: float = 0.15, n_arc: int = 8) -> list[tuple[float, float]]:
    """Concave circular fillet C1-tangent to vertical feed edge (cx+side*x_edge) and horizontal split edge (y_edge)."""
    xc_arc = cx + side * (x_edge + r_f)
    yc_arc = y_edge - r_f
    pts = [
        (round(cx + side * (x_edge - 0.1), 4), round(y_edge + 0.1, 4)),
        (round(cx + side * (x_edge - 0.1), 4), round(y_edge - r_f, 4)),
    ]
    a_start, a_end = (math.pi, math.pi / 2.0) if side > 0 else (0.0, math.pi / 2.0)
    for k in range(n_arc + 1):
        a = a_start + (a_end - a_start) * (k / n_arc)
        pts.append((round(xc_arc + r_f * math.cos(a), 4), round(yc_arc + r_f * math.sin(a), 4)))
    pts.append((round(cx + side * (x_edge + r_f), 4), round(y_edge + 0.1, 4)))
    return pts


def build_all_smooth_compact_spec(args: argparse.Namespace) -> dict:
    """Construct all-smooth 13x23 mm compact divider: rounded arm bends, concave T-fillets, linear tapers, direct 0603 resistors."""
    for field in ("w50", "w70", "half_sep", "arm_len", "taper", "arm_r", "fillet_r", "s_bend_radius", "x_child", "board_half_x", "y_in", "y_tee1", "y_tee2", "y_out"):
        _check_grid(field, getattr(args, field)) if field != "fillet_r" else None

    w50 = round(args.w50, 3)
    w70 = round(args.w70, 3)
    half_sep = round(args.half_sep, 3)
    arm_len = round(args.arm_len, 3)
    taper = round(args.taper, 3)
    arm_r = round(args.arm_r, 3)
    r_f = round(args.fillet_r, 3)
    s_rad = round(args.s_bend_radius, 3)
    x_child = round(args.x_child, 3)
    board_half_x = round(args.board_half_x, 3)
    y_in = round(args.y_in, 3)
    y_tee1 = round(args.y_tee1, 3)
    y_end1 = round(y_tee1 + arm_len, 3)
    y_tee2 = round(args.y_tee2, 3)
    y_end2 = round(y_tee2 + arm_len, 3)
    y_out = round(args.y_out, 3)

    routes: dict[str, dict] = {}
    taper_polys: list[dict] = []
    resistors: list[dict] = []
    shapely_routes: dict[str, Polygon] = {}

    def add_route(tag: str, pts: list[tuple[float, float]], width: float, radius: float = 0.0) -> None:
        xy = _fillet_any(pts, radius) if len(pts) > 2 and radius > 0 else pts
        outline = trace_polygon(xy, width)
        poly = Polygon(outline)
        if not poly.is_valid:
            raise ValueError(f"Invalid trace polygon for {tag}")
        shapely_routes[tag] = poly
        routes[tag] = {
            "path_mm": [[round(p[0], 4), round(p[1], 4)] for p in pts],
            "width_mm": width,
            "bend_radius_mm": radius if len(pts) > 2 else 0.0,
            "filleted_length_mm": round(_path_length(xy), 4),
            "outline_mm": [[round(p[0], 4), round(p[1], 4)] for p in outline],
        }

    def add_all_smooth_cell(cx: float, y_tee: float, y_end: float, arm_names: tuple[str, str], res_name: str) -> None:
        for side, arm_name in zip((-1, 1), arm_names):
            xc = round(cx + side * half_sep, 4)
            add_route(arm_name, [(cx, y_tee), (xc, y_tee), (xc, round(y_end - taper + 0.1, 3))], w70, arm_r)
            fillet_pts = _concave_fillet_poly(cx, side, w50 / 2.0, round(y_tee - w70 / 2.0, 4), r_f=r_f)
            taper_polys.append({"name": f"{arm_name}Fillet", "outline_mm": fillet_pts})
            shapely_routes[f"{arm_name}Fillet"] = Polygon(fillet_pts)
            taper_pts = [
                (round(xc - w70 / 2.0, 4), round(y_end - taper, 4)),
                (round(xc + w70 / 2.0, 4), round(y_end - taper, 4)),
                (round(xc + w50 / 2.0, 4), round(y_end + 0.05, 4)),
                (round(xc - w50 / 2.0, 4), round(y_end + 0.05, 4)),
            ]
            taper_polys.append({"name": f"{arm_name}Taper", "outline_mm": taper_pts})
            shapely_routes[f"{arm_name}Taper"] = Polygon(taper_pts)

        ry0, ry1 = round(y_end, 3), round(y_end + 0.8, 3)
        rx_half = round(half_sep - w50 / 2.0 + 0.1, 3)
        resistors.append(
            {
                "name": res_name,
                "x0": round(cx - rx_half, 3),
                "y0": ry0,
                "x1": round(cx + rx_half, 3),
                "y1": ry1,
                "center_mm": [cx, round(0.5 * (ry0 + ry1), 3)],
                "resistance_ohm": 100.0,
                "footprint": "0603 direct",
                "axis": "X",
            }
        )

    add_route("InputFeed", [(0.0, y_in), (0.0, round(y_tee1 + 0.1, 3))], w50, 0.0)
    add_all_smooth_cell(0.0, y_tee1, y_end1, ("ParentArmL", "ParentArmR"), "Riso1")

    ports: list[dict] = [{"name": "P1", "x": 0.0, "y": y_in, "width_mm": w50, "role": "input"}]
    y_s1 = round(y_end1 + 1.9, 1)  # -0.6 for y_end1=-2.5
    y_s2 = round(y_s1 + (x_child - half_sep), 1)  # +1.4 for dx=2.0
    for sx, suffix in ((-1, "L"), (1, "R")):
        add_route(
            f"InterStage{suffix}",
            [
                (round(sx * half_sep, 3), y_end1),
                (round(sx * half_sep, 3), y_s1),
                (round(sx * x_child, 3), y_s2),
                (round(sx * x_child, 3), round(y_tee2 + 0.1, 3)),
            ],
            w50,
            s_rad,
        )
        add_all_smooth_cell(
            round(sx * x_child, 3),
            y_tee2,
            y_end2,
            (f"ChildArm{suffix}O", f"ChildArm{suffix}I") if sx < 0 else (f"ChildArm{suffix}I", f"ChildArm{suffix}O"),
            f"Riso{suffix}",
        )

    output_defs = [("L", -1, -1, "O", "P2"), ("L", -1, +1, "I", "P3"), ("R", +1, -1, "I", "P4"), ("R", +1, +1, "O", "P5")]
    for suffix, sx_parent, sx_local, sub_tag, port_name in output_defs:
        xo = round(sx_parent * x_child + sx_local * half_sep, 3)
        add_route(f"Output{suffix}{sub_tag}", [(xo, y_end2), (xo, y_out)], w50, 0.0)
        ports.append({"name": port_name, "x": xo, "y": y_out, "width_mm": w50, "role": "output"})

    all_copper = unary_union(list(shapely_routes.values()))
    if not all_copper.is_valid or all_copper.geom_type != "Polygon":
        raise ValueError(f"Expected single connected Polygon, got {all_copper.geom_type} (valid={all_copper.is_valid})")

    minx, miny, maxx, maxy = (round(v, 4) for v in all_copper.bounds)
    if minx <= -board_half_x + 0.4 or maxx >= board_half_x - 0.4:
        raise ValueError(f"Copper too close to board X edge: [{minx}, {maxx}] vs ±{board_half_x}")
    if abs(miny - y_in) > 1e-4 or abs(maxy - y_out) > 1e-4:
        raise ValueError(f"Port Y edges mismatch copper bounds: [{miny}, {maxy}] vs [{y_in}, {y_out}]")

    clearances = {
        "child_inner_arm_gap_mm": round(shapely_routes["ChildArmLI"].distance(shapely_routes["ChildArmRI"]), 4),
        "interstage_l_to_r_gap_mm": round(shapely_routes["InterStageL"].distance(shapely_routes["InterStageR"]), 4),
        "output_same_cell_gap_mm": round(shapely_routes["OutputLO"].distance(shapely_routes["OutputLI"]), 4),
        "output_inner_cell_gap_mm": round(shapely_routes["OutputLI"].distance(shapely_routes["OutputRI"]), 4),
        "edge_margin_x_mm": round(board_half_x - maxx, 4),
        "riso1_to_bend_y_gap_mm": round((y_s1 - s_rad * math.tan(math.pi / 8.0)) - resistors[0]["y1"], 4),
        "sbend_to_child_fillet_y_gap_mm": round((y_tee2 - w70 / 2.0 - r_f) - (y_s2 + s_rad * math.tan(math.pi / 8.0)), 4),
        "risol_to_port_y_gap_mm": round(y_out - resistors[1]["y1"], 4),
    }
    for k, v in clearances.items():
        if v < 0.3:
            raise ValueError(f"Clearance {k} too small: {v} mm (< 0.3 mm)")

    board_x = round(2.0 * board_half_x, 3)
    board_y = round(y_out - y_in, 3)
    return {
        "topology": "all_smooth",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [board_x, board_y],
        "board_bounds_mm": {"x0": -board_half_x, "x1": board_half_x, "y0": y_in, "y1": y_out},
        "copper_bounds_mm": {"x0": minx, "x1": maxx, "y0": miny, "y1": maxy},
        "params": {
            "w50_mm": w50,
            "w70_mm": w70,
            "half_sep_mm": half_sep,
            "arm_len_mm": arm_len,
            "arm_r_mm": arm_r,
            "fillet_r_mm": r_f,
            "taper_mm": taper,
            "s_bend_radius_mm": s_rad,
            "resistor_style": "direct",
            "x_child_mm": x_child,
            "y_in_mm": y_in,
            "y_tee1_mm": y_tee1,
            "y_end1_mm": y_end1,
            "y_tee2_mm": y_tee2,
            "y_end2_mm": y_end2,
            "y_out_mm": y_out,
            "max_mesh_mm": args.max_mesh_mm,
            "max_delta_s": args.max_delta_s,
            "max_passes": args.max_passes,
        },
        "sweep": {
            "start_ghz": args.start_ghz,
            "stop_ghz": args.stop_ghz,
            "points": args.sweep_points,
            "sweep_type": args.sweep_type,
        },
        "clearances_mm": clearances,
        "routes": routes,
        "taper_polygons": taper_polys,
        "pads": [],
        "resistors": resistors,
        "ports": ports,
    }


def _set_appearance(obj, rgb: tuple[int, int, int], transparency: float) -> None:
    obj.color = rgb
    obj.transparency = transparency


def run_hfss(spec: dict, revision: int) -> Path:
    name = f"corporate58_r{revision}"
    archive = ROOT / "runs" / "subarray_20261201" / name
    if archive.exists():
        raise FileExistsError(f"Archive already exists (refusing overwrite): {archive}")

    work = assert_ascii_short_path(Path(mkdtemp(prefix="rfcorp_")), max_len=110)
    print(f"Work dir: {work}", flush=True)

    sub = spec["substrate"]
    h = float(sub["height_mm"])
    cu = float(sub["copper_thickness_mm"])
    bb = spec["board_bounds_mm"]
    x0, x1, y0, y1 = bb["x0"], bb["x1"], bb["y0"], bb["y1"]
    lx, ly = round(x1 - x0, 4), round(y1 - y0, 4)

    app = launch_hfss(name)
    try:
        m = app.modeler
        ensure_substrate(app)

        substrate = m.create_box([x0, y0, -h], [lx, ly, h], name="Substrate", material=sub["name"])
        _set_appearance(substrate, (46, 125, 85), 0.45)

        ground = m.create_box([x0, y0, -h - cu], [lx, ly, cu], name="Ground", material="copper")
        ground.solve_inside = False
        _set_appearance(ground, (180, 110, 45), 0.2)

        metal: list[str] = []

        def make_copper_poly(tag: str, outline: list[list[float]]) -> None:
            sheet = m.create_polyline([[px, py, 0.0] for px, py in outline], cover_surface=True, close_surface=True, name=tag)
            if not m.sweep_along_vector(sheet.name, [0.0, 0.0, cu]):
                raise RuntimeError(f"Failed to thicken {tag}")
            sheet.material_name = "copper"
            sheet.solve_inside = False
            metal.append(sheet.name)

        for tag, r in spec["routes"].items():
            make_copper_poly(tag, r["outline_mm"])
        for tp in spec["taper_polygons"]:
            make_copper_poly(tp["name"], tp["outline_mm"])
        for pad in spec["pads"]:
            p_box = m.create_box(
                [pad["x0"], pad["y0"], 0.0],
                [round(pad["x1"] - pad["x0"], 4), round(pad["y1"] - pad["y0"], 4), cu],
                name=pad["name"],
                material="copper",
            )
            p_box.solve_inside = False
            metal.append(p_box.name)

        signal_name = metal[0]
        if not m.unite(metal):
            raise RuntimeError("Failed to unite signal copper solids")
        if signal_name != "SignalCopper":
            m[signal_name].name = "SignalCopper"
            signal_name = "SignalCopper"
        m[signal_name].material_name = "copper"
        m[signal_name].solve_inside = False
        _set_appearance(m[signal_name], (205, 127, 50), 0.0)

        # Isolation resistors on top of copper (current along X)
        for res in spec["resistors"]:
            rx0, ry0, rx1, ry1 = res["x0"], res["y0"], res["x1"], res["y1"]
            yc = res["center_mm"][1]
            sheet = m.create_rectangle("XY", [rx0, ry0, cu], [round(rx1 - rx0, 4), round(ry1 - ry0, 4)], name=res["name"] + "Sheet")
            _set_appearance(sheet, (30, 30, 30), 0.0)
            bnd = app.assign_lumped_rlc_to_sheet(
                sheet.name,
                start_direction=[[rx0, yc, cu], [rx1, yc, cu]],
                rlc_type="Serial",
                resistance=float(res["resistance_ohm"]),
                name=res["name"],
            )
            if not bnd:
                raise RuntimeError(f"Failed to assign resistor {res['name']}")

        # Lumped ports in XZ plane (spanning bottom of Ground to top of SignalCopper)
        for p in spec["ports"]:
            pw = float(p["width_mm"])
            px, py = float(p["x"]), float(p["y"])
            corners = [
                [px - pw / 2.0, py, -h - cu],
                [px + pw / 2.0, py, -h - cu],
                [px + pw / 2.0, py, cu],
                [px - pw / 2.0, py, cu],
            ]
            psheet = m.create_polyline(corners, cover_surface=True, close_surface=True, name=p["name"] + "_sheet")
            _set_appearance(psheet, (220, 60, 60), 0.1)
            bnd = app.lumped_port(
                psheet.name,
                integration_line=[[px, py, -h - cu / 2.0], [px, py, cu / 2.0]],
                impedance=50,
                name=p["name"],
                renormalize=True,
            )
            if not bnd:
                raise RuntimeError(f"Failed to assign port {p['name']}")

        # Non-model local mesh refinement box enclosing all traces & substrate
        create_non_model_mesh_box(
            app,
            "MeshTraces",
            [x0 - 0.5, y0 - 0.5, -h - 0.05],
            [lx + 1.0, ly + 1.0, h + cu + 0.15],
            max_length_mm=float(spec["params"]["max_mesh_mm"]),
            maximum_elements=80000,
            require_z_overlap=(0.0, cu),
        )

        # AirBox with 15 mm radiation margin
        create_airbox(
            app,
            (x0 - 15.0, y0 - 15.0, -h - cu - 15.0, x1 + 15.0, y1 + 15.0, cu + 15.0),
            (x0, y0, x1, y1),
            subtract_all_model_solids=True,
        )

        sw = spec.get("sweep", {"start_ghz": 5.7, "stop_ghz": 5.9, "points": 11, "sweep_type": "Discrete"})
        configure_setup(
            app,
            center_ghz=5.8,
            start_ghz=float(sw["start_ghz"]),
            stop_ghz=float(sw["stop_ghz"]),
            points=int(sw["points"]),
            max_passes=int(spec["params"]["max_passes"]),
            sweep_type=str(sw["sweep_type"]),
            max_delta_s=float(spec["params"]["max_delta_s"]),
        )

        _, valid = app.validate_full_design(ports=5, output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS validation failed")

        solve_and_export(app, work, "native.s5p", spec, name, hpc_cores=4, hpc_tasks=1)

        # Export native HFSS model renders before closing desktop
        render_files: list[str] = []
        for fname, view_name in (
            ("hfss_isometric.png", "isometric"),
            ("hfss_top_xy.png", "xy"),
            ("hfss_side_xz.png", "xz"),
        ):
            out_png = work / fname
            try:
                app.plot(
                    show=False,
                    output_file=str(out_png),
                    plot_air_objects=False,
                    view=view_name,
                    show_grid=True,
                    clean_files=True,
                )
                if out_png.is_file() and out_png.stat().st_size > 512:
                    render_files.append(fname)
            except Exception as exc:
                print(f"Warning: app.plot({view_name}) failed: {exc}", flush=True)
    finally:
        try:
            app.release_desktop(close_projects=True, close_desktop=True)
        except Exception as exc:
            print(f"Warning: release_desktop failed: {exc}", flush=True)

    publish_artifacts(work, archive, name, "native.s5p")
    fig_dir = archive / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fname in render_files:
        shutil.copy2(long_path(work / fname), long_path(fig_dir / fname))
    return archive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topology", choices=("folded", "smooth", "all_smooth"), default="folded")
    p.add_argument("--revision", type=int, default=3)
    p.add_argument("--dry-check", action="store_true")
    p.add_argument("--w50", type=float, default=1.1)
    p.add_argument("--w70", type=float, default=0.6)
    p.add_argument("--r50", type=float, default=0.7)
    p.add_argument("--r70", type=float, default=0.5)
    p.add_argument("--half-sep", type=float, default=1.2)
    p.add_argument("--parent-fold-x", type=float, default=2.9)
    p.add_argument("--parent-fold-y-off", type=float, default=2.8)
    p.add_argument("--parent-arm-rise", type=float, default=3.9)
    p.add_argument("--child-fold-x", type=float, default=2.9)
    p.add_argument("--child-fold-y-off", type=float, default=2.8)
    p.add_argument("--child-arm-rise", type=float, default=3.9)
    p.add_argument("--parent-res-off", type=float, default=0.5)
    p.add_argument("--child-res-off", type=float, default=0.5)
    p.add_argument("--arm-len", type=float, default=6.6)
    p.add_argument("--res-off", type=float, default=1.3)
    p.add_argument("--s-bend-radius", type=float, default=1.2)
    p.add_argument("--arm-r", type=float, default=0.5)
    p.add_argument("--fillet-r", type=float, default=0.15)
    p.add_argument("--pad-outer", type=float, default=0.8)
    p.add_argument("--resistor-style", choices=("0402_tabs", "direct"), default="0402_tabs")
    p.add_argument("--no-corner-fills", action="store_true")
    p.add_argument("--x-child", type=float, default=4.2)
    p.add_argument("--board-half-x", type=float, default=9.0)
    p.add_argument("--y-in", type=float, default=-8.5)
    p.add_argument("--y-tee1", type=float, default=-6.0)
    p.add_argument("--y-bend", type=float, default=-0.1)
    p.add_argument("--y-tee2", type=float, default=1.6)
    p.add_argument("--y-out", type=float, default=8.5)
    p.add_argument("--taper", type=float, default=0.0)
    p.add_argument("--max-mesh-mm", type=float, default=0.35)
    p.add_argument("--max-delta-s", type=float, default=0.01)
    p.add_argument("--max-passes", type=int, default=22)
    p.add_argument("--start-ghz", type=float, default=4.0)
    p.add_argument("--stop-ghz", type=float, default=7.5)
    p.add_argument("--sweep-points", type=int, default=351)
    p.add_argument("--sweep-type", choices=("Discrete", "Interpolating"), default="Interpolating")
    args = p.parse_args()

    if args.topology == "all_smooth":
        spec = build_all_smooth_compact_spec(args)
    elif args.topology == "smooth":
        spec = build_smooth_geometry_spec(args)
    else:
        spec = build_geometry_spec(args)
    if args.topology == "folded":
        spec["sweep"] = {
            "start_ghz": args.start_ghz,
            "stop_ghz": args.stop_ghz,
            "points": args.sweep_points,
            "sweep_type": args.sweep_type,
        }
    if args.dry_check:
        summary = {
            "topology": spec["topology"],
            "board_mm": spec["board_mm"],
            "board_area_mm2": round(spec["board_mm"][0] * spec["board_mm"][1], 2),
            "copper_bounds_mm": spec["copper_bounds_mm"],
            "clearances_mm": spec["clearances_mm"],
            "arm_lengths_mm": {
                k: spec["routes"][k]["filleted_length_mm"]
                for k in ("ParentArmL", "InterStageL", "ChildArmLO")
            },
            "ports": spec["ports"],
            "resistors": spec["resistors"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    archive = run_hfss(spec, args.revision)
    print(f"Published: {archive}", flush=True)


if __name__ == "__main__":
    main()
