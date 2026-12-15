"""All-smooth optimized 50 x 50 mm 5.8 GHz 1-to-4 corporate divider preserving subarray probe ports."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from shapely.geometry import Polygon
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
from rf_agent.devices_v3.parametric_hfss import trace_polygon


def _path_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _fillet_any(pts: list[tuple[float, float]], radius: float, n_arc: int = 10) -> list[tuple[float, float]]:
    arr = [np.array(p, dtype=float) for p in pts]
    out = [arr[0]]
    for i in range(1, len(arr) - 1):
        p0, p1, p2 = arr[i - 1], arr[i], arr[i + 1]
        v1, v2 = p0 - p1, p2 - p1
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        u1, u2 = v1 / l1, v2 / l2
        ang = math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0)))
        if abs(ang - math.pi) < 1e-6 or radius <= 0:
            out.append(p1)
            continue
        trim = radius / math.tan(ang / 2.0)
        if trim >= min(l1, l2) * 0.99:
            raise ValueError(f"Fillet radius {radius} too large at corner {i} (trim={trim:.3f}, seg={min(l1,l2):.3f})")
        t1, t2 = p1 + u1 * trim, p1 + u2 * trim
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


def _concave_fillet_y(cx: float, side: int, x_edge: float, y_edge: float, r_f: float = 0.15, n_arc: int = 8) -> list[tuple[float, float]]:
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


def _concave_fillet_x(sx: int, cx_tee: float, cy_tee: float, sy: int, w50: float, w70: float, r_f: float = 0.15, n_arc: int = 8) -> list[tuple[float, float]]:
    """Concave circular fillet for horizontal entry into Stage-2 tee at (sx*cx_tee, cy_tee)."""
    x_edge = sx * (cx_tee - w70 / 2.0)
    y_edge = cy_tee + sy * (w50 / 2.0)
    xc_arc = x_edge - sx * r_f
    yc_arc = y_edge + sy * r_f
    pts = [
        (round(x_edge + sx * 0.1, 4), round(y_edge - sy * 0.1, 4)),
        (round(x_edge - sx * r_f, 4), round(y_edge - sy * 0.1, 4)),
    ]
    # Arc from (x_edge - sx*r_f, y_edge) to (x_edge, y_edge + sy*r_f)
    a_start = math.atan2(y_edge - yc_arc, (x_edge - sx * r_f) - xc_arc)
    a_end = math.atan2((y_edge + sy * r_f) - yc_arc, x_edge - xc_arc)
    da = (a_end - a_start + math.pi) % (2.0 * math.pi) - math.pi
    for k in range(n_arc + 1):
        a = a_start + da * (k / n_arc)
        pts.append((round(xc_arc + r_f * math.cos(a), 4), round(yc_arc + r_f * math.sin(a), 4)))
    pts.append((round(x_edge + sx * 0.1, 4), round(y_edge + sy * r_f, 4)))
    return pts


def build_baseline50_spec(args: argparse.Namespace) -> dict:
    w50, w70 = round(args.w50, 3), round(args.w70, 3)
    half_sep = round(args.half_sep, 3)
    arm_len = round(args.arm_len, 3)
    arm_r = round(args.arm_r, 3)
    taper = round(args.taper, 3)
    r_f = round(args.fillet_r, 3)

    y_tee1 = round(args.y_tee1, 3)  # -22.0
    y_end1 = round(y_tee1 + arm_len, 3)  # -15.0
    child_y = 3.4
    child_tee = round(args.child_tee, 3)  # 5.2
    child_end = round(child_tee + arm_len, 3)  # 12.2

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

    # Stage 1 (Vertical entry at y=-22.0, arm end at y=-15.0)
    add_route("HighInput", [(0.0, -25.0), (0.0, round(y_tee1 + 0.1, 3))], w50, 0.0)
    for sx, suffix in ((-1, "L"), (1, "R")):
        xc = round(sx * half_sep, 3)
        add_route(f"ParentArm{suffix}", [(0.0, y_tee1), (xc, y_tee1), (xc, round(y_end1 - taper + 0.1, 3))], w70, arm_r)
        f_pts = _concave_fillet_y(0.0, sx, w50 / 2.0, round(y_tee1 - w70 / 2.0, 4), r_f=r_f)
        taper_polys.append({"name": f"ParentArm{suffix}Fillet", "outline_mm": f_pts})
        shapely_routes[f"ParentArm{suffix}Fillet"] = Polygon(f_pts)
        t_pts = [
            (round(xc - w70 / 2.0, 4), round(y_end1 - taper, 4)),
            (round(xc + w70 / 2.0, 4), round(y_end1 - taper, 4)),
            (round(xc + w50 / 2.0, 4), round(y_end1 + 0.05, 4)),
            (round(xc - w50 / 2.0, 4), round(y_end1 + 0.05, 4)),
        ]
        taper_polys.append({"name": f"ParentArm{suffix}Taper", "outline_mm": t_pts})
        shapely_routes[f"ParentArm{suffix}Taper"] = Polygon(t_pts)

    rx_half = round(half_sep - w50 / 2.0 + 0.1, 3)
    resistors.append(
        {
            "name": "Riso1",
            "x0": -rx_half,
            "y0": y_end1,
            "x1": rx_half,
            "y1": round(y_end1 + 0.8, 3),
            "center_mm": [0.0, round(y_end1 + 0.4, 3)],
            "resistance_ohm": 100.0,
            "footprint": "0603 direct",
            "axis": "X",
        }
    )

    # Interstage 50-ohm FeedToChild preserving central 2.4 GHz keepout (x = +-3.1 mm)
    ports: list[dict] = [{"name": "P1", "x": 0.0, "y": -25.0, "width_mm": w50, "role": "input", "axis": "Y"}]
    port_idx = 2
    for sx, suffix in ((-1, "L"), (1, "R")):
        add_route(
            f"FeedToChild{suffix}",
            [
                (round(sx * half_sep, 3), y_end1),
                (round(sx * half_sep, 3), round(y_end1 + 1.8, 1)),
                (round(sx * 3.1, 3), round(y_end1 + 3.7, 1)),
                (round(sx * 3.1, 3), child_y),
                (round(sx * (child_tee + 0.1), 3), child_y),
            ],
            w50,
            1.0,
        )
        resistors.append(
            {
                "name": f"Riso{suffix}",
                "x0": round(sx * child_end, 3) if sx > 0 else round(-child_end - 0.8, 3),
                "y0": round(child_y - rx_half, 3),
                "x1": round(sx * child_end + 0.8, 3) if sx > 0 else round(-child_end, 3),
                "y1": round(child_y + rx_half, 3),
                "center_mm": [round(sx * (child_end + 0.4), 3), child_y],
                "resistance_ohm": 100.0,
                "footprint": "0603 direct",
                "axis": "Y",
            }
        )
        for sy, end_name in ((-1, "B"), (1, "T")):
            label = suffix + end_name
            oy = round(child_y + sy * half_sep, 3)
            py = round(child_y + sy * 12.5, 3)  # -9.1 or +15.9
            add_route(
                f"ChildArm{label}",
                [(round(sx * child_tee, 3), child_y), (round(sx * child_tee, 3), oy), (round(sx * (child_end - taper + 0.1), 3), oy)],
                w70,
                arm_r,
            )
            f_pts = _concave_fillet_x(sx, child_tee, child_y, sy, w50, w70, r_f=r_f)
            taper_polys.append({"name": f"ChildArm{label}Fillet", "outline_mm": f_pts})
            shapely_routes[f"ChildArm{label}Fillet"] = Polygon(f_pts)

            x_t0 = round(sx * (child_end - taper), 4)
            x_t1 = round(sx * (child_end + 0.05), 4)
            t_pts = [
                (x_t0, round(oy - w70 / 2.0, 4)),
                (x_t0, round(oy + w70 / 2.0, 4)),
                (x_t1, round(oy + w50 / 2.0, 4)),
                (x_t1, round(oy - w50 / 2.0, 4)),
            ]
            taper_polys.append({"name": f"ChildArm{label}Taper", "outline_mm": t_pts})
            shapely_routes[f"ChildArm{label}Taper"] = Polygon(t_pts)

            add_route(
                f"Output{label}",
                [(round(sx * child_end, 3), oy), (round(sx * 14.5, 3), oy), (round(sx * 14.5, 3), py), (round(sx * 12.5, 3), py)],
                w50,
                0.8,
            )
            ports.append({"name": f"P{port_idx}", "x": round(sx * 12.5, 3), "y": py, "width_mm": w50, "role": "output", "axis": "X"})
            port_idx += 1

    all_copper = unary_union(list(shapely_routes.values()))
    if not all_copper.is_valid or all_copper.geom_type != "Polygon":
        raise ValueError(f"Expected single connected Polygon, got {all_copper.geom_type} (valid={all_copper.is_valid})")
    minx, miny, maxx, maxy = (round(v, 4) for v in all_copper.bounds)

    clearances = {
        "feed_l_to_r_gap_mm": round(shapely_routes["FeedToChildL"].distance(shapely_routes["FeedToChildR"]), 4),
        "riso1_to_sbend_y_gap_mm": round((y_end1 + 1.8 - 1.0 * math.tan(math.pi / 8.0)) - resistors[0]["y1"], 4),
        "risol_to_output_bend_x_gap_mm": round((14.5 - 0.8) - (child_end + 0.8), 4),
        "output_arms_same_cell_gap_mm": round(shapely_routes["OutputLB"].distance(shapely_routes["OutputLT"]), 4),
    }
    for k, v in clearances.items():
        if v < 0.4:
            raise ValueError(f"Clearance {k} too small: {v} mm (< 0.4 mm)")

    return {
        "topology": "baseline50_all_smooth",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [50.0, 50.0],
        "board_bounds_mm": {"x0": -25.0, "x1": 25.0, "y0": -25.0, "y1": 25.0},
        "copper_bounds_mm": {"x0": minx, "x1": maxx, "y0": miny, "y1": maxy},
        "probe_positions_mm": [[p["x"], p["y"]] for p in ports[1:]],
        "params": {
            "w50_mm": w50,
            "w70_mm": w70,
            "half_sep_mm": half_sep,
            "arm_len_mm": arm_len,
            "arm_r_mm": arm_r,
            "fillet_r_mm": r_f,
            "taper_mm": taper,
            "resistor_style": "direct",
            "y_tee1_mm": y_tee1,
            "y_end1_mm": y_end1,
            "child_tee_mm": child_tee,
            "child_end_mm": child_end,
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
    name = f"corporate58_50mm_r{revision}"
    archive = ROOT / "runs" / "subarray_20261201" / name
    if archive.exists():
        raise FileExistsError(f"Archive already exists (refusing overwrite): {archive}")

    work = assert_ascii_short_path(Path(mkdtemp(prefix="rf50mm_")), max_len=110)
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

        signal_name = metal[0]
        if not m.unite(metal):
            raise RuntimeError("Failed to unite signal copper solids")
        if signal_name != "SignalCopper":
            m[signal_name].name = "SignalCopper"
            signal_name = "SignalCopper"
        m[signal_name].material_name = "copper"
        m[signal_name].solve_inside = False
        _set_appearance(m[signal_name], (205, 127, 50), 0.0)

        for res in spec["resistors"]:
            rx0, ry0, rx1, ry1 = res["x0"], res["y0"], res["x1"], res["y1"]
            cx, cy = res["center_mm"]
            sheet = m.create_rectangle("XY", [rx0, ry0, cu], [round(rx1 - rx0, 4), round(ry1 - ry0, 4)], name=res["name"] + "Sheet")
            _set_appearance(sheet, (30, 30, 30), 0.0)
            direction = [[rx0, cy, cu], [rx1, cy, cu]] if res["axis"] == "X" else [[cx, ry0, cu], [cx, ry1, cu]]
            bnd = app.assign_lumped_rlc_to_sheet(
                sheet.name,
                start_direction=direction,
                rlc_type="Serial",
                resistance=float(res["resistance_ohm"]),
                name=res["name"],
            )
            if not bnd:
                raise RuntimeError(f"Failed to assign resistor {res['name']}")

        for p in spec["ports"]:
            pw = float(p["width_mm"])
            px, py = float(p["x"]), float(p["y"])
            if p["axis"] == "Y":
                corners = [
                    [px - pw / 2.0, py, -h - cu],
                    [px + pw / 2.0, py, -h - cu],
                    [px + pw / 2.0, py, cu],
                    [px - pw / 2.0, py, cu],
                ]
            else:
                corners = [
                    [px, py - pw / 2.0, -h - cu],
                    [px, py + pw / 2.0, -h - cu],
                    [px, py + pw / 2.0, cu],
                    [px, py - pw / 2.0, cu],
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

        # Local mesh box over trace footprint (symmetric, fast)
        cb = spec["copper_bounds_mm"]
        mx0, my0 = math.floor(cb["x0"] - 0.5), math.floor(cb["y0"] - 0.5)
        mx1, my1 = math.ceil(cb["x1"] + 0.5), math.ceil(cb["y1"] + 0.5)
        create_non_model_mesh_box(
            app,
            "MeshTraces",
            [mx0, my0, -h - 0.05],
            [mx1 - mx0, my1 - my0, h + cu + 0.15],
            max_length_mm=float(spec["params"]["max_mesh_mm"]),
            maximum_elements=100000,
            require_z_overlap=(0.0, cu),
        )

        create_airbox(
            app,
            (-40.0, -40.0, -h - cu - 15.0, 40.0, 40.0, cu + 15.0),
            (x0, y0, x1, y1),
            subtract_all_model_solids=True,
        )

        sw = spec["sweep"]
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
    p.add_argument("--revision", type=int, default=1)
    p.add_argument("--dry-check", action="store_true")
    p.add_argument("--w50", type=float, default=1.1)
    p.add_argument("--w70", type=float, default=0.6)
    p.add_argument("--half-sep", type=float, default=1.2)
    p.add_argument("--arm-len", type=float, default=7.0)
    p.add_argument("--arm-r", type=float, default=0.5)
    p.add_argument("--fillet-r", type=float, default=0.15)
    p.add_argument("--taper", type=float, default=0.6)
    p.add_argument("--y-tee1", type=float, default=-22.0)
    p.add_argument("--child-tee", type=float, default=5.2)
    p.add_argument("--max-mesh-mm", type=float, default=0.45)
    p.add_argument("--max-delta-s", type=float, default=0.01)
    p.add_argument("--max-passes", type=int, default=22)
    p.add_argument("--start-ghz", type=float, default=4.0)
    p.add_argument("--stop-ghz", type=float, default=7.5)
    p.add_argument("--sweep-points", type=int, default=351)
    p.add_argument("--sweep-type", choices=("Discrete", "Interpolating"), default="Interpolating")
    args = p.parse_args()

    spec = build_baseline50_spec(args)
    if args.dry_check:
        summary = {
            "topology": spec["topology"],
            "board_mm": spec["board_mm"],
            "copper_bounds_mm": spec["copper_bounds_mm"],
            "clearances_mm": spec["clearances_mm"],
            "arm_lengths_mm": {
                k: spec["routes"][k]["filleted_length_mm"]
                for k in ("ParentArmL", "FeedToChildL", "ChildArmLB")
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
