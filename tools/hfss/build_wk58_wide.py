"""Standalone 5.8 GHz 3-port widened-arm all-smooth Wilkinson unit HFSS builder & solver."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_compact_5p8_corporate import _check_grid, _concave_fillet_poly, _path_length
from build_subarray_wilkinson import export_current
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


def _set_appearance(obj, rgb: tuple[int, int, int], transparency: float) -> None:
    obj.color = rgb
    obj.transparency = transparency


def _build_wide_arm_points(
    side: int,
    *,
    y_tee: float,
    r_bot: float,
    arm_half_sep: float,
    l_vert: float,
    r_s: float,
    out_half_sep: float,
    y_arm_top: float,
    n_arc: int = 16,
) -> list[tuple[float, float]]:
    """Build C1-tangent widened circular-arc Wilkinson quarter-wave arm centerline."""
    x_bot_start = arm_half_sep - r_bot
    if x_bot_start < 0.6:
        raise ValueError(f"arm_half_sep={arm_half_sep} - r_bot={r_bot} too small for T-junction")
    dx_s = arm_half_sep - out_half_sep
    cos_t = 1.0 - dx_s / (2.0 * r_s)
    if not (0.0 < cos_t < 1.0):
        raise ValueError(f"Invalid S-bend parameters: dx_s={dx_s}, r_s={r_s}")
    theta = math.acos(cos_t)
    dy_s = 2.0 * r_s * math.sin(theta)

    pts: list[tuple[float, float]] = [(0.0, y_tee)]

    # Bottom 90-deg circular arc from horizontal (y_tee) to vertical (x=arm_half_sep)
    yc_bot = y_tee + r_bot
    for k in range(n_arc + 1):
        a = -math.pi / 2.0 + (math.pi / 2.0) * (k / n_arc)
        pts.append((x_bot_start + r_bot * math.cos(a), yc_bot + r_bot * math.sin(a)))

    # Vertical outer section
    y_s_start = yc_bot + l_vert
    pts.append((arm_half_sep, y_s_start))

    # First S-bend arc (bending inward/upward)
    c1x, c1y = arm_half_sep - r_s, y_s_start
    for k in range(1, n_arc + 1):
        a = theta * (k / n_arc)
        pts.append((c1x + r_s * math.cos(a), c1y + r_s * math.sin(a)))

    # Second S-bend arc (returning to vertical at x=out_half_sep)
    c2x, c2y = out_half_sep + r_s, y_s_start + dy_s
    for k in range(1, n_arc + 1):
        a = math.pi + theta * (1.0 - k / n_arc)
        pts.append((c2x + r_s * math.cos(a), c2y + r_s * math.sin(a)))

    if y_arm_top <= c2y + 0.02:
        raise ValueError(f"y_arm_top={y_arm_top} must exceed S-bend exit y={c2y:.4f}")
    pts.append((out_half_sep, y_arm_top))
    return [(round(side * x, 4), round(y, 4)) for x, y in pts]


def build_wide_unit_spec(args: argparse.Namespace) -> dict:
    """Construct widened-arm smooth 5.8 GHz Wilkinson unit geometry & solver spec."""
    for field in (
        "w50",
        "w70",
        "arm_half_sep",
        "out_half_sep",
        "r_bot",
        "l_vert",
        "r_s",
        "taper",
        "board_half_x",
        "y_in",
        "y_tee",
        "y_end",
        "y_out",
    ):
        _check_grid(field, float(getattr(args, field)))

    w50 = round(float(args.w50), 3)
    w70 = round(float(args.w70), 3)
    arm_half_sep = round(float(args.arm_half_sep), 3)
    out_half_sep = round(float(args.out_half_sep), 3)
    r_bot = round(float(args.r_bot), 3)
    l_vert = round(float(args.l_vert), 3)
    r_s = round(float(args.r_s), 3)
    r_f = round(float(args.fillet_r), 3)
    taper = round(float(args.taper), 3)
    board_half_x = round(float(args.board_half_x), 3)
    y_in = round(float(args.y_in), 3)
    y_tee = round(float(args.y_tee), 3)
    y_end = round(float(args.y_end), 3)
    y_out = round(float(args.y_out), 3)

    routes: dict[str, dict] = {}
    taper_polys: list[dict] = []
    shapely_polys: list[Polygon] = []

    def add_route(tag: str, xy: list[tuple[float, float]], width: float) -> None:
        outline = trace_polygon(xy, width)
        poly = Polygon(outline)
        if not poly.is_valid:
            raise ValueError(f"Invalid trace polygon for {tag}")
        shapely_polys.append(poly)
        routes[tag] = {
            "width_mm": width,
            "centerline_length_mm": round(_path_length(xy), 4),
            "outline_mm": [[round(p[0], 4), round(p[1], 4)] for p in outline],
        }

    add_route("InputFeed", [(0.0, y_in), (0.0, round(y_tee + 0.1, 3))], w50)

    y_arm_top = round(y_end - taper + 0.1, 3)
    for side, arm_name, out_name in ((-1, "ArmL", "OutputL"), (1, "ArmR", "OutputR")):
        xy = _build_wide_arm_points(
            side,
            y_tee=y_tee,
            r_bot=r_bot,
            arm_half_sep=arm_half_sep,
            l_vert=l_vert,
            r_s=r_s,
            out_half_sep=out_half_sep,
            y_arm_top=y_arm_top,
        )
        add_route(arm_name, xy, w70)

        fillet_pts = _concave_fillet_poly(0.0, side, w50 / 2.0, round(y_tee - w70 / 2.0, 4), r_f=r_f)
        taper_polys.append({"name": f"{arm_name}Fillet", "outline_mm": fillet_pts})
        shapely_polys.append(Polygon(fillet_pts))

        xc = round(side * out_half_sep, 4)
        taper_pts = [
            (round(xc - w70 / 2.0, 4), round(y_end - taper, 4)),
            (round(xc + w70 / 2.0, 4), round(y_end - taper, 4)),
            (round(xc + w50 / 2.0, 4), round(y_end + 0.05, 4)),
            (round(xc - w50 / 2.0, 4), round(y_end + 0.05, 4)),
        ]
        taper_polys.append({"name": f"{arm_name}Taper", "outline_mm": taper_pts})
        shapely_polys.append(Polygon(taper_pts))

        add_route(out_name, [(xc, y_end), (xc, y_out)], w50)

    merged = unary_union(shapely_polys)
    if merged.geom_type != "Polygon" or not merged.is_valid:
        raise ValueError(f"Expected single valid connected copper region, got {merged.geom_type}")
    minx, miny, maxx, maxy = merged.bounds
    if abs(miny - y_in) > 1e-4 or abs(maxy - y_out) > 1e-4:
        raise ValueError(f"Copper Y bounds [{miny}, {maxy}] mismatch ports [{y_in}, {y_out}]")

    inner_gap_mm = round(2.0 * (arm_half_sep - w70 / 2.0), 3)
    edge_margin_x_mm = round(board_half_x - maxx, 3)
    if edge_margin_x_mm < 2.0:
        raise ValueError(f"Edge margin {edge_margin_x_mm} mm too small")

    ry0, ry1 = round(y_end, 3), round(y_end + 0.8, 3)
    rx_half = round(out_half_sep - w50 / 2.0 + 0.1, 3)
    resistors = [
        {
            "name": "Riso1",
            "x0": round(-rx_half, 3),
            "y0": ry0,
            "x1": round(rx_half, 3),
            "y1": ry1,
            "center_mm": [0.0, round(0.5 * (ry0 + ry1), 3)],
            "resistance_ohm": 100.0,
            "footprint": "0603 direct",
            "axis": "X",
        }
    ]
    ports = [
        {"name": "P1", "x": 0.0, "y": y_in, "width_mm": w50, "role": "input"},
        {"name": "P2", "x": round(-out_half_sep, 4), "y": y_out, "width_mm": w50, "role": "output"},
        {"name": "P3", "x": round(out_half_sep, 4), "y": y_out, "width_mm": w50, "role": "output"},
    ]

    board_x = round(2.0 * board_half_x, 3)
    board_y = round(y_out - y_in, 3)
    return {
        "topology": "widened_all_smooth_wilkinson_unit",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [board_x, board_y],
        "board_bounds_mm": {"x0": -board_half_x, "x1": board_half_x, "y0": y_in, "y1": y_out},
        "copper_bounds_mm": {"x0": round(minx, 4), "x1": round(maxx, 4), "y0": round(miny, 4), "y1": round(maxy, 4)},
        "clearances_mm": {
            "arm_center_to_center_mm": round(2.0 * arm_half_sep, 3),
            "inner_copper_gap_mm": inner_gap_mm,
            "edge_margin_x_mm": edge_margin_x_mm,
        },
        "params": {
            "w50_mm": w50,
            "w70_mm": w70,
            "arm_half_sep_mm": arm_half_sep,
            "out_half_sep_mm": out_half_sep,
            "r_bot_mm": r_bot,
            "l_vert_mm": l_vert,
            "r_s_mm": r_s,
            "fillet_r_mm": r_f,
            "taper_mm": taper,
            "y_in_mm": y_in,
            "y_tee_mm": y_tee,
            "y_end_mm": y_end,
            "y_out_mm": y_out,
            "max_mesh_mm": float(args.max_mesh_mm),
            "max_delta_s": float(args.max_delta_s),
            "max_passes": int(args.max_passes),
        },
        "sweep": {
            "start_ghz": float(args.start_ghz),
            "stop_ghz": float(args.stop_ghz),
            "points": int(args.sweep_points),
            "sweep_type": str(args.sweep_type),
        },
        "routes": routes,
        "taper_polygons": taper_polys,
        "resistors": resistors,
        "ports": ports,
    }


def run_hfss(spec: dict, name: str) -> Path:
    archive = ROOT / "runs" / "subarray_20261201" / name
    if archive.exists():
        raise FileExistsError(f"Archive already exists (refusing overwrite): {archive}")

    work = assert_ascii_short_path(Path(mkdtemp(prefix="rfwkw_")), max_len=110)
    print(f"Work dir: {work}", flush=True)

    sub = spec["substrate"]
    h = float(sub["height_mm"])
    cu = float(sub["copper_thickness_mm"])
    bb = spec["board_bounds_mm"]
    x0, x1, y0, y1 = float(bb["x0"]), float(bb["x1"]), float(bb["y0"]), float(bb["y1"])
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

        create_non_model_mesh_box(
            app,
            "MeshUnit",
            [x0 - 0.5, y0 - 0.5, -h - 0.05],
            [lx + 1.0, ly + 1.0, h + cu + 0.15],
            max_length_mm=float(spec["params"]["max_mesh_mm"]),
            maximum_elements=80000,
            require_z_overlap=(0.0, cu),
        )

        create_airbox(
            app,
            (x0 - 15.0, y0 - 15.0, -h - cu - 15.0, x1 + 15.0, y1 + 15.0, cu + 15.0),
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

        _, valid = app.validate_full_design(ports=3, output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS validation failed")

        if not app.edit_sources({"P1": ("1W", "0deg"), "P2": ("0W", "0deg"), "P3": ("0W", "0deg")}):
            raise RuntimeError("Could not set normalized P1=1W source excitation")

        solve_and_export(app, work, "native.s3p", spec, name, hpc_cores=4, hpc_tasks=1)
        export_current(app, work, signal_name, 5.8, cu)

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

    publish_artifacts(work, archive, name, "native.s3p", extra_files=["Jsurf.aedtplt", "Jsurf.jpg"])
    fig_dir = archive / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fname in render_files:
        shutil.copy2(long_path(work / fname), long_path(fig_dir / fname))
    return archive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, default="wk58_wide_r1")
    p.add_argument("--w50", type=float, default=1.1)
    p.add_argument("--w70", type=float, default=0.6)
    p.add_argument("--arm-half-sep", type=float, default=2.4)
    p.add_argument("--out-half-sep", type=float, default=1.2)
    p.add_argument("--r-bot", type=float, default=1.5)
    p.add_argument("--l-vert", type=float, default=1.7)
    p.add_argument("--r-s", type=float, default=1.2)
    p.add_argument("--fillet-r", type=float, default=0.20)
    p.add_argument("--taper", type=float, default=0.6)
    p.add_argument("--board-half-x", type=float, default=6.0)
    p.add_argument("--y-in", type=float, default=-6.0)
    p.add_argument("--y-tee", type=float, default=-3.0)
    p.add_argument("--y-end", type=float, default=2.9)
    p.add_argument("--y-out", type=float, default=8.0)
    p.add_argument("--start-ghz", type=float, default=4.0)
    p.add_argument("--stop-ghz", type=float, default=7.5)
    p.add_argument("--sweep-points", type=int, default=351)
    p.add_argument("--sweep-type", choices=("Discrete", "Interpolating"), default="Interpolating")
    p.add_argument("--max-mesh-mm", type=float, default=0.25)
    p.add_argument("--max-delta-s", type=float, default=0.005)
    p.add_argument("--max-passes", type=int, default=22)
    p.add_argument("--dry-check", action="store_true")
    args = p.parse_args()

    spec = build_wide_unit_spec(args)
    if args.dry_check:
        summary = {
            "topology": spec["topology"],
            "board_mm": spec["board_mm"],
            "copper_bounds_mm": spec["copper_bounds_mm"],
            "clearances_mm": spec["clearances_mm"],
            "arm_lengths_mm": {k: spec["routes"][k]["centerline_length_mm"] for k in ("ArmL", "ArmR")},
            "resistors": spec["resistors"],
            "ports": spec["ports"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    archive = run_hfss(spec, args.name)
    print(f"Published: {archive}", flush=True)


if __name__ == "__main__":
    main()
