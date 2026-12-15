"""Standalone 5.8 GHz 2-port 50-ohm microstrip thru-line HFSS builder & solver."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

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


def _check_grid(name: str, value: float) -> None:
    if abs(value * 10.0 - round(value * 10.0)) > 1e-8:
        raise ValueError(f"{name}={value} is not on the 0.1 mm grid")


def _set_appearance(obj, rgb: tuple[int, int, int], transparency: float) -> None:
    obj.color = rgb
    obj.transparency = transparency


def build_line_spec(args: argparse.Namespace) -> dict:
    """Construct 2-port straight microstrip thru-line geometry & solver specification."""
    for field in ("width_mm", "length_mm", "board_width_mm"):
        _check_grid(field, float(getattr(args, field)))

    w = round(float(args.width_mm), 3)
    length = round(float(args.length_mm), 3)
    board_width = round(float(args.board_width_mm), 3)
    if w <= 0.0 or length <= 0.0:
        raise ValueError("width_mm and length_mm must be positive")
    if board_width <= w + 2.0:
        raise ValueError(f"board_width_mm={board_width} must exceed width_mm + 2.0 ({w + 2.0})")

    x0 = round(-board_width / 2.0, 4)
    x1 = round(board_width / 2.0, 4)
    y0 = round(-length / 2.0, 4)
    y1 = round(length / 2.0, 4)

    ports = [
        {"name": "P1", "x": 0.0, "y": y0, "width_mm": w},
        {"name": "P2", "x": 0.0, "y": y1, "width_mm": w},
    ]

    return {
        "topology": "microstrip_thru_line",
        "center_GHz": 5.8,
        "substrate": dict(SUBSTRATE, height_mm=0.508),
        "board_mm": [board_width, length],
        "board_bounds_mm": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
        "params": {
            "width_mm": w,
            "length_mm": length,
            "board_width_mm": board_width,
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
        "ports": ports,
    }


def run_hfss(spec: dict, name: str) -> Path:
    archive = ROOT / "runs" / "subarray_20261201" / name
    if archive.exists():
        raise FileExistsError(f"Archive already exists (refusing overwrite): {archive}")

    work = assert_ascii_short_path(Path(mkdtemp(prefix="rfline_")), max_len=110)
    print(f"Work dir: {work}", flush=True)

    sub = spec["substrate"]
    h = float(sub["height_mm"])
    cu = float(sub["copper_thickness_mm"])
    bb = spec["board_bounds_mm"]
    x0, x1, y0, y1 = float(bb["x0"]), float(bb["x1"]), float(bb["y0"]), float(bb["y1"])
    lx = round(x1 - x0, 4)
    ly = round(y1 - y0, 4)
    w = float(spec["params"]["width_mm"])
    length = float(spec["params"]["length_mm"])

    app = launch_hfss(name)
    try:
        m = app.modeler
        ensure_substrate(app)

        substrate = m.create_box([x0, y0, -h], [lx, ly, h], name="Substrate", material=sub["name"])
        _set_appearance(substrate, (46, 125, 85), 0.45)

        ground = m.create_box([x0, y0, -h - cu], [lx, ly, cu], name="Ground", material="copper")
        ground.solve_inside = False
        _set_appearance(ground, (180, 110, 45), 0.2)

        signal = m.create_box([-w / 2.0, y0, 0.0], [w, length, cu], name="SignalCopper", material="copper")
        signal.solve_inside = False
        _set_appearance(signal, (205, 127, 50), 0.0)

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

        # Non-model local mesh refinement box enclosing trace & surrounding substrate
        create_non_model_mesh_box(
            app,
            "MeshLine",
            [-w / 2.0 - 2.0, y0 - 0.5, -h - 0.05],
            [w + 4.0, length + 1.0, h + cu + 0.15],
            max_length_mm=float(spec["params"]["max_mesh_mm"]),
            maximum_elements=80000,
            require_z_overlap=(0.0, cu),
        )

        # AirBox with 15 mm radiation margin on all 6 sides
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

        _, valid = app.validate_full_design(ports=2, output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS validation failed")

        solve_and_export(app, work, "native.s2p", spec, name, hpc_cores=4, hpc_tasks=1)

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

    publish_artifacts(work, archive, name, "native.s2p")
    fig_dir = archive / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fname in render_files:
        shutil.copy2(long_path(work / fname), long_path(fig_dir / fname))
    return archive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width-mm", type=float, default=1.1)
    p.add_argument("--length-mm", type=float, default=10.0)
    p.add_argument("--board-width-mm", type=float, default=12.0)
    p.add_argument("--name", type=str, default="line50_5p8_w1p1")
    p.add_argument("--start-ghz", type=float, default=4.0)
    p.add_argument("--stop-ghz", type=float, default=7.5)
    p.add_argument("--sweep-points", type=int, default=351)
    p.add_argument("--sweep-type", choices=("Discrete", "Interpolating"), default="Interpolating")
    p.add_argument("--max-mesh-mm", type=float, default=0.20)
    p.add_argument("--max-delta-s", type=float, default=0.003)
    p.add_argument("--max-passes", type=int, default=22)
    p.add_argument("--dry-check", action="store_true")
    args = p.parse_args()

    spec = build_line_spec(args)
    if args.dry_check:
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        return

    archive = run_hfss(spec, args.name)
    print(f"Published: {archive}", flush=True)


if __name__ == "__main__":
    main()
