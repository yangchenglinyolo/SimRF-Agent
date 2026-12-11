"""Build and solve the two standalone Wilkinson cells for the dual-band subarray."""

import argparse
import math
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hfss_common import (
    SUBSTRATE, configure_setup, create_airbox, create_lumped_port,
    create_lumped_rlc_sheet, ensure_substrate, launch_hfss, publish_artifacts,
    solve_and_export, write_json,
)
from src.emdesignarena.predesign.transmission_line import wilkinson
from tools.agent.design import derive_layout
from tools.agent.design_spec import sha256_json
from rf_agent.devices_v3.parametric_hfss import fillet_path, trace_polygon


def build(center, archive, arm_adjust, variant="original"):
    substrate = {**SUBSTRATE, "height_mm": 0.508}
    height, copper = substrate["height_mm"], substrate["copper_thickness_mm"]
    seed = wilkinson(center * 1e9, height, substrate["permittivity"])
    tee, half_spacing = 8.8, 1.2
    arm_end = round(tee + seed["branch_length_mm"] - half_spacing + arm_adjust, 1)
    layout = derive_layout({
        "w50_mm": seed["feed"]["width_mm"], "w70_mm": seed["branch"]["width_mm"],
        "ysep_mm": half_spacing, "input_len_mm": tee, "arm_end_x_mm": arm_end,
        "out_end_x_mm": round(arm_end + 4, 1),
        "board_x_mm": [-4, round(arm_end + 8, 1)], "board_y_mm": [-6, 6],
    })
    stem = f"wk_{center:.1f}".replace(".", "p")
    work = Path(mkdtemp(prefix=f"{stem}_")).resolve()
    if not str(work).isascii() or len(str(work)) > 115:
        raise ValueError(f"HFSS requires a short ASCII work directory: {work}")
    print(f"HFSS work directory: {work}", flush=True)
    board = layout["board"]
    resistor = dict(layout["resistor"])
    polygons = []
    if variant == "folded":
        outer_y, radius = (4.7, 0.6) if center == 2.4 else (2.9, 0.5)
        old_end = arm_end
        arm_end = round(arm_end - 2*(outer_y-half_spacing) + 3*(2-math.pi/2)*radius, 1)
        delta = round(arm_end-old_end, 1)
        width = layout["params"]["w70_mm"]
        for sign in (-1, 1):
            centerline = [(tee,0), (tee,sign*outer_y), (arm_end-1.1,sign*outer_y),
                          (arm_end-1.1,sign*half_spacing), (arm_end+.1,sign*half_spacing)]
            path = fillet_path(centerline,radius)
            polygons.append([[x,y,0] for x,y in trace_polygon(path,width)])
        layout["traces"][0]["x1"] = round(tee+.1,1)
        for trace in layout["traces"][4:6]:
            trace["x0"] = round(trace["x0"]+delta,1)
        layout.update(arm_end_x_mm=arm_end, out_start_x_mm=round(arm_end-.1,1),
                      fold_outer_y_mm=outer_y, fold_radius_mm=radius)
        layout["params"]["arm_end_x_mm"] = arm_end
    if variant != "original":
        # Vishay CH0402 F: 0.6 mm pad width, 1.4 mm overall span, 0.4 mm gap.
        pad_x = round(arm_end + 1.5, 1)
        pad_left, pad_right = round(pad_x - 0.3, 1), round(pad_x + 0.3, 1)
        resistor.update(x0=pad_left, x1=pad_right, y0=-0.3, y1=0.3)
        for side in (-1, 1):
            y0, y1 = sorted((side * 0.2, side * 0.7))
            layout["traces"].append(dict(name=f"Pad_{side:+d}".replace("+", "P").replace("-", "N"),
                                         x0=pad_left, x1=pad_right, y0=y0, y1=y1))
        if variant in {"compact","folded"}:
            input_x = round(tee - 3.0, 1)
            output_x = round(arm_end + 2.6, 1)
            layout["traces"][0]["x0"] = input_x
            for trace in layout["traces"][4:6]:
                trace["x1"] = output_x
            layout["ports"][0]["x"] = input_x
            for port in layout["ports"][1:]:
                port["x"] = output_x
            end_margin = 1.3 if variant=="folded" else 2.0
            half_board = round(outer_y+1.1,1) if variant=="folded" else 4.0
            board.update(x0=round(input_x-end_margin, 1), x1=round(output_x+end_margin, 1),
                         y0=-half_board, y1=half_board)
            layout["params"].update(out_end_x_mm=output_x,
                                    board_x_mm=[board["x0"], board["x1"]],
                                    board_y_mm=[board["y0"], board["y1"]])
            layout.update(input_port_x_mm=input_x, input_feed_len_mm=3.0,
                          out_len_mm=round(output_x-layout["out_start_x_mm"], 1))
            if variant == "folded":
                del layout["traces"][1:4]
        if variant == "smooth":
            # Symmetric widening starts at the quarter-wave arm end.
            width_in, width_out = (layout["params"][key] for key in ("w70_mm", "w50_mm"))
            taper_end = round(arm_end + 1.1, 1)
            for trace, center_y in zip(layout["traces"][4:6], (half_spacing, -half_spacing)):
                trace["x0"] = round(taper_end - 0.1, 1)
                polygons.append([
                    [round(arm_end-0.1, 1), center_y-width_in/2, 0],
                    [taper_end, center_y-width_out/2, 0],
                    [taper_end, center_y+width_out/2, 0],
                    [round(arm_end-0.1, 1), center_y+width_in/2, 0],
                ])
            # Fill the two square inside corners of the input T.
            for side in (-1, 1):
                left = tee - width_in/2
                edge = side * width_out/2
                polygons.append([[left-0.5, edge-0.1*side, 0],
                                 [left+0.1, edge+0.5*side, 0],
                                 [left+0.1, edge-0.1*side, 0]])
    else:
        resistor["y0"] -= 0.1
        resistor["y1"] += 0.1
    layout["resistor"] = resistor
    layout.update(res_x0_mm=resistor["x0"], res_x1_mm=resistor["x1"])
    layout["polygons"] = polygons
    payload = {
        "center_GHz": center, "input_s11_limit_dB": -15, "geometry": layout,
        "substrate": substrate, "port_impedance_ohm": 50,
        "resistor_model": "ideal 100-ohm lumped RLC with copper top-face overlap",
        "package_footprint": "Vishay CH0402 F flip chip" if variant != "original" else None,
        "variant": variant,
        "max_delta_s": 0.02, "minimum_converged_passes": 2,
    }
    payload["design_hash"] = sha256_json(payload)
    app = launch_hfss(stem)
    try:
        ensure_substrate(app)
        x0, y0, x1, y1 = (board[key] for key in ("x0", "y0", "x1", "y1"))
        app.modeler.create_box([x0, y0, -height], [x1-x0, y1-y0, height],
                               name="Substrate", material=substrate["name"])
        ground = app.modeler.create_box([x0, y0, -height-copper],
                                        [x1-x0, y1-y0, copper], name="Ground", material="copper")
        ground.solve_inside = False
        traces = []
        for trace in layout["traces"]:
            metal = app.modeler.create_box(
                [trace["x0"], trace["y0"], 0],
                [trace["x1"]-trace["x0"], trace["y1"]-trace["y0"], copper],
                name=trace["name"], material="copper",
            )
            metal.solve_inside = False
            traces.append(metal.name)
        for index, vertices in enumerate(polygons):
            sheet = app.modeler.create_polyline(vertices, cover_surface=True, close_surface=True,
                                                name=f"Transition_{index}")
            if not app.modeler.sweep_along_vector(sheet.name, [0, 0, copper]):
                raise RuntimeError("Could not thicken transition")
            sheet.material_name = "copper"
            sheet.solve_inside = False
            traces.append(sheet.name)
        if not app.modeler.unite(traces):
            raise RuntimeError("Trace union failed")
        create_lumped_rlc_sheet(app, "IsolationResistor", resistor["x0"], resistor["x1"],
                               resistor["y0"], resistor["y1"], resistor["ohm"])
        for port in layout["ports"]:
            _, boundary = create_lumped_port(
                app, port["name"], port["x"], port["y"], port["width"],
                z_bottom=-height-copper, z_top=copper,
            )
            if not boundary:
                raise RuntimeError(f"Could not assign port {port['name']}")
        if not {"P1", "P2", "P3", "IsolationResistor"} <= {b.name for b in app.boundaries}:
            raise RuntimeError("Missing port or resistor boundary")
        margin = math.ceil(299.792458 / (4 * center))
        create_airbox(app, (x0-margin, y0-margin, -height-copper-margin,
                            x1+margin, y1+margin, copper+margin), (x0, y0, x1, y1),
                      [traces[0], "Ground"])
        configure_setup(app, center_ghz=center, start_ghz=round(center*0.95, 3),
                        stop_ghz=round(center*1.05, 3), points=11, max_passes=15,
                        sweep_type="Discrete")
        _, valid = app.validate_full_design(ports=3, output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS model validation failed")
        # Keep adaptive fields at the center frequency for a paired comparison.
        if not app.edit_sources({"P1": ("1W", "0deg"), "P2": ("0W", "0deg"), "P3": ("0W", "0deg")}):
            raise RuntimeError("Could not set the normalized input excitation")
        write_json(work / "design_variables.json", payload)
        solve_and_export(app, work, f"{stem}.s3p", payload, stem, hpc_cores=4, hpc_tasks=1)
        export_current(app, work, traces[0], center, copper)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    publish_artifacts(work, archive, stem, f"{stem}.s3p", extra_files=["Jsurf.aedtplt", "Jsurf.jpg"])


def export_current(app, work, signal, center, copper):
    calculator = app.ofieldsreporter
    calculator.CalcStack("clear")
    calculator.EnterQty("Jsurf")
    calculator.CalcOp("CmplxMag")
    calculator.CalcOp("Mag")
    calculator.AddNamedExpression("JsurfPhasorMagnitude", "Fields")
    faces = [face.id for face in app.modeler[signal].faces if abs(face.center[2]-copper) < 1e-6]
    plot = app.post.create_fieldplot_surface(
        faces, "JsurfPhasorMagnitude", setup="Setup1 : LastAdaptive",
        intrinsics={"Freq": f"{center}GHz", "Phase": "0deg"}, plot_name="Jsurf",
    )
    if plot:
        app.post.export_field_plot(plot.name, output_dir=str(work))
        app.post.export_field_jpg(str(work/"Jsurf.jpg"), plot.name, plot.plot_folder,
                                  orientation="top", width=1400, height=900,
                                  selections=[signal], show_grid=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("center", type=float, choices=(2.4, 5.8))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--arm-adjust", type=float, default=0)
    parser.add_argument("--variant", choices=("original", "package", "smooth", "compact", "folded"), default="original")
    args = parser.parse_args()
    if args.archive.exists():
        parser.error("Choose a new archive directory")
    build(args.center, args.archive, args.arm_adjust, args.variant)
