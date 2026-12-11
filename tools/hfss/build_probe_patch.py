"""Build isolated 2.4 or 5.8 GHz coaxial-probe patch candidates in HFSS."""
import argparse
import re
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hfss_common import (configure_setup, create_airbox, ensure_substrate, launch_hfss,
                         publish_artifacts, solve_and_export, export_solved_touchstone,
                         sha256_file, write_json)


def build(name, gap, length, width, feed, disk_radius, verify, center):
    low_band = center == 2.4
    board, substrate_h, copper = (50.0 if low_band else 25.0), 1.524, 0.035
    top = gap + substrate_h
    pin_r, hole_r = (0.4, 0.9) if low_band else (0.2, 0.4)
    band_half = 0.05 if low_band else 0.1
    band = [round(center-band_half, 3), round(center+band_half, 3)]
    work = Path(mkdtemp(prefix="rfprobe_")).resolve()
    archive = ROOT / "runs/subarray_20261201" / name
    if archive.exists() or not str(work).isascii() or len(str(work)) > 100:
        raise ValueError("Use an unused archive name and short ASCII work path")
    print(f"HFSS work directory: {work}", flush=True)
    app = launch_hfss(name)
    try:
        ensure_substrate(app)
        m = app.modeler
        half = board / 2
        m.create_box([-half, -half, gap], [board, board, substrate_h],
                     name="Substrate", material="RO4350B")
        ground = m.create_box([-half, -half, -copper], [board, board, copper],
                              name="Ground", material="copper")
        patch = m.create_box([-length/2, -width/2, top], [length, width, copper],
                             name="Radiator", material="copper")
        ground.solve_inside = patch.solve_inside = False
        hole = m.create_cylinder("Z", [feed, 0, -copper], hole_r, copper, name="GroundClearance")
        if not m.subtract(ground.name, hole.name, keep_originals=False):
            raise RuntimeError("Could not cut probe clearance in ground")
        pin_h = gap+copper if disk_radius else top+2*copper
        pin = m.create_cylinder("Z", [feed, 0, -copper], pin_r, pin_h,
                                name="Probe", material="copper")
        pin.solve_inside = False
        if disk_radius:
            disk = m.create_cylinder("Z", [feed, 0, gap-copper], disk_radius, copper,
                                     name="CouplingDisk", material="copper")
            disk.solve_inside = False
            if not m.unite([disk.name, pin.name]):
                raise RuntimeError("Probe and coupling disk union failed")
        else:
            if not m.subtract("Substrate", pin.name, keep_originals=True):
                raise RuntimeError("Could not cut probe bore in laminate")
            if not m.unite([patch.name, pin.name]):
                raise RuntimeError("Probe and patch union failed")
        # Rectangular radial port on the lower ground face. The sheet extends
        # onto finite areas of the flat probe end and the surrounding ground.
        z_port = -copper
        start = pin_r / 2
        end = hole_r + pin_r / 2
        port_width = 0.3 if low_band else 0.2
        sheet = m.create_rectangle("XY", [feed+start, -port_width/2, z_port], [end-start, port_width],
                                   name="ProbeReference")
        port = app.lumped_port(sheet.name, integration_line=[[feed+hole_r+pin_r/4, 0, z_port],
                               [feed+0.75*pin_r, 0, z_port]], impedance=50, name="P1", renormalize=True)
        if not port:
            raise RuntimeError("Could not assign probe port")
        xy = 58 if low_band else 27.5
        margin = 34 if low_band else 15
        create_airbox(app, (-xy, -xy, -margin, xy, xy, top+margin),
                      (-half, -half, half, half), ["Radiator", "Ground"])
        span = 0.25 if low_band else 0.5
        configure_setup(app, center_ghz=center, start_ghz=center-span, stop_ghz=center+span,
                        points=201, max_passes=20)
        if verify:
            if not app.create_linear_count_sweep(
                setup="Setup1", unit="GHz", start_frequency=band[0], stop_frequency=band[1],
                num_of_freq_points=41, name="BandCheck", sweep_type="Discrete", save_fields=False,
            ):
                raise RuntimeError("Could not create native discrete verification sweep")
        _, valid = app.validate_full_design(ports=1, output_dir=str(work))
        if not valid:
            raise RuntimeError("HFSS validation failed")
        payload = {"substrate_mm": substrate_h, "air_gap_mm": gap, "board_mm": board,
                   "patch_mm": [length, width], "feed_x_mm": feed, "probe_radius_mm": pin_r,
                   "coupling_disk_radius_mm": disk_radius,
                   "ground_hole_radius_mm": hole_r, "port_ohm": 50,
                   "copper_mm": copper, "center_GHz": center, "target_GHz": band,
                   "target_s11_dB": -15}
        summary = solve_and_export(app, work, "native.s1p", payload, name, hpc_cores=4, hpc_tasks=1)
        if verify:
            if not app.analyze_setup("BandCheck", cores=4, tasks=1, use_auto_settings=False, blocking=True):
                raise RuntimeError("Discrete verification sweep failed")
            discrete = work / "bandcheck.s1p"
            export_solved_touchstone(app, discrete, "BandCheck")
            app.save_project(str(work / f"{name}.aedt"))
            summary["bandcheck_sha256"] = sha256_file(discrete)
            summary["project_sha256"] = sha256_file(work / f"{name}.aedt")
            write_json(work / "run_summary.json", summary)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    publish_artifacts(work, archive, name, "native.s1p", extra_files=["bandcheck.s1p"] if verify else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("gap", type=float)
    parser.add_argument("length", type=float)
    parser.add_argument("width", type=float)
    parser.add_argument("feed", type=float)
    parser.add_argument("--disk-radius", type=float, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    match = re.fullmatch(r"probe(24|58)_r[1-9][0-9]*", args.name)
    if not match:
        parser.error("Use probe24_rN or probe58_rN for the archive name")
    center = int(match.group(1)) / 10
    board = 50 if center == 2.4 else 25
    if (min(args.gap, args.feed) < 0 or max(args.length, args.width) >= board
            or min(args.length, args.width) <= 0 or args.feed >= args.length/2-0.4
            or any(abs(value*10-round(value*10)) > 1e-8
                   for value in (args.gap, args.length, args.width, args.feed, args.disk_radius))
            or args.disk_radius < 0 or (args.disk_radius and args.gap <= 0)):
        parser.error("Use valid geometry on the 0.1 mm grid")
    build(args.name, args.gap, args.length, args.width, args.feed, args.disk_radius, args.verify, center)
