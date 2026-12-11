"""Build probe-fed PCB coupons with a plated barrel and real bottom microstrip."""
import argparse
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hfss_common import (configure_setup, create_airbox, ensure_substrate, launch_hfss,
                         publish_artifacts, solve_and_export, export_solved_touchstone,
                         sha256_file, write_json)


def build(center, length, width, offset, revision, slot, edge_slots, parasitic, match, verify, shorted):
    board = 50.0 if center == 2.4 else 25.0
    top_h, bottom_h, bond_h, cu = 1.524, 0.508, 0.101, 0.035
    bore_r, plating, clearance_r, pad_r = 0.15, 0.025, 0.45, 0.35
    feed_width = 1.4
    bottom_z = -cu - bond_h - bottom_h
    name = f"lam_probe_{center:.1f}".replace(".", "p")
    if revision:
        name += f"_r{revision}"
    archive = ROOT / "runs/subarray_20261201" / name
    if archive.exists():
        raise FileExistsError(archive)
    work = Path(mkdtemp(prefix="rflam_")).resolve()
    if not str(work).isascii() or len(str(work)) > 100:
        raise ValueError(f"HFSS requires a short ASCII directory: {work}")
    print(work, flush=True)
    app = launch_hfss(name)
    try:
        m = app.modeler
        ensure_substrate(app)
        bond = app.materials.add_material("RO4450F")
        bond.permittivity = 3.52
        bond.dielectric_loss_tangent = 0.004
        half = board / 2
        layers = [
            m.create_box([-half, -half, 0], [board, board, top_h], name="Substrate", material="RO4350B"),
            m.create_box([-half, -half, -cu-bond_h], [board, board, bond_h],
                         name="Bondply", material="RO4450F"),
            m.create_box([-half, -half, bottom_z], [board, board, bottom_h],
                         name="FeedCore", material="RO4350B"),
        ]
        ground = m.create_box([-half, -half, -cu], [board, board, cu], name="Ground", material="copper")
        antipad = m.create_cylinder("Z", [offset, 0, -cu], clearance_r, cu, name="AntipadTool")
        if not m.subtract(ground.name, antipad.name, keep_originals=False):
            raise RuntimeError("Ground antipad cut failed")
        # The bondply fills the etched clearance in the common ground plane.
        fill = m.create_cylinder("Z", [offset, 0, -cu], clearance_r, cu,
                                 name="AntipadResin", material="RO4450F")
        patch = m.create_box([-length/2, -width/2, top_h], [length, width, cu],
                             name="Radiator", material="copper")
        if parasitic:
            p_length, p_width, gap = parasitic
            edge = width/2 + gap
            for suffix, y in (("Positive", edge), ("Negative", -edge-p_width)):
                strip = m.create_box([-p_length/2, y, top_h], [p_length, p_width, cu],
                                     name=f"Parasitic{suffix}", material="copper")
                strip.solve_inside = False
        cuts = []
        if shorted:
            open_depth, short_pitch, trim = shorted
            cuts.extend([[length/2-open_depth, -0.5, open_depth+0.1, 1.0],
                         [length/2-trim, 0.5, trim+0.1, width/2]])
        if slot:
            back, depth, separation, kerf = slot
            arm_x = back + depth
            half_slot = separation / 2
            cuts = [
                [back, -half_slot-kerf/2, kerf, separation+kerf],
                [back, -half_slot-kerf/2, arm_x-back, kerf],
                [back, half_slot-kerf/2, arm_x-back, kerf],
            ]
        if edge_slots:
            depth, separation, kerf = edge_slots
            cuts = [[length/2-depth, sign*separation/2-kerf/2, depth+0.1, kerf]
                    for sign in (-1, 1)]
        for index, (x, y, dx, dy) in enumerate(cuts):
            tool = m.create_box([x, y, top_h], [dx, dy, cu], name=f"SlotTool{index}")
            if not m.subtract(patch.name, tool.name, keep_originals=False):
                raise RuntimeError("Radiator etch failed")
        sections = []
        port_width = feed_width
        feed_start = -half
        if match:
            inner_length, inner_width, outer_length, port_width = match
            joint = -half + outer_length
            feed_start = joint + inner_length
            for section_name, x, section_width, section_length in (
                ("OuterMatch", -half, port_width, outer_length+0.1),
                ("InnerMatch", joint, inner_width, inner_length+0.1),
            ):
                section = m.create_box([x, -section_width/2, bottom_z-cu],
                                       [section_length, section_width, cu],
                                       name=section_name, material="copper")
                sections.append(section)
        feed = m.create_box([feed_start, -feed_width/2, bottom_z-cu],
                            [offset-feed_start, feed_width, cu], name="FeedLine", material="copper")
        pad = m.create_cylinder("Z", [offset, 0, bottom_z-cu], pad_r, cu,
                                name="FeedPad", material="copper")
        total = top_h-bottom_z+2*cu
        barrel = m.create_cylinder("Z", [offset, 0, bottom_z-cu], bore_r+plating, total,
                                   name="PlatedBarrel", material="copper")
        dielectrics = [obj.name for obj in (*layers, fill)]
        if not m.subtract(dielectrics, barrel.name, keep_originals=True):
            raise RuntimeError("Could not drill the dielectric stack")
        for obj in (ground, patch, feed, pad, barrel, *sections):
            obj.solve_inside = False
        if not m.unite([obj.name for obj in (patch, barrel, feed, pad, *sections)]):
            raise RuntimeError("Probe barrel is disconnected")
        drill = m.create_cylinder("Z", [offset, 0, bottom_z-cu], bore_r, total, name="DrillTool")
        if not m.subtract(patch.name, drill.name, keep_originals=False):
            raise RuntimeError("Finished bore cut failed")
        if shorted:
            short_x = -length/2+0.8
            for i, y in enumerate((-short_pitch/2, short_pitch/2)):
                short = m.create_cylinder("Z", [short_x, y, bottom_z-cu], bore_r+plating, total,
                                          name=f"ShortBarrel{i}", material="copper")
                short_pad = m.create_cylinder("Z", [short_x, y, bottom_z-cu], pad_r, cu,
                                              name=f"ShortPad{i}", material="copper")
                short.solve_inside = short_pad.solve_inside = False
                if not m.subtract(dielectrics, short.name, keep_originals=True):
                    raise RuntimeError("Short via substrate cut failed")
                if not m.unite(list(dict.fromkeys([patch.name, ground.name, short.name, short_pad.name]))):
                    raise RuntimeError("Short via union failed")
                short_drill = m.create_cylinder("Z", [short_x, y, bottom_z-cu], bore_r, total,
                                                name=f"ShortDrill{i}")
                if not m.subtract(patch.name, short_drill.name, keep_originals=False):
                    raise RuntimeError("Short via drill failed")
                ground = patch
        sheet = m.create_rectangle("YZ", [-half, -port_width/2, bottom_z-cu],
                                   [port_width, -bottom_z+cu], name="L3FeedReference")
        if not app.lumped_port(sheet.name, integration_line=[[-half, 0, 0], [-half, 0, bottom_z-cu]],
                               impedance=50, name="P1", renormalize=True):
            raise RuntimeError("Could not assign bottom-feed port")
        margin = 34 if center == 2.4 else 15
        xy = half+margin
        create_airbox(app, (-xy, -xy, bottom_z-margin, xy, xy, top_h+margin),
                      (-half, -half, half, half), [*dielectrics, patch.name, ground.name])
        span = 0.3 if center == 2.4 else 0.6
        configure_setup(app, center_ghz=center, start_ghz=round(center-span, 3),
                        stop_ghz=round(center+span, 3), points=241, max_passes=22)
        if verify:
            half_band = 0.05 if center == 2.4 else 0.1
            if not app.create_linear_count_sweep(
                setup="Setup1", unit="GHz", start_frequency=round(center-half_band, 3),
                stop_frequency=round(center+half_band, 3), num_of_freq_points=41,
                name="BandCheck", sweep_type="Discrete", save_fields=False,
            ):
                raise RuntimeError("Could not create discrete acceptance sweep")
        _, valid = app.validate_full_design(ports=1, output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS model validation failed")
        metadata = {"preliminary_stackup": True, "center_GHz": center, "board_mm": board,
                    "patch_mm": [length, width], "antenna_core_mm": top_h, "feed_core_mm": bottom_h,
                    "bondply_mm": bond_h, "feed_w_mm": feed_width, "probe_x_mm": offset,
                    "finished_hole_mm": 2*bore_r, "plating_mm": plating,
                    "capture_pad_mm": 2*pad_r, "ground_antipad_mm": 2*clearance_r,
                    "outer_copper_mm": cu, "port_ref_ohm": 50}
        if slot:
            metadata["u_slot_mm"] = dict(zip(("back_x", "arm_length", "arm_spacing", "width"), slot))
        if edge_slots:
            metadata["edge_slots_mm"] = dict(zip(("depth", "spacing", "width"), edge_slots))
        if parasitic:
            metadata["parasitic_mm"] = dict(zip(("length", "width", "gap"), parasitic))
        if match:
            metadata["stepped_match_mm"] = dict(zip(("inner_l", "inner_w", "outer_l", "outer_w"), match))
        if shorted:
            metadata["shorted_patch_mm"] = dict(zip(("open_depth", "short_pitch", "branch_trim"), shorted))
        summary = solve_and_export(app, work, "native.s1p", metadata, name, hpc_cores=4, hpc_tasks=1)
        if verify:
            if not app.analyze_setup("BandCheck", cores=4, tasks=1, use_auto_settings=False, blocking=True):
                raise RuntimeError("Native discrete acceptance sweep failed")
            touchstone = work / "bandcheck.s1p"
            export_solved_touchstone(app, touchstone, "BandCheck")
            app.save_project(str(work / f"{name}.aedt"))
            summary["bandcheck_sha256"] = sha256_file(touchstone)
            summary["project_sha256"] = sha256_file(work / f"{name}.aedt")
            write_json(work / "run_summary.json", summary)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    publish_artifacts(work, archive, name, "native.s1p", extra_files=["bandcheck.s1p"] if verify else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("center", type=float, choices=(2.4, 5.8))
    parser.add_argument("length", type=float)
    parser.add_argument("width", type=float)
    parser.add_argument("offset", type=float)
    parser.add_argument("--revision", type=int, default=0)
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--u-slot", type=float, nargs=4, metavar=("BACK", "LENGTH", "SPACING", "WIDTH"))
    shape.add_argument("--edge-slots", type=float, nargs=3, metavar=("DEPTH", "SPACING", "WIDTH"))
    shape.add_argument("--parasitic", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "GAP"))
    shape.add_argument("--shorted", type=float, nargs=3, metavar=("OPEN_DEPTH", "VIA_PITCH", "BRANCH_TRIM"))
    parser.add_argument("--match", type=float, nargs=4, metavar=("INNER_L", "INNER_W", "OUTER_L", "OUTER_W"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dims = [args.length, args.width, args.offset,
            *(args.u_slot or args.edge_slots or args.parasitic or args.shorted or []), *(args.match or [])]
    if args.revision < 0 or any(abs(v*10-round(v*10)) > 1e-8 for v in dims):
        parser.error("Use nonnegative revisions and dimensions on the 0.1 mm grid")
    if args.u_slot:
        back, depth, spacing, kerf = args.u_slot
        if (min(depth, spacing, kerf) <= 0 or back <= -args.length/2
                or back+depth >= args.length/2 or spacing+kerf >= args.width
                or (back-0.175 <= args.offset <= back+kerf+0.175)):
            parser.error("Slot must fit within the patch and clear the plated feed")
    if args.parasitic:
        p_length, p_width, gap = args.parasitic
        board = 50 if args.center == 2.4 else 25
        if min(args.parasitic) <= 0 or max(p_length, args.width+2*(p_width+gap)) >= board:
            parser.error("Both parasitic strips must fit on the coupon")
    if args.edge_slots:
        depth, spacing, kerf = args.edge_slots
        if (min(args.edge_slots) <= 0 or depth >= args.length
                or spacing+kerf >= args.width or spacing-kerf <= 0.4):
            parser.error("Open slots must fit and clear the plated feed")
    board = 50 if args.center == 2.4 else 25
    if args.match and (min(args.match) < 0.3 or args.match[0]+args.match[2] >= board/2+args.offset-0.5):
        parser.error("Matching sections must fit before the probe")
    if args.shorted:
        depth, pitch, trim = args.shorted
        if not (0 < trim < depth < args.length/2-args.offset-0.3 and 2 < pitch < args.width-1):
            parser.error("Shorted branches must clear the signal feed and board edges")
    build(args.center, args.length, args.width, args.offset, args.revision, args.u_slot,
          args.edge_slots, args.parasitic, args.match, args.verify, args.shorted)
