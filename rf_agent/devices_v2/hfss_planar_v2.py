"""Unified HFSS 2026.1 planar full-wave builder, port/SMD/via validator, and artifact publisher."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any

from tools.hfss import hfss_common as hf
from rf_agent.evidence_reliability import (
    ROOT,
    _parse_convergence,
    check_physical_validity,
    parse_touchstone,
)

WORK_V2 = Path("C:/hfss_work/dv2")
ARCHIVE_V2 = ROOT / "runs/rf_agent/devices_v2_20261130"

BOARD_HEIGHT_MM = 0.762
BOARD_COPPER_MM = 0.035
BOARD_ER = 3.66
BOARD_TAND = 0.0037
VIA_DIAMETER_MM = 0.6
SMD_0805 = {
    "package": "0805",
    "gap_mm": 1.0,
    "width_mm": 1.2,
    "overlap_per_pad_mm": 0.5,
    "sheet_length_mm": 2.0,
}


def validate_grid_ir(ir: dict[str, Any], *, grid_mm: float = 0.1) -> None:
    """Validate Geometry IR structure and verify every numeric parameter sits on the 0.1 mm grid."""
    required = {"design_id", "revision", "topology", "units", "parameters"}
    if not isinstance(ir, dict) or not required.issubset(ir.keys()):
        raise ValueError(f"Invalid Geometry IR keys: expected {sorted(required)}")
    if ir["units"] != "mm":
        raise ValueError(f"Expected units=='mm', got {ir['units']}")
    if not isinstance(ir["revision"], int) or ir["revision"] < 1:
        raise ValueError("Revision must be a positive integer")
    step = Decimal(str(grid_mm))
    for name, val in ir["parameters"].items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite parameter {name}={val}")
            if name.endswith("_ohm") or name.endswith("_ratio"):
                continue
            if Decimal(str(round(val, 6))) % step != 0:
                raise ValueError(f"Geometric parameter {name}={val} is off the {grid_mm} mm grid")


def _canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _verify_convergence_limit(path: Path, target_limit: float) -> dict[str, Any]:
    conv = _parse_convergence(path)
    ok = bool(
        conv["converged"]
        and conv["delta_s"] is not None
        and conv["target"] is not None
        and 0 <= conv["delta_s"] <= conv["target"] <= target_limit + 1e-9
        and conv["passes"] is not None
        and conv["consecutive"] is not None
        and conv["required_consecutive"] is not None
        and conv["passes"] >= conv["consecutive"] >= conv["required_consecutive"] >= 2
    )
    if not ok:
        raise RuntimeError(f"HFSS convergence gate (<= {target_limit}) failed: {conv}")
    conv["gate_passed"] = True
    return conv


def _build_geometry(
    app: Any,
    spec: dict[str, Any],
    *,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    solve_farfield: bool = False,
) -> dict[str, Any]:
    h = BOARD_HEIGHT_MM
    t = BOARD_COPPER_MM
    xmin, ymin, xmax, ymax = (float(v) for v in spec["board_mm"])
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid board bounds: {spec['board_mm']}")

    hf.ensure_substrate(app)
    m = app.modeler
    hf.create_substrate(app, xmin, ymin, xmax, ymax)
    ground = m.create_box(
        [xmin, ymin, -h - t],
        [xmax - xmin, ymax - ymin, t],
        name="Ground",
        material="copper",
    )
    ground.solve_inside = False

    part_names: list[str] = []
    for idx, rect in enumerate(spec.get("rects", [])):
        x0, y0, dx, dy = (float(v) for v in rect)
        if dx <= 0 or dy <= 0:
            raise ValueError(f"Rectangle {idx} must have positive dx, dy: {rect}")
        pname = "SignalCopper" if not part_names else f"TraceR_{idx:03d}"
        b = m.create_box([x0, y0, 0.0], [dx, dy, t], name=pname, material="copper")
        b.solve_inside = False
        part_names.append(b.name)

    for idx, poly in enumerate(spec.get("polygons", [])):
        pts = [[float(x), float(y), 0.0] for x, y in poly]
        if len(pts) < 3:
            raise ValueError(f"Polygon {idx} needs at least 3 vertices")
        pname = "SignalCopper" if not part_names else f"TraceP_{idx:03d}"
        pl = m.create_polyline(
            pts,
            close_surface=True,
            cover_surface=True,
            name=pname,
            material="copper",
        )
        if not m.sweep_along_vector(pl.name, [0.0, 0.0, t]):
            raise RuntimeError(f"Failed to extrude copper polygon {pname}")
        m[pl.name].material_name = "copper"
        m[pl.name].solve_inside = False
        part_names.append(pl.name)

    if not part_names:
        raise ValueError("Device spec contains no copper geometry")
    if len(part_names) > 1:
        if not m.unite(part_names):
            raise RuntimeError("Failed to unite SignalCopper geometry")
    sig = m["SignalCopper"]
    sig.material_name = "copper"
    sig.solve_inside = False

    via_records: list[dict[str, Any]] = []
    via_names: list[str] = []
    for idx, via in enumerate(spec.get("vias", [])):
        vx = float(via["x"])
        vy = float(via["y"])
        vr = float(via.get("radius", VIA_DIAMETER_MM / 2.0))
        vname = f"Via_{idx:03d}"
        vcyl = m.create_cylinder(
            "Z",
            [vx, vy, -h],
            vr,
            h,
            name=vname,
            material="copper",
        )
        vcyl.solve_inside = False
        via_names.append(vcyl.name)
        via_records.append({"name": vname, "x": vx, "y": vy, "diameter_mm": 2.0 * vr})

    if via_names:
        if not m.subtract("Substrate", via_names, keep_originals=True):
            raise RuntimeError("Failed to subtract vias from Substrate")
        if not m.unite(["Ground", *via_names]):
            raise RuntimeError("Failed to unite vias into Ground")
        m["Ground"].material_name = "copper"
        m["Ground"].solve_inside = False

    rlc_records: list[dict[str, Any]] = []
    for res in spec.get("resistors", []):
        rname = str(res["name"])
        x0, y0, x1, y1 = (float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"]))
        resistance = float(res["resistance_ohm"])
        axis = str(res.get("axis", "Y")).upper()
        sheet = m.create_rectangle("XY", [x0, y0, t], [x1 - x0, y1 - y0], name=f"{rname}_sheet")
        if axis == "Y":
            xm = 0.5 * (x0 + x1)
            start_dir = [[xm, y0, t], [xm, y1, t]]
        elif axis == "X":
            ym = 0.5 * (y0 + y1)
            start_dir = [[x0, ym, t], [x1, ym, t]]
        else:
            raise ValueError(f"Unsupported resistor axis: {axis}")
        if not app.assign_lumped_rlc_to_sheet(
            sheet.name,
            start_direction=start_dir,
            rlc_type="Serial",
            resistance=resistance,
            name=rname,
        ):
            raise RuntimeError(f"Failed to assign Lumped RLC {rname}")
        rlc_records.append(
            {
                "name": rname,
                "package": res.get("package", "0805"),
                "resistance_ohm": resistance,
                "bounds_mm": [x0, y0, x1, y1],
                "current_line_mm": start_dir,
            }
        )

    port_records: dict[str, Any] = {}
    for port in spec["ports"]:
        pname = str(port["name"])
        axis = str(port.get("axis", "X")).upper()
        px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
        if axis == "X":
            if not (math.isclose(px, xmin, abs_tol=1e-5) or math.isclose(px, xmax, abs_tol=1e-5)):
                raise ValueError(f"Port {pname} x={px} is not flush with board X edges [{xmin}, {xmax}]")
            sheet = m.create_rectangle("YZ", [px, py - pw / 2.0, -h - t], [pw, h + 2 * t], name=f"{pname}_sheet")
            expected_bb = [px, py - pw / 2.0, -h - t, px, py + pw / 2.0, t]
        elif axis == "Y":
            if not (math.isclose(py, ymin, abs_tol=1e-5) or math.isclose(py, ymax, abs_tol=1e-5)):
                raise ValueError(f"Port {pname} y={py} is not flush with board Y edges [{ymin}, {ymax}]")
            pts = [
                [px - pw / 2.0, py, -h - t],
                [px + pw / 2.0, py, -h - t],
                [px + pw / 2.0, py, t],
                [px - pw / 2.0, py, t],
            ]
            sheet = m.create_polyline(pts, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
            expected_bb = [px - pw / 2.0, py, -h - t, px + pw / 2.0, py, t]
        else:
            raise ValueError(f"Unsupported port axis {axis}")

        actual_bb = [float(v) for v in sheet.bounding_box]
        if any(abs(a - b) > 1e-4 for a, b in zip(actual_bb, expected_bb)):
            raise ValueError(f"Port {pname} bounding box {actual_bb} differs from expected {expected_bb}")

        int_line = [[px, py, -h], [px, py, 0.0]]
        bnd = app.lumped_port(
            sheet.name,
            integration_line=int_line,
            impedance=50,
            name=pname,
            renormalize=True,
        )
        if not bnd or bnd.name != pname:
            raise RuntimeError(f"Failed to assign Lumped Port {pname}")
        port_records[pname] = {
            "axis": axis,
            "x_mm": px,
            "y_mm": py,
            "width_mm": pw,
            "sheet_bounds_mm": actual_bb,
            "integration_line_mm": int_line,
            "impedance_ohm": 50.0,
        }

    margin_xy = float(spec.get("airbox_margin_xy_mm", 40.0))
    margin_z = float(spec.get("airbox_margin_z_mm", 35.0))
    outer = (
        xmin - margin_xy,
        ymin - margin_xy,
        -margin_z,
        xmax + margin_xy,
        ymax + margin_xy,
        margin_z,
    )
    hf.create_airbox(app, outer, None)

    center_ghz = float(spec["center_ghz"])
    start_ghz = float(spec["start_ghz"])
    stop_ghz = float(spec["stop_ghz"])
    points = int(spec["points"])
    setup, _ = hf.configure_setup(
        app,
        center_ghz=center_ghz,
        start_ghz=start_ghz,
        stop_ghz=stop_ghz,
        points=points,
        max_passes=max_passes,
        sweep_type="Interpolating",
    )
    if abs(max_delta_s - 0.02) > 1e-9:
        setup.props["MaxDeltaS"] = float(max_delta_s)
        setup.props["MaximumPasses"] = max_passes
        setup.props["MinimumConvergedPasses"] = 2
        setup.update()

    if solve_farfield:
        app.insert_infinite_sphere(
            definition="Theta-Phi",
            phi_start=0,
            phi_stop=360,
            phi_step=5,
            theta_start=0,
            theta_stop=180,
            theta_step=5,
            name="InfiniteSphere1",
        )

    valid = bool(app.validate_simple())
    if not valid:
        raise RuntimeError(f"AEDT validate_simple failed for {spec['case_id']}")

    return {
        "aedt_validation": True,
        "port_convention": "flush_board_edge_Z_-0.797_to_+0.035_intline_-0.762_to_0",
        "substrate": {"name": "RO4350B", "er": BOARD_ER, "tand": BOARD_TAND, "height_mm": h},
        "copper_thickness_mm": t,
        "board_mm": list(spec["board_mm"]),
        "ports": port_records,
        "resistors": rlc_records,
        "vias": via_records,
        "airbox_extents_mm": list(outer),
        "adaptive": {"frequency_ghz": center_ghz, "max_delta_s": max_delta_s, "max_passes": max_passes},
        "sweep": {"start_ghz": start_ghz, "stop_ghz": stop_ghz, "points": points, "type": "Interpolating"},
        "farfield_enabled": bool(solve_farfield),
    }


def _export_patch_farfield(app: Any, work: Path, center_ghz: float) -> dict[str, Any]:
    """Export InfiniteSphere1 RealizedGainTotal & GainTotal from Setup1 : LastAdaptive."""
    data = app.post.get_far_field_data(
        expressions=["RealizedGainTotal", "GainTotal"],
        setup_sweep_name="Setup1 : LastAdaptive",
        domain="InfiniteSphere1",
        sweeps={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{center_ghz}GHz"]},
    )
    if not data:
        # Fallback without explicit Freq filter if LastAdaptive only contains the solution frequency
        data = app.post.get_far_field_data(
            expressions=["RealizedGainTotal", "GainTotal"],
            setup_sweep_name="Setup1 : LastAdaptive",
            domain="InfiniteSphere1",
            sweeps={"Theta": ["All"], "Phi": ["All"]},
        )
    if not data:
        raise RuntimeError("HFSS did not return far-field data from Setup1 : LastAdaptive")
    csv_path = work / "far_field_3p5.csv"
    data.export_data_to_csv(str(csv_path))

    # Extract broadside (Theta=0) and peak linear -> dBi
    import csv as csv_mod

    broadside_realized_vals: list[float] = []
    broadside_gain_vals: list[float] = []
    max_realized = -1e9
    max_gain = -1e9

    def _to_dbi(raw_v: float) -> float:
        # AEDT exports Gain/RealizedGain in linear ratio or dB depending on unit tag; handle via column header or range.
        return 10.0 * math.log10(max(raw_v, 1e-12))

    with csv_path.open("r", encoding="utf-8-sig") as fh:
        header_line = fh.readline()
        delim = ";" if ";" in header_line and "," not in header_line else ","
        fh.seek(0)
        reader = csv_mod.DictReader(fh, delimiter=delim)
        cols = reader.fieldnames or []
        theta_col = next((c for c in cols if "theta" in c.lower()), None)
        rg_col = next(
            (c for c in cols if "realizedgaintotal" in c.lower().replace(" ", "") and "imag" not in c.lower()),
            None,
        )
        gt_col = next(
            (
                c
                for c in cols
                if "gaintotal" in c.lower().replace(" ", "")
                and "realized" not in c.lower()
                and "imag" not in c.lower()
            ),
            None,
        )
        if not theta_col or not rg_col or not gt_col:
            raise RuntimeError(f"Unexpected far-field CSV columns: {cols}")
        is_db = "[db]" in rg_col.lower()
        for row in reader:
            th = float(row[theta_col])
            rg_raw = float(row[rg_col])
            gt_raw = float(row[gt_col])
            rg = rg_raw if is_db else _to_dbi(rg_raw)
            gt = gt_raw if is_db else _to_dbi(gt_raw)
            max_realized = max(max_realized, rg)
            max_gain = max(max_gain, gt)
            if abs(th) <= 1e-3:
                broadside_realized_vals.append(rg)
                broadside_gain_vals.append(gt)

    if not broadside_realized_vals:
        raise RuntimeError("No Theta=0 broadside rows found in far_field_3p5.csv")
    ff_summary = {
        "frequency_ghz": center_ghz,
        "csv_path": str(csv_path.name),
        "broadside_realized_gain_dbi": float(sum(broadside_realized_vals) / len(broadside_realized_vals)),
        "broadside_gain_dbi": float(sum(broadside_gain_vals) / len(broadside_gain_vals)),
        "peak_realized_gain_dbi": float(max_realized),
        "peak_gain_dbi": float(max_gain),
    }
    hf.write_json(work / "far_field_summary.json", ff_summary)
    return ff_summary


def build_and_solve_planar(
    spec: dict[str, Any],
    geometry_ir: dict[str, Any],
    *,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    solve_farfield: bool = False,
    archive_root: Path = ARCHIVE_V2,
    work_root: Path = WORK_V2,
    force_resolve: bool = False,
) -> Path:
    """Build, validate, solve in HFSS 2026.1 on a short ASCII work path, and publish evidence."""
    validate_grid_ir(geometry_ir)
    case_id = str(spec["case_id"])
    n_ports = len(spec["ports"])
    ts_name = f"native.s{n_ports}p"
    work = (work_root / case_id).resolve()
    final = (archive_root / case_id).resolve()
    spec_payload = {
        "spec": spec,
        "geometry_ir": geometry_ir,
        "max_delta_s": float(max_delta_s),
        "solve_farfield": bool(solve_farfield),
    }
    spec_hash = _canonical_hash(spec_payload)

    ev_file = final / "evidence.json"
    if ev_file.exists() and not force_resolve:
        ev = json.loads(hf.long_path(ev_file) if False else ev_file.read_text(encoding="utf-8-sig"))
        if (
            ev.get("status") == "SOLVED"
            and ev.get("spec_sha256") == spec_hash
            and (final / f"{case_id}.aedt").is_file()
            and (final / ts_name).is_file()
        ):
            return final

    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError(f"HFSS solve directory must be short ASCII (<90 chars): {work}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    hf.write_json(work / "spec.json", spec_payload)
    hf.write_json(work / "geometry_ir.json", geometry_ir)

    from ansys.aedt.core import __version__ as pyaedt_version

    app = hf.launch_hfss(spec.get("design_name", case_id))
    ff_summary: dict[str, Any] | None = None
    try:
        preflight = _build_geometry(
            app,
            spec,
            max_delta_s=max_delta_s,
            max_passes=max_passes,
            solve_farfield=solve_farfield,
        )
        hf.write_json(work / "preflight.json", preflight)
        summary = hf.solve_and_export(
            app,
            work,
            ts_name,
            geometry_ir,
            case_id,
            hpc_cores=4,
            hpc_tasks=1,
        )
        if not all(summary.get(k) for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError(f"HFSS solve incomplete for {case_id}: {summary}")
        if solve_farfield:
            ff_summary = _export_patch_farfield(app, work, float(spec["center_ghz"]))
            app.save_project(str(work / f"{case_id}.aedt"))
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)

    conv = _verify_convergence_limit(work / "convergence.prop", max_delta_s)
    ts = parse_touchstone(work / ts_name, n_ports=n_ports)
    expected_ports = [f"P{i}" for i in range(1, n_ports + 1)]
    if ts["port_names"] != expected_ports:
        raise ValueError(f"Touchstone port map {ts['port_names']} != {expected_ports}")
    phys = check_physical_validity(ts, reciprocal=(n_ports >= 2))
    if not phys["valid"]:
        raise RuntimeError(f"Physical validity failed for {case_id}: {phys}")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    extra = ["preflight.json", "spec.json", "geometry_ir.json"]
    if solve_farfield:
        extra.extend(["far_field_3p5.csv", "far_field_summary.json"])
    hf.publish_artifacts(work, final, case_id, ts_name, extra)

    ev = {
        "status": "SOLVED",
        "case_id": case_id,
        "family_id": spec["family_id"],
        "spec_sha256": spec_hash,
        "geometry_ir": geometry_ir,
        "model_path": str(final / f"{case_id}.aedt"),
        "model_sha256": hf.sha256_file(final / f"{case_id}.aedt"),
        "touchstone_path": str(final / ts_name),
        "touchstone_sha256": hf.sha256_file(final / ts_name),
        "preflight": preflight,
        "convergence": conv,
        "physical_validity": phys,
        "far_field": ff_summary,
        "solver": "HFSS 2026.1 DrivenModal",
        "pyaedt_version": pyaedt_version,
        "python_version": sys.version,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(ev_file, ev)
    return final
