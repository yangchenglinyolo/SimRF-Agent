"""Audit a saved branchline model on an isolated copy with native AEDT geometry queries."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from . import builder, web_data
from tools.hfss import hfss_common as hf

ROOT = builder.ROOT
TOL = 1e-5  # mm; native rectangular model precision


def _number(value, unit=""):
    parsed = re.fullmatch(r"\s*([-+\d.eE]+)\s*" + re.escape(unit) + r"\s*", str(value), re.I)
    if not parsed:
        raise ValueError(f"Unrecognized native value {value!r}, expected {unit!r}")
    return float(parsed[1])


def _coordinate_mm(value):
    # Native properties can return a numeric coordinate or a unit-bearing literal
    # when a saved AEDT design is reopened. Reject other units explicitly.
    text = str(value).strip()
    return _number(text, "mm" if text.lower().endswith("mm") else "")


def _com_query(model, method_name: str, arg: int, *, attempts: int = 5, delay_s: float = 0.25):
    """Query AEDT oeditor topology APIs with bounded retry on transient None/COM glitches."""
    last_exc = None
    for attempt in range(attempts):
        try:
            res = getattr(model.oeditor, method_name)(int(arg))
        except Exception as exc:
            last_exc = exc
            res = None
        if res is not None:
            return res
        if attempt + 1 < attempts:
            refresh = getattr(model, "refresh", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:
                    pass
            time.sleep(delay_s * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"AEDT oeditor.{method_name}({int(arg)}) failed after {attempts} attempts: {last_exc}") from last_exc
    raise RuntimeError(f"AEDT oeditor.{method_name}({int(arg)}) returned None after {attempts} attempts")


def _extract_once(app, run_id, *, variables=None):
    model = app.modeler

    @lru_cache(None)
    def vertex(vid):
        return [round(float(x), 9) for x in _com_query(model, "GetVertexPosition", int(vid))]

    @lru_cache(None)
    def edge(eid):
        return [vertex(v) for v in _com_query(model, "GetVertexIDsFromEdge", int(eid))]

    objects = {}
    obj_names = model.object_names
    if obj_names is None:
        raise RuntimeError("AEDT modeler.object_names returned None")
    for name in obj_names:
        obj = model[name]
        if obj is None or obj.faces is None or obj.bounding_box is None:
            raise RuntimeError(f"AEDT object {name!r} topology returned None")
        faces = []
        for face in obj.faces:
            if face is None or face.area is None:
                raise RuntimeError(f"AEDT face on {name!r} returned None")
            fid = int(face.id)
            faces.append(
                dict(
                    id=fid,
                    area=float(face.area),
                    points=[vertex(v) for v in _com_query(model, "GetVertexIDsFromFace", fid)],
                    edges=[edge(e) for e in _com_query(model, "GetEdgeIDsFromFace", fid)],
                )
            )
        objects[name] = dict(
            id=int(obj.id),
            object_type=obj.object_type,
            material=obj.material_name,
            solve_inside=obj.solve_inside,
            bounds=list(obj.bounding_box),
            faces=faces,
            volume_mm3=float(obj.volume) if obj.object_type == "Solid" else None,
        )
    ports, boundaries = {}, {}
    app_bounds = app.boundaries
    if app_bounds is None:
        raise RuntimeError("AEDT app.boundaries returned None")
    for boundary in app_bounds:
        props = getattr(boundary, "props", None)
        if props is None:
            raise RuntimeError(f"AEDT boundary {getattr(boundary, 'name', '?')!r} props returned None")
        boundaries[boundary.name] = dict(type=boundary.type, faces=list(props.get("Faces", [])))
        if boundary.type != "Lumped Port":
            continue
        mode = props["Modes"]["Mode1"]
        integration = mode.get("IntLine", {})
        if "GeometryPosition" in integration:
            line = [[_coordinate_mm(p[axis + "Position"]) for axis in "XYZ"]
                    for p in integration["GeometryPosition"]]
        else:
            line = [[_number(v, "mm") for v in integration[k]] for k in ("Start", "End") if k in integration]
        assigned = props.get("Objects", [])
        sheets = [name for name, obj in objects.items() if name in assigned or obj["id"] in assigned]
        ports[boundary.name] = dict(
            sheet=sheets[0] if len(sheets) == 1 else None,
            assignments=assigned,
            line_mm=line,
            use_line=mode.get("UseIntLine", False),
            impedance=props.get("Impedance"),
            renorm_impedance=mode.get("RenormImp"),
        )
    sub, copper = app.materials["RO4350B"], app.materials["copper"]
    setup = next(s for s in app.setups if s.name == "Setup1")
    sweeps = hf.native_sweeps(app)
    return dict(
        run_id=run_id,
        units=model.model_units,
        design=app.design_name,
        solution=app.solution_type,
        objects=objects,
        ports=ports,
        boundaries=boundaries,
        excitations=list(app.excitation_names),
        material=dict(
            permittivity=float(sub.permittivity.value),
            loss_tangent=float(sub.dielectric_loss_tangent.value),
            copper_conductivity_s_per_m=float(copper.conductivity.value),
        ),
        variables_mm={key: app.get_evaluated_value(variable, "mm") for key, variable in
                      (variables if variables is not None else
                       {k: v[0] for k, v in builder.PARAMETERS.items()}).items()},
        setup={
            k: setup.props.get(k) for k in ("Frequency", "MaxDeltaS", "MaximumPasses", "MinimumConvergedPasses")
        },
        sweeps=sweeps,
        sweep=sweeps.get("Sweep1", {}),
    )


def _extract(app, run_id, *, variables=None):
    """Extract native AEDT topology with one outer refresh retry on transient COM None/Attribute/Type errors."""
    try:
        return _extract_once(app, run_id, variables=variables)
    except (RuntimeError, TypeError, AttributeError):
        modeler = getattr(app, "modeler", None)
        for fn_name in ("refresh_all_ids", "refresh"):
            fn = getattr(modeler, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        time.sleep(0.5)
        return _extract_once(app, run_id, variables=variables)


def _near(a, b, tol=TOL):
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(_near(x, y, tol) for x, y in zip(a, b))
    return isinstance(a, (int, float)) and abs(a - b) <= tol


def _face_shape(face, axis):
    """Build a planar region from measured linear edge endpoints including inner loops."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union

    keep = [i for i in range(3) if i != axis]
    segments = []
    for edge in face["edges"]:
        if len(edge) != 2:
            raise ValueError("Nonlinear or missing native edge")
        segments.append([[p[i] for i in keep] for p in edge])
    shapes = []
    for poly in polygonize([LineString(s) for s in segments]):
        x, y = poly.representative_point().coords[0]
        # Even/odd rule distinguishes material from a hole even if the hole has a larger area.
        crossings = sum(
            (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            for (x1, y1), (x2, y2) in segments
        )
        if crossings % 2:
            shapes.append(poly)
    shape = unary_union(shapes)
    if shape.is_empty or not _near(shape.area, face["area"]):
        raise ValueError(f"Cannot reconstruct native planar face {face['id']} from its boundary")
    return shape


def _at(obj, axis, location):
    return [f for f in obj["faces"] if f["points"] and all(_near(p[axis], location) for p in f["points"])]


def _section(obj, axis, location):
    from shapely.ops import unary_union

    return unary_union([_face_shape(f, axis) for f in _at(obj, axis, location)])


def inspect_native(native, ir, design):
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    checks = []

    def check(name, condition, observed, expected):
        checks.append(dict(name=name, passed=bool(condition), observed=observed, expected=expected))

    def measure(name, observed, expected):
        check(name, _near(observed, expected), observed, expected)

    objects, p = native["objects"], ir["parameters"]
    copper, ground, board, air = [objects[n] for n in ("SignalCopper", "Ground", "Substrate", "AirBox")]
    w, s, l, f, d = [
        p[k] for k in ("series_width_mm", "shunt_width_mm", "arm_length_mm", "feed_width_mm", "feed_length_mm")
    ]
    substrate = design["substrate"]
    h, t = substrate["thickness_mm"], substrate["copper_thickness_mm"]
    check(
        "design / solution / units",
        (native["design"], native["solution"], native["units"]) == ("Branchline", "Modal", "mm"),
        [native["design"], native["solution"], native["units"]],
        ["Branchline", "Modal", "mm"],
    )
    for key, value in p.items():
        measure("saved variable " + key, native["variables_mm"].get(key), value)
    expected_objects = {"SignalCopper", "Ground", "Substrate", "AirBox", *(f"P{i}_sheet" for i in range(1, 5))}
    check("object inventory", set(objects) == expected_objects, sorted(objects), sorted(expected_objects))
    for name, mat, solve_inside in [
        ("SignalCopper", "copper", False),
        ("Ground", "copper", False),
        ("Substrate", substrate["name"].lower(), True),
        ("AirBox", "vacuum", True),
    ]:
        obj = objects[name]
        actual = [obj["object_type"], obj["material"].lower(), obj["solve_inside"]]
        check(
            name + " material / solid / solve-inside",
            actual == ["Solid", mat, solve_inside],
            actual,
            ["Solid", mat, solve_inside],
        )
    measure("substrate Er", native["material"]["permittivity"], substrate["relative_permittivity"])
    measure("substrate loss tangent", native["material"]["loss_tangent"], substrate["loss_tangent"])
    measure("copper bulk conductivity S/m", native["material"]["copper_conductivity_s_per_m"], 5.8e7)
    board_box = [-d, -12, -h, l + d, l + 12, 0]
    gnd_box = [-d, -12, -h - t, l + d, l + 12, -h]
    air_box = [-d - 25, -37, -26, l + d + 25, l + 37, 26]
    measure("substrate bounds mm", board["bounds"], board_box)
    measure("ground bounds mm", ground["bounds"], gnd_box)
    measure("air bounds mm", air["bounds"], air_box)
    rect = box(-d, -12, l + d, l + 12)
    outer = (air_box[3] - air_box[0]) * (air_box[4] - air_box[1]) * (air_box[5] - air_box[2])
    measure("substrate volume mm3", board["volume_mm3"], rect.area * h)
    measure("ground volume mm3", ground["volume_mm3"], rect.area * t)
    # Match the complete native top and bottom polygons, including the central opening.
    strips = {
        "series_lower": box(0, -w / 2, l, w / 2),
        "series_upper": box(0, l - w / 2, l, l + w / 2),
        "shunt_left": box(-s / 2, 0, s / 2, l),
        "shunt_right": box(l - s / 2, 0, l + s / 2, l),
        "feed P1": box(-d, -f / 2, 0, f / 2),
        "feed P2": box(l, -f / 2, l + d, f / 2),
        "feed P3": box(l, l - f / 2, l + d, l + f / 2),
        "feed P4": box(-d, l - f / 2, 0, l + f / 2),
    }
    expected = unary_union(list(strips.values()))
    shape = _section(copper, 2, t)
    native["footprint"] = mapping(shape)
    measure("signal bounds mm", copper["bounds"], [*expected.bounds[:2], 0, *expected.bounds[2:], t])
    for name, strip in strips.items():
        measure(name + " missing native area mm2", strip.difference(shape).area, 0)
    for level, face in [(0, _section(copper, 2, 0)), (t, shape)]:
        measure(f"signal footprint XOR at z={level} mm (mm2)", face.symmetric_difference(expected).area, 0)
    measure("signal copper volume mm3", copper["volume_mm3"], expected.area * t)
    measure("air cavity volume mm3", air["volume_mm3"], outer - rect.area * (h + t) - expected.area * t)
    topology = [shape.geom_type, len(shape.interiors) if shape.geom_type == "Polygon" else None]
    check("single connected copper with one opening", topology == ["Polygon", 1], topology, ["Polygon", 1])
    measure(
        "substrate to signal contact mm2",
        _section(board, 2, 0).intersection(_section(copper, 2, 0)).area,
        expected.area,
    )
    measure(
        "substrate to ground contact mm2",
        _section(board, 2, -h).intersection(_section(ground, 2, -h)).area,
        rect.area,
    )
    outer_faces = {q["id"] for i, n in enumerate(air_box) for q in _at(air, i % 3, n)}
    rad = native["boundaries"].get("Radiation", {})
    check(
        "radiation on six exterior air faces",
        rad.get("type") == "Radiation" and len(outer_faces) == 6 and set(rad.get("faces", [])) == outer_faces,
        rad,
        sorted(outer_faces),
    )
    check(
        "boundary inventory",
        set(native["boundaries"]) == {"Radiation", *builder.ROLES},
        sorted(native["boundaries"]),
        ["Radiation", *builder.ROLES],
    )
    expected_modes = {name + ":1" for name in builder.ROLES}
    check(
        "four native modal excitations",
        len(native["excitations"]) == 4 and set(native["excitations"]) == expected_modes,
        native["excitations"],
        sorted(expected_modes),
    )
    port_specs = {v["name"]: v for v in design["ports"]}
    for name, (x, y) in zip(builder.ROLES, [(-d, 0), (l + d, 0), (l + d, l), (-d, l)]):
        port = native["ports"].get(name, {})
        sheet = objects.get(port.get("sheet"), {})
        check(
            name + " sheet assignment",
            port.get("sheet") == name + "_sheet" and sheet.get("object_type") == "Sheet",
            [port.get("sheet"), sheet.get("object_type")],
            [name + "_sheet", "Sheet"],
        )
        if not sheet:
            continue
        measure(name + " sheet bounds mm", sheet["bounds"], [x, y - f / 2, -h - t, x, y + f / 2, t])
        sheet_shape = _section(sheet, 0, x)
        for label, obj in [("signal", copper), ("ground", ground)]:
            face = _section(obj, 0, x)
            measure(
                name + " " + label + " end face / sheet overlap mm2", sheet_shape.intersection(face).area, f * t
            )
        measure(name + " physical integration line mm", port.get("line_mm"), [[x, y, -h], [x, y, 0]])
        check(name + " active integration line", port.get("use_line") is True, port.get("use_line"), True)
        for k in ("impedance", "renorm_impedance"):
            measure(name + " " + k + " ohm", _number(port[k], "ohm"), port_specs[name]["reference_ohm"])
    check(
        "adaptive and sweep",
        native["setup"]["Frequency"] == "3.5GHz"
        and native["setup"]["MaxDeltaS"] <= 0.02
        and native["setup"]["MinimumConvergedPasses"] >= 2
        and native["sweep"].get("RangeCount") == 161
        and [_number(native["sweep"][k], "GHz") for k in ("RangeStart", "RangeEnd")]
        == design["frequency_bands_ghz"][0],
        [native["setup"], native["sweep"]],
        {
            "f0_ghz": 3.5,
            "max_delta_s": 0.02,
            "minimum_converged_passes": 2,
            "points": 161,
            "band_ghz": design["frequency_bands_ghz"][0],
        },
    )
    check(
        "adaptive maximum passes",
        native["setup"].get("MaximumPasses") == 20,
        native["setup"].get("MaximumPasses"),
        20,
    )
    check(
        "sweep type",
        native["sweep"].get("Type") == "Interpolating",
        native["sweep"].get("Type"),
        "Interpolating",
    )
    check(
        "active sweep inventory",
        set(native["sweeps"]) == {"Sweep1"} and native["sweep"].get("Enabled") is True,
        {"names": sorted(native["sweeps"]), "enabled": native["sweep"].get("Enabled")},
        {"names": ["Sweep1"], "enabled": True},
    )
    return checks


def require_live_preflight(app, ir, work, preflight):
    """Record independent measurements of the active model before dispatching HFSS."""
    report = {"status": "FAIL", "checks": []}
    preflight["native_model"] = report
    try:
        spec = ROOT / "phase0/records/COUPLER_3P5_BRANCHLINE/DesignSpec.json"
        design = json.loads(spec.read_bytes())
        native = _extract(app, work.name)
        report["checks"] = inspect_native(native, ir, design)
        failed = [row["name"] for row in report["checks"] if not row["passed"]]
        if failed or not report["checks"]:
            raise ValueError("Native preflight failed: " + (", ".join(failed) or "no measurements"))
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        hf.write_json(work / "preflight.json", preflight)


def audit_model(run_id: str):
    from ansys.aedt.core import Hfss

    details = web_data.run_detail(run_id)
    evidence = {
        k: {**details["artifacts"][k], "path": str(ROOT / details["artifacts"][k]["path"])}
        for k in ("model", "touchstone")
    }
    source = Path(evidence["model"]["path"])
    ir_path = source.parent / "geometry_ir.json"
    ir_bytes = ir_path.read_bytes()
    ir = json.loads(ir_bytes)
    design = json.loads((source.parent / "records/DesignSpec.json").read_bytes())
    out = ROOT / "runs/rf_model_audits" / run_id / uuid4().hex[:12]
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema_version="1",
        status="FAIL",
        run_id=run_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        status_scope="saved HFSS model geometry, ports, materials and setup",
        archived_electrical_constraints_passed=details["passed"],
        audit_engine="AEDT " + hf.AEDT_VERSION + " / PyAEDT native solid modeler",
        source="Saved native AEDT model reopened on an isolated copy via PyAEDT; no solve",
        output_dir=str(out),
        report_path=str(out / "audit.json"),
        artifacts=evidence,
        geometry_ir_sha256=hf.sha256_file(ir_path),
        checks=[],
        views={},
    )
    try:
        frozen_ir = json.loads((source.parent / "records/GeometrySpec.json").read_bytes())
        if (
            frozen_ir["provenance"]["data_sha256"] != report["geometry_ir_sha256"]
            or ir["parameters"] != details["geometry"]["parameters"]
            or ir["revision"] != details["geometry"]["revision"]
        ):
            raise ValueError("Geometry IR changed since registration")
        builder.WORK.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="aud_", dir=builder.WORK, ignore_cleanup_errors=True) as work:
            model = Path(work) / "coupler.aedt"
            copyfile(source, model)
            if hf.sha256_file(model) != evidence["model"]["sha256"]:
                raise ValueError("Model copy differs from registered SHA-256")
            app = Hfss(
                project=str(model),
                version=hf.AEDT_VERSION,
                non_graphical=True,
                new_desktop=True,
                close_on_exit=True,
            )
            try:
                if Path(app.project_file).resolve() != model.resolve():
                    raise ValueError("Unexpected active project")
                native = _extract(app, run_id)
            finally:
                app.release_desktop(close_projects=True, close_desktop=True)
        native_path = out / "native_geometry.json"
        try:
            report["checks"] = inspect_native(native, ir, design)
        finally:
            hf.write_json(native_path, native)
            report["native_geometry_path"] = str(native_path)
            report["native_geometry_sha256"] = hf.sha256_file(native_path)
        from .model_audit_views import render_views

        report["views"] = render_views(native, out)
        if not {"top", "section", "iso"} <= report["views"].keys() or not all(
            Path(v).stat().st_size for v in report["views"].values()
        ):
            raise ValueError("Native review views incomplete")
        report["view_sha256"] = {k: hf.sha256_file(v) for k, v in report["views"].items()}
        if (
            any(hf.sha256_file(v["path"]) != v["sha256"] for v in evidence.values())
            or ir_path.read_bytes() != ir_bytes
        ):
            raise ValueError("Evidence changed during audit")
        if report["checks"] and all(c["passed"] for c in report["checks"]):
            report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    staged = out / "audit.tmp"
    hf.write_json(staged, report)
    staged.replace(out / "audit.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    report = audit_model(parser.parse_args().run_id)
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 1)
