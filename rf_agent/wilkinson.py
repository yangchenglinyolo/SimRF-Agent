"""Build, solve and reopen a native 3.5 GHz RO4350B two-way Wilkinson divider."""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
from tools.agent import design as layout_model
from tools.hfss import hfss_common as hf
from src.emdesignarena.predesign.transmission_line import wilkinson as transmission_line_seed
from . import builder, model_audit
from .verify_hfss_report import tree_digest

TOPOLOGY = "single_section_microstrip_wilkinson"
ARCHIVE = builder.ARCHIVE / "wilkinson"
WORK = builder.WORK
VARIABLES = {
    "w50_mm": "y_WIL_w_Feed",
    "w70_mm": "y_WIL_w_Arm",
    "arm_end_x_mm": "x_WIL_End",
    "ysep_mm": "y_WIL_Offset",
}
INPUT_X, OUTPUT_X, BOARD_HALF_Y = 10.0, 28.0, 15.0
LANDING = 0.3
SWEEPS = {
    "Sweep1": ("Interpolating", 2.5, 4.5, 401),
    "Acceptance": ("Discrete", 3.325, 3.675, 51),
}
TASK = builder.ROOT / "benchmarks/tasks/divider_3p5_wilkinson.json"
NOTICE = "电路级预测，未经 HFSS 验证"
SOURCE_BYTES = Path(__file__).read_bytes()
SOURCE_HASH = hashlib.sha256(SOURCE_BYTES).hexdigest()


def baseline_ir():
    return {
        "design_id": "RF_AGENT_WILKINSON",
        "revision": 1,
        "topology": TOPOLOGY,
        "units": "mm",
        "parameters": {k: layout_model.DEFAULT_PARAMS[k] for k in VARIABLES},
    }


def dimensioning():
    seed = transmission_line_seed(3.5e9, hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["permittivity"])
    p = baseline_ir()["parameters"]
    vertical = p["ysep_mm"]
    quarter = seed["branch_length_mm"]
    straight = round(quarter - vertical, 1)
    p.update(
        w50_mm=round(seed["feed"]["width_mm"], 1),
        w70_mm=round(seed["branch"]["width_mm"], 1),
        arm_end_x_mm=round(INPUT_X + straight, 1),
    )
    return dict(
        status="CANDIDATE",
        notice=NOTICE,
        topology=TOPOLOGY,
        f0_ghz=3.5,
        stack=hf.SUBSTRATE,
        reference_ohm=50.0,
        isolation_ohm=100.0,
        transmission_line_estimate=seed,
        branch_centerline_target_mm=quarter,
        branch_y_from_tee_mm=vertical,
        branch_horizontal_straight_mm=straight,
        quantized_centerline_mm=vertical + straight,
        tee_x_mm=INPUT_X,
        output_junction_x_mm=p["arm_end_x_mm"],
        candidate_parameters_mm=p,
        method="Zarm=sqrt(2)*Z0, Riso=2*Z0. Subtract the vertical routing segment from the quarter-wave centerline before quantizing the horizontal arm. Tee, bend and landing corrections require HFSS.",
    )


def dimensioned_ir():
    result = baseline_ir()
    result["parameters"] = dimensioning()["candidate_parameters_mm"]
    validate_ir(result)
    return result


def validate_ir(ir):
    if (
        not isinstance(ir, dict)
        or ir.keys() != baseline_ir().keys()
        or ir["topology"] != TOPOLOGY
        or ir["units"] != "mm"
    ):
        raise ValueError("Invalid Wilkinson Geometry IR")
    if (
        not isinstance(ir["design_id"], str)
        or not builder.SAFE_NAME.fullmatch(ir["design_id"])
        or type(ir["revision"]) is not int
        or ir["revision"] < 1
    ):
        raise ValueError("Invalid design identity")
    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != VARIABLES.keys():
        raise ValueError("Wilkinson requires w50_mm, w70_mm, arm_end_x_mm and ysep_mm")
    for name, value in p.items():
        if type(value) not in (int, float) or not np.isfinite(value) or Decimal(str(value)) % Decimal(".1"):
            raise ValueError(f"{name} must be finite on a 0.1 mm grid")
    if p["w50_mm"] <= LANDING or not 1.5 <= p["ysep_mm"] <= 8:
        raise ValueError(
            "Terminals too narrow for the copper landing, or half-spacing outside the supported range"
        )
    layout_model.validate_params(p)


def _build(app, ir):
    p = ir["parameters"]
    h, t = hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["copper_thickness_mm"]
    for k, v in VARIABLES.items():
        app[v] = f"{p[k]:.1f}mm"
    w, a, end, sep = VARIABLES.values()
    hf.ensure_substrate(app)
    m = app.modeler
    hf.create_substrate(app, 0, -BOARD_HALF_Y, OUTPUT_X, BOARD_HALF_Y)
    g = m.create_box(
        [0, -BOARD_HALF_Y, -h - t], [OUTPUT_X, 2 * BOARD_HALF_Y, t], name="Ground", material="copper"
    )
    g.solve_inside = False
    strips = [
        ("SignalCopper", 0, f"-{w}/2", "10mm", w),
        ("SplitBar", f"10mm-{a}/2", f"-{sep}-{a}/2", a, f"2*{sep}+{a}"),
    ]
    for sign, label in [("", "Top"), ("-", "Bottom")]:
        strips += [
            ("Arm" + label, f"10mm-{a}/2", f"{sign}{sep}-{a}/2", f"{end}-10mm+{a}/2", a),
            ("Output" + label, f"{end}-0.1mm", f"{sign}{sep}-{w}/2", f"28.1mm-{end}", w),
        ]
    names = [m.create_box([x, y, 0], [dx, dy, t], name=n, material="copper").name for n, x, y, dx, dy in strips]
    if not m.unite(names):
        raise RuntimeError("Copper union failed")
    m["SignalCopper"].solve_inside = False
    top = p["ysep_mm"] - p["w50_mm"] / 2 + LANDING
    # Overlap each output landing on its copper TOP face; the middle spans the open gap.
    r = m.create_rectangle(
        "XY", [end, f"-{sep}+{w}/2-0.3mm", t], ["1mm", f"2*{sep}-{w}+0.6mm"], name="Riso_sheet"
    )
    mid = p["arm_end_x_mm"] + 0.5
    if not app.assign_lumped_rlc_to_sheet(
        r.name, start_direction=[[mid, -top, t], [mid, top, t]], rlc_type="Serial", resistance=100, name="Riso"
    ):
        raise RuntimeError("Could not assign output isolation resistor")
    for port, x, ye, y in [
        ("P1", 0, 0, 0),
        ("P2", OUTPUT_X, sep, p["ysep_mm"]),
        ("P3", OUTPUT_X, "-" + sep, -p["ysep_mm"]),
    ]:
        sheet = m.create_rectangle("YZ", [x, f"{ye}-{w}/2", -h - t], [w, h + 2 * t], name=port + "_sheet")
        if not app.lumped_port(
            sheet.name, integration_line=[[x, y, -h], [x, y, 0]], impedance=50, name=port, renormalize=True
        ):
            raise RuntimeError("Could not assign " + port)
    hf.create_airbox(app, (-30, -45, -31, OUTPUT_X + 30, 45, 31), None)
    wide_type, wide_start, wide_stop, wide_points = SWEEPS["Sweep1"]
    hf.configure_setup(
        app, start_ghz=wide_start, stop_ghz=wide_stop, points=wide_points, max_passes=20, sweep_type=wide_type
    )
    acceptance_type, acceptance_start, acceptance_stop, acceptance_points = SWEEPS["Acceptance"]
    if not app.create_linear_count_sweep(
        setup="Setup1",
        unit="GHz",
        start_frequency=acceptance_start,
        stop_frequency=acceptance_stop,
        num_of_freq_points=acceptance_points,
        name="Acceptance",
        save_fields=False,
        sweep_type=acceptance_type,
    ):
        raise RuntimeError("Could not set up the discrete task-band sweep")


def _audit(app, ir, run_id):
    n = model_audit._extract(app, run_id, variables=VARIABLES)
    near, section, number = model_audit._near, model_audit._section, model_audit._number
    checks = []

    def check(name, passed, observed):
        checks.append({"name": name, "passed": bool(passed), "observed": observed})

    def measure(name, value, target):
        check(name, near(value, target), {"value": value, "expected": target})

    p = ir["parameters"]
    h, t = hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["copper_thickness_mm"]
    objs = n["objects"]
    cu, ground, sub, air = (objs[s] for s in ("SignalCopper", "Ground", "Substrate", "AirBox"))
    ports = {"P1": (0, 0), "P2": (OUTPUT_X, p["ysep_mm"]), "P3": (OUTPUT_X, -p["ysep_mm"])}
    check(
        "object inventory",
        set(objs)
        == {"SignalCopper", "Ground", "Substrate", "AirBox", "Riso_sheet", *(s + "_sheet" for s in ports)},
        sorted(objs),
    )
    check(
        "native setup",
        n["design"] == "Wilkinson"
        and n["solution"] == "Modal"
        and n["units"] == "mm"
        and n["setup"]["Frequency"] == "3.5GHz"
        and n["setup"]["MaxDeltaS"] <= 0.02
        and n["setup"]["MinimumConvergedPasses"] >= 2,
        n["setup"],
    )
    sweep_props = n["sweeps"]
    check("native sweep inventory", sweep_props.keys() == SWEEPS.keys(), sorted(sweep_props))
    for name, (kind, low, high, count) in SWEEPS.items():
        observed = sweep_props.get(name, {})
        try:
            endpoints = [number(observed.get(key), "GHz") for key in ("RangeStart", "RangeEnd")]
        except ValueError:
            endpoints = None
        check(
            name + " native sweep settings",
            observed.get("Type") == kind
            and observed.get("Enabled") is True
            and observed.get("RangeCount") == count
            and near(endpoints, [low, high], 1e-8),
            observed,
        )
    for key, expected in p.items():
        measure(key, n["variables_mm"][key], expected)
    for name, material, inside in [
        ("Substrate", "ro4350b", True),
        ("AirBox", "vacuum", True),
        ("SignalCopper", "copper", False),
        ("Ground", "copper", False),
    ]:
        o = objs[name]
        check(
            name + " solid material",
            (o["object_type"], o["material"].lower(), o["solve_inside"]) == ("Solid", material, inside),
            [o["object_type"], o["material"], o["solve_inside"]],
        )
    measure("substrate dielectric constant", n["material"]["permittivity"], hf.SUBSTRATE["permittivity"])
    measure("substrate loss tangent", n["material"]["loss_tangent"], hf.SUBSTRATE["loss_tangent"])
    measure("copper conductivity S/m", n["material"]["copper_conductivity_s_per_m"], 5.8e7)
    measure("substrate bounds", sub["bounds"], [0, -BOARD_HALF_Y, -h, OUTPUT_X, BOARD_HALF_Y, 0])
    measure("ground bounds", ground["bounds"], [0, -BOARD_HALF_Y, -h - t, OUTPUT_X, BOARD_HALF_Y, -h])
    measure("air extents", air["bounds"], [-30, -45, -31, OUTPUT_X + 30, 45, 31])
    faces = {f["id"] for i, v in enumerate(air["bounds"]) for f in model_audit._at(air, i % 3, v)}
    boundary_types = {name: boundary["type"] for name, boundary in n["boundaries"].items()}
    expected_boundaries = {"Radiation": "Radiation", "Riso": "Lumped RLC", **dict.fromkeys(ports, "Lumped Port")}
    check("native boundary inventory", boundary_types == expected_boundaries, boundary_types)
    rad = n["boundaries"].get("Radiation", {})
    check(
        "six external radiation faces",
        rad.get("type") == "Radiation" and len(faces) == 6 and faces == set(rad.get("faces", [])),
        rad,
    )
    layout = layout_model.derive_layout(p)
    expected = unary_union([box(r["x0"], r["y0"], r["x1"], r["y1"]) for r in layout["traces"]])
    copper_top = section(cu, 2, t)
    measure("complete native trace footprint XOR mm2", copper_top.symmetric_difference(expected).area, 0)
    measure("signal copper volume mm3", cu["volume_mm3"], expected.area * t)
    measure(
        "substrate-copper contact mm2", section(sub, 2, 0).intersection(section(cu, 2, 0)).area, expected.area
    )
    measure(
        "ground-substrate contact mm2",
        section(sub, 2, -h).intersection(section(ground, 2, -h)).area,
        OUTPUT_X * 2 * BOARD_HALF_Y,
    )
    check(
        "native modal port order and count",
        set(n["excitations"]) == {v + ":1" for v in ports},
        n["excitations"],
    )
    for name, (x, y) in ports.items():
        b = n["ports"][name]
        sheet = objs[b["sheet"]]
        check(
            name + " sheet assignment",
            b["sheet"] == name + "_sheet" and sheet["object_type"] == "Sheet",
            b["sheet"],
        )
        shap = section(sheet, 0, x)
        w = p["w50_mm"]
        measure(name + " port bounds mm", sheet["bounds"], [x, y - w / 2, -h - t, x, y + w / 2, t])
        measure(name + " signal face overlap mm2", shap.intersection(section(cu, 0, x)).area, w * t)
        measure(name + " ground face overlap mm2", shap.intersection(section(ground, 0, x)).area, w * t)
        check(name + " active integration line", b["use_line"] is True, b["use_line"])
        measure(name + " integration line mm", b["line_mm"], [[x, y, -h], [x, y, 0]])
        for ref in ["impedance", "renorm_impedance"]:
            measure(name + " " + ref, number(b[ref], "ohm"), 50)
    r = next(b for b in app.boundaries if b.name == "Riso")
    props = r.props
    n["rlc_properties"] = dict(props)
    ids = props.get("Objects", [])
    sheet = objs["Riso_sheet"]
    check(
        "Riso sheet assignment",
        r.type == "Lumped RLC" and (sheet["id"] in ids or "Riso_sheet" in ids),
        [r.type, ids],
    )
    check(
        "100 ohm serial resistor only",
        str(props.get("RLC Type", "")).lower() == "serial"
        and props.get("UseResist")
        and not props.get("UseInduct")
        and not props.get("UseCap")
        and near(number(props["Resistance"], "ohm"), 100),
        dict(props),
    )
    native_sheet = section(sheet, 2, t)
    end = p["arm_end_x_mm"]
    top = p["ysep_mm"] - p["w50_mm"] / 2 + LANDING
    measure("Riso top sheet bounds", sheet["bounds"], [end, -top, t, end + 1, top, t])
    contact = native_sheet.intersection(copper_top)
    for lo, hi, label in [(0, BOARD_HALF_Y, "upper"), (-BOARD_HALF_Y, 0, "lower")]:
        measure(
            "Riso " + label + " positive copper face overlap mm2",
            contact.intersection(box(0, lo, OUTPUT_X, hi)).area,
            LANDING,
        )
    check(
        "two separated resistor contact lands",
        contact.geom_type == "MultiPolygon" and len(contact.geoms) == 2,
        contact.geom_type,
    )
    line_data = props.get("CurrentLine", {})
    if "GeometryPosition" in line_data:
        line = [[float(v[k + "Position"]) for k in "XYZ"] for v in line_data["GeometryPosition"]]
    else:
        line = [[number(v, "mm") for v in line_data[k]] for k in ["Start", "End"]]
    measure("Riso current path from lower to upper output", line, [[end + 0.5, -top, t], [end + 0.5, top, t]])
    return {"passed": all(c["passed"] for c in checks), "checks": checks}, n


def _name(run_id):
    if not isinstance(run_id, str) or not builder.SAFE_NAME.fullmatch(run_id) or Path(run_id).is_reserved():
        raise ValueError("Expected an ASCII run identifier")
    return run_id


def _read(path):
    return json.loads(Path(path).read_bytes())


def _require_audit(report, work, name):
    hf.write_json(work / name, report)
    if not report["passed"]:
        raise ValueError(
            "Wilkinson native preconditions failed: " + str([c for c in report["checks"] if not c["passed"]])
        )


def _reopen(work, ir, run_id):
    from ansys.aedt.core import Hfss
    from tools.hfss.hfss_evidence import read_snp

    # Copy the solved project and its database to a short independent path. Reopen without solving.
    with TemporaryDirectory(prefix="wkr_", dir=WORK, ignore_cleanup_errors=True) as directory:
        tmp = Path(directory)
        model = tmp / "divider.aedt"
        copyfile(work / model.name, model)
        copytree(work / "divider.aedtresults", tmp / "divider.aedtresults")
        if tree_digest(work / "divider.aedtresults") != tree_digest(
            tmp / "divider.aedtresults"
        ) or hf.sha256_file(work / model.name) != hf.sha256_file(model):
            raise ValueError("Copy for native Wilkinson audit differs from solved source")
        app = Hfss(
            project=str(model),
            version=hf.AEDT_VERSION,
            non_graphical=True,
            new_desktop=True,
            close_on_exit=True,
        )
        try:
            if Path(app.project_file).resolve() != model.resolve() or app.design_name != "Wilkinson":
                raise RuntimeError("Unexpected project in native Wilkinson audit")
            audit, native = _audit(app, ir, run_id)
            hf.write_json(work / "native_geometry.json", native)
            _require_audit(audit, work, "reopened_audit.json")
            sweep_checks = {}
            for sweep, filename in [("Sweep1", "divider.s3p"), ("Acceptance", "divider_acceptance.s3p")]:
                freq, matrices, names = read_snp(work / filename, 3)
                freq_hz = np.asarray(freq) * 1e9
                matrices = np.asarray(matrices)
                if names != {i: f"P{i}" for i in range(1, 4)}:
                    raise ValueError("Incorrect native export port map")
                expressions = [f"S(P{i+1},P{j+1})" for i in range(3) for j in range(3)]
                sol = app.post.get_solution_data(
                    expressions=expressions, setup_sweep_name="Setup1 : " + sweep, primary_sweep_variable="Freq"
                )
                if not sol or set(sol.expressions) != set(expressions):
                    raise ValueError("Missing native modal traces")
                scale = {"GHz": 1e9, "MHz": 1e6, "kHz": 1e3, "Hz": 1}[sol.units_sweeps["Freq"]]
                errors = {}
                for k, expr in enumerate(expressions):
                    f, re = sol.get_expression_data(expr, "real")
                    f2, im = sol.get_expression_data(expr, "imag")
                    if (
                        not np.array_equal(f, f2)
                        or len(f) != len(freq_hz)
                        or not np.allclose(np.asarray(f) * scale, freq_hz, atol=1.0, rtol=0)
                    ):
                        raise ValueError("Native and exported frequency grids differ")
                    errors[expr] = float(
                        np.max(abs(np.asarray(re) + 1j * np.asarray(im) - matrices[:, k // 3, k % 3]))
                    )
                if not all(value <= 1e-7 for value in errors.values()):
                    raise ValueError("Native S3P comparison failed: " + str(errors))
                sweep_checks[sweep] = {"points": len(freq_hz), "maximum_complex_error_per_channel": errors}
            return {
                "status": "VERIFIED",
                "method": "independent native AEDT reopen, no re-solve; nine complex modal terms per sweep",
                "geometry_checks": len(audit["checks"]),
                "sweep_checks": sweep_checks,
            }
        finally:
            app.release_desktop(close_projects=True, close_desktop=True)


def inspect_run(run_id, *, detailed=False):
    from .device_metrics import evaluate_wilkinson

    root = ARCHIVE / _name(run_id)
    manifest = _read(root / "publication_manifest.json")
    ev = _read(root / "evidence.json")
    if ev["run_id"] != run_id or not manifest["native_results_present"]:
        raise ValueError("Unregistered Wilkinson evidence")
    for name, hsh in manifest["files"].items():
        if Path(name).name != name or hf.sha256_file(root / name) != hsh:
            raise ValueError("Wilkinson artifact fingerprint mismatch: " + name)
    model, wide, discrete = [root / name for name in ("divider.aedt", "divider.s3p", "divider_acceptance.s3p")]
    hashes = {
        key: manifest["files"][path.name]
        for key, path in zip(("model", "touchstone", "acceptance"), (model, wide, discrete))
    }
    if (
        ev["model_sha256"] != hashes["model"]
        or ev["touchstone_sha256"] != hashes["touchstone"]
        or ev["acceptance_touchstone_sha256"] != hashes["acceptance"]
    ):
        raise ValueError("Published pair differs from registered Wilkinson run")
    if list(tree_digest(root / "divider.aedtresults")) != ev["native_tree"]:
        raise ValueError("Wilkinson native results changed")
    result = evaluate_wilkinson(model, wide, discrete, expected_sha256=hashes)
    if result["task_card_sha256"] != hf.sha256_file(root / "task_card.json"):
        raise ValueError("The frozen Wilkinson task card differs from the evaluation protocol")
    native = _read(root / "native_verification.json")
    audit = _read(root / "reopened_audit.json")
    if ev["native_verification"] != native or native["status"] != "VERIFIED" or not audit["passed"]:
        raise ValueError("Incomplete native model verification")
    summary = {
        key: ev[key]
        for key in (
            "run_id",
            "status",
            "device",
            "topology",
            "model_path",
            "touchstone_path",
            "acceptance_path",
            "model_sha256",
            "touchstone_sha256",
            "acceptance_touchstone_sha256",
        )
    }
    summary.update(
        passed=result["passed"],
        performance_status=result["status"],
        metrics=result["task_result"]["metrics"],
        band_ghz=result["band_ghz"],
        samples=result["samples"],
        artifacts=result["artifacts"],
        geometry_ir=_read(root / "geometry_ir.json"),
        model_audit={
            "passed": True,
            "checks": native["geometry_checks"],
            "path": str(root / "reopened_audit.json"),
        },
        native_verification_path=str(root / "native_verification.json"),
    )
    if detailed:
        summary.update(evaluation=result, evidence=ev)
    return summary


def build_and_solve(ir, run_id):
    validate_ir(ir)
    run_id = _name(run_id)
    archive = ARCHIVE / run_id
    work = (WORK / run_id).resolve()
    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError("HFSS needs a short ASCII working path")
    if (archive / "evidence.json").exists():
        if _read(archive / "geometry_ir.json") != ir:
            raise FileExistsError("Run ID already belongs to a different geometry")
        return inspect_run(run_id)
    # A stopped postprocessor can resume a fully saved solve without spending a second HFSS solve.
    if (
        not archive.exists()
        and (work / "run_summary.json").is_file()
        and _read(work / "run_summary.json").get("acceptance_solved") is True
    ):
        return _verify_and_publish(ir, run_id, work, archive)
    if archive.exists() or work.exists():
        raise FileExistsError("Unfinished/existing Wilkinson run: " + run_id)
    work.mkdir(parents=True, exist_ok=False)
    (work / "builder_source.py").write_bytes(SOURCE_BYTES)
    hf.write_json(work / "geometry_ir.json", ir)
    hf.write_json(work / "dimensioning.json", dimensioning())
    copyfile(TASK, work / "task_card.json")
    app = hf.launch_hfss("Wilkinson")
    try:
        _build(app, ir)
        preflight, _ = _audit(app, ir, run_id)
        _require_audit(preflight, work, "preflight.json")
        if not app.validate_simple(log_file=str(work / "validation.log")):
            raise RuntimeError("Native AEDT model validation failed")
        summary = hf.solve_and_export(app, work, "divider.s3p", ir, "divider", hpc_cores=4, hpc_tasks=1)
        if not all(summary[k] for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError("Incomplete native setup/sweep")
        summary["acceptance_solved"] = bool(
            app.analyze_setup("Acceptance", blocking=True, cores=4, tasks=1, use_auto_settings=False)
        )
        if not summary["acceptance_solved"]:
            raise RuntimeError("Discrete acceptance sweep failed")
        hf.export_solved_touchstone(app, work / "divider_acceptance.s3p", "Acceptance")
        app.save_project(str(work / "divider.aedt"))
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    if any(len(str(p)) >= 260 for p in work.rglob("*")):
        raise ValueError("HFSS result path exceeds Windows path threshold")
    hashes = {
        key: hf.sha256_file(work / name)
        for key, name in (
            ("project_sha256", "divider.aedt"),
            ("touchstone_sha256", "divider.s3p"),
            ("acceptance_touchstone_sha256", "divider_acceptance.s3p"),
        )
    }
    summary.update(hashes, builder_sha256=SOURCE_HASH)
    hf.write_json(work / "run_summary.json", summary)
    return _verify_and_publish(ir, run_id, work, archive)


def _verify_and_publish(ir, run_id, work, archive):
    import os
    from ansys.aedt.core import __version__ as pyaedt_version

    summary = _read(work / "run_summary.json")
    if (
        _read(work / "geometry_ir.json") != ir
        or summary.get("design_payload") != ir
        or not all(
            summary.get(key) is True
            for key in ("solved", "sweep_solved", "acceptance_solved", "setup_solved_flag")
        )
    ):
        raise ValueError("Saved solve does not match the requested Wilkinson geometry")
    hashes = {
        key: hf.sha256_file(work / name)
        for key, name in (
            ("project_sha256", "divider.aedt"),
            ("touchstone_sha256", "divider.s3p"),
            ("acceptance_touchstone_sha256", "divider_acceptance.s3p"),
        )
    }
    if any(summary.get(key) != val for key, val in hashes.items()):
        raise ValueError("Source hashes no longer match the completed HFSS solve")
    source_path = work / "builder_source.py"
    if not source_path.is_file() or summary.get("builder_sha256") != hf.sha256_file(source_path):
        raise ValueError("Cannot certify the Python builder version for this solve")
    (work / "verification_source.py").write_bytes(SOURCE_BYTES)
    convergence = builder._convergence(work / "convergence.prop")
    native = _reopen(work, ir, run_id)
    hf.write_json(work / "native_verification.json", native)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    # Marker is published only after native copy, hashes and the evaluator all succeed.
    with TemporaryDirectory(prefix=".wk_", dir=ARCHIVE, ignore_cleanup_errors=True) as tmp:
        staging = Path(tmp) / "archive"
        hf.publish_artifacts(
            work,
            staging,
            "divider",
            "divider.s3p",
            [
                "divider_acceptance.s3p",
                "preflight.json",
                "geometry_ir.json",
                "task_card.json",
                "dimensioning.json",
                "native_geometry.json",
                "reopened_audit.json",
                "native_verification.json",
                "validation.log",
                "builder_source.py",
                "verification_source.py",
            ],
        )
        from .device_metrics import evaluate_wilkinson

        mapped = {
            "model": hashes["project_sha256"],
            "touchstone": hashes["touchstone_sha256"],
            "acceptance": hashes["acceptance_touchstone_sha256"],
        }
        evaluate_wilkinson(
            staging / "divider.aedt",
            staging / "divider.s3p",
            staging / "divider_acceptance.s3p",
            expected_sha256=mapped,
        )
        ev = dict(
            status="SOLVED",
            run_id=run_id,
            device="wilkinson",
            topology=TOPOLOGY,
            model_path=str(archive / "divider.aedt"),
            touchstone_path=str(archive / "divider.s3p"),
            acceptance_path=str(archive / "divider_acceptance.s3p"),
            work_dir=str(work),
            model_sha256=mapped["model"],
            touchstone_sha256=mapped["touchstone"],
            acceptance_touchstone_sha256=mapped["acceptance"],
            native_tree=list(tree_digest(staging / "divider.aedtresults")),
            native_verification=native,
            convergence=convergence,
            solver="HFSS 2026.1 DrivenModal",
            pyaedt_version=pyaedt_version,
            source="independently_built_and_solved",
            limitations="ideal lumped 100 ohm isolation resistor, planar 50 ohm reference planes; no packaged resistor, SMA or measurement",
            builder_sha256=summary["builder_sha256"],
            verification_source_sha256=SOURCE_HASH,
            reference_layout="tools/agent/design.py",
            reference_layout_sha256=hf.sha256_file(layout_model.__file__),
            hfss_common_sha256=hf.sha256_file(hf.__file__),
        )
        hf.write_json(staging / "evidence.json", ev)
        os.rename(staging, archive)
    return inspect_run(run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ir", type=Path, help="Geometry IR; otherwise use the quarter-wave design seed")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    result = (
        inspect_run(args.run_id)
        if args.inspect
        else build_and_solve(_read(args.ir) if args.ir else dimensioned_ir(), args.run_id)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
