"""Build and verify a four-port, 180-degree rat-race hybrid in HFSS."""

from __future__ import annotations

import argparse
import json
import math
import os
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import builder, model_audit
from .device_metrics import read_hfss_touchstone
from .verify_hfss_report import reopen_solved_copy, tree_digest
from tools.hfss import hfss_common as hf
from tools.hfss.hfss_evidence import (
    require_convergence, require_hfss_variation, require_linear_grid, require_passive_reciprocal,
)

TOPOLOGY = "single_section_microstrip_rat_race"
# Fabrication envelope (mm). Lower bound keeps a usable bore; upper bound keeps the
# ring inside a practical coupon. Both are physical, not tuned to one frequency.
RADIUS_MIN_MM = 3.0
RADIUS_MAX_MM = 40.0
# ring_width <= 2.5 with radius >= 3.0 keeps the bore at >= 1.75 mm, so no separate
# bore guard is needed here.
RING_WIDTH_MAX_MM = 2.5
ARCHIVE = builder.ARCHIVE / "rat_race"
REOPEN_SCOPE = "independent_aedt_reopen"
VARIABLES = {
    "radius_mm": "x_RR_l_Radius",
    "ring_width_mm": "y_RR_w_Ring",
    "feed_width_mm": "y_RR_w_Feed",
    "feed_length_mm": "x_RR_l_Feed",
}
ANGLES = {"P1": 0, "P2": 60, "P3": 120, "P4": 180}
PROTOCOL = {
    "id": "rf_agent_rat_race_3p5_v1",
    "source": "project-defined engineering acceptance",
    "band_ghz": [3.325, 3.675],
    "center_ghz": 3.5,
    "points": 71,
    "sweep": "Interpolating",
    "reference_ohm": 50,
    "port_angles_deg": ANGLES,
    "port_roles": {"P1": "difference", "P2": "output", "P3": "sum", "P4": "output"},
    "output_phase_definition": "arg(S2i * conj(S4i)), P1 target 180 deg, P3 target 0 deg",
    "reference_planes": "Four identical radial feeds, measured from the ring centerline to a tangent board edge. No reference-plane shift.",
    "limits": {
        "reflection_db": -10.0,
        "isolation_db": -15.0,
        "split_error_db": 1.0,
        "imbalance_db": 1.0,
        "phase_error_deg": 10.0,
    },
    "aggregation": "Worst over all specified channels and all exported band samples; all limits are mandatory.",
}


def baseline_ir():
    from .device_families import size_device

    return size_device("rat_race")["geometry_ir"]


def validate_ir(ir):
    if (
        not isinstance(ir, dict)
        or ir.keys() != {"design_id", "revision", "topology", "units", "parameters"}
        or ir["units"] != "mm"
        or ir["topology"] != TOPOLOGY
    ):
        raise ValueError("Invalid four-port ring Geometry IR")
    if (
        not isinstance(ir["design_id"], str)
        or not builder.SAFE_NAME.fullmatch(ir["design_id"])
        or type(ir["revision"]) is not int
        or ir["revision"] < 1
    ):
        raise ValueError("Invalid design identity or revision")
    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != VARIABLES.keys():
        raise ValueError("Expected four ring dimensions in mm")
    # Radius bounds are physical, not arbitrary: the ring must keep a positive bore
    # (r - w/2 > 0 with margin) and must stay inside the fabrication envelope. The old
    # [8, 18] window silently rejected every ring above ~4.8 GHz (e.g. 7.5 mm at 5.8 GHz).
    bounds = {
        "radius_mm": (RADIUS_MIN_MM, RADIUS_MAX_MM),
        "ring_width_mm": (0.4, RING_WIDTH_MAX_MM),
        "feed_width_mm": (0.8, 3.0),
        "feed_length_mm": (2.0, 12.0),
    }
    for key, (lo, hi) in bounds.items():
        v = p[key]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not lo <= v <= hi
            or Decimal(str(v)) % Decimal(".1")
        ):
            raise ValueError(f"{key} must be on the 0.1 mm grid in [{lo}, {hi}]")
    if p["radius_mm"] ** 2 + (p["feed_width_mm"] / 2) ** 2 >= (p["radius_mm"] + p["ring_width_mm"] / 2) ** 2:
        raise ValueError("Feed corners miss the ring at the junction centerline")


def _read(path):
    return json.loads(Path(path).read_bytes())


def _name(run_id):
    if not isinstance(run_id, str) or not builder.SAFE_NAME.fullmatch(run_id):
        raise ValueError("Expected a short ASCII run identifier")
    reserved = getattr(os.path, "isreserved", None)
    if (reserved(run_id) if reserved is not None else Path(run_id).is_reserved()):
        raise ValueError("Expected a short ASCII run identifier")
    return run_id


def _basis(angle):
    a = math.radians(angle)
    return round(math.cos(a), 14), round(math.sin(a), 14)


def _hexagon(model, z, height, name, material, apothem):
    # Put a planar side normal to each of 0,60,...,300 degrees.
    vertices = []
    for angle in range(30, 360, 60):
        x, y = _basis(angle)
        vertices.append(
            [f"({apothem})*({x/math.cos(math.pi/6):.14g})", f"({apothem})*({y/math.cos(math.pi/6):.14g})", z]
        )
    sheet = model.create_polyline(
        vertices, cover_surface=True, close_surface=True, name=name, material=material
    )
    if not sheet or not model.sweep_along_vector(name, [0, 0, height]):
        raise RuntimeError("Unable to extrude " + name)
    return model[name]


def _build(app, ir):
    p = ir["parameters"]
    for key, var in VARIABLES.items():
        app[var] = f"{p[key]:.1f}mm"
    r, w, fw, length = VARIABLES.values()
    d = f"{r}+{length}"
    m = app.modeler
    h, t = hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["copper_thickness_mm"]
    hf.ensure_substrate(app)
    _hexagon(m, -h, h, "Substrate", hf.SUBSTRATE["name"], d)
    ground = _hexagon(m, -h - t, t, "Ground", "copper", d)
    ground.solve_inside = False
    for name, radius in [("SignalCopper", f"{r}+{w}/2"), ("Bore", f"{r}-{w}/2")]:
        if not m.create_cylinder("Z", [0, 0, 0], radius, t, name=name, material="copper"):
            raise RuntimeError("Unable to create ring " + name)
    if not m.subtract("SignalCopper", "Bore", keep_originals=False):
        raise RuntimeError("Unable to cut ring bore")
    feeds = []
    for name, angle in ANGLES.items():
        lead = m.create_box([r, f"-{fw}/2", 0], [length, fw, t], name="Feed" + name, material="copper")
        if not lead or (angle and not m.rotate(lead.name, "Z", angle)):
            raise RuntimeError("Unable to create radial feed " + name)
        feeds.append(lead.name)
    if not m.unite(["SignalCopper", *feeds]):
        raise RuntimeError("Unable to unite annulus with radial feeds")
    m["SignalCopper"].solve_inside = False
    for name, angle in ANGLES.items():
        sheet = m.create_rectangle("YZ", [d, f"-{fw}/2", -h - t], [fw, h + 2 * t], name=name + "_sheet")
        if not sheet or (angle and not m.rotate(sheet.name, "Z", angle)):
            raise RuntimeError("Unable to create radial port " + name)
        # PyAEDT appends the length unit to each coordinate. Rebind on every build.
        u, v = _basis(angle)
        x, y = u * (p["radius_mm"] + p["feed_length_mm"]), v * (p["radius_mm"] + p["feed_length_mm"])
        if not app.lumped_port(
            sheet.name, integration_line=[[x, y, -h], [x, y, 0]], impedance=50, name=name, renormalize=True
        ):
            raise RuntimeError("HFSS could not create " + name)
    hf.create_airbox(app, (-68, -68, -32, 68, 68, 32), None)
    hf.configure_setup(
        app,
        start_ghz=PROTOCOL["band_ghz"][0],
        stop_ghz=PROTOCOL["band_ghz"][1],
        points=PROTOCOL["points"],
        max_passes=20,
    )


def _plane(obj, angle, distance):
    """Project native planar face vertices into local tangential and vertical axes."""
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union

    u, v = _basis(angle)
    shapes = []
    for face in obj["faces"]:
        points = face["points"]
        if len(points) < 3 or any(abs(x * u + y * v - distance) > 1e-5 for x, y, z in points):
            continue
        shape = MultiPoint([(-v * x + u * y, z) for x, y, z in points]).convex_hull
        if abs(shape.area - face["area"]) > 1e-5:
            raise ValueError("Unexpected nonconvex terminal face")
        shapes.append(shape)
    return unary_union(shapes)


def _audit(app, ir, run_id):
    from shapely.geometry import box

    n = model_audit._extract(app, run_id, variables=VARIABLES)
    checks = {}

    def check(name, condition, observed):
        checks[name] = {"passed": bool(condition), "observed": observed}

    def measure(name, observed, target):
        check(name, model_audit._near(observed, target, 2e-5), {"observed": observed, "target": target})

    p = ir["parameters"]
    r, w, fw, length = (p[k] for k in VARIABLES)
    h, t = hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["copper_thickness_mm"]
    d = r + length
    objects = n["objects"]
    check(
        "objects",
        set(objects) == {"SignalCopper", "Ground", "Substrate", "AirBox", *(k + "_sheet" for k in ANGLES)},
        sorted(objects),
    )
    for key, val in p.items():
        measure(key, n["variables_mm"][key], val)
    for obj, material, inside in [
        ("Ground", "copper", False),
        ("SignalCopper", "copper", False),
        ("Substrate", "ro4350b", True),
        ("AirBox", "vacuum", True),
    ]:
        native = objects[obj]
        check(
            obj + " material",
            native["object_type"] == "Solid"
            and native["material"].lower() == material
            and native["solve_inside"] == inside,
            [native["object_type"], native["material"], native["solve_inside"]],
        )
    measure("dielectric constant", n["material"]["permittivity"], hf.SUBSTRATE["permittivity"])
    measure("loss tangent", n["material"]["loss_tangent"], hf.SUBSTRATE["loss_tangent"])
    measure("Cu conductivity", n["material"]["copper_conductivity_s_per_m"], 5.8e7)
    copper, ground, board, air = (objects[key] for key in ("SignalCopper", "Ground", "Substrate", "AirBox"))
    area_board = 2 * math.sqrt(3) * d * d
    measure("hexagonal substrate volume", board["volume_mm3"], area_board * h)
    measure("hexagonal ground volume", ground["volume_mm3"], area_board * t)
    ro, half = r + w / 2, fw / 2
    integral = half * math.sqrt(ro**2 - half**2) + ro**2 * math.asin(half / ro)
    area_ring = 2 * math.pi * r * w + 4 * (fw * d - integral)
    measure(
        "complete circular ring including four radial junctions volume", copper["volume_mm3"], area_ring * t
    )
    measure("copper elevations", [copper["bounds"][2], copper["bounds"][5]], [0, t])
    measure("ground elevations", [ground["bounds"][2], ground["bounds"][5]], [-h - t, -h])
    measure("substrate elevations", [board["bounds"][2], board["bounds"][5]], [-h, 0])
    outer_faces = {f["id"] for i, x in enumerate(air["bounds"]) for f in model_audit._at(air, i % 3, x)}
    boundary_types = {name: boundary["type"] for name, boundary in n["boundaries"].items()}
    expected_boundaries = {"Radiation": "Radiation", **dict.fromkeys(ANGLES, "Lumped Port")}
    check("native boundary inventory", boundary_types == expected_boundaries, boundary_types)
    rad = n["boundaries"].get("Radiation", {})
    measure("air box bounds", air["bounds"], [-68, -68, -32, 68, 68, 32])
    check(
        "six external radiation faces",
        len(outer_faces) == 6 and rad.get("type") == "Radiation" and set(rad.get("faces", [])) == outer_faces,
        rad,
    )
    check("native modal excitation set", set(n["excitations"]) == {s + ":1" for s in ANGLES}, n["excitations"])
    for name, angle in ANGLES.items():
        b = n["ports"][name]
        sheet = objects[name + "_sheet"]
        u, v = _basis(angle)
        check(
            name + " assignment", sheet["object_type"] == "Sheet" and b["sheet"] == name + "_sheet", b["sheet"]
        )
        face = _plane(sheet, angle, d)
        measure(
            name + " local aperture XOR area", face.symmetric_difference(box(-half, -h - t, half, t)).area, 0
        )
        for role, obj, z1, z2 in [("signal", copper, 0, t), ("ground", ground, -h - t, -h)]:
            hit = face.intersection(_plane(obj, angle, d))
            measure(name + " " + role + " contact area mm2", hit.area, fw * t)
            measure(
                name + " " + role + " contact XOR area",
                hit.symmetric_difference(box(-half, z1, half, z2)).area,
                0,
            )
        measure(
            name + " line from reference ground to signal",
            b["line_mm"],
            [[u * d, v * d, -h], [u * d, v * d, 0]],
        )
        check(name + " active integration line", b["use_line"] is True, b["use_line"])
        for key in ("impedance", "renorm_impedance"):
            measure(name + " " + key, model_audit._number(b[key], "ohm"), 50)
    s, sweep = n["setup"], n["sweep"]
    check(
        "modal and adaptive settings",
        n["design"] == "RatRace"
        and n["units"] == "mm"
        and n["solution"] == "Modal"
        and s["Frequency"] == "3.5GHz"
        and s["MaxDeltaS"] <= 0.02
        and s["MinimumConvergedPasses"] >= 2,
        s,
    )
    check(
        "frequency grid",
        set(n["sweeps"]) == {"Sweep1"}
        and sweep.get("Enabled") is True
        and sweep["Type"] == PROTOCOL["sweep"]
        and sweep["RangeCount"] == PROTOCOL["points"]
        and [model_audit._number(sweep[k], "GHz") for k in ("RangeStart", "RangeEnd")] == PROTOCOL["band_ghz"],
        sweep,
    )
    return {"passed": all(v["passed"] for v in checks.values()), "checks": checks}


def _metrics(freq, matrix):
    """Evaluate only already validated sweeps; this helper has no HFSS evidence semantics."""
    output = {}

    def worst(name, traces, limit):
        channels = list(traces)
        values = np.asarray(list(traces.values()))
        i, j = np.unravel_index(np.argmax(values), values.shape)
        observed = float(values[i, j])
        output[name] = {
            "value": observed,
            "limit": limit,
            "frequency_ghz": float(freq[j]),
            "channel": channels[i],
            "passed": observed <= limit,
        }

    db = 20 * np.log10(np.maximum(abs(matrix), np.finfo(float).tiny))
    limits = PROTOCOL["limits"]
    worst("reflection_db", {f"S{i+1}{i+1}": db[:, i, i] for i in range(4)}, limits["reflection_db"])
    worst(
        "isolation_db",
        {f"S{i+1}{j+1}": db[:, i, j] for i, j in [(2, 0), (0, 2), (1, 3), (3, 1)]},
        limits["isolation_db"],
    )
    for excite, target, mode in [(0, 180, "difference"), (2, 0, "sum")]:
        arms = {f"S{k+1}{excite+1}": db[:, k, excite] for k in (1, 3)}
        worst(
            mode + "_split_error_db",
            {key: abs(value + 10 * math.log10(2)) for key, value in arms.items()},
            limits["split_error_db"],
        )
        pair = f"S2{excite+1}/S4{excite+1}"
        worst(mode + "_imbalance_db", {pair: abs(db[:, 1, excite] - db[:, 3, excite])}, limits["imbalance_db"])
        ph = np.angle(matrix[:, 1, excite] * np.conj(matrix[:, 3, excite]), deg=True)
        worst(
            mode + "_phase_error_deg", {pair: abs((ph - target + 180) % 360 - 180)}, limits["phase_error_deg"]
        )
    return output


def evaluate(model, s4p, *, expected_sha256):
    """Verify a native paired source and report worst-case phase, split, isolation and match."""
    model, s4p = Path(model).resolve(), Path(s4p).resolve()
    root = model.parent
    if (
        model.name != "rat_race.aedt"
        or s4p != root / "rat_race.s4p"
        or set(expected_sha256) != {"model", "touchstone"}
    ):
        raise ValueError("Expected the registered rat_race.aedt and rat_race.s4p pair")
    if _read(root / "protocol.json") != PROTOCOL or _read(root / "preflight.json").get("passed") is not True:
        raise ValueError("Missing accepted native ring geometry or frozen protocol")
    summary = _read(root / "run_summary.json")
    if not all(summary.get(k) is True for k in ("solved", "setup_solved_flag", "sweep_solved")):
        raise ValueError("The native setup and sweep must finish")
    ir = _read(root / "geometry_ir.json")
    validate_ir(ir)
    if summary.get("design_payload") != ir:
        raise ValueError("Ring geometry differs from the solved design variation")
    if (
        hf.sha256_file(model) != expected_sha256["model"]
        or summary["project_sha256"] != expected_sha256["model"]
        or summary["touchstone_sha256"] != expected_sha256["touchstone"]
    ):
        raise ValueError("Native ring solve registration mismatch")
    results = model.with_suffix(".aedtresults")
    if not results.is_dir() or not any(p.is_file() for p in Path(hf.long_path(results)).rglob("*")):
        raise ValueError("Missing native HFSS results")
    verification = _read(root / "native_report.json")
    errors = verification["max_complex_error_per_channel"]
    required = {f"S(P{i},P{j})" for i in range(1, 5) for j in range(1, 5)}
    if (
        verification["passed"] is not True
        or verification["setup"] != "Setup1 : Sweep1"
        or verification["points"] != PROTOCOL["points"]
        or set(errors) != required
        or any(not math.isfinite(v) or not 0 <= v <= 1e-7 for v in errors.values())
    ):
        raise ValueError("Invalid comparison of the native 16-channel report against the exported S4P")
    if "scope" in verification:
        reopened = root / "reopened_audit.json"
        if (
            verification["scope"] != REOPEN_SCOPE
            or verification.get("source_sha256") != expected_sha256
            or verification.get("reopened_audit_sha256") != hf.sha256_file(reopened)
        ):
            raise ValueError("Independent ring verification differs from the published evidence")
        geometry_audit = _read(reopened)
        checks = geometry_audit.get("checks", {})
        if (
            geometry_audit.get("passed") is not True
            or not checks
            or len(checks) != verification.get("geometry_checks")
            or any(row.get("passed") is not True for row in checks.values())
        ):
            raise ValueError("Independent ring geometry verification is incomplete")
    convergence_path = root / "convergence.prop"
    expected_dimensions = {native: ir["parameters"][key] for key, native in VARIABLES.items()}
    require_hfss_variation(convergence_path, expected_dimensions)
    require_hfss_variation(s4p, expected_dimensions)
    conv = require_convergence(convergence_path, require_current=True)
    ds = read_hfss_touchstone(s4p, expected_ports=4, expected_sha256=expected_sha256["touchstone"])
    lo, hi = PROTOCOL["band_ghz"]
    freq, mat = np.asarray(ds.frequencies()), np.array([point.s for point in ds.points])
    require_linear_grid(freq, lo, hi, PROTOCOL["points"])
    max_sigma, max_recip = require_passive_reciprocal(mat)
    metrics = _metrics(freq, mat)
    return {
        "passed": all(m["passed"] for m in metrics.values()),
        "metrics": metrics,
        "data_source": "fullwave_simulation",
        "band_ghz": [lo, hi],
        "samples": len(freq),
        "sweep": PROTOCOL["sweep"],
        "port_roles": PROTOCOL["port_roles"],
        "max_singular_value": max_sigma,
        "max_reciprocity_error": max_recip,
        "convergence": conv,
        "protocol_id": PROTOCOL["id"],
        "model_path": str(model),
        "touchstone_path": str(s4p),
        "sha256": expected_sha256,
    }


def _compare_native(app, s4p, digest):
    ds = read_hfss_touchstone(s4p, expected_ports=4, expected_sha256=digest)
    fc, mc = np.array(ds.frequencies()), np.array([p.s for p in ds.points])
    expressions = [f"S(P{i+1},P{j+1})" for i in range(4) for j in range(4)]
    sol = app.post.get_solution_data(
        expressions=expressions, setup_sweep_name="Setup1 : Sweep1", primary_sweep_variable="Freq"
    )
    if not sol or set(sol.expressions) != set(expressions):
        raise ValueError("Native HFSS solved report does not contain all 16 channels")
    scale = {"GHz": 1, "MHz": 1e-3, "Hz": 1e-9}[sol.units_sweeps["Freq"]]
    errors = {}
    for k, expr in enumerate(expressions):
        f, re = sol.get_expression_data(expr, "real")
        fi, im = sol.get_expression_data(expr, "imag")
        if (
            len(f) != len(fc)
            or not np.array_equal(f, fi)
            or not np.allclose(np.array(f) * scale, fc, rtol=0, atol=1e-8)
        ):
            raise ValueError("HFSS report and S4P use different frequency grids")
        errors[expr] = float(np.max(abs(np.array(re) + 1j * np.array(im) - mc[:, k // 4, k % 4])))
    if any(not math.isfinite(v) or v > 1e-7 for v in errors.values()):
        raise ValueError("HFSS complex modal traces differ from S4P")
    return {
        "passed": True,
        "setup": "Setup1 : Sweep1",
        "points": len(fc),
        "max_complex_error_per_channel": errors,
    }


def _verify_reopened(work, ir, run_id, hashes):
    with reopen_solved_copy(work / "rat_race.aedt", "RatRace", builder.WORK,
                            model_sha256=hashes["model"]) as app:
        audit = _audit(app, ir, run_id)
        audit_file = work / "reopened_audit.json"
        hf.write_json(audit_file, audit)
        if not audit["passed"]:
            failed = [name for name, row in audit["checks"].items() if not row["passed"]]
            raise ValueError("Reopened ring geometry failed: " + ", ".join(failed))
        checked = _compare_native(app, work / "rat_race.s4p", hashes["touchstone"])
    return {**checked, "scope": REOPEN_SCOPE, "source_sha256": hashes,
            "geometry_checks": len(audit["checks"]), "reopened_audit_sha256": hf.sha256_file(audit_file)}


def inspect_run(run_id):
    root = ARCHIVE / _name(run_id)
    info = _read(root / "evidence.json")
    manifest = _read(root / "publication_manifest.json")["files"]
    required = {
        "rat_race.aedt",
        "rat_race.s4p",
        "protocol.json",
        "preflight.json",
        "geometry_ir.json",
        "run_summary.json",
        "convergence.prop",
        "native_report.json",
    }
    if not required <= manifest.keys() or info["protocol_sha256"] != manifest["protocol.json"]:
        raise ValueError("Ring archive is missing registered evidence")
    for name, digest in manifest.items():
        if Path(name).name != name or hf.sha256_file(root / name) != digest:
            raise ValueError("Rat-race artifact fingerprint mismatch: " + name)
    ir = _read(root / "geometry_ir.json")
    validate_ir(ir)
    native = _read(root / "native_report.json")
    scope = native.get("scope", "solver_session")
    if (
        info["run_id"] != run_id
        or list(tree_digest(root / "rat_race.aedtresults")) != info["native_tree"]
        or native["passed"] is not True
        or scope != info.get("native_verification_scope", "solver_session")
        or (scope == REOPEN_SCOPE and "reopened_audit.json" not in manifest)
    ):
        raise ValueError("Registered native solution or run identifier mismatch")
    result = evaluate(
        root / "rat_race.aedt",
        root / "rat_race.s4p",
        expected_sha256={"model": info["model_sha256"], "touchstone": info["touchstone_sha256"]},
    )
    return {
        **info,
        "passed": result["passed"],
        "model_path": result["model_path"],
        "touchstone_path": result["touchstone_path"],
        "metrics": result["metrics"],
        "evaluation": result,
        "geometry_ir": ir,
        "convergence": result["convergence"],
        "native_verification_scope": scope,
    }


def _score(report):
    """Prioritize the largest limit violation, then sum all normalized violations."""
    v = [max(0.0, (m["value"] - m["limit"]) / abs(m["limit"])) for m in report["metrics"].values()]
    return max(v), sum(v)


def _proposals(current):
    # Each trial is built from the last accepted geometry. Rejected trials only rule out an
    # identical retry; the proposal is a hypothesis until adjudicated by another HFSS solve.
    ir = current["geometry_ir"]
    p, f0 = ir["parameters"], PROTOCOL["center_ghz"]
    ds = read_hfss_touchstone(
        current["touchstone_path"], expected_ports=4, expected_sha256=current["touchstone_sha256"]
    )
    f = np.array(ds.frequencies())
    s = np.array([point.s for point in ds.points])
    # Joint isolation of both hybrid modes; reciprocal channels have already been checked.
    null = int(np.argmin(np.maximum(abs(s[:, 2, 0]), abs(s[:, 3, 1]))))
    fnull = float(f[null])
    edge = null in (0, len(f) - 1)
    r, w = p["radius_mm"], p["ring_width_mm"]
    analytic = baseline_ir()["parameters"]
    corrected = round(r * fnull / f0, 1)
    if edge and (analytic["radius_mm"] - r) * (fnull - f0) > 0:
        # The in-band edge only gives a direction. Use the stack-specific recomputed
        # centerline length as a candidate instead of estimating a null outside the data.
        corrected = analytic["radius_mm"]
    direction = 0.3 if fnull > f0 else -0.3
    observations = {
        "joint_isolation_min_frequency_ghz": fnull,
        "at_band_edge": edge,
        "definition": "argmin_f max(abs(S31),abs(S42)) at actual exported sample frequencies",
    }
    radius = [
        (
            "radius_mm",
            corrected,
            "retune ring electrical length using the measured isolation-minimum direction",
        ),
        ("radius_mm", round(r + direction, 1), "perturb ring circumference to test the inferred detuning sign"),
        ("radius_mm", round(r - direction, 1), "test the opposite ring detuning sign"),
    ]
    width = [
        ("ring_width_mm", analytic["ring_width_mm"], "restore the synthesized sqrt(2) Z0 ring impedance"),
        ("ring_width_mm", round(w + 0.1, 1), "test reduced ring characteristic impedance"),
        ("ring_width_mm", round(w - 0.1, 1), "test increased ring characteristic impedance"),
    ]
    radius_first = abs(fnull - f0) > 0.025
    for key, value, reason in (radius + width if radius_first else width + radius):
        if value == p[key]:
            continue
        trial = deepcopy(ir)
        trial["revision"] += 1
        trial["parameters"][key] = value
        yield trial, {
            "parameter": key,
            "old_mm": p[key],
            "new_mm": value,
            "reason": reason,
            "evidence": observations,
            "status": "CANDIDATE",
            "notice": "电路级预测，未经 HFSS 验证",
        }


def run_design(job_id, max_repairs, job_dir, geometry=None, baseline_run_id=None):
    """Size, solve and optionally retune one dimension per full-wave trial."""
    from .feedback_loop import newly_failed_metrics, save, solve_candidate

    _name(job_id)
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError("Expected a nonnegative integer repair budget")
    if geometry is not None and baseline_run_id is not None:
        raise ValueError("Choose a new geometry or a registered baseline_run_id")
    seed_id = _name(baseline_run_id) if baseline_run_id is not None else _name(job_id + "_seed")
    if max_repairs:
        _name(job_id + f"_r{max_repairs}")
    folder = Path(job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "rat_race_trajectory.json"
    trace = {
        "status": "running",
        "device": "rat_race",
        "initial_run": seed_id,
        "max_repairs": max_repairs,
        "repair_solves": 0,
        "reused_baseline": baseline_run_id is not None,
        "protocol_id": PROTOCOL["id"],
        "decisions": [],
        "skipped_proposals": [],
        "attempts": [],
    }
    if baseline_run_id is not None:
        current = inspect_run(seed_id)
        ir = current["geometry_ir"]
    else:
        ir = baseline_ir() if geometry is None else deepcopy(geometry)
        validate_ir(ir)
        current = solve_candidate(build_and_solve, ir, seed_id, trace, journal)

    def observation(report):
        return {
            "run_id": report["run_id"],
            "model": report["model_path"],
            "touchstone": report["touchstone_path"],
            "model_sha256": report["model_sha256"],
            "touchstone_sha256": report["touchstone_sha256"],
            "passed": report["passed"],
            "score": list(_score(report)),
            "metrics": report["metrics"],
        }

    trace["baseline_observation"] = observation(current)

    def persist():
        trace.update(
            run_id=current["run_id"],
            all_constraints_passed=current["passed"],
            model=current["model_path"],
            touchstone=current["touchstone_path"],
            trajectory_path=str(journal),
        )
        save(journal, trace)

    persist()
    seen = {tuple(sorted(ir["parameters"].items()))}
    revision = ir["revision"]
    for number in range(1, max_repairs + 1):
        if current["passed"]:
            break
        for trial, proposal in _proposals(current):
            signature = tuple(sorted(trial["parameters"].items()))
            if signature in seen:
                continue
            seen.add(signature)
            try:
                validate_ir(trial)
            except ValueError as error:
                trace["skipped_proposals"].append(
                    {"parent_run": current["run_id"], "proposal": proposal, "reason": str(error)}
                )
                persist()
                continue
            break
        else:
            break
        trial["revision"] = revision + 1
        result = solve_candidate(build_and_solve, trial, job_id + f"_r{number}", trace, journal,
                                 parent_run=current["run_id"], proposal=proposal)
        revision = trial["revision"]
        lost = newly_failed_metrics(
            {name: metric["passed"] for name, metric in current["metrics"].items()},
            {name: metric["passed"] for name, metric in result["metrics"].items()},
        )
        accept = _score(result) < _score(current) and not lost
        trace["decisions"].append(
            {
                "parent_run": current["run_id"],
                "candidate_run": result["run_id"],
                "proposal": proposal,
                "before": observation(current),
                "after": observation(result),
                "decision": "accept" if accept else "rollback",
                "newly_failed_metrics": lost,
            }
        )
        trace["repair_solves"] = number
        if accept:
            current = result
        persist()
    trace["status"] = "completed"
    persist()
    return trace


def build_and_solve(ir, run_id):
    from ansys.aedt.core import __version__ as pyaedt_version

    validate_ir(ir)
    root = ARCHIVE / _name(run_id)
    source_sha256 = hf.sha256_file(__file__)
    work = builder.WORK / run_id
    if (root / "evidence.json").exists():
        if _read(root / "geometry_ir.json") != ir:
            raise FileExistsError("Run already belongs to another rat-race geometry")
        return inspect_run(run_id)
    if not str(work).isascii() or len(str(work)) > 90 or root.exists() or work.exists():
        raise ValueError("Rat-race run needs a fresh short ASCII solve directory")
    work.mkdir(parents=True, exist_ok=False)
    hf.write_json(work / "protocol.json", PROTOCOL)
    hf.write_json(work / "geometry_ir.json", ir)
    app = hf.launch_hfss("RatRace")
    try:
        _build(app, ir)
        app.save_project(str(work / "rat_race.aedt"))
        check = _audit(app, ir, run_id)
        hf.write_json(work / "preflight.json", check)
        if not check["passed"]:
            raise ValueError(
                "Native rat-race preflight failed: "
                + str({k: v["observed"] for k, v in check["checks"].items() if not v["passed"]})
            )
        if not app.validate_simple(log_file=str(work / "validation.log")):
            raise RuntimeError("HFSS rejected the native four-port geometry")
        summary = hf.solve_and_export(app, work, "rat_race.s4p", ir, "rat_race", hpc_cores=4, hpc_tasks=1)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    if any(len(str(p)) >= 260 for p in work.rglob("*")):
        raise ValueError("HFSS working result path exceeds Windows limit")
    hashes = {"model": summary["project_sha256"], "touchstone": summary["touchstone_sha256"]}
    hf.write_json(work / "native_report.json", _verify_reopened(work, ir, run_id, hashes))
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARCHIVE, prefix=".rr_", ignore_cleanup_errors=True) as folder:
        staging = Path(folder) / "archive"
        hf.publish_artifacts(
            work,
            staging,
            "rat_race",
            "rat_race.s4p",
            ["geometry_ir.json", "protocol.json", "preflight.json", "validation.log", "native_report.json",
             "reopened_audit.json"],
        )
        evaluate(staging / "rat_race.aedt", staging / "rat_race.s4p", expected_sha256=hashes)
        files, digest = tree_digest(staging / "rat_race.aedtresults")
        if files < 1:
            raise ValueError("Missing HFSS native solution tree")
        hf.write_json(
            staging / "evidence.json",
            {
                "status": "SOLVED",
                "device": "rat_race",
                "topology": TOPOLOGY,
                "run_id": run_id,
                "model_path": str(root / "rat_race.aedt"),
                "touchstone_path": str(root / "rat_race.s4p"),
                "model_sha256": hashes["model"],
                "touchstone_sha256": hashes["touchstone"],
                "native_tree": [files, digest],
                "native_verification_scope": REOPEN_SCOPE,
                "protocol_sha256": hf.sha256_file(staging / "protocol.json"),
                "builder_sha256": source_sha256,
                "solver": "HFSS " + hf.AEDT_VERSION + " DrivenModal",
                "pyaedt_version": pyaedt_version,
                "source": "independently_built_and_solved",
                "limitations": "Ideal planar 50-ohm ports, nominal material and copper, no SMA or fabrication tolerance; verify every geometry change in a freshly built native solve.",
            },
        )
        os.rename(staging, root)
    return inspect_run(run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ir", type=Path)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    result = (
        inspect_run(args.run_id)
        if args.inspect
        else build_and_solve(_read(args.ir) if args.ir else baseline_ir(), args.run_id)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
