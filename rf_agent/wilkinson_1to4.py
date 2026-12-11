"""Parametric HFSS workflow for a corporate equal-split Wilkinson divider."""

from __future__ import annotations

import argparse
import json
import math
import os
from copy import deepcopy
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from . import builder, model_audit
from .verify_hfss_report import reopen_solved_copy, tree_digest
from tools.hfss import hfss_common as hf
from tools.hfss.hfss_evidence import (
    atomic_json, read_snp, require_convergence, require_hfss_variation,
    require_linear_grid, require_passive_reciprocal,
)

DEVICE = "wilkinson_1to4"
TOPOLOGY = "single_section_microstrip_wilkinson_1to4"
ARCHIVE = builder.ARCHIVE / DEVICE
DESIGN = "WilkinsonCorporate"
STEM = "wilkinson_1to4"
DATA = "divider.s5p"
REOPEN_SCOPE = "independent_aedt_reopen"
VARIABLES = {
    "feed_width_mm": "y_PD_w_Feed",
    "branch_width_mm": "y_PD_w_Branch",
    "stage1_arm_length_mm": "x_PD_l_Stage1",
    "stage2_arm_length_mm": "x_PD_l_Stage2",
}
FREQUENCY = "center_frequency_ghz"
CENTER_RANGE_GHZ = (1.5, 4.0)
PORTS = {f"P{i}": "input" if i == 1 else "output" for i in range(1, 6)}
PROTOCOL = {
    "id": "rf_agent_wilkinson_corporate_50ohm_v1",
    "source": "project-defined engineering acceptance",
    "center_ghz": 2.45,
    "band_ghz": [2.4, 2.5],
    "points": 21,
    "sweep": "Discrete",
    "reference_ohm": 50,
    "port_roles": PORTS,
    "limits": {
        "reflection_db": -10.0,
        "isolation_db": -15.0,
        "excess_loss_db": 1.0,
        "imbalance_db": 0.7,
        "phase_error_deg": 5.0,
    },
    "output_phase_definition": "Maximum wrapped pairwise phase difference of S21, S31, S41 and S51.",
    "excess_loss_definition": "-10 log10(sum(|S_i1|^2, i = 2, 3, 4, 5)). Ideal four-way split has 0 dB excess loss.",
    "reference_planes": "Input trace start and four equal-length output trace ends, without de-embedding.",
    "aggregation": "Worst case across all required channels and all discrete HFSS samples. Every limit is mandatory.",
}
RADIUS = 1.0
LOCAL_SPREAD = 4.0
TERMINAL_OFFSET = 1.0
CHILD_SPREAD = 10.0
LANDING = 0.2
RESISTOR_WIDTH = 0.6
INDUCTANCE_NH = 0.1
BOARD_HALF_WIDTH = 18.0
H = hf.SUBSTRATE["height_mm"]
T = hf.SUBSTRATE["copper_thickness_mm"]


def protocol_for(frequency):
    return PROTOCOL | {
        "center_ghz": frequency,
        "band_ghz": [round(frequency - 0.05, 6), round(frequency + 0.05, 6)],
    }


def dimensioned_ir(center_frequency_ghz=2.45, *, design_id="RF_AGENT_WILKINSON_1TO4", **dimensions):
    if type(center_frequency_ghz) not in (int, float) or not CENTER_RANGE_GHZ[0] <= center_frequency_ghz <= CENTER_RANGE_GHZ[1]:
        raise ValueError("The corporate-divider synthesizer supports center frequencies from 1.5 to 4.0 GHz")
    # Scale the previously solved 3.5 GHz geometry as a starting point. Fixed stackup
    # and bends make frequency scaling approximate. Only a fresh HFSS run can certify it.
    nominal_arm = round(12.7 * 3.5 / center_frequency_ghz, 1)
    parameters = {
        "feed_width_mm": 1.7,
        "branch_width_mm": 0.9,
        "stage1_arm_length_mm": nominal_arm,
        "stage2_arm_length_mm": nominal_arm,
        FREQUENCY: center_frequency_ghz,
    } | dimensions
    ir = {"design_id": design_id, "revision": 1, "topology": TOPOLOGY, "units": "mm", "parameters": parameters}
    validate_ir(ir)
    return ir


def baseline_ir():
    return dimensioned_ir()


def validate_ir(ir):
    if (
        not isinstance(ir, dict)
        or set(ir) != {"design_id", "revision", "topology", "units", "parameters"}
        or ir["units"] != "mm"
        or ir["topology"] != TOPOLOGY
        or not isinstance(ir["design_id"], str)
        or not builder.SAFE_NAME.fullmatch(ir["design_id"])
        or type(ir["revision"]) is not int
        or ir["revision"] < 1
    ):
        raise ValueError("Invalid corporate Wilkinson geometry identity or units")
    p = ir["parameters"]
    if not isinstance(p, dict) or set(p) != {*VARIABLES, FREQUENCY}:
        raise ValueError("Expected feed width, branch width, two branch lengths and center frequency")
    f = p[FREQUENCY]
    if type(f) not in (float, int) or not CENTER_RANGE_GHZ[0] <= f <= CENTER_RANGE_GHZ[1]:
        raise ValueError("Unsupported center frequency for the fixed microstrip stackup")
    bounds = {
        "feed_width_mm": (1.3, 1.8), "branch_width_mm": (0.6, 1.2),
        "stage1_arm_length_mm": (10.0, 31.0), "stage2_arm_length_mm": (10.0, 31.0),
    }
    for name, (lo, hi) in bounds.items():
        val = p[name]
        if type(val) not in (int, float) or not lo <= val <= hi or Decimal(str(val)) % Decimal(".1"):
            raise ValueError(f"{name} must be on a 0.1 mm grid within [{lo}, {hi}]")


def _fillet(points):
    """Tessellate a 1 mm circular fillet as eight linear segments per bend."""
    p = np.asarray(points, dtype=float)
    result = [p[0]]
    for start, turn, end in zip(p, p[1:], p[2:]):
        u, v = turn - start, end - turn
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        begin, center = turn - RADIUS * u, turn - RADIUS * u + RADIUS * v
        angle = math.atan2(*(begin - center)[::-1])
        direction = math.copysign(math.pi / 2, u[0] * v[1] - u[1] * v[0])
        angles = np.linspace(angle, angle + direction, 9)
        result.extend(center + RADIUS * np.c_[np.cos(angles), np.sin(angles)])
    result.append(p[-1])
    points = np.asarray(result)
    return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]]


def _polygon(points, width):
    direction = np.diff(points, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    normals = np.c_[-direction[:, 1], direction[:, 0]]
    previous = np.vstack((normals[0], normals))
    following = np.vstack((normals, normals[-1]))
    miter = previous + following
    offsets = miter * (width / (2 * np.sum(miter * previous, axis=1)))[:, None]
    return np.vstack((points + offsets, (points - offsets)[::-1]))


def _layout(p):
    """Grow identical transformer cells at each split of a balanced corporate tree."""
    paths, resistors = {}, {}
    levels = [p["stage1_arm_length_mm"], p["stage2_arm_length_mm"]]
    feed, branch = p["feed_width_mm"], p["branch_width_mm"]

    def trace(name, points, width):
        pts = _fillet(points) if len(points) > 2 else np.asarray(points, dtype=float)
        paths[name] = _polygon(pts, width)

    trace("SignalCopper", [(0, 0), (8, 0)], feed)
    nodes = [("", 0.0)]
    start = 8.0
    for level, length in enumerate(levels):
        # For two 90-degree bends, replace two 2r corners with two pi*r/2 arcs.
        end = start + length - 2 * LOCAL_SPREAD + TERMINAL_OFFSET + (4 - math.pi) * RADIUS
        children = []
        last = level + 1 == len(levels)
        outlet = end + (10 if last else 11)
        for branch_id, y in nodes:
            cell = f"Stage{level + 1}" + branch_id
            resistors[cell] = (end, y)
            for sign, side in [(1, "Upper"), (-1, "Lower")]:
                tip = y + sign * TERMINAL_OFFSET
                local = y + sign * LOCAL_SPREAD
                child_y = y + sign * (3 if last else CHILD_SPREAD)
                trace(cell + side, [(start, y), (start, local), (end, local), (end, tip)], branch)
                trace(cell + side + "Pad", [(end - .5, tip), (end + .6, tip)], feed)
                trace(cell + side + "Feed", [(end, tip), (end + 3, tip), (end + 3, child_y), (outlet, child_y)], feed)
                children.append((branch_id + side, child_y))
        nodes, start = children, outlet
    ports = [(0.0, 0.0), *((start, y) for _, y in nodes)]
    bounds = (-3.0, -BOARD_HALF_WIDTH, start + 4.0, BOARD_HALF_WIDTH)
    return SimpleNamespace(paths=paths, resistors=resistors, ports=dict(zip(PORTS, ports, strict=True)), board=bounds)


def _symbolic(value, derivatives, p, unit="mm"):
    expression = f"{value:.12g}{unit}"
    for key, slope in derivatives.items():
        if abs(slope) > 1e-8:
            expression += f"+({slope:.12g})*({VARIABLES[key]}-{p[key]:.1f}mm)"
    return expression


def _build(app, ir):
    p = ir["parameters"]
    layout = _layout(p)
    # Layout coordinates are affine in the two branch lengths and trace widths.
    # Expose their actual CAD dependencies as AEDT variables instead of annotation-only metadata.
    shifted = {_key: _layout(p | {_key: p[_key] + 0.01}) for _key in VARIABLES}
    for key, variable in VARIABLES.items():
        app[variable] = f"{p[key]:.1f}mm"

    def coordinate(value, extract):
        slopes = {key: round((extract(other) - value) / .01, 10) for key, other in shifted.items()}
        return _symbolic(value, slopes, p)

    hf.ensure_substrate(app)
    m = app.modeler
    x0, y0, x1, y1 = layout.board
    board_x = coordinate(x1, lambda layout: layout.board[2])
    dims = [f"{board_x}+3mm", 2 * BOARD_HALF_WIDTH]
    if not m.create_box([x0, y0, -H], [*dims, H], name="Substrate", material=hf.SUBSTRATE["name"]):
        raise RuntimeError("Substrate creation failed")
    ground = m.create_box([x0, y0, -H - T], [*dims, T], name="Ground", material="copper")
    if not ground:
        raise RuntimeError("Ground creation failed")
    ground.solve_inside = False
    names = []
    for name, polygon in layout.paths.items():
        points = [
            [coordinate(x, lambda other: other.paths[name][i, 0]),
             coordinate(y, lambda other: other.paths[name][i, 1]), 0]
            for i, (x, y) in enumerate(polygon)
        ]
        section = m.create_polyline(points, cover_surface=True, close_surface=True, name=name)
        if not section or not m.sweep_along_vector(section.name, [0, 0, T]):
            raise RuntimeError(f"Could not extrude {name} as finite copper")
        section = m[name]
        section.material_name = "copper"
        section.solve_inside = False
        names.append(name)
    if not m.unite(names):
        raise RuntimeError("Native copper union failed")
    m["SignalCopper"].solve_inside = False
    feed_width = VARIABLES["feed_width_mm"]
    half = TERMINAL_OFFSET - p["feed_width_mm"] / 2 + LANDING
    for cell, (x, y) in layout.resistors.items():
        x_expr = coordinate(x, lambda other: other.resistors[cell][0])
        y_expr = f"{y - TERMINAL_OFFSET - LANDING:.12g}mm+{feed_width}/2"
        sheet = m.create_rectangle(
            "XY", [f"{x_expr}-{RESISTOR_WIDTH / 2}mm", y_expr, T],
            [RESISTOR_WIDTH, f"{2 * (TERMINAL_OFFSET + LANDING)}mm-{feed_width}"], name=cell + "_sheet",
        )
        if not sheet:
            raise RuntimeError(f"Could not create isolation sheet for {cell}")
        boundary = app.assign_lumped_rlc_to_sheet(
            sheet.name, start_direction=[[x, y - half, T], [x, y + half, T]],
            rlc_type="Serial", resistance=100, inductance=INDUCTANCE_NH * 1e-9, name=cell + "_Riso",
        )
        if not boundary:
            raise RuntimeError(f"Could not place isolation resistor for {cell}")
        boundary.props["Inductance"] = f"{INDUCTANCE_NH}nH"
        if not boundary.update():
            raise RuntimeError(f"Could not set series parasitic for {cell}")
    for port, (x, y) in layout.ports.items():
        x_expr = coordinate(x, lambda other: other.ports[port][0])
        sheet = m.create_rectangle(
            "YZ", [x_expr, f"{y}mm-{feed_width}/2", -H - T],
            [feed_width, H + 2 * T], name=port + "_sheet",
        )
        if not sheet or not app.lumped_port(
            sheet.name, integration_line=[[x, y, -H], [x, y, 0]],
            impedance=50, name=port, renormalize=True,
        ):
            raise RuntimeError(f"Could not place {port} reference")
    pad = 20
    hf.create_airbox(app, (x0 - pad, y0 - pad, -H - pad, x1 + pad, y1 + pad, T + pad), None)
    protocol = protocol_for(p[FREQUENCY])
    setup, sweep = hf.configure_setup(
        app, protocol["center_ghz"], *protocol["band_ghz"], protocol["points"], 18, protocol["sweep"],
    )
    if not setup or not sweep:
        raise RuntimeError("Could not define adaptive setup and discrete acceptance sweep")


def _audit(app, ir, run_id):
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    p = ir["parameters"]
    layout = _layout(p)
    protocol = protocol_for(p[FREQUENCY])
    native = model_audit._extract(app, run_id, variables=VARIABLES)
    near, number, section = model_audit._near, model_audit._number, model_audit._section
    objs = native["objects"]
    copper, ground, substrate, air = (objs[name] for name in ("SignalCopper", "Ground", "Substrate", "AirBox"))
    checks = {}

    def check(name, passed, observed):
        checks[name] = {"passed": bool(passed), "observed": observed}

    def measure(name, actual, expected, tol=1e-5):
        check(name, near(actual, expected, tol), {"value": actual, "expected": expected})

    expected_types = {"Radiation": "Radiation", **dict.fromkeys(PORTS, "Lumped Port")}
    expected_types.update({cell + "_Riso": "Lumped RLC" for cell in layout.resistors})
    for key in VARIABLES:
        measure(key, native["variables_mm"][key], p[key])
    setup = native["setup"]
    check("native driven modal setup", (
        native["design"] == DESIGN and native["solution"] == "Modal" and native["units"] == "mm"
        and near(number(setup["Frequency"], "GHz"), p[FREQUENCY])
        and 0 < setup["MaxDeltaS"] <= .02 and setup["MinimumConvergedPasses"] >= 2
    ), setup)
    sweep = native["sweeps"].get("Sweep1", {})
    check("native discrete sweep", (
        set(native["sweeps"]) == {"Sweep1"} and sweep.get("Type") == protocol["sweep"]
        and sweep.get("Enabled") is True and sweep.get("RangeCount") == protocol["points"]
        and near([number(sweep[k], "GHz") for k in ("RangeStart", "RangeEnd")], protocol["band_ghz"])
    ), sweep)
    actual_types = {name: props["type"] for name, props in native["boundaries"].items()}
    check("native boundary inventory", actual_types == expected_types, actual_types)
    check("native modal excitations", set(native["excitations"]) == {name + ":1" for name in PORTS},
          native["excitations"])
    check("native geometry inventory", set(objs) == {
        "SignalCopper", "Ground", "Substrate", "AirBox",
        *(name + "_sheet" for name in PORTS), *(name + "_sheet" for name in layout.resistors),
    }, sorted(objs))
    for name, material, inside in [
        ("Substrate", "ro4350b", True), ("AirBox", "vacuum", True),
        ("SignalCopper", "copper", False), ("Ground", "copper", False),
    ]:
        item = objs[name]
        props = [item["object_type"], item["material"].lower(), item["solve_inside"]]
        check(name + " solid material", props == ["Solid", material, inside], props)
    measure("substrate Dk", native["material"]["permittivity"], hf.SUBSTRATE["permittivity"])
    measure("substrate loss tangent", native["material"]["loss_tangent"], hf.SUBSTRATE["loss_tangent"], 1e-8)
    measure("copper conductivity S/m", native["material"]["copper_conductivity_s_per_m"], 5.8e7)
    x0, y0, x1, y1 = layout.board
    measure("substrate bounds mm", substrate["bounds"], [x0, y0, -H, x1, y1, 0])
    measure("ground bounds mm", ground["bounds"], [x0, y0, -H-T, x1, y1, -H])
    measure("air bounds mm", air["bounds"], [x0 - 20, y0 - 20, -H - 20, x1 + 20, y1 + 20, T + 20])
    outer_faces = {face["id"] for i, val in enumerate(air["bounds"]) for face in model_audit._at(air, i % 3, val)}
    radiation_faces = set(native["boundaries"].get("Radiation", {}).get("faces", []))
    check("six exterior radiation faces", len(outer_faces) == 6 and radiation_faces == outer_faces,
          sorted(radiation_faces))
    expected = unary_union([Polygon(points) for points in layout.paths.values()])
    top = section(copper, 2, T)
    check("single connected signal tree", expected.geom_type == top.geom_type == "Polygon", top.geom_type)
    measure("full native trace footprint XOR mm2", top.symmetric_difference(expected).area, 0)
    measure("finite copper volume mm3", copper["volume_mm3"], expected.area * T)
    measure("trace substrate contact mm2", section(copper, 2, 0).intersection(section(substrate, 2, 0)).area,
            expected.area)
    measure("ground substrate contact mm2",
            section(ground, 2, -H).intersection(section(substrate, 2, -H)).area, (x1 - x0) * (y1 - y0))
    w = p["feed_width_mm"]
    for port, (x, y) in layout.ports.items():
        props = native["ports"][port]
        sheet = objs[props["sheet"]]
        check(port + " port assignment", props["sheet"] == port + "_sheet" and sheet["object_type"] == "Sheet", props)
        measure(port + " port bounds mm", sheet["bounds"], [x, y - w/2, -H-T, x, y + w/2, T])
        profile = section(sheet, 0, x)
        measure(port + " signal face overlap mm2", profile.intersection(section(copper, 0, x)).area, w * T)
        # The board is wider/longer than the port launch. At this internal X plane
        # ground is directly intersected by the modal sheet with its full copper thickness.
        ground_profile = box(ground["bounds"][1], ground["bounds"][2], ground["bounds"][4], ground["bounds"][5])
        check(port + " ground crosses launch plane", ground["bounds"][0] < x < ground["bounds"][3], x)
        measure(port + " ground face overlap mm2", profile.intersection(ground_profile).area, w * T)
        check(port + " active integration line", props["use_line"] is True, props["use_line"])
        measure(port + " integration line mm", props["line_mm"], [[x, y, -H], [x, y, 0]])
        for ref in ("impedance", "renorm_impedance"):
            measure(port + " " + ref, number(props[ref], "ohm"), 50)

    native_rlc = {}
    half = TERMINAL_OFFSET - w / 2 + LANDING
    for cell, (x, y) in layout.resistors.items():
        resistor = next(boundary for boundary in app.boundaries if boundary.name == cell + "_Riso")
        props = dict(resistor.props)
        native_rlc[cell] = props
        sheet = objs[cell + "_sheet"]
        ids = props.get("Objects", [])
        check(cell + " serial isolation boundary", (
            resistor.type == "Lumped RLC" and (sheet["id"] in ids or cell + "_sheet" in ids)
            and str(props.get("RLC Type", "")).lower() == "serial" and props.get("UseResist")
            and props.get("UseInduct") and not props.get("UseCap")
        ), props)
        measure(cell + " resistance ohm", number(props["Resistance"], "ohm"), 100)
        measure(cell + " series inductance nH", number(props["Inductance"], "nH"), INDUCTANCE_NH)
        measure(cell + " resistor sheet bounds mm", sheet["bounds"],
                [x-RESISTOR_WIDTH/2, y-half, T, x+RESISTOR_WIDTH/2, y+half, T])
        area = section(sheet, 2, T).intersection(top)
        contacts = [g.area for g in area.geoms] if area.geom_type == "MultiPolygon" else []
        measure(cell + " separate positive copper-face contacts mm2", contacts, [RESISTOR_WIDTH * LANDING] * 2)
        line_data = props["CurrentLine"]
        if "GeometryPosition" in line_data:
            line = [[model_audit._coordinate_mm(value[k + "Position"]) for k in "XYZ"]
                    for value in line_data["GeometryPosition"]]
        else:
            line = [[number(value, "mm") for value in line_data[k]] for k in ("Start", "End")]
        measure(cell + " current line mm", line, [[x, y-half, T], [x, y+half, T]])
    native["rlc_properties"] = native_rlc
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks, "native": native}


def _require_audit(audit):
    if not audit["passed"]:
        failed = {name: item["observed"] for name, item in audit["checks"].items() if not item["passed"]}
        raise ValueError(f"Native corporate divider preflight failed: {failed}")


def _solve(ir, run_id, work):
    work.mkdir(parents=True, exist_ok=False)
    atomic_json(work / "geometry_ir.json", ir)
    atomic_json(work / "protocol.json", protocol_for(ir["parameters"][FREQUENCY]))
    app = hf.launch_hfss(DESIGN)
    try:
        app.save_project(str(work / (STEM + ".aedt")))
        _build(app, ir)
        app.save_project(str(work / (STEM + ".aedt")))
        audit = _audit(app, ir, run_id)
        atomic_json(work / "preflight.json", audit)
        _require_audit(audit)
        if not app.validate_simple(log_file=str(work / "validation.log")):
            raise RuntimeError("HFSS rejected the native five-port geometry")
        return hf.solve_and_export(app, work, DATA, ir, STEM, hpc_cores=4, hpc_tasks=1)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)


def _read(path):
    return json.loads(Path(path).read_bytes())


def _name(run_id):
    reserved = getattr(os.path, "isreserved", None)
    if (
        not isinstance(run_id, str)
        or not builder.SAFE_NAME.fullmatch(run_id)
        or (reserved(run_id) if reserved else Path(run_id).is_reserved())
    ):
        raise ValueError("A short ASCII run identifier is required")
    return run_id


def _data(path):
    freq, matrix, ports = read_snp(path, len(PORTS))
    if ports != dict(enumerate(PORTS, start=1)):
        raise ValueError("HFSS S5P port order does not match P1, P2, P3, P4, P5")
    return np.asarray(freq), np.asarray(matrix)


EXPRESSIONS = [f"S({i},{j})" for i, j in product(PORTS, repeat=2)]


def _compare_native(app, touchstone):
    freq, matrix = _data(touchstone)
    sol = app.post.get_solution_data(
        expressions=EXPRESSIONS, setup_sweep_name="Setup1 : Sweep1", primary_sweep_variable="Freq",
    )
    if not sol or set(sol.expressions) != set(EXPRESSIONS):
        raise ValueError("Reopened HFSS sweep lacks the required 25 complex traces")
    scale = {"GHz": 1, "MHz": 1e-3, "Hz": 1e-9}[sol.units_sweeps["Freq"]]
    errors = {}
    for n, expression in enumerate(EXPRESSIONS):
        f, real = sol.get_expression_data(expression, "real")
        fi, imag = sol.get_expression_data(expression, "imag")
        if (len(f) != len(freq) or not np.array_equal(f, fi)
                or not np.allclose(np.asarray(f) * scale, freq, rtol=0, atol=1e-8)):
            raise ValueError(f"Frequency mismatch for {expression}")
        i, j = divmod(n, len(PORTS))
        errors[expression] = float(np.max(abs(np.asarray(real) + 1j * np.asarray(imag) - matrix[:, i, j])))
    if any(not math.isfinite(value) or value > 1e-7 for value in errors.values()):
        raise ValueError("Reopened native complex traces differ from the Touchstone")
    return {"passed": True, "setup": "Setup1 : Sweep1", "points": len(freq), "max_complex_error_per_channel": errors}


def _metrics(freq, matrix, protocol):
    metrics = {}
    limits = protocol["limits"]
    db = 20 * np.log10(np.maximum(abs(matrix), np.finfo(float).tiny))

    def worst(name, channels):
        keys = list(channels)
        values = np.asarray(list(channels.values()))
        row, point = np.unravel_index(values.argmax(), values.shape)
        value, limit = float(values[row, point]), limits[name]
        metrics[name] = {"value": value, "limit": limit, "passed": value <= limit,
                         "frequency_ghz": float(freq[point]), "channel": keys[row]}

    pairs = list(combinations(range(1, len(PORTS)), 2))
    differential_phase = {
        f"S{i+1}1/S{j+1}1": abs(np.angle(matrix[:, i, 0] * np.conj(matrix[:, j, 0]), deg=True))
        for i, j in pairs
    }
    worst("reflection_db", {f"S{i+1}{i+1}": db[:, i, i] for i in range(len(PORTS))})
    worst("isolation_db", {f"S{i+1}{j+1}": db[:, i, j] for i, j in pairs + [(j, i) for i, j in pairs]})
    output_power = np.sum(abs(matrix[:, 1:, 0]) ** 2, axis=1)
    worst("excess_loss_db", {"P1 to P2–P5": -10 * np.log10(np.maximum(output_power, np.finfo(float).tiny))})
    worst("imbalance_db", {f"S{i+1}1/S{j+1}1": abs(db[:, i, 0] - db[:, j, 0]) for i, j in pairs})
    worst("phase_error_deg", differential_phase)
    return metrics


def evaluate(model, touchstone, *, expected_sha256):
    model, touchstone = Path(model).resolve(), Path(touchstone).resolve()
    root = model.parent
    if (model.name != STEM + ".aedt" or touchstone != root / DATA
            or set(expected_sha256) != {"model", "touchstone"}):
        raise ValueError("Expected the registered five-port AEDT and S5P pair")
    ir = _read(root / "geometry_ir.json")
    validate_ir(ir)
    protocol = protocol_for(ir["parameters"][FREQUENCY])
    preflight = _read(root / "preflight.json")
    if (_read(root / "protocol.json") != protocol or preflight.get("passed") is not True
            or not preflight.get("checks") or any(row.get("passed") is not True for row in preflight["checks"].values())):
        raise ValueError("Incomplete native preflight or mismatching acceptance protocol")
    summary = _read(root / "run_summary.json")
    if not all(summary.get(key) is True for key in ("solved", "setup_solved_flag", "sweep_solved")):
        raise ValueError("Missing successful native setup and sweep")
    if (
        summary.get("design_payload") != ir
        or summary["project_sha256"] != expected_sha256["model"]
        or summary["touchstone_sha256"] != expected_sha256["touchstone"]
        or hf.sha256_file(model) != expected_sha256["model"]
        or hf.sha256_file(touchstone) != expected_sha256["touchstone"]
    ):
        raise ValueError("HFSS project, S5P and solved dimensions differ from their registration")
    audit_file = root / "reopened_audit.json"
    native = _read(root / "native_report.json")
    audit = _read(audit_file)
    errors = native.get("max_complex_error_per_channel", {})
    if (
        native.get("passed") is not True
        or native.get("scope") != REOPEN_SCOPE
        or native.get("source_sha256") != expected_sha256
        or native.get("reopened_audit_sha256") != hf.sha256_file(audit_file)
        or native.get("setup") != "Setup1 : Sweep1"
        or native.get("points") != protocol["points"]
        or set(errors) != set(EXPRESSIONS)
        or any(not math.isfinite(v) or not 0 <= v <= 1e-7 for v in errors.values())
        or audit.get("passed") is not True
        or not audit.get("checks")
        or native.get("geometry_checks") != len(audit["checks"])
        or any(row.get("passed") is not True for row in audit["checks"].values())
    ):
        raise ValueError("Incomplete independent geometry and complex-trace comparison")
    expected_dimensions = {native: ir["parameters"][name] for name, native in VARIABLES.items()}
    convergence = root / "convergence.prop"
    require_hfss_variation(convergence, expected_dimensions)
    require_hfss_variation(touchstone, expected_dimensions)
    conv = require_convergence(convergence, require_current=True)
    freq, matrix = _data(touchstone)
    require_linear_grid(freq, *protocol["band_ghz"], protocol["points"])
    sigma, reciprocal = require_passive_reciprocal(matrix)
    metrics = _metrics(freq, matrix, protocol)
    return {
        "passed": all(row["passed"] for row in metrics.values()), "metrics": metrics,
        "data_source": "fullwave_simulation", "protocol_id": protocol["id"], "band_ghz": protocol["band_ghz"],
        "center_ghz": protocol["center_ghz"], "samples": len(freq), "sweep": protocol["sweep"],
        "port_roles": PORTS, "convergence": conv, "max_singular_value": sigma,
        "max_reciprocity_error": reciprocal, "model_path": str(model), "touchstone_path": str(touchstone),
        "sha256": expected_sha256,
    }


EVIDENCE_FILES = {
    STEM + ".aedt", DATA, "geometry_ir.json", "protocol.json", "preflight.json",
    "run_summary.json", "validation.log", "convergence.prop", "native_report.json", "reopened_audit.json",
}


def inspect_run(run_id):
    root = ARCHIVE / _name(run_id)
    info = _read(root / "evidence.json")
    files = _read(root / "publication_manifest.json")["files"]
    if (
        info["run_id"] != run_id or info["status"] != "SOLVED" or info["device"] != DEVICE
        or info["topology"] != TOPOLOGY or info["native_verification_scope"] != REOPEN_SCOPE
        or not EVIDENCE_FILES <= files.keys() or info["protocol_sha256"] != files["protocol.json"]
        or info["model_path"] != str(root / (STEM + ".aedt")) or info["touchstone_path"] != str(root / DATA)
        or list(tree_digest(root / (STEM + ".aedtresults"))) != info["native_tree"]
    ):
        raise ValueError("Missing registered pair or native solution")
    for name, digest in files.items():
        if Path(name).name != name or hf.sha256_file(root / name) != digest:
            raise ValueError("Five-port archive fingerprint mismatch: " + name)
    expected = {"model": info["model_sha256"], "touchstone": info["touchstone_sha256"]}
    result = evaluate(info["model_path"], info["touchstone_path"], expected_sha256=expected)
    return {**info, **result, "geometry_ir": _read(root / "geometry_ir.json"), "evaluation": result}


def _register(work, ir, run_id, root, summary, source_hash):
    from ansys.aedt.core import __version__ as pyaedt_version

    if any(len(str(p)) >= 260 for p in work.rglob("*")):
        raise ValueError("HFSS run path exceeds the Windows path limit")
    model = work / (STEM + ".aedt")
    hashes = {"model": summary["project_sha256"], "touchstone": summary["touchstone_sha256"]}
    if hf.sha256_file(model) != hashes["model"] or hf.sha256_file(work / DATA) != hashes["touchstone"]:
        raise ValueError("Source changed after solve")
    audit_file = work / "reopened_audit.json"
    with reopen_solved_copy(model, DESIGN, builder.WORK, model_sha256=hashes["model"]) as app:
        audit = _audit(app, ir, run_id)
        atomic_json(audit_file, audit)
        _require_audit(audit)
        checked = _compare_native(app, work / DATA)
    atomic_json(work / "native_report.json", checked | {
        "scope": REOPEN_SCOPE, "source_sha256": hashes, "geometry_checks": len(audit["checks"]),
        "reopened_audit_sha256": hf.sha256_file(audit_file),
    })
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARCHIVE, prefix=".pd_", ignore_cleanup_errors=True) as folder:
        staging = Path(folder) / "archive"
        hf.publish_artifacts(work, staging, STEM, DATA, sorted(EVIDENCE_FILES))
        evaluate(staging / (STEM + ".aedt"), staging / DATA, expected_sha256=hashes)
        n, tree_hash = tree_digest(staging / (STEM + ".aedtresults"))
        if not n:
            raise ValueError("Missing native AEDT solution tree")
        atomic_json(staging / "evidence.json", {
            "status": "SOLVED", "run_id": run_id, "device": DEVICE, "topology": TOPOLOGY,
            "model_path": str(root / (STEM + ".aedt")), "touchstone_path": str(root / DATA),
            "model_sha256": hashes["model"], "touchstone_sha256": hashes["touchstone"],
            "native_tree": [n, tree_hash], "native_verification_scope": REOPEN_SCOPE,
            "protocol_sha256": hf.sha256_file(staging / "protocol.json"), "builder_sha256": source_hash,
            "solver": "HFSS " + hf.AEDT_VERSION + " DrivenModal", "pyaedt_version": pyaedt_version,
            "historical_geometry_source": "closure_20261027/build_divider_hfss.py (3.5 GHz geometry only)",
            "limitations": "Nominal RO4350B, copper and ideal lumped 50-ohm launches; no soldermask, connectors, fabrication tolerances or hardware measurements.",
        })
        os.rename(staging, root)
    return inspect_run(run_id)


def build_and_solve(ir, run_id):
    validate_ir(ir)
    run_id = _name(run_id)
    root, work = ARCHIVE / run_id, builder.WORK / run_id
    if (root / "evidence.json").exists():
        registered = inspect_run(run_id)
        if registered["geometry_ir"] != ir:
            raise FileExistsError("Run already belongs to a different geometry")
        return registered
    if not str(work).isascii() or len(str(work)) > 90 or root.exists() or work.exists():
        raise FileExistsError("A fresh, short, ASCII HFSS working directory is required")
    source_hash = hf.sha256_file(__file__)
    summary = _solve(ir, run_id, work)
    return _register(work, ir, run_id, root, summary, source_hash)


def _score(report):
    violations = [
        max(0.0, (row["value"] - row["limit"]) / abs(row["limit"]))
        for row in report["metrics"].values()
    ]
    return max(violations), sum(violations)


def _proposals(report):
    """Use the worst full-wave observation to choose bounded single-dimension trials."""
    protocol = report["evaluation"]
    losing = sorted(
        ((key, row) for key, row in report["metrics"].items() if not row["passed"]),
        key=lambda item: (item[1]["value"] - item[1]["limit"]) / abs(item[1]["limit"]),
        reverse=True,
    )
    for metric, row in losing:
        observed_side = row["frequency_ghz"] - protocol["center_ghz"]
        # A poor low-edge result suggests trying a longer transformer first.
        direction = 1 if observed_side <= 0 else -1
        root, child, width = "stage1_arm_length_mm", "stage2_arm_length_mm", "branch_width_mm"
        if metric == "reflection_db":
            primary, secondary = (root, child) if row["channel"] == "S11" else (child, root)
            axes = [(primary, .4), (secondary, .4), (width, .1)]
        elif metric == "isolation_db":
            primary = child if set(row["channel"][1:]) in ({"2", "3"}, {"4", "5"}) else root
            axes = [(primary, .4), (width, .1)]
        elif metric in {"phase_error_deg", "imbalance_db"}:
            axes = [(child, .3), (width, .1), (root, .3)]
        else:
            axes = [(width, .1), (root, .3), (child, .3)]
        for axis, step in axes:
            for sign in (direction, -direction):
                original = report["geometry_ir"]["parameters"][axis]
                changed = round(original + sign * step, 1)
                trial = deepcopy(report["geometry_ir"])
                trial["parameters"][axis] = changed
                yield trial, {"parameter": axis, "from_mm": original, "to_mm": changed,
                              "trigger": metric, "observed": row, "verification": "fresh HFSS solve"}


def run_design(job_id, max_repairs, job_dir, geometry=None, baseline_run_id=None):
    """Execute a budgeted feedback loop and preserve every native candidate and decision."""
    from .feedback_loop import newly_failed_metrics, save, solve_candidate

    _name(job_id)
    if type(max_repairs) is not int or not 0 <= max_repairs <= 12:
        raise ValueError("Expected an integer repair budget between 0 and 12")
    if geometry is not None and baseline_run_id is not None:
        raise ValueError("Choose a new geometry or a registered baseline run")
    seed = _name(baseline_run_id) if baseline_run_id else _name(job_id + "_seed")
    if max_repairs:
        _name(job_id + f"_r{max_repairs}")
    folder = Path(job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "wilkinson_1to4_trajectory.json"
    trace = {
        "status": "running", "device": DEVICE, "initial_run": seed, "max_repairs": max_repairs,
        "repair_solves": 0, "reused_baseline": baseline_run_id is not None, "protocol_id": PROTOCOL["id"],
        "decisions": [], "skipped_proposals": [], "attempts": [], "trajectory_path": str(journal),
    }
    if baseline_run_id is not None:
        current = inspect_run(seed)
    else:
        ir = baseline_ir() if geometry is None else deepcopy(geometry)
        validate_ir(ir)
        current = solve_candidate(build_and_solve, ir, seed, trace, journal)

    def observation(report):
        return {key: report[key] for key in (
            "run_id", "model_path", "touchstone_path", "model_sha256", "touchstone_sha256",
            "passed", "metrics", "geometry_ir",
        )} | {"score": list(_score(report))}

    trace["baseline_observation"] = observation(current)

    def record():
        trace.update(observation(current), all_constraints_passed=current["passed"],
                     model=current["model_path"], touchstone=current["touchstone_path"])
        save(journal, trace)

    record()
    ir = current["geometry_ir"]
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
            except ValueError as exc:
                trace["skipped_proposals"].append({"proposal": proposal, "reason": str(exc)})
                continue
            break
        else:
            break
        revision += 1
        trial["revision"] = revision
        result = solve_candidate(build_and_solve, trial, job_id + f"_r{number}", trace, journal,
                                 parent_run=current["run_id"], proposal=proposal)
        lost = newly_failed_metrics(
            {name: value["passed"] for name, value in current["metrics"].items()},
            {name: value["passed"] for name, value in result["metrics"].items()},
        )
        accept = _score(result) < _score(current) and not lost
        trace["decisions"].append({
            "parent_run": current["run_id"], "candidate_run": result["run_id"], "proposal": proposal,
            "before": observation(current), "after": observation(result),
            "decision": "accept" if accept else "rollback", "newly_failed_metrics": lost,
        })
        trace["repair_solves"] = number
        if accept:
            current = result
        record()
    trace["status"] = "completed"
    record()
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    request = parser.add_mutually_exclusive_group()
    request.add_argument("--ir", type=Path)
    request.add_argument("--center-ghz", type=float)
    request.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        result = inspect_run(args.run_id)
    else:
        if args.ir:
            ir = _read(args.ir)
        else:
            ir = baseline_ir() if args.center_ghz is None else dimensioned_ir(args.center_ghz)
        result = build_and_solve(ir, args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))

