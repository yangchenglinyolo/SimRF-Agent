"""Preflight and queued HFSS solve for model-authored planar trace candidates.

A candidate lists constant-width Manhattan traces by centerline. `check_candidate`
applies the frozen task rules without solving and returns a report; `solve` is
the body of the `planar_candidate` job kind, so every solve gets a queue scope,
a budget entry and a hash-bound receipt like the native device jobs.

Rules are host-side and frozen per task; the model supplies only the candidate.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

ARCHIVE_NAME = "planar_candidates"
WORK_ROOT = Path("C:/hfss_work/pc")
RULE_KEYS = {
    "topology", "grid_mm", "min_clearance_mm", "trace_roles", "port_quadrants",
    "expected_lengths_mm", "substrate", "miter_leg_ratio", "solver",
}
SOLVER_KEYS = {
    "center_ghz", "start_ghz", "stop_ghz", "points", "adaptive_freqs_ghz", "airbox_margin_mm",
    "max_delta_s", "max_passes", "sweep_type", "substrate_name",
}


class PreflightError(ValueError):
    """A hard rule failed. `rule` names it; `detail` carries the measured value."""

    def __init__(self, rule: str, message: str, **detail: Any):
        super().__init__(f"[{rule}] {message}")
        self.rule, self.detail = rule, detail


def _fail(rule: str, message: str, **detail: Any):
    raise PreflightError(rule, message, **detail)


def _on_grid(value: float, grid: float) -> bool:
    return math.isclose(value / grid, round(value / grid), abs_tol=1e-6)


def _length(points: list[list[float]]) -> float:
    return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(points, points[1:]))


def _mitered(wire_pts: list[list[float]], width: float, leg: float) -> Polygon:
    """Square-jointed trace polygon with a 45 degree chamfer of the given leg at each outer corner."""
    shape = LineString(wire_pts).buffer(width / 2, cap_style=2, join_style=2)
    if leg <= 0:
        return shape
    for prev, vertex, nxt in zip(wire_pts, wire_pts[1:], wire_pts[2:]):
        len_in = abs(vertex[0] - prev[0]) + abs(vertex[1] - prev[1])
        len_out = abs(nxt[0] - vertex[0]) + abs(nxt[1] - vertex[1])
        a = ((vertex[0] - prev[0]) / len_in, (vertex[1] - prev[1]) / len_in)
        b = ((nxt[0] - vertex[0]) / len_out, (nxt[1] - vertex[1]) / len_out)
        # The chamfer may not reach the neighbouring corner or sever the trace.
        cut = min(leg, 1.6 * width, len_in - width / 2, len_out - width / 2)
        if cut <= 1e-9:
            continue
        outer = (vertex[0] + width / 2 * (a[0] - b[0]), vertex[1] + width / 2 * (a[1] - b[1]))
        shape = shape.difference(Polygon([
            outer, (outer[0] - cut * a[0], outer[1] - cut * a[1]), (outer[0] + cut * b[0], outer[1] + cut * b[1]),
        ]))
    return shape


def check_candidate(candidate: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    """Validate a candidate against frozen rules. Raises PreflightError on a hard rule.

    Returns {"layout": builder layout, "report": measurements, "warnings": [...]}.
    """
    if set(rules) - RULE_KEYS:
        raise ValueError(f"Unknown rule keys: {sorted(set(rules) - RULE_KEYS)}")
    grid = float(rules.get("grid_mm", 0.1))
    clearance = float(rules.get("min_clearance_mm", 0.2))
    warnings: list[dict[str, Any]] = []
    traces = candidate["traces"]
    board = box(*candidate["board_mm"])
    names = [t["name"] for t in traces]
    if len(set(names)) != len(names):
        _fail("unique_names", "Trace names must be unique")
    if "trace_roles" in rules and Counter(t["role"] for t in traces) != Counter(rules["trace_roles"]):
        _fail("trace_roles", "Trace role count differs from the task", found=dict(Counter(t["role"] for t in traces)))
    if "substrate" in rules:
        stack = candidate.get("stackup", {})
        for key, want in rules["substrate"].items():
            if not math.isclose(float(stack.get(key, math.nan)), float(want), rel_tol=0, abs_tol=1e-9):
                _fail("substrate", f"stackup.{key} must be {want}", found=stack.get(key))

    wires, shapes, lengths = [], [], {}
    for trace in traces:
        pts, w, name = trace["points"], float(trace["width_mm"]), trace["name"]
        if w <= 0 or not all(_on_grid(v, grid) for v in [w, *(n for p in pts for n in p)]):
            _fail("grid", f"Off-grid or non-positive dimension in {name}")
        if len(pts) < 2 or not all((a[0] == b[0]) != (a[1] == b[1]) for a, b in zip(pts, pts[1:])):
            _fail("manhattan", f"{name} needs axis-aligned segments of non-zero length")
        wire = LineString(pts)
        if not wire.is_simple:
            _fail("self_crossing", f"{name} crosses itself")
        segments = [LineString(pair) for pair in zip(pts, pts[1:])]
        for i, seg in enumerate(segments):
            for other in segments[i + 2:]:
                gap = seg.distance(other) - w
                if gap < clearance - 1e-9:
                    _fail("self_clearance", f"{name} folds back with {gap:.3f} mm edge gap (< {clearance} mm)",
                          gap_mm=round(gap, 4))
        shape = wire.buffer(w / 2, cap_style=2, join_style=2)
        if not board.buffer(1e-7).covers(shape):
            _fail("board", f"{name} leaves the board")
        wires.append(wire)
        shapes.append(shape)
        lengths[name] = round(_length(pts), 4)

    ring_topology = rules.get("topology") == "stub_tapped_ring"
    corners: list[Point] = []
    if ring_topology:
        rings = [i for i, t in enumerate(traces) if t["role"] == "ring"]
        corners = [wires[i].intersection(wires[j]) for n, i in enumerate(rings) for j in rings[:n]
                   if wires[i].intersects(wires[j])]
        if not (len(corners) == 4 and all(p.geom_type == "Point" for p in corners)
                and len({p.wkt for p in corners}) == 4):
            _fail("ring_corners", "Ring sides must meet at four distinct corners")

    min_gap = {"value_mm": None, "between": None}
    for i, t in enumerate(traces):
        for j in range(i):
            u = traces[j]
            pair = f"{t['name']} / {u['name']}"
            widest = max(float(t["width_mm"]), float(u["width_mm"]))
            separate = shapes[i].disjoint(shapes[j])
            if separate:
                gap = shapes[i].distance(shapes[j])
            else:
                junction = wires[i].intersection(wires[j])
                roles = {t["role"], u["role"]}
                if ring_topology and roles == {"ring", "feed"}:
                    if not any(p.buffer(widest * 1.5).covers(shapes[i].intersection(shapes[j])) for p in corners):
                        _fail("feed_contact", f"Feed touches the ring away from a corner: {pair}")
                    continue
                if junction.is_empty or junction.geom_type != "Point":
                    _fail("unintended_contact", f"Copper overlap without a single centerline junction: {pair}")
                if ring_topology:
                    if "ring" not in roles:
                        _fail("unintended_contact", f"Contact between non-ring traces: {pair}")
                    for k in (i, j):
                        if traces[k]["role"] == "stub" and not junction.equals(Point(wires[k].coords[0])):
                            _fail("stub_tap", f"{traces[k]['name']} touches the ring away from its first vertex")
                allowed = junction.buffer(widest, cap_style=3)
                if not allowed.covers(shapes[i].intersection(shapes[j])):
                    _fail("unintended_contact", f"Extra contact away from the junction: {pair}")
                if ring_topology and roles == {"ring"}:
                    continue
                # Away from the junction the two traces must still keep clearance.
                gap = min(shapes[i].difference(allowed).distance(shapes[j]),
                          shapes[j].difference(allowed).distance(shapes[i]))
            if gap < clearance - 1e-9:
                _fail("clearance", f"{pair} edge gap {gap:.3f} mm is below {clearance} mm", gap_mm=round(gap, 4))
            # Reported gap covers separate traces only; next to a junction the mask sets the distance.
            if separate and (min_gap["value_mm"] is None or gap < min_gap["value_mm"]):
                min_gap = {"value_mm": round(gap, 4), "between": pair}

    ratio = float(rules.get("miter_leg_ratio", 0.0))
    built = [_mitered(t["points"], float(t["width_mm"]),
                      float(t.get("miter_leg_mm", ratio * float(t["width_mm"]))))
             for t in traces]
    copper = unary_union(built)
    holes = 1 if ring_topology else None
    if copper.geom_type != "Polygon" or (holes is not None and len(copper.interiors) != holes):
        _fail("connectivity", "Copper must be one connected piece" + (" enclosing one ring opening" if holes else ""),
              geom_type=copper.geom_type)

    ports = candidate["ports"]
    center = ((board.bounds[0] + board.bounds[2]) / 2, (board.bounds[1] + board.bounds[3]) / 2)
    if "port_quadrants" in rules and [p["name"] for p in ports] != list(rules["port_quadrants"]):
        _fail("port_order", f"Ports must be named and ordered {list(rules['port_quadrants'])}")
    for p in ports:
        x, y, w, axis = float(p["x"]), float(p["y"]), float(p["width"]), str(p["axis"]).upper()
        if axis not in ("X", "Y"):
            _fail("port_axis", f"{p['name']} axis must be X or Y")
        face = LineString([(x, y - w / 2), (x, y + w / 2)] if axis == "X" else [(x - w / 2, y), (x + w / 2, y)])
        if not (board.boundary.buffer(1e-7).covers(face) and copper.buffer(1e-7).covers(face)):
            _fail("port_contact", f"{p['name']} must lie on the board edge fully over copper")
        ends = [t for t, wire in zip(traces, wires)
                if any(Point(c).distance(Point(x, y)) < 1e-7 for c in (wire.coords[0], wire.coords[-1]))]
        if len(ends) != 1:
            _fail("port_feed", f"{p['name']} must sit on the end of exactly one trace", found=len(ends))
        if not math.isclose(w, float(ends[0]["width_mm"]), abs_tol=1e-9):
            _fail("port_width", f"{p['name']} width {w} differs from {ends[0]['name']} width {ends[0]['width_mm']}")
        want = rules.get("port_quadrants", {}).get(p["name"])
        if want is not None:
            got = [int(math.copysign(1, x - center[0])), int(math.copysign(1, y - center[1]))]
            if got != [int(v) for v in want]:
                _fail("port_position", f"{p['name']} is in quadrant {got}, the task places it in {list(want)}",
                      found=got, expected=list(want))

    for rule in rules.get("expected_lengths_mm", []):
        hits = [n for n in names if re.fullmatch(rule["match"], n)]
        if not hits:
            _fail("expected_length", f"No trace matches {rule['match']!r}")
        for name in hits:
            delta = lengths[name] - float(rule["length_mm"])
            if abs(delta) > float(rule.get("tolerance_mm", 0.0)) + 1e-9:
                item = {"trace": name, "length_mm": lengths[name], "reference_mm": rule["length_mm"],
                        "delta_mm": round(delta, 4), "source": rule.get("source")}
                if rule.get("severity", "warning") == "error":
                    _fail("expected_length", f"{name} is {lengths[name]} mm, reference {rule['length_mm']} mm", **item)
                warnings.append({"rule": "expected_length", **item})

    layout = dict(board_mm=candidate["board_mm"], polygons=[list(s.exterior.coords)[:-1] for s in built],
                  ports=ports, rects=[], resistors=[], vias=[])
    report = {"centerline_lengths_mm": lengths, "min_edge_gap": min_gap, "min_clearance_mm": clearance,
              "mitered_corners": sum(max(len(t["points"]) - 2, 0) for t in traces
                                     if float(t.get("miter_leg_mm", ratio * float(t["width_mm"]))) > 0),
              "copper_area_mm2": round(copper.area, 4)}
    return {"layout": layout, "report": report, "warnings": warnings}


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Job-submission check: runs the full preflight so a bad candidate never reaches the worker."""
    if set(payload) != {"candidate", "rules", "case_id"}:
        raise ValueError("planar_candidate needs exactly candidate, rules and case_id")
    if not isinstance(payload["case_id"], str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", payload["case_id"]):
        raise ValueError("case_id must be a short ASCII identifier")
    solver = payload["rules"].get("solver")
    if not isinstance(solver, dict) or set(solver) - SOLVER_KEYS or not {
            "center_ghz", "start_ghz", "stop_ghz", "points"} <= set(solver):
        raise ValueError("rules.solver needs center_ghz, start_ghz, stop_ghz and points")
    if "substrate" not in payload["rules"]:
        raise ValueError("rules.substrate must freeze er, h_mm and tand")
    return check_candidate(payload["candidate"], payload["rules"])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(job_id: str, payload: dict[str, Any], job_dir: Path) -> dict[str, Any]:
    """Build and solve one preflighted candidate; called by the queue worker only."""
    from . import builder
    from .devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4

    checked = validate_payload(payload)
    job_dir = Path(job_dir)
    (job_dir / "preflight_report.json").write_text(
        json.dumps({k: checked[k] for k in ("report", "warnings")}, ensure_ascii=False, indent=2), encoding="utf-8")
    rules, solver = payload["rules"], payload["rules"]["solver"]
    stack = payload["candidate"]["stackup"]
    run_id = f"{job_id}_{payload['case_id']}"
    margin = float(solver.get("airbox_margin_mm", 35.0))
    archive = build_and_solve_parametric_v4(
        lambda _: checked["layout"], {}, {},
        dict(case_id=run_id, family_id=payload["case_id"], topology=str(rules.get("topology", "planar")),
             center_ghz=solver["center_ghz"], start_ghz=solver["start_ghz"], stop_ghz=solver["stop_ghz"],
             points=int(solver["points"]), airbox_margin_xy_mm=margin, airbox_margin_z_mm=margin),
        substrate=SubstrateSpec(str(solver.get("substrate_name", "TaskSubstrate")), float(stack["er"]),
                                float(stack["tand"]), float(stack["h_mm"]), float(stack["copper_mm"])),
        max_delta_s=float(solver.get("max_delta_s", 0.02)), max_passes=int(solver.get("max_passes", 24)),
        adaptive_freqs_ghz=solver.get("adaptive_freqs_ghz"), sweep_type=str(solver.get("sweep_type", "Interpolating")),
        work_root=WORK_ROOT, archive_root=builder.ARCHIVE / ARCHIVE_NAME)
    evidence = json.loads((archive / "evidence.json").read_text(encoding="utf-8-sig"))
    model, touchstone = Path(evidence["model_path"]), Path(evidence["touchstone_path"])
    if not evidence["convergence"]["gate_passed"]:
        return {"status": "unconverged", "run_id": run_id, "convergence": evidence["convergence"]}
    return {
        "status": "completed", "run_id": run_id, "archive_dir": str(archive),
        "model": str(model), "model_sha256": _sha(model),
        "touchstone": str(touchstone), "touchstone_sha256": _sha(touchstone),
        "convergence": evidence["convergence"], "sweep_type": str(solver.get("sweep_type", "Interpolating")),
        "candidate_sha256": hashlib.sha256(json.dumps(payload["candidate"], sort_keys=True).encode()).hexdigest(),
        "preflight": {k: checked[k] for k in ("report", "warnings")},
    }


def load_receipt(job_id: str, queue_scope: str) -> dict[str, Any]:
    """Receipt of a completed job in the caller's scope, with every hash re-verified from disk."""
    from . import jobs

    job = jobs.get_job(job_id, tool_scope=queue_scope)
    if not job or job["state"] != "completed" or job["kind"] != "planar_candidate":
        raise ValueError("Expected a completed planar_candidate job in the submitting scope")
    path = Path(job["result_path"])
    if _sha(path) != job["result_sha256"]:
        raise ValueError("Job receipt fingerprint mismatch")
    receipt = json.loads(path.read_bytes())
    for kind in ("model", "touchstone"):
        if _sha(Path(receipt[kind])) != receipt[kind + "_sha256"]:
            raise ValueError(f"Archived {kind} differs from the receipt")
    if receipt["candidate_sha256"] != hashlib.sha256(
            json.dumps(job["payload"]["candidate"], sort_keys=True).encode()).hexdigest():
        raise ValueError("Receipt belongs to another candidate")
    return receipt
