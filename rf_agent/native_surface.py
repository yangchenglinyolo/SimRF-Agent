"""Read scalar HFSS surface-plot exports and integrate cuts through quadratic-triangle samples."""

import re
import numpy as np

_SUBTRIANGLES = np.array([[0, 1, 3], [1, 2, 4], [1, 4, 3], [3, 4, 5]])


def read_mesh(path):
    raw = path.read_text("ascii")
    if raw.count("$begin Drawing_") != 1:
        raise ValueError("Expected a single native drawing")

    def numbers(name, dtype):
        match = re.search(r"(?m)^\s*" + name + r"\(([^)]*)\)", raw)
        if not match:
            raise ValueError(f"Missing {name} array")
        data = match[1]
        values = np.fromstring(data, sep=",", dtype=dtype)
        if len(values) != data.count(",") + 1 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name} array")
        return values

    nodes = numbers("Nodes", float).reshape(-1, 3)
    elements = numbers("Elements", int)
    values = numbers("ElemSolution", float)
    count = elements[1]
    if elements[0] != len(nodes) or count <= 0 or values[2] != 6 or len(values) != 3 + 6 * count:
        raise ValueError("Expected six scalar samples per face element")
    faces = elements[2:].reshape(count, 11)
    ids = faces[:, 5:] - 1
    if np.any(faces[:, 4] != 6) or ids.min() < 0 or ids.max() >= len(nodes):
        raise ValueError("Invalid native face topology")
    xyz = nodes[ids[:, _SUBTRIANGLES]].reshape(-1, 3, 3)
    samples = values[3:].reshape(-1, 6)[:, _SUBTRIANGLES].reshape(-1, 3)
    return xyz, samples


def cut(triangles, values, at, window=None):
    """Integrate along the first coordinate, at a fixed second coordinate, in SI lengths."""
    if len(triangles) != len(values):
        raise ValueError("Coordinates and field values differ in length")
    spans = []
    integral = 0j
    for triangle, field in zip(triangles, values):
        offset = triangle[:, 1] - at
        if not offset.min() < 0 < offset.max():
            continue
        intersections = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if offset[i] * offset[j] < 0:
                t = -offset[i] / (offset[j] - offset[i])
                x = triangle[i, 0] + t * (triangle[j, 0] - triangle[i, 0])
                z = field[i] + t * (field[j] - field[i])
                intersections.append((x, z))
        if len(intersections) != 2:
            raise ValueError("Cut crosses a vertex; evaluate both sides of the requested line")
        (x0, z0), (x1, z1) = sorted(intersections, key=lambda pair: pair[0])
        lo, hi = (x0, x1) if window is None else (max(x0, window[0]), min(x1, window[1]))
        if hi <= lo:
            continue
        midpoint = z0 + (z1 - z0) * ((lo + hi) / 2 - x0) / (x1 - x0)
        integral += midpoint * (hi - lo) * 0.001
        spans.append((lo, hi))
    if not spans:
        return None, 0.0
    spans.sort()
    if any(b[0] < a[1] - 1e-7 for a, b in zip(spans, spans[1:])):
        raise ValueError("Cut intersects overlapping faces")
    return integral, sum(hi - lo for lo, hi in spans)


def voltage_calibration(field_v, network_v):
    """Fit the two fixed orientation conventions separately from the terminal residual."""
    if abs(network_v) == 0:
        raise ValueError("Cannot calibrate a zero terminal voltage")
    reversed_line = abs(field_v + network_v) < abs(field_v - network_v)
    oriented = -field_v if reversed_line else field_v
    return {
        "reversed": bool(reversed_line),
        "relative_error": float(abs(oriented - network_v) / abs(network_v)),
    }


def check_sheet_loss(reflected, transmitted, surface_w, voltage_w, incident_w=1.0):
    """Necessary conservation test only; a passing bound alone cannot validate a loss split."""
    inputs = [incident_w, reflected, transmitted, *surface_w, *voltage_w]
    if not np.isfinite(inputs).all() or min(inputs) < 0 or incident_w <= 0:
        raise ValueError("Expected finite nonnegative powers")
    unaccounted = incident_w * (1 - reflected - transmitted)
    return dict(
        port_residual_w=unaccounted,
        surface_integral_w=sum(surface_w),
        voltage_estimate_w=sum(voltage_w),
        exceeds_port_residual=sum(surface_w) > unaccounted + 1e-9,
    )
