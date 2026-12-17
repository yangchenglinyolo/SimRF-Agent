"""Single-Source-of-Truth 2D / multilayer planar geometry compiler (traces, polygons & port-snapping graphs)."""
from __future__ import annotations

import copy
import math
from typing import Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from .ir import (
    CompiledModel,
    PlanarGraphIR,
    PortAnchor,
    coerce_board_mm,
    snap_grid,
)
from .pcells import build_pcell, transform_pcell_geometry


def auto_fill_orthogonal_corners(
    traces: list[dict[str, Any]],
    *,
    board: list[float] | None = None,
) -> list[list[list[float]]]:
    """Synthesize miter-equivalent outer-corner filler polygons where orthogonal traces meet at flat endpoints."""
    endpoints: list[tuple[int, float, tuple[float, float], tuple[float, float]]] = []
    for idx, tr in enumerate(traces):
        pts = [[float(c) for c in p] for p in (tr.get("points") or [])]
        if len(pts) < 2:
            continue
        w = float(tr["width_mm"])
        if w <= 0.0:
            continue
        for end_pt, nxt_pt in ((pts[0], pts[1]), (pts[-1], pts[-2])):
            vx, vy = nxt_pt[0] - end_pt[0], nxt_pt[1] - end_pt[1]
            norm = math.hypot(vx, vy)
            if norm > 1e-9:
                endpoints.append((idx, w, (end_pt[0], end_pt[1]), (vx / norm, vy / norm)))

    board_box = box(*board) if board is not None else None
    fillers: list[list[list[float]]] = []
    seen_keys: set[tuple[int, int, int, int]] = set()
    for a_i in range(len(endpoints)):
        i1, w1, p1, u1 = endpoints[a_i]
        for a_j in range(a_i + 1, len(endpoints)):
            i2, w2, p2, u2 = endpoints[a_j]
            if i1 == i2:
                continue
            if math.hypot(p1[0] - p2[0], p1[1] - p2[1]) > 1e-4:
                continue
            dot = u1[0] * u2[0] + u1[1] * u2[1]
            if abs(dot) >= 1e-3:
                continue
            key = (min(i1, i2), max(i1, i2), round(p1[0] * 1000), round(p1[1] * 1000))
            if key in seen_keys:
                continue
            seen_keys.add(key)

            ov1 = min(0.15, 0.25 * w2)
            ov2 = min(0.15, 0.25 * w1)
            c1_lo, c1_hi = -0.5 * w2, ov1
            c2_lo, c2_hi = -0.5 * w1, ov2
            corners = [
                [p1[0] + c1 * u1[0] + c2 * u2[0], p1[1] + c1 * u1[1] + c2 * u2[1]]
                for c1, c2 in ((c1_lo, c2_lo), (c1_hi, c2_lo), (c1_hi, c2_hi), (c1_lo, c2_hi))
            ]
            poly = Polygon(corners)
            if not poly.is_valid or poly.area <= 1e-6:
                continue
            if board_box is not None:
                poly = board_box.intersection(poly)
                if poly.is_empty or poly.area <= 1e-6:
                    continue
            sub_geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
            for g in sub_geoms:
                if g.area > 1e-6:
                    fillers.append([list(c) for c in g.exterior.coords[:-1]])
    return fillers


def extract_planar_polygons(
    layout: dict[str, Any],
    *,
    board: list[float] | None = None,
) -> list[list[list[float]]]:
    """Single-source polygon extractor from raw polygons, traces (with corner fill), and via pads."""
    if layout.get("rects"):
        raise ValueError("unified_planar_builder expects 'polygons' or 'traces', not 'rects'")
    polys = [list(p) for p in (layout.get("polygons") or [])]
    if polys:
        for idx, p in enumerate(polys):
            if len(p) < 3:
                raise ValueError(f"polygons[{idx}] needs >= 3 vertices")
        return polys
    traces = layout.get("traces") or []
    if not traces:
        raise ValueError("layout requires 'polygons' or 'traces'")
    out: list[list[list[float]]] = []
    for tr in traces:
        pts = tr["points"]
        w = float(tr["width_mm"])
        geom = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2)
        sub_geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        if any(getattr(g, "interiors", None) for g in sub_geoms):
            for i in range(len(pts) - 1):
                seg = LineString([pts[i], pts[i + 1]]).buffer(w / 2.0, cap_style=2, join_style=2)
                out.append([list(c) for c in seg.exterior.coords[:-1]])
        else:
            for g in sub_geoms:
                out.append([list(c) for c in g.exterior.coords[:-1]])
    if layout.get("auto_fill_corners", True):
        out.extend(auto_fill_orthogonal_corners(traces, board=board))
    for v in layout.get("vias") or []:
        pad_d = v.get("pad_mm", v.get("pad_diameter_mm"))
        if pad_d is not None and float(pad_d) > 0.0:
            pad_poly = Point(float(v["x"]), float(v["y"])).buffer(float(pad_d) / 2.0, quad_segs=24)
            out.append([list(c) for c in pad_poly.exterior.coords[:-1]])
    return out


def assemble_planar_copper_geoms(
    layout_args: dict[str, Any],
    *,
    apply_corner_fill: bool = True,
) -> tuple[list[float], list[tuple[str, Any, list[list[float]], float]], Any]:
    """Assemble planar 2D copper polygons (traces + polygons + via pads + orthogonal corner fillers)."""
    board = coerce_board_mm(layout_args["board_mm"], "board_mm")
    named_geoms: list[tuple[str, Any, list[list[float]], float]] = []
    traces = list(layout_args.get("traces") or [])
    for idx, tr in enumerate(traces):
        name = str(tr.get("name", f"trace_{idx}"))
        w = float(tr["width_mm"])
        pts = [[float(c) for c in pt] for pt in tr["points"]]
        if len(pts) < 2 or w <= 0.0:
            continue
        poly = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2)
        sub_geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        if any(getattr(g, "interiors", None) for g in sub_geoms):
            parts = [
                LineString([pts[k], pts[k + 1]]).buffer(w / 2.0, cap_style=2, join_style=2)
                for k in range(len(pts) - 1)
            ]
            poly = unary_union(parts)
        named_geoms.append((name, poly, pts, w))

    for idx, pcoords in enumerate(layout_args.get("polygons") or []):
        poly = Polygon(pcoords)
        if poly.is_valid and poly.area > 1e-6:
            named_geoms.append((f"poly_{idx}", poly, [], 0.0))

    fill_geoms: list[Any] = []
    if apply_corner_fill and traces and layout_args.get("auto_fill_corners", True):
        for fcoords in auto_fill_orthogonal_corners(traces, board=board):
            fp = Polygon(fcoords)
            if fp.is_valid and fp.area > 1e-6:
                fill_geoms.append(fp)

    for vidx, v in enumerate(layout_args.get("vias") or []):
        pad_d = v.get("pad_mm", v.get("pad_diameter_mm"))
        if pad_d is not None and float(pad_d) > 0.0:
            pad = Point(float(v["x"]), float(v["y"])).buffer(float(pad_d) / 2.0, quad_segs=24)
            named_geoms.append((f"via_pad_{vidx}", pad, [], 0.0))

    all_geoms = [g for _, g, _, _ in named_geoms] + fill_geoms
    merged = unary_union(all_geoms) if all_geoms else Polygon()
    return board, named_geoms, merged


def _split_holey_polygon(poly: Polygon) -> list[Polygon]:
    """Recursively split a polygon containing interior rings into disjoint hole-free polygons."""
    if not poly.interiors:
        return [poly] if (poly.is_valid and not poly.is_empty and poly.area > 1e-6) else []
    x0, y0, x1, y1 = poly.bounds
    hx0, hy0, hx1, hy1 = poly.interiors[0].bounds
    if (hx1 - hx0) >= (hy1 - hy0):
        xm = 0.5 * (hx0 + hx1)
        halves = (
            poly.intersection(box(x0 - 1.0, y0 - 1.0, xm, y1 + 1.0)),
            poly.intersection(box(xm, y0 - 1.0, x1 + 1.0, y1 + 1.0)),
        )
    else:
        ym = 0.5 * (hy0 + hy1)
        halves = (
            poly.intersection(box(x0 - 1.0, y0 - 1.0, x1 + 1.0, ym)),
            poly.intersection(box(x0 - 1.0, ym, x1 + 1.0, y1 + 1.0)),
        )
    out: list[Polygon] = []
    for half in halves:
        parts = list(half.geoms) if hasattr(half, "geoms") else [half]
        for pt in parts:
            if isinstance(pt, Polygon) and not pt.is_empty and pt.area > 1e-6:
                out.extend(_split_holey_polygon(pt))
    return out


def _poly_to_coords(poly: Polygon) -> list[list[float]]:
    return [[round(float(x), 6), round(float(y), 6)] for x, y in poly.exterior.coords[:-1]]


def _parse_ref(ref: str) -> tuple[str, str]:
    parts = str(ref).split(".", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Port reference must be '<comp_id>.<port>', got {ref!r}")
    return parts[0], parts[1]


def _cardinal_axis_or_raise(angle_deg: float, ctx: str) -> tuple[str, float]:
    """Return ('X'|'Y', sign) if angle is orthogonal (within 1e-4 deg)."""
    a = angle_deg % 360.0
    if min(abs(a - 0.0), abs(a - 360.0)) < 1e-4:
        return "X", 1.0
    if abs(a - 180.0) < 1e-4:
        return "X", -1.0
    if abs(a - 90.0) < 1e-4:
        return "Y", 1.0
    if abs(a - 270.0) < 1e-4:
        return "Y", -1.0
    raise ValueError(f"Port {ctx} must have cardinal angle (0/90/180/270 deg) for board-edge snap, got {angle_deg}")


def compile_planar_graph(graph: PlanarGraphIR | dict[str, Any]) -> CompiledModel:
    """Compile a declarative port-snapping PlanarGraphIR into exact polygons, ports, resistors, and DRC."""
    ir = graph if isinstance(graph, PlanarGraphIR) else PlanarGraphIR.model_validate(graph)
    if not ir.components:
        raise ValueError("PlanarGraphIR requires >= 1 component")

    comp_map = {c.id: c for c in ir.components}
    if len(comp_map) != len(ir.components):
        raise ValueError("Duplicate component id in PlanarGraphIR")

    local_cells: dict[str, tuple[list[Polygon], dict[str, PortAnchor]]] = {}
    for c in ir.components:
        local_cells[c.id] = build_pcell(c.pcell, c.params, layer=c.layer)

    # Build adjacency graph for BFS topological placement
    adj: dict[str, list[tuple[str, str, str, tuple[float, float]]]] = {c.id: [] for c in ir.components}
    for conn in ir.connections:
        sc, sp = _parse_ref(conn.src)
        dc, dp = _parse_ref(conn.dst)
        if sc not in comp_map or dc not in comp_map:
            raise ValueError(f"Connection {conn.src} -> {conn.dst} references unknown component")
        if sp not in local_cells[sc][1]:
            raise ValueError(f"Unknown port {sp!r} on component {sc!r}")
        if dp not in local_cells[dc][1]:
            raise ValueError(f"Unknown port {dp!r} on component {dc!r}")
        adj[sc].append((sp, dc, dp, conn.offset_mm))
        adj[dc].append((dp, sc, sp, (-conn.offset_mm[0], -conn.offset_mm[1])))

    placed_polys: dict[str, list[Polygon]] = {}
    placed_ports: dict[str, dict[str, PortAnchor]] = {}

    def _place_component(cid: str, dx: float, dy: float, rot_deg: float) -> None:
        l_polys, l_ports = local_cells[cid]
        w_polys, w_ports = transform_pcell_geometry(l_polys, l_ports, dx=dx, dy=dy, rot_deg=rot_deg)
        placed_polys[cid] = w_polys
        placed_ports[cid] = w_ports

    # Place anchored components first (default first component at (0,0,0) if none anchored)
    queue: list[str] = []
    for c in ir.components:
        if c.anchor is not None:
            _place_component(
                c.id,
                float(c.anchor.get("x", 0.0)),
                float(c.anchor.get("y", 0.0)),
                float(c.anchor.get("angle_deg", 0.0)),
            )
            queue.append(c.id)
    if not queue:
        first_id = ir.components[0].id
        _place_component(first_id, 0.0, 0.0, 0.0)
        queue.append(first_id)

    while queue:
        cur = queue.pop(0)
        for sp, nxt, dp, off in adj[cur]:
            s_port = placed_ports[cur][sp]
            l_polys_n, l_ports_n = local_cells[nxt]
            d_local = l_ports_n[dp]
            # Snap dst port onto src port with opposite outward normal (delta 180 deg)
            rot_deg = ((s_port.angle_deg + 180.0) - d_local.angle_deg) % 360.0
            rad = math.radians(rot_deg)
            rx = d_local.x * math.cos(rad) - d_local.y * math.sin(rad)
            ry = d_local.x * math.sin(rad) + d_local.y * math.cos(rad)
            dx = (s_port.x + float(off[0])) - rx
            dy = (s_port.y + float(off[1])) - ry

            if nxt in placed_ports:
                existing_dp = placed_ports[nxt][dp]
                err = math.hypot(existing_dp.x - (s_port.x + float(off[0])), existing_dp.y - (s_port.y + float(off[1])))
                ang_err = abs(((existing_dp.angle_deg - (s_port.angle_deg + 180.0)) + 180.0) % 360.0 - 180.0)
                if err > 0.05 or ang_err > 1.0:
                    raise ValueError(
                        f"Closed-loop port mismatch at {cur}.{sp} <-> {nxt}.{dp}: "
                        f"pos_err={err:.4f} mm, ang_err={ang_err:.2f} deg"
                    )
                continue
            _place_component(nxt, dx, dy, rot_deg)
            queue.append(nxt)

    # Check unconnected islands
    unplaced = [c.id for c in ir.components if c.id not in placed_polys]
    if unplaced:
        raise ValueError(f"Disconnected components without anchor/connection: {unplaced}")

    # Group placed polygons by copper layer
    layer_geoms: dict[str, list[Polygon]] = {}
    for c in ir.components:
        layer_geoms.setdefault(c.layer, []).extend(placed_polys[c.id])

    all_copper_union = unary_union([g for gs in layer_geoms.values() for g in gs])
    minx, miny, maxx, maxy = all_copper_union.bounds

    # Compute or validate board bounds, then translate everything so board starts cleanly at [0, 0, W, H]
    margin = max(2.0, float(ir.board_margin_mm))
    if ir.board_mm is not None:
        raw_board = coerce_board_mm(ir.board_mm, "board_mm")
        shift_x, shift_y = 0.0, 0.0
        board = raw_board
    else:
        # Determine directional margins (keep port-bearing edges snugger only if needed, otherwise uniform margin on Y, minimal extension on X ports)
        port_dirs = set()
        for pb in ir.ports:
            cid, pname = _parse_ref(pb.target)
            ax, sgn = _cardinal_axis_or_raise(placed_ports[cid][pname].angle_deg, pb.name)
            port_dirs.add((ax, sgn))
        pad_x0 = 0.0 if ("X", -1.0) in port_dirs else margin
        pad_x1 = 0.0 if ("X", 1.0) in port_dirs else margin
        pad_y0 = 0.0 if ("Y", -1.0) in port_dirs else margin
        pad_y1 = 0.0 if ("Y", 1.0) in port_dirs else margin
        bx0 = snap_grid(minx - pad_x0, ir.grid_mm)
        by0 = snap_grid(miny - pad_y0, ir.grid_mm)
        bx1 = snap_grid(maxx + pad_x1, ir.grid_mm)
        by1 = snap_grid(maxy + pad_y1, ir.grid_mm)
        # Shift frame so board_mm is [0.0, 0.0, W, H] with non-negative 0.1 mm coordinates
        shift_x, shift_y = -bx0, -by0
        board = [0.0, 0.0, round(bx1 - bx0, 6), round(by1 - by0, 6)]

    # Apply frame shift to all polygons and port anchors
    if abs(shift_x) > 1e-9 or abs(shift_y) > 1e-9:
        from shapely.affinity import translate

        for lname, gs in list(layer_geoms.items()):
            layer_geoms[lname] = [translate(g, xoff=shift_x, yoff=shift_y) for g in gs]
        for cid, pmap in placed_ports.items():
            for pname, pa in list(pmap.items()):
                pmap[pname] = pa.model_copy(
                    update={"x": round(pa.x + shift_x, 6), "y": round(pa.y + shift_y, 6)}
                )

    bx0, by0, bx1, by1 = board
    # Bind external ports & extend feeds flush to board boundary if requested
    legacy_ports: list[dict[str, Any]] = []
    port_anchors: list[PortAnchor] = []
    for pb in ir.ports:
        cid, pname = _parse_ref(pb.target)
        if cid not in placed_ports or pname not in placed_ports[cid]:
            raise ValueError(f"External port {pb.name} targets unknown port {pb.target}")
        pa = placed_ports[cid][pname]
        ax, sgn = _cardinal_axis_or_raise(pa.angle_deg, pb.name)
        px, py = pa.x, pa.y
        if pb.extend_to_board_edge:
            if ax == "X":
                target_x = bx1 if sgn > 0 else bx0
                if (sgn > 0 and target_x > px + 1e-5) or (sgn < 0 and target_x < px - 1e-5):
                    ext_poly = box(min(px, target_x), py - pa.width_mm / 2.0, max(px, target_x), py + pa.width_mm / 2.0)
                    layer_geoms.setdefault(pa.layer, []).append(ext_poly)
                px = target_x
            else:
                target_y = by1 if sgn > 0 else by0
                if (sgn > 0 and target_y > py + 1e-5) or (sgn < 0 and target_y < py - 1e-5):
                    ext_poly = box(px - pa.width_mm / 2.0, min(py, target_y), px + pa.width_mm / 2.0, max(py, target_y))
                    layer_geoms.setdefault(pa.layer, []).append(ext_poly)
                py = target_y
        px_q = round(px, 6)
        py_q = round(py, 6)
        pdict: dict[str, Any] = {
            "name": pb.name,
            "type": pb.port_type,
            "axis": ax,
            "x": px_q,
            "y": py_q,
            "width": round(pa.width_mm, 6),
            "impedance": pb.impedance_ohm,
            "modes": pb.modes,
        }
        if pb.wave_width_mm is not None:
            pdict["wave_width_mm"] = float(pb.wave_width_mm)
        legacy_ports.append(pdict)
        port_anchors.append(
            pa.model_copy(
                update={
                    "name": pb.name,
                    "x": px_q,
                    "y": py_q,
                    "port_type": pb.port_type,
                    "modes": pb.modes,
                    "impedance_ohm": pb.impedance_ohm,
                }
            )
        )

    # Bind resistors across opposing ports with exact overlap_mm copper overlap at both ends
    legacy_resistors: list[dict[str, Any]] = []
    for rb in ir.resistors:
        c1, p1 = _parse_ref(rb.p1)
        c2, p2 = _parse_ref(rb.p2)
        pa1 = placed_ports[c1][p1]
        pa2 = placed_ports[c2][p2]
        ov = float(rb.overlap_mm)
        rw = float(rb.width_mm)
        if abs(pa1.x - pa2.x) <= 0.15:
            # Vertical resistor spanning pa1.y <-> pa2.y
            cx = round(0.5 * (pa1.x + pa2.x), 6)
            ylo, yhi = min(pa1.y, pa2.y) - ov, max(pa1.y, pa2.y) + ov
            r_item: dict[str, Any] = {
                "name": rb.name,
                "axis": "Y",
                "x0": round(cx - rw / 2.0, 6),
                "y0": round(ylo, 6),
                "x1": round(cx + rw / 2.0, 6),
                "y1": round(yhi, 6),
                "resistance_ohm": float(rb.resistance_ohm),
            }
            if rb.smd_package:
                r_item["smd_package"] = str(rb.smd_package).strip().upper()
            legacy_resistors.append(r_item)
        elif abs(pa1.y - pa2.y) <= 0.15:
            cy = round(0.5 * (pa1.y + pa2.y), 6)
            xlo, xhi = min(pa1.x, pa2.x) - ov, max(pa1.x, pa2.x) + ov
            r_item = {
                "name": rb.name,
                "axis": "X",
                "x0": round(xlo, 6),
                "y0": round(cy - rw / 2.0, 6),
                "x1": round(xhi, 6),
                "y1": round(cy + rw / 2.0, 6),
                "resistance_ohm": float(rb.resistance_ohm),
            }
            if rb.smd_package:
                r_item["smd_package"] = str(rb.smd_package).strip().upper()
            legacy_resistors.append(r_item)
        else:
            raise ValueError(f"Resistor {rb.name} endpoints {pa1.x, pa1.y} and {pa2.x, pa2.y} are not collinear")

    # Union polygons per copper layer cleanly, splitting any ring/window polygons into hole-free parts
    layer_polys: dict[str, list[list[list[float]]]] = {}
    layer_areas: dict[str, float] = {}
    for lname, gs in layer_geoms.items():
        from shapely import set_precision as _set_precision

        u = unary_union([_set_precision(g, 1e-6) for g in gs])
        u = _set_precision(u, 1e-6)
        sub = list(u.geoms) if hasattr(u, "geoms") else ([u] if not u.is_empty else [])
        hole_free: list[Polygon] = []
        for p in sub:
            if isinstance(p, Polygon) and p.area > 1e-6:
                p_clean = p if p.is_valid else p.buffer(0)
                if isinstance(p_clean, Polygon):
                    hole_free.extend(_split_holey_polygon(p_clean))
                elif hasattr(p_clean, "geoms"):
                    for pg in p_clean.geoms:
                        if isinstance(pg, Polygon) and pg.area > 1e-6:
                            hole_free.extend(_split_holey_polygon(pg))
        layer_polys[lname] = [_poly_to_coords(p) for p in hole_free if p.is_valid and p.area > 1e-6]
        layer_areas[lname] = round(float(u.area), 6)

    sig_polys = layer_polys.get("SignalCopper") or next(iter(layer_polys.values()), [])
    sub_dict = ir.substrate.model_dump()

    # Translate vias, via_fences, and ground_windows_mm identically with board frame shift
    shifted_vias = []
    for v in ir.vias:
        vc = copy.deepcopy(v)
        if "x" in vc and "y" in vc:
            vc["x"] = round(float(vc["x"]) + shift_x, 6)
            vc["y"] = round(float(vc["y"]) + shift_y, 6)
        shifted_vias.append(vc)

    shifted_fences = []
    for vf in ir.via_fences:
        vfc = copy.deepcopy(vf)
        if "points" in vfc:
            vfc["points"] = [
                [round(float(pt[0]) + shift_x, 6), round(float(pt[1]) + shift_y, 6)]
                for pt in (vfc["points"] or [])
            ]
        shifted_fences.append(vfc)

    shifted_windows = [
        [
            round(float(w[0]) + shift_x, 6),
            round(float(w[1]) + shift_y, 6),
            round(float(w[2]) + shift_x, 6),
            round(float(w[3]) + shift_y, 6),
        ]
        for w in ir.ground_windows_mm
    ]

    legacy_layout: dict[str, Any] = {
        "board_mm": board,
        "substrate": sub_dict,
        "grid_mm": ir.grid_mm,
        "auto_fill_corners": True,
        "polygons": sig_polys,
        "ports": legacy_ports,
    }
    if legacy_resistors:
        legacy_layout["resistors"] = legacy_resistors
    if shifted_vias:
        legacy_layout["vias"] = shifted_vias
    if shifted_fences:
        legacy_layout["via_fences"] = shifted_fences
    if shifted_windows:
        legacy_layout["ground_windows_mm"] = shifted_windows
    if ir.stackup:
        legacy_layout["stackup"] = copy.deepcopy(ir.stackup)
    if ir.allow_em_coupling:
        legacy_layout["allow_em_coupling"] = True
    if ir.attach_sma_connectors:
        legacy_layout["attach_sma_connectors"] = True

    # Expected theoretical volumes
    board_area = (bx1 - bx0) * (by1 - by0)
    t_cu = float(ir.substrate.copper_thickness_mm)
    h_sub = float(ir.substrate.height_mm)
    sig_area = layer_areas.get("SignalCopper", 0.0)
    expected_vols = {
        "Substrate": round(board_area * h_sub, 6),
        "SignalCopper": round(sig_area * t_cu, 6),
        "Ground": round(board_area * t_cu, 6),
    }

    from rf_agent.visual_self_check import audit_planar_polygon_defects
    from .sma_launch import check_sma_port_clearance

    drc = audit_planar_polygon_defects(legacy_layout, grid_mm=ir.grid_mm)
    has_sma_port = bool(ir.attach_sma_connectors) or any(
        str(p.get("type", "lumped")).lower() == "sma" for p in (legacy_layout.get("ports") or [])
    )
    if has_sma_port:
        sma_issues = check_sma_port_clearance(
            legacy_layout.get("ports") or [],
            board,
            attach_all=bool(ir.attach_sma_connectors),
        )
        if sma_issues:
            drc.setdefault("defects", []).extend(sma_issues)
            drc.setdefault("repair_hints", []).append(
                "Increase port pitch (>= 5.8 mm) or board margin for physical 3D SMA edge-launch barrels."
            )
            drc["passed"] = False

    # Topological guard: non-connected PCells on the same layer must not accidentally short or breach 0.2 mm clearance
    from shapely.affinity import translate as _shp_translate

    direct_edges: set[tuple[str, str]] = set()
    neighbors: dict[str, set[str]] = {c.id: set() for c in ir.components}
    for conn in ir.connections:
        sc, _ = _parse_ref(conn.src)
        dc, _ = _parse_ref(conn.dst)
        if sc != dc:
            direct_edges.add((min(sc, dc), max(sc, dc)))
            neighbors.setdefault(sc, set()).add(dc)
            neighbors.setdefault(dc, set()).add(sc)

    comp_union: dict[str, Any] = {}
    for c in ir.components:
        gs = [
            _shp_translate(g, xoff=shift_x, yoff=shift_y) if (abs(shift_x) > 1e-9 or abs(shift_y) > 1e-9) else g
            for g in placed_polys[c.id]
        ]
        comp_union[c.id] = unary_union(gs) if gs else Polygon()

    topo_defects: list[str] = []
    topo_hints: list[str] = []
    topo_marks: list[dict[str, Any]] = []
    n_existing = len(drc.get("marks") or [])
    for idx_a in range(len(ir.components)):
        ca = ir.components[idx_a]
        for idx_b in range(idx_a + 1, len(ir.components)):
            cb = ir.components[idx_b]
            if ca.layer != cb.layer:
                continue
            pair = (min(ca.id, cb.id), max(ca.id, cb.id))
            if pair in direct_edges:
                continue
            ga, gb = comp_union[ca.id], comp_union[cb.id]
            if ga.is_empty or gb.is_empty:
                continue
            inter = ga.intersection(gb)
            if float(inter.area) > 1e-4 or float(inter.length) > 0.05:
                code = f"unintended_pcell_short:{ca.id}<->{cb.id}"
                hint = (
                    f"Non-connected PCells {ca.id} and {cb.id} touch/overlap "
                    f"(area={float(inter.area):.3f}mm2, edge={float(inter.length):.3f}mm); "
                    "increase spacing or re-route to eliminate accidental short/loop."
                )
                cpt = inter.centroid
                mid = f"M{n_existing + len(topo_marks) + 1}"
                topo_defects.append(code)
                topo_hints.append(f"[{mid}] {hint}")
                topo_marks.append({
                    "mark_id": mid,
                    "status": "FAIL",
                    "category": "topology_short",
                    "label": f"{ca.id}<->{cb.id}",
                    "center_mm": [round(float(cpt.x), 3), round(float(cpt.y), 3)],
                    "window_mm": 6.0,
                    "bbox_mm": [round(float(v), 4) for v in inter.bounds] if not inter.is_empty else None,
                    "repair_hint": hint,
                })
            elif not (neighbors.get(ca.id, set()) & neighbors.get(cb.id, set())):
                dist = float(ga.distance(gb))
                if 0.0 < dist < 0.2 - 1e-6:
                    code = f"pcell_clearance_violation:{ca.id}<->{cb.id}"
                    hint = (
                        f"Non-adjacent PCells {ca.id} and {cb.id} are only {dist:.3f}mm apart "
                        "(<0.20mm fabrication clearance)."
                    )
                    mid = f"M{n_existing + len(topo_marks) + 1}"
                    ca_pt = ga.centroid
                    topo_defects.append(code)
                    topo_hints.append(f"[{mid}] {hint}")
                    topo_marks.append({
                        "mark_id": mid,
                        "status": "FAIL",
                        "category": "pcell_clearance",
                        "label": f"{ca.id}<->{cb.id}",
                        "center_mm": [round(float(ca_pt.x), 3), round(float(ca_pt.y), 3)],
                        "window_mm": 6.0,
                        "bbox_mm": None,
                        "repair_hint": hint,
                    })

    if topo_defects:
        drc.setdefault("defects", []).extend(topo_defects)
        drc.setdefault("repair_hints", []).extend(topo_hints)
        drc.setdefault("marks", []).extend(topo_marks)
        drc["passed"] = False

    via_fence_audits: list[dict[str, Any]] = []
    if shifted_fences:
        from rf_agent.devices_v4.unified_planar_builder import expand_via_fences

        sig_geoms = [Polygon(c) for c in sig_polys]
        sig_union = unary_union(sig_geoms) if sig_geoms else Polygon()
        win_geoms = [box(*w) for w in shifted_windows]
        win_union = unary_union(win_geoms) if win_geoms else None
        _, via_fence_audits = expand_via_fences(
            shifted_fences, board, {"SignalCopper": sig_union}, ground_windows={"Ground": win_union}
        )
        for aud in via_fence_audits:
            if aud.get("role") == "siw_wall" and not aud.get("siw_leakage_ok", True):
                code = f"siw_leakage_violation:{aud.get('name', 'siw_wall')}"
                hint = (
                    f"SIW fence {aud.get('name')} fails leakage guard "
                    f"(pitch/d={aud.get('pitch_to_diameter')}, pitch/lambda_g={aud.get('pitch_to_lambda_g')}); "
                    "keep pitch <= 2.0*drill and <= 0.1*lambda_g."
                )
                drc.setdefault("defects", []).append(code)
                drc.setdefault("repair_hints", []).append(hint)
                drc["passed"] = False

    return CompiledModel(
        kind="multilayer" if ir.stackup else "planar_graph",
        board_mm=board,
        layer_polygons=layer_polys,
        layer_areas_mm2=layer_areas,
        expected_volumes_mm3=expected_vols,
        port_anchors=port_anchors,
        resistors=legacy_resistors,
        vias=shifted_vias,
        via_fence_audits=via_fence_audits,
        ground_windows_mm=shifted_windows,
        legacy_layout=legacy_layout,
        drc_summary=drc,
    )


def compile_legacy_planar_layout(layout: dict[str, Any]) -> CompiledModel:
    """Compile a legacy traces/polygons/multilayer dict through the same single-source polygon/volume pipeline."""
    board = coerce_board_mm(layout["board_mm"], "board_mm")
    bx0, by0, bx1, by1 = board
    board_area = (bx1 - bx0) * (by1 - by0)
    sub = dict(layout.get("substrate") or {})
    t_cu = float(sub.get("copper_thickness_mm", 0.035))
    h_sub = float(sub.get("height_mm", 0.762))

    if layout.get("stackup"):
        stack = layout["stackup"]
        layer_polys: dict[str, list[list[list[float]]]] = {}
        layer_areas: dict[str, float] = {}
        for cl in stack.get("copper_layers") or []:
            lname = str(cl["name"])
            if str(cl.get("role", "signal")).lower() == "ground":
                wins = [box(*coerce_board_mm(w, f"{lname}.win")) for w in (cl.get("windows_mm") or [])]
                g = box(*board).difference(unary_union(wins)) if wins else box(*board)
                sub_g = list(g.geoms) if hasattr(g, "geoms") else [g]
                layer_polys[lname] = [_poly_to_coords(p) for p in sub_g if p.area > 1e-6]
                layer_areas[lname] = round(float(g.area), 6)
            else:
                ps = extract_planar_polygons(cl, board=board)
                layer_polys[lname] = ps
                layer_areas[lname] = round(float(unary_union([Polygon(p) for p in ps]).area), 6)
        kind = "multilayer"
    else:
        ps = extract_planar_polygons(layout, board=board)
        sig_u = unary_union([Polygon(p) for p in ps])
        layer_polys = {"SignalCopper": ps}
        layer_areas = {"SignalCopper": round(float(sig_u.area), 6)}
        kind = "planar_legacy"

    port_anchors = [
        PortAnchor(
            name=str(p.get("name", f"P{i+1}")),
            x=float(p["x"]),
            y=float(p["y"]),
            angle_deg=0.0,
            width_mm=float(p["width"]),
            port_type=str(p.get("type", "lumped")).lower(),  # type: ignore[arg-type]
            modes=int(p.get("modes", 1)),
            impedance_ohm=float(p.get("impedance", 50.0)),
        )
        for i, p in enumerate(layout.get("ports") or [])
    ]
    from rf_agent.visual_self_check import audit_planar_polygon_defects

    drc = audit_planar_polygon_defects(layout) if not layout.get("stackup") else {"passed": True, "defects": []}
    return CompiledModel(
        kind=kind,  # type: ignore[arg-type]
        board_mm=board,
        layer_polygons=layer_polys,
        layer_areas_mm2=layer_areas,
        expected_volumes_mm3={
            "Substrate": round(board_area * h_sub, 6),
            **{f"{k}": round(v * t_cu, 6) for k, v in layer_areas.items()},
        },
        port_anchors=port_anchors,
        resistors=list(layout.get("resistors") or []),
        vias=list(layout.get("vias") or []),
        ground_windows_mm=list(layout.get("ground_windows_mm") or []),
        legacy_layout=copy.deepcopy(layout),
        drc_summary=drc,
    )
