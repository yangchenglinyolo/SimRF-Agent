"""General 2.5D microstrip layout-to-circuit extraction, discontinuities, and Space Mapping calibration."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from .coupled_line import _eeff_single, _z0_single
from .evidence_reliability import parse_touchstone
from .rf_metrics import evaluate_s_bands

_C_MM_GHZ = 299.792458
_CIRCUIT_DISCLAIMER = "电路级预测，未经 HFSS 验证"
_EXTRAP_DISCLAIMER = "外推预测，未经 HFSS 验证"


def _effective_u(u: float, er: float, copper_mm: float, h_mm: float) -> float:
    if copper_mm <= 0.0:
        return max(u, 1e-4)
    t_over_h = copper_mm / h_mm
    arg = math.sqrt(6.517 * max(u, 1e-4))
    coth_sq = (1.0 / math.tanh(min(arg, 20.0))) ** 2
    du1 = (t_over_h / math.pi) * math.log(1.0 + 4.0 * math.e / (t_over_h * coth_sq))
    du = 0.5 * du1 * (1.0 + 1.0 / math.cosh(math.sqrt(max(er - 1.0, 0.0))))
    return max(u + du, 1e-4)


def _kj_eps_eff(u: float, er: float, freq_ghz: float, h_mm: float, eeff0: float) -> float:
    fn = max(float(freq_ghz), 0.0) * (float(h_mm) / 10.0)  # f[GHz] * h[cm]
    if fn <= 1e-12:
        return eeff0
    p1 = (
        0.27488
        + (0.6315 + 0.525 / ((1.0 + 0.157 * fn) ** 20)) * u
        - 0.065683 * math.exp(-8.7513 * u)
    )
    p2 = 0.33622 * (1.0 - math.exp(-0.03442 * er))
    p3 = 0.0363 * math.exp(-4.6 * u) * (1.0 - math.exp(-((fn / 3.87) ** 4.97)))
    p4 = 1.0 + 2.751 * (1.0 - math.exp(-((er / 15.916) ** 8)))
    p = max(0.0, p1 * p2 * (((0.1844 + p3 * p4) * 10.0 * fn) ** 1.5763))
    return float(er - (er - eeff0) / (1.0 + p))


def _open_end_dl(u: float, er: float, h_mm: float, eeff: float) -> float:
    xi1 = (
        0.434907
        * ((eeff ** 0.81 + 0.26) / max(eeff ** 0.81 - 0.189, 1e-6))
        * ((u ** 0.8544 + 0.236) / (u ** 0.8544 + 0.87))
    )
    xi2 = 1.0 + (u ** 0.371) / (2.358 * er + 1.0)
    xi3 = 1.0 + (0.5274 * math.atan(0.084 * (u ** (1.9413 / xi2)))) / (eeff ** 0.9236)
    xi4 = 1.0 + 0.0377 * math.atan(0.067 * (u ** 1.456)) * (6.0 - 5.0 * math.exp(0.036 * (1.0 - er)))
    xi5 = 1.0 - 0.218 * math.exp(-7.5 * u)
    return float(max(0.0, h_mm * xi1 * xi3 * xi5 / max(xi4, 1e-9)))


def _tline_static(w_mm: float, sub: dict[str, float]) -> dict[str, float]:
    er = float(sub.get("er", 3.66))
    h_mm = float(sub.get("h_mm", sub.get("height_mm", 0.762)))
    cu_mm = float(sub.get("copper_mm", sub.get("copper_thickness_mm", sub.get("t_mm", 0.035))))
    u_raw = max(float(w_mm) / h_mm, 0.05)
    u_eff = _effective_u(u_raw, er, cu_mm, h_mm)
    eeff0 = float(_eeff_single(u_eff, er))
    z0 = float(_z0_single(u_eff, er))
    return {"u_raw": u_raw, "z0": z0, "eeff0": eeff0}


def infer_element_box(elem: dict[str, Any], default_w: float = 0.4) -> tuple[float, float, float, float, str]:
    """Extract (x0, y0, x1, y1, axis) cleanly supporting standard and shorthand element layouts."""
    w = float(elem.get("width_mm", elem.get("pad_width_mm", default_w)))
    if all(k in elem for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = float(elem["x0"]), float(elem["y0"]), float(elem["x1"]), float(elem["y1"])
        if abs(y0 - y1) < 1e-7 and abs(x0 - x1) > 1e-7:
            return min(x0, x1), y0 - w / 2.0, max(x0, x1), y0 + w / 2.0, "X"
        if abs(x0 - x1) < 1e-7 and abs(y0 - y1) > 1e-7:
            return x0 - w / 2.0, min(y0, y1), x0 + w / 2.0, max(y0, y1), "Y"
        if abs(x1 - x0) > 1e-7 and abs(y1 - y0) > 1e-7:
            axis = str(elem.get("axis") or ("X" if abs(x1 - x0) >= abs(y1 - y0) else "Y")).upper()
            return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), axis
        raise ValueError(f"Degenerate zero-length lumped element: {elem.get('name')}")
    if "x" in elem and "y0" in elem and "y1" in elem:
        x, y0, y1 = float(elem["x"]), float(elem["y0"]), float(elem["y1"])
        return x - w / 2.0, min(y0, y1), x + w / 2.0, max(y0, y1), "Y"
    if "y" in elem and "x0" in elem and "x1" in elem:
        y, x0, x1 = float(elem["y"]), float(elem["x0"]), float(elem["x1"])
        return min(x0, x1), y - w / 2.0, max(x0, x1), y + w / 2.0, "X"
    pts = elem.get("ends") or ([elem["p1"], elem["p2"]] if ("p1" in elem and "p2" in elem) else [])
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        return infer_element_box({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "width_mm": w, "axis": elem.get("axis")})
    raise ValueError(f"Lumped element missing geometry bounds: {elem.get('name')}")


def _dist_pt_to_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float, float, float]:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay), 0.0, ax, ay
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy), t, qx, qy


def _seg_intersect_2d(
    a1: tuple[float, float], a2: tuple[float, float], b1: tuple[float, float], b2: tuple[float, float]
) -> tuple[float, float] | None:
    x1, y1 = a1; x2, y2 = a2
    x3, y3 = b1; x4, y4 = b2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 0.02 <= t <= 0.98 and 0.02 <= u <= 0.98:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def _parse_lumped_values(elem: dict[str, Any], is_resistor: bool) -> dict[str, float]:
    out: dict[str, float] = {}
    r_val = elem.get("ohm", elem.get("r_ohm", elem.get("value_ohm", elem.get("resistance", elem.get("resistance_ohm")))))
    l_nh = elem.get("nH", elem.get("ind_nh", elem.get("l_nh", elem.get("value_nh"))))
    if l_nh is None and "inductance" in elem:
        l_nh = float(elem["inductance"]) * 1e9
    c_pf = elem.get("pF", elem.get("cap_pf", elem.get("c_pf", elem.get("value_pf"))))
    if c_pf is None and "capacitance" in elem:
        c_pf = float(elem["capacitance"]) * 1e12
    if is_resistor:
        if r_val is not None and float(r_val) > 0.0:
            out["ohm"] = float(r_val)
        return out
    if r_val is not None and float(r_val) > 0.0:
        out["ohm"] = float(r_val)
    if l_nh is not None and float(l_nh) > 0.0:
        out["nH"] = float(l_nh)
    if c_pf is not None and float(c_pf) > 0.0:
        out["pF"] = float(c_pf)
    rlc_type = str(elem.get("rlc_type", "Serial")).lower()
    out["parallel"] = 1.0 if rlc_type in ("parallel", "shunt", "parallel_rlc") else 0.0
    return out


def _port_sort_key(port: dict[str, Any]) -> tuple[int, str]:
    name = str(port.get("name", "P99"))
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 99, name)


def extract_layout_network(
    geometry: dict[str, Any],
    substrate: dict[str, Any] | None = None,
    *,
    freq_ref_ghz: float = 3.5,
) -> dict[str, Any]:
    """Convert planar trace/port/via/lumped JSON into a 2.5D microstrip + discontinuity graph."""
    sub = dict(substrate or {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035})
    er = float(sub.get("er", 3.66))
    h_mm = float(sub.get("h_mm", sub.get("height_mm", 0.762)))
    tand = float(sub.get("tand", 0.0037))

    raw_traces = list(geometry.get("traces") or [])
    ports_raw = sorted(list(geometry.get("ports") or []), key=_port_sort_key)
    vias_raw = list(geometry.get("vias") or [])
    resistors_raw = list(geometry.get("resistors") or [])
    lc_raw = list(geometry.get("lc") or []) + list(geometry.get("components") or [])
    if not raw_traces or len(ports_raw) < 2:
        raise ValueError("Layout requires traces and >=2 ports")

    # 1. Elementary straight trace segments & buffered top copper
    raw_segs: list[dict[str, Any]] = []
    trace_polys = []
    for t_idx, tr in enumerate(raw_traces):
        tname = str(tr.get("name", f"trace_{t_idx}"))
        w = float(tr["width_mm"])
        pts = [(float(p[0]), float(p[1])) for p in tr["points"]]
        trace_polys.append(LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2))
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-4:
                raw_segs.append({"trace_name": tname, "width_mm": w, "p0": p0, "p1": p1})
    for v in vias_raw:
        pad_d = float(v.get("pad_diameter_mm", v.get("pad_mm", v.get("drill_mm", 0.3))))
        trace_polys.append(Point(float(v["x"]), float(v["y"])).buffer(pad_d / 2.0, quad_segs=16))
    cu = unary_union(trace_polys)
    cu_islands = list(cu.geoms) if hasattr(cu, "geoms") else [cu]

    # 2. Collect candidate junction split anchors (endpoints, ports, vias, lumped pads, crossings)
    anchors: list[tuple[float, float]] = []
    for s in raw_segs:
        anchors.append(s["p0"])
        anchors.append(s["p1"])
    for p in ports_raw:
        anchors.append((float(p["x"]), float(p["y"])))
    for v in vias_raw:
        anchors.append((float(v["x"]), float(v["y"])))

    lumped_specs: list[dict[str, Any]] = []
    res_overlap_warnings: list[dict[str, Any]] = []
    for is_res, arr in ((True, resistors_raw), (False, lc_raw)):
        for elem in arr:
            vals = _parse_lumped_values(elem, is_res)
            if not vals or (is_res and "ohm" not in vals):
                continue
            try:
                x0, y0, x1, y1, axis = infer_element_box(elem)
            except ValueError:
                continue
            body = box(x0, y0, x1, y1)
            ov = cu.intersection(body)
            ov_geoms = [
                g for g in (list(ov.geoms) if hasattr(ov, "geoms") else [ov])
                if not g.is_empty and g.area > 1e-7
            ]
            if len(ov_geoms) < 2:
                continue
            exposed_frac = float(body.difference(cu).area) / max(float(body.area), 1e-9)
            lname = str(elem.get("name", "lumped"))
            if is_res and exposed_frac < 0.65:
                res_overlap_warnings.append({
                    "code": "RESISTOR_COPPER_OVERLAP",
                    "target": lname,
                    "exposed_frac": round(exposed_frac, 3),
                    "message": (
                        f"Resistor {lname} exposed_frac={exposed_frac:.3f} (<0.65): HFSS shorts overlapped copper, "
                        f"scaling R_eff ~ {exposed_frac:.2f}x R_nom; shorten sheet across gap with ~0.1-0.2 mm pad overlap."
                    ),
                })
            # Sort bridged pads deterministically along axis and pick two outer pad centroids.
            ov_geoms.sort(key=lambda g: g.centroid.x if axis == "X" else g.centroid.y)
            c0 = (float(ov_geoms[0].centroid.x), float(ov_geoms[0].centroid.y))
            c1 = (float(ov_geoms[-1].centroid.x), float(ov_geoms[-1].centroid.y))
            anchors.extend([c0, c1])
            gap_span = max(0.2, float((x1 - x0) if axis == "X" else (y1 - y0)) * 0.4)
            lumped_specs.append({
                "name": lname,
                "is_resistor": is_res,
                "vals": vals,
                "c0": c0,
                "c1": c1,
                "l_pad_nh": min(0.35, max(0.04, 0.14 * gap_span)),
                "exposed_frac": round(exposed_frac, 4),
            })

    for i in range(len(raw_segs)):
        for j in range(i + 1, len(raw_segs)):
            xp = _seg_intersect_2d(raw_segs[i]["p0"], raw_segs[i]["p1"], raw_segs[j]["p0"], raw_segs[j]["p1"])
            if xp is not None:
                anchors.append(xp)

    # 3. Split segments at interior anchor projections
    split_segs: list[dict[str, Any]] = []
    for s in raw_segs:
        ax, ay = s["p0"]
        bx, by = s["p1"]
        seg_len = math.hypot(bx - ax, by - ay)
        tol = max(0.14, s["width_mm"] * 0.52 + 0.08)
        ts = [0.0, 1.0]
        for px, py in anchors:
            d, t, _, _ = _dist_pt_to_seg(px, py, ax, ay, bx, by)
            if d <= tol and 0.05 < t * seg_len < seg_len - 0.05:
                ts.append(t)
        ts.sort()
        dedup_t = [ts[0]]
        for t in ts[1:]:
            if (t - dedup_t[-1]) * seg_len > 0.05:
                dedup_t.append(t)
        if dedup_t[-1] < 1.0 - 1e-6:
            dedup_t[-1] = 1.0
        for u0, u1 in zip(dedup_t[:-1], dedup_t[1:]):
            q0 = (ax + u0 * (bx - ax), ay + u0 * (by - ay))
            q1 = (ax + u1 * (bx - ax), ay + u1 * (by - ay))
            l_mm = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
            if l_mm > 0.04:
                split_segs.append({
                    "trace_name": s["trace_name"],
                    "width_mm": s["width_mm"],
                    "p0": q0,
                    "p1": q1,
                    "length_phys_mm": l_mm,
                })

    # 4. Canonical node clustering (+ copper-touch collapse)
    nodes_xy: list[tuple[float, float]] = []

    def get_or_add_node(pt: tuple[float, float], merge_r: float = 0.12) -> int:
        best_i = -1
        best_d = merge_r
        for ni, nxy in enumerate(nodes_xy):
            d = math.hypot(pt[0] - nxy[0], pt[1] - nxy[1])
            if d <= best_d:
                best_d = d
                best_i = ni
        if best_i >= 0:
            return best_i
        nodes_xy.append((round(pt[0], 5), round(pt[1], 5)))
        return len(nodes_xy) - 1

    # Seed node table with segment endpoints first
    for s in split_segs:
        s["n0"] = get_or_add_node(s["p0"], 0.10)
        s["n1"] = get_or_add_node(s["p1"], 0.10)

    # Collapse any segment end that lands inside another segment's width envelope onto its projection node
    uf = list(range(len(nodes_xy)))

    def uf_find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def uf_union(a: int, b: int) -> None:
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            uf[rb] = ra

    for sa in split_segs:
        for end_k in ("0", "1"):
            ni = sa["n" + end_k]
            px, py = sa["p" + end_k]
            for sb in split_segs:
                if sb is sa:
                    continue
                d, t, _, _ = _dist_pt_to_seg(px, py, sb["p0"][0], sb["p0"][1], sb["p1"][0], sb["p1"][1])
                if d <= max(0.14, sb["width_mm"] * 0.52 + 0.08):
                    target = sb["n0"] if t <= 0.5 else sb["n1"]
                    # Pick closer endpoint
                    d0 = math.hypot(px - sb["p0"][0], py - sb["p0"][1])
                    d1 = math.hypot(px - sb["p1"][0], py - sb["p1"][1])
                    target = sb["n0"] if d0 <= d1 else sb["n1"]
                    if min(d0, d1) <= sb["width_mm"] * 0.55 + 0.12:
                        uf_union(ni, target)

    # Re-index nodes canonically after copper-touch collapse, reserving nodes 0..n_ports-1 for P1..Pn
    n_ports = len(ports_raw)
    port_raw_nodes: list[int] = []
    for p in ports_raw:
        px, py = float(p["x"]), float(p["y"])
        best_n = min(range(len(nodes_xy)), key=lambda ni: math.hypot(nodes_xy[ni][0] - px, nodes_xy[ni][1] - py))
        port_raw_nodes.append(uf_find(best_n))

    canon_map: dict[int, str] = {}
    for p_idx, rn in enumerate(port_raw_nodes):
        canon_map[rn] = str(p_idx + 1)

    internal_counter = n_ports + 1
    for ni in range(len(nodes_xy)):
        rn = uf_find(ni)
        if rn not in canon_map:
            canon_map[rn] = f"N{internal_counter}"
            internal_counter += 1

    # Assign final node labels and filter zero-length self-loops
    edges: list[dict[str, Any]] = []
    node_edges: dict[str, list[int]] = {}
    for s in split_segs:
        a_lbl = canon_map[uf_find(s["n0"])]
        b_lbl = canon_map[uf_find(s["n1"])]
        if a_lbl == b_lbl:
            continue
        stat = _tline_static(s["width_mm"], sub)
        e_idx = len(edges)
        ux = (s["p1"][0] - s["p0"][0]) / s["length_phys_mm"]
        uy = (s["p1"][1] - s["p0"][1]) / s["length_phys_mm"]
        edges.append({
            "idx": e_idx,
            "trace_name": s["trace_name"],
            "width_mm": round(s["width_mm"], 4),
            "n0": a_lbl,
            "n1": b_lbl,
            "p0": s["p0"],
            "p1": s["p1"],
            "dir": (ux, uy),
            "length_phys_mm": s["length_phys_mm"],
            "dl_corr_mm": 0.0,
            "has_junction": False,
            **stat,
        })
        node_edges.setdefault(a_lbl, []).append(e_idx)
        node_edges.setdefault(b_lbl, []).append(e_idx)

    # Track coordinates of canonical nodes for via/lumped lookup
    canon_xy: dict[str, tuple[float, float]] = {}
    for ni, xy in enumerate(nodes_xy):
        lbl = canon_map[uf_find(ni)]
        canon_xy.setdefault(lbl, xy)

    # 5. Map vias & lumped elements
    shunt_caps: list[dict[str, Any]] = []
    vias_out: list[dict[str, Any]] = []
    via_nodes: set[str] = set()
    for v in vias_raw:
        vx, vy = float(v["x"]), float(v["y"])
        drill = float(v.get("drill_mm", v.get("pad_diameter_mm", v.get("pad_mm", 0.3))))
        lbl = min(canon_xy, key=lambda k: math.hypot(canon_xy[k][0] - vx, canon_xy[k][1] - vy))
        via_nodes.add(lbl)
        l_via_nh = max(0.02, 0.2 * h_mm * (math.log(max(4.0 * h_mm / max(drill, 0.08), 1.05)) + 1.0))
        vias_out.append({"node": lbl, "nH": l_via_nh, "drill_mm": drill})

    lumped_out: list[dict[str, Any]] = []
    lumped_nodes: set[str] = set()
    for ls in lumped_specs:
        c0, c1 = ls["c0"], ls["c1"]
        n0 = min(canon_xy, key=lambda k: math.hypot(canon_xy[k][0] - c0[0], canon_xy[k][1] - c0[1]))
        n1 = min(canon_xy, key=lambda k: math.hypot(canon_xy[k][0] - c1[0], canon_xy[k][1] - c1[1]))
        if n0 == n1:
            # Pick distinct nearest node for c1 if possible
            alts = sorted(canon_xy, key=lambda k: math.hypot(canon_xy[k][0] - c1[0], canon_xy[k][1] - c1[1]))
            n1 = next((a for a in alts if a != n0), n0)
        if n0 == n1:
            continue
        lumped_nodes.add(n0)
        lumped_nodes.add(n1)
        lumped_out.append({
            "name": ls["name"],
            "is_resistor": ls["is_resistor"],
            "n0": n0,
            "n1": n1,
            "vals": ls["vals"],
            "l_pad_nh": ls["l_pad_nh"],
            "exposed_frac": ls.get("exposed_frac", 1.0),
        })

    # 6. Apply 2.5D microstrip discontinuities cleanly by node degree
    port_labels = {str(i) for i in range(1, n_ports + 1)}
    n_open_ends = 0
    n_bends = 0
    n_tjunctions = 0
    n_steps = 0

    for lbl, eids in node_edges.items():
        deg = len(eids)
        if deg == 1:
            if lbl not in port_labels and lbl not in via_nodes and lbl not in lumped_nodes:
                ed = edges[eids[0]]
                dl = _open_end_dl(ed["u_raw"], er, h_mm, ed["eeff0"])
                ed["dl_corr_mm"] += dl
                n_open_ends += 1
        elif deg == 2:
            e0, e1 = edges[eids[0]], edges[eids[1]]
            # Outward unit vectors away from node lbl
            v0 = e0["dir"] if e0["n0"] == lbl else (-e0["dir"][0], -e0["dir"][1])
            v1 = e1["dir"] if e1["n0"] == lbl else (-e1["dir"][0], -e1["dir"][1])
            dot = max(-1.0, min(1.0, v0[0] * v1[0] + v0[1] * v1[1]))
            if abs(dot) < 0.5:
                # 90-deg microstrip bend: electrical shortening + shunt bend capacitance
                w_avg = 0.5 * (e0["width_mm"] + e1["width_mm"])
                dl_b = 0.22 * w_avg
                e0["dl_corr_mm"] -= 0.5 * dl_b
                e1["dl_corr_mm"] -= 0.5 * dl_b
                e0["has_junction"] = True
                e1["has_junction"] = True
                u_avg = max(w_avg / h_mm, 0.1)
                cb_pf = min(0.18, max(0.005, 0.001 * h_mm * ((14.0 * er + 12.5) * u_avg - (1.83 * er - 2.25)) / math.sqrt(u_avg)))
                shunt_caps.append({"node": lbl, "pF": cb_pf, "kind": "bend"})
                n_bends += 1
            elif abs(e0["width_mm"] - e1["width_mm"]) > 0.08:
                # Step-in-width discontinuity
                w_big, w_sm = max(e0["width_mm"], e1["width_mm"]), min(e0["width_mm"], e1["width_mm"])
                ratio = w_big / max(w_sm, 0.1)
                c_step = min(0.14, max(0.003, 0.015 * h_mm * math.log(max(ratio, 1.05)) * math.sqrt(er)))
                shunt_caps.append({"node": lbl, "pF": c_step, "kind": "step"})
                e0["has_junction"] = True
                e1["has_junction"] = True
                n_steps += 1
        elif deg >= 3:
            # T-junction / Cross-junction reference-plane shortening + mild shunt capacitance
            vecs = []
            widths = []
            for eid in eids:
                ed = edges[eid]
                v = ed["dir"] if ed["n0"] == lbl else (-ed["dir"][0], -ed["dir"][1])
                vecs.append(v)
                widths.append(ed["width_mm"])
            w_max = max(widths)
            for k, eid in enumerate(eids):
                ed = edges[eid]
                # Count how many neighbors are nearly collinear with edge k
                col_count = sum(
                    1 for j in range(len(eids)) if j != k and abs(vecs[k][0] * vecs[j][0] + vecs[k][1] * vecs[j][1]) > 0.85
                )
                w_other = max([widths[j] for j in range(len(eids)) if j != k] or [w_max])
                dl_t = (0.12 * w_other) if col_count > 0 else (0.30 * w_max)
                ed["dl_corr_mm"] -= dl_t
                ed["has_junction"] = True
            c_t = min(0.16, max(0.01, 0.018 * w_max * min(widths) * math.sqrt(er) / max(h_mm, 0.25)))
            shunt_caps.append({"node": lbl, "pF": c_t, "kind": "tee"})
            n_tjunctions += 1

    # Build general trace functional groups separating core circuit edges from board-edge port launches.
    by_group: dict[tuple[float, bool], list[dict[str, Any]]] = {}
    for ed in edges:
        is_port_lead = (ed["n0"] in port_labels) or (ed["n1"] in port_labels)
        by_group.setdefault((ed["width_mm"], is_port_lead), []).append(ed)
    width_groups = []
    # Core groups (is_port_lead=False) strictly precede pure port leads in priority!
    for (w_val, is_pl), eds in sorted(by_group.items(), key=lambda kv: (kv[0][1], -sum(e["length_phys_mm"] for e in kv[1]))):
        width_groups.append({
            "width_mm": w_val,
            "is_port_lead": is_pl,
            "z0_ohm": round(eds[0]["z0"], 2),
            "trace_names": sorted({e["trace_name"] for e in eds}),
            "edge_indices": [e["idx"] for e in eds],
            "total_length_mm": round(sum(e["length_phys_mm"] for e in eds), 2),
        })

    # Verify EM proximity across copper islands just in case (adds gentle coupling capacitance if two islands <= 0.6 mm? Keep Y nodal exact)
    return {
        "n_ports": n_ports,
        "substrate": {"er": er, "tand": tand, "h_mm": h_mm, "copper_mm": float(sub.get("copper_mm", sub.get("copper_thickness_mm", sub.get("t_mm", 0.035))))},
        "edges": edges,
        "shunt_caps": shunt_caps,
        "vias": vias_out,
        "lumped": lumped_out,
        "resistor_overlap_warnings": res_overlap_warnings,
        "width_groups": width_groups,
        "n_copper_islands": len(cu_islands),
        "discontinuity_summary": {
            "n_segments": len(edges),
            "n_open_ends": n_open_ends,
            "n_bends": n_bends,
            "n_steps": n_steps,
            "n_tjunctions": n_tjunctions,
            "n_vias": len(vias_out),
            "n_lumped": len(lumped_out),
        },
    }


def _add_two(Y: np.ndarray, a: int, b: int, y_sub: np.ndarray) -> None:
    Y[a, a] += y_sub[0, 0]; Y[a, b] += y_sub[0, 1]
    Y[b, a] += y_sub[1, 0]; Y[b, b] += y_sub[1, 1]


def solve_25d_s_matrix(
    net: dict[str, Any],
    freqs_ghz: np.ndarray,
    *,
    z_ref: float = 50.0,
    calib: dict[str, float] | None = None,
    group_overrides: dict[int, dict[str, float]] | None = None,
    custom_groups: list[dict[str, Any]] | None = None,
    resistor_override_ohm: float | None = None,
    resistor_overrides: dict[str, float] | None = None,
) -> np.ndarray:
    """Solve dispersive 2.5D nodal network Y->S across freqs_ghz."""
    cal = calib or {}
    l_scale = float(cal.get("length_scale", 1.0))
    j_dl = float(cal.get("junction_dl_mm", 0.0))
    z_scale = float(cal.get("z0_scale", 1.0))
    r_scale = float(cal.get("r_scale", 1.0))
    ov = group_overrides or {}

    # Pre-map edge index -> group override
    active_groups = custom_groups if custom_groups is not None else net["width_groups"]
    edge_ov: dict[int, dict[str, float]] = {}
    for g_idx, wg in enumerate(active_groups):
        if g_idx in ov:
            for e_i in wg["edge_indices"]:
                edge_ov[e_i] = ov[g_idx]

    sub = net["substrate"]
    er, tand, h_mm, cu_mm = sub["er"], sub["tand"], sub["h_mm"], sub["copper_mm"]
    n_ports = net["n_ports"]

    node_map: dict[str, int] = {str(i): i - 1 for i in range(1, n_ports + 1)}
    for lst_k, keys in (("edges", ("n0", "n1")), ("shunt_caps", ("node",)), ("vias", ("node",)), ("lumped", ("n0", "n1"))):
        for item in net[lst_k]:
            for k in keys:
                lbl = str(item[k])
                if lbl != "0" and lbl not in node_map:
                    node_map[lbl] = len(node_map)
    n_nodes = len(node_map)

    # Precompute edge geometry + quasi-static params under any group width override
    edge_pre: list[tuple[int, int, float, float, float, float, float]] = []
    for ed in net["edges"]:
        eov = edge_ov.get(ed["idx"])
        if eov and "width_mm" in eov:
            w_use = float(eov["width_mm"])
            st = _tline_static(w_use, sub)
            u_raw, z0_0, eeff0 = st["u_raw"], st["z0"], st["eeff0"]
        else:
            w_use, u_raw, z0_0, eeff0 = ed["width_mm"], ed["u_raw"], ed["z0"], ed["eeff0"]
        l_base = max(0.12, ed["length_phys_mm"] + ed["dl_corr_mm"])
        if eov and "length_scale" in eov:
            l_base *= float(eov["length_scale"])
        l_eff = max(0.10, l_scale * l_base + (j_dl if ed["has_junction"] else 0.0))
        z0 = max(8.0, z_scale * z0_0)
        edge_pre.append((node_map[ed["n0"]], node_map[ed["n1"]], w_use, u_raw, z0, eeff0, l_eff))

    s_out = np.zeros((len(freqs_ghz), n_ports, n_ports), dtype=np.complex128)
    eye_p = np.eye(n_ports, dtype=np.complex128)

    for fi, fg in enumerate(freqs_ghz):
        f = float(fg)
        w = 2.0 * math.pi * f * 1e9
        Y = np.zeros((n_nodes, n_nodes), dtype=np.complex128)

        rs = math.sqrt(math.pi * max(f, 1e-6) * 1e9 * 4e-7 * math.pi / 5.8e7)
        for i1, i2, w_use, u_raw, z0, eeff0, l_eff in edge_pre:
            eeff_f = _kj_eps_eff(u_raw, er, f, h_mm, eeff0)
            beta_l = 2.0 * math.pi * f * math.sqrt(eeff_f) * l_eff / _C_MM_GHZ
            alpha_d = (
                8.685889638
                * (math.pi * f / _C_MM_GHZ)
                * (er * (eeff_f - 1.0) * tand)
                / max((er - 1.0) * math.sqrt(eeff_f), 1e-9)
            )
            alpha_c = 8.685889638 * rs / max(z0 * w_use, 1e-6)
            alpha_l = max(1e-7, (alpha_d + alpha_c) * l_eff / 8.685889638)
            gl = complex(alpha_l, beta_l)
            csch = 1.0 / np.sinh(gl)
            coth = np.cosh(gl) * csch
            y0 = 1.0 / z0
            _add_two(Y, i1, i2, np.array([[y0 * coth, -y0 * csch], [-y0 * csch, y0 * coth]]))

        for sc in net["shunt_caps"]:
            ni = node_map[sc["node"]]
            Y[ni, ni] += complex(0.0, w * float(sc["pF"]) * 1e-12)

        for v in net["vias"]:
            ni = node_map[v["node"]]
            Y[ni, ni] += 1.0 / complex(0.02, w * float(v["nH"]) * 1e-9)

        for lp in net["lumped"]:
            i1, i2 = node_map[lp["n0"]], node_map[lp["n1"]]
            vals = lp["vals"]
            l_pad_h = float(lp["l_pad_nh"]) * 1e-9
            if lp["is_resistor"]:
                rov = resistor_overrides or {}
                if lp["name"] in rov:
                    base_r = float(rov[lp["name"]])
                elif resistor_override_ohm is not None:
                    base_r = float(resistor_override_ohm)
                else:
                    base_r = float(vals["ohm"])
                eff_factor = max(0.20, min(1.0, float(lp.get("exposed_frac", 1.0))))
                r_ohms = base_r * eff_factor * r_scale
                y_val = 1.0 / complex(max(r_ohms, 1e-6), w * l_pad_h)
            else:
                r = float(vals.get("ohm", 0.0))
                ind_h = float(vals.get("nH", 0.0)) * 1e-9
                cap_f = float(vals.get("pF", 0.0)) * 1e-12
                if vals.get("parallel", 0.0) > 0.5:
                    g = (1.0 / r) if r > 0 else 0.0
                    b = (w * cap_f if cap_f > 0 else 0.0) - (1.0 / (w * ind_h) if ind_h > 0 else 0.0)
                    y_core = complex(g, b)
                    y_val = 1.0 / (complex(0.0, w * l_pad_h) + 1.0 / (y_core if abs(y_core) > 1e-15 else 1e-15))
                else:
                    x = (w * ind_h if ind_h > 0 else 0.0) - (1.0 / (w * cap_f) if cap_f > 0 else 0.0) + w * l_pad_h
                    y_val = 1.0 / complex(max(r, 1e-9), x)
            Y[i1, i1] += y_val
            Y[i2, i2] += y_val
            Y[i1, i2] -= y_val
            Y[i2, i1] -= y_val

        if n_nodes > n_ports:
            y_pp = Y[:n_ports, :n_ports]
            y_pi = Y[:n_ports, n_ports:]
            y_ip = Y[n_ports:, :n_ports]
            y_ii = Y[n_ports:, n_ports:]
            if float(np.linalg.cond(y_ii)) > 1e12:
                raise ValueError(f"Singular internal node in extracted 2.5D layout network at {f} GHz")
            y_port = y_pp - y_pi @ np.linalg.solve(y_ii, y_ip)
        else:
            y_port = Y

        denom = eye_p + z_ref * y_port
        if float(np.linalg.cond(denom)) > 1e12:
            raise ValueError(f"Ill-conditioned 2.5D port conversion at {f} GHz")
        s_out[fi] = np.linalg.solve(denom, eye_p - z_ref * y_port)

    return s_out


def _needs_branch_split(bands: list[dict[str, Any]], explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    if len(bands or []) >= 2:
        return True
    for raw_b in bands or []:
        merged = dict(raw_b)
        if isinstance(raw_b.get("gates"), dict):
            merged.update(raw_b["gates"])
        if abs(float(merged.get("ratio_target_db", 0.0))) >= 0.5:
            return True
    return False


def _resolve_tunable_specs(
    net: dict[str, Any],
    *,
    max_groups: int = 5,
    split_by_trace: bool = False,
) -> list[dict[str, Any]]:
    """Select tunable core functional trace groups, optionally splitting per trace name."""
    port_labels = {str(i) for i in range(1, int(net["n_ports"]) + 1)}
    if not split_by_trace:
        groups = list(net["width_groups"])
        core = [g for g in groups if not g.get("is_port_lead")]
        return (core if core else groups)[:max_groups]

    by_trace: dict[tuple[float, str, bool], list[dict[str, Any]]] = {}
    for ed in net["edges"]:
        is_pl = (ed["n0"] in port_labels) or (ed["n1"] in port_labels)
        by_trace.setdefault((ed["width_mm"], ed["trace_name"], is_pl), []).append(ed)

    built: list[dict[str, Any]] = []
    for (w_val, tname, is_pl), eds in sorted(
        by_trace.items(), key=lambda kv: (kv[0][2], -sum(e["length_phys_mm"] for e in kv[1]), kv[0][1])
    ):
        built.append({
            "width_mm": w_val,
            "is_port_lead": is_pl,
            "z0_ohm": round(eds[0]["z0"], 2),
            "trace_names": [tname],
            "edge_indices": [e["idx"] for e in eds],
            "total_length_mm": round(sum(e["length_phys_mm"] for e in eds), 2),
        })
    core = [g for g in built if not g["is_port_lead"]]
    chosen = core if core else built
    return chosen[:max_groups]


def _balanced_margin_score(ev: dict[str, Any]) -> float:
    wm = ev.get("worst_norm_margin")
    if wm is None:
        rl = [float(b["worst_rl_all_ports_db"]) for b in (ev.get("bands") or []) if b.get("worst_rl_all_ports_db") is not None]
        return -max(rl) if rl else -99.0
    b_margins = [float(b["worst_norm_margin"]) for b in (ev.get("bands") or []) if b.get("worst_norm_margin") is not None]
    mean_b = (sum(b_margins) / len(b_margins)) if b_margins else float(wm)
    return float(wm) + 0.015 * mean_b


def _optimize_25d_layout(
    net: dict[str, Any],
    f_opt: np.ndarray,
    f_full: np.ndarray,
    bands: list[dict[str, Any]],
    *,
    z_ref: float = 50.0,
    calib: dict[str, float] | None = None,
    tunable_specs: list[dict[str, Any]],
    max_evals: int = 45,
    tune_widths: bool = True,
    tune_lengths: bool = True,
    tune_resistors: bool = True,
    max_resistors: int = 4,
) -> tuple[dict[int, dict[str, float]], dict[str, float], dict[str, Any], int, list[dict[str, Any]]]:
    """Bounded coordinate descent on 2.5D groups (0.1 mm width grid, length scale, resistors)."""
    cur_ov: dict[int, dict[str, float]] = {
        gi: {"length_scale": 1.0, "width_mm": float(wg["width_mm"])}
        for gi, wg in enumerate(tunable_specs)
    }
    orig_res_map: dict[str, float] = {lp["name"]: float(lp["vals"]["ohm"]) for lp in net["lumped"] if lp["is_resistor"]}
    cur_res_map: dict[str, float] = dict(orig_res_map)

    def eval_score(ov_map: dict[int, dict[str, float]], res_map: dict[str, float]) -> float:
        s_m = solve_25d_s_matrix(
            net, f_opt, z_ref=z_ref, calib=calib,
            group_overrides=ov_map, custom_groups=tunable_specs, resistor_overrides=res_map,
        )
        ev = evaluate_s_bands(f_opt, s_m, bands)
        return _balanced_margin_score(ev)

    best_score = eval_score(cur_ov, cur_res_map)
    evals_used = 0
    for _pass in range(2):
        improved = False
        for gi, wg in enumerate(tunable_specs):
            if evals_used >= max_evals:
                break
            if tune_widths:
                for d_w in (0.1, -0.1, 0.2, -0.2):
                    if evals_used >= max_evals:
                        break
                    cand_w = round(cur_ov[gi]["width_mm"] + d_w, 1)
                    if cand_w < 0.2 - 1e-9 or cand_w > 6.0:
                        continue
                    tov = {k: dict(v) for k, v in cur_ov.items()}
                    tov[gi]["width_mm"] = cand_w
                    try:
                        sc = eval_score(tov, cur_res_map)
                        evals_used += 1
                    except ValueError:
                        continue
                    if sc > best_score + 1e-4:
                        best_score, cur_ov, improved = sc, tov, True
            if tune_lengths:
                for ls_cand in (0.94, 0.97, 1.03, 1.06):
                    if evals_used >= max_evals:
                        break
                    tov = {k: dict(v) for k, v in cur_ov.items()}
                    tov[gi]["length_scale"] = round(cur_ov[gi]["length_scale"] * ls_cand, 4)
                    if not 0.80 <= tov[gi]["length_scale"] <= 1.25:
                        continue
                    try:
                        sc = eval_score(tov, cur_res_map)
                        evals_used += 1
                    except ValueError:
                        continue
                    if sc > best_score + 1e-4:
                        best_score, cur_ov, improved = sc, tov, True
        if tune_resistors:
            for rname in list(cur_res_map)[:max_resistors]:
                if evals_used >= max_evals:
                    break
                for r_fac in (0.85, 0.92, 1.08, 1.15):
                    if evals_used >= max_evals:
                        break
                    cand_r = round(cur_res_map[rname] * r_fac, 1)
                    if cand_r < 10.0 or cand_r > 1000.0:
                        continue
                    cand_rmap = dict(cur_res_map)
                    cand_rmap[rname] = cand_r
                    try:
                        sc = eval_score(cur_ov, cand_rmap)
                        evals_used += 1
                    except ValueError:
                        continue
                    if sc > best_score + 1e-4:
                        best_score, cur_res_map, improved = sc, cand_rmap, True
        if not improved:
            break

    s_final = solve_25d_s_matrix(
        net, f_full, z_ref=z_ref, calib=calib,
        group_overrides=cur_ov, custom_groups=tunable_specs, resistor_overrides=cur_res_map,
    )
    ev_final = evaluate_s_bands(f_full, s_final, bands)

    adjustments: list[dict[str, Any]] = []
    for gi, mod in cur_ov.items():
        wg = tunable_specs[gi]
        dw = round(mod["width_mm"] - wg["width_mm"], 2)
        dl_pct = round((mod["length_scale"] - 1.0) * 100.0, 1)
        if abs(dw) >= 0.05 or abs(dl_pct) >= 1.0:
            approx_dl_mm = round(round((wg["total_length_mm"] * (mod["length_scale"] - 1.0)) / 0.1) * 0.1, 2)
            adjustments.append({
                "trace_names": wg["trace_names"][:4],
                "current_width_mm": wg["width_mm"],
                "suggested_width_mm": mod["width_mm"],
                "length_delta_pct": dl_pct,
                "approx_total_dl_mm": approx_dl_mm,
            })
    for rname, orig_r in orig_res_map.items():
        new_r = cur_res_map.get(rname, orig_r)
        if abs(new_r - orig_r) >= 1.0:
            adjustments.append({
                "resistor": rname,
                "current_ohm": round(orig_r, 1),
                "suggested_ohm": round(new_r, 1),
            })

    return cur_ov, cur_res_map, ev_final, evals_used, adjustments


def simulate_layout_25d(args: dict[str, Any]) -> dict[str, Any]:
    """Extract 2.5D microstrip+discontinuity model from layout JSON, evaluate bands, and optionally optimize."""
    geom = args["geometry"]
    sub = dict(args.get("substrate") or {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035})
    z_ref = float(args.get("z_ref_ohm", 50.0))
    if "freqs_ghz" in args:
        freqs = np.array([float(v) for v in args["freqs_ghz"]], dtype=float)
    else:
        freqs = np.linspace(float(args["start_ghz"]), float(args["stop_ghz"]), int(args.get("points", 101)))
    if len(freqs) > 1001:
        raise ValueError("frequency sample count must be <= 1001")
    bands = list(args.get("bands") or [])

    net = extract_layout_network(geom, sub, freq_ref_ghz=float(np.mean(freqs)))
    s_mats = solve_25d_s_matrix(net, freqs, z_ref=z_ref)
    ev = evaluate_s_bands(freqs, s_mats, bands)

    opt_raw = args.get("optimize")
    opt_res: dict[str, Any] | None = None
    if opt_raw:
        opt_cfg = opt_raw if isinstance(opt_raw, dict) else {}
        max_evals = min(50, max(5, int(opt_cfg.get("max_evals", 45))))
        max_groups = min(6, max(1, int(opt_cfg.get("max_groups", 5))))
        split_trace = _needs_branch_split(bands, opt_cfg.get("split_by_trace"))
        tunable_specs = _resolve_tunable_specs(net, max_groups=max_groups, split_by_trace=split_trace)
        f_opt_idx = _select_cal_indices(freqs, bands, max_pts=25)
        f_opt = freqs[f_opt_idx]
        _, _, ev_opt, evals_used, adjustments = _optimize_25d_layout(
            net, f_opt, freqs, bands,
            z_ref=z_ref,
            calib=None,
            tunable_specs=tunable_specs,
            max_evals=max_evals,
            tune_widths=bool(opt_cfg.get("tune_widths", True)),
            tune_lengths=bool(opt_cfg.get("tune_lengths", True)),
            tune_resistors=bool(opt_cfg.get("tune_resistors", True)),
        )
        opt_res = {
            "status": "CANDIDATE",
            "disclaimer": _CIRCUIT_DISCLAIMER,
            "evals_used": evals_used,
            "tuned_groups_count": len(tunable_specs),
            "initial_worst_norm_margin": ev["worst_norm_margin"],
            "optimized_worst_norm_margin": ev_opt["worst_norm_margin"],
            "optimized_circuit_passed": ev_opt["all_passed"],
            "optimized_worst_gate_name": ev_opt["worst_gate_name"],
            "optimized_band_margins": {
                b["name"]: b["worst_norm_margin"] for b in ev_opt["bands"] if b.get("worst_norm_margin") is not None
            },
            "recommended_adjustments": adjustments[:6],
            "optimized_bands": ev_opt["bands"],
        }

    out: dict[str, Any] = {
        "status": "CANDIDATE",
        "mode": "layout_25d",
        "disclaimer": _CIRCUIT_DISCLAIMER,
        "circuit_passed": ev["all_passed"],
        "gates_passed": ev["gates_passed"],
        "total_gates": ev["total_gates"],
        "worst_norm_margin": ev["worst_norm_margin"],
        "worst_gate_name": ev["worst_gate_name"],
        "bands": ev["bands"],
        "passivity": ev["passivity"],
        "reciprocity": ev["reciprocity"],
        "discontinuity_summary": net["discontinuity_summary"],
        "resistor_overlap_warnings": list(net.get("resistor_overlap_warnings") or []),
        "width_groups": [
            {"group_idx": i, "width_mm": g["width_mm"], "z0_ohm": g["z0_ohm"], "trace_names": g["trace_names"][:4]}
            for i, g in enumerate(net["width_groups"][:6])
        ],
        "unmodeled_warnings": [
            "2.5D extracted circuit includes KJ dispersion, bend/T/step/open-end discontinuities, pad & via inductance, but omits inter-branch radiative coupling & finite ground box resonances",
            *[f"{w['code']}({w['target']}): {w['message']}" for w in (net.get("resistor_overlap_warnings") or [])],
        ],
    }
    if opt_res is not None:
        out["optimize_result"] = opt_res
        if len(json.dumps(out, ensure_ascii=False)) > 3950:
            for b in out["bands"]:
                b.pop("gates", None)
        if len(json.dumps(out, ensure_ascii=False)) > 3950:
            for b in out["optimize_result"].get("optimized_bands", []):
                b.pop("gates", None)
        if len(json.dumps(out, ensure_ascii=False)) > 3950:
            out["optimize_result"].pop("optimized_bands", None)
    return out


def _select_cal_indices(freqs: np.ndarray, bands: list[dict[str, Any]], max_pts: int = 33) -> np.ndarray:
    idxs = set(int(i) for i in np.linspace(0, len(freqs) - 1, min(len(freqs), 13), dtype=int))
    for b in bands or []:
        lo, hi = (float(b["band_ghz"][0]), float(b["band_ghz"][1])) if "band_ghz" in b else (float(b["f_min_ghz"]), float(b["f_max_ghz"]))
        bidx = np.where((freqs >= lo - 1e-9) & (freqs <= hi + 1e-9))[0]
        if len(bidx) > 0:
            idxs.add(int(bidx[0]))
            idxs.add(int(bidx[-1]))
            for j in np.linspace(0, len(bidx) - 1, min(len(bidx), 7), dtype=int):
                idxs.add(int(bidx[j]))
        # Include immediate band skirts (+/- 0.25 GHz) for transition slope accuracy
        sidx = np.where((freqs >= lo - 0.25) & (freqs <= hi + 0.25))[0]
        if len(sidx) > 0:
            idxs.add(int(sidx[0]))
            idxs.add(int(sidx[-1]))
    arr = np.array(sorted(idxs), dtype=int)
    if len(arr) > max_pts:
        arr = arr[np.linspace(0, len(arr) - 1, max_pts, dtype=int)]
    return arr


def _coord_fit_space_mapping(
    net: dict[str, Any],
    freqs_cal: np.ndarray,
    s_hfss_cal: np.ndarray,
    *,
    bands: list[dict[str, Any]],
    has_res: bool,
    max_evals: int = 60,
) -> tuple[dict[str, float], float, float, int]:
    """Fit global physical Space-Mapping parameters minimizing complex S RMS + band margin error."""
    specs = [
        ("length_scale", 0.85, 1.15, 0.005, 1.0),
        ("junction_dl_mm", -1.2, 1.2, 0.05, 0.0),
        ("z0_scale", 0.88, 1.12, 0.01, 1.0),
    ]
    if has_res:
        specs.append(("r_scale", 0.80, 1.25, 0.02, 1.0))

    has_band_pts = False
    for b in bands or []:
        lo, hi = (float(b["band_ghz"][0]), float(b["band_ghz"][1])) if "band_ghz" in b else (float(b["f_min_ghz"]), float(b["f_max_ghz"]))
        if np.any((freqs_cal >= lo - 1e-9) & (freqs_cal <= hi + 1e-9)):
            has_band_pts = True
            break
    hfss_m = evaluate_s_bands(freqs_cal, s_hfss_cal, bands)["worst_norm_margin"] if (bands and has_band_pts) else None

    def obj_vec(vec: list[float]) -> tuple[float, float] | None:
        cal = {sp[0]: val for sp, val in zip(specs, vec)}
        try:
            s_25 = solve_25d_s_matrix(net, freqs_cal, calib=cal)
        except ValueError:
            return None
        diff = s_25 - s_hfss_cal
        rms = float(math.sqrt(float(np.mean(np.real(diff * np.conj(diff))))))
        loss = rms
        if hfss_m is not None:
            m_25 = evaluate_s_bands(freqs_cal, s_25, bands)["worst_norm_margin"]
            if m_25 is not None:
                loss += 0.04 * min(abs(float(m_25) - float(hfss_m)), 15.0)
        return loss, rms

    memo: dict[tuple[float, ...], tuple[float, float]] = {}
    evals = 0

    def eval_pt(vec: list[float]) -> tuple[float, float] | None:
        nonlocal evals
        key = tuple(round(v, 5) for v in vec)
        if key in memo:
            return memo[key]
        if evals >= max_evals:
            return None
        r = obj_vec(vec)
        evals += 1
        if r is not None:
            memo[key] = r
        return r

    cur = [sp[4] for sp in specs]
    res0 = eval_pt(cur)
    if res0 is None:
        return {sp[0]: sp[4] for sp in specs}, 99.0, 99.0, evals
    best_loss, best_rms = res0
    rms_before = res0[1]

    for frac in (0.18, 0.06, 0.0):
        if evals >= max_evals:
            break
        improved = True
        while improved and evals < max_evals:
            improved = False
            for idx, (nm, lo, hi, step, _) in enumerate(specs):
                if evals >= max_evals:
                    break
                delta = step if frac == 0.0 else max(step, round(((hi - lo) * frac) / step) * step)
                best_cand, best_cand_loss, best_cand_rms = None, best_loss, best_rms
                for d in (delta, -delta):
                    if evals >= max_evals:
                        break
                    tv = max(lo, min(hi, round((cur[idx] + d) / step) * step))
                    if abs(tv - cur[idx]) <= 1e-8:
                        continue
                    tvec = list(cur)
                    tvec[idx] = tv
                    res = eval_pt(tvec)
                    if res is not None and res[0] < best_cand_loss - 1e-5:
                        best_cand_loss, best_cand_rms = res
                        best_cand = tvec
                if best_cand is not None:
                    cur = best_cand
                    best_loss, best_rms = best_cand_loss, best_cand_rms
                    improved = True

    cal_hat = {sp[0]: round(val, 5) for sp, val in zip(specs, cur)}
    return cal_hat, rms_before, best_rms, evals


def calibrate_from_hfss(
    geometry: dict[str, Any],
    ts_or_path: dict[str, Any] | str,
    bands: list[dict[str, Any]],
    *,
    substrate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibrate extracted 2.5D surrogate against real HFSS Touchstone and suggest grid edits."""
    ts = parse_touchstone(ts_or_path) if not isinstance(ts_or_path, dict) else ts_or_path
    freqs = np.asarray(ts["freqs_ghz"], dtype=float)
    s_raw = np.asarray(ts["S"], dtype=np.complex128)
    # Canonicalize ports if port_map_raw / port_names present
    from .general_rf_tools import _canonicalize_ports
    s_hfss, _ = _canonicalize_ports({"S": s_raw, "port_map_raw": ts.get("port_map_raw"), "port_names": ts.get("port_names")})
    if len(freqs) >= 2 and np.any(np.diff(freqs) <= 0):
        order = np.argsort(freqs)
        freqs = freqs[order]
        s_hfss = s_hfss[order]

    try:
        net = extract_layout_network(geometry, substrate, freq_ref_ghz=float(np.mean(freqs)))
    except Exception as exc:
        return {
            "status": "CANDIDATE",
            "disclaimer": _EXTRAP_DISCLAIMER,
            "surrogate_fit_quality": "UNAVAILABLE",
            "reason": f"Layout network extraction unavailable ({exc!s})",
        }

    if net["n_ports"] != int(s_hfss.shape[1]):
        return {
            "status": "CANDIDATE",
            "disclaimer": _EXTRAP_DISCLAIMER,
            "surrogate_fit_quality": "UNAVAILABLE",
            "reason": f"Port count mismatch: geometry {net['n_ports']} vs Touchstone {s_hfss.shape[1]}",
        }

    cal_idx = _select_cal_indices(freqs, bands, max_pts=33)
    freqs_cal = freqs[cal_idx]
    s_hfss_cal = s_hfss[cal_idx]
    has_res = any(lp["is_resistor"] for lp in net["lumped"])

    cal_hat, rms_before, rms_after, pe_evals = _coord_fit_space_mapping(
        net, freqs_cal, s_hfss_cal, bands=bands, has_res=has_res, max_evals=60
    )
    quality = "GOOD" if rms_after < 0.08 else ("MODERATE" if rms_after < 0.16 else "LOW")

    # Also build evaluation grid inside declared bands only (for calibrated optimization)
    band_idx_set = set()
    for b in bands or []:
        lo, hi = (float(b["band_ghz"][0]), float(b["band_ghz"][1])) if "band_ghz" in b else (float(b["f_min_ghz"]), float(b["f_max_ghz"]))
        bidx = np.where((freqs >= lo - 1e-9) & (freqs <= hi + 1e-9))[0]
        if len(bidx) > 0:
            band_idx_set.add(int(bidx[0]))
            band_idx_set.add(int(bidx[-1]))
            for j in np.linspace(0, len(bidx) - 1, min(len(bidx), 11), dtype=int):
                band_idx_set.add(int(bidx[j]))
    f_opt = freqs[sorted(band_idx_set)] if band_idx_set else freqs_cal

    ev_base_cal = evaluate_s_bands(
        f_opt, solve_25d_s_matrix(net, f_opt, calib=cal_hat), bands
    )
    base_margin = ev_base_cal["worst_norm_margin"]

    # Select up to 5 core functional trace groups (splitting per trace name for unequal/dual-band tasks)
    split_trace = _needs_branch_split(bands)
    tunable_specs = _resolve_tunable_specs(net, max_groups=5, split_by_trace=split_trace)
    sensitivities: list[dict[str, Any]] = []
    base_ov: dict[int, dict[str, float]] = {
        gi: {"length_scale": 1.0, "width_mm": float(wg["width_mm"])}
        for gi, wg in enumerate(tunable_specs)
    }
    orig_res_map: dict[str, float] = {lp["name"]: float(lp["vals"]["ohm"]) for lp in net["lumped"] if lp["is_resistor"]}

    # Sensitivity scan on width (+/- 0.1 mm) and length (+/- 4%)
    if base_margin is not None:
        for gi, wg in enumerate(tunable_specs):
            for label, mod in (("width+0.1mm", {"width_mm": round(wg["width_mm"] + 0.1, 1)}),
                               ("len-4pct", {"length_scale": 0.96}),
                               ("len+4pct", {"length_scale": 1.04})):
                tov = {k: dict(v) for k, v in base_ov.items()}
                tov[gi].update(mod)
                try:
                    s_sens = solve_25d_s_matrix(
                        net, f_opt, calib=cal_hat, group_overrides=tov,
                        custom_groups=tunable_specs, resistor_overrides=orig_res_map,
                    )
                    m_sens = evaluate_s_bands(f_opt, s_sens, bands)["worst_norm_margin"]
                    if m_sens is None:
                        continue
                    dm = round(float(m_sens) - float(base_margin), 3)
                except ValueError:
                    continue
                sensitivities.append({
                    "group": f"{wg['trace_names'][0]}({wg['width_mm']}mm)",
                    "perturbation": label,
                    "delta_norm_margin": dm,
                })
        sensitivities.sort(key=lambda s: abs(s["delta_norm_margin"]), reverse=True)

    _, _, ev_opt, sm_evals, adjustments = _optimize_25d_layout(
        net, f_opt, f_opt, bands,
        calib=cal_hat,
        tunable_specs=tunable_specs,
        max_evals=48,
        max_resistors=4,
    )
    best_m = float(ev_opt["worst_norm_margin"]) if ev_opt["worst_norm_margin"] is not None else -99.0
    cal_band_margins = {
        b["name"]: b["worst_norm_margin"] for b in ev_opt["bands"] if b.get("worst_norm_margin") is not None
    }

    l_shift_pct = round((cal_hat.get("length_scale", 1.0) - 1.0) * 100.0, 2)
    z_shift_pct = round((cal_hat.get("z0_scale", 1.0) - 1.0) * 100.0, 2)
    summary = (
        f"Space-mapping fit {quality} (complex S RMS {rms_before:.3f} -> {rms_after:.3f}): "
        f"3D HFSS effective elec. length shifted by {l_shift_pct:+.1f}% (junction dl {cal_hat.get('junction_dl_mm', 0.0):+.2f} mm), "
        f"effective Z0 by {z_shift_pct:+.1f}%."
    )

    return {
        "status": "CANDIDATE",
        "disclaimer": _EXTRAP_DISCLAIMER,
        "surrogate_fit_quality": quality,
        "surrogate_fit": {
            "rms_before": round(rms_before, 4),
            "rms_after": round(rms_after, 4),
            "pe_evals": pe_evals,
            "sm_opt_evals": sm_evals,
            **cal_hat,
        },
        "physical_summary": summary,
        "calibrated_margin_current": round(float(base_margin), 4) if base_margin is not None else None,
        "calibrated_margin_optimized": round(best_m, 4) if base_margin is not None else None,
        "calibrated_band_margins": cal_band_margins,
        "recommended_adjustments": adjustments[:6],
        "top_gate_sensitivities": sensitivities[:4],
        "geometry_warnings": list(net.get("resistor_overlap_warnings") or []),
    }
