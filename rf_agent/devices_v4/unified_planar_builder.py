"""Unified planar & multilayer 3D HFSS builder: windows, via fences, stripline, volume conservation & wave ports."""
from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

_C_MM_GHZ = 299.792458
H_SUB_DEFAULT_MM = 0.762
T_CU_DEFAULT_MM = 0.035
AIR_PAD_MM = 40.0
VOL_REL_TOL = 1e-3


def _mm(v: float) -> str:
    return f"{float(v):.6f}mm"


def _rect4(v: Any, what: str) -> list[float]:
    if isinstance(v, (list, tuple)) and len(v) == 2 and not any(isinstance(x, (list, tuple)) for x in v):
        r = [0.0, 0.0, float(v[0]), float(v[1])]
    elif isinstance(v, (list, tuple)) and len(v) == 4 and not any(isinstance(x, (list, tuple)) for x in v):
        r = [float(x) for x in v]
    else:
        raise ValueError(f"{what} must be [xmin, ymin, xmax, ymax] or [w, h], got {v!r}")
    if not (r[2] > r[0] and r[3] > r[1]):
        raise ValueError(f"{what} needs xmax > xmin and ymax > ymin, got {r}")
    return r


def _style(obj: Any, role: str) -> None:
    try:
        from rf_agent.devices_v4.parametric_hfss_v4 import _set_style  # type: ignore
        _set_style(obj, role)
    except Exception:
        pass


def _auto_fill_orthogonal_corners(
    traces: list[dict[str, Any]],
    *,
    board: list[float] | None = None,
) -> list[list[list[float]]]:
    """Synthesize miter-equivalent outer-corner filler polygons where orthogonal traces meet at flat endpoints."""
    from rf_agent.modeling.compiler_2d import auto_fill_orthogonal_corners

    return auto_fill_orthogonal_corners(traces, board=board)


def _extract_polygons(layout: dict[str, Any], *, board: list[float] | None = None) -> list[list[list[float]]]:
    from rf_agent.modeling.compiler_2d import extract_planar_polygons

    return extract_planar_polygons(layout, board=board)


def _extract_windows(layout: dict[str, Any], board: list[float]) -> tuple[list[list[float]], float]:
    raw_wins: list[Any] = []
    if layout.get("ground_window_mm") is not None:
        raw_wins.append(layout["ground_window_mm"])
    if layout.get("ground_windows_mm"):
        raw_wins.extend(layout["ground_windows_mm"])
    if layout.get("windows_mm"):
        raw_wins.extend(layout["windows_mm"])
    windows = [_rect4(w, f"ground_windows[{i}]") for i, w in enumerate(raw_wins)]
    bx0, by0, bx1, by1 = board
    for w in windows:
        if not (bx0 < w[0] and w[2] < bx1 and by0 < w[1] and w[3] < by1):
            raise ValueError(f"ground window {w} must lie strictly inside board_mm {board}")
    win_area = float(unary_union([box(*w) for w in windows]).area) if windows else 0.0
    return windows, win_area


def _via_outer_radius(v: dict[str, Any]) -> float:
    return float(v["drill_mm"]) / 2.0 if "drill_mm" in v else float(v["radius"])


def expand_via_fences(
    via_fences: list[dict[str, Any]] | None,
    board: list[float],
    signal_geoms: dict[str, Any] | None = None,
    layer_z_spans: dict[str, float] | None = None,
    ground_windows: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand declarative via_fences into explicit via dicts and validate pitch, clearance, and SIW limits."""
    if not via_fences:
        return [], []
    bx0, by0, bx1, by1 = board
    sig_map = signal_geoms or {}
    gwin_map = ground_windows or {}
    vias_out: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []

    for fidx, fence in enumerate(via_fences):
        fname = str(fence.get("name", f"Fence_{fidx:02d}"))
        if not fname.isascii():
            raise ValueError(f"Via fence name {fname!r} must be ASCII")
        pitch = float(fence["pitch_mm"])
        ro = _via_outer_radius(fence)
        drill = 2.0 * ro
        solid = bool(fence.get("solid", True))
        plating = float(fence.get("plating_mm", 0.025))
        clearance = float(fence.get("clearance_mm", 0.25))
        role = str(fence.get("role", "ground_fence")).lower()
        if ro <= 0.0 or pitch <= drill + 0.05:
            raise ValueError(f"Via fence {fname} pitch_mm={pitch} must exceed drill_mm+0.05 ({drill + 0.05:.3f})")
        if not solid and not (0.0 < ro - plating < ro):
            raise ValueError(f"Via fence {fname} invalid plating_mm={plating} for outer radius {ro}")

        if "perimeter_margin_mm" in fence:
            m = float(fence["perimeter_margin_mm"])
            pts = [[bx0 + m, by0 + m], [bx1 - m, by0 + m], [bx1 - m, by1 - m], [bx0 + m, by1 - m], [bx0 + m, by0 + m]]
        else:
            pts = [[float(p[0]), float(p[1])] for p in (fence.get("points") or [])]
        if len(pts) < 2:
            raise ValueError(f"Via fence {fname} requires points (>=2) or perimeter_margin_mm")

        centers: list[tuple[float, float]] = []
        seg_pitches: list[float] = []
        for sidx in range(len(pts) - 1):
            ax, ay = pts[sidx]
            bx, by = pts[sidx + 1]
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 1e-6:
                continue
            n_pts = max(2, round(seg_len / pitch) + 1)
            eff_p = seg_len / (n_pts - 1)
            if eff_p <= drill + 0.05:
                raise ValueError(f"Via fence {fname} segment {sidx} effective pitch {eff_p:.3f} overlaps drills ({drill:.3f})")
            seg_pitches.append(eff_p)
            for k in range(n_pts):
                t = k / (n_pts - 1)
                cx, cy = round(ax + t * (bx - ax), 6), round(ay + t * (by - ay), 6)
                if not any(math.hypot(cx - px, cy - py) < 1e-3 for px, py in centers):
                    centers.append((cx, cy))

        from_layer = fence.get("from_layer")
        to_layer = fence.get("to_layer")
        crossed_signals = list(sig_map.items())
        if layer_z_spans and from_layer in layer_z_spans and to_layer in layer_z_spans:
            zlo = min(layer_z_spans[str(from_layer)], layer_z_spans[str(to_layer)])
            zhi = max(layer_z_spans[str(from_layer)], layer_z_spans[str(to_layer)])
            crossed_signals = [
                (ln, g) for ln, g in sig_map.items()
                if g is not None and zlo - 1e-4 <= layer_z_spans.get(ln, zlo) <= zhi + 1e-4
            ]

        min_sig_gap = float("inf")
        for vidx, (vx, vy) in enumerate(centers):
            if not (bx0 + ro < vx < bx1 - ro and by0 + ro < vy < by1 - ro):
                raise ValueError(f"Via fence {fname}[{vidx}] at ({vx}, {vy}) r={ro} outside board {board}")
            pt = Point(vx, vy)
            for ln, sgeom in crossed_signals:
                if sgeom is None:
                    continue
                edge_gap = float(sgeom.distance(pt)) - ro
                min_sig_gap = min(min_sig_gap, edge_gap)
                if role != "siw_wall" and edge_gap < clearance - 1e-6:
                    raise ValueError(
                        f"Via fence {fname}[{vidx}] at ({vx}, {vy}) violates clearance={clearance}mm to {ln} (gap={edge_gap:.4f}mm)"
                    )
            for gname, wgeom in gwin_map.items():
                if wgeom is not None and float(wgeom.distance(pt)) <= ro:
                    raise ValueError(f"Via fence {fname}[{vidx}] overlaps ground window on {gname}")
            vias_out.append({
                "name": f"{fname}_{vidx:03d}",
                "x": vx,
                "y": vy,
                "drill_mm": drill,
                "radius": ro,
                "solid": solid,
                "plating_mm": plating,
                "from_layer": from_layer,
                "to_layer": to_layer,
                "kind": "fence",
                "fence_name": fname,
            })

        eff_pitch = max(seg_pitches) if seg_pitches else pitch
        max_freq = fence.get("siw_max_freq_ghz")
        er_val = float(fence.get("er", 3.66))
        lam_ratio = None
        if max_freq is not None and float(max_freq) > 0.0:
            lam_g = _C_MM_GHZ / (float(max_freq) * math.sqrt(max(er_val, 1.0)))
            lam_ratio = round(eff_pitch / lam_g, 4)

        audits.append({
            "name": fname,
            "role": role,
            "count": len(centers),
            "drill_mm": round(drill, 4),
            "requested_pitch_mm": round(pitch, 4),
            "effective_pitch_mm": round(eff_pitch, 4),
            "pitch_to_diameter": round(eff_pitch / drill, 3),
            "siw_leakage_ok": bool(eff_pitch <= 2.0 * drill + 1e-6 and (lam_ratio is None or lam_ratio <= 0.10 + 1e-6)),
            "pitch_to_lambda_g": lam_ratio,
            "min_signal_clearance_mm": round(min_sig_gap, 4) if math.isfinite(min_sig_gap) else None,
        })
    return vias_out, audits


def _validate_ports(ports: list[dict[str, Any]], board: list[float]) -> None:
    if not ports:
        raise ValueError("layout requires at least one port")
    bx0, by0, bx1, by1 = board
    for idx, p in enumerate(ports):
        pname = str(p.get("name", f"P{idx + 1}"))
        if not pname.isascii():
            raise ValueError(f"Port name {pname!r} must be ASCII for AEDT")
        axis = str(p.get("axis", "X")).upper()
        px, py = float(p["x"]), float(p["y"])
        if axis == "X" and not (math.isclose(px, bx0, abs_tol=1e-4) or math.isclose(px, bx1, abs_tol=1e-4)):
            raise ValueError(f"Port {pname} x={px} not flush with board edges [{bx0}, {bx1}]")
        if axis == "Y" and not (math.isclose(py, by0, abs_tol=1e-4) or math.isclose(py, by1, abs_tol=1e-4)):
            raise ValueError(f"Port {pname} y={py} not flush with board edges [{by0}, {by1}]")
        if axis not in ("X", "Y"):
            raise ValueError(f"Unsupported port axis {axis!r}")


def _validate_layout(layout: dict[str, Any]) -> dict[str, Any]:
    if "stackup" in layout:
        return _validate_multilayer_layout(layout)

    board = _rect4(layout.get("board_mm"), "board_mm")
    bx0, by0, bx1, by1 = board
    polygons = _extract_polygons(layout, board=board)
    top = unary_union([Polygon(poly) for poly in polygons])
    if not top.is_valid or top.area <= 0.0:
        raise ValueError("Top copper geometry is invalid or empty")
    if not box(bx0, by0, bx1, by1).buffer(1e-6).covers(top):
        raise ValueError(f"Top copper extends outside board_mm {board}")

    windows, win_area = _extract_windows(layout, board)
    win_geom = unary_union([box(*w) for w in windows]) if windows else None

    vias = list(layout.get("vias") or [])
    fence_vias, fence_audits = expand_via_fences(
        layout.get("via_fences"), board, {"SignalCopper": top}, ground_windows={"Ground": win_geom}
    )
    all_vias = vias + fence_vias

    for idx, v in enumerate(all_vias):
        vx, vy = float(v["x"]), float(v["y"])
        solid = bool(v.get("solid", False))
        ro = _via_outer_radius(v)
        if ro <= 0.0:
            raise ValueError(f"via[{idx}] outer radius must be > 0")
        if not (bx0 < vx - ro and vx + ro < bx1 and by0 < vy - ro and vy + ro < by1):
            raise ValueError(f"via[{idx}] at ({vx}, {vy}) r={ro} outside board_mm {board}")
        pt = Point(vx, vy)
        if v.get("kind") != "fence" and not (top.contains(pt) and top.boundary.distance(pt) > ro):
            raise ValueError(f"via[{idx}] missing full top-copper landing coverage (r={ro})")
        if not solid:
            plating = float(v.get("plating_mm", 0.025))
            ri = ro - plating
            if not 0.0 < ri < ro:
                raise ValueError(f"via[{idx}] invalid plating_mm={plating} for outer radius {ro}")
        if win_geom is not None and win_geom.distance(pt) <= ro:
            raise ValueError(f"via[{idx}] at ({vx}, {vy}) overlaps ground window")

    ports = list(layout.get("ports") or [])
    _validate_ports(ports, board)

    return {
        "multilayer": False,
        "board": board,
        "polygons": polygons,
        "top_area": float(top.area),
        "windows": windows,
        "win_area": win_area,
        "vias": all_vias,
        "fence_audits": fence_audits,
        "ports": ports,
    }


def _validate_multilayer_layout(layout: dict[str, Any]) -> dict[str, Any]:
    """Validate declarative multi-layer stripline / buried-copper stackup, fences, vias, and wave ports."""
    board = _rect4(layout.get("board_mm"), "board_mm")
    bx0, by0, bx1, by1 = board
    board_box = box(bx0, by0, bx1, by1)
    board_area = float(board_box.area)

    stack = dict(layout["stackup"])
    diels_raw = list(stack.get("dielectrics") or [])
    layers_raw = list(stack.get("copper_layers") or [])
    if len(diels_raw) < 1 or len(layers_raw) < 2:
        raise ValueError("Multilayer stackup requires >= 1 dielectric and >= 2 copper_layers")

    n_diel = len(diels_raw)
    sig_ifaces = [
        int(c.get("interface", 0))
        for c in layers_raw
        if str(c.get("role", "signal")).lower() == "signal"
    ]
    anchor_iface = sig_ifaces[0] if sig_ifaces else n_diel
    if not 0 <= anchor_iface <= n_diel:
        raise ValueError(f"Signal anchor interface {anchor_iface} outside [0, {n_diel}]")

    raw_z = [0.0]
    for d in diels_raw:
        h = float(d["h_mm"])
        if h <= 0.0:
            raise ValueError(f"Dielectric {d.get('name')} h_mm must be > 0")
        raw_z.append(raw_z[-1] + h)
    z_shift = raw_z[anchor_iface]
    iface_z = [round(z - z_shift, 6) for z in raw_z]

    dielectrics: list[dict[str, Any]] = []
    for i, d in enumerate(diels_raw):
        dname = str(d.get("name", "Substrate" if i == 0 else f"Substrate_{i}"))
        if not dname.isascii():
            raise ValueError(f"Dielectric name {dname!r} must be ASCII")
        dielectrics.append({
            "idx": i,
            "name": dname,
            "material": str(d.get("material", "RO4350B")),
            "er": float(d.get("er", 3.66)),
            "tand": float(d.get("tand", 0.0037)),
            "h_mm": float(d["h_mm"]),
            "z_bot": iface_z[i],
            "z_top": iface_z[i + 1],
        })

    copper_layers: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    sig_geoms: dict[str, Any] = {}
    gwin_geoms: dict[str, Any] = {}
    layer_face_z: dict[str, float] = {}
    for idx, cl in enumerate(layers_raw):
        cname = str(cl.get("name", f"Metal_{idx}"))
        if not cname.isascii() or cname in seen_names:
            raise ValueError(f"Duplicate or non-ASCII copper layer name: {cname!r}")
        seen_names.add(cname)
        role = str(cl.get("role", "signal")).lower()
        if role not in ("ground", "signal"):
            raise ValueError(f"Copper layer {cname} role must be 'ground' or 'signal', got {role!r}")
        iface = int(cl["interface"])
        if not 0 <= iface <= n_diel:
            raise ValueError(f"Copper layer {cname} interface={iface} outside [0, {n_diel}]")
        t_cu = float(cl.get("t_mm", T_CU_DEFAULT_MM))
        if t_cu <= 0.0:
            raise ValueError(f"Copper layer {cname} t_mm must be > 0")
        z_if = iface_z[iface]
        # Bottom outer ground extends downward; interior/top layers extend upward cleanly.
        if role == "ground" and iface == 0:
            z0, z1 = round(z_if - t_cu, 6), z_if
            face_to_diel = z_if
            embed_diel_idx = None
        elif iface == n_diel:
            z0, z1 = z_if, round(z_if + t_cu, 6)
            face_to_diel = z_if
            embed_diel_idx = None
        else:
            # Embedded inside dielectric[iface] starting at interface z_if
            if t_cu >= dielectrics[iface]["h_mm"] - 1e-4:
                raise ValueError(f"Embedded layer {cname} thickness {t_cu} >= enclosing dielectric height")
            z0, z1 = z_if, round(z_if + t_cu, 6)
            face_to_diel = z_if
            embed_diel_idx = iface

        entry: dict[str, Any] = {
            "name": cname,
            "role": role,
            "interface": iface,
            "t_mm": t_cu,
            "z0": z0,
            "z1": z1,
            "face_z": face_to_diel,
            "embed_diel_idx": embed_diel_idx,
        }
        if role == "ground":
            wins = [_rect4(w, f"{cname}.windows[{wi}]") for wi, w in enumerate(cl.get("windows_mm") or [])]
            for w in wins:
                if not (bx0 < w[0] and w[2] < bx1 and by0 < w[1] and w[3] < by1):
                    raise ValueError(f"Window {w} on {cname} must lie strictly inside board_mm {board}")
            wg = unary_union([box(*w) for w in wins]) if wins else None
            entry["windows"] = wins
            entry["win_geom"] = wg
            entry["win_area"] = float(wg.area) if wg else 0.0
            gwin_geoms[cname] = wg
        else:
            polys = _extract_polygons(cl, board=board)
            geom = unary_union([Polygon(p) for p in polys])
            if not geom.is_valid or geom.area <= 0.0:
                raise ValueError(f"Signal layer {cname} geometry invalid or empty")
            if not board_box.buffer(1e-6).covers(geom):
                raise ValueError(f"Signal layer {cname} extends outside board_mm {board}")
            entry["polygons"] = polys
            entry["geom"] = geom
            entry["area"] = float(geom.area)
            sig_geoms[cname] = geom

        layer_face_z[cname] = face_to_diel
        copper_layers.append(entry)

    layer_by_name = {c["name"]: c for c in copper_layers}
    grounds = sorted([c for c in copper_layers if c["role"] == "ground"], key=lambda x: x["z0"])
    if not grounds:
        raise ValueError("Multilayer stackup requires at least one ground layer")
    def_from = grounds[0]["name"]
    def_to = grounds[-1]["name"] if len(grounds) >= 2 else next(c["name"] for c in copper_layers if c["role"] == "signal")

    fences_norm = []
    for f in (layout.get("via_fences") or []):
        fn = dict(f)
        fn.setdefault("from_layer", def_from)
        fn.setdefault("to_layer", def_to)
        fn.setdefault("er", dielectrics[0]["er"])
        fences_norm.append(fn)

    fence_vias, fence_audits = expand_via_fences(
        fences_norm, board, sig_geoms, layer_face_z, gwin_geoms
    )
    explicit_vias = [dict(v, kind="explicit") for v in (layout.get("vias") or [])]
    all_vias_raw = explicit_vias + fence_vias

    resolved_vias: list[dict[str, Any]] = []
    antipads: dict[str, list[Any]] = {g["name"]: [] for g in grounds}
    diel_bore_geoms: dict[int, list[Any]] = {d["idx"]: [] for d in dielectrics}
    layer_bore_geoms: dict[str, list[Any]] = {c["name"]: [] for c in copper_layers}

    for idx, v in enumerate(all_vias_raw):
        vx, vy = float(v["x"]), float(v["y"])
        ro = _via_outer_radius(v)
        solid = bool(v.get("solid", v.get("kind") == "fence"))
        plating = float(v.get("plating_mm", 0.025))
        ri = 0.0 if solid else (ro - plating)
        if ro <= 0.0 or (not solid and not (0.0 < ri < ro)):
            raise ValueError(f"Multilayer via[{idx}] invalid dimensions r={ro}, plating={plating}")
        if not (bx0 + ro < vx < bx1 - ro and by0 + ro < vy < by1 - ro):
            raise ValueError(f"Multilayer via[{idx}] outside board_mm {board}")

        fl = str(v.get("from_layer") or def_from)
        tl = str(v.get("to_layer") or def_to)
        if fl not in layer_by_name or tl not in layer_by_name or fl == tl:
            raise ValueError(f"Multilayer via[{idx}] invalid layer endpoints ({fl}, {tl})")
        c_from, c_to = layer_by_name[fl], layer_by_name[tl]
        # Span strictly between the interior dielectric interfaces of from_layer and to_layer
        i_lo, i_hi = min(c_from["interface"], c_to["interface"]), max(c_from["interface"], c_to["interface"])
        if i_hi <= i_lo:
            raise ValueError(f"Multilayer via[{idx}] endpoints share same interface {i_lo}")
        z_bot = iface_z[i_lo]
        z_top = iface_z[i_hi]
        via_kind = "signal" if (c_from["role"] == "signal" and c_to["role"] == "signal") else "ground"
        antipad_d = float(v.get("antipad_mm", 2.0 * ro + 0.5))
        pt = Point(vx, vy)
        circle = pt.buffer(ro, quad_segs=24)

        for d in dielectrics:
            if d["idx"] >= i_lo and d["idx"] < i_hi:
                diel_bore_geoms[d["idx"]].append(circle)
        for c in copper_layers:
            if not (i_lo <= c["interface"] <= i_hi):
                continue
            is_endpoint = c["name"] in (fl, tl)
            if not is_endpoint and c["role"] == "ground" and via_kind == "signal":
                if antipad_d <= 2.0 * ro + 0.1:
                    raise ValueError(f"Signal via[{idx}] antipad_mm={antipad_d} too small for drill={2*ro}")
                antipads[c["name"]].append(pt.buffer(0.5 * antipad_d, quad_segs=24))
            elif c["role"] == "signal" and v.get("kind") != "fence":
                sg = c["geom"]
                if not (sg.contains(pt) and sg.boundary.distance(pt) > ro):
                    raise ValueError(f"Via[{idx}] missing landing pad on signal layer {c['name']}")
                if not solid:
                    layer_bore_geoms[c["name"]].append(pt.buffer(ri, quad_segs=24))
            elif c["role"] == "ground" and not solid and via_kind == "ground":
                layer_bore_geoms[c["name"]].append(pt.buffer(ri, quad_segs=24))

        resolved_vias.append({
            "name": str(v.get("name", f"Via_{idx:03d}")),
            "x": vx,
            "y": vy,
            "ro": ro,
            "ri": ri,
            "solid": solid,
            "plating_mm": plating,
            "from_layer": fl,
            "to_layer": tl,
            "via_kind": via_kind,
            "z_bot": z_bot,
            "z_top": z_top,
            "antipad_mm": antipad_d if via_kind == "signal" else 0.0,
        })

    ports = list(layout.get("ports") or [])
    _validate_ports(ports, board)
    fence_pts = [(v["x"], v["y"], v["ro"]) for v in resolved_vias if v["via_kind"] == "ground"]

    wave_pre_audit: list[dict[str, Any]] = []
    for p in ports:
        pname = str(p["name"])
        ptype = str(p.get("type", "lumped")).lower()
        target_sig = str(p.get("layer", next(c["name"] for c in copper_layers if c["role"] == "signal")))
        if target_sig not in layer_by_name or layer_by_name[target_sig]["role"] != "signal":
            raise ValueError(f"Port {pname} references unknown signal layer {target_sig!r}")
        if ptype == "wave":
            sl = layer_by_name[target_sig]
            below_g = [g for g in grounds if g["z1"] <= sl["z0"] + 1e-5]
            above_g = [g for g in grounds if g["z0"] >= sl["z1"] - 1e-5]
            if not below_g:
                raise ValueError(f"Wave port {pname} needs at least one ground reference below {target_sig}")
            g_bot = below_g[-1]
            g_top = above_g[0] if above_g else None
            px, py, pw = float(p["x"]), float(p["y"]), float(p["width"])
            b_tot = (g_top["z0"] - g_bot["z1"]) if g_top else (dielectrics[-1]["z_top"] - g_bot["z1"])
            w_span = float(p.get("wave_width_mm", max(pw * 5.0, 5.0 * b_tot)))
            axis = str(p.get("axis", "X")).upper()
            z_lo = g_bot["z1"] if g_top else g_bot["z0"]
            z_hi = g_top["z0"] if g_top else float(p.get("wave_top_mm", dielectrics[-1]["z_top"] + max(5.0 * b_tot, 4.0)))
            port_box = (
                box(px - 0.1, py - 0.5 * w_span, px + 0.1, py + 0.5 * w_span)
                if axis == "X"
                else box(px - 0.5 * w_span, py - 0.1, px + 0.5 * w_span, py + 0.1)
            )
            min_fgap = float("inf")
            for fx, fy, fr in fence_pts:
                fg = float(port_box.distance(Point(fx, fy))) - fr
                min_fgap = min(min_fgap, fg)
                if axis == "X" and abs(fx - px) < 0.5 and abs(fy - py) <= 0.5 * w_span + fr:
                    raise ValueError(f"Wave port {pname} sheet (width={w_span}mm) intersects fence via at ({fx}, {fy})")
                if axis == "Y" and abs(fy - py) < 0.5 and abs(fx - px) <= 0.5 * w_span + fr:
                    raise ValueError(f"Wave port {pname} sheet (width={w_span}mm) intersects fence via at ({fx}, {fy})")

            er_eff = dielectrics[0]["er"]
            fc_te10 = round(_C_MM_GHZ / (2.0 * w_span * math.sqrt(max(er_eff, 1.0))), 3)
            wave_pre_audit.append({
                "port": pname,
                "mode_env": "stripline" if g_top else "microstrip",
                "wave_width_mm": round(w_span, 4),
                "z_span_mm": [round(z_lo, 4), round(z_hi, 4)],
                "width_to_trace": round(w_span / max(pw, 1e-6), 2),
                "est_te10_cutoff_ghz": fc_te10,
                "fence_clearance_mm": round(min_fgap, 4) if math.isfinite(min_fgap) else None,
            })

    return {
        "multilayer": True,
        "board": board,
        "board_area": board_area,
        "dielectrics": dielectrics,
        "copper_layers": copper_layers,
        "vias": resolved_vias,
        "fence_audits": fence_audits,
        "antipads": antipads,
        "diel_bore_geoms": diel_bore_geoms,
        "layer_bore_geoms": layer_bore_geoms,
        "ports": ports,
        "wave_port_audit_pre": wave_pre_audit,
    }


def _create_airbox_compat(hf_mod: Any, app: Any, outer: tuple[float, ...], flush_planes: set[tuple[int, float]] | None) -> Any:
    if flush_planes:
        try:
            sig = inspect.signature(hf_mod.create_airbox)
            if "flush_planes" in sig.parameters:
                return hf_mod.create_airbox(app, outer, None, flush_planes=flush_planes)
        except Exception:
            pass
    return hf_mod.create_airbox(app, outer, None)


def _create_ports(
    app: Any,
    m: Any,
    ports: list[dict[str, Any]],
    *,
    port_z_resolver: Callable[[dict[str, Any]], dict[str, Any]],
    board: list[float] | None = None,
    h_mm: float = H_SUB_DEFAULT_MM,
    t_cu: float = T_CU_DEFAULT_MM,
    attach_sma: bool = False,
) -> tuple[dict[str, Any], list[str], int, set[tuple[int, float]]]:
    port_records: dict[str, Any] = {}
    wave_ports: list[str] = []
    max_modes = 1
    flush_planes: set[tuple[int, float]] = set()

    for port in ports:
        pname = str(port["name"])
        ptype = str(port.get("type", "lumped")).lower()
        if attach_sma and ptype == "lumped":
            ptype = "sma"
        axis = str(port.get("axis", "X")).upper()
        px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])

        if ptype == "sma":
            if board is None:
                raise ValueError(f"SMA port {pname} requires board bounds")
            from rf_agent.modeling.sma_launch import build_sma_edge_launch_hfss

            sma_rec = build_sma_edge_launch_hfss(app, m, port, board, h_mm=h_mm, t_cu=t_cu)
            wave_ports.append(pname)
            port_records[pname] = sma_rec
            continue

        zinfo = port_z_resolver(port)

        if ptype == "wave":
            w_span = float(zinfo["w_span"])
            z_lo, z_hi = float(zinfo["z_lo"]), float(zinfo["z_hi"])
            int_line = zinfo["wave_int_line"]
            if axis == "X":
                sheet = m.create_rectangle(
                    "YZ", [_mm(px), _mm(py - 0.5 * w_span), _mm(z_lo)], [_mm(w_span), _mm(z_hi - z_lo)], name=f"{pname}_sheet"
                )
                flush_planes.add((0, round(px, 6)))
            else:
                pts_w = [
                    [_mm(px - 0.5 * w_span), _mm(py), _mm(z_lo)],
                    [_mm(px + 0.5 * w_span), _mm(py), _mm(z_lo)],
                    [_mm(px + 0.5 * w_span), _mm(py), _mm(z_hi)],
                    [_mm(px - 0.5 * w_span), _mm(py), _mm(z_hi)],
                ]
                sheet = m.create_polyline(pts_w, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
                flush_planes.add((1, round(py, 6)))
            _style(sheet, "PortSheet")
            n_modes = int(port.get("modes", 2))
            max_modes = max(max_modes, n_modes)
            default_z = ["Zvi", "Zpi"] if (zinfo.get("legacy_single") and n_modes == 2) else "Zpi"
            z_opt = port.get("characteristic_impedance", default_z)
            bnd = app.wave_port(
                sheet.name,
                integration_line=int_line,
                modes=n_modes,
                characteristic_impedance=z_opt,
                name=pname,
                renormalize=bool(port.get("renormalize", False)),
            )
            if not bnd or bnd.name != pname:
                raise RuntimeError(f"Failed to assign Wave Port {pname}")
            wave_ports.append(pname)
            port_records[pname] = {
                "type": "wave",
                "axis": axis,
                "x_mm": px,
                "y_mm": py,
                "wave_width_mm": w_span,
                "z_span_mm": [z_lo, z_hi],
                "modes": n_modes,
            }
        else:
            if zinfo.get("symbolic_z"):
                px_e, py_e, pw_e = _mm(px), _mm(py), _mm(pw)
                if axis == "X":
                    sheet = m.create_rectangle(
                        "YZ",
                        [px_e, f"({py_e})-({pw_e})/2", "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                        [pw_e, "z_SUB_h_Dielectric+2*z_CU_h_Copper"],
                        name=f"{pname}_sheet",
                    )
                else:
                    pts_e = [
                        [f"({px_e})-({pw_e})/2", py_e, "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                        [f"({px_e})+({pw_e})/2", py_e, "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                        [f"({px_e})+({pw_e})/2", py_e, "z_CU_h_Copper"],
                        [f"({px_e})-({pw_e})/2", py_e, "z_CU_h_Copper"],
                    ]
                    sheet = m.create_polyline(pts_e, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
            else:
                z_lo, z_hi = float(zinfo["lumped_z_lo"]), float(zinfo["lumped_z_hi"])
                if axis == "X":
                    sheet = m.create_rectangle(
                        "YZ", [_mm(px), _mm(py - 0.5 * pw), _mm(z_lo)], [_mm(pw), _mm(z_hi - z_lo)], name=f"{pname}_sheet"
                    )
                else:
                    pts_e = [
                        [_mm(px - 0.5 * pw), _mm(py), _mm(z_lo)],
                        [_mm(px + 0.5 * pw), _mm(py), _mm(z_lo)],
                        [_mm(px + 0.5 * pw), _mm(py), _mm(z_hi)],
                        [_mm(px - 0.5 * pw), _mm(py), _mm(z_hi)],
                    ]
                    sheet = m.create_polyline(pts_e, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
            _style(sheet, "PortSheet")
            int_line = zinfo["lumped_int_line"]
            bnd = app.lumped_port(sheet.name, integration_line=int_line, impedance=50, name=pname, renormalize=True)
            if not bnd or bnd.name != pname:
                raise RuntimeError(f"Failed to assign Lumped Port {pname}")
            port_records[pname] = {
                "type": "lumped",
                "axis": axis,
                "role": port.get("role", "signal"),
                "x_mm": px,
                "y_mm": py,
                "width_mm": pw,
                "sheet_bounds_mm": [float(v) for v in sheet.bounding_box],
                "integration_line_mm": int_line,
                "impedance_ohm": 50.0,
            }
    return port_records, wave_ports, max_modes, flush_planes


def _assign_lumped_boundaries(app: Any, m: Any, lay: dict[str, Any], params: Any, var_meta: Any, z_sheet: float) -> list[dict[str, Any]]:
    rlc_records: list[dict[str, Any]] = []
    for idx, res in enumerate(lay.get("resistors") or []):
        rname = str(res.get("name", f"R_{idx:02d}"))
        pkey = res.get("param_key")
        has_var = bool(pkey and pkey in params and pkey in var_meta)
        r_var = var_meta[pkey]["var"] if has_var else None
        r_val = float(params[pkey]) if has_var else float(res.get("resistance_ohm", 100.0))
        axis = str(res.get("axis", "Y")).upper()
        x0, y0, x1, y1 = float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"])
        start_dir = [[0.5 * (x0 + x1), y0, z_sheet], [0.5 * (x0 + x1), y1, z_sheet]] if axis == "Y" else [[x0, 0.5 * (y0 + y1), z_sheet], [x1, 0.5 * (y0 + y1), z_sheet]]
        sheet = m.create_rectangle("XY", [_mm(x0), _mm(y0), _mm(z_sheet)], [_mm(x1 - x0), _mm(y1 - y0)], name=f"{rname}_sheet")
        if not sheet:
            raise RuntimeError(f"Failed to create resistor sheet {rname}_sheet")
        _style(sheet, "ResistorSheet")
        bnd = app.assign_lumped_rlc_to_sheet(sheet.name, start_direction=start_dir, rlc_type="Serial", resistance=r_val, name=rname)
        if not bnd:
            raise RuntimeError(f"Failed to assign Lumped RLC {rname}")
        if r_var:
            bnd.props["Resistance"] = r_var
            if not bnd.update():
                raise RuntimeError(f"Failed to bind symbolic resistance {r_var} on {rname}")
        rlc_records.append({"name": rname, "resistance_var": r_var, "resistance_ohm": r_val, "bounds_mm": [x0, y0, x1, y1]})

    for idx, elem in enumerate(lay.get("lc") or []):
        ename = str(elem.get("name", f"LC_{idx:02d}"))
        axis = str(elem.get("axis", "Y")).upper()
        x0, y0, x1, y1 = float(elem["x0"]), float(elem["y0"]), float(elem["x1"]), float(elem["y1"])
        start_dir = [[0.5 * (x0 + x1), y0, z_sheet], [0.5 * (x0 + x1), y1, z_sheet]] if axis == "Y" else [[x0, 0.5 * (y0 + y1), z_sheet], [x1, 0.5 * (y0 + y1), z_sheet]]
        sheet = m.create_rectangle("XY", [_mm(x0), _mm(y0), _mm(z_sheet)], [_mm(x1 - x0), _mm(y1 - y0)], name=f"{ename}_sheet")
        if not sheet:
            raise RuntimeError(f"Failed to create LC sheet {ename}_sheet")
        _style(sheet, "ResistorSheet")
        params_si = {k: float(elem[k]) for k in ("inductance", "capacitance", "resistance") if k in elem}
        if not params_si or not all(math.isfinite(val) and val > 0.0 for val in params_si.values()):
            raise ValueError(f"Invalid RLC values on {ename}: {elem}")
        bnd = app.assign_lumped_rlc_to_sheet(sheet.name, start_direction=start_dir, rlc_type=str(elem["rlc_type"]), name=ename, **params_si)
        if not bnd or bnd.name != ename:
            raise RuntimeError(f"Failed to assign LC boundary {ename}")
        rlc_records.append(dict(elem, current_line_mm=start_dir))
    return rlc_records


def _build_multilayer_3d(
    app: Any,
    info: dict[str, Any],
    lay: dict[str, Any],
    params: Any,
    var_meta: Any,
    meta: Any,
) -> dict[str, Any]:
    from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4  # type: ignore
    from tools.hfss import hfss_common as hf

    m = app.modeler
    bx0, by0, bx1, by1 = info["board"]
    board_area = float(info["board_area"])

    # 1. Create dielectrics (registering any distinct material)
    diel_objs: dict[int, Any] = {}
    for d in info["dielectrics"]:
        ensure_material_v4(app, d["material"], d["er"], d["tand"])
        d_obj = m.create_box(
            [_mm(bx0), _mm(by0), _mm(d["z_bot"])],
            [_mm(bx1 - bx0), _mm(by1 - by0), _mm(d["h_mm"])],
            name=d["name"],
            material=d["material"],
        )
        if not d_obj:
            raise RuntimeError(f"Failed to create dielectric {d['name']}")
        d_obj = m[d_obj.name]
        _style(d_obj, "Substrate")
        diel_objs[d["idx"]] = d_obj

    # 2. Build copper layers (ground planes & signal layers) and subtract embedded copper from enclosing dielectrics
    sig_parts_names: list[str] = []
    ground_objs: list[dict[str, Any]] = []
    embedded_vol_by_diel: dict[int, float] = {d["idx"]: 0.0 for d in info["dielectrics"]}
    embedded_area_by_diel: dict[int, float] = {d["idx"]: 0.0 for d in info["dielectrics"]}

    for cl in info["copper_layers"]:
        cname = cl["name"]
        t_cu = float(cl["t_mm"])
        if cl["role"] == "ground":
            g = m.create_box(
                [_mm(bx0), _mm(by0), _mm(cl["z0"])],
                [_mm(bx1 - bx0), _mm(by1 - by0), _mm(t_cu)],
                name=cname,
                material="copper",
            )
            if not g:
                raise RuntimeError(f"Failed to create ground layer {cname}")
            for widx, (wx0, wy0, wx1, wy1) in enumerate(cl["windows"]):
                cut = m.create_box(
                    [_mm(wx0), _mm(wy0), _mm(cl["z0"] - t_cu)],
                    [_mm(wx1 - wx0), _mm(wy1 - wy0), _mm(3.0 * t_cu)],
                    name=f"{cname}_Win_{widx:02d}",
                )
                if not cut or not m.subtract([cname], [cut.name], keep_originals=False):
                    raise RuntimeError(f"Failed to cut ground window on {cname}")
            g = m[cname]
            g.material_name = "copper"
            g.solve_inside = False
            _style(g, "Ground")
            ground_objs.append(cl)
        else:
            pnames: list[str] = []
            for p_idx, poly in enumerate(cl["polygons"]):
                pts = [[_mm(p[0]), _mm(p[1]), _mm(cl["z0"])] for p in poly]
                part = cname if not pnames else f"{cname}_P_{p_idx:03d}"
                pl = m.create_polyline(pts, close_surface=True, cover_surface=True, name=part, material="copper")
                if not pl or not m.sweep_along_vector(pl.name, ["0mm", "0mm", _mm(t_cu)]):
                    raise RuntimeError(f"Failed to extrude signal copper {part}")
                m[pl.name].material_name = "copper"
                m[pl.name].solve_inside = False
                pnames.append(pl.name)
            if len(pnames) > 1 and not m.unite(pnames):
                raise RuntimeError(f"Failed to unite {cname} parts")
            sig = m[cname]
            sig.material_name = "copper"
            sig.solve_inside = False
            _style(sig, "SignalCopper")
            sig_parts_names.append(cname)
            d_idx = cl.get("embed_diel_idx")
            if d_idx is not None:
                d_name = info["dielectrics"][d_idx]["name"]
                if not m.subtract([d_name], [cname], keep_originals=True):
                    raise RuntimeError(f"Failed to carve cavity for embedded copper {cname} in {d_name}")
                embedded_area_by_diel[d_idx] += float(cl["area"])
                embedded_vol_by_diel[d_idx] += float(cl["area"]) * t_cu

    # 3. Subtract antipads from bypassed ground planes
    antipad_area_by_layer: dict[str, float] = {}
    for gname, ap_geoms in info["antipads"].items():
        if not ap_geoms:
            antipad_area_by_layer[gname] = 0.0
            continue
        gc = next(c for c in info["copper_layers"] if c["name"] == gname)
        g_tools: list[str] = []
        for aidx, ap_poly in enumerate(ap_geoms):
            cx, cy = float(ap_poly.centroid.x), float(ap_poly.centroid.y)
            r_ap = math.sqrt(float(ap_poly.area) / math.pi)
            cyl = m.create_cylinder(
                "Z", [_mm(cx), _mm(cy), _mm(gc["z0"] - gc["t_mm"])], _mm(r_ap), _mm(3.0 * gc["t_mm"]), name=f"{gname}_AP_{aidx:02d}"
            )
            g_tools.append(cyl.name)
        if not m.subtract([gname], g_tools, keep_originals=False):
            raise RuntimeError(f"Failed to subtract antipads from {gname}")
        ap_union = unary_union(ap_geoms)
        antipad_area_by_layer[gname] = float(ap_union.area)

    # 4. Create vias (subtract from crossed dielectrics, group Ground vias into ViaFenceCopper / Signal vias into SignalViaCopper)
    gnd_via_names: list[str] = []
    sig_via_names: list[str] = []
    gnd_via_vol = 0.0
    sig_via_vol = 0.0
    bores: list[str] = []
    via_records: list[dict[str, Any]] = []
    diel_via_geoms: dict[int, list[Any]] = {d["idx"]: [] for d in info["dielectrics"]}

    for idx, v in enumerate(info["vias"]):
        vx, vy, ro, ri = float(v["x"]), float(v["y"]), float(v["ro"]), float(v["ri"])
        zb, zt = float(v["z_bot"]), float(v["z_top"])
        vh = zt - zb
        vname = f"FenceVia_{idx:03d}" if v["via_kind"] == "ground" else f"SigVia_{idx:03d}"
        vcyl = m.create_cylinder("Z", [_mm(vx), _mm(vy), _mm(zb)], _mm(ro), _mm(vh), name=vname, material="copper")
        if not vcyl:
            raise RuntimeError(f"Failed to create via cylinder {vname}")
        m[vcyl.name].solve_inside = False
        if v["via_kind"] == "ground":
            gnd_via_names.append(vcyl.name)
            gnd_via_vol += math.pi * (ro**2 - ri**2) * vh
        else:
            sig_via_names.append(vcyl.name)
            sig_via_vol += math.pi * (ro**2 - ri**2) * vh
        for d in info["dielectrics"]:
            if zb <= d["z_bot"] + 1e-4 and zt >= d["z_top"] - 1e-4:
                diel_via_geoms[d["idx"]].append(Point(vx, vy).buffer(ro, quad_segs=24))
        if not v["solid"]:
            b_lo = zb - 0.1
            b_hi = zt + 0.1
            bore = m.create_cylinder("Z", [_mm(vx), _mm(vy), _mm(b_lo)], _mm(ri), _mm(b_hi - b_lo), name=f"MLBore_{idx:03d}")
            bores.append(bore.name)
        via_records.append({
            "name": vname,
            "x_mm": vx,
            "y_mm": vy,
            "diameter_mm": 2.0 * ro,
            "finished_diameter_mm": 2.0 * ri,
            "solid": v["solid"],
            "via_kind": v["via_kind"],
            "z_span_mm": [zb, zt],
        })

    all_via_names = gnd_via_names + sig_via_names
    for d in info["dielectrics"]:
        crossed = [
            vn for vn, v in zip(all_via_names, info["vias"])
            if v["z_bot"] <= d["z_bot"] + 1e-4 and v["z_top"] >= d["z_top"] - 1e-4
        ]
        if crossed and not m.subtract(d["name"], crossed, keep_originals=True):
            raise RuntimeError(f"Failed to subtract vias from dielectric {d['name']}")

    if gnd_via_names:
        if len(gnd_via_names) > 1 and not m.unite(gnd_via_names):
            raise RuntimeError("Failed to unite fence vias")
        m.rename(gnd_via_names[0], "ViaFenceCopper") if hasattr(m, "rename") else None
        vf_name = "ViaFenceCopper" if "ViaFenceCopper" in getattr(m, "object_names", [gnd_via_names[0]]) else gnd_via_names[0]
        if vf_name != "ViaFenceCopper" and hasattr(m[vf_name], "name"):
            m[vf_name].name = "ViaFenceCopper"
            vf_name = "ViaFenceCopper"
        m[vf_name].material_name = "copper"
        m[vf_name].solve_inside = False
        _style(m[vf_name], "Ground")
    else:
        vf_name = None

    if sig_via_names:
        if len(sig_via_names) > 1 and not m.unite(sig_via_names):
            raise RuntimeError("Failed to unite signal vias")
        sv_name = "SignalViaCopper"
        if sig_via_names[0] != sv_name and hasattr(m[sig_via_names[0]], "name"):
            m[sig_via_names[0]].name = sv_name
        else:
            sv_name = sig_via_names[0]
        m[sv_name].material_name = "copper"
        m[sv_name].solve_inside = False
        _style(m[sv_name], "SignalCopper")
    else:
        sv_name = None

    if bores:
        bore_targets = [c["name"] for c in info["copper_layers"]] + ([vf_name] if vf_name else []) + ([sv_name] if sv_name else [])
        if not m.subtract(bore_targets, bores, keep_originals=False):
            raise RuntimeError("Failed to bore plated holes across multilayer solids")

    # 5. Lumped elements on primary signal layer top Z
    pri_sig = next(c for c in info["copper_layers"] if c["role"] == "signal")
    rlc_records = _assign_lumped_boundaries(app, m, lay, params, var_meta, float(pri_sig["z1"]))

    # 6. Stripline / microstrip ports
    layer_by_name = {c["name"]: c for c in info["copper_layers"]}
    grounds_sorted = sorted([c for c in info["copper_layers"] if c["role"] == "ground"], key=lambda x: x["z0"])

    def _ml_port_z(port: dict[str, Any]) -> dict[str, Any]:
        target_sig = str(port.get("layer", pri_sig["name"]))
        sl = layer_by_name[target_sig]
        below_g = [g for g in grounds_sorted if g["z1"] <= sl["z0"] + 1e-5]
        above_g = [g for g in grounds_sorted if g["z0"] >= sl["z1"] - 1e-5]
        g_bot = below_g[-1]
        g_top = above_g[0] if above_g else None
        px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
        b_tot = (g_top["z0"] - g_bot["z1"]) if g_top else (info["dielectrics"][-1]["z_top"] - g_bot["z1"])
        w_span = float(port.get("wave_width_mm", max(pw * 5.0, 5.0 * b_tot)))
        z_lo = float(g_bot["z1"]) if g_top else float(g_bot["z0"])
        z_hi = float(g_top["z0"]) if g_top else float(port.get("wave_top_mm", info["dielectrics"][-1]["z_top"] + max(5.0 * b_tot, 4.0)))
        return {
            "w_span": w_span,
            "z_lo": z_lo,
            "z_hi": z_hi,
            "wave_int_line": [[px, py, float(g_bot["z1"])], [px, py, float(sl["z0"])]],
            "lumped_z_lo": float(g_bot["z0"]),
            "lumped_z_hi": float(sl["z1"]),
            "lumped_int_line": [[px, py, float(g_bot["z1"])], [px, py, float(sl["z0"])]],
            "symbolic_z": False,
            "legacy_single": False,
        }

    attach_sma = bool(lay.get("attach_sma_connectors", False))
    z_bot_diel = float(info["dielectrics"][0]["z_bot"])
    z_top_diel = float(info["dielectrics"][-1]["z_top"])
    h_tot_ml = max(0.05, z_top_diel - z_bot_diel)
    top_sigs = [c for c in info["copper_layers"] if c["role"] == "signal" and abs(float(c["z0"]) - z_top_diel) <= 1e-4]
    t_sig_ml = float(top_sigs[-1]["t_mm"] if top_sigs else info["copper_layers"][-1]["t_mm"])
    if attach_sma or any(str(p.get("type", "lumped")).lower() == "sma" for p in info["ports"]):
        if not top_sigs:
            raise ValueError("Edge-launch SMA requires a top-surface signal layer on the top dielectric interface")
    port_records, wave_ports, max_modes, flush_planes = _create_ports(
        app,
        m,
        info["ports"],
        port_z_resolver=_ml_port_z,
        board=info["board"],
        h_mm=h_tot_ml,
        t_cu=t_sig_ml,
        attach_sma=attach_sma,
    )
    n_modal_terminals = sum(
        int(p.get("modes", 2)) if str(p.get("type", "lumped")).lower() == "wave" else 1
        for p in info["ports"]
    )

    # 7. AirBox (flush on wave-port planes so wave ports sit on outer radiation-free boundary)
    from rf_agent.modeling.sma_launch import sma_airbox_expansion

    sma_box = sma_airbox_expansion(info["ports"], info["board"], h_tot_ml, t_sig_ml, attach_all=attach_sma)
    margin_xy = float(meta.get("airbox_margin_xy_mm", AIR_PAD_MM))
    margin_z = float(meta.get("airbox_margin_z_mm", AIR_PAD_MM))
    z_min_board = min(c["z0"] for c in info["copper_layers"])
    z_max_board = max(c["z1"] for c in info["copper_layers"])
    ax0 = bx0 if (0, round(bx0, 6)) in flush_planes else min(bx0, sma_box[0]) - margin_xy
    ax1 = bx1 if (0, round(bx1, 6)) in flush_planes else max(bx1, sma_box[3]) + margin_xy
    ay0 = by0 if (1, round(by0, 6)) in flush_planes else min(by0, sma_box[1]) - margin_xy
    ay1 = by1 if (1, round(by1, 6)) in flush_planes else max(by1, sma_box[4]) + margin_xy
    az0 = min(z_min_board, sma_box[2]) - margin_z
    az1 = max(z_max_board, sma_box[5]) + margin_z
    outer = (ax0, ay0, az0, ax1, ay1, az1)
    air = _create_airbox_compat(hf, app, outer, flush_planes if flush_planes else None)
    _style(air, "AirBox")

    # 8. Per-layer volume conservation audit
    per_layer_vol: dict[str, Any] = {}
    for d in info["dielectrics"]:
        dname = d["name"]
        via_area_d = float(unary_union(diel_via_geoms[d["idx"]]).area) if diel_via_geoms[d["idx"]] else 0.0
        exp_v = max(0.0, (board_area - via_area_d) * d["h_mm"] - embedded_vol_by_diel[d["idx"]])
        act_v = float(m[dname].volume)
        rel_err = abs(act_v - exp_v) / max(exp_v, 1e-9)
        if rel_err > max(VOL_REL_TOL, 0.02 * via_area_d * d["h_mm"] / max(exp_v, 1e-9)):
            raise RuntimeError(f"Dielectric {dname} volume mismatch: actual={act_v:.6f} vs expected={exp_v:.6f}")
        per_layer_vol[dname] = {"expected_mm3": round(exp_v, 6), "actual_mm3": round(act_v, 6), "rel_err": round(rel_err, 6)}

    for cl in info["copper_layers"]:
        cname = cl["name"]
        bore_a = float(unary_union(info["layer_bore_geoms"][cname]).area) if info["layer_bore_geoms"][cname] else 0.0
        if cl["role"] == "ground":
            ap_a = antipad_area_by_layer.get(cname, 0.0)
            exp_v = (board_area - cl["win_area"] - ap_a - bore_a) * cl["t_mm"]
        else:
            exp_v = (cl["area"] - bore_a) * cl["t_mm"]
        act_v = float(m[cname].volume)
        rel_err = abs(act_v - exp_v) / max(exp_v, 1e-9)
        if rel_err > VOL_REL_TOL:
            raise RuntimeError(f"Copper layer {cname} volume mismatch: actual={act_v:.6f} vs expected={exp_v:.6f}")
        per_layer_vol[cname] = {"expected_mm3": round(exp_v, 6), "actual_mm3": round(act_v, 6), "rel_err": round(rel_err, 6)}

    if vf_name:
        act_vf = float(m[vf_name].volume)
        rel_err = abs(act_vf - gnd_via_vol) / max(gnd_via_vol, 1e-9)
        if rel_err > 0.02:
            raise RuntimeError(f"ViaFenceCopper volume mismatch: actual={act_vf:.6f} vs expected={gnd_via_vol:.6f}")
        per_layer_vol[vf_name] = {"expected_mm3": round(gnd_via_vol, 6), "actual_mm3": round(act_vf, 6), "rel_err": round(rel_err, 6)}
    if sv_name:
        act_sv = float(m[sv_name].volume)
        rel_err = abs(act_sv - sig_via_vol) / max(sig_via_vol, 1e-9)
        if rel_err > 0.02:
            raise RuntimeError(f"SignalViaCopper volume mismatch: actual={act_sv:.6f} vs expected={sig_via_vol:.6f}")
        per_layer_vol[sv_name] = {"expected_mm3": round(sig_via_vol, 6), "actual_mm3": round(act_sv, 6), "rel_err": round(rel_err, 6)}

    vol_check = {
        "multilayer": True,
        "per_layer": per_layer_vol,
        "passed": True,
    }
    return {
        "ports": port_records,
        "wave_ports": wave_ports,
        "max_wave_modes": max_modes,
        "n_modal_terminals": n_modal_terminals,
        "wave_port_audit_pre": info["wave_port_audit_pre"],
        "via_fence_audit": info["fence_audits"],
        "resistors": rlc_records,
        "vias": via_records,
        "airbox_extents_mm": list(outer),
        "copper_volume_check": vol_check,
        "mesh_boxes": list(lay.get("mesh_boxes", [])),
        "board_mm": info["board"],
    }


def make_unified_builder(layout: dict[str, Any]) -> Callable[..., dict[str, Any]]:
    """Build a unified custom_3d_builder closure for single-layer microstrip or multi-layer stripline/SIW."""
    info = _validate_layout(layout)
    lay = copy.deepcopy(layout)
    lay["board_mm"] = info["board"]
    if not info.get("multilayer"):
        lay["polygons"] = info["polygons"]

    def custom_3d_builder(app: Any, params: Any, var_meta: Any, substrate: Any, meta: Any) -> dict[str, Any]:
        if info.get("multilayer"):
            return _build_multilayer_3d(app, info, lay, params, var_meta, meta)

        from tools.hfss import hfss_common as hf

        m = app.modeler
        h = float(getattr(substrate, "height_mm", getattr(substrate, "h_mm", H_SUB_DEFAULT_MM)))
        t = float(getattr(substrate, "copper_thickness_mm", getattr(substrate, "copper_mm", T_CU_DEFAULT_MM)))
        sub_mat = str(getattr(substrate, "name", substrate))
        bx0, by0, bx1, by1 = info["board"]

        sub = m.create_box(
            [_mm(bx0), _mm(by0), _mm(-h)],
            [_mm(bx1 - bx0), _mm(by1 - by0), _mm(h)],
            name="Substrate",
            material=sub_mat,
        )
        ground = m.create_box(
            [_mm(bx0), _mm(by0), _mm(-h - t)],
            [_mm(bx1 - bx0), _mm(by1 - by0), _mm(t)],
            name="Ground",
            material="copper",
        )
        if not sub or not ground:
            raise RuntimeError("Failed to create Substrate/Ground")
        sub = m[sub.name]
        ground = m[ground.name]

        for widx, (wx0, wy0, wx1, wy1) in enumerate(info["windows"]):
            cut = m.create_box(
                [_mm(wx0), _mm(wy0), _mm(-h - 2.0 * t)],
                [_mm(wx1 - wx0), _mm(wy1 - wy0), _mm(3.0 * t)],
                name=f"GroundWindowCut_{widx:02d}",
            )
            if not cut or not m.subtract([ground.name], [cut.name], keep_originals=False):
                raise RuntimeError(f"Failed to cut ground window {widx}")
            ground = m[ground.name]
        ground.material_name = "copper"
        ground.solve_inside = False
        _style(sub, "Substrate")
        _style(ground, "Ground")

        part_names: list[str] = []
        for idx, poly in enumerate(lay["polygons"]):
            pts = [[_mm(p[0]), _mm(p[1]), "0mm"] for p in poly]
            pname = "SignalCopper" if not part_names else f"TraceP_{idx:03d}"
            pl = m.create_polyline(pts, close_surface=True, cover_surface=True, name=pname, material="copper")
            if not pl or not m.sweep_along_vector(pl.name, ["0mm", "0mm", _mm(t)]):
                raise RuntimeError(f"Failed to extrude copper polygon {pname}")
            m[pl.name].material_name = "copper"
            m[pl.name].solve_inside = False
            part_names.append(pl.name)
        if len(part_names) > 1 and not m.unite(part_names):
            raise RuntimeError("Failed to unite SignalCopper parts")
        sig = m["SignalCopper"]
        sig.material_name = "copper"
        sig.solve_inside = False
        _style(sig, "SignalCopper")

        bores: list[str] = []
        bore_area = 0.0
        drill_area = 0.0
        via_records: list[dict[str, Any]] = []
        via_names: list[str] = []
        via_vol_mm3 = 0.0

        for idx, via in enumerate(info["vias"]):
            vx, vy = float(via["x"]), float(via["y"])
            solid = bool(via.get("solid", False))
            vr = _via_outer_radius(via)
            vname = f"GndVia_{idx:03d}"
            vcyl = m.create_cylinder("Z", [_mm(vx), _mm(vy), _mm(-h)], _mm(vr), _mm(h), name=vname, material="copper")
            if not vcyl:
                raise RuntimeError(f"Failed to create via {vname}")
            vcyl = m[vcyl.name]
            vcyl.solve_inside = False
            via_names.append(vcyl.name)
            drill_area += math.pi * vr**2

            if solid:
                via_vol_mm3 += math.pi * vr**2 * h
                via_records.append({"name": vname, "x_mm": vx, "y_mm": vy, "diameter_mm": 2.0 * vr, "solid": True})
            else:
                plating = float(via.get("plating_mm", 0.025))
                ri = vr - plating
                bore_area += math.pi * ri**2
                bore = m.create_cylinder(
                    "Z", [_mm(vx), _mm(vy), _mm(-h - 2.0 * t)], _mm(ri), _mm(h + 4.0 * t), name=f"Bore_{idx:03d}"
                )
                if not bore:
                    raise RuntimeError(f"Failed to create bore {idx}")
                bores.append(bore.name)
                via_vol_mm3 += math.pi * (vr**2 - ri**2) * h
                via_records.append({
                    "name": vname,
                    "x_mm": vx,
                    "y_mm": vy,
                    "diameter_mm": 2.0 * vr,
                    "finished_diameter_mm": 2.0 * ri,
                    "plating_mm": plating,
                    "solid": False,
                })

        expected_sub = ((bx1 - bx0) * (by1 - by0) - drill_area) * h
        actual_sub = float(m["Substrate"].volume)
        if via_names:
            if not m.subtract(sub.name, via_names, keep_originals=True):
                raise RuntimeError("Failed to subtract vias from Substrate")
            if not m.unite([ground.name, *via_names]):
                raise RuntimeError("Failed to unite vias into Ground")
            ground = m[ground.name]
            ground.material_name = "copper"
            ground.solve_inside = False
            _style(ground, "Ground")
            if bores and not m.subtract(["Ground", "SignalCopper"], bores, keep_originals=False):
                raise RuntimeError("Failed to bore plated holes")
            actual_sub = float(m["Substrate"].volume)
            if abs(actual_sub - expected_sub) > max(drill_area * h * 0.02, 1e-4):
                raise RuntimeError(f"Substrate volume mismatch {actual_sub} vs {expected_sub}")

        rlc_records = _assign_lumped_boundaries(app, m, lay, params, var_meta, t)
        top_to_ground = bool(lay.get("top_to_ground", False))

        def _sl_port_z(port: dict[str, Any]) -> dict[str, Any]:
            px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
            w_span = float(port.get("wave_width_mm", max(pw * 5.0, 5.0 * h)))
            z_lo = -h - t
            z_hi = float(port.get("wave_top_mm", max(5.0 * h, 4.0)))
            int_line = [[px, py, 0.0], [px, py, -h]] if top_to_ground else [[px, py, -h], [px, py, 0.0]]
            return {
                "w_span": w_span,
                "z_lo": z_lo,
                "z_hi": z_hi,
                "wave_int_line": [[px, py, -h], [px, py, 0.0]],
                "lumped_int_line": int_line,
                "symbolic_z": True,
                "legacy_single": True,
            }

        attach_sma = bool(lay.get("attach_sma_connectors", False))
        port_records, wave_ports, max_modes, _ = _create_ports(
            app,
            m,
            info["ports"],
            port_z_resolver=_sl_port_z,
            board=info["board"],
            h_mm=h,
            t_cu=t,
            attach_sma=attach_sma,
        )

        from rf_agent.modeling.sma_launch import sma_airbox_expansion

        sma_box = sma_airbox_expansion(info["ports"], info["board"], h, t, attach_all=attach_sma)
        margin_xy = float(meta.get("airbox_margin_xy_mm", AIR_PAD_MM))
        margin_z = float(meta.get("airbox_margin_z_mm", AIR_PAD_MM))
        outer = (
            min(bx0, sma_box[0]) - margin_xy,
            min(by0, sma_box[1]) - margin_xy,
            min(-margin_z, sma_box[2] - margin_z),
            max(bx1, sma_box[3]) + margin_xy,
            max(by1, sma_box[4]) + margin_xy,
            max(margin_z, sma_box[5] + margin_z),
        )
        air = _create_airbox_compat(hf, app, outer, None)
        _style(air, "AirBox")

        expected_sig_area = info["top_area"] - bore_area
        expected_sig_vol = expected_sig_area * t
        actual_sig_vol = float(m["SignalCopper"].volume)
        sig_rel_err = abs(actual_sig_vol - expected_sig_vol) / max(expected_sig_vol, 1e-9)
        if sig_rel_err > VOL_REL_TOL:
            raise RuntimeError(f"SignalCopper volume mismatch: {actual_sig_vol:.6f} vs {expected_sig_vol:.6f}")

        board_area = (bx1 - bx0) * (by1 - by0)
        ground_expected = (board_area - info["win_area"] - bore_area) * t + via_vol_mm3
        ground_actual = float(m["Ground"].volume)
        gnd_rel_err = abs(ground_actual - ground_expected) / max(ground_expected, 1e-9)
        if gnd_rel_err > max(VOL_REL_TOL, 0.02 * via_vol_mm3 / max(ground_expected, 1e-9)):
            raise RuntimeError(f"Ground volume mismatch: {ground_actual:.6f} vs {ground_expected:.6f}")

        vol_check = {
            "expected_signal_mm3": round(expected_sig_vol, 6),
            "actual_signal_mm3": round(actual_sig_vol, 6),
            "expected_ground_mm3": round(ground_expected, 6),
            "actual_ground_mm3": round(ground_actual, 6),
            "expected_substrate_mm3": round(expected_sub, 6),
            "actual_substrate_mm3": round(actual_sub, 6),
            "ground_window_area_mm2": round(info["win_area"], 6),
            "passed": True,
        }

        out_res: dict[str, Any] = {
            "ports": port_records,
            "wave_ports": wave_ports,
            "resistors": rlc_records,
            "vias": via_records,
            "airbox_extents_mm": list(outer),
            "copper_volume_check": vol_check,
            "mesh_boxes": list(lay.get("mesh_boxes", [])),
            "board_mm": info["board"],
        }
        if info["fence_audits"]:
            out_res["via_fence_audit"] = info["fence_audits"]
        if wave_ports:
            out_res["max_wave_modes"] = max_modes
        return out_res

    return custom_3d_builder


def export_waveport_modes(
    app: Any,
    setup_sweep: str,
    port_names: list[str],
    *,
    n_modes: int = 2,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract port mode characteristic impedance Zo(Zvi/Zpi) and Gamma from an HFSS solution."""
    exprs: list[str] = []
    for pname in port_names:
        for mode in range(1, n_modes + 1):
            exprs.append(f"re(Zo({pname}:{mode}))")
            exprs.append(f"im(Zo({pname}:{mode}))")
            exprs.append(f"re(Gamma({pname}:{mode}))")
            exprs.append(f"im(Gamma({pname}:{mode}))")

    sol_data = app.post.get_solution_data(expressions=exprs, setup_sweep_name=setup_sweep)
    if sol_data is None:
        raise RuntimeError(f"No wave-port modal data returned for {setup_sweep}")

    raw_freqs = sol_data.primary_sweep_values
    freqs = [float(f) for f in ([] if raw_freqs is None else raw_freqs)]
    modes_out: dict[str, list[float]] = {}
    for expr in exprs:
        if hasattr(sol_data, "data_real"):
            vals = sol_data.data_real(expr)
        else:
            _x, vals = sol_data.get_expression_data(expr, formula="real")
        modes_out[expr] = [float(v) for v in vals]

    payload = {
        "setup_sweep": setup_sweep,
        "port_names": list(port_names),
        "n_modes": int(n_modes),
        "freqs_ghz": freqs,
        "expressions": modes_out,
    }
    if out_path is not None:
        Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf8")
    return payload


def audit_waveport_modes(
    mode_payload: dict[str, Any],
    *,
    target_z0_ohm: float = 50.0,
    z0_tol_pct: float = 15.0,
    max_reactance_ratio: float = 0.15,
    band_ghz: tuple[float, float] | list[float] | None = None,
    port_type: str = "stripline",
) -> dict[str, Any]:
    """Audit wave-port Mode 1 impedance/propagation and verify higher-order modes remain evanescent."""
    freqs = [float(f) for f in (mode_payload.get("freqs_ghz") or [])]
    exprs = dict(mode_payload.get("expressions") or {})
    port_names = list(mode_payload.get("port_names") or [])
    n_modes = int(mode_payload.get("n_modes", 2))
    if not freqs or not port_names:
        raise ValueError("mode_payload requires non-empty freqs_ghz and port_names")

    if band_ghz is not None and len(band_ghz) == 2:
        lo, hi = min(float(band_ghz[0]), float(band_ghz[1])), max(float(band_ghz[0]), float(band_ghz[1]))
        sel = [i for i, fg in enumerate(freqs) if lo - 1e-7 <= fg <= hi + 1e-7]
    else:
        sel = list(range(len(freqs)))
    if not sel:
        raise ValueError(f"No modal samples within band_ghz={band_ghz}")

    findings: list[str] = []
    ports_out: dict[str, Any] = {}
    all_passed = True

    for pname in port_names:
        p_modes: dict[str, Any] = {}
        for mode in range(1, n_modes + 1):
            rz = [float(exprs[f"re(Zo({pname}:{mode}))"][i]) for i in sel]
            iz = [float(exprs[f"im(Zo({pname}:{mode}))"][i]) for i in sel]
            rg = [float(exprs[f"re(Gamma({pname}:{mode}))"][i]) for i in sel]
            ig = [float(exprs[f"im(Gamma({pname}:{mode}))"][i]) for i in sel]
            prop_indices = [sel[k] for k in range(len(sel)) if ig[k] > rg[k]]

            if mode == 1:
                re_min, re_max = min(rz), max(rz)
                re_mean = sum(rz) / len(rz)
                z0_err_pct = 100.0 * max(abs(v - float(target_z0_ohm)) for v in rz) / max(float(target_z0_ohm), 1e-6)
                react_ratio = max(abs(iv) / max(abs(rv), 1e-6) for rv, iv in zip(rz, iz))
                propagating_ok = len(prop_indices) == len(sel)
                z0_ok = z0_err_pct <= float(z0_tol_pct) and react_ratio <= float(max_reactance_ratio)
                mode_ok = propagating_ok and z0_ok
                if not propagating_ok:
                    findings.append(f"{pname}:1 failed fundamental propagation across band")
                if not z0_ok:
                    findings.append(f"{pname}:1 Zo={re_min:.1f}..{re_max:.1f} ohm (err {z0_err_pct:.1f}%, |X|/R={react_ratio:.3f})")
                p_modes["mode_1"] = {
                    "propagating": propagating_ok,
                    "re_zo_ohm_range": [round(re_min, 3), round(re_max, 3)],
                    "re_zo_mean_ohm": round(re_mean, 3),
                    "z0_err_max_pct": round(z0_err_pct, 2),
                    "reactance_ratio_max": round(react_ratio, 4),
                    "passed": mode_ok,
                }
                all_passed = all_passed and mode_ok
            else:
                higher_prop = len(prop_indices) > 0
                onset_ghz = round(freqs[prop_indices[0]], 4) if higher_prop else None
                min_alpha = min(rg)
                mode_ok = not higher_prop
                if higher_prop:
                    findings.append(f"{pname}:{mode} higher-order mode propagates starting at {onset_ghz} GHz")
                p_modes[f"mode_{mode}"] = {
                    "evanescent": mode_ok,
                    "higher_order_propagating": higher_prop,
                    "onset_ghz": onset_ghz,
                    "min_alpha_neper_per_m": round(min_alpha, 4),
                    "passed": mode_ok,
                }
                all_passed = all_passed and mode_ok
        ports_out[pname] = p_modes

    return {
        "passed": bool(all_passed),
        "port_type": port_type,
        "target_z0_ohm": float(target_z0_ohm),
        "band_ghz": [round(freqs[sel[0]], 4), round(freqs[sel[-1]], 4)],
        "ports": ports_out,
        "findings": findings,
    }
