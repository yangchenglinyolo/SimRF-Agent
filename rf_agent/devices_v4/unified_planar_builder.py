"""Unified planar 3D HFSS builder combining ground windows, plated/solid vias, lumped RLC, and wave ports."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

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


def _extract_polygons(layout: dict[str, Any]) -> list[list[list[float]]]:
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
        # Preserve interior holes (e.g., branch-line loops) by splitting closed/holed traces into hole-free segments.
        sub_geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        if any(getattr(g, "interiors", None) for g in sub_geoms):
            for i in range(len(pts) - 1):
                seg = LineString([pts[i], pts[i + 1]]).buffer(w / 2.0, cap_style=2, join_style=2)
                out.append([[list(c) for c in seg.exterior.coords[:-1]]][0])
        else:
            for g in sub_geoms:
                out.append([list(c) for c in g.exterior.coords[:-1]])
    for v in layout.get("vias") or []:
        pad_d = v.get("pad_mm", v.get("pad_diameter_mm"))
        if pad_d is not None and float(pad_d) > 0.0:
            pad_poly = Point(float(v["x"]), float(v["y"])).buffer(float(pad_d) / 2.0, quad_segs=24)
            out.append([list(c) for c in pad_poly.exterior.coords[:-1]])
    return out


def _extract_windows(layout: dict[str, Any], board: list[float]) -> tuple[list[list[float]], float]:
    raw_wins: list[Any] = []
    if layout.get("ground_window_mm") is not None:
        raw_wins.append(layout["ground_window_mm"])
    if layout.get("ground_windows_mm"):
        raw_wins.extend(layout["ground_windows_mm"])
    windows = [_rect4(w, f"ground_windows[{i}]") for i, w in enumerate(raw_wins)]
    bx0, by0, bx1, by1 = board
    for w in windows:
        if not (bx0 < w[0] and w[2] < bx1 and by0 < w[1] and w[3] < by1):
            raise ValueError(f"ground window {w} must lie strictly inside board_mm {board}")
    win_area = float(unary_union([box(*w) for w in windows]).area) if windows else 0.0
    return windows, win_area


def _validate_layout(layout: dict[str, Any]) -> dict[str, Any]:
    board = _rect4(layout.get("board_mm"), "board_mm")
    bx0, by0, bx1, by1 = board
    polygons = _extract_polygons(layout)
    top = unary_union([Polygon(poly) for poly in polygons])
    if not top.is_valid or top.area <= 0.0:
        raise ValueError("Top copper geometry is invalid or empty")
    if not box(bx0, by0, bx1, by1).buffer(1e-6).covers(top):
        raise ValueError(f"Top copper extends outside board_mm {board}")

    windows, win_area = _extract_windows(layout, board)
    win_geom = unary_union([box(*w) for w in windows]) if windows else None

    vias = list(layout.get("vias") or [])
    for idx, v in enumerate(vias):
        vx, vy = float(v["x"]), float(v["y"])
        solid = bool(v.get("solid", False))
        ro = float(v["drill_mm"]) / 2.0 if "drill_mm" in v else float(v["radius"])
        if ro <= 0.0:
            raise ValueError(f"via[{idx}] outer radius must be > 0")
        if not (bx0 < vx - ro and vx + ro < bx1 and by0 < vy - ro and vy + ro < by1):
            raise ValueError(f"via[{idx}] at ({vx}, {vy}) r={ro} outside board_mm {board}")
        pt = Point(vx, vy)
        if not (top.contains(pt) and top.boundary.distance(pt) > ro):
            raise ValueError(f"via[{idx}] missing full top-copper landing coverage (r={ro})")
        if not solid:
            plating = float(v.get("plating_mm", 0.025))
            ri = ro - plating
            if not 0.0 < ri < ro:
                raise ValueError(f"via[{idx}] invalid plating_mm={plating} for outer radius {ro}")
        if win_geom is not None and win_geom.distance(pt) <= ro:
            raise ValueError(f"via[{idx}] at ({vx}, {vy}) overlaps ground window")

    ports = list(layout.get("ports") or [])
    if not ports:
        raise ValueError("layout requires at least one port")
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

    return {
        "board": board,
        "polygons": polygons,
        "top_area": float(top.area),
        "windows": windows,
        "win_area": win_area,
        "vias": vias,
        "ports": ports,
    }


def make_unified_builder(layout: dict[str, Any]) -> Callable[..., dict[str, Any]]:
    """Build a unified custom_3d_builder closure supporting windows, plated/solid vias, LC, and wave ports."""
    info = _validate_layout(layout)
    lay = copy.deepcopy(layout)
    lay["board_mm"] = info["board"]
    lay["polygons"] = info["polygons"]

    def custom_3d_builder(app: Any, params: Any, var_meta: Any, substrate: Any, meta: Any) -> dict[str, Any]:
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
            vr = float(via["drill_mm"]) / 2.0 if "drill_mm" in via else float(via["radius"])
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

        rlc_records: list[dict[str, Any]] = []
        for idx, res in enumerate(lay.get("resistors") or []):
            rname = str(res.get("name", f"R_{idx:02d}"))
            pkey = str(res["param_key"])
            r_var = var_meta[pkey]["var"]
            r_val = float(params[pkey])
            axis = str(res.get("axis", "Y")).upper()
            x0, y0, x1, y1 = float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"])
            start_dir = [[0.5 * (x0 + x1), y0, t], [0.5 * (x0 + x1), y1, t]] if axis == "Y" else [[x0, 0.5 * (y0 + y1), t], [x1, 0.5 * (y0 + y1), t]]
            sheet = m.create_rectangle("XY", [_mm(x0), _mm(y0), _mm(t)], [_mm(x1 - x0), _mm(y1 - y0)], name=f"{rname}_sheet")
            if not sheet:
                raise RuntimeError(f"Failed to create resistor sheet {rname}_sheet")
            _style(sheet, "ResistorSheet")
            bnd = app.assign_lumped_rlc_to_sheet(sheet.name, start_direction=start_dir, rlc_type="Serial", resistance=r_val, name=rname)
            if not bnd:
                raise RuntimeError(f"Failed to assign Lumped RLC {rname}")
            bnd.props["Resistance"] = r_var
            if not bnd.update():
                raise RuntimeError(f"Failed to bind symbolic resistance {r_var} on {rname}")
            rlc_records.append({"name": rname, "resistance_var": r_var, "resistance_ohm": r_val, "bounds_mm": [x0, y0, x1, y1]})

        for idx, elem in enumerate(lay.get("lc") or []):
            ename = str(elem.get("name", f"LC_{idx:02d}"))
            axis = str(elem.get("axis", "Y")).upper()
            x0, y0, x1, y1 = float(elem["x0"]), float(elem["y0"]), float(elem["x1"]), float(elem["y1"])
            start_dir = [[0.5 * (x0 + x1), y0, t], [0.5 * (x0 + x1), y1, t]] if axis == "Y" else [[x0, 0.5 * (y0 + y1), t], [x1, 0.5 * (y0 + y1), t]]
            sheet = m.create_rectangle("XY", [_mm(x0), _mm(y0), _mm(t)], [_mm(x1 - x0), _mm(y1 - y0)], name=f"{ename}_sheet")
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

        from tools.hfss import hfss_common as hf

        port_records: dict[str, Any] = {}
        wave_ports: list[str] = []
        top_to_ground = bool(lay.get("top_to_ground", False))

        for port in info["ports"]:
            pname = str(port["name"])
            ptype = str(port.get("type", "lumped")).lower()
            axis = str(port.get("axis", "X")).upper()
            px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
            if ptype == "wave":
                w_span = float(port.get("wave_width_mm", max(pw * 5.0, 5.0 * h)))
                z_lo = -h - t
                z_hi = float(port.get("wave_top_mm", max(5.0 * h, 4.0)))
                if axis == "X":
                    sheet = m.create_rectangle("YZ", [_mm(px), _mm(py - w_span / 2.0), _mm(z_lo)], [_mm(w_span), _mm(z_hi - z_lo)], name=f"{pname}_sheet")
                else:
                    pts_w = [
                        [_mm(px - w_span / 2.0), _mm(py), _mm(z_lo)],
                        [_mm(px + w_span / 2.0), _mm(py), _mm(z_lo)],
                        [_mm(px + w_span / 2.0), _mm(py), _mm(z_hi)],
                        [_mm(px - w_span / 2.0), _mm(py), _mm(z_hi)],
                    ]
                    sheet = m.create_polyline(pts_w, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
                _style(sheet, "PortSheet")
                n_modes = int(port.get("modes", 2))
                z_opt = port.get("characteristic_impedance", ["Zvi", "Zpi"])
                int_lines = [[[px, py, -h], [px, py, 0.0]]]
                bnd = app.wave_port(
                    sheet.name,
                    integration_line=int_lines[0],
                    modes=n_modes,
                    characteristic_impedance=z_opt,
                    name=pname,
                    renormalize=bool(port.get("renormalize", False)),
                )
                if not bnd or bnd.name != pname:
                    raise RuntimeError(f"Failed to assign Wave Port {pname}")
                wave_ports.append(pname)
                port_records[pname] = {"type": "wave", "axis": axis, "x_mm": px, "y_mm": py, "modes": n_modes}
            else:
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
                _style(sheet, "PortSheet")
                int_line = [[px, py, 0.0], [px, py, -h]] if top_to_ground else [[px, py, -h], [px, py, 0.0]]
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

        margin_xy = float(meta.get("airbox_margin_xy_mm", AIR_PAD_MM))
        margin_z = float(meta.get("airbox_margin_z_mm", AIR_PAD_MM))
        outer = (bx0 - margin_xy, by0 - margin_xy, -margin_z, bx1 + margin_xy, by1 + margin_xy, margin_z)
        air = hf.create_airbox(app, outer, None)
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

        return {
            "ports": port_records,
            "wave_ports": wave_ports,
            "resistors": rlc_records,
            "vias": via_records,
            "airbox_extents_mm": list(outer),
            "copper_volume_check": vol_check,
            "mesh_boxes": list(lay.get("mesh_boxes", [])),
            "board_mm": info["board"],
        }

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

    freqs = [float(f) for f in (sol_data.primary_sweep_values or [])]
    modes_out: dict[str, dict[str, list[float]]] = {}
    for expr in exprs:
        vals = sol_data.data_real(expr)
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
