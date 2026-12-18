"""One-click manufacturing deliverables export: DXF (2D Gerber/etch), OCCT STEP (3D MCAD), and BOM (CSV/JSON)."""
from __future__ import annotations

import copy
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon as ShpPolygon, box as shp_box
from shapely.ops import unary_union

from .compiler_2d import assemble_planar_copper_geoms
from .ir import CompiledModel, SMD_PACKAGES, coerce_board_mm
from .sma_launch import SMA_EDGE_LAUNCH_SPEC, sma_port_outward_dir


def _extract_copper_polygons_from_source(source: CompiledModel | dict[str, Any]) -> tuple[list[float], dict[str, Any], list[Any]]:
    """Return (board_mm, layout_dict, list_of_shapely_copper_polygons)."""
    if isinstance(source, CompiledModel):
        layout = copy.deepcopy(source.legacy_layout)
        board = list(source.board_mm)
        poly_coords = (source.layer_polygons or {}).get("SignalCopper") or []
        geoms = []
        for ring in poly_coords:
            if len(ring) >= 3:
                p = ShpPolygon(ring)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area > 1e-6:
                    geoms.append(p)
        if not geoms and (layout.get("traces") or layout.get("polygons")):
            _, named, _ = assemble_planar_copper_geoms(layout)
            geoms = [g for _, g, _, _ in named if not g.is_empty and g.area > 1e-6]
        return board, layout, geoms

    layout = copy.deepcopy(source)
    board = coerce_board_mm(layout["board_mm"], "board_mm")
    geoms: list[Any] = []
    if layout.get("traces") or layout.get("polygons"):
        _, named, _ = assemble_planar_copper_geoms(layout)
        geoms = [g for _, g, _, _ in named if not g.is_empty and g.area > 1e-6]
    return board, layout, geoms


def _collect_all_vias(layout: dict[str, Any], board: list[float], sig_union: Any) -> list[dict[str, Any]]:
    vias: list[dict[str, Any]] = []
    for v in layout.get("vias") or []:
        vias.append({
            "name": str(v.get("name", f"V{len(vias)+1}")),
            "x": float(v["x"]),
            "y": float(v["y"]),
            "drill_mm": float(v.get("drill_mm", v.get("diameter_mm", 0.5))),
        })
    fences = layout.get("via_fences") or []
    if fences:
        from rf_agent.devices_v4.unified_planar_builder import expand_via_fences

        exp, _ = expand_via_fences(fences, board, {"SignalCopper": sig_union})
        for v in exp:
            vias.append({
                "name": str(v.get("name", f"FV{len(vias)+1}")),
                "x": float(v["x"]),
                "y": float(v["y"]),
                "drill_mm": float(v.get("drill_mm", v.get("diameter_mm", 0.5))),
            })
    return vias


def _write_planar_dxf(
    dxf_path: Path,
    board: list[float],
    layout: dict[str, Any],
    sig_geoms: list[Any],
    all_vias: list[dict[str, Any]],
) -> dict[str, Any]:
    import ezdxf

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    for lname, color in (
        ("BOARD_OUTLINE", 7),
        ("TOP_COPPER", 1),
        ("BOTTOM_GND", 3),
        ("DRILL_VIAS", 4),
        ("SMD_PADS", 2),
        ("PORTS_SILKSCREEN", 5),
    ):
        if lname not in doc.layers:
            doc.layers.add(lname, color=color)

    bx0, by0, bx1, by1 = board
    board_rect = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]
    msp.add_lwpolyline(board_rect, close=True, dxfattribs={"layer": "BOARD_OUTLINE"})
    msp.add_lwpolyline(board_rect, close=True, dxfattribs={"layer": "BOTTOM_GND"})
    for win in layout.get("ground_windows_mm") or []:
        wx0, wy0, wx1, wy1 = [float(c) for c in win]
        msp.add_lwpolyline(
            [(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)],
            close=True,
            dxfattribs={"layer": "BOTTOM_GND"},
        )

    b_box = shp_box(bx0, by0, bx1, by1)
    top_union = unary_union(sig_geoms).intersection(b_box) if sig_geoms else None
    copper_poly_count = 0
    if top_union is not None and not top_union.is_empty:
        polys = list(top_union.geoms) if hasattr(top_union, "geoms") else [top_union]
        for poly in polys:
            if poly.is_empty or poly.area <= 1e-6 or not hasattr(poly, "exterior"):
                continue
            pts_ext = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
            if len(pts_ext) >= 3:
                msp.add_lwpolyline(pts_ext, close=True, dxfattribs={"layer": "TOP_COPPER"})
                copper_poly_count += 1
            for hole in getattr(poly, "interiors", []):
                pts_h = [(float(x), float(y)) for x, y in hole.coords[:-1]]
                if len(pts_h) >= 3:
                    msp.add_lwpolyline(pts_h, close=True, dxfattribs={"layer": "TOP_COPPER"})

    for v in all_vias:
        msp.add_circle((float(v["x"]), float(v["y"])), radius=max(0.05, float(v["drill_mm"]) / 2.0), dxfattribs={"layer": "DRILL_VIAS"})

    for r in layout.get("resistors") or []:
        x1, y1 = float(r.get("x1", r.get("x", 0.0))), float(r.get("y1", r.get("y", 0.0)))
        x2, y2 = float(r.get("x2", x1)), float(r.get("y2", y1))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        pkg_name = str(r.get("smd_package", "0603")).upper()
        pkg = SMD_PACKAGES.get(pkg_name, SMD_PACKAGES["0603"])
        rw = float(r.get("width_mm", pkg["width_mm"]))
        if abs(x2 - x1) >= abs(y2 - y1):
            dx, dy = 0.5 * max(abs(x2 - x1), pkg["default_gap_mm"]), 0.5 * rw
        else:
            dx, dy = 0.5 * rw, 0.5 * max(abs(y2 - y1), pkg["default_gap_mm"])
        msp.add_lwpolyline(
            [(cx - dx, cy - dy), (cx + dx, cy - dy), (cx + dx, cy + dy), (cx - dx, cy + dy)],
            close=True,
            dxfattribs={"layer": "SMD_PADS"},
        )
        rval = r.get("resistance_ohm", r.get("ohms", 100.0))
        msp.add_text(
            f"{r.get('name', 'R')} {rval}ohm {pkg_name}",
            height=0.5,
            dxfattribs={"layer": "PORTS_SILKSCREEN"},
        ).set_placement((cx, cy))

    attach_all = bool(layout.get("attach_sma_connectors", False))
    for p in layout.get("ports") or []:
        px, py = float(p["x"]), float(p["y"])
        pw = float(p.get("width", 1.6))
        pname = str(p.get("name", "P"))
        sx, sy = sma_port_outward_dir(p, board)
        if abs(sx) > 0.5:
            msp.add_line((px, py - 0.5 * pw), (px, py + 0.5 * pw), dxfattribs={"layer": "PORTS_SILKSCREEN"})
        else:
            msp.add_line((px - 0.5 * pw, py), (px + 0.5 * pw, py), dxfattribs={"layer": "PORTS_SILKSCREEN"})
        msp.add_text(pname, height=0.8, dxfattribs={"layer": "PORTS_SILKSCREEN"}).set_placement((px + 0.6 * sx, py + 0.6 * sy))

        if attach_all or str(p.get("type", "lumped")).lower() == "sma":
            bl = SMA_EDGE_LAUNCH_SPEC["barrel_l_mm"]
            rb = SMA_EDGE_LAUNCH_SPEC["r_body_mm"]
            tl = SMA_EDGE_LAUNCH_SPEC["tab_l_mm"]
            tw = min(SMA_EDGE_LAUNCH_SPEC["tab_w_mm"], max(0.3, pw - 0.1))
            if abs(sx) > 0.5:
                bx_a, bx_b = (px - bl, px) if sx < 0 else (px, px + bl)
                msp.add_lwpolyline([(bx_a, py - rb), (bx_b, py - rb), (bx_b, py + rb), (bx_a, py + rb)], close=True, dxfattribs={"layer": "PORTS_SILKSCREEN"})
                tx_a, tx_b = (px, px + tl) if sx < 0 else (px - tl, px)
                msp.add_lwpolyline([(tx_a, py - 0.5 * tw), (tx_b, py - 0.5 * tw), (tx_b, py + 0.5 * tw), (tx_a, py + 0.5 * tw)], close=True, dxfattribs={"layer": "PORTS_SILKSCREEN"})
            else:
                by_a, by_b = (py - bl, py) if sy < 0 else (py, py + bl)
                msp.add_lwpolyline([(px - rb, by_a), (px + rb, by_a), (px + rb, by_b), (px - rb, by_b)], close=True, dxfattribs={"layer": "PORTS_SILKSCREEN"})
                ty_a, ty_b = (py, py + tl) if sy < 0 else (py - tl, py)
                msp.add_lwpolyline([(px - 0.5 * tw, ty_a), (px + 0.5 * tw, ty_a), (px + 0.5 * tw, ty_b), (px - 0.5 * tw, ty_b)], close=True, dxfattribs={"layer": "PORTS_SILKSCREEN"})

    doc.saveas(str(dxf_path))
    return {
        "dxf_path": str(dxf_path),
        "copper_polygons": copper_poly_count,
        "via_drills": len(all_vias),
        "layers": ["BOARD_OUTLINE", "TOP_COPPER", "BOTTOM_GND", "DRILL_VIAS", "SMD_PADS", "PORTS_SILKSCREEN"],
    }


def _export_planar_step(
    step_path: Path,
    board: list[float],
    layout: dict[str, Any],
    sig_geoms: list[Any],
    all_vias: list[dict[str, Any]],
) -> tuple[str, str | None]:
    try:
        from build123d import Align, Box, Compound, Cylinder, Face, Location, Plane, Polygon, Wire, export_step, extrude
    except ImportError:
        return "skipped_no_build123d", None

    bx0, by0, bx1, by1 = board
    sub = dict(layout.get("substrate") or {})
    h_sub = float(sub.get("height_mm", 0.762))
    t_cu = float(sub.get("copper_thickness_mm", 0.035))
    bw, bh = max(0.2, bx1 - bx0), max(0.2, by1 - by0)
    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

    solids: list[Any] = [
        Location((cx, cy, -0.5 * h_sub)) * Box(bw, bh, h_sub),
        Location((cx, cy, -h_sub - 0.5 * t_cu)) * Box(bw, bh, t_cu),
    ]

    b_box = shp_box(bx0, by0, bx1, by1)
    top_union = unary_union(sig_geoms).intersection(b_box) if sig_geoms else None
    if top_union is not None and not top_union.is_empty:
        polys = list(top_union.geoms) if hasattr(top_union, "geoms") else [top_union]
        for poly in polys:
            if poly.is_empty or poly.area <= 1e-6 or not hasattr(poly, "exterior"):
                continue
            ext_pts = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
            holes = [[(float(x), float(y)) for x, y in h.coords[:-1]] for h in getattr(poly, "interiors", []) if len(h.coords) >= 4]
            if len(ext_pts) >= 3:
                if holes:
                    outer_w = Wire.make_polygon([(x, y, 0.0) for x, y in ext_pts])
                    inner_ws = [Wire.make_polygon([(x, y, 0.0) for x, y in h]) for h in holes]
                    face = Face(outer_w, inner_ws)
                else:
                    face = Plane.XY * Polygon(*ext_pts)
                solids.append(extrude(face, amount=t_cu))

    via_h = h_sub + 2.0 * t_cu
    for v in all_vias:
        r_v = max(0.05, float(v["drill_mm"]) / 2.0)
        solids.append(Location((float(v["x"]), float(v["y"]), -0.5 * h_sub)) * Cylinder(radius=r_v, height=via_h))

    attach_all = bool(layout.get("attach_sma_connectors", False))
    for p in layout.get("ports") or []:
        if not (attach_all or str(p.get("type", "lumped")).lower() == "sma"):
            continue
        px, py = float(p["x"]), float(p["y"])
        pw = float(p.get("width", 1.6))
        sx, sy = sma_port_outward_dir(p, board)
        bl = SMA_EDGE_LAUNCH_SPEC["barrel_l_mm"]
        rb = SMA_EDGE_LAUNCH_SPEC["r_body_mm"]
        tl = SMA_EDGE_LAUNCH_SPEC["tab_l_mm"]
        tw = min(SMA_EDGE_LAUNCH_SPEC["tab_w_mm"], max(0.3, pw - 0.1))
        tt = SMA_EDGE_LAUNCH_SPEC["tab_t_mm"]
        zc = t_cu + 0.5 * tt
        if abs(sx) > 0.5:
            bx_mid = px + sx * (0.5 * bl)
            tx_mid = px - sx * (0.5 * tl)
            solids.append(Location((bx_mid, py, zc), (0, 90, 0)) * Cylinder(radius=rb, height=bl, align=(Align.CENTER, Align.CENTER, Align.CENTER)))
            solids.append(Location((tx_mid, py, zc)) * Box(tl, tw, tt))
        else:
            by_mid = py + sy * (0.5 * bl)
            ty_mid = py - sy * (0.5 * tl)
            solids.append(Location((px, by_mid, zc), (90, 0, 0)) * Cylinder(radius=rb, height=bl, align=(Align.CENTER, Align.CENTER, Align.CENTER)))
            solids.append(Location((px, ty_mid, zc)) * Box(tw, tl, tt))

    export_step(Compound(children=solids), str(step_path))
    return "exported", str(step_path)


def _write_bom(out_dir: Path, rows: list[dict[str, Any]]) -> tuple[str, str]:
    csv_path = out_dir / "bom.csv"
    json_path = out_dir / "bom.json"
    fieldnames = ["item", "category", "designator", "part_description", "qty", "specs_json"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for idx, r in enumerate(rows, start=1):
            w.writerow({
                "item": idx,
                "category": r["category"],
                "designator": r["designator"],
                "part_description": r["part_description"],
                "qty": r["qty"],
                "specs_json": json.dumps(r.get("specs") or {}, ensure_ascii=False),
            })
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(csv_path), str(json_path)


def export_manufacturing_package(
    compiled: CompiledModel | dict[str, Any],
    out_dir: str | Path,
    *,
    device_name: str = "rf_device",
    export_dxf: bool = True,
    export_step: bool = True,
    export_bom: bool = True,
) -> dict[str, Any]:
    """Export PCB/CNC manufacturing files (DXF, mechanical STEP, and BOM CSV/JSON)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(device_name or "rf_device")).strip("_") or "rf_device"

    is_solid3d = (isinstance(compiled, CompiledModel) and compiled.kind == "solid_3d") or (
        isinstance(compiled, dict) and compiled.get("kind") == "solid_3d"
    )
    result: dict[str, Any] = {"status": "EXPORTED", "device_name": safe_name, "kind": "solid_3d" if is_solid3d else "planar_25d", "out_dir": str(out_p)}

    if is_solid3d:
        ir_dict = compiled.legacy_layout if isinstance(compiled, CompiledModel) else dict(compiled.get("solid_3d_ir") or {})
        src_step = Path(compiled.step_path) if isinstance(compiled, CompiledModel) else Path(str(compiled.get("step_path") or ""))
        ports = list(ir_dict.get("ports") or (compiled.get("ports") if isinstance(compiled, dict) else []) or [])
        if export_step and src_step.is_file():
            dst_step = out_p / f"{safe_name}.step"
            if src_step.resolve() != dst_step.resolve():
                shutil.copy2(src_step, dst_step)
            result["step_path"] = str(dst_step)
            result["step_status"] = "exported"
        if export_dxf:
            result["dxf_status"] = "not_applicable_solid_3d"
        if export_bom:
            rows = [
                {
                    "category": "CNC_METAL_BLOCK",
                    "designator": "WG1",
                    "part_description": f"CNC Machined Waveguide/Cavity Block ({safe_name})",
                    "qty": 1,
                    "specs": {
                        "material": ir_dict.get("material", "vacuum_in_copper"),
                        "fillet_edges_mm": ir_dict.get("fillet_edges_mm", 0.35),
                        "expected_volumes_mm3": compiled.expected_volumes_mm3 if isinstance(compiled, CompiledModel) else compiled.get("expected_volumes_mm3"),
                    },
                }
            ]
            if ports:
                pnames = ", ".join(str(p.get("name", f"P{i+1}")) for i, p in enumerate(ports))
                p0 = ports[0]
                rows.append({
                    "category": "WAVEGUIDE_FLANGE",
                    "designator": pnames,
                    "part_description": f"Waveguide Flange Interface ({p0.get('a_mm', 8.636)}x{p0.get('b_mm', 4.318)} mm)",
                    "qty": len(ports),
                    "specs": {"a_mm": p0.get("a_mm"), "b_mm": p0.get("b_mm"), "modes_audited": p0.get("modes", 2)},
                })
            csv_p, json_p = _write_bom(out_p, rows)
            result["bom_csv_path"] = csv_p
            result["bom_json_path"] = json_p
            result["bom_items"] = len(rows)
        return result

    board, layout, sig_geoms = _extract_copper_polygons_from_source(compiled)
    b_box = shp_box(*board)
    sig_union = unary_union(sig_geoms).intersection(b_box) if sig_geoms else b_box
    all_vias = _collect_all_vias(layout, board, sig_union)

    if export_dxf:
        dxf_info = _write_planar_dxf(out_p / f"{safe_name}.dxf", board, layout, sig_geoms, all_vias)
        result.update(dxf_info)
    if export_step:
        st_status, st_path = _export_planar_step(out_p / f"{safe_name}.step", board, layout, sig_geoms, all_vias)
        result["step_status"] = st_status
        if st_path:
            result["step_path"] = st_path

    if export_bom:
        sub = dict(layout.get("substrate") or {})
        bw = round(board[2] - board[0], 3)
        bh = round(board[3] - board[1], 3)
        rows: list[dict[str, Any]] = [
            {
                "category": "PCB_LAMINATE",
                "designator": "PCB1",
                "part_description": f"{sub.get('name', 'RO4350B')} h={sub.get('height_mm', 0.762)}mm Cu={sub.get('copper_thickness_mm', 0.035)}mm ({bw}x{bh} mm)",
                "qty": 1,
                "specs": {
                    "er": sub.get("er", 3.66),
                    "tand": sub.get("tand", 0.0037),
                    "height_mm": sub.get("height_mm", 0.762),
                    "copper_thickness_mm": sub.get("copper_thickness_mm", 0.035),
                    "board_mm": board,
                },
            }
        ]
        via_groups: dict[float, list[str]] = {}
        for v in all_vias:
            d = round(float(v["drill_mm"]), 3)
            via_groups.setdefault(d, []).append(str(v["name"]))
        for d, names in sorted(via_groups.items()):
            des = names[0] if len(names) == 1 else f"{names[0]}..{names[-1]}"
            rows.append({
                "category": "PLATED_VIA",
                "designator": des,
                "part_description": f"Plated Through Via (PTH) Drill {d:.3f} mm",
                "qty": len(names),
                "specs": {"drill_mm": d},
            })

        res_groups: dict[tuple[float, str], list[dict[str, Any]]] = {}
        for r in layout.get("resistors") or []:
            val = round(float(r.get("resistance_ohm", r.get("ohms", 100.0))), 3)
            pkg = str(r.get("smd_package", "0603")).upper()
            res_groups.setdefault((val, pkg), []).append(r)
        for (val, pkg), items in sorted(res_groups.items()):
            rows.append({
                "category": "SMD_RESISTOR",
                "designator": ", ".join(str(x.get("name", f"R{i+1}")) for i, x in enumerate(items)),
                "part_description": f"SMD Thick-Film Resistor {val:g} ohm EIA {pkg}",
                "qty": len(items),
                "specs": {"resistance_ohm": val, "smd_package": pkg},
            })

        attach_all = bool(layout.get("attach_sma_connectors", False))
        sma_ports = [p for p in (layout.get("ports") or []) if attach_all or str(p.get("type", "lumped")).lower() == "sma"]
        if sma_ports:
            rows.append({
                "category": "RF_CONNECTOR",
                "designator": ", ".join(str(p.get("name", f"P{i+1}")) for i, p in enumerate(sma_ports)),
                "part_description": "50-ohm Edge-Launch Female SMA Connector (PTFE dielectric, r_in=0.635mm)",
                "qty": len(sma_ports),
                "specs": {
                    "ports": [{"name": p.get("name"), "axis": p.get("axis"), "x_mm": p.get("x"), "y_mm": p.get("y")} for p in sma_ports],
                    "connector_spec_mm": SMA_EDGE_LAUNCH_SPEC,
                },
            })

        csv_p, json_p = _write_bom(out_p, rows)
        result["bom_csv_path"] = csv_p
        result["bom_json_path"] = json_p
        result["bom_items"] = len(rows)

    return result
