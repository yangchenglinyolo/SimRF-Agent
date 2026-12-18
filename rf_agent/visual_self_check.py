"""Multimodal 3D visual self-check, contact-sheet stitching, and pre/post-solve integrity verification."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageChops, ImageDraw
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union


_VIEW_TITLES: dict[str, str] = {
    "iso": "ISO (3D Isometric)",
    "top": "TOP (XY Plan / Copper)",
    "side": "SIDE (XZ Stackup)",
    "front": "FRONT (YZ Ports & Z)",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bbox_overlaps_3d(a: list[float], b: list[float], tol: float = 1e-4) -> bool:
    return (
        a[0] <= b[3] + tol and a[3] >= b[0] - tol
        and a[1] <= b[4] + tol and a[4] >= b[1] - tol
        and a[2] <= b[5] + tol and a[5] >= b[2] - tol
    )


def _bbox_overlaps_xy(a: list[float], b: list[float], tol: float = 1e-4) -> bool:
    return a[0] <= b[3] + tol and a[3] >= b[0] - tol and a[1] <= b[4] + tol and a[4] >= b[1] - tol


def _crop_uniform_border(im: Image.Image, *, pad: int = 12) -> Image.Image:
    """Trim excessive near-white studio margin around PyVista plots without clipping legends or triads."""
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg).point(lambda v: 0 if v <= 6 else 255)
    bbox = diff.getbbox()
    if not bbox:
        return im
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(im.width, bbox[2] + pad)
    y1 = min(im.height, bbox[3] + pad)
    return im.crop((x0, y0, x1, y1))


def stitch_multiview_contact_sheet(
    view_paths: dict[str, str | Path],
    output_path: str | Path,
    *,
    title: str = "",
    max_dim: int = 1280,
) -> Path:
    """Stitch iso/top/side/front PNG views into a labeled 2x2 contact sheet <= max_dim pixels wide."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered_keys = [k for k in ("iso", "top", "side", "front") if k in view_paths and Path(view_paths[k]).is_file()]
    for k, p in view_paths.items():
        if k not in ordered_keys and Path(p).is_file():
            ordered_keys.append(k)
    if not ordered_keys:
        raise FileNotFoundError("No valid rendered PNG views supplied to stitch_multiview_contact_sheet")

    imgs: list[tuple[str, Image.Image]] = []
    for k in ordered_keys[:4]:
        with Image.open(view_paths[k]) as im:
            imgs.append((k, _crop_uniform_border(im.convert("RGB"))))

    cols = 1 if len(imgs) == 1 else 2
    rows = 1 if len(imgs) <= 2 else 2
    title_h = 34 if title else 0
    cap_h = 24
    pad = 8
    tile_w = max(240, (int(max_dim) - pad * (cols + 1)) // cols)
    first_w, first_h = imgs[0][1].size
    tile_h = max(180, min(540, round(tile_w * (first_h / max(first_w, 1)))))

    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = title_h + pad + rows * (cap_h + tile_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (244, 247, 245))
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.rectangle([0, 0, canvas_w, title_h], fill=(24, 42, 36))
        draw.text((12, 9), str(title)[:110], fill=(240, 248, 244))

    for idx, (key, im) in enumerate(imgs):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = title_h + pad + r * (cap_h + tile_h + pad)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + cap_h], fill=(42, 64, 56))
        draw.text((x0 + 8, y0 + 5), _VIEW_TITLES.get(key, key.upper()), fill=(255, 255, 255))
        scale = min(tile_w / max(im.width, 1), tile_h / max(im.height, 1))
        nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        tile_bg = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
        tile_bg.paste(resized, ((tile_w - nw) // 2, (tile_h - nh) // 2))
        canvas.paste(tile_bg, (x0, y0 + cap_h))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + cap_h + tile_h], outline=(170, 186, 178), width=1)

    canvas.save(out, format="PNG", optimize=True)
    return out


def evaluate_3d_solid_integrity(
    solid_checks: dict[str, Any],
    sheet_checks: dict[str, Any],
    *,
    is_waveguide: bool = False,
    tol_mm: float = 0.06,
) -> dict[str, Any]:
    """Deterministic 3D bbox & face-contact verification for floating, shorts, and port alignment."""
    floating: list[str] = []
    short_circuit: list[str] = []
    port_align: list[str] = []

    solids = {
        str(k): v
        for k, v in (solid_checks or {}).items()
        if isinstance(v, dict) and isinstance(v.get("bounding_box"), (list, tuple)) and len(v["bounding_box"]) == 6
    }
    sheets = {
        str(k): v
        for k, v in (sheet_checks or {}).items()
        if isinstance(v, dict) and isinstance(v.get("bounding_box"), (list, tuple)) and len(v["bounding_box"]) == 6
    }

    if is_waveguide:
        wg = solids.get("WaveguideAir")
        if wg is None:
            floating.append("missing_solid:WaveguideAir")
        wg_bb = [float(x) for x in wg["bounding_box"]] if wg else None
        port_names = [n for n in sorted(sheets) if n.lower().startswith("p")]
        for pname in port_names:
            pbb = [float(x) for x in sheets[pname]["bounding_box"]]
            spans = [abs(pbb[3] - pbb[0]), abs(pbb[4] - pbb[1]), abs(pbb[5] - pbb[2])]
            if sum(1 for d in spans if d > 1e-3) < 2:
                port_align.append(f"degenerate_port_sheet:{pname}")
            elif wg_bb is not None and not _bbox_overlaps_3d(pbb, wg_bb, tol=tol_mm):
                port_align.append(f"port_disconnected_from_waveguide:{pname}")
        for i, n1 in enumerate(port_names):
            b1 = [float(x) for x in sheets[n1]["bounding_box"]]
            for n2 in port_names[i + 1 :]:
                b2 = [float(x) for x in sheets[n2]["bounding_box"]]
                if _bbox_overlaps_3d(b1, b2, tol=-1e-4):
                    short_circuit.append(f"overlapping_ports:{n1},{n2}")
        all_defects = floating + short_circuit + port_align
        return {
            "passed": len(all_defects) == 0,
            "floating_defects": floating,
            "short_circuit_defects": short_circuit,
            "port_alignment_defects": port_align,
            "total_defects": len(all_defects),
            "checked_ports": port_names,
            "checked_solids": sorted(solids.keys()),
        }

    # Planar / multilayer checks
    gnd_names = [n for n in solids if n.lower().startswith("ground") or n.lower() in ("gnd", "bottom_gnd")]
    sub_names = [
        n for n, v in solids.items()
        if "sub" in n.lower() or "diel" in n.lower() or any(t in str(v.get("material", "")).lower() for t in ("ro4", "ro3", "fr4", "duroid", "rt5", "rogers", "teflon"))
    ]
    air_names = {n for n, v in solids.items() if "air" in n.lower() or "rad" in n.lower() or str(v.get("material", "")).lower() in ("vacuum", "air")}
    sma_names = {n for n in solids if n.lower().startswith("sma_")}
    metal_names = [
        n for n, v in solids.items()
        if n not in gnd_names and n not in sub_names and n not in air_names and n not in sma_names
        and ("copper" in str(v.get("material", "")).lower() or "pec" in str(v.get("material", "")).lower() or "sig" in n.lower() or "patch" in n.lower() or "via" in n.lower())
    ]

    sub_bbs = [[float(x) for x in solids[n]["bounding_box"]] for n in sub_names]
    gnd_bbs = [[float(x) for x in solids[n]["bounding_box"]] for n in gnd_names]
    sub_zmin = min((bb[2] for bb in sub_bbs), default=None)
    gnd_zmin = min((bb[2] for bb in gnd_bbs), default=None)
    gnd_zmax = max((bb[5] for bb in gnd_bbs), default=None)
    # Bottom-ground reference plane excluding SIW fence vias that are united into Ground and reach z=0
    bottom_gnd_bbs = [
        [bb[0], bb[1], bb[2], bb[3], bb[4], min(bb[5], sub_zmin) if sub_zmin is not None else bb[5]]
        for bb in gnd_bbs
        if sub_zmin is None or bb[2] <= sub_zmin + 1e-3
    ] or gnd_bbs

    for gname in gnd_names:
        gbb = [float(x) for x in solids[gname]["bounding_box"]]
        if sub_bbs and not any(_bbox_overlaps_3d(gbb, sbb, tol=tol_mm) for sbb in sub_bbs):
            floating.append(f"floating_ground:{gname}")

    sig_bbs: list[list[float]] = []
    for mname in metal_names:
        mbb = [float(x) for x in solids[mname]["bounding_box"]]
        is_via_like = any(tok in mname.lower() for tok in ("via", "fence", "shield", "probe", "short", "pin", "post"))
        if not is_via_like:
            sig_bbs.append(mbb)
            if sub_bbs and not any(_bbox_overlaps_3d(mbb, sbb, tol=tol_mm) for sbb in sub_bbs):
                floating.append(f"floating_solid:{mname}")
            if (gnd_zmin is not None and mbb[5] <= gnd_zmin + 1e-4) or any(
                _bbox_overlaps_3d(mbb, gbb, tol=-1e-4) for gbb in bottom_gnd_bbs
            ):
                short_circuit.append(f"short_to_ground:{mname}")

    min_sig_zmin = min((bb[2] for bb in sig_bbs), default=None)

    if sma_names:
        body_bbs = [[float(x) for x in solids[n]["bounding_box"]] for n in sorted(sma_names) if n.lower().endswith("_body")]
        for sn in sorted(sma_names):
            sbb = [float(x) for x in solids[sn]["bounding_box"]]
            sn_l = sn.lower()
            if sn_l.endswith("_pin"):
                if sig_bbs and not any(_bbox_overlaps_3d(sbb, bb, tol=tol_mm) for bb in sig_bbs):
                    floating.append(f"floating_sma_pin:{sn}")
                if any(_bbox_overlaps_3d(sbb, gbb, tol=-1e-4) for gbb in bottom_gnd_bbs):
                    short_circuit.append(f"sma_pin_short_to_ground:{sn}")
            elif sn_l.endswith("_body"):
                if gnd_bbs and not any(_bbox_overlaps_3d(sbb, gbb, tol=tol_mm) for gbb in gnd_bbs):
                    floating.append(f"floating_sma_body:{sn}")
            elif sn_l.endswith("_cap"):
                if body_bbs and not any(_bbox_overlaps_3d(sbb, bbb, tol=tol_mm) for bbb in body_bbs):
                    floating.append(f"floating_sma_cap:{sn}")

    # Lumped / resistor sheets
    res_names = [
        n for n in sorted(sheets)
        if ("0805" in n or n.lower().startswith("r_") or bool(re.match(r"^(?:R\d+|RLC|Res)", n, re.I)))
        and not bool(re.fullmatch(r"P\d+(?:_sheet)?", n, re.I))
    ]
    z_gnd_plane = sub_zmin if sub_zmin is not None else gnd_zmax
    for rname in res_names:
        rbb = [float(x) for x in sheets[rname]["bounding_box"]]
        if sig_bbs and not any(_bbox_overlaps_3d(rbb, sbb, tol=tol_mm) for sbb in sig_bbs):
            floating.append(f"floating_component:{rname}")
        if z_gnd_plane is not None and "shunt" not in rname.lower() and rbb[2] <= z_gnd_plane + 1e-4:
            short_circuit.append(f"component_shorted_to_ground:{rname}")

    # Port sheets
    port_names = [
        n for n in sorted(sheets)
        if ("0805" not in n) and (
            bool(re.fullmatch(r"P\d+(?:_sheet)?", n, re.I))
            or bool(re.match(r"^Port\d*(?:_sheet)?$", n, re.I))
            or (n.startswith("P") and "_sheet" in n)
            or (n.startswith("SMA_") and "PortSheet" in n)
        )
    ]
    for idx_p, pname in enumerate(port_names):
        pbb = [float(x) for x in sheets[pname]["bounding_box"]]
        spans = [abs(pbb[3] - pbb[0]), abs(pbb[4] - pbb[1]), abs(pbb[5] - pbb[2])]
        if sum(1 for d in spans if d > 1e-3) < 2:
            port_align.append(f"degenerate_port_sheet:{pname}")
            continue
        if pname.startswith("SMA_") and sma_names:
            pin_bbs = [[float(x) for x in solids[n]["bounding_box"]] for n in sorted(sma_names) if n.lower().endswith("_pin")]
            if pin_bbs and not any(_bbox_overlaps_3d(pbb, pb, tol=tol_mm) for pb in pin_bbs):
                port_align.append(f"port_disconnected_from_sma_pin:{pname}")
            continue
        if sub_bbs and not any(_bbox_overlaps_xy(pbb, sbb, tol=tol_mm) for sbb in sub_bbs):
            port_align.append(f"port_outside_substrate:{pname}")
        if sig_bbs and not any(_bbox_overlaps_3d(pbb, sbb, tol=tol_mm) for sbb in sig_bbs):
            port_align.append(f"port_disconnected_from_trace:{pname}")
        if gnd_zmax is not None and pbb[2] > gnd_zmax + tol_mm:
            port_align.append(f"port_z_gap_above_ground:{pname}")
        if min_sig_zmin is not None and pbb[5] < min_sig_zmin - tol_mm:
            port_align.append(f"port_z_below_signal:{pname}")
        for other in port_names[idx_p + 1 :]:
            obb = [float(x) for x in sheets[other]["bounding_box"]]
            if _bbox_overlaps_3d(pbb, obb, tol=-1e-4):
                short_circuit.append(f"overlapping_ports:{pname},{other}")

    all_defects = floating + short_circuit + port_align
    return {
        "passed": len(all_defects) == 0,
        "floating_defects": floating,
        "short_circuit_defects": short_circuit,
        "port_alignment_defects": port_align,
        "total_defects": len(all_defects),
        "checked_ports": port_names,
        "checked_solids": sorted(solids.keys()),
    }


def _polygon_to_coords(g: Any) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in g.exterior.coords[:-1]]


def _assemble_planar_copper_geoms(
    layout_args: dict[str, Any],
    *,
    apply_corner_fill: bool = True,
) -> tuple[list[float], list[tuple[str, Any, list[list[float]], float]], Any]:
    """Assemble planar 2D copper polygons via Single-Source-of-Truth compiler_2d."""
    from rf_agent.modeling.compiler_2d import assemble_planar_copper_geoms

    return assemble_planar_copper_geoms(layout_args, apply_corner_fill=apply_corner_fill)


def audit_planar_polygon_defects(
    layout_args: dict[str, Any],
    *,
    check_corner_notches: bool = True,
    min_clearance_mm: float = 0.2,
    grid_mm: float = 0.1,
) -> dict[str, Any]:
    """Run fine-grained 2D polygon topology checks that 3D bbox overlap alone misses.

    Detects:
      1. corner_notch: outer step notches at orthogonal flat-cap trace junctions (when auto_fill_corners=False)
      2. trace_disconnection / floating_xy_island: including <1.5 mm micro-gaps separating ports or leaving islands
      3. clearance_violation / out_of_board: gaps < min_clearance_mm between disjoint islands or copper outside board
      4. port_contact_defect: disconnected, edge-only, shifted, or oversized lumped ports (<85% width overlap)
      5. resistor_contact_defect: floating, single-ended disconnected, or over-buried lumped resistors
      6. off_grid_geometry: trace/port coordinates off grid_mm (recorded cleanly)
    And synthesizes Set-of-Mark (SoM) indexed ROI descriptors + single-step repair_hints for small LLMs.
    """
    from rf_agent.devices_v4.unified_planar_builder import _auto_fill_orthogonal_corners

    traces = list(layout_args.get("traces") or [])
    ports = list(layout_args.get("ports") or [])
    resistors = list(layout_args.get("resistors") or [])
    if not layout_args.get("board_mm"):
        return {"passed": True, "defects": [], "warnings": [], "marks": [], "repair_hints": [], "metrics": {}}

    board, named_geoms, merged = _assemble_planar_copper_geoms(layout_args, apply_corner_fill=True)
    bx0, by0, bx1, by1 = board
    board_box = box(bx0, by0, bx1, by1)

    marks: list[dict[str, Any]] = []
    defects: list[str] = []
    warnings: list[str] = []
    repair_hints: list[str] = []
    next_id = 1

    def _add_mark(
        *,
        status: str,
        category: str,
        label: str,
        loc: tuple[float, float],
        span_mm: float = 1.8,
        bbox: list[float] | None = None,
        defect_code: str | None = None,
        hint: str | None = None,
    ) -> None:
        nonlocal next_id
        mid = f"M{next_id}"
        next_id += 1
        entry = {
            "mark_id": mid,
            "status": status,
            "category": category,
            "label": label,
            "center_mm": [round(float(loc[0]), 3), round(float(loc[1]), 3)],
            "window_mm": round(max(4.0, min(8.0, float(span_mm))), 2),
            "bbox_mm": [round(float(v), 4) for v in bbox] if bbox else None,
        }
        if hint:
            entry["repair_hint"] = hint
        marks.append(entry)
        if status == "FAIL":
            code = defect_code or f"{category}:{label}"
            defects.append(code)
            if hint:
                repair_hints.append(f"[{mid}] {hint}")

    # 1. Board containment
    if not merged.is_empty and not board_box.buffer(1e-5).covers(merged):
        outside = merged.difference(board_box)
        ob = outside.bounds if not outside.is_empty else merged.bounds
        oc = (0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3]))
        _add_mark(
            status="FAIL",
            category="out_of_board",
            label="copper_outside_board",
            loc=oc,
            span_mm=max(ob[2] - ob[0], ob[3] - ob[1], 2.0) * 2.2,
            bbox=list(ob),
            defect_code="out_of_board:copper",
            hint=f"Keep all trace copper inside board_mm [{bx0}, {by0}, {bx1}, {by1}] near ({oc[0]:.2f}, {oc[1]:.2f}).",
        )

    # 2. Orthogonal flat-cap corner notches (when auto_fill_corners=False)
    if check_corner_notches and traces and not bool(layout_args.get("auto_fill_corners", True)):
        _, _, raw_merged = _assemble_planar_copper_geoms(layout_args, apply_corner_fill=False)
        for idx_f, fcoords in enumerate(_auto_fill_orthogonal_corners(traces, board=board)):
            fp = Polygon(fcoords)
            diff = fp.difference(raw_merged) if not raw_merged.is_empty else fp
            if not diff.is_empty and diff.area > 1e-3:
                db = diff.bounds
                dx, dy = db[2] - db[0], db[3] - db[1]
                cx, cy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                _add_mark(
                    status="FAIL",
                    category="corner_notch",
                    label=f"step_notch_{idx_f}",
                    loc=(cx, cy),
                    span_mm=max(4.0, 4.0 * max(dx, dy)),
                    bbox=list(db),
                    defect_code=f"corner_notch:({cx:.2f},{cy:.2f})",
                    hint=(
                        f"Missing {dx:.2f}x{dy:.2f} mm outer corner at ({cx:.2f}, {cy:.2f}) due to flat-cap trace join; "
                        "enable auto_fill_corners=True or extend outer corner vertex."
                    ),
                )

    # Collect port segments/rects
    port_infos: list[tuple[str, Any, list[float], float, str, float, float]] = []
    for pidx, p in enumerate(ports):
        pname = str(p.get("name", f"P{pidx + 1}"))
        axis = str(p.get("axis", "X")).upper()
        px, py = float(p["x"]), float(p["y"])
        pw = float(p["width"])
        if axis == "X":
            pseg = LineString([(px, py - pw / 2.0), (px, py + pw / 2.0)])
            pbb = [px, py - pw / 2.0, px, py + pw / 2.0]
        else:
            pseg = LineString([(px - pw / 2.0, py), (px + pw / 2.0, py)])
            pbb = [px - pw / 2.0, py, px + pw / 2.0, py]
        port_infos.append((pname, pseg, pbb, pw, axis, px, py))

    # 3. Island connectivity, micro-gap disconnections & clearance checks
    allow_em_coupling = bool(layout_args.get("allow_em_coupling", False))
    islands = list(merged.geoms) if (not merged.is_empty and hasattr(merged, "geoms")) else ([merged] if not merged.is_empty else [])
    island_ports: list[list[str]] = [[] for _ in islands]
    for ii, isl in enumerate(islands):
        isl_buf = isl.buffer(0.05)
        for pname, pseg, *_ in port_infos:
            if isl_buf.intersects(pseg):
                island_ports[ii].append(pname)

    em_parent = list(range(len(islands)))

    def _em_find(x: int) -> int:
        while em_parent[x] != x:
            em_parent[x] = em_parent[em_parent[x]]
            x = em_parent[x]
        return x

    if allow_em_coupling and len(islands) > 1:
        for ia in range(len(islands)):
            for ib in range(ia + 1, len(islands)):
                if float(islands[ia].distance(islands[ib])) <= 1.5 + 1e-5:
                    ra, rb = _em_find(ia), _em_find(ib)
                    if ra != rb:
                        em_parent[rb] = ra

    port_island_roots = {_em_find(ii) for ii, pnames in enumerate(island_ports) if pnames}

    for ii, isl in enumerate(islands):
        is_em_linked = allow_em_coupling and (_em_find(ii) in port_island_roots)
        if not island_ports[ii] and not is_em_linked:
            ib = isl.bounds
            cx, cy = 0.5 * (ib[0] + ib[2]), 0.5 * (ib[1] + ib[3])
            hint = f"Connect isolated copper piece near ({cx:.2f}, {cy:.2f}) to the main signal trace or remove stray stub."
            if islands and len(islands) > 1:
                other_pts = [
                    (jj, nearest_points(isl, islands[jj]), isl.distance(islands[jj]))
                    for jj in range(len(islands))
                    if jj != ii
                ]
                nearest_jj, (pt_a, pt_b), dist_mm = min(other_pts, key=lambda x: x[2])
                mx, my = 0.5 * (pt_a.x + pt_b.x), 0.5 * (pt_a.y + pt_b.y)
                cx, cy = mx, my
                hint = (
                    f"Bridge {dist_mm:.2f} mm micro-gap at ({mx:.2f}, {my:.2f}) between ({pt_a.x:.2f},{pt_a.y:.2f}) "
                    f"and ({pt_b.x:.2f},{pt_b.y:.2f})."
                )
            _add_mark(
                status="FAIL",
                category="floating_xy_island",
                label=f"island_{ii}",
                loc=(cx, cy),
                span_mm=5.0,
                bbox=list(ib),
                defect_code=f"floating_xy_island:island_{ii}",
                hint=hint,
            )

    if len(port_infos) >= 2 and islands:
        # Check if all ports share at least one connected island (or EM-coupled resonator chain when allow_em_coupling=True)
        max_ports_on_one = max((len(pnames) for pnames in island_ports), default=0)
        all_ports_em_connected = allow_em_coupling and len(port_island_roots) == 1
        if max_ports_on_one < len(port_infos) and not all_ports_em_connected:
            # Find closest pair of port-bearing islands to locate the exact disconnection gap
            port_island_ids = [ii for ii, pnames in enumerate(island_ports) if pnames]
            if len(port_island_ids) >= 2:
                best_pair = None
                for ai in range(len(port_island_ids)):
                    for bi in range(ai + 1, len(port_island_ids)):
                        ia, ib_idx = port_island_ids[ai], port_island_ids[bi]
                        d_gap = islands[ia].distance(islands[ib_idx])
                        if best_pair is None or d_gap < best_pair[0]:
                            best_pair = (d_gap, ia, ib_idx)
                if best_pair is not None:
                    d_gap, ia, ib_idx = best_pair
                    pt_a, pt_b = nearest_points(islands[ia], islands[ib_idx])
                    mx, my = 0.5 * (pt_a.x + pt_b.x), 0.5 * (pt_a.y + pt_b.y)
                    _add_mark(
                        status="FAIL",
                        category="trace_disconnection",
                        label=f"{'+'.join(island_ports[ia])}_vs_{'+'.join(island_ports[ib_idx])}",
                        loc=(mx, my),
                        span_mm=max(4.5, d_gap * 4.0),
                        bbox=[min(pt_a.x, pt_b.x), min(pt_a.y, pt_b.y), max(pt_a.x, pt_b.x), max(pt_a.y, pt_b.y)],
                        defect_code=f"trace_disconnection:gap_{d_gap:.2f}mm",
                        hint=(
                            f"Port groups {island_ports[ia]} and {island_ports[ib_idx]} are separated by a {d_gap:.2f} mm break; "
                            f"extend trace from ({pt_a.x:.2f}, {pt_a.y:.2f}) to ({pt_b.x:.2f}, {pt_b.y:.2f})."
                        ),
                    )

    for ii in range(len(islands)):
        for jj in range(ii + 1, len(islands)):
            d_clr = float(islands[ii].distance(islands[jj]))
            if 0.0 < d_clr < float(min_clearance_mm) - 1e-5:
                pt_a, pt_b = nearest_points(islands[ii], islands[jj])
                mx, my = 0.5 * (pt_a.x + pt_b.x), 0.5 * (pt_a.y + pt_b.y)
                _add_mark(
                    status="FAIL",
                    category="clearance_violation",
                    label=f"gap_{d_clr:.2f}mm",
                    loc=(mx, my),
                    span_mm=4.5,
                    bbox=[min(pt_a.x, pt_b.x), min(pt_a.y, pt_b.y), max(pt_a.x, pt_b.x), max(pt_a.y, pt_b.y)],
                    defect_code=f"clearance_violation:{d_clr:.3f}mm<0.2mm",
                    hint=(
                        f"Copper gap {d_clr:.3f} mm at ({mx:.2f}, {my:.2f}) is below minimum {min_clearance_mm:.2f} mm clearance; "
                        "either increase trace separation >=0.2 mm or intentionally join them."
                    ),
                )

    # 4. Port face-contact, flushness & centering
    for pname, pseg, pbb, pw, axis, px, py in port_infos:
        edge_ok = (
            (math.isclose(px, bx0, abs_tol=1e-4) or math.isclose(px, bx1, abs_tol=1e-4))
            if axis == "X"
            else (math.isclose(py, by0, abs_tol=1e-4) or math.isclose(py, by1, abs_tol=1e-4))
        )
        touch = merged.intersection(pseg.buffer(0.05)) if not merged.is_empty else Polygon()
        if touch.is_empty:
            overlap_len = 0.0
        else:
            tb = touch.bounds
            overlap_len = float(tb[3] - tb[1]) if axis == "X" else float(tb[2] - tb[0])
        if not edge_ok or overlap_len < 0.05:
            _add_mark(
                status="FAIL",
                category="port_contact_defect",
                label=pname,
                loc=(px, py),
                span_mm=max(4.5, pw * 2.4),
                bbox=pbb,
                defect_code=f"port_disconnected_from_trace:{pname}",
                hint=(
                    f"Port {pname} at ({px:.2f}, {py:.2f}) is not touching copper on board edge; "
                    f"snap edge coordinate to board_mm and align trace endpoint/y,width={pw:.2f}."
                ),
            )
        elif overlap_len < 0.85 * pw:
            _add_mark(
                status="FAIL",
                category="port_contact_defect",
                label=pname,
                loc=(px, py),
                span_mm=max(4.5, pw * 2.4),
                bbox=pbb,
                defect_code=f"port_misaligned_or_undersized:{pname}",
                hint=(
                    f"Port {pname} width {pw:.2f} mm only overlaps copper by {overlap_len:.2f} mm (<85%); "
                    f"re-center {pname} or match its width to the connected feed trace."
                ),
            )

    # 5. Resistor dual-end contact & exposed fraction
    for ridx, res in enumerate(resistors):
        rname = str(res.get("name", f"R_{ridx}"))
        if {"x0", "y0", "x1", "y1"} <= set(res):
            rx0, ry0, rx1, ry1 = min(float(res["x0"]), float(res["x1"])), min(float(res["y0"]), float(res["y1"])), max(float(res["x0"]), float(res["x1"])), max(float(res["y0"]), float(res["y1"]))
            raxis = str(res.get("axis", "Y" if (ry1 - ry0) >= (rx1 - rx0) else "X")).upper()
        else:
            cx, cy = float(res["x"]), float(res["y"])
            rw, rl = float(res.get("width_mm", 0.8)), float(res.get("length_mm", 0.8))
            raxis = str(res.get("axis", "X")).upper()
            dx_r, dy_r = (rl, rw) if raxis == "X" else (rw, rl)
            rx0, ry0, rx1, ry1 = cx - dx_r / 2.0, cy - dy_r / 2.0, cx + dx_r / 2.0, cy + dy_r / 2.0
        rbox = box(rx0, ry0, rx1, ry1)
        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        rspan = max(rx1 - rx0, ry1 - ry0)
        if raxis == "Y":
            end_a = box(rx0, ry0, rx1, min(ry1, ry0 + 0.15))
            end_b = box(rx0, max(ry0, ry1 - 0.15), rx1, ry1)
        else:
            end_a = box(rx0, ry0, min(rx1, rx0 + 0.15), ry1)
            end_b = box(max(rx0, rx1 - 0.15), ry0, rx1, ry1)
        ov_a = float(merged.intersection(end_a).area) if not merged.is_empty else 0.0
        ov_b = float(merged.intersection(end_b).area) if not merged.is_empty else 0.0
        exposed_frac = float(rbox.difference(merged).area / max(rbox.area, 1e-9)) if not merged.is_empty else 1.0
        if ov_a < 0.005 or ov_b < 0.005:
            missing_side = []
            if ov_a < 0.005:
                missing_side.append("bottom/left" if raxis == "Y" else "left")
            if ov_b < 0.005:
                missing_side.append("top/right" if raxis == "Y" else "right")
            _add_mark(
                status="FAIL",
                category="resistor_contact_defect",
                label=rname,
                loc=(rcx, rcy),
                span_mm=max(4.5, rspan * 2.5),
                bbox=[rx0, ry0, rx1, ry1],
                defect_code=f"resistor_disconnected:{rname}",
                hint=(
                    f"Resistor {rname} at [{rx0:.2f},{ry0:.2f},{rx1:.2f},{ry1:.2f}] misses copper overlap on {' & '.join(missing_side)} end(s); "
                    "extend each end by 0.2 mm into top and bottom traces."
                ),
            )
        elif exposed_frac < 0.50:
            _add_mark(
                status="FAIL",
                category="resistor_contact_defect",
                label=rname,
                loc=(rcx, rcy),
                span_mm=max(4.5, rspan * 2.5),
                bbox=[rx0, ry0, rx1, ry1],
                defect_code=f"resistor_over_buried:{rname}",
                hint=(
                    f"Resistor {rname} exposed_frac={exposed_frac:.2f} (<0.50) is overly buried under copper; "
                    "limit overlap at each end to ~0.2 mm."
                ),
            )

        from rf_agent.modeling.ir import validate_smd_footprint

        body_len = (ry1 - ry0) if raxis == "Y" else (rx1 - rx0)
        body_w = (rx1 - rx0) if raxis == "Y" else (ry1 - ry0)
        clear_gap_mm = float(rbox.difference(merged).area) / max(body_w, 1e-6) if not merged.is_empty else body_len
        smd_ok, smd_reasons, _ = validate_smd_footprint(
            body_len, body_w, clear_gap_mm, smd_package=res.get("smd_package")
        )
        if not smd_ok:
            _add_mark(
                status="FAIL",
                category="resistor_dfm_defect",
                label=rname,
                loc=(rcx, rcy),
                span_mm=max(5.0, rspan * 2.2),
                bbox=[rx0, ry0, rx1, ry1],
                defect_code=f"resistor_unrealistic_size:{rname}",
                hint=(
                    f"Resistor {rname} ({body_len:.2f}x{body_w:.2f} mm, gap={clear_gap_mm:.2f} mm) is not a realizable EIA SMD "
                    f"footprint ({'; '.join(smd_reasons)}); use 0402/0603/0805/1206 pads & 50-ohm output launch lines."
                ),
            )

    # 6. Check 0.1 mm grid alignment cleanly
    if grid_mm > 0 and layout_args.get("grid_mm") is not None:
        g_step = float(layout_args["grid_mm"])
        off_coords: list[str] = []
        for tr in traces:
            w = float(tr["width_mm"])
            if abs(round(w / g_step) * g_step - w) > 1e-4:
                off_coords.append(f"{tr.get('name', 'trace')}.width={w}")
            for pt in tr["points"]:
                for c in pt[:2]:
                    if abs(round(float(c) / g_step) * g_step - float(c)) > 1e-4:
                        off_coords.append(f"{tr.get('name', 'trace')}@{pt}")
        if off_coords:
            warnings.append(f"off_grid_{g_step}mm:{','.join(off_coords[:5])}")

    # Populate healthy reference ROI marks (ports / resistors / junctions) up to 6 total marks for visual audit coverage
    for pname, pseg, pbb, pw, axis, px, py in port_infos:
        if len(marks) >= 6:
            break
        if any(m["label"] == pname for m in marks):
            continue
        _add_mark(status="PASS", category="port_ok", label=pname, loc=(px, py), span_mm=max(4.2, pw * 2.5), bbox=pbb)
    for ridx, res in enumerate(resistors):
        if len(marks) >= 6:
            break
        rname = str(res.get("name", f"R_{ridx}"))
        if any(m["label"] == rname for m in marks):
            continue
        if {"x0", "y0", "x1", "y1"} <= set(res):
            rcx, rcy = 0.5 * (float(res["x0"]) + float(res["x1"])), 0.5 * (float(res["y0"]) + float(res["y1"]))
            rbb = [float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"])]
        else:
            rcx, rcy = float(res["x"]), float(res["y"])
            rbb = [rcx - 0.4, rcy - 0.4, rcx + 0.4, rcy + 0.4]
        _add_mark(status="PASS", category="resistor_ok", label=rname, loc=(rcx, rcy), span_mm=4.5, bbox=rbb)
    for tr in traces:
        if len(marks) >= 6:
            break
        pts = tr.get("points") or []
        if len(pts) >= 3:
            jx, jy = float(pts[1][0]), float(pts[1][1])
            if not any(math.hypot(m["center_mm"][0] - jx, m["center_mm"][1] - jy) < 1.5 for m in marks):
                _add_mark(status="PASS", category="bend_ok", label=f"{tr.get('name', 'tr')}_corner", loc=(jx, jy), span_mm=4.5)

    return {
        "passed": len(defects) == 0,
        "defects": defects,
        "warnings": warnings,
        "marks": marks[:6],
        "repair_hints": repair_hints[:6],
        "metrics": {
            "islands": len(islands),
            "copper_area_mm2": round(float(merged.area), 4) if not merged.is_empty else 0.0,
            "ports_checked": len(port_infos),
            "resistors_checked": len(resistors),
        },
    }


def render_som_roi_zoom_sheet(
    layout_args: dict[str, Any],
    marks: list[dict[str, Any]],
    output_path: str | Path,
    *,
    title: str = "SoM Dynamic ROI Zoom Audit",
    blind_mode: bool = False,
) -> Path | None:
    """Render high-magnification (2x2 or 2x3) Set-of-Mark cropped zoom tiles for VLM & human inspection."""
    if not marks or not layout_args.get("board_mm"):
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    board, named_geoms, merged = _assemble_planar_copper_geoms(layout_args, apply_corner_fill=True)
    bx0, by0, bx1, by1 = board

    # Draw actual polygon outline when corner notches are present (auto_fill_corners=False)
    if not bool(layout_args.get("auto_fill_corners", True)):
        _, _, draw_poly = _assemble_planar_copper_geoms(layout_args, apply_corner_fill=False)
    else:
        draw_poly = merged

    ordered = [m for m in marks if m.get("status") == "FAIL"] + [m for m in marks if m.get("status") != "FAIL"]
    chosen = ordered[:6] if not blind_mode else list(marks[:6])
    n = len(chosen)
    cols = 1 if n == 1 else (2 if n <= 4 else 3)
    rows = 1 if n <= cols else 2

    fig = Figure(figsize=(4.0 * cols, 4.1 * rows + 0.45), dpi=130, facecolor="#f4f7f5")
    FigureCanvasAgg(fig)
    n_fail = sum(1 for m in chosen if m.get("status") == "FAIL")
    fig_title = title if blind_mode else f"{title} ({'FAIL: ' + str(n_fail) + ' mark(s)' if n_fail else 'PASS: All ROI Marks OK'})"
    fig.suptitle(
        fig_title,
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a" if blind_mode else ("#991b1b" if n_fail else "#065f46"),
    )

    draw_polys = list(draw_poly.geoms) if (not draw_poly.is_empty and hasattr(draw_poly, "geoms")) else ([draw_poly] if not draw_poly.is_empty else [])
    ports = list(layout_args.get("ports") or [])
    resistors = list(layout_args.get("resistors") or [])

    for idx, mk in enumerate(chosen):
        ax = fig.add_subplot(rows, cols, idx + 1, facecolor="#ffffff")
        cx, cy = mk["center_mm"]
        half = 0.5 * float(mk.get("window_mm", 4.5))
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#d9eadf", edgecolor="#2b453a", lw=1.0))

        for g in draw_polys:
            xs, ys = g.exterior.xy
            ax.fill(xs, ys, facecolor="#ea8a00", edgecolor="#5c2d0c", lw=1.1, alpha=0.92, zorder=2)

        for p in ports:
            axis = str(p.get("axis", "X")).upper()
            px, py, pw = float(p["x"]), float(p["y"]), float(p["width"])
            if axis == "X":
                ax.plot([px, px], [py - pw / 2.0, py + pw / 2.0], color="#1d4ed8", lw=4.0, zorder=4)
            else:
                ax.plot([px - pw / 2.0, px + pw / 2.0], [py, py], color="#1d4ed8", lw=4.0, zorder=4)
            if (cx - half) <= px <= (cx + half) and (cy - half) <= py <= (cy + half):
                ax.text(px, py, str(p.get("name", "P")), color="#1e3a8a", fontsize=8.5, fontweight="bold", clip_on=True, zorder=5)

        for res in resistors:
            if {"x0", "y0", "x1", "y1"} <= set(res):
                rx0, ry0, rx1, ry1 = min(float(res["x0"]), float(res["x1"])), min(float(res["y0"]), float(res["y1"])), max(float(res["x0"]), float(res["x1"])), max(float(res["y0"]), float(res["y1"]))
            else:
                rx, ry = float(res["x"]), float(res["y"])
                rw, rl = float(res.get("width_mm", 0.8)), float(res.get("length_mm", 0.8))
                rx0, ry0, rx1, ry1 = rx - rl / 2.0, ry - rw / 2.0, rx + rl / 2.0, ry + rw / 2.0
            ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, facecolor="#d946ef", edgecolor="#701a75", lw=1.3, alpha=0.85, zorder=4))

        # Overlay vias (including expanded SIW via fences) & SMA edge-launch footprints in ROI zoom
        roi_vias = list(layout_args.get("vias") or [])
        if layout_args.get("via_fences"):
            try:
                from rf_agent.devices_v4.unified_planar_builder import expand_via_fences

                raw_b = [float(v) for v in layout_args["board_mm"]]
                b4 = [0.0, 0.0, raw_b[0], raw_b[1]] if len(raw_b) == 2 else raw_b
                exp_vias, _ = expand_via_fences(layout_args.get("via_fences"), b4, {})
                roi_vias.extend(exp_vias)
            except Exception:
                pass
        for rv in roi_vias:
            vx, vy = float(rv["x"]), float(rv["y"])
            vr = max(float(rv.get("drill_mm", 0.4)) * 0.5, 0.12)
            ax.add_patch(Circle((vx, vy), vr, facecolor="#451a03", edgecolor="#fef3c7", lw=0.8, zorder=5))

        if bool(layout_args.get("attach_sma_connectors", False)) or any(str(p.get("type", "")).lower() == "sma" for p in ports):
            try:
                from rf_agent.modeling.sma_launch import SMA_EDGE_LAUNCH_SPEC, sma_port_outward_dir

                raw_b = [float(v) for v in layout_args["board_mm"]]
                b4 = [0.0, 0.0, raw_b[0], raw_b[1]] if len(raw_b) == 2 else raw_b
                sp = SMA_EDGE_LAUNCH_SPEC
                for p in ports:
                    if not (bool(layout_args.get("attach_sma_connectors", False)) or str(p.get("type", "")).lower() == "sma"):
                        continue
                    px, py = float(p["x"]), float(p["y"])
                    sx, sy = sma_port_outward_dir(p, b4)
                    if abs(sx) > 0.5:
                        bx_s = px if sx > 0 else px - sp["barrel_l_mm"]
                        ax.add_patch(Rectangle((bx_s, py - sp["r_body_mm"]), sp["barrel_l_mm"], 2.0 * sp["r_body_mm"], facecolor="#eab308", edgecolor="#713f12", lw=0.9, alpha=0.55, zorder=2))
                    else:
                        by_s = py if sy > 0 else py - sp["barrel_l_mm"]
                        ax.add_patch(Rectangle((px - sp["r_body_mm"], by_s), 2.0 * sp["r_body_mm"], sp["barrel_l_mm"], facecolor="#eab308", edgecolor="#713f12", lw=0.9, alpha=0.55, zorder=2))
            except Exception:
                pass

        is_fail = mk.get("status") == "FAIL"
        hl_col = "#334155" if blind_mode else ("#dc2626" if is_fail else "#059669")
        bb = mk.get("bbox_mm")
        if bb and len(bb) == 4:
            pad_b = 0.28
            ax.add_patch(
                Rectangle(
                    (bb[0] - pad_b, bb[1] - pad_b),
                    max(0.4, (bb[2] - bb[0]) + 2 * pad_b),
                    max(0.4, (bb[3] - bb[1]) + 2 * pad_b),
                    facecolor="none",
                    edgecolor=hl_col,
                    lw=2.0,
                    ls="--",
                    zorder=6,
                )
            )
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35, alpha=0.45)

        # SoM badge & 1 mm scale bar (neutral in blind_mode so no verdict leaks)
        badge_txt = f"[{mk['mark_id']}]" if blind_mode else f"[{mk['mark_id']}] {'FAIL' if is_fail else 'OK'}"
        ax.text(
            0.04, 0.94, badge_txt,
            transform=ax.transAxes, va="top", ha="left", fontsize=9.0, fontweight="bold",
            color="#ffffff", bbox=dict(boxstyle="round,pad=0.22", fc=hl_col, ec=hl_col), zorder=7,
        )
        sb_x1 = cx + half * 0.85
        sb_x0 = sb_x1 - 1.0
        sb_y = cy - half * 0.86
        ax.plot([sb_x0, sb_x1], [sb_y, sb_y], color="#0f172a", lw=2.5, zorder=7)
        ax.text(0.5 * (sb_x0 + sb_x1), sb_y + half * 0.06, "1 mm", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a", zorder=7)
        sub_t = f"{mk['mark_id']} ROI ({cx:.1f}, {cy:.1f})" if blind_mode else f"{mk['category']} ({cx:.1f}, {cy:.1f})"
        ax.set_title(sub_t, fontsize=8.8, fontweight="bold", color=hl_col)

    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.87, wspace=0.25, hspace=0.28)
    fig.savefig(out)
    fig.clear()
    return out


def _extrude_box_faces(ax: Any, bb: list[float], *, facecolor: str, edgecolor: str, alpha: float = 0.75) -> None:
    x0, y0, z0, x1, y1, z1 = bb
    verts = [
        [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
        [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
        [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
        [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
        [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
    ]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors=edgecolor, linewidths=0.45, alpha=alpha)
    ax.add_collection3d(poly)


def render_preflight_multiview(
    layout_args: dict[str, Any],
    output_dir: str | Path,
    *,
    title: str = "Pre-Submit 3D Preflight",
    blind_mode: bool = False,
    som_overlay: bool = True,
) -> dict[str, Any]:
    """Render 4-view (TOP/ISO/SIDE/FRONT) pre-submit layout + run deterministic 3D stackup checks."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_board = [float(v) for v in layout_args["board_mm"]]
    bx0, by0, bx1, by1 = [0.0, 0.0, raw_board[0], raw_board[1]] if len(raw_board) == 2 else raw_board

    sub = layout_args.get("substrate") if isinstance(layout_args.get("substrate"), dict) else {}
    h_mm = float(sub.get("height_mm", 0.508))
    t_cu = float(sub.get("copper_thickness_mm", 0.035))

    # Build 3D bounding-box representation for deterministic integrity check
    solid_checks: dict[str, Any] = {
        "Ground": {"material": "copper", "bounding_box": [bx0, by0, -h_mm - t_cu, bx1, by1, -h_mm]},
        "Substrate": {"material": "ro4350b", "bounding_box": [bx0, by0, -h_mm, bx1, by1, 0.0]},
    }
    sheet_checks: dict[str, Any] = {}
    trace_polys: list[tuple[str, Any, float, float]] = []
    trace_bbs: list[tuple[str, list[float], str]] = []

    for idx, tr in enumerate(layout_args.get("traces") or []):
        name = str(tr.get("name", f"trace_{idx}"))
        w = float(tr["width_mm"])
        pts = [[float(c) for c in pt] for pt in tr["points"]]
        tz0 = float(tr.get("z_mm", 0.0))
        tz1 = tz0 + float(tr.get("thickness_mm", t_cu))
        if len(pts) >= 2:
            poly = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2)
            trace_polys.append((name, poly, tz0, tz1))
            xmin, ymin, xmax, ymax = poly.bounds
            bb = [round(xmin, 5), round(ymin, 5), round(tz0, 5), round(xmax, 5), round(ymax, 5), round(tz1, 5)]
            trace_bbs.append((name, bb, "Signal"))
            solid_checks[f"SignalCopper_{name}"] = {"material": "copper", "bounding_box": bb}

    for idx, res in enumerate(layout_args.get("resistors") or []):
        rname = str(res.get("name", f"R_{idx}"))
        if {"x0", "y0", "x1", "y1"} <= set(res):
            rx0, ry0, rx1, ry1 = float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"])
        else:
            cx, cy = float(res["x"]), float(res["y"])
            rw = float(res.get("width_mm", 0.8))
            rl = float(res.get("length_mm", 0.8))
            rx0, ry0, rx1, ry1 = cx - rl / 2.0, cy - rw / 2.0, cx + rl / 2.0, cy + rw / 2.0
        rz0 = float(res.get("z_mm", 0.0))
        sheet_checks[rname] = {"material": "resistor", "bounding_box": [min(rx0, rx1), min(ry0, ry1), rz0, max(rx0, rx1), max(ry0, ry1), rz0 + t_cu]}

    port_items: list[tuple[str, list[float], Any]] = []
    for idx, p in enumerate(layout_args.get("ports") or []):
        pname = str(p.get("name", f"P{idx + 1}"))
        px, py = float(p["x"]), float(p["y"])
        pw = float(p["width"])
        axis = str(p.get("axis", "X")).upper()
        pz0 = float(p.get("z_min_mm", -h_mm))
        pz1 = float(p.get("z_max_mm", t_cu))
        if axis == "X":
            pbb = [px, py - pw / 2.0, pz0, px, py + pw / 2.0, pz1]
            pgeom = LineString([(px, py - pw / 2.0), (px, py + pw / 2.0)]).buffer(0.05)
        else:
            pbb = [px - pw / 2.0, py, pz0, px + pw / 2.0, py, pz1]
            pgeom = LineString([(px - pw / 2.0, py), (px + pw / 2.0, py)]).buffer(0.05)
        sheet_checks[f"{pname}_sheet"] = {"material": "lumped_port", "bounding_box": pbb}
        port_items.append((pname, pbb, pgeom))

    integrity = evaluate_3d_solid_integrity(solid_checks, sheet_checks, is_waveguide=False)
    poly_audit = audit_planar_polygon_defects(layout_args)

    # Merge unique 2D polygon topology defects into integrity so both XY & Z defects gate PASS
    existing_defects = set(integrity["floating_defects"] + integrity["short_circuit_defects"] + integrity["port_alignment_defects"])
    for code in poly_audit["defects"]:
        if code in existing_defects:
            continue
        if code.startswith(("port_",)):
            integrity["port_alignment_defects"].append(code)
        elif code.startswith(("clearance_", "resistor_over_buried")):
            integrity["short_circuit_defects"].append(code)
        else:
            integrity["floating_defects"].append(code)
        integrity["total_defects"] += 1
        integrity["passed"] = False

    # Render SoM dynamic ROI zoom contact sheet alongside global 4-view
    roi_zoom_path = None
    if som_overlay:
        roi_zoom_path = render_som_roi_zoom_sheet(
            layout_args,
            poly_audit["marks"],
            out_dir / "roi_zoom_sheet.png",
            title=f"{title} · ROI Zoom" if blind_mode else f"{title} · SoM ROI Zoom",
            blind_mode=blind_mode,
        )

    # Draw actual polygon outline (showing unfilled notches when auto_fill_corners=False)
    apply_fill = bool(layout_args.get("auto_fill_corners", True))
    _, _, merged_cu = _assemble_planar_copper_geoms(layout_args, apply_corner_fill=apply_fill)
    top_geoms = list(merged_cu.geoms) if (not merged_cu.is_empty and hasattr(merged_cu, "geoms")) else ([merged_cu] if not merged_cu.is_empty else [])

    # Collect expanded fence vias, stackup layers & SMA launches for rich TOP/ISO/SIDE/FRONT visual rendering
    all_vias_vis = list(layout_args.get("vias") or [])
    if layout_args.get("via_fences"):
        try:
            from rf_agent.devices_v4.unified_planar_builder import expand_via_fences

            exp_f, _ = expand_via_fences(layout_args.get("via_fences"), [bx0, by0, bx1, by1], {"SignalCopper": merged_cu})
            all_vias_vis.extend(exp_f)
        except Exception:
            pass

    stackup_cfg = layout_args.get("stackup") if isinstance(layout_args.get("stackup"), dict) else None
    stack_diels: list[tuple[str, float, float]] = []
    if stackup_cfg and stackup_cfg.get("dielectrics"):
        z_cur = 0.0
        for d_idx, dl in enumerate(stackup_cfg["dielectrics"]):
            dh = float(dl.get("height_mm", h_mm))
            stack_diels.append((str(dl.get("name", f"Diel_{d_idx}")), z_cur - dh, z_cur))
            z_cur -= dh
    z_floor = min([-h_mm - t_cu] + [z0 for _, z0, _ in stack_diels])

    sma_boxes: list[tuple[str, list[float], str]] = []
    attach_all_sma = bool(layout_args.get("attach_sma_connectors", False))
    sma_pad_x0, sma_pad_x1, sma_pad_y0, sma_pad_y1 = bx0, bx1, by0, by1
    if attach_all_sma or any(str(p.get("type", "")).lower() == "sma" for p in (layout_args.get("ports") or [])):
        try:
            from rf_agent.modeling.sma_launch import SMA_EDGE_LAUNCH_SPEC, sma_port_outward_dir

            sp = SMA_EDGE_LAUNCH_SPEC
            for p in layout_args.get("ports") or []:
                if not (attach_all_sma or str(p.get("type", "")).lower() == "sma"):
                    continue
                pname_s = str(p.get("name", "P"))
                px, py = float(p["x"]), float(p["y"])
                sx, sy = sma_port_outward_dir(p, [bx0, by0, bx1, by1])
                rb, rp, ri = sp["r_body_mm"], sp["r_ptfe_mm"], sp["r_in_mm"]
                bl, tl, tw = sp["barrel_l_mm"], sp["tab_l_mm"], sp["tab_w_mm"]
                if abs(sx) > 0.5:
                    x_s0, x_s1 = (px, px + bl) if sx > 0 else (px - bl, px)
                    pbb_s = [x_s0, py - rb, -rb, x_s1, py + rb, rb]
                    ptfe_s = [x_s0, py - rp, -rp, x_s1, py + rp, rp]
                    px_in = min(px - sx * tl, x_s0 if sx < 0 else px)
                    px_out = max(px - sx * tl, x_s1 if sx > 0 else px)
                    pin_s = [px_in, py - tw * 0.5, t_cu, px_out, py + tw * 0.5, ri]
                else:
                    y_s0, y_s1 = (py, py + bl) if sy > 0 else (py - bl, py)
                    pbb_s = [px - rb, y_s0, -rb, px + rb, y_s1, rb]
                    ptfe_s = [px - rp, y_s0, -rp, px + rp, y_s1, rp]
                    py_in = min(py - sy * tl, y_s0 if sy < 0 else py)
                    py_out = max(py - sy * tl, y_s1 if sy > 0 else py)
                    pin_s = [px - tw * 0.5, py_in, t_cu, px + tw * 0.5, py_out, ri]
                sma_boxes.append((f"{pname_s}_body", pbb_s, "body"))
                sma_boxes.append((f"{pname_s}_ptfe", ptfe_s, "ptfe"))
                sma_boxes.append((f"{pname_s}_pin", pin_s, "pin"))
                sma_pad_x0 = min(sma_pad_x0, pbb_s[0])
                sma_pad_y0 = min(sma_pad_y0, pbb_s[1])
                sma_pad_x1 = max(sma_pad_x1, pbb_s[3])
                sma_pad_y1 = max(sma_pad_y1, pbb_s[4])
        except Exception:
            pass

    # Render 2x2 contact sheet via Agg Figure
    fig = Figure(figsize=(11.5, 8.6), dpi=120, facecolor="#f4f7f5")
    FigureCanvasAgg(fig)
    sup_txt = title if blind_mode else f"{title} ({'PASS' if integrity['passed'] else 'DEFECTS DETECTED'})"
    fig.suptitle(sup_txt, fontsize=12, fontweight="bold", color="#182a24")

    # 1) TOP (XY) with Resistors + optional neutral/colored Set-of-Mark (SoM) indexed badges
    ax_xy = fig.add_subplot(2, 2, 1, facecolor="#fbfdfb")
    ax_xy.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#d9eadf", edgecolor="#2b453a", lw=1.2))
    for cu_poly in top_geoms:
        xs, ys = cu_poly.exterior.xy
        ax_xy.fill(xs, ys, facecolor="#e68a00", edgecolor="#5c2d0c", lw=0.75, alpha=0.90)
    for res in layout_args.get("resistors") or []:
        if {"x0", "y0", "x1", "y1"} <= set(res):
            rx0, ry0, rx1, ry1 = min(float(res["x0"]), float(res["x1"])), min(float(res["y0"]), float(res["y1"])), max(float(res["x0"]), float(res["x1"])), max(float(res["y0"]), float(res["y1"]))
        else:
            rx, ry = float(res["x"]), float(res["y"])
            rw, rl = float(res.get("width_mm", 0.8)), float(res.get("length_mm", 0.8))
            rx0, ry0, rx1, ry1 = rx - rl / 2.0, ry - rw / 2.0, rx + rl / 2.0, ry + rw / 2.0
        rname = str(res.get("name", "R"))
        bad_r = (not blind_mode) and any(rname in d for d in integrity["floating_defects"] + integrity["short_circuit_defects"])
        ax_xy.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, facecolor="#dc2626" if bad_r else "#d946ef", edgecolor="#701a75", lw=1.0, alpha=0.88, zorder=4))
    for pname, pbb, _ in port_items:
        bad = (not blind_mode) and any(pname in d for d in integrity["port_alignment_defects"] + integrity["short_circuit_defects"])
        col = "#dc2626" if bad else "#1d4ed8"
        cx, cy = 0.5 * (pbb[0] + pbb[3]), 0.5 * (pbb[1] + pbb[4])
        ax_xy.plot([pbb[0], pbb[3]], [pbb[1], pbb[4]], color=col, lw=3.0, zorder=5)
        ax_xy.text(cx, cy, pname, color=col, fontsize=8, fontweight="bold", zorder=5)
    for vv in all_vias_vis:
        vx, vy = float(vv["x"]), float(vv["y"])
        vr = max(float(vv.get("drill_mm", 0.4)) * 0.5, 0.14)
        ax_xy.add_patch(Circle((vx, vy), vr, facecolor="#451a03", edgecolor="#fef3c7", lw=0.65, alpha=0.92, zorder=4))
    for _, sbb, skind in sma_boxes:
        fc, ec, alp = (("#eab308", "#713f12", 0.60) if skind == "body" else ("#f8fafc", "#64748b", 0.75) if skind == "ptfe" else ("#f97316", "#7c2d12", 0.90))
        ax_xy.add_patch(Rectangle((sbb[0], sbb[1]), sbb[3] - sbb[0], sbb[4] - sbb[1], facecolor=fc, edgecolor=ec, lw=0.8, alpha=alp, zorder=3 if skind == "body" else 5))
    if som_overlay:
        for mk in poly_audit["marks"]:
            mx, my = mk["center_mm"]
            is_fail = mk["status"] == "FAIL"
            mcol = "#1e293b" if blind_mode else ("#dc2626" if is_fail else "#059669")
            if mk.get("bbox_mm"):
                mb = mk["bbox_mm"]
                ax_xy.add_patch(Rectangle((mb[0] - 0.5, mb[1] - 0.5), max(1.0, mb[2] - mb[0] + 1.0), max(1.0, mb[3] - mb[1] + 1.0),
                                          facecolor="none", edgecolor=mcol, lw=1.5, ls="--", zorder=6))
            ax_xy.text(
                mx, my, mk["mark_id"], fontsize=7.2, fontweight="bold", color="#ffffff",
                ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc=mcol, ec=mcol, alpha=0.92), zorder=7
            )
    ax_xy.set_title("TOP (XY Plan + SoM Marks [M1..Mk])" if som_overlay else "TOP (XY Plan View)", fontsize=9.5)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlim(min(bx0, sma_pad_x0) - 1.5, max(bx1, sma_pad_x1) + 1.5)
    ax_xy.set_ylim(min(by0, sma_pad_y0) - 1.5, max(by1, sma_pad_y1) + 1.5)
    ax_xy.grid(True, lw=0.35, alpha=0.6)

    # 2) ISO (3D stackup)
    ax_iso = fig.add_subplot(2, 2, 2, projection="3d", facecolor="#fbfdfb")
    _extrude_box_faces(ax_iso, solid_checks["Ground"]["bounding_box"], facecolor="#8c6239", edgecolor="#4a3319", alpha=0.5)
    _extrude_box_faces(ax_iso, solid_checks["Substrate"]["bounding_box"], facecolor="#9bc4b1", edgecolor="#3f6152", alpha=0.32)
    for tname, bb, _ in trace_bbs[:16]:
        bad = any(tname in d for d in integrity["floating_defects"] + integrity["short_circuit_defects"])
        _extrude_box_faces(ax_iso, bb, facecolor="#dc2626" if bad else "#f59e0b", edgecolor="#7c2d12", alpha=0.92)
    for pname, pbb, _ in port_items:
        bad = any(pname in d for d in integrity["port_alignment_defects"] + integrity["short_circuit_defects"])
        _extrude_box_faces(ax_iso, [pbb[0] - 0.05, pbb[1], pbb[2], pbb[3] + 0.05, pbb[4], pbb[5]],
                           facecolor="#dc2626" if bad else "#2563eb", edgecolor="#1e3a8a", alpha=0.9)
    for _, sbb, skind in sma_boxes:
        if skind == "body":
            _extrude_box_faces(ax_iso, sbb, facecolor="#eab308", edgecolor="#713f12", alpha=0.45)
        elif skind == "ptfe":
            _extrude_box_faces(ax_iso, sbb, facecolor="#e2e8f0", edgecolor="#64748b", alpha=0.65)
    z_all = [bb[2] for _, bb, _ in trace_bbs] + [bb[5] for _, bb, _ in trace_bbs] + [z_floor, t_cu] + [sbb[2] for _, sbb, _ in sma_boxes] + [sbb[5] for _, sbb, _ in sma_boxes]
    ax_iso.set_xlim(min(bx0, sma_pad_x0), max(bx1, sma_pad_x1))
    ax_iso.set_ylim(min(by0, sma_pad_y0), max(by1, sma_pad_y1))
    ax_iso.set_zlim(min(z_all) - 0.2, max(z_all) + 0.4)
    ax_iso.set_title("ISO (3D Stack & Ports)", fontsize=9.5)
    ax_iso.set_xlabel("X", fontsize=7)
    ax_iso.set_ylabel("Y", fontsize=7)
    ax_iso.set_zlabel("Z (mm)", fontsize=7)

    # 3) SIDE (XZ) & 4) FRONT (YZ)
    for ax_sec, coord_idx, sec_title, xlim in (
        (fig.add_subplot(2, 2, 3, facecolor="#fbfdfb"), 0, "SIDE (XZ Stackup Section)", (min(bx0, sma_pad_x0) - 1.0, max(bx1, sma_pad_x1) + 1.0)),
        (fig.add_subplot(2, 2, 4, facecolor="#fbfdfb"), 1, "FRONT (YZ Port & Z Contact)", (min(by0, sma_pad_y0) - 1.0, max(by1, sma_pad_y1) + 1.0)),
    ):
        gbb = solid_checks["Ground"]["bounding_box"]
        sbb = solid_checks["Substrate"]["bounding_box"]
        ax_sec.add_patch(Rectangle((gbb[coord_idx], z_floor - t_cu), gbb[coord_idx + 3] - gbb[coord_idx], max(t_cu, 0.035), facecolor="#8c6239", alpha=0.85, label="Ground"))
        if stack_diels:
            diel_cols = ["#9bc4b1", "#bfdbfe", "#ddd6fe", "#fde68a"]
            for di, (_, dz0, dz1) in enumerate(stack_diels):
                ax_sec.add_patch(Rectangle((sbb[coord_idx], dz0), sbb[coord_idx + 3] - sbb[coord_idx], dz1 - dz0, facecolor=diel_cols[di % len(diel_cols)], edgecolor="#3f6152", alpha=0.55))
        else:
            ax_sec.add_patch(Rectangle((sbb[coord_idx], sbb[2]), sbb[coord_idx + 3] - sbb[coord_idx], sbb[5] - sbb[2], facecolor="#9bc4b1", edgecolor="#3f6152", alpha=0.55, label="Substrate"))
        for vv in all_vias_vis[:120]:
            vc = float(vv["x"]) if coord_idx == 0 else float(vv["y"])
            vd = max(float(vv.get("drill_mm", 0.4)), 0.15)
            vz0 = float(vv.get("z0_mm", z_floor))
            vz1 = float(vv.get("z1_mm", 0.0))
            ax_sec.add_patch(Rectangle((vc - vd * 0.5, vz0), vd, vz1 - vz0, facecolor="#78350f", edgecolor="#451a03", lw=0.4, alpha=0.55))
        for tname, bb, _ in trace_bbs:
            bad = any(tname in d for d in integrity["floating_defects"] + integrity["short_circuit_defects"])
            ax_sec.add_patch(Rectangle((bb[coord_idx], bb[2]), max(bb[coord_idx + 3] - bb[coord_idx], 0.12), max(bb[5] - bb[2], 0.02),
                                       facecolor="#dc2626" if bad else "#f59e0b", edgecolor="#7c2d12", alpha=0.9))
        for _, sbb_box, skind in sma_boxes:
            fc, ec, alp = (("#eab308", "#713f12", 0.45) if skind == "body" else ("#e2e8f0", "#64748b", 0.65) if skind == "ptfe" else ("#f97316", "#7c2d12", 0.90))
            ax_sec.add_patch(Rectangle((sbb_box[coord_idx], sbb_box[2]), max(sbb_box[coord_idx + 3] - sbb_box[coord_idx], 0.1), max(sbb_box[5] - sbb_box[2], 0.05),
                                       facecolor=fc, edgecolor=ec, lw=0.7, alpha=alp))
        for pname, pbb, _ in port_items:
            bad = any(pname in d for d in integrity["port_alignment_defects"] + integrity["short_circuit_defects"])
            ax_sec.add_patch(Rectangle((pbb[coord_idx] - 0.1, pbb[2]), max(pbb[coord_idx + 3] - pbb[coord_idx], 0.2), max(pbb[5] - pbb[2], 0.05),
                                       facecolor="none", edgecolor="#dc2626" if bad else "#2563eb", lw=2.0, ls="--"))
        ax_sec.set_xlim(*xlim)
        ax_sec.set_ylim(min(z_all) - 0.25, max(z_all) + 0.35)
        ax_sec.set_title(sec_title, fontsize=9.5)
        ax_sec.set_ylabel("Z (mm)", fontsize=8)
        ax_sec.grid(True, lw=0.35, alpha=0.6)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = out_dir / "preflight_multiview.png"
    fig.savefig(out_png)
    fig.clear()

    return {
        "contact_sheet_png": str(out_png.resolve()),
        "image_sha256": _sha256_file(out_png),
        "roi_zoom_png": str(roi_zoom_path.resolve()) if roi_zoom_path is not None and roi_zoom_path.is_file() else None,
        "integrity_checks": integrity,
        "polygon_audit": poly_audit,
    }


def render_post_solve_image_quad_zoom(
    source_png: str | Path,
    output_path: str | Path,
    *,
    title: str = "Post-Solve Quadrant Detail Zoom",
) -> Path | None:
    """Create a 2x2 crisp quadrant crop sheet from an HFSS TOP/ISO view when parametric layout JSON is unavailable."""
    src = Path(source_png)
    if not src.is_file():
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        cropped = _crop_uniform_border(im.convert("RGB"), pad=8)
    w, h = cropped.size
    if w < 120 or h < 120:
        return None
    hx, hy = int(w * 0.56), int(h * 0.56)
    crops = {
        "q1_nw": cropped.crop((0, 0, hx, hy)),
        "q2_ne": cropped.crop((w - hx, 0, w, hy)),
        "q3_sw": cropped.crop((0, h - hy, hx, h)),
        "q4_se": cropped.crop((w - hx, h - hy, w, h)),
    }
    fig = Figure(figsize=(8.6, 8.2), dpi=120, facecolor="#f4f7f5")
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#182a24")
    labels = [("q1_nw", "Quadrant NW (Top-Left)"), ("q2_ne", "Quadrant NE (Top-Right)"), ("q3_sw", "Quadrant SW (Bottom-Left)"), ("q4_se", "Quadrant SE (Bottom-Right)")]
    for idx, (k, cap) in enumerate(labels):
        ax = fig.add_subplot(2, 2, idx + 1)
        ax.imshow(crops[k])
        ax.set_title(cap, fontsize=9.0, fontweight="bold", color="#1e293b")
        ax.axis("off")
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.87, wspace=0.25, hspace=0.28)
    fig.savefig(out)
    fig.clear()
    return out


def build_multimodal_inspection_payload(
    contact_sheet_png: str | Path,
    *,
    deterministic_checks: dict[str, Any],
    stage: str = "post_solve",
    device_id: str | None = None,
    include_base64: bool = False,
    roi_zoom_png: str | Path | None = None,
    polygon_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble compact visual_self_check metadata plus Set-of-Mark anti-sycophancy multimodal rubric."""
    png_path = Path(contact_sheet_png).resolve()
    roi_path = Path(roi_zoom_png).resolve() if roi_zoom_png else None
    defects = (
        list(deterministic_checks.get("floating_defects") or [])
        + list(deterministic_checks.get("short_circuit_defects") or [])
        + list(deterministic_checks.get("port_alignment_defects") or [])
    )
    poly_marks = list((polygon_audit or {}).get("marks") or [])
    repair_hints = list((polygon_audit or {}).get("repair_hints") or [])
    for c in (polygon_audit or {}).get("defects") or []:
        if c not in defects:
            defects.append(c)
    det_pass = bool(deterministic_checks.get("passed", False)) and (
        bool(polygon_audit.get("passed", True)) if isinstance(polygon_audit, dict) else True
    )

    if poly_marks:
        mark_desc = "; ".join(f"{m['mark_id']}({m['category']}@{m['center_mm']})" for m in poly_marks[:6])
        prompt = (
            f"Audit the global 4-view ({stage}) render AND the high-zoom Set-of-Mark (SoM) ROI tiles [{mark_desc}]. "
            "Do NOT rubber-stamp PASS. Inspect EVERY mark ID individually for: "
            "(1) missing outer corners / step notches at 90deg trace bends, "
            "(2) trace disconnections or micro-gaps separating ports/islands, "
            "(3) copper clearance <0.2mm or unintended shorts, "
            "(4) port misalignment or edge-only contact, "
            "(5) resistor end disconnection or excessive copper burial. "
            "Reply JSON ONLY: "
            "{per_mark:[{mark_id:str,status:'PASS'|'FAIL',defect_type:str,evidence:str}], "
            "visual_verdict:'PASS'|'FAIL', floating_detected:bool, short_detected:bool, "
            "port_misaligned:bool, corner_or_gap_defect:bool, findings:[str]}."
        )
    else:
        prompt = (
            f"Audit this 4-view ({stage}) 3D RF layout render (ISO, TOP XY, SIDE XZ, FRONT YZ) and detail zoom tiles. "
            "Do NOT rubber-stamp PASS. Check for: "
            "(1) floating copper/components disconnected from substrate or pads, "
            "(2) step notches or missing outer corners at 90deg junctions, "
            "(3) unintended short circuits or clearance violations, "
            "(4) misaligned/undersized ports or edge-only contact. "
            "Reply JSON ONLY: "
            "{visual_verdict:'PASS'|'FAIL', floating_detected:bool, short_detected:bool, "
            "port_misaligned:bool, corner_or_gap_defect:bool, findings:[str]}."
        )

    payload: dict[str, Any] = {
        "stage": stage,
        "device_id": device_id,
        "contact_sheet_png": str(png_path),
        "image_sha256": _sha256_file(png_path) if png_path.is_file() else None,
        "roi_zoom_png": str(roi_path) if roi_path is not None and roi_path.is_file() else None,
        "roi_zoom_sha256": _sha256_file(roi_path) if roi_path is not None and roi_path.is_file() else None,
        "deterministic_passed": det_pass,
        "defects": defects[:12],
        "marks": [
            {
                "mark_id": m["mark_id"],
                "status": m["status"],
                "category": m["category"],
                "center_mm": m["center_mm"],
            }
            for m in poly_marks[:6]
        ],
        "repair_hints": repair_hints[:6],
        "inspection_checklist": [
            "corner_notch_or_step_gap",
            "floating_copper_or_component",
            "unintended_short_circuit_or_clearance",
            "port_misalignment_or_edge_only_contact",
            "stackup_and_via_continuity",
        ],
        "multimodal_prompt": prompt,
        "vision_mode": "som_roi_hybrid_handoff" if roi_path else "inline_multimodal_handoff",
        "overall_visual_passed": det_pass,
    }
    if include_base64 and png_path.is_file():
        payload["image_base64"] = base64.b64encode(png_path.read_bytes()).decode("ascii")
        if roi_path is not None and roi_path.is_file():
            payload["roi_zoom_base64"] = base64.b64encode(roi_path.read_bytes()).decode("ascii")
    return payload


def run_vision_self_check(
    contact_sheet_png: str | Path,
    *,
    deterministic_checks: dict[str, Any],
    stage: str = "post_solve",
    device_id: str | None = None,
    vlm_callable: Any = None,
    roi_zoom_png: str | Path | None = None,
    polygon_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic 3D+2D self-check + host-native multimodal handoff (no external API forwarding)."""
    import inspect

    payload = build_multimodal_inspection_payload(
        contact_sheet_png,
        deterministic_checks=deterministic_checks,
        stage=stage,
        device_id=device_id,
        include_base64=False,
        roi_zoom_png=roi_zoom_png,
        polygon_audit=polygon_audit,
    )
    png_path = Path(contact_sheet_png).resolve()
    if not png_path.is_file():
        return payload

    roi_path = Path(roi_zoom_png).resolve() if roi_zoom_png else None
    roi_b64 = (
        base64.b64encode(roi_path.read_bytes()).decode("ascii")
        if roi_path is not None and roi_path.is_file()
        else None
    )

    vlm_res: dict[str, Any] | None = None
    if vlm_callable is not None:
        img_b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        sig = inspect.signature(vlm_callable)
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kw: dict[str, Any] = {"image_base64": img_b64, "prompt": payload["multimodal_prompt"]}
        if accepts_kw or "roi_zoom_base64" in sig.parameters:
            call_kw["roi_zoom_base64"] = roi_b64
        vlm_res = vlm_callable(**call_kw)

    if isinstance(vlm_res, dict):
        verdict = str(vlm_res.get("visual_verdict", "PASS")).upper()
        extra_defects: list[str] = []
        if vlm_res.get("floating_detected"):
            extra_defects.append("vlm:floating_detected")
        if vlm_res.get("short_detected"):
            extra_defects.append("vlm:short_detected")
        if vlm_res.get("port_misaligned"):
            extra_defects.append("vlm:port_misaligned")
        if vlm_res.get("corner_or_gap_defect"):
            extra_defects.append("vlm:corner_or_gap_defect")
        per_mark = list(vlm_res.get("per_mark") or [])
        for pm in per_mark:
            if isinstance(pm, dict) and str(pm.get("status", "")).upper() == "FAIL":
                mid = str(pm.get("mark_id", "?"))
                dt = str(pm.get("defect_type", "defect"))
                extra_defects.append(f"vlm:{mid}:{dt}")
        if extra_defects:
            verdict = "FAIL"
        payload["vision_mode"] = "vlm_callback_checked"
        payload["vlm_report"] = {
            "visual_verdict": verdict,
            "floating_detected": bool(vlm_res.get("floating_detected")),
            "short_detected": bool(vlm_res.get("short_detected")),
            "port_misaligned": bool(vlm_res.get("port_misaligned")),
            "corner_or_gap_defect": bool(vlm_res.get("corner_or_gap_defect")),
            "per_mark": per_mark[:6],
            "findings": list(vlm_res.get("findings") or [])[:4],
        }
        for item in extra_defects:
            if item not in payload["defects"]:
                payload["defects"].append(item)
        payload["overall_visual_passed"] = bool(payload["deterministic_passed"] and verdict == "PASS" and not extra_defects)

    return payload
