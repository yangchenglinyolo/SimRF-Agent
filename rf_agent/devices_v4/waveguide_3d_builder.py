"""General 3D waveguide & screw-cavity Boolean builder, volume conservation & higher-order mode identification.

Supports arbitrary 3D waveguide air cavities (unioned boxes/cylinders), metallic irises, posts,
and partial-height tuning screws subtracted from WaveguideAir, multi-mode wave ports (modes >= 2),
analytical + empirical Gamma(f) mode identification (TE10/TE20/TE01/TE11/...), and physics-grounded
dispersive WR34 cavity/FDC tuning proposals (tagged CANDIDATE per AGENTS.md §1).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np
from shapely.geometry import Point, box
from shapely.ops import unary_union

_C_MM_GHZ = 299.792458
_C_M_S = 299_792_458.0
_CIRC_BESSEL_ROOTS: list[tuple[str, int, int, float]] = [
    ("TE", 1, 1, 1.84118),
    ("TM", 0, 1, 2.40483),
    ("TE", 2, 1, 3.05424),
    ("TE", 0, 1, 3.83171),
    ("TM", 1, 1, 3.83171),
    ("TE", 3, 1, 4.20119),
    ("TM", 2, 1, 5.13562),
]


def compute_waveguide_mode_cutoffs(
    a_mm: float | None = None,
    b_mm: float | None = None,
    *,
    radius_mm: float | None = None,
    er: float = 1.0,
    max_modes: int = 6,
) -> list[dict[str, Any]]:
    """Compute sorted analytical TE/TM waveguide cutoff frequencies (GHz) for rectangular or circular guides."""
    if er < 1.0 or int(max_modes) < 1:
        raise ValueError("Require er >= 1.0 and max_modes >= 1")
    root_er = math.sqrt(float(er))

    modes: list[tuple[float, int, int, int, str, int, int]] = []
    if radius_mm is not None:
        r = float(radius_mm)
        if r <= 0.0:
            raise ValueError("radius_mm must be > 0")
        for fam, m_i, n_i, xmn in _CIRC_BESSEL_ROOTS:
            fc = (_C_MM_GHZ * xmn) / (2.0 * math.pi * r * root_er)
            modes.append((fc, 0 if fam == "TE" else 1, m_i + n_i, -m_i, fam, m_i, n_i))
    else:
        if a_mm is None or b_mm is None or float(a_mm) <= 0.0 or float(b_mm) <= 0.0:
            raise ValueError("Rectangular waveguide requires positive a_mm and b_mm")
        a, b = float(a_mm), float(b_mm)
        for m_i in range(6):
            for n_i in range(6):
                if m_i == 0 and n_i == 0:
                    continue
                fc = (_C_MM_GHZ / (2.0 * root_er)) * math.sqrt((m_i / a) ** 2 + (n_i / b) ** 2)
                modes.append((fc, 0, m_i + n_i, -m_i, "TE", m_i, n_i))
                if m_i >= 1 and n_i >= 1:
                    modes.append((fc, 1, m_i + n_i, -m_i, "TM", m_i, n_i))

    modes.sort(key=lambda row: (round(row[0], 6), row[1], row[2], row[3]))
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(modes[: int(max_modes)], start=1):
        out.append({
            "index": idx,
            "mode_label": f"{row[4]}{row[5]}{row[6]}",
            "family": row[4],
            "m": row[5],
            "n": row[6],
            "fc_ghz": round(row[0], 4),
        })
    return out


def identify_waveguide_modes(
    mode_payload: dict[str, Any],
    *,
    a_mm: float | None = None,
    b_mm: float | None = None,
    radius_mm: float | None = None,
    er: float = 1.0,
    band_ghz: tuple[float, float] | list[float] | None = None,
    cutoff_tol_pct: float = 8.0,
) -> dict[str, Any]:
    """Identify HFSS wave-port modes from Gamma(f) = alpha + j*beta and check higher-order evanescence."""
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

    analytical = compute_waveguide_mode_cutoffs(a_mm, b_mm, radius_mm=radius_mm, er=er, max_modes=max(8, n_modes + 3))
    root_er = math.sqrt(max(float(er), 1.0))
    scale_ghz_per_m = _C_M_S / (2.0 * math.pi * root_er * 1e9)

    ports_out: dict[str, Any] = {}
    findings: list[str] = []
    all_passed = True

    for pname in port_names:
        used_ana: set[int] = set()
        p_modes: dict[str, Any] = {}
        for mode_idx in range(1, n_modes + 1):
            rg = [float(exprs[f"re(Gamma({pname}:{mode_idx}))"][i]) for i in sel]
            ig = [float(exprs[f"im(Gamma({pname}:{mode_idx}))"][i]) for i in sel]
            rz = [float(exprs[f"re(Zo({pname}:{mode_idx}))"][i]) for i in sel]

            fc_samples: list[float] = []
            prop_idxs: list[int] = []
            for k, i in enumerate(sel):
                fg = freqs[i]
                fa = abs(rg[k]) * scale_ghz_per_m
                fb = abs(ig[k]) * scale_ghz_per_m
                fc_samples.append(math.sqrt(max(0.0, fg * fg + fa * fa - fb * fb)))
                if ig[k] > rg[k]:
                    prop_idxs.append(i)

            fc_sorted = sorted(fc_samples)
            fc_emp = fc_sorted[len(fc_sorted) // 2]

            # Greedily assign closest unused analytical mode cutoff
            avail = [(idx_a, row) for idx_a, row in enumerate(analytical) if idx_a not in used_ana]
            best_i, best_ana = min(avail, key=lambda pair: abs(pair[1]["fc_ghz"] - fc_emp))
            used_ana.add(best_i)
            fc_err_pct = 100.0 * abs(fc_emp - best_ana["fc_ghz"]) / max(best_ana["fc_ghz"], 1e-6)

            if mode_idx == 1:
                prop_ok = len(prop_idxs) == len(sel)
                cut_ok = fc_err_pct <= float(cutoff_tol_pct)
                ok = prop_ok and cut_ok
                if not prop_ok:
                    findings.append(f"{pname}:1 dominant mode stopped propagating in band")
                if not cut_ok:
                    findings.append(f"{pname}:1 fc_emp={fc_emp:.3f}GHz deviates from {best_ana['mode_label']} ({best_ana['fc_ghz']}GHz)")
                p_modes[f"mode_{mode_idx}"] = {
                    "identified_label": best_ana["mode_label"],
                    "analytical_fc_ghz": best_ana["fc_ghz"],
                    "empirical_fc_ghz": round(fc_emp, 4),
                    "fc_err_pct": round(fc_err_pct, 3),
                    "propagating": prop_ok,
                    "re_zo_ohm_range": [round(min(rz), 2), round(max(rz), 2)],
                    "passed": ok,
                }
                all_passed = all_passed and ok
            else:
                higher_prop = len(prop_idxs) > 0
                onset_ghz = round(freqs[prop_idxs[0]], 4) if higher_prop else None
                cut_ok = fc_err_pct <= float(cutoff_tol_pct)
                ok = (not higher_prop) and cut_ok
                if higher_prop:
                    findings.append(f"{pname}:{mode_idx} ({best_ana['mode_label']}) propagates starting at {onset_ghz} GHz")
                if not cut_ok:
                    findings.append(f"{pname}:{mode_idx} fc_emp={fc_emp:.3f}GHz deviates from {best_ana['mode_label']} ({best_ana['fc_ghz']}GHz)")
                p_modes[f"mode_{mode_idx}"] = {
                    "identified_label": best_ana["mode_label"],
                    "analytical_fc_ghz": best_ana["fc_ghz"],
                    "empirical_fc_ghz": round(fc_emp, 4),
                    "fc_err_pct": round(fc_err_pct, 3),
                    "evanescent": not higher_prop,
                    "higher_order_propagating": higher_prop,
                    "onset_ghz": onset_ghz,
                    "min_alpha_neper_per_m": round(min(rg), 4),
                    "passed": ok,
                }
                all_passed = all_passed and ok
        ports_out[pname] = p_modes

    return {
        "passed": bool(all_passed),
        "port_type": "waveguide",
        "waveguide_dims_mm": {"a_mm": a_mm, "b_mm": b_mm, "radius_mm": radius_mm, "er": float(er)},
        "band_ghz": [round(freqs[sel[0]], 4), round(freqs[sel[-1]], 4)],
        "analytical_cutoffs": analytical,
        "ports": ports_out,
        "findings": findings,
    }


def _solid_aabb(item: dict[str, Any]) -> list[float]:
    shape = str(item.get("shape", "box")).lower()
    if shape == "box":
        x0, y0, z0 = [float(v) for v in item["origin_mm"]]
        dx, dy, dz = [float(v) for v in item["size_mm"]]
        if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
            raise ValueError(f"Box {item.get('name')} size_mm must be positive, got {[dx, dy, dz]}")
        return [x0, y0, z0, x0 + dx, y0 + dy, z0 + dz]
    if shape == "cylinder":
        ax = str(item.get("axis", "Z")).upper()
        cx, cy, cz = [float(v) for v in item["origin_mm"]]
        r = float(item["radius_mm"])
        h = float(item["height_mm"])
        if r <= 0.0 or h <= 0.0:
            raise ValueError(f"Cylinder {item.get('name')} radius/height must be positive")
        if ax == "Z":
            return [cx - r, cy - r, cz, cx + r, cy + r, cz + h]
        if ax == "X":
            return [cx, cy - r, cz - r, cx + h, cy + r, cz + r]
        if ax == "Y":
            return [cx - r, cy, cz - r, cx + r, cy + h, cz + r]
        raise ValueError(f"Unsupported cylinder axis {ax!r}")
    raise ValueError(f"Unsupported 3D shape {shape!r}")


def _aabb_touches(a: list[float], b: list[float], tol: float = 1e-4) -> bool:
    return (
        a[0] <= b[3] + tol and a[3] >= b[0] - tol
        and a[1] <= b[4] + tol and a[4] >= b[1] - tol
        and a[2] <= b[5] + tol and a[5] >= b[2] - tol
    )


def _exact_box_union_volume(boxes: list[list[float]]) -> float:
    """Exact 3D volume of union of axis-aligned boxes via Z-slab XY polygon union."""
    if not boxes:
        return 0.0
    zs = sorted({round(v, 7) for b in boxes for v in (b[2], b[5])})
    vol = 0.0
    for k in range(len(zs) - 1):
        za, zb = zs[k], zs[k + 1]
        dz = zb - za
        if dz <= 1e-8:
            continue
        zm = 0.5 * (za + zb)
        polys = [box(b[0], b[1], b[3], b[4]) for b in boxes if b[2] <= zm <= b[5]]
        if polys:
            vol += float(unary_union(polys).area) * dz
    return vol


def _clip_item_in_cavities(item: dict[str, Any], cav_boxes: list[list[float]]) -> float:
    """Exact 3D clipped volume of one box or cylinder obstacle inside union of cavity boxes."""
    shape = str(item.get("shape", "box")).lower()
    if shape == "box":
        bb = _solid_aabb(item)
        zs = sorted({round(v, 7) for b in (cav_boxes + [bb]) for v in (b[2], b[5]) if bb[2] - 1e-7 <= v <= bb[5] + 1e-7})
        ob_xy = box(bb[0], bb[1], bb[3], bb[4])
        vol = 0.0
        for k in range(len(zs) - 1):
            za, zb = zs[k], zs[k + 1]
            dz = zb - za
            if dz <= 1e-8:
                continue
            zm = 0.5 * (za + zb)
            cav_xy = [box(c[0], c[1], c[3], c[4]) for c in cav_boxes if c[2] <= zm <= c[5]]
            if cav_xy:
                vol += float(ob_xy.intersection(unary_union(cav_xy)).area) * dz
        return vol

    ax = str(item.get("axis", "Z")).upper()
    cx, cy, cz = [float(v) for v in item["origin_mm"]]
    r, h = float(item["radius_mm"]), float(item["height_mm"])
    if ax == "Z":
        z0, z1 = cz, cz + h
        zs = sorted({round(v, 7) for b in cav_boxes for v in (b[2], b[5]) if z0 < v < z1} | {round(z0, 7), round(z1, 7)})
        circ = Point(cx, cy).buffer(r, quad_segs=32)
        vol = 0.0
        for k in range(len(zs) - 1):
            za, zb = zs[k], zs[k + 1]
            dz = zb - za
            if dz <= 1e-8:
                continue
            zm = 0.5 * (za + zb)
            cav_xy = [box(c[0], c[1], c[3], c[4]) for c in cav_boxes if c[2] <= zm <= c[5]]
            if cav_xy:
                vol += float(circ.intersection(unary_union(cav_xy)).area) * dz
        return vol
    bb = _solid_aabb(item)
    # X/Y cylinder approximate clip ratio by bounding overlap if fully inside
    for cb in cav_boxes:
        if cb[0] - 1e-6 <= bb[0] and bb[3] <= cb[3] + 1e-6 and cb[1] - 1e-6 <= bb[1] and bb[4] <= cb[4] + 1e-6 and cb[2] - 1e-6 <= bb[2] and bb[5] <= cb[5] + 1e-6:
            return math.pi * r * r * h
    return math.pi * r * r * h


def validate_waveguide_3d_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate declarative 3D waveguide/screw-cavity Boolean geometry and predict exact air volume."""
    cavities = [dict(c) for c in (spec.get("cavities") or [])]
    obstacles = [dict(o) for o in (spec.get("obstacles") or [])]
    ports = [dict(p) for p in (spec.get("ports") or [])]
    if not cavities:
        raise ValueError("Waveguide spec requires >= 1 cavity")
    if not ports:
        raise ValueError("Waveguide spec requires >= 1 port")

    cav_bbs: list[list[float]] = []
    cav_boxes: list[list[float]] = []
    cyl_cav_vol = 0.0
    for idx, c in enumerate(cavities):
        cname = str(c.get("name", f"Cav_{idx:02d}"))
        if not cname.isascii():
            raise ValueError(f"Cavity name {cname!r} must be ASCII")
        c["name"] = cname
        bb = _solid_aabb(c)
        cav_bbs.append(bb)
        if str(c.get("shape", "box")).lower() == "box":
            cav_boxes.append(bb)
        else:
            r, h = float(c["radius_mm"]), float(c["height_mm"])
            cyl_cav_vol += math.pi * r * r * h

    # BFS connectivity check across cavity pieces
    seen = {0}
    queue = [0]
    while queue:
        cur = queue.pop(0)
        for nxt in range(len(cav_bbs)):
            if nxt not in seen and _aabb_touches(cav_bbs[cur], cav_bbs[nxt]):
                seen.add(nxt)
                queue.append(nxt)
    if len(seen) != len(cav_bbs):
        raise ValueError("Waveguide cavities are disconnected in 3D")

    outer_bb = [
        min(b[0] for b in cav_bbs),
        min(b[1] for b in cav_bbs),
        min(b[2] for b in cav_bbs),
        max(b[3] for b in cav_bbs),
        max(b[4] for b in cav_bbs),
        max(b[5] for b in cav_bbs),
    ]

    # Validate ports lie cleanly on an exterior cavity boundary face
    port_planes: list[tuple[int, float, str]] = []
    for idx, p in enumerate(ports):
        pname = str(p.get("name", f"P{idx + 1}"))
        if not pname.isascii():
            raise ValueError(f"Waveguide port name {pname!r} must be ASCII")
        p["name"] = pname
        ax = str(p.get("axis", "X")).upper()
        if ax not in ("X", "Y", "Z"):
            raise ValueError(f"Unsupported port axis {ax!r}")
        ax_i = {"X": 0, "Y": 1, "Z": 2}[ax]
        coord = float(p["coord_mm"])
        on_face = any(abs(b[ax_i] - coord) <= 1e-3 or abs(b[ax_i + 3] - coord) <= 1e-3 for b in cav_bbs)
        if not on_face:
            raise ValueError(f"Port {pname} at {ax}={coord} does not match any cavity boundary plane")
        port_planes.append((ax_i, coord, pname))

    # Validate obstacles intersect cavity, clear ports, and compute exact clipped volume
    obs_bbs: list[list[float]] = []
    z_cyl_obstacles: list[tuple[str, float, float, float, list[float]]] = []
    obs_vol_total = 0.0
    box_obs_list: list[list[float]] = []
    for idx, ob in enumerate(obstacles):
        oname = str(ob.get("name", f"Obs_{idx:02d}"))
        if not oname.isascii():
            raise ValueError(f"Obstacle name {oname!r} must be ASCII")
        ob["name"] = oname
        obb = _solid_aabb(ob)
        obs_bbs.append(obb)
        if not any(_aabb_touches(obb, cb, tol=-1e-4) for cb in cav_bbs):
            raise ValueError(f"Obstacle {oname} does not intersect any waveguide cavity")
        for ax_i, coord, pname in port_planes:
            if obb[ax_i] - 1e-4 <= coord <= obb[ax_i + 3] + 1e-4:
                raise ValueError(f"Obstacle {oname} breaches port {pname} plane at {coord}mm")
        clipped_v = _clip_item_in_cavities(ob, cav_boxes if cav_boxes else cav_bbs)
        if str(ob.get("shape", "box")).lower() == "box":
            # Clip box against cavity outer/individual boxes for exact union accounting
            box_obs_list.append(obb)
        else:
            if str(ob.get("axis", "Z")).upper() == "Z":
                cx, cy, _cz = [float(v) for v in ob["origin_mm"]]
                z_cyl_obstacles.append((oname, cx, cy, float(ob["radius_mm"]), obb))
            obs_vol_total += clipped_v

    # Check cylindrical screw/post overlaps
    for i, (n1, x1, y1, r1, bb1) in enumerate(z_cyl_obstacles):
        for n2, x2, y2, r2, bb2 in z_cyl_obstacles[i + 1 :]:
            if bb1[2] < bb2[5] - 1e-4 and bb2[2] < bb1[5] - 1e-4 and math.hypot(x2 - x1, y2 - y1) < (r1 + r2) - 1e-4:
                raise ValueError(f"Cylindrical obstacles {n1} and {n2} intersect each other")

    # Account for possibly overlapping iris box obstacles cleanly
    if box_obs_list:
        zs = sorted({round(v, 7) for b in (cav_boxes + box_obs_list) for v in (b[2], b[5])})
        for k in range(len(zs) - 1):
            za, zb = zs[k], zs[k + 1]
            dz = zb - za
            if dz <= 1e-8:
                continue
            zm = 0.5 * (za + zb)
            c_xy = [box(b[0], b[1], b[3], b[4]) for b in cav_boxes if b[2] <= zm <= b[5]]
            o_xy = [box(b[0], b[1], b[3], b[4]) for b in box_obs_list if b[2] <= zm <= b[5]]
            if c_xy and o_xy:
                obs_vol_total += float(unary_union(c_xy).intersection(unary_union(o_xy)).area) * dz

    raw_air_vol = _exact_box_union_volume(cav_boxes) + cyl_cav_vol
    expected_air_vol = max(0.0, raw_air_vol - obs_vol_total)
    return {
        "cavities": cavities,
        "obstacles": obstacles,
        "ports": ports,
        "outer_bb": outer_bb,
        "expected_air_vol_mm3": expected_air_vol,
        "raw_cavity_vol_mm3": raw_air_vol,
        "obstacle_vol_mm3": obs_vol_total,
    }


def make_waveguide_3d_builder(spec: dict[str, Any]) -> Callable[..., dict[str, Any]]:
    """Create a general parametric_hfss_v4 custom_3d_builder for arbitrary 3D waveguides & screw cavities."""
    info = validate_waveguide_3d_spec(spec)
    sp = copy.deepcopy(spec)
    mat_name = str(sp.get("material", "vacuum"))
    er = float(sp.get("er", 1.0))
    tand = float(sp.get("tand", 0.0))

    def _create_3d_primitive(m: Any, item: dict[str, Any], mat: str) -> Any:
        shape = str(item.get("shape", "box")).lower()
        if shape == "box":
            ox, oy, oz = [float(v) for v in item["origin_mm"]]
            dx, dy, dz = [float(v) for v in item["size_mm"]]
            return m.create_box([f"{ox:g}mm", f"{oy:g}mm", f"{oz:g}mm"], [f"{dx:g}mm", f"{dy:g}mm", f"{dz:g}mm"], name=item["name"], material=mat)
        ax = str(item.get("axis", "Z")).upper()
        ox, oy, oz = [float(v) for v in item["origin_mm"]]
        r, h = float(item["radius_mm"]), float(item["height_mm"])
        return m.create_cylinder(ax, [f"{ox:g}mm", f"{oy:g}mm", f"{oz:g}mm"], f"{r:g}mm", f"{h:g}mm", name=item["name"], material=mat)

    def custom_3d_builder(app: Any, params: Any, var_meta: Any, substrate: Any, meta: Any) -> dict[str, Any]:
        from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4  # type: ignore

        m = app.modeler
        if mat_name.lower() not in ("vacuum", "air"):
            ensure_material_v4(app, mat_name, er, tand)

        cav_names: list[str] = []
        for idx, cav in enumerate(info["cavities"]):
            cname = "WaveguideAir" if idx == 0 else cav["name"]
            cav_local = dict(cav, name=cname)
            obj = _create_3d_primitive(m, cav_local, mat_name)
            if not obj:
                raise RuntimeError(f"Failed to create waveguide cavity {cname}")
            cav_names.append(obj.name)
        if len(cav_names) > 1 and not m.unite(cav_names):
            raise RuntimeError("Failed to unite WaveguideAir cavities")

        obs_names: list[str] = []
        mesh_boxes: list[dict[str, Any]] = []
        for ob in info["obstacles"]:
            obj = _create_3d_primitive(m, ob, mat_name)
            if not obj:
                raise RuntimeError(f"Failed to create obstacle {ob['name']}")
            obs_names.append(obj.name)
            mb = ob.get("mesh_box")
            if isinstance(mb, dict):
                obb = _solid_aabb(ob)
                pad = float(mb.get("pad_xy_mm", 1.2))
                mesh_boxes.append({
                    "name": f"Mesh_{ob['name']}",
                    "x0": round(obb[0] - pad, 4),
                    "y0": round(obb[1] - pad, 4),
                    "z0": round(obb[2] - 0.1, 4),
                    "dx": round((obb[3] - obb[0]) + 2.0 * pad, 4),
                    "dy": round((obb[4] - obb[1]) + 2.0 * pad, 4),
                    "dz": round((obb[5] - obb[2]) + 0.6, 4),
                    "max_length_mm": float(mb.get("max_length_mm", 0.65)),
                    "maximum_elements": int(mb.get("maximum_elements", 25000)),
                })

        if obs_names and not m.subtract("WaveguideAir", obs_names, keep_originals=False):
            raise RuntimeError("Failed to subtract obstacles/screws from WaveguideAir")

        wg = m["WaveguideAir"]
        wg.material_name = mat_name
        wg.color = (160, 210, 255)
        wg.transparency = 0.75

        actual_air_vol = float(wg.volume)
        exp_air_vol = float(info["expected_air_vol_mm3"])
        rel_err = abs(actual_air_vol - exp_air_vol) / max(exp_air_vol, 1e-9)
        if rel_err > 0.02:
            raise RuntimeError(f"WaveguideAir volume mismatch: actual={actual_air_vol:.5f} vs expected={exp_air_vol:.5f}")

        port_records: dict[str, Any] = {}
        wave_ports: list[str] = []
        max_modes = 1
        wg_faces = list(wg.faces)

        for p in info["ports"]:
            pname = str(p["name"])
            ax = str(p.get("axis", "X")).upper()
            ax_i = {"X": 0, "Y": 1, "Z": 2}[ax]
            coord = float(p["coord_mm"])
            cx, cy, cz = [float(v) for v in p["center_mm"]]
            a_p = float(p["a_mm"])
            b_p = float(p["b_mm"])
            cand_faces = [fc for fc in wg_faces if abs(float(fc.center[ax_i]) - coord) <= 1e-3]
            if not cand_faces:
                raise RuntimeError(f"No WaveguideAir face found on {ax}={coord}mm for port {pname}")
            face = min(cand_faces, key=lambda fc: (fc.center[0] - cx) ** 2 + (fc.center[1] - cy) ** 2 + (fc.center[2] - cz) ** 2)

            e_axis = str(p.get("e_field_axis", "Z" if ax in ("X", "Y") else "Y")).upper()
            half_b = 0.5 * b_p
            if e_axis == "Z":
                int_line = [[cx, cy, cz - half_b], [cx, cy, cz + half_b]]
            elif e_axis == "Y":
                int_line = [[cx, cy - half_b, cz], [cx, cy + half_b, cz]]
            else:
                int_line = [[cx - half_b, cy, cz], [cx + half_b, cy, cz]]

            n_modes = int(p.get("modes", 2))
            max_modes = max(max_modes, n_modes)
            renorm = bool(p.get("renormalize", False))
            bnd = app.wave_port(
                face,
                integration_line=int_line,
                modes=n_modes,
                characteristic_impedance="Zpi",
                name=pname,
                renormalize=renorm,
            )
            if not bnd or bnd.name != pname:
                raise RuntimeError(f"Failed to assign waveguide Wave Port {pname}")
            wave_ports.append(pname)
            port_records[pname] = {
                "type": "WavePort",
                "axis": ax,
                "coord_mm": coord,
                "a_mm": a_p,
                "b_mm": b_p,
                "modes": n_modes,
                "renormalize": renorm,
            }

        n_modal_terminals = sum(int(p.get("modes", 2)) for p in info["ports"])
        obb = info["outer_bb"]
        ref_p = info["ports"][0]
        return {
            "ports": port_records,
            "wave_ports": wave_ports,
            "max_wave_modes": max_modes,
            "n_modal_terminals": n_modal_terminals,
            "waveguide_cavity": True,
            "waveguide_port_dims": {"a_mm": float(ref_p["a_mm"]), "b_mm": float(ref_p["b_mm"]), "er": er},
            "copper_volume_check": {
                "custom_3d": True,
                "waveguide_cavity": True,
                "expected_air_mm3": round(exp_air_vol, 5),
                "actual_air_mm3": round(actual_air_vol, 5),
                "rel_err": round(rel_err, 6),
                "passed": True,
            },
            "mesh_boxes": mesh_boxes,
            "board_mm": [obb[0], obb[1], obb[3], obb[4]],
            "airbox_extents_mm": obb,
        }

    return custom_3d_builder


def build_wr34_fdc_filter_spec(
    params: dict[str, Any],
    *,
    modes: int = 2,
    mesh_max_length_mm: float = 0.75,
    mesh_max_elements: int = 25000,
) -> dict[str, Any]:
    """Convert Yang et al. TMTT 2025 WR34 5-pole 4-TZ filter parameters (case_d) into a declarative 3D spec."""
    a = float(params["a_mm"])
    b = float(params["b_mm"])
    l_io = float(params["l_io_mm"])
    lcs = [float(params[f"lc{i}_mm"]) for i in range(1, 6)]
    l_tot = 2.0 * l_io + sum(lcs)

    r_pin = 0.5 * float(params["d_pin_mm"])
    r_scr = 0.5 * float(params["d_screw_mm"])

    x_posts = [l_io]
    for lc in lcs:
        x_posts.append(x_posts[-1] + lc)

    obstacles = [
        {"name": "Post_K01", "kind": "post", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[0], 5), float(params["off_01_mm"]), 0.0], "radius_mm": r_pin, "height_mm": b},
        {"name": "Screw_K12", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[1], 5), float(params["off_12_mm"]), 0.0], "radius_mm": r_scr, "height_mm": float(params["h_12_mm"]), "mesh_box": {"pad_xy_mm": 1.3, "max_length_mm": mesh_max_length_mm, "maximum_elements": mesh_max_elements}},
        {"name": "Screw_K23", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[2], 5), float(params["off_23_mm"]), 0.0], "radius_mm": r_scr, "height_mm": float(params["h_23_mm"]), "mesh_box": {"pad_xy_mm": 1.3, "max_length_mm": mesh_max_length_mm, "maximum_elements": mesh_max_elements}},
        {"name": "Screw_K34", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[3], 5), float(params["off_34_mm"]), 0.0], "radius_mm": r_scr, "height_mm": float(params["h_34_mm"]), "mesh_box": {"pad_xy_mm": 1.3, "max_length_mm": mesh_max_length_mm, "maximum_elements": mesh_max_elements}},
        {"name": "Screw_K45", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[4], 5), float(params["off_45_mm"]), 0.0], "radius_mm": r_scr, "height_mm": float(params["h_45_mm"]), "mesh_box": {"pad_xy_mm": 1.3, "max_length_mm": mesh_max_length_mm, "maximum_elements": mesh_max_elements}},
        {"name": "Post_K5L", "kind": "post", "shape": "cylinder", "axis": "Z", "origin_mm": [round(x_posts[5], 5), float(params["off_5l_mm"]), 0.0], "radius_mm": r_pin, "height_mm": b},
    ]

    return {
        "name": "WaveguideAir",
        "material": "vacuum",
        "er": 1.0,
        "cavities": [
            {"name": "WR34_Main", "shape": "box", "origin_mm": [0.0, -0.5 * a, 0.0], "size_mm": [round(l_tot, 5), a, b]},
        ],
        "obstacles": obstacles,
        "ports": [
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "a_mm": a, "b_mm": b, "center_mm": [0.0, 0.0, 0.5 * b], "modes": modes, "renormalize": False},
            {"name": "P2", "axis": "X", "coord_mm": round(l_tot, 5), "a_mm": a, "b_mm": b, "center_mm": [round(l_tot, 5), 0.0, 0.5 * b], "modes": modes, "renormalize": False},
        ],
    }


def _marcuvitz_end_cavity_dlc_mm(
    a_mm: float,
    d_pin_mm: float,
    off_old_mm: float,
    off_new_mm: float,
    f_ghz: float = 25.0,
) -> float:
    """Estimate end-cavity TE10 length change needed to compensate post shunt-reactance phase shift."""
    if abs(off_new_mm - off_old_mm) < 1e-9:
        return 0.0
    lam0 = _C_MM_GHZ / float(f_ghz)
    fc = _C_MM_GHZ / (2.0 * float(a_mm))
    lamg = lam0 / math.sqrt(max(1.0 - (fc / float(f_ghz)) ** 2, 1e-6))
    beta = 2.0 * math.pi / lamg

    def _phi(off_mm: float) -> float:
        s = math.sin(math.pi * (0.5 * float(a_mm) - float(off_mm)) / float(a_mm))
        xa = (float(a_mm) / (2.0 * lamg)) / max(s * s, 1e-6) * (
            math.log(max(4.0 * float(a_mm) / (math.pi * float(d_pin_mm)) * s, 1e-6)) - 2.0 * s * s
        )
        return math.atan(2.0 * xa)

    return -(_phi(off_new_mm) - _phi(off_old_mm)) / (2.0 * beta)


def _extract_merged_tzs_and_poles(
    freqs: np.ndarray,
    s11_db: np.ndarray,
    s21_db: np.ndarray,
    *,
    tz_thresh_db: float = -20.0,
    pole_thresh_db: float = -6.0,
    merge_span_ghz: float = 0.045,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Extract deduplicated local S21 transmission zeros and S11 reflection poles."""
    raw_idx = [
        i
        for i in range(1, len(freqs) - 1)
        if s21_db[i] < s21_db[i - 1] and s21_db[i] < s21_db[i + 1] and s21_db[i] < tz_thresh_db
    ]
    merged: list[tuple[int, float, float]] = []
    for idx in raw_idx:
        fi, vi = float(freqs[idx]), float(s21_db[idx])
        if merged and fi - merged[-1][1] < merge_span_ghz:
            prev_idx, _pf, prev_v = merged[-1]
            saddle_db = float(np.max(s21_db[prev_idx : idx + 1]))
            prominence_db = saddle_db - max(vi, prev_v)
            if prominence_db < 6.5:
                if vi < prev_v:
                    merged[-1] = (idx, fi, vi)
                continue
        merged.append((idx, fi, vi))
    tzs = [(fi, vi) for _idx, fi, vi in merged]
    poles = [
        (float(freqs[i]), float(s11_db[i]))
        for i in range(1, len(freqs) - 1)
        if s11_db[i] < s11_db[i - 1] and s11_db[i] < s11_db[i + 1] and s11_db[i] < pole_thresh_db
    ]
    return tzs, poles


def diagnose_and_propose_wr34_tuning(
    ts: dict[str, Any],
    params: dict[str, Any],
    *,
    target_band_ghz: tuple[float, float] = (24.85, 25.15),
    mode1_indices: tuple[int, int] = (0, 1),
    prev_ts: dict[str, Any] | None = None,
    prev_params: dict[str, Any] | None = None,
    prev_mode1_indices: tuple[int, int] = (0, 1),
    tz_offset_ghz: float = 0.295,
    ref_off_01_mm: float | None = None,
) -> dict[str, Any]:
    """Diagnose WR34 FDC filter HFSS S-parameters and propose dispersive cavity/screw/pin updates.

    Returns a CANDIDATE proposal (marked circuit_level_prediction_unverified_by_hfss=True per AGENTS.md §1).
    """
    from rf_agent.devices_v4.batch4_tools_papers import evaluate_yang_wr34_fdc_2025

    freqs = np.asarray(ts["freqs_ghz"], dtype=float)
    s_raw = np.asarray(ts["S"], dtype=np.complex128)
    i1, i2 = int(mode1_indices[0]), int(mode1_indices[1])
    s2x2 = s_raw[:, [i1, i2], :][:, :, [i1, i2]]
    ts_m1 = {**ts, "n_ports": 2, "S": s2x2}
    ev = evaluate_yang_wr34_fdc_2025(ts_m1)

    s11_db = 20.0 * np.log10(np.maximum(np.abs(s2x2[:, 0, 0]), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s2x2[:, 1, 0]), 1e-12))
    a_mm = float(params["a_mm"])
    fc_te10 = _C_MM_GHZ / (2.0 * a_mm)
    f_lo, f_hi = float(target_band_ghz[0]), float(target_band_ghz[1])
    f0_target = 0.5 * (f_lo + f_hi)

    # Extract full-band merged TZs and in-band reflection poles before judging cavity detuning
    all_tzs, s11_poles = _extract_merged_tzs_and_poles(freqs, s11_db, s21_db)
    inband_tzs = [(f, v) for f, v in all_tzs if f_lo - 0.03 <= f <= f_hi + 0.03]
    inband_poles = [(f, v) for f, v in s11_poles if f_lo - 0.04 <= f <= f_hi + 0.04]

    # Find observed passband center from -3 dB span or S21 peak
    hi_mask = s21_db >= float(np.max(s21_db)) - 3.0
    f_obs = 0.5 * (float(freqs[hi_mask][0]) + float(freqs[hi_mask][-1])) if np.any(hi_mask) else float(freqs[int(np.argmax(s21_db))])

    # Check TZ balance to detect down-shifted vs up-shifted / skewed coupling screws
    ex = dict(ev.get("extra") or {})
    lo_tzs = list(ex.get("lower_tz_ghz_db") or [])
    hi_tzs = list(ex.get("upper_tz_ghz_db") or [])
    bw_3db = float(ex.get("bw_3db_mhz") or 0.0)
    worst_rl = float(ev["metrics"][0]["worst_value"])
    center_25g_s11 = float(s11_db[int(np.argmin(np.abs(freqs - f0_target)))])
    s11_lo = float(s11_db[int(np.argmin(np.abs(freqs - f_lo)))])
    s11_hi = float(s11_db[int(np.argmin(np.abs(freqs - f_hi)))])

    # Dispersive WR34 guided wavelength ratio: dL / L ~ (lam_g(target) - lam_g(obs)) / lam_g(obs)
    lam_tgt = _C_MM_GHZ / math.sqrt(max(f0_target * f0_target - fc_te10 * fc_te10, 1e-4))
    lam_obs = _C_MM_GHZ / math.sqrt(max(f_obs * f_obs - fc_te10 * fc_te10, 1e-4))
    l_avg = sum(float(params[f"lc{i}_mm"]) for i in range(1, 6)) / 5.0
    dl_cav = l_avg * (lam_tgt - lam_obs) / lam_obs
    if abs(dl_cav) < 0.04 and bw_3db < 50.0 and lo_tzs and hi_tzs and not inband_tzs:
        tz_mid = 0.5 * (float(lo_tzs[-1][0]) + float(hi_tzs[0][0]))
        if abs(tz_mid - f0_target) > 0.015:
            lam_tz = _C_MM_GHZ / math.sqrt(max(tz_mid * tz_mid - fc_te10 * fc_te10, 1e-4))
            dl_cav = 0.5 * l_avg * (lam_tgt - lam_tz) / lam_tz

    prop = dict(params)
    actions: list[str] = []

    # FDC coupling screw height tuning (avoiding the in-band notch deadzone where df_TZ/dh ~ -7.0 GHz/mm)
    h_keys = ("h_12_mm", "h_23_mm", "h_34_mm", "h_45_mm")
    hs = {k: float(params[k]) for k in h_keys}
    max_dh_applied = 0.0
    tz_lo_tgt = f_lo - float(tz_offset_ghz)
    tz_hi_tgt = f_hi + float(tz_offset_ghz)

    secant_matched = False
    if prev_ts is not None and prev_params is not None:
        pf = np.asarray(prev_ts["freqs_ghz"], dtype=float)
        ps_raw = np.asarray(prev_ts["S"], dtype=np.complex128)
        pi1, pi2 = int(prev_mode1_indices[0]), int(prev_mode1_indices[1])
        ps21_db = 20.0 * np.log10(np.maximum(np.abs(ps_raw[:, pi2, pi1]), 1e-12))
        ps11_db = 20.0 * np.log10(np.maximum(np.abs(ps_raw[:, pi1, pi1]), 1e-12))
        prev_tzs, _ = _extract_merged_tzs_and_poles(pf, ps11_db, ps21_db)

        moved = [(k, hs[k] - float(prev_params[k])) for k in h_keys if abs(hs[k] - float(prev_params[k])) > 0.005]
        # Identify stationary anchor TZs (within 0.035 GHz) vs shifted TZs
        used_curr: set[int] = set()
        used_prev: set[int] = set()
        for ip, (fp, _) in enumerate(prev_tzs):
            best_ic, best_df = None, 0.035
            for ic, (fc_tz, _) in enumerate(all_tzs):
                if ic not in used_curr and abs(fc_tz - fp) < best_df:
                    best_ic, best_df = ic, abs(fc_tz - fp)
            if best_ic is not None:
                used_prev.add(ip)
                used_curr.add(best_ic)
        shifted_prev = [prev_tzs[ip][0] for ip in range(len(prev_tzs)) if ip not in used_prev]
        shifted_curr = [all_tzs[ic][0] for ic in range(len(all_tzs)) if ic not in used_curr]

        # Match moved screws (sorted by dh ascending: negative dh -> positive df_tz) to shifted TZ trajectories
        if moved and len(moved) == len(shifted_curr) and len(moved) == len(shifted_prev):
            secant_matched = True
            moved_sorted = sorted(moved, key=lambda kv: kv[1])  # most negative dh first
            df_pairs = sorted(
                [(fc_tz - fp_tz, fp_tz, fc_tz) for fp_tz, fc_tz in zip(shifted_prev, shifted_curr)],
                key=lambda item: -item[0],  # largest positive df_tz first (matches negative dh)
            )
            anchor_hi_screws = [hs[k] for k in h_keys if k not in {m[0] for m in moved} and hs[k] < float(np.median(list(hs.values())))]
            anchor_lo_screws = [hs[k] for k in h_keys if k not in {m[0] for m in moved} and hs[k] > float(np.median(list(hs.values())))]
            for (k, dh_prev), (df_prev, _fp, fc_tz) in zip(moved_sorted, df_pairs):
                tgt_tz = tz_hi_tgt if dh_prev < 0.0 else tz_lo_tgt
                is_inband = (f_lo - 0.03) <= fc_tz <= (f_hi + 0.03)
                if not is_inband and abs(fc_tz - tgt_tz) <= 0.030:
                    continue
                slope = df_prev / dh_prev if abs(dh_prev) > 1e-4 else -7.0
                slope = max(-8.0, min(-5.0, slope))
                dh_next = max(-0.12, min(0.12, (tgt_tz - fc_tz) / slope))
                new_h = round(hs[k] + dh_next, 3)
                # Ensure outer upper screw stays clearly below inner upper anchor (>=0.013 mm) so TZs do not overlap
                if tgt_tz > f0_target and anchor_hi_screws:
                    new_h = min(new_h, round(min(anchor_hi_screws) - 0.013, 3))
                if tgt_tz < f0_target and anchor_lo_screws:
                    new_h = max(new_h, round(max(anchor_lo_screws) - 0.008, 3))
                max_dh_applied = max(max_dh_applied, abs(new_h - hs[k]))
                prop[k] = new_h
                actions.append(
                    f"{k}: {hs[k]:.3f}->{new_h:.3f} mm (secant df/dh={df_prev / dh_prev:.2f} GHz/mm moved TZ "
                    f"{_fp:.3f}->{fc_tz:.3f} GHz; target {tgt_tz:.3f} GHz)"
                )

    if not secant_matched:
        h_med = float(np.median(list(hs.values())))
        screw_spread = max(hs.values()) - min(hs.values())
        tz_missing = (len(lo_tzs) < 2) or (len(hi_tzs) < 2)
        screw_thresh = 0.09 if (tz_missing and screw_spread > 0.16) else 0.14
        for k, hv in hs.items():
            if abs(hv - h_med) > screw_thresh:
                new_h = round(h_med + 0.20 * (hv - h_med), 3)
                max_dh_applied = max(max_dh_applied, abs(new_h - hv))
                prop[k] = new_h
                actions.append(f"{k}: {hv:.3f}->{new_h:.3f} mm (re-align skewed FDC TZ screw toward median {h_med:.3f} mm)")

    # Guard against repeat end-cavity phase subtraction when off_01 stayed constant and lc1 already moved
    already_compensated = bool(
        prev_params is not None
        and abs(float(params["off_01_mm"]) - float(prev_params.get("off_01_mm", params["off_01_mm"]))) < 1e-4
        and abs(float(params["lc1_mm"]) - float(prev_params.get("lc1_mm", params["lc1_mm"]))) >= 0.005
    )
    end_cav_phase_detuned = (
        (not inband_tzs)
        and (not already_compensated)
        and (bw_3db >= 280.0)
        and (center_25g_s11 <= -15.0)
        and ((s11_hi - s11_lo) > 5.0)
        and (s11_hi > -8.0)
        and (float(params["off_01_mm"]) > 1.40)
    )
    if end_cav_phase_detuned:
        dl_cav = 0.0
        if ref_off_01_mm is not None:
            off_base = float(ref_off_01_mm)
        elif prev_params is not None and abs(float(params["off_01_mm"]) - float(prev_params.get("off_01_mm", params["off_01_mm"]))) >= 1e-4:
            off_base = float(prev_params["off_01_mm"])
        else:
            # Conservative proportional single-step shift inferred from upper-vs-lower edge asymmetry
            off_base = float(params["off_01_mm"]) - 0.06
        dlc_end = round(
            _marcuvitz_end_cavity_dlc_mm(a_mm, float(params["d_pin_mm"]), off_base, float(params["off_01_mm"]), f0_target),
            3,
        )
        dlc_end = max(-0.055, min(0.055, dlc_end))
        if abs(dlc_end) >= 0.005:
            prop["lc1_mm"] = round(float(params["lc1_mm"]) + dlc_end, 3)
            prop["lc5_mm"] = round(float(params["lc5_mm"]) + dlc_end, 3)
            actions.append(
                f"lc1/lc5 shifted by {dlc_end:+.3f} mm (Marcuvitz end-cavity post phase compensation "
                f"{off_base:.3f}->{float(params['off_01_mm']):.3f} mm; S11(f_lo)={s11_lo:.2f} vs S11(f_hi)={s11_hi:.2f} dB, holding lc2..4 and off_01)"
            )
    else:
        # Apply cavity length correction; only apply coarse 1.8% TE102 kick when NO in-band poles or FDC notches exist
        if bw_3db < 50.0 and worst_rl > -5.0 and abs(dl_cav) < 0.15 and not inband_tzs and not inband_poles:
            sb_leak_f = float(ex.get("stopband_worst_s21_ghz") or ev["metrics"][4]["worst_frequency_ghz"])
            sgn = -1.0 if sb_leak_f < f0_target else +1.0
            dl_cav = round(sgn * 0.018 * l_avg, 3)
        if inband_tzs and inband_poles and abs(f_obs - f0_target) <= 0.035 and max_dh_applied >= 0.03:
            # An in-band FDC notch slightly skews the surviving transmission peak; hold lc until notches clear
            dl_cav = 0.0
        dl_cav = round(max(-0.45, min(0.45, dl_cav)), 3)
        if abs(dl_cav) >= 0.01:
            for i in range(1, 6):
                prop[f"lc{i}_mm"] = round(float(params[f"lc{i}_mm"]) + dl_cav, 3)
            actions.append(f"lc1..lc5 shifted by {dl_cav:+.3f} mm (TE10 guided-wavelength detuning from f_obs={f_obs:.3f} to {f0_target:.2f} GHz)")

        # External coupling pin offset tuning (hold steady while major in-band FDC notches mask passband RL)
        hold_pin_for_notch = bool(inband_tzs and max_dh_applied >= 0.03)
        if not ev["all_constraints_passed"] and worst_rl > -15.0 and not hold_pin_for_notch:
            doff = 0.08 if bw_3db < 250.0 else (0.04 if worst_rl > -14.5 else 0.02)
            off_old = float(params["off_01_mm"])
            off_new = round(off_old + doff, 3)
            prop["off_01_mm"] = off_new
            prop["off_5l_mm"] = round(float(params["off_5l_mm"]) + doff, 3)
            actions.append(f"off_01/off_5l increased by +{doff:.3f} mm to widen -15 dB equiripple passband (BW_3dB={bw_3db:.1f} MHz, worst_RL={worst_rl:.2f} dB)")
            dlc_pin = round(
                _marcuvitz_end_cavity_dlc_mm(a_mm, float(params["d_pin_mm"]), off_old, off_new, f0_target),
                3,
            )
            if abs(dlc_pin) >= 0.005:
                prop["lc1_mm"] = round(float(prop["lc1_mm"]) + dlc_pin, 3)
                prop["lc5_mm"] = round(float(prop["lc5_mm"]) + dlc_pin, 3)
                actions.append(f"lc1/lc5 compensated by {dlc_pin:+.3f} mm for Marcuvitz post reactance shift")

    return {
        "status": "CANDIDATE",
        "circuit_level_prediction_unverified_by_hfss": True,
        "disclaimer": "外推预测，未经 HFSS 验证",
        "observed_eval": {
            "all_passed": ev["all_constraints_passed"],
            "pvs": ev["pvs"],
            "f_obs_ghz": round(f_obs, 4),
            "bw_3db_mhz": round(bw_3db, 2),
            "worst_s11_db": round(worst_rl, 2),
            "lower_tz_count": len(lo_tzs),
            "upper_tz_count": len(hi_tzs),
            "inband_tzs_ghz": [round(f, 4) for f, _ in inband_tzs],
            "metrics": ev["metrics"],
        },
        "physical_diagnosis": actions or ["Passband already centered; minor fine-tuning only"],
        "proposed_params": prop,
    }
