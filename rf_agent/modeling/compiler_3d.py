"""OCCT / build123d watertight B-Rep 3D compiler, face port grounding, and STEP exporter."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Cylinder,
    GeomType,
    Locations,
    Mode,
    Plane,
    Rectangle,
    export_step,
    fillet,
    loft,
)

from .ir import CompiledModel, PortAnchor, Solid3DIR, Solid3DOpIR


def waveguide_spec_to_solid3d_ir(wg_spec: dict[str, Any], *, fillet_edges_mm: float = 0.0) -> Solid3DIR:
    """Convert a waveguide_3d_builder spec dict (cavities, obstacles, ports) into Solid3DIR."""
    ops: list[Solid3DOpIR] = []
    for idx, c in enumerate(wg_spec.get("cavities") or []):
        ops.append(
            Solid3DOpIR(
                name=str(c.get("name", f"Cav_{idx:02d}")),
                op="union",
                shape=str(c.get("shape", "box")).lower(),  # type: ignore[arg-type]
                origin_mm=[float(v) for v in c["origin_mm"]],
                size_mm=[float(v) for v in c["size_mm"]] if c.get("size_mm") else None,
                radius_mm=float(c["radius_mm"]) if c.get("radius_mm") is not None else None,
                height_mm=float(c["height_mm"]) if c.get("height_mm") is not None else None,
                axis=str(c.get("axis", "Z")).upper(),  # type: ignore[arg-type]
                role="cavity",
            )
        )
    for idx, ob in enumerate(wg_spec.get("obstacles") or []):
        ops.append(
            Solid3DOpIR(
                name=str(ob.get("name", f"Obs_{idx:02d}")),
                op="subtract",
                shape=str(ob.get("shape", "box")).lower(),  # type: ignore[arg-type]
                origin_mm=[float(v) for v in ob["origin_mm"]],
                size_mm=[float(v) for v in ob["size_mm"]] if ob.get("size_mm") else None,
                radius_mm=float(ob["radius_mm"]) if ob.get("radius_mm") is not None else None,
                height_mm=float(ob["height_mm"]) if ob.get("height_mm") is not None else None,
                axis=str(ob.get("axis", "Z")).upper(),  # type: ignore[arg-type]
                role=str(ob.get("kind", "obstacle")),
            )
        )
    return Solid3DIR(
        name=str(wg_spec.get("name", "WaveguideAir")),
        material=str(wg_spec.get("material", "vacuum")),
        er=float(wg_spec.get("er", 1.0)),
        tand=float(wg_spec.get("tand", 0.0)),
        fillet_edges_mm=float(fillet_edges_mm),
        ops=ops,
        ports=[dict(p) for p in (wg_spec.get("ports") or [])],
    )


def _add_primitive_op(op_item: Solid3DOpIR) -> None:
    mode = Mode.SUBTRACT if op_item.op == "subtract" else Mode.ADD
    ox, oy, oz = [float(v) for v in op_item.origin_mm]
    if op_item.shape == "box":
        if not op_item.size_mm or len(op_item.size_mm) != 3:
            raise ValueError(f"Box op {op_item.name} requires size_mm=[dx, dy, dz]")
        dx, dy, dz = [float(v) for v in op_item.size_mm]
        with Locations((ox, oy, oz)):
            Box(dx, dy, dz, align=(Align.MIN, Align.MIN, Align.MIN), mode=mode)
        return

    if op_item.shape == "cylinder":
        if op_item.radius_mm is None or op_item.height_mm is None:
            raise ValueError(f"Cylinder op {op_item.name} requires radius_mm and height_mm")
        r, h = float(op_item.radius_mm), float(op_item.height_mm)
        ax = op_item.axis.upper()
        if ax == "Z":
            with Locations((ox, oy, oz)):
                Cylinder(radius=r, height=h, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=mode)
        elif ax == "X":
            with Locations(Plane.YZ.offset(ox).move(Locations((oy, oz)).location)):
                Cylinder(radius=r, height=h, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=mode)
        elif ax == "Y":
            with Locations(Plane.XZ.offset(-oy).move(Locations((ox, oz)).location)):
                Cylinder(radius=r, height=h, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=mode)
        else:
            raise ValueError(f"Unsupported cylinder axis {ax!r}")
        return

    if op_item.shape == "loft_rect":
        if not op_item.profile_start_mm or not op_item.profile_end_mm or not op_item.length_mm:
            raise ValueError(f"loft_rect op {op_item.name} requires profile_start_mm, profile_end_mm, length_mm")
        w0, h0 = [float(v) for v in op_item.profile_start_mm]
        w1, h1 = [float(v) for v in op_item.profile_end_mm]
        length = float(op_item.length_mm)
        ax = op_item.axis.upper()
        base_plane = {"Z": Plane.XY, "X": Plane.YZ, "Y": Plane.XZ}[ax]
        off0 = ox if ax == "X" else (oy if ax == "Y" else oz)
        with BuildSketch(base_plane.offset(off0)) as sk1:
            Rectangle(w0, h0)
        with BuildSketch(base_plane.offset(off0 + length)) as sk2:
            Rectangle(w1, h1)
        loft(sections=[sk1.sketch, sk2.sketch], ruled=True, mode=mode)
        return

    raise ValueError(f"Unsupported 3D shape {op_item.shape!r}")


def compile_solid_3d(spec: Solid3DIR | dict[str, Any], output_step: str | Path) -> CompiledModel:
    """Compile a Solid3DIR into an OCCT watertight B-Rep solid, ground port faces, and export STEP."""
    ir = spec if isinstance(spec, Solid3DIR) else Solid3DIR.model_validate(spec)
    if not ir.ops:
        raise ValueError("Solid3DIR requires >= 1 op")

    step_file = Path(output_step).resolve()
    step_file.parent.mkdir(parents=True, exist_ok=True)
    need_stage = (not str(step_file).isascii()) or (len(str(step_file)) >= 220)
    tmp_stage = Path(tempfile.mkdtemp(prefix="rfa_occt_")) if need_stage else None
    export_target = (tmp_stage / step_file.name) if tmp_stage is not None else step_file

    with BuildPart() as bp:
        for op_item in ir.ops:
            _add_primitive_op(op_item)

    part = bp.part
    if ir.fillet_edges_mm > 0.0:
        r_fil = float(ir.fillet_edges_mm)
        plane_edge_counts: dict[tuple[float, float, float], int] = {}
        for pf in part.faces():
            if pf.geom_type == GeomType.PLANE:
                for ed in pf.edges():
                    ec = ed.center()
                    k = (round(float(ec.X), 4), round(float(ec.Y), 4), round(float(ec.Z), 4))
                    plane_edge_counts[k] = plane_edge_counts.get(k, 0) + 1
        port_planes: list[tuple[str, float]] = [
            (str(p["axis"]).upper(), float(p["coord_mm"]))
            for p in ir.ports
            if "coord_mm" in p and "axis" in p
        ]
        safe_edges = []
        for ed in part.edges().filter_by(Axis.Z):
            ec = ed.center()
            k = (round(float(ec.X), 4), round(float(ec.Y), 4), round(float(ec.Z), 4))
            if plane_edge_counts.get(k, 0) < 2:
                continue
            on_port = any(
                (ax == "X" and abs(ec.X - val) < 0.05)
                or (ax == "Y" and abs(ec.Y - val) < 0.05)
                or (ax == "Z" and abs(ec.Z - val) < 0.05)
                for ax, val in port_planes
            )
            if not on_port:
                safe_edges.append(ed)
        if safe_edges:
            part = fillet(safe_edges, radius=r_fil)
    solids = list(part.solids())
    shells = list(part.shells())
    is_valid = bool(part.is_valid)
    is_manifold = all(bool(getattr(sh, "is_manifold", True)) for sh in shells) if shells else False
    vol_mm3 = float(part.volume)
    bb = part.bounding_box()
    outer_bb = [
        round(float(bb.min.X), 6),
        round(float(bb.min.Y), 6),
        round(float(bb.min.Z), 6),
        round(float(bb.max.X), 6),
        round(float(bb.max.Y), 6),
        round(float(bb.max.Z), 6),
    ]
    if not is_valid or not is_manifold or not solids or vol_mm3 <= 0.0:
        raise ValueError(
            f"OCCT B-Rep validation failed: valid={is_valid}, manifold={is_manifold}, solids={len(solids)}, vol={vol_mm3}"
        )

    # B-Rep grounding for every declared waveguide/3D port against actual OCCT faces
    grounded_ports: list[dict[str, Any]] = []
    port_anchors: list[PortAnchor] = []
    occt_faces = list(part.faces())
    for idx, p in enumerate(ir.ports):
        pname = str(p.get("name", f"P{idx + 1}"))
        ax = str(p.get("axis", "X")).upper()
        coord = float(p["coord_mm"])
        center_req = [float(v) for v in p.get("center_mm", [0.0, 0.0, 0.0])]
        axis_idx = {"X": 0, "Y": 1, "Z": 2}[ax]
        matched_face = None
        best_dist = 1e9
        for fc in occt_faces:
            c = fc.center()
            n = fc.normal_at(c)
            n_vec = (abs(n.X), abs(n.Y), abs(n.Z))
            c_vec = (float(c.X), float(c.Y), float(c.Z))
            if n_vec[axis_idx] < 0.98 or abs(c_vec[axis_idx] - coord) > 0.05:
                continue
            d_perp = math.hypot(
                sum((c_vec[k] - center_req[k]) ** 2 for k in range(3) if k != axis_idx) ** 0.5,
                0.0,
            )
            if d_perp < best_dist:
                best_dist = d_perp
                matched_face = (fc, c_vec, (float(n.X), float(n.Y), float(n.Z)))
        if matched_face is None or best_dist > 1.0:
            raise ValueError(f"3D port {pname} at {ax}={coord} mm failed B-Rep face grounding (best_dist={best_dist:.3f})")
        fc_obj, fc_center, fc_norm = matched_face
        a_p = float(p.get("a_mm", 0.0))
        b_p = float(p.get("b_mm", 0.0))
        grounded_ports.append({
            **p,
            "name": pname,
            "axis": ax,
            "coord_mm": coord,
            "occt_face_center_mm": [round(v, 6) for v in fc_center],
            "occt_face_normal": [round(v, 4) for v in fc_norm],
            "occt_face_area_mm2": round(float(fc_obj.area), 6),
        })
        port_anchors.append(
            PortAnchor(
                name=pname,
                x=round(fc_center[0], 6),
                y=round(fc_center[1], 6),
                z=round(fc_center[2], 6),
                width_mm=a_p or b_p or 1.0,
                layer=ir.name,
                port_type="wave",
                modes=int(p.get("modes", 1)),
            )
        )

    export_step(part, str(export_target))
    if not export_target.is_file() or export_target.stat().st_size <= 0:
        raise RuntimeError(f"Failed to export non-empty STEP file at {export_target}")
    if tmp_stage is not None:
        shutil.copy2(export_target, step_file)
        shutil.rmtree(tmp_stage, ignore_errors=True)

    return CompiledModel(
        kind="solid_3d",
        board_mm=[outer_bb[0], outer_bb[1], outer_bb[3], outer_bb[4]],
        expected_volumes_mm3={ir.name: round(vol_mm3, 6)},
        port_anchors=port_anchors,
        legacy_layout={**ir.model_dump(), "ports": grounded_ports},
        drc_summary={"passed": True, "defects": [], "warnings": []},
        step_path=str(step_file),
        brep_audit={
            "is_valid": is_valid,
            "is_manifold": is_manifold,
            "solids_count": len(solids),
            "faces_count": len(occt_faces),
            "volume_mm3": round(vol_mm3, 6),
            "outer_bb_mm": outer_bb,
            "fillet_edges_mm": ir.fillet_edges_mm,
            "grounded_ports": grounded_ports,
        },
    )


def build_wr34_hplane_tee_ir(
    *,
    d_sep_mm: float = 4.2,
    x_iris_mm: float = 8.0,
    p_iris_mm: float = 1.2,
    w_sep_mm: float = 1.2,
    t_iris_mm: float = 1.2,
    fillet_mm: float = 0.35,
    a_mm: float = 8.636,
    b_mm: float = 4.318,
    name: str = "wr34_hplane_tee",
) -> Solid3DIR:
    """Build a watertight CNC-filleted H-plane 3-port rectangular waveguide power divider Solid3DIR."""
    a = float(a_mm)
    b = float(b_mm)
    d_sep = float(d_sep_mm)
    x_iris = float(x_iris_mm)
    p_iris = float(p_iris_mm)
    w_sep = float(w_sep_mm)
    t_iris = float(t_iris_mm)
    ops: list[Solid3DOpIR] = [
        Solid3DOpIR(name="InputArm", op="union", shape="box", origin_mm=[0.0, -a / 2.0, 0.0], size_mm=[14.0 + a, a, b]),
        Solid3DOpIR(name="OutputArms", op="union", shape="box", origin_mm=[14.0, -(12.0 + a / 2.0), 0.0], size_mm=[a, 24.0 + a, b]),
    ]
    if d_sep > 0.05:
        ops.append(
            Solid3DOpIR(
                name="MatchSeptum",
                op="subtract",
                shape="box",
                origin_mm=[round(14.0 + a - d_sep, 4), -w_sep / 2.0, 0.0],
                size_mm=[round(d_sep, 4), w_sep, b],
            )
        )
    if p_iris > 0.05:
        ops.extend([
            Solid3DOpIR(
                name="IrisTop",
                op="subtract",
                shape="box",
                origin_mm=[round(x_iris, 4), round(a / 2.0 - p_iris, 4), 0.0],
                size_mm=[t_iris, round(p_iris, 4), b],
            ),
            Solid3DOpIR(
                name="IrisBot",
                op="subtract",
                shape="box",
                origin_mm=[round(x_iris, 4), -a / 2.0, 0.0],
                size_mm=[t_iris, round(p_iris, 4), b],
            ),
        ])
    y_out = round(12.0 + a / 2.0, 4)
    x_mid = round(14.0 + a / 2.0, 4)
    return Solid3DIR(
        name=name,
        material="vacuum",
        er=1.0,
        fillet_edges_mm=float(fillet_mm),
        ops=ops,
        ports=[
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
            {"name": "P2", "axis": "Y", "coord_mm": y_out, "center_mm": [x_mid, y_out, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
            {"name": "P3", "axis": "Y", "coord_mm": -y_out, "center_mm": [x_mid, -y_out, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
        ],
    )


def build_waveguide_iris_filter_ir(
    *,
    cav_lengths_mm: list[float],
    iris_widths_mm: list[float],
    iris_thickness_mm: float = 1.2,
    a_mm: float = 8.636,
    b_mm: float = 4.318,
    feed_l_mm: float = 6.0,
    fillet_mm: float = 0.25,
    name: str = "wg_iris_filter",
) -> Solid3DIR:
    """Build a watertight multi-cavity H-plane inductive-iris rectangular waveguide BPF Solid3DIR."""
    n_cav = len(cav_lengths_mm)
    if n_cav < 1 or len(iris_widths_mm) != n_cav + 1:
        raise ValueError("cav_lengths_mm must have N >= 1 entries and iris_widths_mm must have N+1 entries")
    a = float(a_mm)
    b = float(b_mm)
    t = float(iris_thickness_mm)
    feed = float(feed_l_mm)
    L_total = round(2.0 * feed + sum(float(v) for v in cav_lengths_mm) + (n_cav + 1) * t, 4)

    ops: list[Solid3DOpIR] = [
        Solid3DOpIR(name="MainWaveguide", op="union", shape="box", origin_mm=[0.0, -a / 2.0, 0.0], size_mm=[L_total, a, b]),
    ]
    x_cur = feed
    for k, w_ap in enumerate(iris_widths_mm):
        w_val = float(w_ap)
        if not (0.2 < w_val <= a + 1e-6):
            raise ValueError(f"iris_widths_mm[{k}]={w_val} must lie in (0.2, {a}] mm")
        p_wall = 0.5 * (a - w_val)
        if p_wall > 0.05:
            ops.extend([
                Solid3DOpIR(
                    name=f"Iris_{k}_Top",
                    op="subtract",
                    shape="box",
                    origin_mm=[round(x_cur, 4), round(a / 2.0 - p_wall, 4), 0.0],
                    size_mm=[t, round(p_wall, 4), b],
                ),
                Solid3DOpIR(
                    name=f"Iris_{k}_Bot",
                    op="subtract",
                    shape="box",
                    origin_mm=[round(x_cur, 4), -a / 2.0, 0.0],
                    size_mm=[t, round(p_wall, 4), b],
                ),
            ])
        if k < n_cav:
            x_cur += t + float(cav_lengths_mm[k])

    return Solid3DIR(
        name=name,
        material="vacuum",
        er=1.0,
        fillet_edges_mm=float(fillet_mm),
        ops=ops,
        ports=[
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
            {"name": "P2", "axis": "X", "coord_mm": L_total, "center_mm": [L_total, 0.0, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
        ],
    )
