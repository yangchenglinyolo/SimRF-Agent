"""Native AEDT parametric HFSS 2026.1 builder, solid-copper volume checker, and evidence publisher."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Callable

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from rf_agent.evidence_reliability import (
    ROOT,
    _parse_convergence,
    check_physical_validity,
    parse_touchstone,
)
from tools.hfss import hfss_common as hf

# Project-mandated ASCII work path for Chinese workspace (NEVER C drive).
WORK_V3 = Path(os.environ.get("RF_SOLVER_WORK_DIR_V3", r"D:\Users\admin\Desktop\com\srf\dv3"))
ARCHIVE_V3 = ROOT / "runs/rf_agent/devices_v3_20261201"

BOARD_HEIGHT_MM = 0.762
BOARD_COPPER_MM = 0.035
BOARD_ER = 3.66
BOARD_TAND = 0.0037
VIA_DIAMETER_MM = 0.6

APPEARANCE = {
    "SignalCopper": {"color": [255, 140, 0], "transparency": 0.1},
    "Ground": {"color": [255, 140, 0], "transparency": 0.5},
    "Substrate": {"color": [0, 128, 0], "transparency": 0.8},
    "PortSheet": {"color": [220, 38, 38], "transparency": 0.3},
    "ResistorSheet": {"color": [239, 68, 68], "transparency": 0.25},
    "AirBox": {"color": [200, 230, 255], "transparency": 0.95},
}


def fillet_path(points: list[tuple[float, float]], radius: float = 1.0) -> np.ndarray:
    """Tessellate smooth circular fillets on 90-deg microstrip corners (fixed vertex count)."""
    p = np.asarray(points, dtype=float)
    result = [p[0]]
    for start, turn, end in zip(p, p[1:], p[2:]):
        u, v = turn - start, end - turn
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        begin, center = turn - radius * u, turn - radius * u + radius * v
        angle = math.atan2(*(begin - center)[::-1])
        direction = math.copysign(math.pi / 2, u[0] * v[1] - u[1] * v[0])
        angles = np.linspace(angle, angle + direction, 9)
        result.extend(center + radius * np.c_[np.cos(angles), np.sin(angles)])
    result.append(p[-1])
    arr = np.asarray(result)
    # Keep deterministic index count by never dropping intermediate arc vertices.
    return arr


def trace_polygon(points: list[tuple[float, float]] | np.ndarray, width: float) -> list[list[float]]:
    """Offset a polyline centerline symmetrically by +/- width/2 into a closed polygon."""
    pts = np.asarray(points, dtype=float)
    direction = np.diff(pts, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    normals = np.c_[-direction[:, 1], direction[:, 0]]
    previous = np.vstack((normals[0], normals))
    following = np.vstack((normals, normals[-1]))
    miter = previous + following
    denom = np.sum(miter * previous, axis=1)
    offsets = miter * (width / (2.0 * denom))[:, None]
    poly = np.vstack((pts + offsets, (pts - offsets)[::-1]))
    return [[float(x), float(y)] for x, y in poly]


def validate_grid_params(params: dict[str, Any], *, grid_mm: float = 0.1) -> None:
    """Ensure every dimensional parameter (non _ohm/_ratio/_count/_ghz) lies on the 0.1 mm grid."""
    step = Decimal(str(grid_mm))
    for name, val in params.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite parameter {name}={val}")
            if name.endswith(("_ohm", "_ratio", "_count", "_ghz")):
                continue
            if Decimal(str(round(val, 6))) % step != 0:
                raise ValueError(f"Geometric parameter {name}={val} is off the {grid_mm} mm grid")


def _canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _verify_convergence_limit(path: Path, target_limit: float) -> dict[str, Any]:
    conv = _parse_convergence(path)
    ok = bool(
        conv["converged"]
        and conv["delta_s"] is not None
        and conv["target"] is not None
        and 0 <= conv["delta_s"] <= conv["target"] <= target_limit + 1e-9
        and conv["passes"] is not None
        and conv["consecutive"] is not None
        and conv["required_consecutive"] is not None
        and conv["passes"] >= conv["consecutive"] >= conv["required_consecutive"] >= 2
    )
    if not ok:
        raise RuntimeError(f"HFSS convergence gate (<= {target_limit}) failed: {conv}")
    conv["gate_passed"] = True
    return conv


def _set_style(obj: Any, style_key: str) -> None:
    st = APPEARANCE[style_key]
    obj.color = tuple(st["color"])
    obj.transparency = float(st["transparency"])


class _SymbolicBuilder:
    """Derive exact affine AEDT expressions in registered mm variables by +/-0.01 mm probing."""

    def __init__(
        self,
        params: dict[str, float],
        var_meta: dict[str, dict[str, str]],
        base_layout: dict[str, Any],
        pert_layouts: dict[str, dict[str, Any]],
    ) -> None:
        self.params = params
        self.var_meta = var_meta
        self.base = base_layout
        self.pert = pert_layouts
        self.geom_keys = [k for k, m in var_meta.items() if m["unit"] == "mm"]

    def expr_mm(self, getter: Callable[[dict[str, Any]], float]) -> str:
        v0 = float(getter(self.base))
        active: list[tuple[str, float, float]] = []
        for k in self.geom_keys:
            v1 = float(getter(self.pert[k]))
            slope = round((v1 - v0) / 0.01, 5)
            if abs(slope) >= 1e-5:
                active.append((self.var_meta[k]["var"], slope, float(self.params[k])))
        const = round(v0 - sum(s * pval for _, s, pval in active), 5)
        if abs(sum(s * pval for _, s, pval in active) + const - v0) > 5e-4:
            raise ValueError(f"Non-affine layout coordinate detected at v0={v0}")

        parts: list[str] = []
        for vname, slope, _ in active:
            if abs(slope - 1.0) < 1e-5:
                term = vname
            elif abs(slope + 1.0) < 1e-5:
                term = f"-{vname}"
            else:
                term = f"{slope:g}*{vname}"
            if parts and not term.startswith("-"):
                parts.append("+" + term)
            else:
                parts.append(term)
        if abs(const) >= 1e-5 or not parts:
            c_str = f"{const:g}mm"
            if parts and const > 0:
                parts.append("+" + c_str)
            else:
                parts.append(c_str)
        return "".join(parts)


def _analytical_copper_area(layout: dict[str, Any]) -> float:
    shapes = []
    for x0, y0, dx, dy in layout.get("rects", []):
        shapes.append(box(float(x0), float(y0), float(x0) + float(dx), float(y0) + float(dy)))
    for pts in layout.get("polygons", []):
        shapes.append(Polygon([(float(x), float(y)) for x, y in pts]))
    if not shapes:
        raise ValueError("Layout contains no copper geometry")
    unioned = unary_union(shapes)
    return float(unioned.area)


def _export_patch_farfield(app: Any, work: Path, center_ghz: float) -> dict[str, Any]:
    data = app.post.get_far_field_data(
        expressions=["RealizedGainTotal", "GainTotal"],
        setup_sweep_name="Setup1 : LastAdaptive",
        domain="InfiniteSphere1",
        sweeps={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{center_ghz}GHz"]},
    )
    if not data:
        data = app.post.get_far_field_data(
            expressions=["RealizedGainTotal", "GainTotal"],
            setup_sweep_name="Setup1 : LastAdaptive",
            domain="InfiniteSphere1",
            sweeps={"Theta": ["All"], "Phi": ["All"]},
        )
    if not data:
        raise RuntimeError("HFSS did not return far-field data from Setup1 : LastAdaptive")
    csv_path = work / f"far_field_{str(center_ghz).replace('.', 'p')}.csv"
    data.export_data_to_csv(str(csv_path))

    import csv as csv_mod

    broadside_rg: list[float] = []
    broadside_g: list[float] = []
    max_rg, max_g = -1e9, -1e9

    def _to_dbi(val: float) -> float:
        return 10.0 * math.log10(max(val, 1e-12))

    with csv_path.open("r", encoding="utf-8-sig") as fh:
        header = fh.readline()
        delim = ";" if ";" in header and "," not in header else ","
        fh.seek(0)
        reader = csv_mod.DictReader(fh, delimiter=delim)
        cols = reader.fieldnames or []
        theta_col = next((c for c in cols if "theta" in c.lower()), None)
        rg_col = next(
            (c for c in cols if "realizedgaintotal" in c.lower().replace(" ", "") and "imag" not in c.lower()),
            None,
        )
        gt_col = next(
            (
                c
                for c in cols
                if "gaintotal" in c.lower().replace(" ", "") and "realized" not in c.lower() and "imag" not in c.lower()
            ),
            None,
        )
        if not theta_col or not rg_col or not gt_col:
            raise RuntimeError(f"Unexpected far-field CSV columns: {cols}")
        is_db = "[db]" in rg_col.lower()
        for row in reader:
            th = float(row[theta_col])
            rg_v = float(row[rg_col])
            gt_v = float(row[gt_col])
            rg = rg_v if is_db else _to_dbi(rg_v)
            gt = gt_v if is_db else _to_dbi(gt_v)
            max_rg = max(max_rg, rg)
            max_g = max(max_g, gt)
            if abs(th) <= 1e-3:
                broadside_rg.append(rg)
                broadside_g.append(gt)

    if not broadside_rg:
        raise RuntimeError(f"No Theta=0 broadside rows found in {csv_path.name}")
    summary = {
        "frequency_ghz": center_ghz,
        "csv_path": csv_path.name,
        "broadside_realized_gain_dbi": float(sum(broadside_rg) / len(broadside_rg)),
        "broadside_gain_dbi": float(sum(broadside_g) / len(broadside_g)),
        "peak_realized_gain_dbi": float(max_rg),
        "peak_gain_dbi": float(max_g),
    }
    hf.write_json(work / "far_field_summary.json", summary)
    return summary


def build_and_solve_parametric(
    layout_fn: Callable[[dict[str, Any]], dict[str, Any]],
    params: dict[str, Any],
    var_meta: dict[str, dict[str, str]],
    meta: dict[str, Any],
    *,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    solve_farfield: bool = False,
    sweep_type: str = "Interpolating",
    archive_root: Path = ARCHIVE_V3,
    work_root: Path = WORK_V3,
    force_resolve: bool = False,
) -> Path:
    """Build native AEDT parametric HFSS 2026.1 model, verify variables/volume, solve, and archive."""
    for attempt in range(2):
        try:
            return _build_and_solve_parametric_once(
                layout_fn,
                params,
                var_meta,
                meta,
                max_delta_s=max_delta_s,
                max_passes=max_passes,
                solve_farfield=solve_farfield,
                sweep_type=sweep_type,
                archive_root=archive_root,
                work_root=work_root,
                force_resolve=force_resolve,
            )
        except (TypeError, AttributeError, RuntimeError, KeyError) as exc:
            # Guard against transient AEDT gRPC COM Variables-tree race, FieldsReporter reload race, or Desktop disconnect.
            msg = str(exc)
            if attempt == 0 and any(tok in msg for tok in ("not iterable", "recreate_application", "odesktop", "gRPC", "NoneType", "FieldsReporter", "Touchstone export failed")):
                time.sleep(3.0)
                continue
            raise
    raise AssertionError("unreachable")


def _build_and_solve_parametric_once(
    layout_fn: Callable[[dict[str, Any]], dict[str, Any]],
    params: dict[str, Any],
    var_meta: dict[str, dict[str, str]],
    meta: dict[str, Any],
    *,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    solve_farfield: bool = False,
    sweep_type: str = "Interpolating",
    archive_root: Path = ARCHIVE_V3,
    work_root: Path = WORK_V3,
    force_resolve: bool = False,
) -> Path:
    """Single-attempt native AEDT parametric build, solve, and archive."""
    validate_grid_params(params)
    case_id = str(meta["case_id"])
    base_layout = layout_fn(params)
    pert_layouts = {
        k: layout_fn({**params, k: float(params[k]) + 0.01})
        for k, info in var_meta.items()
        if info["unit"] == "mm"
    }
    sym = _SymbolicBuilder(params, var_meta, base_layout, pert_layouts)

    n_ports = len(base_layout["ports"])
    ts_name = f"native.s{n_ports}p"
    work = (work_root / case_id).resolve()
    final = (archive_root / case_id).resolve()

    spec_payload = {
        "case_id": case_id,
        "meta": meta,
        "params": params,
        "layout": base_layout,
        "max_delta_s": float(max_delta_s),
        "sweep_type": sweep_type,
        "solve_farfield": bool(solve_farfield),
    }
    spec_hash = _canonical_hash(spec_payload)

    ev_file = final / "evidence.json"
    if ev_file.exists() and not force_resolve:
        ev = json.loads(ev_file.read_text(encoding="utf-8-sig"))
        if (
            ev.get("status") == "SOLVED"
            and ev.get("spec_sha256") == spec_hash
            and (final / f"{case_id}.aedt").is_file()
            and (final / ts_name).is_file()
            and (final / "design_variables.json").is_file()
        ):
            return final

    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError(f"HFSS work path must be short ASCII (<90 chars): {work}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    ir = {
        "design_id": case_id,
        "revision": 3,
        "topology": str(meta["topology"]),
        "units": "mm",
        "parameters": dict(params),
    }
    hf.write_json(work / "spec.json", spec_payload)
    hf.write_json(work / "geometry_ir.json", ir)

    from ansys.aedt.core import __version__ as pyaedt_version

    center_ghz = float(meta["center_ghz"])
    board_height_mm = float(meta.get("board_height_mm", BOARD_HEIGHT_MM))
    start_ghz = float(meta["start_ghz"])
    stop_ghz = float(meta["stop_ghz"])
    points = int(meta["points"])

    var_rows: list[dict[str, Any]] = [
        {
            "name": "z_SUB_h_Dielectric",
            "scope": "design",
            "expression": f"{board_height_mm}mm",
            "value": board_height_mm,
            "unit": "mm",
            "desc": "RO4350B 介质基板厚度",
            "category": "fixed_stackup",
            "controls": "Substrate / Via 高度 / Port Z积分线",
        },
        {
            "name": "z_CU_h_Copper",
            "scope": "design",
            "expression": f"{BOARD_COPPER_MM}mm",
            "value": BOARD_COPPER_MM,
            "unit": "mm",
            "desc": "实体铜厚 (35 um)",
            "category": "fixed_stackup",
            "controls": "SignalCopper / Ground / Port 上下沿",
        },
        {
            "name": "g_PORT_Z_Reference",
            "scope": "design",
            "expression": "50ohm",
            "value": 50.0,
            "unit": "ohm",
            "desc": "端口归一化参考阻抗",
            "category": "fixed_port",
            "controls": "Ports P1..Pn 归一化阻抗",
        },
        {
            "name": "g_SIM_f_Adaptive",
            "scope": "design",
            "expression": f"{center_ghz:g}GHz",
            "value": center_ghz,
            "unit": "GHz",
            "desc": "HFSS 自适应求解中心频率",
            "category": "fixed_setup",
            "controls": "Setup1 自适应频率记录",
        },
    ]
    for pkey, info in var_meta.items():
        val = float(params[pkey])
        unit = info["unit"]
        var_rows.append(
            {
                "name": info["var"],
                "scope": "design",
                "expression": f"{val:g}{unit}",
                "value": val,
                "unit": unit,
                "param_key": pkey,
                "desc": info["desc"],
                "category": info.get("role", "independent"),
                "controls": info["controls"],
            }
        )

    expected_area_mm2 = _analytical_copper_area(base_layout)
    expected_vol_mm3 = expected_area_mm2 * BOARD_COPPER_MM

    app = hf.launch_hfss(str(meta.get("design_name", case_id)))
    time.sleep(1.5)
    ff_summary: dict[str, Any] | None = None
    try:
        # 1. Register every design variable inside AEDT
        for row in var_rows:
            app[row["name"]] = row["expression"]

        hf.ensure_substrate(app)
        m = app.modeler

        # 2. Parametric Substrate and Ground
        xmin_e = sym.expr_mm(lambda d: d["board_mm"][0])
        ymin_e = sym.expr_mm(lambda d: d["board_mm"][1])
        bdx_e = sym.expr_mm(lambda d: d["board_mm"][2] - d["board_mm"][0])
        bdy_e = sym.expr_mm(lambda d: d["board_mm"][3] - d["board_mm"][1])
        sub = m.create_box([xmin_e, ymin_e, "-z_SUB_h_Dielectric"], [bdx_e, bdy_e, "z_SUB_h_Dielectric"], name="Substrate", material="RO4350B")
        ground = m.create_box(
            [xmin_e, ymin_e, "-z_SUB_h_Dielectric-z_CU_h_Copper"],
            [bdx_e, bdy_e, "z_CU_h_Copper"],
            name="Ground",
            material="copper",
        )
        if not sub or not ground:
            raise RuntimeError(f"Failed to create Substrate/Ground for {case_id}")
        sub = m[sub.name]
        ground = m[ground.name]
        ground.solve_inside = False
        _set_style(sub, "Substrate")
        _set_style(ground, "Ground")

        # 3. Parametric 35 um Solid Copper Signal Network
        part_names: list[str] = []
        for idx, _rect in enumerate(base_layout.get("rects", [])):
            rx_e = sym.expr_mm(lambda d, i=idx: d["rects"][i][0])
            ry_e = sym.expr_mm(lambda d, i=idx: d["rects"][i][1])
            rdx_e = sym.expr_mm(lambda d, i=idx: d["rects"][i][2])
            rdy_e = sym.expr_mm(lambda d, i=idx: d["rects"][i][3])
            pname = "SignalCopper" if not part_names else f"TraceR_{idx:03d}"
            b = m.create_box([rx_e, ry_e, "0mm"], [rdx_e, rdy_e, "z_CU_h_Copper"], name=pname, material="copper")
            if not b:
                raise RuntimeError(f"Failed to create copper box {pname} for {case_id}")
            b = m[b.name]
            b.solve_inside = False
            part_names.append(b.name)

        for idx, poly in enumerate(base_layout.get("polygons", [])):
            pts_e = [
                [
                    sym.expr_mm(lambda d, i=idx, v=v_i: d["polygons"][i][v][0]),
                    sym.expr_mm(lambda d, i=idx, v=v_i: d["polygons"][i][v][1]),
                    "0mm",
                ]
                for v_i in range(len(poly))
            ]
            pname = "SignalCopper" if not part_names else f"TraceP_{idx:03d}"
            pl = m.create_polyline(pts_e, close_surface=True, cover_surface=True, name=pname, material="copper")
            if not m.sweep_along_vector(pl.name, ["0mm", "0mm", "z_CU_h_Copper"]):
                raise RuntimeError(f"Failed to extrude copper polygon {pname}")
            m[pl.name].material_name = "copper"
            m[pl.name].solve_inside = False
            part_names.append(pl.name)

        if not part_names:
            raise ValueError("Parametric layout produced zero copper parts")
        if len(part_names) > 1 and not m.unite(part_names):
            raise RuntimeError("Failed to unite SignalCopper parts")
        sig = m["SignalCopper"]
        sig.material_name = "copper"
        sig.solve_inside = False
        _set_style(sig, "SignalCopper")

        # 4. Parametric Cylindrical Plated Copper Vias (subtract from Substrate, unite into Ground)
        via_records: list[dict[str, Any]] = []
        via_names: list[str] = []
        for idx, via in enumerate(base_layout.get("vias", [])):
            vx_e = sym.expr_mm(lambda d, i=idx: d["vias"][i]["x"])
            vy_e = sym.expr_mm(lambda d, i=idx: d["vias"][i]["y"])
            vr = float(via.get("radius", VIA_DIAMETER_MM / 2.0))
            vname = str(via.get("name", f"Via_{idx:03d}"))
            vcyl = m.create_cylinder(
                "Z",
                [vx_e, vy_e, "-z_SUB_h_Dielectric"],
                f"{vr:g}mm",
                "z_SUB_h_Dielectric",
                name=vname,
                material="copper",
            )
            if not vcyl:
                raise RuntimeError(f"Failed to create cylinder via {vname} for {case_id}")
            vcyl = m[vcyl.name]
            vcyl.solve_inside = False
            via_names.append(vcyl.name)
            via_records.append({"name": vname, "x_mm": float(via["x"]), "y_mm": float(via["y"]), "diameter_mm": 2.0 * vr})

        if via_names:
            if not m.subtract("Substrate", via_names, keep_originals=True):
                raise RuntimeError("Failed to subtract vias from Substrate")
            if not m.unite(["Ground", *via_names]):
                raise RuntimeError("Failed to unite vias into Ground")
            m["Ground"].material_name = "copper"
            m["Ground"].solve_inside = False
            _set_style(m["Ground"], "Ground")

        # 5. Parametric 0805 SMD Lumped RLC Sheets (1.0 mm pad gap + 0.1 mm face contact per pad)
        rlc_records: list[dict[str, Any]] = []
        for idx, res in enumerate(base_layout.get("resistors", [])):
            rname = str(res["name"])
            pkey = str(res["param_key"])
            r_var = var_meta[pkey]["var"]
            r_val = float(params[pkey])
            axis = str(res.get("axis", "Y")).upper()
            rx0_e = sym.expr_mm(lambda d, i=idx: d["resistors"][i]["x0"])
            ry0_e = sym.expr_mm(lambda d, i=idx: d["resistors"][i]["y0"])
            rdx_e = sym.expr_mm(lambda d, i=idx: d["resistors"][i]["x1"] - d["resistors"][i]["x0"])
            rdy_e = sym.expr_mm(lambda d, i=idx: d["resistors"][i]["y1"] - d["resistors"][i]["y0"])
            sheet = m.create_rectangle("XY", [rx0_e, ry0_e, "z_CU_h_Copper"], [rdx_e, rdy_e], name=f"{rname}_sheet")
            _set_style(sheet, "ResistorSheet")

            x0, y0, x1, y1 = (float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"]))
            if axis == "Y":
                xm = 0.5 * (x0 + x1)
                start_dir = [[xm, y0, BOARD_COPPER_MM], [xm, y1, BOARD_COPPER_MM]]
            elif axis == "X":
                ym = 0.5 * (y0 + y1)
                start_dir = [[x0, ym, BOARD_COPPER_MM], [x1, ym, BOARD_COPPER_MM]]
            else:
                raise ValueError(f"Unsupported resistor axis: {axis}")
            bnd = app.assign_lumped_rlc_to_sheet(
                sheet.name,
                start_direction=start_dir,
                rlc_type="Serial",
                resistance=r_val,
                name=rname,
            )
            if not bnd:
                raise RuntimeError(f"Failed to assign Lumped RLC {rname}")
            bnd.props["Resistance"] = r_var
            if not bnd.update():
                raise RuntimeError(f"Failed to bind symbolic resistance {r_var} on {rname}")
            rlc_records.append(
                {
                    "name": rname,
                    "package": res.get("package", "0805"),
                    "resistance_var": r_var,
                    "resistance_ohm": r_val,
                    "bounds_mm": [x0, y0, x1, y1],
                    "current_line_mm": start_dir,
                }
            )

        # 6. Parametric Flush Board-Edge Ports
        port_records: dict[str, Any] = {}
        xmin, ymin, xmax, ymax = (float(v) for v in base_layout["board_mm"])
        for idx, port in enumerate(base_layout["ports"]):
            pname = str(port["name"])
            axis = str(port.get("axis", "X")).upper()
            px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
            px_e = sym.expr_mm(lambda d, i=idx: d["ports"][i]["x"])
            py_e = sym.expr_mm(lambda d, i=idx: d["ports"][i]["y"])
            pw_e = sym.expr_mm(lambda d, i=idx: d["ports"][i]["width"])

            if axis == "X":
                if not (math.isclose(px, xmin, abs_tol=1e-4) or math.isclose(px, xmax, abs_tol=1e-4)):
                    raise ValueError(f"Port {pname} x={px} not flush with board edges [{xmin}, {xmax}]")
                sheet = m.create_rectangle(
                    "YZ",
                    [px_e, f"({py_e})-({pw_e})/2", "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                    [pw_e, "z_SUB_h_Dielectric+2*z_CU_h_Copper"],
                    name=f"{pname}_sheet",
                )
                expected_bb = [px, py - pw / 2.0, -board_height_mm - BOARD_COPPER_MM, px, py + pw / 2.0, BOARD_COPPER_MM]
            elif axis == "Y":
                if not (math.isclose(py, ymin, abs_tol=1e-4) or math.isclose(py, ymax, abs_tol=1e-4)):
                    raise ValueError(f"Port {pname} y={py} not flush with board edges [{ymin}, {ymax}]")
                pts_e = [
                    [f"({px_e})-({pw_e})/2", py_e, "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                    [f"({px_e})+({pw_e})/2", py_e, "-z_SUB_h_Dielectric-z_CU_h_Copper"],
                    [f"({px_e})+({pw_e})/2", py_e, "z_CU_h_Copper"],
                    [f"({px_e})-({pw_e})/2", py_e, "z_CU_h_Copper"],
                ]
                sheet = m.create_polyline(pts_e, close_surface=True, cover_surface=True, name=f"{pname}_sheet")
                expected_bb = [px - pw / 2.0, py, -board_height_mm - BOARD_COPPER_MM, px + pw / 2.0, py, BOARD_COPPER_MM]
            else:
                raise ValueError(f"Unsupported port axis: {axis}")
            _set_style(sheet, "PortSheet")

            actual_bb = [float(v) for v in sheet.bounding_box]
            if any(abs(a - b) > 1e-3 for a, b in zip(actual_bb, expected_bb)):
                raise ValueError(f"Port {pname} bounding box {actual_bb} != expected {expected_bb}")

            int_line = [[px, py, -board_height_mm], [px, py, 0.0]]
            bnd = app.lumped_port(
                sheet.name,
                integration_line=int_line,
                impedance=50,
                name=pname,
                renormalize=True,
            )
            if not bnd or bnd.name != pname:
                raise RuntimeError(f"Failed to assign Lumped Port {pname}")
            port_records[pname] = {
                "axis": axis,
                "role": port.get("role", "signal"),
                "x_mm": px,
                "y_mm": py,
                "width_mm": pw,
                "sheet_bounds_mm": actual_bb,
                "integration_line_mm": int_line,
                "impedance_ohm": 50.0,
            }

        # 7. Vacuum AirBox with Radiation Boundary (subtracts Substrate, Ground, SignalCopper)
        margin_xy = float(meta.get("airbox_margin_xy_mm", 35.0))
        margin_z = float(meta.get("airbox_margin_z_mm", 35.0))
        outer = (
            xmin - margin_xy,
            ymin - margin_xy,
            -margin_z,
            xmax + margin_xy,
            ymax + margin_xy,
            margin_z,
        )
        air = hf.create_airbox(app, outer, None)
        _set_style(air, "AirBox")

        # 8. Configure Setup + Sweep + Farfield
        setup, _ = hf.configure_setup(
            app,
            center_ghz=center_ghz,
            start_ghz=start_ghz,
            stop_ghz=stop_ghz,
            points=points,
            max_passes=max_passes,
            sweep_type=sweep_type,
        )
        if abs(max_delta_s - 0.02) > 1e-9:
            setup.props["MaxDeltaS"] = float(max_delta_s)
            setup.props["MaximumPasses"] = max_passes
            setup.props["MinimumConvergedPasses"] = 2
            setup.update()

        if solve_farfield:
            app.insert_infinite_sphere(
                definition="Theta-Phi",
                phi_start=0,
                phi_stop=360,
                phi_step=5,
                theta_start=0,
                theta_stop=180,
                theta_step=5,
                name="InfiniteSphere1",
            )

        # 9. Mandatory Live Checks: Variables, Volume == Area * t, validate_simple
        evaluated_vars: dict[str, float] = {}
        for row in var_rows:
            if row["unit"] == "mm":
                ev_val = float(app.get_evaluated_value(row["name"], "mm"))
                if abs(ev_val - float(row["value"])) > 1e-4:
                    raise RuntimeError(f"AEDT evaluated {row['name']}={ev_val} != {row['value']}")
                evaluated_vars[row["name"]] = ev_val

        actual_vol = float(m["SignalCopper"].volume)
        vol_rel_err = abs(actual_vol - expected_vol_mm3) / max(expected_vol_mm3, 1e-9)
        if vol_rel_err > 0.01:
            raise RuntimeError(
                f"SignalCopper volume mismatch: actual={actual_vol:.6f} mm3 vs expected={expected_vol_mm3:.6f} mm3 (err={vol_rel_err:.4%})"
            )

        if not bool(app.validate_simple()):
            raise RuntimeError(f"AEDT validate_simple failed for {case_id}")

        preflight = {
            "aedt_validation": True,
            "parametric_modeling": True,
            "variables_verified_mm": evaluated_vars,
            "copper_volume_check": {
                "analytical_area_mm2": round(expected_area_mm2, 6),
                "expected_volume_mm3": round(expected_vol_mm3, 6),
                "aedt_solid_volume_mm3": round(actual_vol, 6),
                "relative_error": round(vol_rel_err, 6),
                "passed": True,
            },
            "port_convention": (
                f"flush_board_edge_Z_{-board_height_mm - BOARD_COPPER_MM:.6g}"
                f"_to_+{BOARD_COPPER_MM:.6g}_intline_{-board_height_mm:.6g}_to_0"
            ),
            "substrate": {"name": "RO4350B", "er": BOARD_ER, "tand": BOARD_TAND, "height_mm": board_height_mm},
            "copper_thickness_mm": BOARD_COPPER_MM,
            "board_mm": list(base_layout["board_mm"]),
            "ports": port_records,
            "resistors": rlc_records,
            "vias": via_records,
            "airbox_extents_mm": list(outer),
            "adaptive": {"frequency_ghz": center_ghz, "max_delta_s": max_delta_s, "max_passes": max_passes},
            "sweep": {"start_ghz": start_ghz, "stop_ghz": stop_ghz, "points": points, "type": sweep_type},
            "farfield_enabled": bool(solve_farfield),
        }
        hf.write_json(work / "preflight.json", preflight)

        design_payload = {
            "case_id": case_id,
            "family_id": str(meta["family_id"]),
            "topology": str(meta["topology"]),
            "units": "mm",
            "variables": var_rows,
            "appearance": APPEARANCE,
            "geometry_ir": ir,
        }
        summary = hf.solve_and_export(
            app,
            work,
            ts_name,
            design_payload,
            case_id,
            hpc_cores=4,
            hpc_tasks=1,
        )
        if not all(summary.get(k) for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError(f"HFSS solve incomplete for {case_id}: {summary}")
        if solve_farfield:
            ff_summary = _export_patch_farfield(app, work, center_ghz)
            app.save_project(str(work / f"{case_id}.aedt"))
    finally:
        try:
            app.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass

    conv = _verify_convergence_limit(work / "convergence.prop", max_delta_s)
    ts = parse_touchstone(work / ts_name, n_ports=n_ports)
    expected_ports = [f"P{i}" for i in range(1, n_ports + 1)]
    if ts["port_names"] != expected_ports:
        raise ValueError(f"Touchstone port map {ts['port_names']} != {expected_ports}")
    phys = check_physical_validity(ts, reciprocal=(n_ports >= 2))
    if not phys["valid"]:
        raise RuntimeError(f"Physical validity failed for {case_id}: {phys}")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    extra = ["preflight.json", "spec.json", "geometry_ir.json"]
    if solve_farfield:
        extra.extend([ff_summary["csv_path"], "far_field_summary.json"])
    hf.publish_artifacts(work, final, case_id, ts_name, extra)

    ev = {
        "status": "SOLVED",
        "case_id": case_id,
        "family_id": str(meta["family_id"]),
        "spec_sha256": spec_hash,
        "geometry_ir": ir,
        "design_variables": design_payload,
        "model_path": str(final / f"{case_id}.aedt"),
        "model_sha256": hf.sha256_file(final / f"{case_id}.aedt"),
        "touchstone_path": str(final / ts_name),
        "touchstone_sha256": hf.sha256_file(final / ts_name),
        "preflight": preflight,
        "convergence": conv,
        "physical_validity": phys,
        "far_field": ff_summary,
        "solver": "HFSS 2026.1 DrivenModal",
        "pyaedt_version": pyaedt_version,
        "python_version": sys.version,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(ev_file, ev)
    return final
