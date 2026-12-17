"""Native AEDT parametric HFSS 2026.1 builder for v4 Advanced Portfolio.

Supports:
- Multiple RF/mmWave/Paper substrates (RO4350B, RT/duroid 5880, RO4003, RT/duroid 6010LM,
  Teflon, PLA, F4BME300) with explicit permittivity, loss tangent, height, copper thickness.
- Planar multi-port + SIW via + 0805 RLC layouts with affine AEDT design-variable binding
  and shapely-vs-HFSS solid-copper volume verification (<= 1%).
- Custom 3D multilayer / coax-fed / stacked-patch / superstrate builders with native AEDT
  design variables and solve_inside=False verification.
- Non-model local mesh refinement boxes (mesh_boxes) for narrow gaps & stepped widths.
- Single or multi-frequency adaptive setup + Interpolating/Discrete S-parameter sweeps +
  broadband CP / linear far-field export (RealizedGainTotal, RHCP, LHCP, AxialRatio, SLL, eff).
"""

from __future__ import annotations

import csv as csv_mod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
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

# Project-mandated ASCII work path off C drive (NEVER C drive, NEVER non-ASCII in AEDT solve).
WORK_V4 = Path(os.environ.get("RF_SOLVER_WORK_DIR_V4", r"D:\Users\admin\Desktop\com\srf\dv4"))
ARCHIVE_V4 = ROOT / "runs/rf_agent/devices_v4_20261202"

APPEARANCE = {
    "SignalCopper": {"color": [255, 140, 0], "transparency": 0.1},
    "Ground": {"color": [255, 140, 0], "transparency": 0.5},
    "Substrate": {"color": [0, 128, 0], "transparency": 0.8},
    "PortSheet": {"color": [220, 38, 38], "transparency": 0.3},
    "ResistorSheet": {"color": [239, 68, 68], "transparency": 0.25},
    "AirBox": {"color": [200, 230, 255], "transparency": 0.95},
}


@dataclass(frozen=True)
class SubstrateSpec:
    name: str
    er: float
    tand: float
    height_mm: float
    copper_thickness_mm: float = 0.035
    via_diameter_mm: float = 0.6


SUBSTRATE_PRESETS: dict[str, SubstrateSpec] = {
    "RO4350B_0762": SubstrateSpec("RO4350B", 3.66, 0.0037, 0.762, 0.035, 0.6),
    "RO4350B_1524": SubstrateSpec("RO4350B", 3.66, 0.0037, 1.524, 0.035, 0.6),
    "RT5880_0254": SubstrateSpec("RT_duroid_5880", 2.20, 0.0009, 0.254, 0.018, 0.4),
    "RO4003_081": SubstrateSpec("RO4003", 3.38, 0.0027, 0.81, 0.035, 0.5),
    "RT6010_127": SubstrateSpec("RT_duroid_6010", 10.8, 0.0023, 1.27, 0.017, 0.4),
    "TEFLON_150": SubstrateSpec("P06_Teflon_Paper", 2.50, 0.002, 1.50, 0.035, 0.6),
    "PLA_200": SubstrateSpec("PLA_3DPrint", 2.55, 0.008, 2.00, 0.050, 1.0),
    "F4BME300_400": SubstrateSpec("F4BME300", 3.00, 0.0018, 4.00, 0.035, 0.8),
    "RO4003C_ALAZEMI": SubstrateSpec("RO4003C_Alazemi", 3.54, 0.003, 1.524, 0.035, 1.5),
    "WR34_VACUUM": SubstrateSpec("WR34_Vacuum", 1.0, 0.0, 4.318, 0.035, 1.0),
}


def fillet_path(points: list[tuple[float, float]], radius: float = 1.0, n_arc: int = 9) -> np.ndarray:
    """Tessellate smooth circular fillets on 90-deg microstrip corners (fixed vertex count)."""
    p = np.asarray(points, dtype=float)
    result = [p[0]]
    for start, turn, end in zip(p, p[1:], p[2:]):
        u, v = turn - start, end - turn
        u_norm, v_norm = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if u_norm < 1e-9 or v_norm < 1e-9:
            result.append(turn)
            continue
        u, v = u / u_norm, v / v_norm
        cross = float(u[0] * v[1] - u[1] * v[0])
        if abs(cross) < 1e-6:
            result.append(turn)
            continue
        begin, center = turn - radius * u, turn - radius * u + radius * v
        angle = math.atan2(*(begin - center)[::-1])
        direction = math.copysign(math.pi / 2, cross)
        angles = np.linspace(angle, angle + direction, n_arc)
        result.extend(center + radius * np.c_[np.cos(angles), np.sin(angles)])
    result.append(p[-1])
    return np.asarray(result)


def trace_polygon(points: list[tuple[float, float]] | np.ndarray, width: float) -> list[list[float]]:
    """Offset a polyline centerline symmetrically by +/- width/2 into a closed polygon."""
    pts = np.asarray(points, dtype=float)
    direction = np.diff(pts, axis=0)
    norms = np.linalg.norm(direction, axis=1)[:, None]
    direction = direction / np.maximum(norms, 1e-12)
    normals = np.c_[-direction[:, 1], direction[:, 0]]
    previous = np.vstack((normals[0], normals))
    following = np.vstack((normals, normals[-1]))
    miter = previous + following
    denom = np.sum(miter * previous, axis=1)
    offsets = miter * (width / (2.0 * np.maximum(denom, 1e-6)))[:, None]
    poly = np.vstack((pts + offsets, (pts - offsets)[::-1]))
    return [[float(x), float(y)] for x, y in poly]


def validate_grid_params(params: dict[str, Any], *, grid_mm: float | None = 0.1) -> None:
    """Validate finiteness and optional geometric grid (0.1 mm sub-6, 0.05 mm mmWave, None exact paper)."""
    step = Decimal(str(grid_mm)) if grid_mm is not None else None
    for name, val in params.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite parameter {name}={val}")
            if step is None:
                continue
            if name.endswith(("_ohm", "_ratio", "_count", "_ghz", "_deg", "_er", "_tand")):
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


def ensure_material_v4(app: Any, name: str, er: float, tand: float) -> None:
    materials = app.materials
    mat = materials[name] if materials.exists_material(name) else materials.add_material(name)
    mat.permittivity = float(er)
    mat.dielectric_loss_tangent = float(tand)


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


def _to_db_power(val: float, is_db: bool) -> float:
    return float(val) if is_db else 10.0 * math.log10(max(float(val), 1e-12))


def _ar_db_from_cp_gains(gr_db: float, gl_db: float) -> float | None:
    diff = abs(gr_db - gl_db)
    if diff < 1e-4:
        return None
    q = 10.0 ** (-diff / 20.0)
    if q >= 0.999999:
        return None
    return float(20.0 * math.log10((1.0 + q) / (1.0 - q)))


def _export_farfield_v4(
    app: Any,
    work: Path,
    center_ghz: float,
    *,
    solve_cp: bool = False,
    rad_sweep_name: str | None = None,
) -> dict[str, Any]:
    """Export far-field radiation pattern at LastAdaptive and optional multi-freq Discrete SweepRad."""
    exprs = ["RealizedGainTotal", "GainTotal"]
    if solve_cp:
        exprs.extend(["RealizedGainRHCP", "RealizedGainLHCP"])

    data = app.post.get_far_field_data(
        expressions=exprs,
        setup_sweep_name="Setup1 : LastAdaptive",
        domain="InfiniteSphere1",
        sweeps={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{center_ghz}GHz"]},
    )
    if not data:
        data = app.post.get_far_field_data(
            expressions=exprs,
            setup_sweep_name="Setup1 : LastAdaptive",
            domain="InfiniteSphere1",
            sweeps={"Theta": ["All"], "Phi": ["All"]},
        )
    if not data:
        raise RuntimeError("HFSS did not return far-field data from Setup1 : LastAdaptive")
    csv_path = work / f"far_field_{str(center_ghz).replace('.', 'p')}.csv"
    data.export_data_to_csv(str(csv_path))

    broadside_rg: list[float] = []
    broadside_g: list[float] = []
    broadside_rhcp: list[float] = []
    broadside_lhcp: list[float] = []
    rows_all: list[dict[str, float]] = []

    with csv_path.open("r", encoding="utf-8-sig") as fh:
        header = fh.readline()
        delim = ";" if ";" in header and "," not in header else ","
        fh.seek(0)
        reader = csv_mod.DictReader(fh, delimiter=delim)
        cols = reader.fieldnames or []
        theta_col = next((c for c in cols if "theta" in c.lower()), None)
        phi_col = next((c for c in cols if "phi" in c.lower()), None)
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
        rh_col = next(
            (c for c in cols if "realizedgainrhcp" in c.lower().replace(" ", "") and "imag" not in c.lower()),
            None,
        )
        lh_col = next(
            (c for c in cols if "realizedgainlhcp" in c.lower().replace(" ", "") and "imag" not in c.lower()),
            None,
        )
        if not theta_col or not phi_col or not rg_col or not gt_col:
            raise RuntimeError(f"Unexpected far-field CSV columns: {cols}")

        rg_db_flag = "[db" in rg_col.lower()
        gt_db_flag = "[db" in gt_col.lower()
        rh_db_flag = bool(rh_col and "[db" in rh_col.lower())
        lh_db_flag = bool(lh_col and "[db" in lh_col.lower())

        for row in reader:
            th = float(row[theta_col])
            ph = float(row[phi_col])
            rg_lin = float(row[rg_col]) if not rg_db_flag else 10.0 ** (float(row[rg_col]) / 10.0)
            gt_lin = float(row[gt_col]) if not gt_db_flag else 10.0 ** (float(row[gt_col]) / 10.0)
            rg = _to_db_power(float(row[rg_col]), rg_db_flag)
            gt = _to_db_power(float(row[gt_col]), gt_db_flag)
            rec = {"theta_deg": th, "phi_deg": ph, "rg_db": rg, "gt_db": gt, "gt_lin": gt_lin, "rg_lin": rg_lin}
            if rh_col and lh_col:
                rh = _to_db_power(float(row[rh_col]), rh_db_flag)
                lh = _to_db_power(float(row[lh_col]), lh_db_flag)
                rec["rhcp_db"] = rh
                rec["lhcp_db"] = lh
                if abs(th) <= 1e-3:
                    broadside_rhcp.append(rh)
                    broadside_lhcp.append(lh)
            rows_all.append(rec)
            if abs(th) <= 1e-3:
                broadside_rg.append(rg)
                broadside_g.append(gt)

    if not broadside_rg:
        raise RuntimeError(f"No Theta=0 broadside rows found in {csv_path.name}")

    # Numerical integration over full sphere for radiation efficiency eta_rad = (1/4pi) int G_tot sin(th) dth dph
    thetas = sorted({round(r["theta_deg"], 6) for r in rows_all})
    phis = sorted({round(r["phi_deg"], 6) for r in rows_all})
    rad_eff = None
    if len(thetas) >= 5 and len(phis) >= 4:
        # Exclude phi=360 duplicate if present
        phis_u = [p for p in phis if p < 360.0 - 1e-6]
        grid = {(round(r["theta_deg"], 6), round(r["phi_deg"], 6)): r["gt_lin"] for r in rows_all}
        th_rad = np.radians(thetas)
        ph_rad = np.radians(phis_u)
        g_mat = np.zeros((len(thetas), len(phis_u)), dtype=float)
        for it, tv in enumerate(thetas):
            for ip, pv in enumerate(phis_u):
                g_mat[it, ip] = grid.get((tv, pv), 0.0)
        # Trapezoidal integration over theta, uniform weight 2*pi/N over phi
        dphi = 2.0 * math.pi / len(phis_u)
        int_theta = np.trapezoid(g_mat * np.sin(th_rad)[:, None], th_rad, axis=0)
        rad_eff = float(np.sum(int_theta) * dphi / (4.0 * math.pi))

    # Front-to-back ratio and Side-Lobe Level along Phi=0/90 cuts
    peak_rg = max(r["rg_db"] for r in rows_all)
    peak_gt = max(r["gt_db"] for r in rows_all)
    back_rows = [r["rg_db"] for r in rows_all if abs(r["theta_deg"] - 180.0) <= 1e-3]
    ftb_db = float(sum(broadside_rg) / len(broadside_rg) - (sum(back_rows) / len(back_rows))) if back_rows else None

    sll_candidates: list[float] = []
    for phi_cut in (0.0, 90.0):
        cut = sorted(
            [r for r in rows_all if abs(r["phi_deg"] - phi_cut) <= 1e-3 and 0.0 <= r["theta_deg"] <= 90.0],
            key=lambda x: x["theta_deg"],
        )
        if len(cut) >= 5:
            vals = [c["rg_db"] for c in cut]
            ths = [c["theta_deg"] for c in cut]
            main_pk = max(vals[: min(len(vals), 4)])
            # First null must occur outside main beam core (theta >= 15 deg and >= 3 dB below main beam).
            null_i = None
            for idx in range(1, len(vals) - 1):
                if ths[idx] >= 15.0 and vals[idx] <= main_pk - 3.0 and vals[idx] < vals[idx - 1] and vals[idx] <= vals[idx + 1]:
                    null_i = idx
                    break
            if null_i is not None and null_i < len(vals) - 1:
                sll_candidates.append(max(vals[null_i + 1 :]) - main_pk)
            else:
                sll_candidates.append(vals[-1] - main_pk)
    sll_db = float(max(sll_candidates)) if sll_candidates else None

    summary: dict[str, Any] = {
        "frequency_ghz": center_ghz,
        "csv_path": csv_path.name,
        "broadside_realized_gain_dbi": float(sum(broadside_rg) / len(broadside_rg)),
        "broadside_gain_dbi": float(sum(broadside_g) / len(broadside_g)),
        "peak_realized_gain_dbi": float(peak_rg),
        "peak_gain_dbi": float(peak_gt),
        "radiation_efficiency": round(rad_eff, 4) if rad_eff is not None else None,
        "front_to_back_db": round(ftb_db, 3) if ftb_db is not None else None,
        "side_lobe_level_db": round(sll_db, 3) if sll_db is not None else None,
    }
    if broadside_rhcp and broadside_lhcp:
        rh0 = float(sum(broadside_rhcp) / len(broadside_rhcp))
        lh0 = float(sum(broadside_lhcp) / len(broadside_lhcp))
        summary["broadside_rhcp_dbic"] = round(rh0, 4)
        summary["broadside_lhcp_dbic"] = round(lh0, 4)
        summary["broadside_ar_db"] = _ar_db_from_cp_gains(rh0, lh0)
        summary["dominant_pol"] = "RHCP" if rh0 >= lh0 else "LHCP"

    # Optional multi-frequency CP broadside sweep export from Setup1 : SweepRad
    if rad_sweep_name:
        sw_data = app.post.get_far_field_data(
            expressions=["RealizedGainTotal", "RealizedGainRHCP", "RealizedGainLHCP"],
            setup_sweep_name=f"Setup1 : {rad_sweep_name}",
            domain="InfiniteSphere1",
            sweeps={"Theta": ["All"], "Phi": ["0deg"], "Freq": ["All"]},
        )
        if not sw_data:
            raise RuntimeError(f"HFSS did not return multi-freq far-field data from Setup1 : {rad_sweep_name}")
        sw_csv = work / "far_field_cp_freq.csv"
        sw_data.export_data_to_csv(str(sw_csv))
        freq_rows: list[dict[str, Any]] = []
        with sw_csv.open("r", encoding="utf-8-sig") as fh:
            header = fh.readline()
            delim = ";" if ";" in header and "," not in header else ","
            fh.seek(0)
            reader = csv_mod.DictReader(fh, delimiter=delim)
            cols = reader.fieldnames or []
            f_col = next((c for c in cols if "freq" in c.lower()), None)
            th_col = next((c for c in cols if "theta" in c.lower()), None)
            rg_c = next((c for c in cols if "realizedgaintotal" in c.lower().replace(" ", "") and "imag" not in c.lower()), None)
            rh_c = next((c for c in cols if "realizedgainrhcp" in c.lower().replace(" ", "") and "imag" not in c.lower()), None)
            lh_c = next((c for c in cols if "realizedgainlhcp" in c.lower().replace(" ", "") and "imag" not in c.lower()), None)
            if not (f_col and th_col and rg_c and rh_c and lh_c):
                raise RuntimeError(f"Unexpected CP sweep CSV columns: {cols}")
            rg_d = "[db" in rg_c.lower()
            rh_d = "[db" in rh_c.lower()
            lh_d = "[db" in lh_c.lower()
            by_f: dict[float, list[dict[str, float]]] = {}
            for row in reader:
                if abs(float(row[th_col])) <= 1e-3:
                    fv = round(float(row[f_col]), 6)
                    by_f.setdefault(fv, []).append(
                        {
                            "rg": _to_db_power(float(row[rg_c]), rg_d),
                            "rh": _to_db_power(float(row[rh_c]), rh_d),
                            "lh": _to_db_power(float(row[lh_c]), lh_d),
                        }
                    )
            for fv in sorted(by_f):
                items = by_f[fv]
                rh = sum(x["rh"] for x in items) / len(items)
                lh = sum(x["lh"] for x in items) / len(items)
                rg = sum(x["rg"] for x in items) / len(items)
                ar = _ar_db_from_cp_gains(rh, lh)
                freq_rows.append(
                    {
                        "freq_ghz": fv,
                        "realized_gain_total_dbi": round(rg, 4),
                        "rhcp_dbic": round(rh, 4),
                        "lhcp_dbic": round(lh, 4),
                        "axial_ratio_db": round(ar, 4) if ar is not None else None,
                    }
                )
        summary["cp_freq_csv"] = sw_csv.name
        summary["cp_freq_sweep"] = freq_rows

    hf.write_json(work / "far_field_summary.json", summary)
    return summary


def build_and_solve_parametric_v4(
    layout_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    params: dict[str, Any],
    var_meta: dict[str, dict[str, str]],
    meta: dict[str, Any],
    *,
    substrate: SubstrateSpec | None = None,
    grid_mm: float | None = 0.1,
    max_delta_s: float = 0.02,
    max_passes: int = 24,
    adaptive_freqs_ghz: list[float] | None = None,
    solve_farfield: bool = False,
    solve_cp_farfield: bool = False,
    rad_sweep_cfg: tuple[float, float, int] | None = None,
    sweep_type: str = "Interpolating",
    custom_3d_builder: Callable[..., dict[str, Any]] | None = None,
    archive_root: Path = ARCHIVE_V4,
    work_root: Path | None = None,
    force_resolve: bool = False,
    touchstone_renormalize: bool = True,
) -> Path:
    """Build native AEDT parametric HFSS 2026.1 v4 model, verify geometry & solve, and archive."""
    resolved_work = Path(work_root) if work_root is not None else Path(os.environ.get("RF_SOLVER_WORK_DIR") or WORK_V4)
    for attempt in range(2):
        try:
            return _build_and_solve_v4_once(
                layout_fn,
                params,
                var_meta,
                meta,
                substrate=substrate or SUBSTRATE_PRESETS["RO4350B_0762"],
                grid_mm=grid_mm,
                max_delta_s=max_delta_s,
                max_passes=max_passes,
                adaptive_freqs_ghz=adaptive_freqs_ghz,
                solve_farfield=solve_farfield,
                solve_cp_farfield=solve_cp_farfield,
                rad_sweep_cfg=rad_sweep_cfg,
                sweep_type=sweep_type,
                custom_3d_builder=custom_3d_builder,
                archive_root=archive_root,
                work_root=resolved_work,
                force_resolve=force_resolve,
                touchstone_renormalize=touchstone_renormalize,
            )
        except (TypeError, AttributeError, RuntimeError, KeyError) as exc:
            msg = str(exc)
            if attempt == 0 and any(
                tok in msg
                for tok in (
                    "not iterable",
                    "recreate_application",
                    "odesktop",
                    "gRPC",
                    "NoneType",
                    "FieldsReporter",
                    "Touchstone export failed",
                )
            ):
                time.sleep(3.0)
                continue
            raise
    raise AssertionError("unreachable")


def _build_and_solve_v4_once(
    layout_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    params: dict[str, Any],
    var_meta: dict[str, dict[str, str]],
    meta: dict[str, Any],
    *,
    substrate: SubstrateSpec,
    grid_mm: float | None,
    max_delta_s: float,
    max_passes: int,
    adaptive_freqs_ghz: list[float] | None,
    solve_farfield: bool,
    solve_cp_farfield: bool,
    rad_sweep_cfg: tuple[float, float, int] | None,
    sweep_type: str,
    custom_3d_builder: Callable[..., dict[str, Any]] | None,
    archive_root: Path,
    work_root: Path,
    force_resolve: bool,
    touchstone_renormalize: bool = True,
) -> Path:
    validate_grid_params(params, grid_mm=grid_mm)
    case_id = str(meta["case_id"])
    board_height_mm = float(substrate.height_mm)
    cu_thick_mm = float(substrate.copper_thickness_mm)

    base_layout: dict[str, Any] | None = None
    sym: _SymbolicBuilder | None = None
    if custom_3d_builder is None:
        if layout_fn is None:
            raise ValueError("Either layout_fn or custom_3d_builder must be provided")
        base_layout = layout_fn(params)
        pert_layouts = {
            k: layout_fn({**params, k: float(params[k]) + 0.01})
            for k, info in var_meta.items()
            if info["unit"] == "mm"
        }
        sym = _SymbolicBuilder(params, var_meta, base_layout, pert_layouts)
        n_ports = len(base_layout["ports"])
    else:
        n_ports = int(meta["n_ports"])

    n_modal_init = int(meta.get("n_modal_terminals", n_ports))
    ts_name = f"native.s{n_modal_init}p"
    work = (work_root / case_id).resolve()
    final = (archive_root / case_id).resolve()

    spec_payload = {
        "case_id": case_id,
        "meta": meta,
        "substrate": asdict(substrate),
        "grid_mm": grid_mm,
        "params": params,
        "layout": base_layout if custom_3d_builder is None else {"custom_3d": True},
        "max_delta_s": float(max_delta_s),
        "adaptive_freqs_ghz": adaptive_freqs_ghz,
        "sweep_type": sweep_type,
        "solve_farfield": bool(solve_farfield),
        "solve_cp_farfield": bool(solve_cp_farfield),
        "rad_sweep_cfg": list(rad_sweep_cfg) if rad_sweep_cfg else None,
    }
    if not touchstone_renormalize:
        spec_payload["touchstone_renormalize"] = False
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
        "revision": 4,
        "topology": str(meta["topology"]),
        "units": "mm",
        "substrate": asdict(substrate),
        "grid_mm": grid_mm,
        "parameters": dict(params),
    }
    hf.write_json(work / "spec.json", spec_payload)
    hf.write_json(work / "geometry_ir.json", ir)

    from ansys.aedt.core import __version__ as pyaedt_version

    center_ghz = float(meta["center_ghz"])
    start_ghz = float(meta["start_ghz"])
    stop_ghz = float(meta["stop_ghz"])
    points = int(meta["points"])

    # IMPORTANT: design-scope variables ONLY (no $ project vars; prevents PyAEDT 1.9.0 Touchstone bug).
    var_rows: list[dict[str, Any]] = [
        {
            "name": "z_SUB_h_Dielectric",
            "scope": "design",
            "expression": f"{board_height_mm:g}mm",
            "value": board_height_mm,
            "unit": "mm",
            "desc": f"{substrate.name} dielectric height",
            "category": "fixed_stackup",
            "controls": "Substrate height & port Z span",
        },
        {
            "name": "z_CU_h_Copper",
            "scope": "design",
            "expression": f"{cu_thick_mm:g}mm",
            "value": cu_thick_mm,
            "unit": "mm",
            "desc": f"Solid copper thickness ({cu_thick_mm * 1000:.0f} um)",
            "category": "fixed_stackup",
            "controls": "SignalCopper / Ground thickness",
        },
        {
            "name": "g_PORT_Z_Reference",
            "scope": "design",
            "expression": "50ohm",
            "value": 50.0,
            "unit": "ohm",
            "desc": "Port reference impedance",
            "category": "fixed_port",
            "controls": "Ports P1..Pn normalization",
        },
        {
            "name": "g_SIM_f_Adaptive",
            "scope": "design",
            "expression": f"{center_ghz:g}GHz",
            "value": center_ghz,
            "unit": "GHz",
            "desc": "HFSS primary adaptive frequency",
            "category": "fixed_setup",
            "controls": "Setup1 frequency record",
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

    app = hf.launch_hfss(str(meta.get("design_name", case_id)))
    time.sleep(1.5)
    ff_summary: dict[str, Any] | None = None
    vol_check: dict[str, Any]
    mesh_ops_records: list[dict[str, Any]] = []
    port_records: dict[str, Any] = {}
    rlc_records: list[dict[str, Any]] = []
    via_records: list[dict[str, Any]] = []
    outer_box: list[float] = []
    wp_names: list[str] = []
    wp_max_modes = 1
    n_modal = n_ports
    wp_audit_pre: Any = None
    via_fence_audit: Any = None
    wp_audit_summary: dict[str, Any] | None = None
    wg_cavity_flag = False
    wg_port_dims: dict[str, Any] = {}

    try:
        for row in var_rows:
            app[row["name"]] = row["expression"]

        ensure_material_v4(app, substrate.name, substrate.er, substrate.tand)
        m = app.modeler

        if custom_3d_builder is not None:
            build_info = custom_3d_builder(app, params, var_meta, substrate, meta)
            port_records = build_info.get("ports", {})
            rlc_records = build_info.get("resistors", [])
            via_records = build_info.get("vias", [])
            outer_box = list(build_info.get("airbox_extents_mm", []))
            vol_check = build_info.get("copper_volume_check", {"custom_3d": True, "passed": True})
            mesh_boxes_spec = list(build_info.get("mesh_boxes", []))
            board_span = list(build_info.get("board_mm", []))
            wp_names = list(build_info.get("wave_ports") or [])
            wp_max_modes = int(build_info.get("max_wave_modes", 1))
            n_modal = int(build_info.get("n_modal_terminals", n_ports))
            wp_audit_pre = build_info.get("wave_port_audit_pre")
            via_fence_audit = build_info.get("via_fence_audit")
            wg_cavity_flag = bool(build_info.get("waveguide_cavity", False))
            wg_port_dims = dict(build_info.get("waveguide_port_dims") or {})
            if n_modal != n_ports:
                ts_name = f"native.s{n_modal}p"
        else:
            assert base_layout is not None and sym is not None
            expected_area_mm2 = _analytical_copper_area(base_layout)
            expected_vol_mm3 = expected_area_mm2 * cu_thick_mm
            board_span = list(base_layout["board_mm"])

            xmin_e = sym.expr_mm(lambda d: d["board_mm"][0])
            ymin_e = sym.expr_mm(lambda d: d["board_mm"][1])
            bdx_e = sym.expr_mm(lambda d: d["board_mm"][2] - d["board_mm"][0])
            bdy_e = sym.expr_mm(lambda d: d["board_mm"][3] - d["board_mm"][1])
            sub = m.create_box(
                [xmin_e, ymin_e, "-z_SUB_h_Dielectric"],
                [bdx_e, bdy_e, "z_SUB_h_Dielectric"],
                name="Substrate",
                material=substrate.name,
            )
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

            via_names: list[str] = []
            for idx, via in enumerate(base_layout.get("vias", [])):
                vx_e = sym.expr_mm(lambda d, i=idx: d["vias"][i]["x"])
                vy_e = sym.expr_mm(lambda d, i=idx: d["vias"][i]["y"])
                vr = float(via.get("radius", substrate.via_diameter_mm / 2.0))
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
                    start_dir = [[xm, y0, cu_thick_mm], [xm, y1, cu_thick_mm]]
                elif axis == "X":
                    ym = 0.5 * (y0 + y1)
                    start_dir = [[x0, ym, cu_thick_mm], [x1, ym, cu_thick_mm]]
                else:
                    raise ValueError(f"Unsupported resistor axis: {axis}")
                bnd = app.assign_lumped_rlc_to_sheet(
                    sheet.name, start_direction=start_dir, rlc_type="Serial", resistance=r_val, name=rname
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
                    expected_bb = [px, py - pw / 2.0, -board_height_mm - cu_thick_mm, px, py + pw / 2.0, cu_thick_mm]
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
                    expected_bb = [px - pw / 2.0, py, -board_height_mm - cu_thick_mm, px + pw / 2.0, py, cu_thick_mm]
                else:
                    raise ValueError(f"Unsupported port axis: {axis}")
                _set_style(sheet, "PortSheet")
                actual_bb = [float(v) for v in sheet.bounding_box]
                if any(abs(a - b) > 1e-3 for a, b in zip(actual_bb, expected_bb)):
                    raise ValueError(f"Port {pname} bounding box {actual_bb} != expected {expected_bb}")
                int_line = [[px, py, -board_height_mm], [px, py, 0.0]]
                bnd = app.lumped_port(sheet.name, integration_line=int_line, impedance=50, name=pname, renormalize=True)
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

            margin_xy = float(meta.get("airbox_margin_xy_mm", 35.0))
            margin_z = float(meta.get("airbox_margin_z_mm", 35.0))
            outer = (xmin - margin_xy, ymin - margin_xy, -margin_z, xmax + margin_xy, ymax + margin_xy, margin_z)
            air = hf.create_airbox(app, outer, None)
            _set_style(air, "AirBox")
            outer_box = list(outer)

            actual_vol = float(m["SignalCopper"].volume)
            vol_rel_err = abs(actual_vol - expected_vol_mm3) / max(expected_vol_mm3, 1e-9)
            if vol_rel_err > 0.01:
                raise RuntimeError(
                    f"SignalCopper volume mismatch: actual={actual_vol:.6f} vs expected={expected_vol_mm3:.6f} ({vol_rel_err:.4%})"
                )
            vol_check = {
                "analytical_area_mm2": round(expected_area_mm2, 6),
                "expected_volume_mm3": round(expected_vol_mm3, 6),
                "aedt_solid_volume_mm3": round(actual_vol, 6),
                "relative_error": round(vol_rel_err, 6),
                "passed": True,
            }
            mesh_boxes_spec = list(base_layout.get("mesh_boxes", []))

        # Assign optional non-model local mesh refinement boxes (inside_selection=True, overlap checked)
        z_overlap = (0.0, cu_thick_mm) if custom_3d_builder is None else None
        for mb in mesh_boxes_spec:
            mb_name = str(mb["name"])
            x0, y0, z0 = float(mb["x0"]), float(mb["y0"]), float(mb["z0"])
            dx, dy, dz = float(mb["dx"]), float(mb["dy"]), float(mb["dz"])
            max_len = float(mb["max_length_mm"])
            hf.create_non_model_mesh_box(
                app,
                mb_name,
                [x0, y0, z0],
                [dx, dy, dz],
                max_len,
                maximum_elements=int(mb.get("maximum_elements", 80000)),
                require_z_overlap=z_overlap,
            )
            mesh_ops_records.append({"name": mb_name, "max_length_mm": max_len, "bounds": [x0, y0, z0, x0 + dx, y0 + dy, z0 + dz]})

        # Setup + S-param Sweep1
        setup, _ = hf.configure_setup(
            app,
            center_ghz=center_ghz,
            start_ghz=start_ghz,
            stop_ghz=stop_ghz,
            points=points,
            max_passes=max_passes,
            sweep_type=sweep_type,
        )
        setup.props["MaxDeltaS"] = float(max_delta_s)
        setup.props["MaximumPasses"] = int(max_passes)
        setup.props["MinimumConvergedPasses"] = 2
        if adaptive_freqs_ghz and len(adaptive_freqs_ghz) >= 2:
            setup.enable_adaptive_setup_multifrequency(
                frequencies=[f"{f:g}GHz" for f in adaptive_freqs_ghz],
                max_delta_s=float(max_delta_s),
            )
        setup.update()

        rad_sweep_name = None
        if solve_farfield or solve_cp_farfield:
            phi_step = int(meta.get("farfield_phi_step_deg", 5))
            theta_step = int(meta.get("farfield_theta_step_deg", 5))
            app.insert_infinite_sphere(
                definition="Theta-Phi",
                phi_start=0,
                phi_stop=360,
                phi_step=phi_step,
                theta_start=0,
                theta_stop=180,
                theta_step=theta_step,
                name="InfiniteSphere1",
            )
            if rad_sweep_cfg is not None:
                rs_lo, rs_hi, rs_n = rad_sweep_cfg
                rad_sweep_name = "SweepRad"
                app.create_linear_count_sweep(
                    setup="Setup1",
                    unit="GHz",
                    start_frequency=float(rs_lo),
                    stop_frequency=float(rs_hi),
                    num_of_freq_points=int(rs_n),
                    name=rad_sweep_name,
                    save_fields=True,
                    save_rad_fields=True,
                    sweep_type="Discrete",
                )

        # Verify every mm variable + solve_inside=False on all copper solids + validate_simple
        evaluated_vars: dict[str, float] = {}
        for row in var_rows:
            if row["unit"] == "mm":
                ev_val = float(app.get_evaluated_value(row["name"], "mm"))
                if abs(ev_val - float(row["value"])) > 1e-3:
                    raise RuntimeError(f"AEDT evaluated {row['name']}={ev_val} != {row['value']}")
                evaluated_vars[row["name"]] = ev_val

        for obj_name in m.object_names:
            obj = m[obj_name]
            if str(obj.object_type).lower() == "solid" and str(obj.material_name).lower() == "copper":
                if obj.solve_inside:
                    obj.solve_inside = False

        if not bool(app.validate_simple()):
            raise RuntimeError(f"AEDT validate_simple failed for {case_id}")

        preflight = {
            "aedt_validation": True,
            "parametric_modeling": True,
            "variables_verified_mm": evaluated_vars,
            "copper_volume_check": vol_check,
            "mesh_operations": mesh_ops_records,
            "substrate": asdict(substrate),
            "board_mm": board_span,
            "ports": port_records,
            "resistors": rlc_records,
            "vias": via_records,
            "via_fence_audit": via_fence_audit,
            "wave_port_audit_pre": wp_audit_pre,
            "airbox_extents_mm": outer_box,
            "adaptive": {
                "frequency_ghz": center_ghz,
                "multi_freqs_ghz": adaptive_freqs_ghz,
                "max_delta_s": max_delta_s,
                "max_passes": max_passes,
            },
            "sweep": {"start_ghz": start_ghz, "stop_ghz": stop_ghz, "points": points, "type": sweep_type},
            "farfield_enabled": bool(solve_farfield or solve_cp_farfield),
            "cp_rad_sweep": list(rad_sweep_cfg) if rad_sweep_cfg else None,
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
            touchstone_renormalize=touchstone_renormalize,
        )
        if not all(summary.get(k) for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError(f"HFSS solve incomplete for {case_id}: {summary}")

        if wp_names:
            from rf_agent.devices_v4.unified_planar_builder import audit_waveport_modes, export_waveport_modes

            wp_payload = export_waveport_modes(
                app,
                "Setup1 : Sweep1",
                wp_names,
                n_modes=wp_max_modes,
                out_path=work / "waveport_modes.json",
            )
            if wg_cavity_flag and wg_port_dims:
                from rf_agent.devices_v4.waveguide_3d_builder import identify_waveguide_modes

                wp_audit_summary = identify_waveguide_modes(
                    wp_payload,
                    a_mm=wg_port_dims.get("a_mm"),
                    b_mm=wg_port_dims.get("b_mm"),
                    radius_mm=wg_port_dims.get("radius_mm"),
                    er=float(wg_port_dims.get("er", 1.0)),
                    band_ghz=(start_ghz, stop_ghz),
                )
            else:
                wp_env = str((wp_audit_pre[0] or {}).get("mode_env", "stripline")) if wp_audit_pre else "stripline"
                wp_audit_summary = audit_waveport_modes(
                    wp_payload,
                    band_ghz=(start_ghz, stop_ghz),
                    port_type=wp_env,
                )
            hf.write_json(work / "waveport_mode_audit.json", wp_audit_summary)

        if rad_sweep_name:
            rad_ok = app.analyze_setup(rad_sweep_name, blocking=True, use_auto_settings=False, cores=4, tasks=1)
            if not rad_ok:
                raise RuntimeError(f"HFSS {rad_sweep_name} solve failed for {case_id}")

        if solve_farfield or solve_cp_farfield:
            ff_sources = meta.get("farfield_sources")
            if ff_sources:
                if not app.edit_sources(ff_sources):
                    raise RuntimeError(f"HFSS edit_sources failed for {case_id}: {ff_sources}")
            ff_summary = _export_farfield_v4(
                app,
                work,
                center_ghz,
                solve_cp=solve_cp_farfield,
                rad_sweep_name=rad_sweep_name,
            )
            app.save_project(str(work / f"{case_id}.aedt"))
    finally:
        try:
            app.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass

    conv = _verify_convergence_limit(work / "convergence.prop", max_delta_s)
    ts = parse_touchstone(work / ts_name, n_ports=n_modal)
    if n_modal == n_ports:
        expected_ports = [f"P{i}" for i in range(1, n_ports + 1)]
        if ts["port_names"] != expected_ports:
            raise ValueError(f"Touchstone port map {ts['port_names']} != {expected_ports}")
    else:
        if len(ts["port_names"]) != n_modal or not all(
            any(str(pn).startswith(f"{base}:") or str(pn) == base for base in port_records)
            for pn in ts["port_names"]
        ):
            raise ValueError(f"Multi-mode Touchstone port map {ts['port_names']} incompatible with {list(port_records)}")
    phys = check_physical_validity(ts, reciprocal=(n_modal >= 2))
    if not phys["valid"]:
        raise RuntimeError(f"Physical validity failed for {case_id}: {phys}")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    extra = ["preflight.json", "spec.json", "geometry_ir.json"]
    if wp_audit_summary is not None:
        extra.extend(["waveport_modes.json", "waveport_mode_audit.json"])
    if ff_summary is not None:
        extra.extend([ff_summary["csv_path"], "far_field_summary.json"])
        if ff_summary.get("cp_freq_csv"):
            extra.append(ff_summary["cp_freq_csv"])
    hf.publish_artifacts(work, final, case_id, ts_name, extra)
    if (final / "convergence.prop").is_file():
        conv = _verify_convergence_limit(final / "convergence.prop", max_delta_s)
        conv["file"] = str(final / "convergence.prop")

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
        "waveport_mode_audit": wp_audit_summary,
        "via_fence_audit": via_fence_audit,
        "far_field": ff_summary,
        "solver": "HFSS 2026.1 DrivenModal",
        "pyaedt_version": pyaedt_version,
        "python_version": sys.version,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(ev_file, ev)
    return final
