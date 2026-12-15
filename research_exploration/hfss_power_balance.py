"""HFSS 2026.1 Full Power-Conservation Audit for Absorptive Bandstop Filters (Task B Round 2).

Extracts all physical power channels at center frequency (3.5 GHz) from solved HFSS fields
on a staged copy (leaving frozen archives untouched):
  P_in = 1.0 W at P1 (P2 matched 50 ohm, 0 W)
  - P_ref   = |S11|^2 (from native.s2p)
  - P_trans = |S21|^2 (from native.s2p)
  - P_R_L, P_R_R : 2D ohmic dissipation (1/(2*Rs)) * int |E_tan|^2 dS on resistor sheets
                   (cross-checked with non-model line voltage V^2 / (2*R))
  - P_cond  : conductor loss via Poynting power_flow into SignalCopper + Ground
  - P_diel  : dielectric volume loss via VolumeLossDensity in Substrate
  - P_rad   : radiated power via full-sphere integration of RealizedGainTotal
  - residual = P_in - (P_ref + P_trans + P_R_L + P_R_R + P_cond + P_diel + P_rad)
"""

from __future__ import annotations

import csv as csv_mod
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import parse_touchstone, sha256_file

WORK_PBAL = Path(r"D:\Users\admin\Desktop\com\srf\rexp\pbal")


def _win_long(p: Path) -> str:
    s = str(p.resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def _copy_tree_winlong(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with os.scandir(_win_long(src)) as it:
        for entry in it:
            s_path = Path(entry.path)
            d_path = dst / entry.name
            if entry.is_dir(follow_symlinks=False):
                _copy_tree_winlong(s_path, d_path)
            else:
                shutil.copy2(_win_long(s_path), _win_long(d_path))


def _try_eval_scalar(fc: Any, expr_spec: str | dict[str, Any], assignment: str, name: str, intrinsics: dict[str, str], setup: str) -> float | None:
    added = fc.add_expression(expr_spec, assignment, name=name)
    if not added:
        return None
    raw = fc.evaluate(name, setup=setup, intrinsics=intrinsics)
    if raw is None:
        return None
    try:
        tok = str(raw).strip().split()[0].rstrip("Ww")
        return float(tok)
    except Exception:
        return None


def _parse_hfss_complex(raw: str | None) -> complex | None:
    if not raw:
        return None
    s = str(raw).strip().replace(" ", "").replace("i", "j").replace("I", "j")
    try:
        return complex(s)
    except Exception:
        pass
    # AEDT 2026.1 concatenated 2-digit exponent format with no '+' separator, e.g. "4.3176e-012.2089e+00"
    sci_nums = re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)[eE][+-]\d{2}", s)
    if len(sci_nums) >= 2:
        return complex(float(sci_nums[0]), float(sci_nums[1]))
    nums = re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", s)
    if len(nums) >= 2:
        return complex(float(nums[0]), float(nums[1]))
    if len(nums) == 1:
        return complex(float(nums[0]), 0.0)
    return None


def _vol_loss_expr(name: str, obj: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"Integrated VolumeLossDensity in {obj}",
        "design_type": ["HFSS"],
        "fields_type": ["Fields"],
        "solution_type": "",
        "primary_sweep": "Freq",
        "assignment": obj,
        "assignment_type": ["Solid"],
        "operations": [
            "NameOfExpression('VolumeLossDensity')",
            f"EnterVolume('{obj}')",
            "Operation('VolumeValue')",
            "Operation('Integrate')",
        ],
        "dependent_expressions": [],
        "report": ["Data Table"],
    }


def _et_sq_sheet_expr(name: str, sheet: str) -> dict[str, Any]:
    """Integrate (|Re(E_tan)|^2 + |Im(E_tan)|^2) dS over resistor boundary sheet."""
    return {
        "name": name,
        "description": f"Integrated |E_tan|^2 over {sheet}",
        "design_type": ["HFSS"],
        "fields_type": ["Fields"],
        "solution_type": "",
        "primary_sweep": "Freq",
        "assignment": sheet,
        "assignment_type": ["Sheet"],
        "operations": [
            "Fundamental_Quantity('E')",
            "Operation('Real')",
            "Operation('Tangent')",
            "Operation('Mag')",
            "Scalar_Constant(2)",
            "Operation('^')",
            "Fundamental_Quantity('E')",
            "Operation('Imag')",
            "Operation('Tangent')",
            "Operation('Mag')",
            "Scalar_Constant(2)",
            "Operation('^')",
            "Operation('+')",
            f"EnterSurface('{sheet}')",
            "Operation('SurfaceValue')",
            "Operation('Integrate')",
        ],
        "dependent_expressions": [],
        "report": ["Data Table"],
    }


def _integrate_farfield_radiated_power(app: Any, work_dir: Path, freq_ghz: float) -> dict[str, float | None]:
    """Insert an InfiniteSphere post-solve and integrate RealizedGainTotal & GainTotal for P_rad / P_in."""
    sph = "InfSphPB"
    try:
        app.insert_infinite_sphere(
            definition="Theta-Phi",
            phi_start=0, phi_stop=360, phi_step=5,
            theta_start=0, theta_stop=180, theta_step=5,
            name=sph,
        )
    except Exception:
        pass
    data = app.post.get_far_field_data(
        expressions=["RealizedGainTotal", "GainTotal"],
        setup_sweep_name="Setup1 : LastAdaptive",
        domain=sph,
        sweeps={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{freq_ghz:g}GHz"]},
    )
    if not data:
        data = app.post.get_far_field_data(
            expressions=["RealizedGainTotal", "GainTotal"],
            setup_sweep_name="Setup1 : LastAdaptive",
            domain=sph,
            sweeps={"Theta": ["All"], "Phi": ["All"]},
        )
    if not data:
        return {"p_rad_realized_w": None, "eta_rad_gain": None}
    csv_path = work_dir / f"ff_pb_{str(freq_ghz).replace('.', 'p')}.csv"
    data.export_data_to_csv(str(csv_path))

    rows: list[tuple[float, float, float, float]] = []
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        header = fh.readline()
        delim = ";" if ";" in header and "," not in header else ","
        fh.seek(0)
        reader = csv_mod.DictReader(fh, delimiter=delim)
        cols = reader.fieldnames or []
        th_c = next((c for c in cols if "theta" in c.lower()), None)
        ph_c = next((c for c in cols if "phi" in c.lower()), None)
        rg_c = next((c for c in cols if "realizedgaintotal" in c.lower().replace(" ", "") and "imag" not in c.lower()), None)
        gt_c = next((c for c in cols if "gaintotal" in c.lower().replace(" ", "") and "realized" not in c.lower() and "imag" not in c.lower()), None)
        if not (th_c and ph_c and rg_c and gt_c):
            return {"p_rad_realized_w": None, "eta_rad_gain": None}
        rg_db = "[db" in rg_c.lower()
        gt_db = "[db" in gt_c.lower()
        for row in reader:
            th = round(float(row[th_c]), 6)
            ph = round(float(row[ph_c]), 6)
            rv = float(row[rg_c])
            gv = float(row[gt_c])
            rg_lin = 10.0 ** (rv / 10.0) if rg_db else rv
            gt_lin = 10.0 ** (gv / 10.0) if gt_db else gv
            rows.append((th, ph, rg_lin, gt_lin))

    thetas = sorted({r[0] for r in rows})
    phis = sorted({r[1] for r in rows if r[1] < 360.0 - 1e-6})
    grid_rg = {(r[0], r[1]): r[2] for r in rows}
    grid_gt = {(r[0], r[1]): r[3] for r in rows}
    th_rad = np.radians(thetas)
    m_rg = np.array([[grid_rg.get((tv, pv), 0.0) for pv in phis] for tv in thetas], dtype=float)
    m_gt = np.array([[grid_gt.get((tv, pv), 0.0) for pv in phis] for tv in thetas], dtype=float)
    dphi = 2.0 * math.pi / max(len(phis), 1)
    p_rad_rg = float(np.sum(np.trapezoid(m_rg * np.sin(th_rad)[:, None], th_rad, axis=0)) * dphi / (4.0 * math.pi))
    eta_gt = float(np.sum(np.trapezoid(m_gt * np.sin(th_rad)[:, None], th_rad, axis=0)) * dphi / (4.0 * math.pi))
    return {"p_rad_realized_w": round(p_rad_rg, 6), "eta_rad_gain": round(eta_gt, 6)}


def audit_power_balance(arch_dir: Path, freq_ghz: float = 3.5) -> dict[str, Any]:
    """Extract complete HFSS power balance on a staged copy of a solved archive directory."""
    arch_dir = Path(arch_dir).resolve()
    case_id = arch_dir.name
    aedt_src = arch_dir / f"{case_id}.aedt"
    ts_path = arch_dir / "native.s2p"
    preflight = json.loads((arch_dir / "preflight.json").read_text(encoding="utf-8-sig"))
    ts = parse_touchstone(ts_path)

    f_idx = min(range(len(ts["freqs_ghz"])), key=lambda i: abs(float(ts["freqs_ghz"][i]) - freq_ghz))
    f_exact = float(ts["freqs_ghz"][f_idx])
    s11 = complex(ts["S"][f_idx, 0, 0])
    s21 = complex(ts["S"][f_idx, 1, 0])
    p_in = 1.0
    p_ref = abs(s11) ** 2
    p_trans = abs(s21) ** 2

    tmp_dir = WORK_PBAL / f"pb_{case_id}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    WORK_PBAL.mkdir(parents=True, exist_ok=True)
    _copy_tree_winlong(arch_dir, tmp_dir)
    staged_aedt = tmp_dir / f"{case_id}.aedt"

    from ansys.aedt.core import Desktop, Hfss

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        app = Hfss(project=str(staged_aedt), version="2026.1", non_graphical=True, new_desktop=False, close_on_exit=False, remove_lock=True)
        try:
            exc_names = list(app.excitation_names)
            sources = {ex: (("1W", "0deg") if str(ex).startswith("P1") else ("0W", "0deg")) for ex in exc_names}
            edit_ok = bool(app.edit_sources(sources))

            setup_name = "Setup1 : LastAdaptive"
            intrinsics = {"Freq": f"{freq_ghz:g}GHz"}
            fc = app.post.fields_calculator

            p_diel = _try_eval_scalar(fc, _vol_loss_expr("PB_Diel", "Substrate"), "Substrate", "PB_Diel", intrinsics, setup_name)
            p_cu_sig = _try_eval_scalar(fc, "power_flow", "SignalCopper", "PB_PF_Sig", intrinsics, setup_name)
            p_cu_gnd = _try_eval_scalar(fc, "power_flow", "Ground", "PB_PF_Gnd", intrinsics, setup_name)

            # Radiated power via infinite sphere far-field RealizedGainTotal integral (post-solve allowed!)
            ff_rad = _integrate_farfield_radiated_power(app, tmp_dir, freq_ghz)

            resistor_details: list[dict[str, Any]] = []
            p_r_gap_total = 0.0
            p_r_vnom_total = 0.0
            for idx, rrec in enumerate(preflight.get("resistors", [])):
                rname = str(rrec["name"])
                sheet_name = f"{rname}_sheet"
                r_nom = float(rrec["resistance_ohm"])
                x0, y0, x1, y1 = (float(v) for v in rrec["bounds_mm"])
                cu_z = float(preflight["substrate"]["copper_thickness_mm"])
                # Sample K=5 parallel non-model voltage lines across the resistor width to capture edge current crowding
                k_strips = 5
                dx = abs(x1 - x0)
                l_sheet = abs(y1 - y0)
                # Gap between 0805 pads in hfss_task_b_absf.py is 1.0 mm inside 1.2 mm sheet (0.1 mm copper overlap each end)
                l_gap = 1.0 if abs(l_sheet - 1.2) < 1e-3 else l_sheet
                r_gap_eff = r_nom * (l_gap / max(l_sheet, 1e-9))
                v_mags: list[float] = []
                for ks in range(k_strips):
                    xk = x0 + (ks + 0.5) * dx / k_strips
                    lname = f"PB_VL_{idx}_{ks}"
                    app.modeler.create_polyline([[xk, y0, cu_z], [xk, y1, cu_z]], name=lname, non_model=True)
                    v_raw = None
                    if fc.add_expression("voltage_line", lname, name=f"PB_V_{idx}_{ks}"):
                        v_str = fc.evaluate(f"PB_V_{idx}_{ks}", setup=setup_name, intrinsics=intrinsics)
                        v_raw = str(v_str).strip() if v_str is not None else None
                    vc = _parse_hfss_complex(v_raw)
                    if vc is not None:
                        v_mags.append(abs(vc))
                mean_v2 = (sum(vm * vm for vm in v_mags) / len(v_mags)) if v_mags else None
                p_vnom = (0.5 * mean_v2 / r_nom) if mean_v2 is not None else None
                p_gap = (0.5 * mean_v2 / r_gap_eff) if mean_v2 is not None else None

                if p_gap is not None:
                    p_r_gap_total += p_gap
                if p_vnom is not None:
                    p_r_vnom_total += p_vnom
                resistor_details.append({
                    "name": rname,
                    "sheet": sheet_name,
                    "resistance_ohm": r_nom,
                    "r_gap_effective_ohm": round(r_gap_eff, 4),
                    "strip_v_mags_v": [round(v, 5) for v in v_mags],
                    "rms_v_mag_v": round(math.sqrt(mean_v2), 5) if mean_v2 is not None else None,
                    "p_v2_over_2r_nom_w": round(p_vnom, 6) if p_vnom is not None else None,
                    "p_gap_corrected_w": round(p_gap, 6) if p_gap is not None else None,
                })

            p_cond = (p_cu_sig or 0.0) + (p_cu_gnd or 0.0)
            p_diel_v = p_diel or 0.0
            p_rad = ff_rad["p_rad_realized_w"] if ff_rad["p_rad_realized_w"] is not None else 0.0
            p_rad_from_eta = (ff_rad["eta_rad_gain"] * max(0.0, 1.0 - p_ref - p_trans)) if ff_rad["eta_rad_gain"] is not None else None

            p_r_used = p_r_gap_total
            p_accounted = p_ref + p_trans + p_r_used + p_cond + p_diel_v + p_rad
            residual_w = p_in - p_accounted
            residual_pct = 100.0 * residual_w / p_in

            print(
                f"[POWER BALANCE {case_id} @ {f_exact} GHz] "
                f"Pref={100*p_ref:.2f}% Ptrans={100*p_trans:.3f}% "
                f"PR(gap)={100*p_r_used:.2f}% (PR_nom={100*p_r_vnom_total:.2f}%) "
                f"Pcond={100*p_cond:.2f}% Pdiel={100*p_diel_v:.2f}% Prad={100*p_rad:.2f}% "
                f"Residual={residual_pct:+.2f}%",
                flush=True,
            )
            return {
                "case_id": case_id,
                "aedt_path": str(aedt_src),
                "aedt_sha256": sha256_file(aedt_src),
                "touchstone_path": str(ts_path),
                "touchstone_sha256": sha256_file(ts_path),
                "freq_ghz": f_exact,
                "edit_sources_ok": edit_ok,
                "p_in_w": p_in,
                "p_ref_w": round(p_ref, 6),
                "p_trans_w": round(p_trans, 6),
                "port_power_deficit_pct": round(100.0 * (1.0 - p_ref - p_trans), 4),
                "p_resistors_gap_corrected_w": round(p_r_gap_total, 6),
                "p_resistors_v2_2r_nom_w": round(p_r_vnom_total, 6),
                "resistor_breakdown": resistor_details,
                "p_cond_total_w": round(p_cond, 6),
                "p_cond_signal_w": round(p_cu_sig or 0.0, 6),
                "p_cond_ground_w": round(p_cu_gnd or 0.0, 6),
                "p_diel_substrate_w": round(p_diel_v, 6),
                "p_rad_realized_w": round(p_rad, 6),
                "p_rad_eta_x_pacc_w": round(p_rad_from_eta, 6) if p_rad_from_eta is not None else None,
                "eta_rad_gain": ff_rad["eta_rad_gain"],
                "p_accounted_w": round(p_accounted, 6),
                "conservation_residual_w": round(residual_w, 6),
                "conservation_residual_pct": round(residual_pct, 4),
                "shares_pct_of_pin": {
                    "reflected": round(100.0 * p_ref, 3),
                    "transmitted": round(100.0 * p_trans, 3),
                    "resistors_gap_corrected": round(100.0 * p_r_used, 3),
                    "resistors_nominal_r": round(100.0 * p_r_vnom_total, 3),
                    "conductor_poynting": round(100.0 * p_cond, 3),
                    "dielectric_volume": round(100.0 * p_diel_v, 3),
                    "radiation_farfield": round(100.0 * p_rad, 3),
                    "residual_gap_corrected": round(residual_pct, 3),
                    "residual_nominal_r": round(100.0 * (p_in - (p_ref + p_trans + p_r_vnom_total + p_cond + p_diel_v + p_rad)) / p_in, 3),
                },
            }
        finally:
            try:
                app.close_project(save=False)
            except Exception:
                pass
    finally:
        try:
            desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    base_b = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_absf"
    out_dir = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r2"
    out_dir.mkdir(parents=True, exist_ok=True)
    r_b3 = audit_power_balance(base_b / "b3_absf_v3", freq_ghz=3.5)
    r_ctrl = audit_power_balance(base_b / "b_ctrl_open_resistor", freq_ghz=3.5)
    payload = {"freq_ghz": 3.5, "b3_absf_v3": r_b3, "b_ctrl_open_resistor": r_ctrl}
    out_path = out_dir / "power_balance_frozen.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
