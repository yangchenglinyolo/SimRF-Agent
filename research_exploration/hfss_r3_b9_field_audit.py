"""Zero-solve HFSS 2026.1 Multi-Frequency Field Power-Balance Audit on b9_r3_sv_wa1.

Extracts saved Setup1 : LastAdaptive fields at 2.4, 3.5, 4.6 GHz on a staged copy
of runs/rf_agent/research_exp/task_b_r3/b9_r3_sv_wa1 without calling analyze().
Also checks whether inner passband edges (2.8, 4.2 GHz) have saved fields.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import parse_touchstone, sha256_file
from research_exploration.hfss_power_balance import (
    WORK_PBAL,
    _copy_tree_winlong,
    _integrate_farfield_radiated_power,
    _parse_hfss_complex,
    _vol_loss_expr,
)

SAVED_FREQS_GHZ = (2.4, 3.5, 4.6)
UNSAVED_PROBE_FREQS_GHZ = (2.8, 4.2)


def _eval_existing_scalar(fc: Any, expr_name: str, setup: str, intrinsics: dict[str, str]) -> float | None:
    try:
        raw = fc.evaluate(expr_name, setup=setup, intrinsics=intrinsics)
    except Exception:
        return None
    if raw is None:
        return None
    try:
        tok = str(raw).strip().split()[0].rstrip("Ww")
        val = float(tok)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _eval_resistor_voltages(
    fc: Any,
    line_exprs: list[tuple[int, dict[str, Any], list[str]]],
    setup: str,
    intrinsics: dict[str, str],
) -> tuple[float, float, list[dict[str, Any]]]:
    p_r_gap_total = 0.0
    p_r_vnom_total = 0.0
    resistor_details: list[dict[str, Any]] = []
    for _idx, meta, expr_names in line_exprs:
        v_mags: list[float] = []
        for ename in expr_names:
            try:
                v_str = fc.evaluate(ename, setup=setup, intrinsics=intrinsics)
            except Exception:
                v_str = None
            v_raw = str(v_str).strip() if v_str is not None else None
            vc = _parse_hfss_complex(v_raw)
            if vc is not None and math.isfinite(abs(vc)):
                v_mags.append(abs(vc))
        r_nom = meta["r_nom"]
        r_gap_eff = meta["r_gap_eff"]
        mean_v2 = (sum(vm * vm for vm in v_mags) / len(v_mags)) if v_mags else None
        p_vnom = (0.5 * mean_v2 / r_nom) if mean_v2 is not None else None
        p_gap = (0.5 * mean_v2 / r_gap_eff) if mean_v2 is not None else None
        if p_gap is not None:
            p_r_gap_total += p_gap
        if p_vnom is not None:
            p_r_vnom_total += p_vnom
        resistor_details.append(
            {
                "name": meta["name"],
                "resistance_ohm": r_nom,
                "r_gap_effective_ohm": round(r_gap_eff, 4),
                "strip_v_mags_v": [round(v, 5) for v in v_mags],
                "rms_v_mag_v": round(math.sqrt(mean_v2), 5) if mean_v2 is not None else None,
                "p_v2_over_2r_nom_w": round(p_vnom, 6) if p_vnom is not None else None,
                "p_gap_corrected_w": round(p_gap, 6) if p_gap is not None else None,
            }
        )
    return p_r_gap_total, p_r_vnom_total, resistor_details


def _s2p_port_rows(s2p_path: Path, freqs: tuple[float, ...]) -> dict[str, dict[str, float]]:
    ts = parse_touchstone(s2p_path, n_ports=2)
    f_arr = ts["freqs_ghz"]
    s = ts["S"]
    out: dict[str, dict[str, float]] = {}
    for ft in freqs:
        idx = min(range(len(f_arr)), key=lambda i: abs(float(f_arr[i]) - ft))
        s11 = complex(s[idx, 0, 0])
        s21 = complex(s[idx, 1, 0])
        il = -20.0 * math.log10(max(abs(s21), 1e-12))
        ml1 = -10.0 * math.log10(max(1.0 - abs(s11) ** 2, 1e-12))
        out[f"{ft:.1f}G"] = {
            "freq_ghz": round(float(f_arr[idx]), 4),
            "il_db": round(il, 3),
            "ml1_db": round(ml1, 3),
            "dl1_db": round(il - ml1, 3),
            "p_ref_pct": round(100.0 * abs(s11) ** 2, 3),
            "p_trans_pct": round(100.0 * abs(s21) ** 2, 3),
            "p_deficit_pct": round(100.0 * (1.0 - abs(s11) ** 2 - abs(s21) ** 2), 3),
        }
    return out


def main() -> int:
    arch_dir = (ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_r3_sv_wa1").resolve()
    out_dir = arch_dir.parent
    aedt_src = arch_dir / "b9_r3_sv_wa1.aedt"
    ts_path = arch_dir / "native.s2p"
    preflight = json.loads((arch_dir / "preflight.json").read_text(encoding="utf-8-sig"))
    ts = parse_touchstone(ts_path, n_ports=2)

    pre_aedt_sha = sha256_file(aedt_src)
    pre_s2p_sha = sha256_file(ts_path)

    tmp_dir = WORK_PBAL / "pb_b9_r3_multi"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    WORK_PBAL.mkdir(parents=True, exist_ok=True)
    _copy_tree_winlong(arch_dir, tmp_dir)
    staged_aedt = tmp_dir / "b9_r3_sv_wa1.aedt"

    from ansys.aedt.core import Desktop, Hfss

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    per_freq: dict[str, Any] = {}
    probe_unsaved: dict[str, Any] = {}
    setup_name = "Setup1 : LastAdaptive"
    try:
        app = Hfss(
            project=str(staged_aedt),
            version="2026.1",
            non_graphical=True,
            new_desktop=False,
            close_on_exit=False,
            remove_lock=True,
        )
        try:
            exc_names = list(app.excitation_names)
            sources = {ex: (("1W", "0deg") if str(ex).startswith("P1") else ("0W", "0deg")) for ex in exc_names}
            edit_ok = bool(app.edit_sources(sources))
            fc = app.post.fields_calculator

            # Register named field expressions ONCE before sweeping saved adaptive frequencies
            fc.add_expression(_vol_loss_expr("PB_Diel", "Substrate"), "Substrate", name="PB_Diel")
            fc.add_expression("power_flow", "SignalCopper", name="PB_PF_Sig")
            fc.add_expression("power_flow", "Ground", name="PB_PF_Gnd")

            line_exprs: list[tuple[int, dict[str, Any], list[str]]] = []
            for idx, rrec in enumerate(preflight.get("resistors", [])):
                rname = str(rrec["name"])
                r_nom = float(rrec["resistance_ohm"])
                x0, y0, x1, y1 = (float(v) for v in rrec["bounds_mm"])
                cu_z = float(preflight["substrate"]["copper_thickness_mm"])
                k_strips = 5
                dx = abs(x1 - x0)
                l_sheet = abs(y1 - y0)
                l_gap = 1.0 if abs(l_sheet - 1.2) < 1e-3 else l_sheet
                r_gap_eff = r_nom * (l_gap / max(l_sheet, 1e-9))
                expr_names: list[str] = []
                for ks in range(k_strips):
                    xk = x0 + (ks + 0.5) * dx / k_strips
                    lname = f"PB_VL_{idx}_{ks}"
                    ename = f"PB_V_{idx}_{ks}"
                    app.modeler.create_polyline([[xk, y0, cu_z], [xk, y1, cu_z]], name=lname, non_model=True)
                    if fc.add_expression("voltage_line", lname, name=ename):
                        expr_names.append(ename)
                line_exprs.append(
                    (
                        idx,
                        {"name": rname, "r_nom": r_nom, "r_gap_eff": r_gap_eff},
                        expr_names,
                    )
                )

            # Check Setup1 adaptive frequencies & Sweep1 SaveFields flag via setup properties (no failing fc.evaluate calls)
            setup_obj = next((s for s in app.setups if s.name == "Setup1"), None)
            sweep_save_fields = None
            adaptive_props_freqs: list[str] = []
            if setup_obj is not None:
                props = getattr(setup_obj, "props", {}) or {}
                adaptive_props_freqs = list(props.get("Frequencies", []))
                for sw in getattr(setup_obj, "sweeps", []) or []:
                    if sw.name == "Sweep1":
                        sweep_save_fields = bool((getattr(sw, "props", {}) or {}).get("SaveFields", False))
            for f_probe in UNSAVED_PROBE_FREQS_GHZ:
                probe_unsaved[f"{f_probe:.1f}G"] = {
                    "in_last_adaptive_freqs": (f"{f_probe:g}GHz" in adaptive_props_freqs),
                    "sweep1_save_fields": sweep_save_fields,
                    "fields_saved": bool(sweep_save_fields) or (f"{f_probe:g}GHz" in adaptive_props_freqs),
                }

            for freq_ghz in SAVED_FREQS_GHZ:
                intrinsics = {"Freq": f"{freq_ghz:g}GHz"}
                f_idx = min(range(len(ts["freqs_ghz"])), key=lambda i: abs(float(ts["freqs_ghz"][i]) - freq_ghz))
                f_exact = float(ts["freqs_ghz"][f_idx])
                s11 = complex(ts["S"][f_idx, 0, 0])
                s21 = complex(ts["S"][f_idx, 1, 0])
                p_in = 1.0
                p_ref = abs(s11) ** 2
                p_trans = abs(s21) ** 2

                p_diel = _eval_existing_scalar(fc, "PB_Diel", setup_name, intrinsics)
                p_cu_sig = _eval_existing_scalar(fc, "PB_PF_Sig", setup_name, intrinsics)
                p_cu_gnd = _eval_existing_scalar(fc, "PB_PF_Gnd", setup_name, intrinsics)
                ff_rad = _integrate_farfield_radiated_power(app, tmp_dir, freq_ghz)
                p_r_gap_total, p_r_vnom_total, res_details = _eval_resistor_voltages(
                    fc, line_exprs, setup_name, intrinsics
                )

                p_cond = (p_cu_sig or 0.0) + (p_cu_gnd or 0.0)
                p_diel_v = p_diel or 0.0
                p_rad = ff_rad["p_rad_realized_w"] if ff_rad["p_rad_realized_w"] is not None else 0.0
                p_accounted = p_ref + p_trans + p_r_gap_total + p_cond + p_diel_v + p_rad
                residual_w = p_in - p_accounted
                residual_pct = 100.0 * residual_w / p_in
                pr_l_w = res_details[0]["p_gap_corrected_w"] if len(res_details) > 0 and res_details[0]["p_gap_corrected_w"] is not None else 0.0
                pr_r_w = res_details[1]["p_gap_corrected_w"] if len(res_details) > 1 and res_details[1]["p_gap_corrected_w"] is not None else 0.0

                print(
                    f"[POWER BALANCE b9 @ {f_exact} GHz] "
                    f"Pref={100*p_ref:.3f}% Ptrans={100*p_trans:.3f}% "
                    f"PR_L(gap)={100*pr_l_w:.3f}% "
                    f"PR_R(gap)={100*pr_r_w:.3f}% "
                    f"Pcond={100*p_cond:.3f}% Pdiel={100*p_diel_v:.3f}% Prad={100*p_rad:.3f}% "
                    f"Residual={residual_pct:+.3f}%",
                    flush=True,
                )
                per_freq[f"{freq_ghz:.1f}G"] = {
                    "freq_ghz": f_exact,
                    "edit_sources_ok": edit_ok,
                    "p_ref_pct": round(100.0 * p_ref, 3),
                    "p_trans_pct": round(100.0 * p_trans, 3),
                    "port_power_deficit_pct": round(100.0 * (1.0 - p_ref - p_trans), 3),
                    "p_r_l_gap_pct": round(100.0 * (res_details[0]["p_gap_corrected_w"] or 0.0), 3),
                    "p_r_r_gap_pct": round(100.0 * (res_details[1]["p_gap_corrected_w"] or 0.0), 3),
                    "p_resistors_gap_total_pct": round(100.0 * p_r_gap_total, 3),
                    "p_resistors_nom_total_pct": round(100.0 * p_r_vnom_total, 3),
                    "p_cond_sig_pct": round(100.0 * (p_cu_sig or 0.0), 3),
                    "p_cond_gnd_pct": round(100.0 * (p_cu_gnd or 0.0), 3),
                    "p_cond_total_pct": round(100.0 * p_cond, 3),
                    "p_diel_pct": round(100.0 * p_diel_v, 3),
                    "p_rad_pct": round(100.0 * p_rad, 3),
                    "eta_rad_gain": ff_rad["eta_rad_gain"],
                    "residual_pct": round(residual_pct, 3),
                    "residual_nom_r_pct": round(
                        100.0 * (p_in - (p_ref + p_trans + p_r_vnom_total + p_cond + p_diel_v + p_rad)) / p_in, 3
                    ),
                    "resistor_breakdown": res_details,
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

    post_aedt_sha = sha256_file(aedt_src)
    post_s2p_sha = sha256_file(ts_path)
    if post_aedt_sha != pre_aedt_sha or post_s2p_sha != pre_s2p_sha:
        raise RuntimeError("Archived b9_r3_sv_wa1 files changed unexpectedly!")

    base_b = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_absf"
    payload = {
        "case_id": "b9_r3_sv_wa1",
        "zero_new_hfss_solves": True,
        "aedt_path": str(aedt_src),
        "aedt_sha256": post_aedt_sha,
        "touchstone_path": str(ts_path),
        "touchstone_sha256": post_s2p_sha,
        "saved_field_freqs_ghz": list(SAVED_FREQS_GHZ),
        "inner_edges_2p8_4p2_fields_saved": any(v["fields_saved"] for v in probe_unsaved.values()),
        "unsaved_freq_probe": probe_unsaved,
        "b9_power_balance_by_freq": per_freq,
        "b3_vs_open_resistor_port_cross_ref": {
            "b3_absf_v3": _s2p_port_rows(base_b / "b3_absf_v3" / "native.s2p", (2.0, 2.4, 2.8, 4.2, 4.6, 5.0)),
            "b_ctrl_open_resistor": _s2p_port_rows(
                base_b / "b_ctrl_open_resistor" / "native.s2p", (2.0, 2.4, 2.8, 4.2, 4.6, 5.0)
            ),
        },
    }
    out_path = out_dir / "b9_passband_power_balance.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
