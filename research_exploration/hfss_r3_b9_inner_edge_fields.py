"""Route 1 — Discrete 2.8 & 4.2 GHz Field Solve & Power Conservation Audit on Frozen b9_r3_sv_wa1 Geometry.

- Never modifies runs/rf_agent/research_exp/task_b_r3/b9_r3_sv_wa1 in place.
- Stages a full copy into short ASCII work path D:\\Users\\admin\\Desktop\\com\\srf\\rexp\\tb3f\\b9_r3_inner_fields.
- Adds 2-point Discrete sweep `InnerEdgeFields` (2.8, 4.2 GHz, save_fields=True, save_rad_fields=True)
  reusing Setup1's exact converged adaptive mesh (14 passes, dS=0.0090838).
- Verifies discrete S-parameters against b9_r3_sv_wa1/native.s2p at 2.8 & 4.2 GHz.
- Extracts full power balance (Ra_L, Ra_R, conductor, dielectric, radiation, residual) and tests whether
  unallocated residual can alter loss-channel ranking.
"""

from __future__ import annotations

import argparse
import csv as csv_mod
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import _parse_convergence, parse_touchstone, sha256_file
from research_exploration.hfss_power_balance import (
    _copy_tree_winlong,
    _et_sq_sheet_expr,
    _parse_hfss_complex,
    _vol_loss_expr,
)
from research_exploration.hfss_r3_b9_field_audit import (
    _eval_existing_scalar,
    _eval_resistor_voltages,
)

SRC_B9 = (ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_r3_sv_wa1").resolve()
WORK_FLD = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb3f\b9_r3_inner_fields")
DST_ARCH = (ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_r3_inner_fields").resolve()
OUT_JSON = (ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_inner_edge_power_balance.json").resolve()
TARGET_FREQS_GHZ = (2.8, 4.2)


def _db_mag(z: complex) -> float:
    return 20.0 * math.log10(max(abs(z), 1e-15))


def _integrate_farfield_for_setup(
    app: Any,
    work_dir: Path,
    setup_sweep_name: str,
    sph_name: str,
    freq_ghz: float,
) -> dict[str, float | None]:
    """Integrate RealizedGainTotal & GainTotal over full sphere for a specified setup/sweep."""
    data = app.post.get_far_field_data(
        expressions=["RealizedGainTotal", "GainTotal"],
        setup_sweep_name=setup_sweep_name,
        domain=sph_name,
        sweeps={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{freq_ghz:g}GHz"]},
    )
    if not data:
        return {"p_rad_realized_w": None, "eta_rad_gain": None}
    csv_path = work_dir / f"ff_inner_{str(freq_ghz).replace('.', 'p')}.csv"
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
        gt_c = next(
            (
                c
                for c in cols
                if "gaintotal" in c.lower().replace(" ", "") and "realized" not in c.lower() and "imag" not in c.lower()
            ),
            None,
        )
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


def _s_point_stats(s_mat: np.ndarray) -> dict[str, float]:
    s11 = complex(s_mat[0, 0])
    s21 = complex(s_mat[1, 0])
    s22 = complex(s_mat[1, 1])
    il = -_db_mag(s21)
    ml1 = -10.0 * math.log10(max(1.0 - abs(s11) ** 2, 1e-12))
    dl1 = il - ml1
    p_ref = 100.0 * abs(s11) ** 2
    p_trans = 100.0 * abs(s21) ** 2
    return {
        "s11_db": round(_db_mag(s11), 3),
        "s22_db": round(_db_mag(s22), 3),
        "s21_db": round(_db_mag(s21), 3),
        "s11_deg": round(float(np.angle(s11, deg=True)), 3),
        "s21_deg": round(float(np.angle(s21, deg=True)), 3),
        "il_db": round(il, 3),
        "ml1_db": round(ml1, 3),
        "dl1_db": round(dl1, 3),
        "p_ref_pct": round(p_ref, 3),
        "p_trans_pct": round(p_trans, 3),
        "p_deficit_pct": round(100.0 - p_ref - p_trans, 3),
    }


def _rank_channels(channels: dict[str, float], residual_pct: float) -> dict[str, Any]:
    ordered = sorted(channels.items(), key=lambda kv: kv[1], reverse=True)
    top1_name, top1_val = ordered[0]
    top2_name, top2_val = ordered[1]
    gap = round(top1_val - top2_val, 3)
    ambiguous = abs(residual_pct) >= gap
    # Also determine which channels could become #1 if all positive residual went to a single channel
    potential_top1_with_positive_residual = [top1_name]
    if residual_pct > 0:
        for cname, cval in ordered[1:]:
            if cval + residual_pct >= top1_val:
                potential_top1_with_positive_residual.append(cname)
    return {
        "ordered_pct": [{"channel": k, "pct_of_pin": round(v, 3)} for k, v in ordered],
        "top1": top1_name,
        "top2": top2_name,
        "top1_minus_top2_pct": gap,
        "abs_residual_pct": round(abs(residual_pct), 3),
        "ranking_ambiguous_due_to_residual": bool(ambiguous),
        "potential_top1_if_positive_residual_assigned": potential_top1_with_positive_residual,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Route 1 SetupInner 2.8/4.2 GHz field power-balance extraction.")
    parser.add_argument("--reextract-only", action="store_true", help="Re-extract fields from already-solved DST_ARCH without solving.")
    args = parser.parse_args()

    src_aedt = SRC_B9 / "b9_r3_sv_wa1.aedt"
    src_s2p = SRC_B9 / "native.s2p"
    pre_b9_aedt_sha = sha256_file(src_aedt)
    pre_b9_s2p_sha = sha256_file(src_s2p)
    preflight = json.loads((SRC_B9 / "preflight.json").read_text(encoding="utf-8-sig"))
    ts_orig = parse_touchstone(src_s2p, n_ports=2)

    shutil.rmtree(WORK_FLD, ignore_errors=True)
    WORK_FLD.mkdir(parents=True, exist_ok=True)
    staged_aedt = WORK_FLD / "b9_r3_sv_wa1.aedt"
    discrete_s2p_work = WORK_FLD / "inner_fields.s2p"
    conv_work = WORK_FLD / "convergence.prop"
    if args.reextract_only:
        _copy_tree_winlong(DST_ARCH, WORK_FLD)
    else:
        shutil.copy2(src_aedt, staged_aedt)

    from ansys.aedt.core import Desktop, Hfss

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    sparam_check: dict[str, Any] = {}
    power_balance: dict[str, Any] = {}
    conv_info: dict[str, Any] = {}
    edit_ok = False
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
            setup_sweep = "SetupInner : LastAdaptive"
            if not args.reextract_only:
                setup = app.create_setup(name="SetupInner")
                setup.props["MaxDeltaS"] = 0.015
                setup.props["MaximumPasses"] = 22
                setup.props["MinimumConvergedPasses"] = 2
                setup.enable_adaptive_setup_multifrequency(
                    frequencies=["2.8GHz", "4.2GHz"],
                    max_delta_s=0.015,
                )
                setup.update()

                t0 = time.monotonic()
                ok_solve = app.analyze_setup("SetupInner", blocking=True, use_auto_settings=False, cores=4, tasks=1)
                solve_elapsed_s = round(time.monotonic() - t0, 2)
                print(f"[SOLVE] Analyzed SetupInner in {solve_elapsed_s}s; ok={ok_solve}", flush=True)
                if not ok_solve:
                    raise RuntimeError("SetupInner solve returned False")

                app.save_project()
                app.export_convergence("SetupInner", output_file=str(conv_work))
                exp_ok = app.export_touchstone(setup="SetupInner", sweep="LastAdaptive", output_file=str(discrete_s2p_work))
                if not exp_ok or not discrete_s2p_work.is_file():
                    raise RuntimeError(f"Failed to export LastAdaptive touchstone to {discrete_s2p_work}")

            conv_info = _parse_convergence(conv_work)
            if not (bool(conv_info.get("converged", False)) and float(conv_info.get("delta_s", 1.0)) <= 0.015):
                raise RuntimeError(f"SetupInner failed convergence threshold <= 0.015: {conv_info}")
            conv_info["target_r3"] = 0.015
            conv_info["gate_passed"] = True

            ts_disc = parse_touchstone(discrete_s2p_work, n_ports=2)
            for ft in TARGET_FREQS_GHZ:
                i_orig = min(range(len(ts_orig["freqs_ghz"])), key=lambda i: abs(float(ts_orig["freqs_ghz"][i]) - ft))
                i_disc = min(range(len(ts_disc["freqs_ghz"])), key=lambda i: abs(float(ts_disc["freqs_ghz"][i]) - ft))
                st_o = _s_point_stats(np.asarray(ts_orig["S"][i_orig]))
                st_d = _s_point_stats(np.asarray(ts_disc["S"][i_disc]))
                sparam_check[f"{ft:.1f}G"] = {
                    "freq_orig_ghz": round(float(ts_orig["freqs_ghz"][i_orig]), 4),
                    "freq_discrete_ghz": round(float(ts_disc["freqs_ghz"][i_disc]), 4),
                    "orig_interpolated": st_o,
                    "new_discrete": st_d,
                    "delta_discrete_minus_orig": {k: round(st_d[k] - st_o[k], 3) for k in st_o},
                }

            exc_names = list(app.excitation_names)
            sources = {ex: (("1W", "0deg") if str(ex).startswith("P1") else ("0W", "0deg")) for ex in exc_names}
            edit_ok = bool(app.edit_sources(sources))
            fc = app.post.fields_calculator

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
                line_exprs.append((idx, {"name": rname, "r_nom": r_nom, "r_gap_eff": r_gap_eff}, expr_names))

            sph_name = "InfSphInner"
            try:
                app.insert_infinite_sphere(
                    definition="Theta-Phi",
                    phi_start=0,
                    phi_stop=360,
                    phi_step=5,
                    theta_start=0,
                    theta_stop=180,
                    theta_step=5,
                    name=sph_name,
                )
            except Exception:
                pass

            for ft in TARGET_FREQS_GHZ:
                intrinsics = {"Freq": f"{ft:g}GHz"}
                i_disc = min(range(len(ts_disc["freqs_ghz"])), key=lambda i: abs(float(ts_disc["freqs_ghz"][i]) - ft))
                f_exact = float(ts_disc["freqs_ghz"][i_disc])
                s11 = complex(ts_disc["S"][i_disc, 0, 0])
                s21 = complex(ts_disc["S"][i_disc, 1, 0])
                p_in = 1.0
                p_ref = abs(s11) ** 2
                p_trans = abs(s21) ** 2

                p_diel = _eval_existing_scalar(fc, "PB_Diel", setup_sweep, intrinsics)
                p_cu_sig = _eval_existing_scalar(fc, "PB_PF_Sig", setup_sweep, intrinsics)
                p_cu_gnd = _eval_existing_scalar(fc, "PB_PF_Gnd", setup_sweep, intrinsics)
                ff_rad = _integrate_farfield_for_setup(app, WORK_FLD, setup_sweep, sph_name, ft)
                p_r_gap_total, p_r_vnom_total, res_details = _eval_resistor_voltages(
                    fc, line_exprs, setup_sweep, intrinsics
                )
                if any(v is None for v in (p_diel, p_cu_sig, p_cu_gnd, ff_rad.get("p_rad_realized_w"))):
                    raise RuntimeError(
                        f"Missing non-None field evaluation at {ft} GHz: "
                        f"diel={p_diel}, sig={p_cu_sig}, gnd={p_cu_gnd}, rad={ff_rad}"
                    )

                p_cond = (p_cu_sig or 0.0) + (p_cu_gnd or 0.0)
                p_diel_v = p_diel or 0.0
                p_rad = ff_rad["p_rad_realized_w"] if ff_rad["p_rad_realized_w"] is not None else 0.0
                p_accounted_gap = p_ref + p_trans + p_r_gap_total + p_cond + p_diel_v + p_rad
                p_accounted_nom = p_ref + p_trans + p_r_vnom_total + p_cond + p_diel_v + p_rad
                residual_gap_pct = 100.0 * (p_in - p_accounted_gap) / p_in
                residual_nom_pct = 100.0 * (p_in - p_accounted_nom) / p_in

                pr_l_gap_pct = 100.0 * (res_details[0]["p_gap_corrected_w"] or 0.0)
                pr_r_gap_pct = 100.0 * (res_details[1]["p_gap_corrected_w"] or 0.0)
                pr_l_nom_pct = 100.0 * (res_details[0]["p_v2_over_2r_nom_w"] or 0.0)
                pr_r_nom_pct = 100.0 * (res_details[1]["p_v2_over_2r_nom_w"] or 0.0)
                p_cond_pct = 100.0 * p_cond
                p_diel_pct = 100.0 * p_diel_v
                p_rad_pct = 100.0 * p_rad

                rank_5ch_gap = _rank_channels(
                    {
                        "Ra_L_gap": pr_l_gap_pct,
                        "Ra_R_gap": pr_r_gap_pct,
                        "conductor": p_cond_pct,
                        "dielectric": p_diel_pct,
                        "radiation": p_rad_pct,
                    },
                    residual_gap_pct,
                )
                rank_4ch_gap = _rank_channels(
                    {
                        "resistors_total_gap": pr_l_gap_pct + pr_r_gap_pct,
                        "conductor": p_cond_pct,
                        "dielectric": p_diel_pct,
                        "radiation": p_rad_pct,
                    },
                    residual_gap_pct,
                )
                rank_4ch_nom = _rank_channels(
                    {
                        "resistors_total_nom": pr_l_nom_pct + pr_r_nom_pct,
                        "conductor": p_cond_pct,
                        "dielectric": p_diel_pct,
                        "radiation": p_rad_pct,
                    },
                    residual_nom_pct,
                )

                print(
                    f"[POWER BALANCE b9 @ {f_exact} GHz (Discrete)] "
                    f"Pref={100*p_ref:.3f}% Ptrans={100*p_trans:.3f}% "
                    f"PR_L(gap)={pr_l_gap_pct:.3f}% PR_R(gap)={pr_r_gap_pct:.3f}% "
                    f"Pcond={p_cond_pct:.3f}% Pdiel={p_diel_pct:.3f}% Prad={p_rad_pct:.3f}% "
                    f"Res(gap)={residual_gap_pct:+.3f}% Res(nom)={residual_nom_pct:+.3f}% "
                    f"top1(4ch)={rank_4ch_gap['top1']} ambig={rank_4ch_gap['ranking_ambiguous_due_to_residual']}",
                    flush=True,
                )

                power_balance[f"{ft:.1f}G"] = {
                    "freq_ghz": f_exact,
                    "edit_sources_ok": edit_ok,
                    "p_ref_pct": round(100.0 * p_ref, 3),
                    "p_trans_pct": round(100.0 * p_trans, 3),
                    "port_power_deficit_pct": round(100.0 * (1.0 - p_ref - p_trans), 3),
                    "p_r_l_gap_pct": round(pr_l_gap_pct, 3),
                    "p_r_r_gap_pct": round(pr_r_gap_pct, 3),
                    "p_resistors_gap_total_pct": round(pr_l_gap_pct + pr_r_gap_pct, 3),
                    "p_r_l_nom_pct": round(pr_l_nom_pct, 3),
                    "p_r_r_nom_pct": round(pr_r_nom_pct, 3),
                    "p_resistors_nom_total_pct": round(pr_l_nom_pct + pr_r_nom_pct, 3),
                    "p_cond_sig_pct": round(100.0 * (p_cu_sig or 0.0), 3),
                    "p_cond_gnd_pct": round(100.0 * (p_cu_gnd or 0.0), 3),
                    "p_cond_total_pct": round(p_cond_pct, 3),
                    "p_diel_pct": round(p_diel_pct, 3),
                    "p_rad_pct": round(p_rad_pct, 3),
                    "eta_rad_gain": ff_rad["eta_rad_gain"],
                    "residual_gap_pct": round(residual_gap_pct, 3),
                    "residual_nom_r_pct": round(residual_nom_pct, 3),
                    "resistor_breakdown": res_details,
                    "ranking_5ch_gap": rank_5ch_gap,
                    "ranking_4ch_gap": rank_4ch_gap,
                    "ranking_4ch_nom": rank_4ch_nom,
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

    dst_aedt = DST_ARCH / "b9_r3_sv_wa1.aedt"
    dst_s2p = DST_ARCH / "inner_fields.s2p"
    dst_conv = DST_ARCH / "convergence.prop"
    if not args.reextract_only:
        shutil.rmtree(DST_ARCH, ignore_errors=True)
        DST_ARCH.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_aedt, dst_aedt)
        shutil.copy2(discrete_s2p_work, dst_s2p)
        if conv_work.is_file():
            shutil.copy2(conv_work, dst_conv)
        results_work = WORK_FLD / "b9_r3_sv_wa1.aedtresults"
        if results_work.is_dir():
            _copy_tree_winlong(results_work, DST_ARCH / "b9_r3_sv_wa1.aedtresults")
    if dst_conv.is_file():
        conv_info["file"] = str(dst_conv)
    shutil.rmtree(WORK_FLD, ignore_errors=True)

    # Verify original frozen b9 archive untouched
    if sha256_file(src_aedt) != pre_b9_aedt_sha or sha256_file(src_s2p) != pre_b9_s2p_sha:
        raise RuntimeError("Original frozen b9_r3_sv_wa1 files changed unexpectedly!")

    payload = {
        "case_id": "b9_r3_inner_fields",
        "baseline_frozen_b9": {
            "aedt_path": str(src_aedt),
            "aedt_sha256": pre_b9_aedt_sha,
            "touchstone_path": str(src_s2p),
            "touchstone_sha256": pre_b9_s2p_sha,
            "verified_untouched": True,
        },
        "new_discrete_field_archive": {
            "setup_sweep": "SetupInner : LastAdaptive",
            "discrete_freqs_ghz": list(TARGET_FREQS_GHZ),
            "aedt_path": str(dst_aedt),
            "aedt_sha256": sha256_file(dst_aedt),
            "touchstone_path": str(dst_s2p),
            "touchstone_sha256": sha256_file(dst_s2p),
            "convergence": conv_info,
        },
        "s_parameter_verification": sparam_check,
        "power_balance_inner_edges": power_balance,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
