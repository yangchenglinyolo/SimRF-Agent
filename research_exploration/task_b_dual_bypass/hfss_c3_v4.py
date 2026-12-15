"""Task B dual-bypass HFSS Turn 5: c3_v4 single authoritative solve on SetupMulti.

SetupMulti: multi-frequency adaptive 2.8 / 3.5 / 4.2 GHz, MaxDeltaS 0.01, 24 passes, 2 converged passes, SaveFields.
Sweep1 (Interpolating, 2-5 GHz, 301 pts) is attached to SetupMulti, so native.s2p (Sweep1), inner_fields.s2p
(LastAdaptive) and the 3D field power balance all come from the same converged mesh. Field integrals are evaluated in
the short ASCII work dir before AEDT is released.
Uses the same v4 builder as hfss_core3.py (only the setup creation and solve/export step are replaced).
Run: C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe hfss_c3_v4.py [--post-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_core3 as hc  # noqa: E402
import hfss_c3_v3_fields as hfld  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "c3_v4"
SETUP = "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
hc.set_case(CASE)
hc.SETUP_NAME = SETUP
ARCH = hc.ARCH
WORK = hc.WORK_ROOT / CASE
C3V3F = hc.OUT_BASE / "hfss_c3_v3_inner_fields"   # READ-ONLY
SM_JSON = hc.OUT_BASE / "turn5_space_mapping_c3_v4.json"


def configure_setup_multi(app, center_ghz=3.5, start_ghz=2.0, stop_ghz=5.0, points=301, max_passes=24, sweep_type="Interpolating", **_kw):
    setup = app.create_setup(name=SETUP, Frequency=f"{center_ghz}GHz", MaximumPasses=max_passes, MinimumConvergedPasses=2, MaxDeltaS=0.01)
    setup.props["SaveFields"] = True
    setup.enable_adaptive_setup_multifrequency(frequencies=[f"{f:g}GHz" for f in FREQS], max_delta_s=0.01)
    setup.props["MaximumPasses"] = max_passes
    setup.props["MinimumConvergedPasses"] = 2
    setup.update()
    sweep = app.create_linear_count_sweep(setup=SETUP, unit="GHz", start_frequency=start_ghz, stop_frequency=stop_ghz,
                                          num_of_freq_points=points, name="Sweep1", save_fields=False, sweep_type=sweep_type,
                                          interpolation_tol=0.5, interpolation_max_solutions=250)
    return setup, sweep


def solve_export_extract(app, run_dir: Path, touchstone_name: str, design_payload: dict, project_stem: str = "project", **_kw) -> dict:
    hf.assert_ascii_short_path(run_dir, max_len=200)
    project_path = run_dir / f"{project_stem}.aedt"
    sprops = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in dict(next(s for s in app.setups if s.name == SETUP).props).items()}
    hf.write_json(run_dir / "setupmulti_props.json", sprops)
    app.save_project(str(project_path))
    t0 = time.monotonic()
    ok = app.analyze_setup(SETUP, blocking=True, use_auto_settings=False, cores=4)
    t_ad = round(time.monotonic() - t0, 1)
    so = next((s for s in app.setups if s.name == SETUP), None)
    res = {"solved": bool(ok), "setup_solved_flag": bool(getattr(so, "is_solved", False)), "adaptive_s": t_ad}
    if not ok:
        hf._write_messages(app, run_dir / "solver_log.txt")
        raise RuntimeError("SetupMulti analyze failed")
    t1 = time.monotonic()
    sw_ok = app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4)
    res["sweep_solved"], res["sweep_s"] = bool(sw_ok), round(time.monotonic() - t1, 1)
    if not sw_ok:
        hf._write_messages(app, run_dir / "solver_log.txt")
        raise RuntimeError("Sweep1 failed")
    for fn, call in (("solver_profile.prof", lambda p: app.export_profile(SETUP, output_file=p)),
                     ("convergence.prop", lambda p: app.export_convergence(SETUP, output_file=p)),
                     ("mesh_stats.txt", lambda p: app.export_mesh_stats(SETUP, output_file=p))):
        try:
            call(str(run_dir / fn))
        except Exception as exc:
            res[f"{fn}_error"] = f"{type(exc).__name__}: {exc}"
    hf._write_messages(app, run_dir / "solver_log.txt")
    exp = {"setup": SETUP, "renormalization": True, "impedance": 50}
    tsn = run_dir / touchstone_name
    if not app.export_touchstone(sweep="Sweep1", output_file=str(tsn), **exp) or not tsn.is_file():
        raise RuntimeError("Sweep1 touchstone export failed")
    tsi = run_dir / "inner_fields.s2p"
    if not app.export_touchstone(sweep="LastAdaptive", output_file=str(tsi), **exp) or not tsi.is_file():
        raise RuntimeError("LastAdaptive touchstone export failed")
    app.save_project(str(project_path))
    res["touchstone_sha256"] = hf.sha256_file(tsn)
    res["project_sha256"] = hf.sha256_file(project_path)
    res["design_payload"] = design_payload
    hf.write_json(run_dir / "design_variables.json", design_payload)
    (run_dir / "touchstone_sha256.txt").write_text(f"{res['touchstone_sha256']}  {touchstone_name}\n", encoding="utf-8")
    hf.write_json(run_dir / "run_summary.json", res)
    # 3D field power balance on the same mesh, in the short work dir, before AEDT is released (project not re-saved)
    try:
        preflight = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
        pb = hfld.extract(app, parse_touchstone(tsi, n_ports=2), preflight, setup_sweep=f"{SETUP} : LastAdaptive", work=run_dir)
        hf.write_json(run_dir / "power_balance_raw.json", pb)
    except Exception as exc:  # keep the solve; record the failure
        hf.write_json(run_dir / "power_balance_raw.json", {"error": f"{type(exc).__name__}: {exc}"})
    return res


def solve() -> None:
    hc.pv4.hf.configure_setup = configure_setup_multi
    hc.pv4.hf.solve_and_export = solve_export_extract
    hc.solve()   # builds via the v4 builder, archives, writes evidence.json via hc.report()
    for fn in ("inner_fields.s2p", "power_balance_raw.json", "setupmulti_props.json", "ff_inner_2p8.csv", "ff_inner_3p5.csv", "ff_inner_4p2.csv"):
        if (WORK / fn).is_file():
            shutil.copy2(WORK / fn, ARCH / fn)


def _sp(S) -> dict[str, float]:
    st = hfld._s_point_stats(np.asarray(S))
    st["a1_pct"] = round(float(100 * (1 - abs(S[0, 0]) ** 2 - abs(S[1, 0]) ** 2)), 3)
    st["a2_pct"] = round(float(100 * (1 - abs(S[1, 1]) ** 2 - abs(S[0, 1]) ** 2)), 3)
    return st


def post() -> None:
    hc.report()
    ev_p = ARCH / "evidence.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    tn = parse_touchstone(ARCH / "native.s2p", n_ports=2)
    ti = parse_touchstone(ARCH / "inner_fields.s2p", n_ports=2)
    t3 = parse_touchstone(C3V3F / "inner_fields.s2p", n_ports=2)
    fn_, fi_, f3_ = (np.asarray(t["freqs_ghz"], float) for t in (tn, ti, t3))
    xc = {}
    for ft in FREQS:
        a, b, c = int(np.argmin(abs(fn_ - ft))), int(np.argmin(abs(fi_ - ft))), int(np.argmin(abs(f3_ - ft)))
        sa, sb, sc = _sp(tn["S"][a]), _sp(ti["S"][b]), _sp(t3["S"][c])
        xc[f"{ft:.1f}G"] = {"c3_v4_SetupMulti_Sweep1": sa, "c3_v4_SetupMulti_LastAdaptive": sb,
                            "delta_lastadaptive_minus_sweep1": {k: round(sb[k] - sa[k], 3) for k in sa},
                            "c3_v3_inner_fields_LastAdaptive": sc, "delta_c3_v4_minus_c3_v3_inner (LastAdaptive)": {k: round(sb[k] - sc[k], 3) for k in sb}}
    ev["inner_fields_touchstone"] = {"path": str(ARCH / "inner_fields.s2p"), "sha256": sha256_file(ARCH / "inner_fields.s2p"), "source": f"{SETUP} : LastAdaptive"}
    ev["same_mesh_cross_check"] = xc
    ev["c3_v3_inner_fields_reference"] = {"aedt_path": str(C3V3F / "c3_v3_inner_fields.aedt"), "aedt_sha256": sha256_file(C3V3F / "c3_v3_inner_fields.aedt"),
                                          "touchstone_path": str(C3V3F / "inner_fields.s2p"), "touchstone_sha256": sha256_file(C3V3F / "inner_fields.s2p")}
    sm = json.loads(SM_JSON.read_text(encoding="utf-8"))
    ev["circuit_reference_not_hfss"] = {"label": hc.STATUS, "circuit_level_prediction_unverified_by_hfss": True, "file": str(SM_JSON),
                                        "method": sm["method"], "fitted_offsets_mm": sm["fitted_offsets_mm"], "calibration_check": sm["calibration_check"],
                                        "prediction_input_mapped": sm["c3_v4_surrogate_prediction_input_mapped"],
                                        "prediction_dense_points_anchored": sm["c3_v4_prediction_dense_points_anchored_to_hfss_c3_v3_inner"],
                                        "robustness": sm["robustness"]}
    ev["setup"]["note"] = "native.s2p (Sweep1) and inner_fields.s2p (LastAdaptive) share the converged SetupMulti mesh."
    ev_p.write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    # power balance
    pb = json.loads((ARCH / "power_balance_raw.json").read_text(encoding="utf-8"))
    if "error" in pb:
        print("POWER BALANCE ERROR:", pb["error"])
        return
    p3 = json.loads((C3V3F / "c3_v3_power_balance.json").read_text(encoding="utf-8"))["power_balance"]
    b9e = json.loads(hfld.B9_EDGE.read_text(encoding="utf-8"))["power_balance_inner_edges"]
    b9p = json.loads(hfld.B9_PB.read_text(encoding="utf-8"))["b9_power_balance_by_freq"]
    b9 = {"P1_inc_2.8G": b9e["2.8G"], "P1_inc_3.5G": b9p["3.5G"], "P1_inc_4.2G": b9e["4.2G"]}
    ck = ["p_ref_pct", "p_trans_pct", "p_resistors_L_pct", "p_resistors_R_pct", "p_resistors_gap_total_pct", "p_cond_pct", "p_diel_pct", "p_rad_pct", "total_sum_pct", "conservation_residual_pct"]
    bk = {"p_resistors_L_pct": "p_r_l_gap_pct", "p_resistors_R_pct": "p_r_r_gap_pct", "p_cond_pct": "p_cond_total_pct"}
    cmp = {}
    for key in pb:
        rows = {}
        for c in ck:
            b = b9.get(key)
            bv = None
            if b is not None:
                if c == "conservation_residual_pct":
                    bv = b.get("residual_gap_pct", b.get("residual_pct"))
                elif c == "total_sum_pct":
                    bv = round(b["p_ref_pct"] + b["p_trans_pct"] + b["p_resistors_gap_total_pct"] + b["p_cond_total_pct"] + b["p_diel_pct"] + b["p_rad_pct"], 3)
                else:
                    bv = b.get(bk.get(c, c))
            rows[c] = {"c3_v4": pb[key][c], "c3_v3_inner_fields": p3.get(key, {}).get(c), "b9": bv,
                       "delta_v4_minus_v3": None if p3.get(key) is None else round(pb[key][c] - p3[key][c], 3)}
        cmp[key] = rows
    conv = ev["convergence"]
    out = {"case_id": CASE, "status_note": "HFSS 2026.1 fields + Touchstone of the same SetupMulti solve only.",
           "aedt_path": ev["model_path"], "aedt_sha256": ev["model_sha256"], "native_s2p": ev["touchstone_path"], "native_s2p_sha256": ev["touchstone_sha256"],
           "inner_fields_s2p": str(ARCH / "inner_fields.s2p"), "inner_fields_s2p_sha256": sha256_file(ARCH / "inner_fields.s2p"),
           "setup_sweep": f"{SETUP} : LastAdaptive", "convergence": conv, "method": "identical to hfss_c3_v3_inner_fields/c3_v3_power_balance.json (method block)",
           "power_balance": pb, "comparison": cmp,
           "references": {"c3_v3_inner_fields": str(C3V3F / "c3_v3_power_balance.json"), "b9_2p8_4p2": str(hfld.B9_EDGE), "b9_3p5": str(hfld.B9_PB) + " (b9 Setup1 multi-freq 2.4/3.5/4.6)"}}
    (ARCH / "c3_v4_power_balance.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    plot_pb(pb, p3, b9)
    print(json.dumps({"xc": {k: {"sweep1": {q: v["c3_v4_SetupMulti_Sweep1"][q] for q in ("s11_db", "s21_db", "il_db")},
                                 "lastadaptive": {q: v["c3_v4_SetupMulti_LastAdaptive"][q] for q in ("s11_db", "s21_db", "il_db")}} for k, v in xc.items()}}, indent=1))


def plot_pb(pb, p3, b9) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["P_ref", "P_trans", "P_R_L", "P_R_R", "P_cond", "P_diel", "P_rad", "residual"]
    ck = ["p_ref_pct", "p_trans_pct", "p_resistors_L_pct", "p_resistors_R_pct", "p_cond_pct", "p_diel_pct", "p_rad_pct", "conservation_residual_pct"]
    bk = ["p_ref_pct", "p_trans_pct", "p_r_l_gap_pct", "p_r_r_gap_pct", "p_cond_total_pct", "p_diel_pct", "p_rad_pct", None]
    keys = ["P1_inc_2.8G", "P1_inc_3.5G", "P2_inc_3.5G", "P1_inc_4.2G"]
    fig, axs = plt.subplots(1, 4, figsize=(24, 6.5))
    x = np.arange(len(labels))
    for ax, k in zip(axs, keys):
        v4 = [pb[k][q] for q in ck]
        v3 = [p3[k][q] for q in ck] if k in p3 else [0] * len(ck)
        b = b9.get(k)
        vb = [(b.get(q) if q else b.get("residual_gap_pct", b.get("residual_pct"))) for q in bk] if b else None
        w = 0.27
        ax.bar(x - w, v4, w, label="c3_v4 (SetupMulti)", color="C0")
        ax.bar(x, v3, w, label="c3_v3_inner_fields", color="C2")
        if vb:
            ax.bar(x + w, [v or 0 for v in vb], w, label="b9_r3_sv_wa1", color="C1")
        for xi, v in zip(x, v4):
            ax.text(xi - w, max(v, 0) + 1, f"{v:.1f}", ha="center", fontsize=7, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45); ax.set_ylim(-5, 110); ax.axhline(0, color="k", lw=0.6)
        ax.grid(axis="y", alpha=0.3); ax.set_ylabel("% of incident power"); ax.legend(fontsize=8)
        ax.set_title(k.replace("_inc_", " incident, ").replace("G", " GHz") + ("" if vb else " (no b9 reference)"), fontsize=10)
    fig.suptitle("HFSS 2026.1 3D field power balance: c3_v4 vs c3_v3_inner_fields vs b9_r3_sv_wa1 (fields + Touchstone only)")
    fig.tight_layout(); fig.savefig(ARCH / "c3_v4_power_balance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    a = ap.parse_args()
    if not a.post_only:
        solve()
    post()