"""Task B dual-bypass HFSS Turn 4: c3_v3 multi-frequency adaptive cross-check + 3D field power balance.

Replicates the field pipeline of research_exploration/hfss_r3_b9_inner_edge_fields.py (read-only reference):
same Fields Calculator expressions (VolumeLossDensity on Substrate, power_flow on SignalCopper / Ground,
voltage_line strips across each 0805 RLC sheet with the 1.0/1.2 gap correction, RealizedGainTotal sphere integral).
One difference is forced by geometry: c3_v3 RLC sheets carry current along X, so the voltage strips run along X.

- Copies the untouched hfss_c3_v3/c3_v3.aedt into D:\\Users\\admin\\Desktop\\com\\srf\\rexp\\tb_bp\\c3_v3_fld.
- Adds SetupInner: multi-frequency adaptive [2.8, 3.5, 4.2] GHz, MaxDeltaS 0.01, 24 passes, 2 converged, SaveFields.
- Solves ONLY SetupInner (one solve), exports inner_fields.s2p from SetupInner : LastAdaptive.
- Power balance with P1 incident (P2 matched) at 2.8 / 3.5 / 4.2 GHz and P2 incident at 3.5 GHz.
Run with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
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

from rf_agent.evidence_reliability import _parse_convergence, parse_touchstone, sha256_file  # noqa: E402
from research_exploration.hfss_power_balance import _copy_tree_winlong, _vol_loss_expr  # noqa: E402
from research_exploration.hfss_r3_b9_field_audit import _eval_existing_scalar, _eval_resistor_voltages  # noqa: E402
from research_exploration.hfss_r3_b9_inner_edge_fields import _integrate_farfield_for_setup, _rank_channels, _s_point_stats  # noqa: E402

BASE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
SRC = BASE / "hfss_c3_v3"                                   # READ-ONLY
DST = BASE / "hfss_c3_v3_inner_fields"
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\c3_v3_fld")
NAME = "c3_v3_inner_fields"
B9_EDGE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_inner_edge_power_balance.json"      # READ-ONLY
B9_PB = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_passband_power_balance.json"          # READ-ONLY
FREQS = (2.8, 3.5, 4.2)
MAX_DS, MAX_PASSES = 0.01, 24
SETUP_SWEEP = "SetupInner : LastAdaptive"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def conv_history(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*(\d+)\|\s*(\d+)\|\s*([0-9.eE+-]+|N/A)\|", ln)
        if m:
            rows.append({"pass": int(m.group(1)), "solved_elements": int(m.group(2)),
                         "max_mag_delta_s": None if m.group(3) == "N/A" else float(m.group(3))})
    return rows


def conv_record(path: Path) -> dict[str, Any]:
    c = _parse_convergence(path)
    c["gate_limit"] = MAX_DS
    c["gate_passed"] = bool(c["converged"] and c["delta_s"] is not None and c["delta_s"] <= MAX_DS + 1e-12
                            and (c["consecutive"] or 0) >= 2)
    c["history"] = conv_history(path)
    return c


def extract(app, ts_disc, preflight, setup_sweep: str | None = None, work: Path | None = None) -> dict[str, Any]:
    SETUP_SWEEP_ = setup_sweep or SETUP_SWEEP
    WORK_ = work or WORK
    fc = app.post.fields_calculator
    fc.add_expression(_vol_loss_expr("PB_Diel", "Substrate"), "Substrate", name="PB_Diel")
    fc.add_expression("power_flow", "SignalCopper", name="PB_PF_Sig")
    fc.add_expression("power_flow", "Ground", name="PB_PF_Gnd")
    cu_z = float(preflight["substrate"]["copper_thickness_mm"])
    line_exprs = []
    for idx, rrec in enumerate(preflight["resistors"]):
        x0, y0, x1, y1 = (float(v) for v in rrec["bounds_mm"])
        r_nom = float(rrec["resistance_ohm"])
        l_sheet = abs(x1 - x0)                      # current along X (c3_v3)
        l_gap = 1.0 if abs(l_sheet - 1.2) < 1e-3 else l_sheet
        r_gap_eff = r_nom * l_gap / l_sheet
        names = []
        k = 5
        for ks in range(k):
            yk = y0 + (ks + 0.5) * abs(y1 - y0) / k
            ln, en = f"PB_VL_{idx}_{ks}", f"PB_V_{idx}_{ks}"
            app.modeler.create_polyline([[x0, yk, cu_z], [x1, yk, cu_z]], name=ln, non_model=True)
            if fc.add_expression("voltage_line", ln, name=en):
                names.append(en)
        line_exprs.append((idx, {"name": rrec["name"], "r_nom": r_nom, "r_gap_eff": r_gap_eff}, names))
    sph = "InfSphInner"
    try:
        app.insert_infinite_sphere(definition="Theta-Phi", phi_start=0, phi_stop=360, phi_step=5,
                                   theta_start=0, theta_stop=180, theta_step=5, name=sph)
    except Exception:
        pass
    exc = list(app.excitation_names)
    f_arr = np.asarray(ts_disc["freqs_ghz"], float)
    out: dict[str, Any] = {}
    runs = [("P1", ft) for ft in FREQS] + [("P2", 3.5)]
    cur_src = None
    for port, ft in runs:
        if cur_src != port:
            src = {ex: (("1W", "0deg") if str(ex).startswith(port) else ("0W", "0deg")) for ex in exc}
            edit_ok = bool(app.edit_sources(src))
            cur_src = port
        i = int(np.argmin(abs(f_arr - ft)))
        S = np.asarray(ts_disc["S"][i])
        if port == "P1":
            s_ref, s_tr = complex(S[0, 0]), complex(S[1, 0])
        else:
            s_ref, s_tr = complex(S[1, 1]), complex(S[0, 1])
        p_ref, p_tr = abs(s_ref) ** 2, abs(s_tr) ** 2
        intr = {"Freq": f"{ft:g}GHz"}
        p_diel = _eval_existing_scalar(fc, "PB_Diel", SETUP_SWEEP_, intr)
        p_sig = _eval_existing_scalar(fc, "PB_PF_Sig", SETUP_SWEEP_, intr)
        p_gnd = _eval_existing_scalar(fc, "PB_PF_Gnd", SETUP_SWEEP_, intr)
        ff = _integrate_farfield_for_setup(app, WORK_, SETUP_SWEEP_, sph, ft)
        p_gap, p_nom, rd = _eval_resistor_voltages(fc, line_exprs, SETUP_SWEEP_, intr)
        missing = [k for k, v in {"diel": p_diel, "sig": p_sig, "gnd": p_gnd, "rad": ff.get("p_rad_realized_w")}.items() if v is None]
        p_cond = (p_sig or 0.0) + (p_gnd or 0.0)
        p_rad = ff.get("p_rad_realized_w") or 0.0
        p_d = p_diel or 0.0
        tot_gap = p_ref + p_tr + p_gap + p_cond + p_d + p_rad
        tot_nom = p_ref + p_tr + p_nom + p_cond + p_d + p_rad
        prl, prr = 100 * (rd[0]["p_gap_corrected_w"] or 0.0), 100 * (rd[1]["p_gap_corrected_w"] or 0.0)
        res_gap = 100 * (1 - tot_gap)
        key = f"{port}_inc_{ft:.1f}G"
        out[key] = {
            "incident_port": port, "freq_ghz": float(f_arr[i]), "edit_sources_ok": edit_ok, "missing_field_values": missing,
            "p_ref_pct": round(100 * p_ref, 3), "p_trans_pct": round(100 * p_tr, 3), "port_power_deficit_pct": round(100 * (1 - p_ref - p_tr), 3),
            "p_resistors_L_pct": round(prl, 3), "p_resistors_R_pct": round(prr, 3), "p_resistors_gap_total_pct": round(prl + prr, 3),
            "p_resistors_nom_total_pct": round(100 * p_nom, 3),
            "p_cond_sig_pct": round(100 * (p_sig or 0.0), 3), "p_cond_gnd_pct": round(100 * (p_gnd or 0.0), 3), "p_cond_pct": round(100 * p_cond, 3),
            "p_diel_pct": round(100 * p_d, 3), "p_rad_pct": round(100 * p_rad, 3), "eta_rad_gain": ff.get("eta_rad_gain"),
            "total_sum_pct": round(100 * tot_gap, 3), "conservation_residual_pct": round(res_gap, 3),
            "total_sum_nom_r_pct": round(100 * tot_nom, 3), "conservation_residual_nom_r_pct": round(100 * (1 - tot_nom), 3),
            "resistor_breakdown": rd,
            "ranking_4ch_gap": _rank_channels({"resistors_total_gap": prl + prr, "conductor": 100 * p_cond, "dielectric": 100 * p_d, "radiation": 100 * p_rad}, res_gap),
        }
        print(f"[PB {key}] ref={100*p_ref:.3f} tr={100*p_tr:.3f} RL={prl:.3f} RR={prr:.3f} cond={100*p_cond:.3f} diel={100*p_d:.3f} rad={100*p_rad:.3f} res={res_gap:+.3f} missing={missing}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reextract-only", action="store_true")
    a = ap.parse_args()
    src_aedt, src_s2p = SRC / "c3_v3.aedt", SRC / "native.s2p"
    sha0 = {"aedt": sha256_file(src_aedt), "s2p": sha256_file(src_s2p)}
    preflight = json.loads((SRC / "preflight.json").read_text(encoding="utf-8-sig"))
    if not str(WORK).isascii() or len(str(WORK)) > 200:
        raise ValueError(WORK)
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True, exist_ok=True)
    staged = WORK / f"{NAME}.aedt"
    s2p_w, conv_w = WORK / "inner_fields.s2p", WORK / "convergence.prop"
    if a.reextract_only:
        from tools.hfss.hfss_common import long_path
        for fn in (f"{NAME}.aedt", "inner_fields.s2p", "convergence.prop"):
            shutil.copy2(DST / fn, WORK / fn)
        shutil.copytree(long_path(DST / f"{NAME}.aedtresults"), long_path(WORK / f"{NAME}.aedtresults"))
    else:
        shutil.copy2(src_aedt, staged)
    from ansys.aedt.core import Desktop, Hfss
    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    app = None
    pb: dict[str, Any] = {}
    solve_s = None
    t0u = utc()
    try:
        app = Hfss(project=str(staged), version="2026.1", non_graphical=True, new_desktop=False, close_on_exit=False, remove_lock=True)
        if not a.reextract_only:
            setup = app.create_setup(name="SetupInner")
            setup.props["MaxDeltaS"] = MAX_DS
            setup.props["MaximumPasses"] = MAX_PASSES
            setup.props["MinimumConvergedPasses"] = 2
            setup.props["SaveFields"] = True
            setup.enable_adaptive_setup_multifrequency(frequencies=[f"{f:g}GHz" for f in FREQS], max_delta_s=MAX_DS)
            setup.props["MaximumPasses"] = MAX_PASSES
            setup.update()
            setup_props_snapshot = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in dict(setup.props).items()}
            (WORK / "setupinner_props.json").write_text(json.dumps(setup_props_snapshot, indent=1, default=str), encoding="utf-8")
            t0 = time.monotonic()
            ok = app.analyze_setup("SetupInner", blocking=True, use_auto_settings=False, cores=4, tasks=1)
            solve_s = round(time.monotonic() - t0, 1)
            print(f"[SOLVE] SetupInner ok={ok} in {solve_s}s", flush=True)
            if not ok:
                raise RuntimeError("SetupInner solve failed")
            app.save_project()
            app.export_convergence("SetupInner", output_file=str(conv_w))
            if not app.export_touchstone(setup="SetupInner", sweep="LastAdaptive", output_file=str(s2p_w)) or not s2p_w.is_file():
                raise RuntimeError("LastAdaptive touchstone export failed")
        ts_disc = parse_touchstone(s2p_w, n_ports=2)
        pb = extract(app, ts_disc, preflight)
    finally:
        try:
            if app is not None:
                app.release_desktop(close_projects=True, close_desktop=True)
            else:
                desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass
    DST.mkdir(parents=True, exist_ok=True)
    if not a.reextract_only:
        for fn in (f"{NAME}.aedt", "inner_fields.s2p", "convergence.prop", "setupinner_props.json"):
            if (WORK / fn).is_file():
                shutil.copy2(WORK / fn, DST / fn)
        res_dir = WORK / f"{NAME}.aedtresults"
        if res_dir.is_dir():
            from tools.hfss.hfss_common import long_path
            shutil.rmtree(long_path(DST / res_dir.name), ignore_errors=True)
            shutil.copytree(long_path(res_dir), long_path(DST / res_dir.name), ignore=shutil.ignore_patterns("*.semaphore", "*.lock", "*.lck"))
        (DST / "solve_run.json").write_text(json.dumps({"start_utc": t0u, "end_utc": utc(), "setupinner_solve_s": solve_s, "work_dir": str(WORK)}, indent=1), encoding="utf-8")
    (DST / "power_balance_raw.json").write_text(json.dumps(pb, indent=1, default=str), encoding="utf-8")
    shutil.rmtree(WORK, ignore_errors=True)
    if sha256_file(src_aedt) != sha0["aedt"] or sha256_file(src_s2p) != sha0["s2p"]:
        raise RuntimeError("hfss_c3_v3 source files changed!")
    return report(pb, sha0)


def report(pb=None, sha0=None) -> int:
    if pb is None:
        pb = json.loads((DST / "power_balance_raw.json").read_text(encoding="utf-8"))
    src_aedt, src_s2p = SRC / "c3_v3.aedt", SRC / "native.s2p"
    sha0 = sha0 or {"aedt": sha256_file(src_aedt), "s2p": sha256_file(src_s2p)}
    conv = conv_record(DST / "convergence.prop")
    ts_o = parse_touchstone(src_s2p, n_ports=2)
    ts_d = parse_touchstone(DST / "inner_fields.s2p", n_ports=2)
    fo, fd = np.asarray(ts_o["freqs_ghz"], float), np.asarray(ts_d["freqs_ghz"], float)
    scheck = {}
    for ft in FREQS:
        io, idd = int(np.argmin(abs(fo - ft))), int(np.argmin(abs(fd - ft)))
        so, sd = _s_point_stats(np.asarray(ts_o["S"][io])), _s_point_stats(np.asarray(ts_d["S"][idd]))
        a1o = 100 * (1 - abs(ts_o["S"][io][0, 0]) ** 2 - abs(ts_o["S"][io][1, 0]) ** 2)
        a1d = 100 * (1 - abs(ts_d["S"][idd][0, 0]) ** 2 - abs(ts_d["S"][idd][1, 0]) ** 2)
        so["a1_pct"], sd["a1_pct"] = round(float(a1o), 3), round(float(a1d), 3)
        scheck[f"{ft:.1f}G"] = {"freq_native_ghz": float(fo[io]), "freq_inner_ghz": float(fd[idd]),
                                "c3_v3_native_s2p_Setup1_Sweep1": so, "inner_fields_s2p_SetupInner_LastAdaptive": sd,
                                "delta_inner_minus_native": {k: round(sd[k] - so[k], 3) for k in so}}
    b9e = json.loads(B9_EDGE.read_text(encoding="utf-8"))
    b9p = json.loads(B9_PB.read_text(encoding="utf-8"))
    b9 = {"2.8G": b9e["power_balance_inner_edges"]["2.8G"], "4.2G": b9e["power_balance_inner_edges"]["4.2G"], "3.5G": b9p["b9_power_balance_by_freq"]["3.5G"]}
    b9s = {"2.8G": b9e["s_parameter_verification"]["2.8G"]["new_discrete"], "4.2G": b9e["s_parameter_verification"]["4.2G"]["new_discrete"]}
    chans = [("p_ref_pct", "p_ref_pct"), ("p_trans_pct", "p_trans_pct"), ("p_resistors_L_pct", "p_r_l_gap_pct"), ("p_resistors_R_pct", "p_r_r_gap_pct"),
             ("p_resistors_gap_total_pct", "p_resistors_gap_total_pct"), ("p_cond_pct", "p_cond_total_pct"), ("p_diel_pct", "p_diel_pct"),
             ("p_rad_pct", "p_rad_pct"), ("conservation_residual_pct", None)]
    table = {}
    for ft in FREQS:
        k = f"{ft:.1f}G"
        c = pb[f"P1_inc_{k}"]
        b = b9[k]
        rows = {}
        for ck, bk in chans:
            bv = b.get(bk) if bk else b.get("residual_gap_pct", b.get("residual_pct"))
            rows[ck] = {"c3_v3": c[ck], "b9": bv, "delta_c3_minus_b9": None if bv is None else round(c[ck] - bv, 3)}
        rows["total_sum_pct"] = {"c3_v3": c["total_sum_pct"], "b9": None if b.get("p_resistors_gap_total_pct") is None else round(
            b["p_ref_pct"] + b["p_trans_pct"] + b["p_resistors_gap_total_pct"] + b["p_cond_total_pct"] + b["p_diel_pct"] + b["p_rad_pct"], 3)}
        sd = scheck[k]["inner_fields_s2p_SetupInner_LastAdaptive"]
        bs = b9s.get(k)
        srows = {q: {"c3_v3": sd[q], "b9": (bs or {}).get(q)} for q in ("s11_db", "s22_db", "s21_db", "il_db", "ml1_db", "dl1_db")}
        table[k] = {"b9_source": str(B9_EDGE) if k != "3.5G" else str(B9_PB) + " (b9 Setup1 multi-freq 2.4/3.5/4.6 GHz LastAdaptive; b9 S-params at 3.5 GHz not stored in that file)",
                    "power_channels": rows, "s_params": srows}
    out = {
        "case_id": NAME, "status_note": "All values from HFSS 2026.1 full-wave fields and Touchstone of the same solve (SetupInner).",
        "source_c3_v3": {"aedt_path": str(src_aedt), "aedt_sha256": sha0["aedt"], "touchstone_path": str(src_s2p), "touchstone_sha256": sha0["s2p"], "verified_untouched": True},
        "field_archive": {"aedt_path": str(DST / f"{NAME}.aedt"), "aedt_sha256": sha256_file(DST / f"{NAME}.aedt"),
                          "touchstone_path": str(DST / "inner_fields.s2p"), "touchstone_sha256": sha256_file(DST / "inner_fields.s2p"),
                          "setup": {"name": "SetupInner", "multi_frequency_adaptive_ghz": list(FREQS), "MaxDeltaS": MAX_DS, "MaximumPasses": MAX_PASSES,
                                    "MinimumConvergedPasses": 2, "SaveFields": True, "setup_sweep": SETUP_SWEEP},
                          "convergence": conv},
        "method": {"reference_pipeline": "research_exploration/hfss_r3_b9_inner_edge_fields.py (read-only)",
                   "excitation": "1 W incident at the driven port, other port matched (edit_sources 1W/0W)",
                   "P_ref/P_trans": "|S_ii|^2, |S_ji|^2 from inner_fields.s2p", "P_resistors": "0.5*mean|V|^2/R_gap_eff, V = voltage_line on 5 strips along X across each RLC sheet, R_gap_eff = R*1.0/1.2",
                   "P_cond": "power_flow into SignalCopper + Ground (Ground includes vias)", "P_diel": "integral of VolumeLossDensity over Substrate",
                   "P_rad": "RealizedGainTotal integrated over the sphere / 4pi (5 deg grid)",
                   "residual": "100 - (P_ref + P_trans + P_R_L + P_R_R + P_cond + P_diel + P_rad), in % of incident power"},
        "s_parameter_cross_check": scheck,
        "power_balance": pb,
        "comparison_vs_b9": table,
        "written_utc": utc(),
    }
    (DST / "c3_v3_power_balance.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    plot(pb, b9)
    print(json.dumps({"conv": {k: conv[k] for k in ("passes", "delta_s", "converged", "gate_passed")}, "scheck": {k: v["delta_inner_minus_native"] for k, v in scheck.items()}}, indent=1))
    return 0


def plot(pb, b9) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["P_ref", "P_trans", "P_R_L", "P_R_R", "P_cond", "P_diel", "P_rad", "residual"]
    ck = ["p_ref_pct", "p_trans_pct", "p_resistors_L_pct", "p_resistors_R_pct", "p_cond_pct", "p_diel_pct", "p_rad_pct", "conservation_residual_pct"]
    bk = ["p_ref_pct", "p_trans_pct", "p_r_l_gap_pct", "p_r_r_gap_pct", "p_cond_total_pct", "p_diel_pct", "p_rad_pct", None]
    fig, axs = plt.subplots(1, 4, figsize=(22, 6.5))
    for ax, ft in zip(axs, FREQS):
        k = f"{ft:.1f}G"
        c, b = pb[f"P1_inc_{k}"], b9[k]
        cv = [c[q] for q in ck]
        bv = [b.get(q) if q else b.get("residual_gap_pct", b.get("residual_pct")) for q in bk]
        x = np.arange(len(labels))
        r1 = ax.bar(x - 0.2, cv, 0.4, label="c3_v3 (SetupInner)", color="C0")
        r2 = ax.bar(x + 0.2, [v if v is not None else 0 for v in bv], 0.4, label="b9_r3_sv_wa1", color="C1")
        for rr, vals in ((r1, cv), (r2, bv)):
            for rect, v in zip(rr, vals):
                if v is not None:
                    ax.text(rect.get_x() + rect.get_width() / 2, max(v, 0) + 1, f"{v:.1f}", ha="center", fontsize=7, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45); ax.set_ylim(min(-5, min(cv) - 3), 110)
        ax.axhline(0, color="k", lw=0.6); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"P1 incident, {ft} GHz" + (" (b9: Setup1 2.4/3.5/4.6)" if ft == 3.5 else " (b9: SetupInner)"), fontsize=10)
        ax.set_ylabel("% of incident power")
        ax.legend(fontsize=8)
    ax = axs[3]
    p1, p2 = pb["P1_inc_3.5G"], pb["P2_inc_3.5G"]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [p1[q] for q in ck], 0.4, label="c3_v3 P1 incident", color="C0")
    ax.bar(x + 0.2, [p2[q] for q in ck], 0.4, label="c3_v3 P2 incident", color="C2")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45); ax.set_ylim(-5, 110); ax.axhline(0, color="k", lw=0.6); ax.grid(axis="y", alpha=0.3)
    ax.set_title("c3_v3 bidirectional check, 3.5 GHz", fontsize=10); ax.legend(fontsize=8)
    fig.suptitle("HFSS 2026.1 3D field power balance: c3_v3 vs frozen b9_r3_sv_wa1 (fields + Touchstone only)")
    fig.tight_layout(); fig.savefig(DST / "c3_v3_vs_b9_power_balance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        raise SystemExit(report())
    raise SystemExit(main())