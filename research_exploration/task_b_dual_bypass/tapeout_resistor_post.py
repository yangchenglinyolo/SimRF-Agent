"""Turn 1 post-processing: linear 4-port HFSS S-parameter termination sweep (candidate screening; final selected physical part
to be directly verified in 2-port HFSS in Turn 2). Input: tapeout_resistor_audit/c3_v4_dStub2_4p.s4p (ports P1, P2, P3_RaL, P4_RaR).
S_2p = See + Sei G (I - Sii G)^-1 Sie, G = diag(gamma_3, gamma_4), gamma = (Z_L - 50)/(Z_L + 50).
Electrical acceptance claims are NOT made from these numbers (AGENTS.md section 1)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402

LABEL = ("linear 4-port HFSS S-parameter termination sweep (candidate screening; final selected physical part to be directly "
         "verified in 2-port HFSS in Turn 2)")
OUT = ROOT / "runs/rf_agent/research_exp/task_b_dual_bypass/tapeout_resistor_audit"
SRC = ROOT / "runs/rf_agent/research_exp/task_b_dual_bypass/hfss_c3_v4_dStub2"
B9 = ROOT / "runs/rf_agent/research_exp/task_b_r3/b9_r3_sv_wa1"
Z0 = 50.0
E96 = [100, 102, 105, 107, 110, 113, 115, 118, 121, 124, 127, 130, 133, 137, 140, 143, 147, 150]
E24 = [100, 110, 120, 130, 150]
USER_LIST = [110, 113, 115, 118, 120, 121, 124, 127, 130, 133, 137, 140, 143, 147, 150]
LS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
CP = [0.0, 0.03, 0.05, 0.08, 0.12]


def zl(f_ghz, R, ls_nh=0.0, cp_pf=0.0, topo="A"):
    w = 2 * np.pi * f_ghz * 1e9
    zs = R + 1j * w * ls_nh * 1e-9
    if topo == "A":     # (R + jwLs) || Cp
        return zs if cp_pf == 0 else 1.0 / (1.0 / zs + 1j * w * cp_pf * 1e-12)
    zr = R if cp_pf == 0 else 1.0 / (1.0 / R + 1j * w * cp_pf * 1e-12)   # B: jwLs + (R || Cp)
    return zr + 1j * w * ls_nh * 1e-9


def terminate(S4, g3, g4):
    See, Sei, Sie, Sii = S4[:, :2, :2], S4[:, :2, 2:], S4[:, 2:, :2], S4[:, 2:, 2:]
    n = S4.shape[0]
    G = np.zeros((n, 2, 2), complex)
    G[:, 0, 0], G[:, 1, 1] = g3, g4
    M = np.linalg.inv(np.eye(2)[None] - Sii @ G)
    S2 = See + Sei @ G @ M @ Sie
    bi = M @ Sie                       # internal outgoing waves for a_e = unit vectors (columns)
    return S2, bi


def metrics(f, S2, bi=None, g=None):
    db = lambda z: 20 * np.log10(np.maximum(np.abs(z), 1e-15))
    s11, s21, s12, s22 = S2[:, 0, 0], S2[:, 1, 0], S2[:, 0, 1], S2[:, 1, 1]
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    sb = (f >= 3.3 - 1e-7) & (f <= 3.7 + 1e-7)
    lo = (f >= 2.0 - 1e-7) & (f <= 2.8 + 1e-7)
    hi = (f >= 4.2 - 1e-7) & (f <= 5.0 + 1e-7)
    il = -db(s21)
    out = {"sb_max_s11_db": float(db(s11)[sb].max()), "sb_max_s22_db": float(db(s22)[sb].max()), "sb_max_s21_db": float(db(s21)[sb].max()),
           "sb_min_a1_pct": float(a1[sb].min()), "sb_min_a2_pct": float(a2[sb].min()),
           "pb_lo_max_il_db": float(il[lo].max()), "pb_hi_max_il_db": float(il[hi].max()),
           "pb_lo_max_s11_db": float(db(s11)[lo].max()), "pb_hi_max_s11_db": float(db(s11)[hi].max())}
    out["margin_s11_db"] = -15 - out["sb_max_s11_db"]
    out["margin_s22_db"] = -15 - out["sb_max_s22_db"]
    out["margin_s21_db"] = -20 - out["sb_max_s21_db"]
    out["margin_a_pp"] = min(out["sb_min_a1_pct"], out["sb_min_a2_pct"]) - 95
    out["score_min_margin"] = min(out["margin_s11_db"], out["margin_s22_db"], out["margin_a_pp"])
    out["meets_3dB_3pp_and_il_lt_1dB"] = bool(out["score_min_margin"] >= 3.0 and out["margin_s21_db"] >= 3.0
                                             and max(out["pb_lo_max_il_db"], out["pb_hi_max_il_db"]) < 1.0)
    if bi is not None:
        # fraction of P1-incident power dissipated in each resistor body: |b_k|^2 (1 - |g_k|^2), lossless (Ls, Cp)
        for k, name in ((0, "RaL"), (1, "RaR")):
            fr = np.abs(bi[:, k, 0]) ** 2 * (1 - np.abs(g[k]) ** 2)
            fr2 = np.abs(bi[:, k, 1]) ** 2 * (1 - np.abs(g[k]) ** 2)
            out[f"max_frac_P1_in_{name}"] = float(fr.max())
            out[f"max_frac_P1_in_{name}_ghz"] = float(f[int(fr.argmax())])
            out[f"max_frac_P2_in_{name}"] = float(fr2.max())
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def run_case(f, S4, RL, RR=None, ls=0.0, cp=0.0, topo="A"):
    RR = RL if RR is None else RR
    gs = [(zl(f, R, ls, cp, topo) - Z0) / (zl(f, R, ls, cp, topo) + Z0) for R in (RL, RR)]
    S2, bi = terminate(S4, gs[0], gs[1])
    return S2, metrics(f, S2, bi, gs)


def main() -> int:
    s4p = OUT / "c3_v4_dStub2_4p.s4p"
    ts = parse_touchstone(s4p, n_ports=4)
    assert ts["port_names"] == ["P1", "P2", "P3_RaL", "P4_RaR"], ts["port_names"]
    f, S4 = np.asarray(ts["freqs_ghz"]), np.asarray(ts["S"])
    ref = parse_touchstone(SRC / "native.s2p", n_ports=2)
    fr, Sref = np.asarray(ref["freqs_ghz"]), np.asarray(ref["S"])
    assert np.allclose(f, fr)
    m_ref = metrics(f, Sref)
    res = {"label": LABEL, "written_utc": datetime.now(timezone.utc).isoformat(),
           "inputs": {"s4p": str(s4p), "s4p_sha256": sha256_file(s4p), "aedt": str(OUT / "c3_v4_dStub2_res4p.aedt"),
                      "aedt_sha256": sha256_file(OUT / "c3_v4_dStub2_res4p.aedt"),
                      "frozen_ref_s2p": str(SRC / "native.s2p"), "frozen_ref_s2p_sha256": sha256_file(SRC / "native.s2p"),
                      "frozen_ref_aedt": str(SRC / "c3_v4_dStub2.aedt"), "frozen_ref_aedt_sha256": sha256_file(SRC / "c3_v4_dStub2.aedt")},
           "frozen_native_s2p_metrics_HFSS": m_ref, "pass_criteria": {
               "stopband_3p3_3p7": "max|S11|,|S22| <= -15 dB, max|S21| <= -20 dB, A1,A2 >= 95 %",
               "tapeout_margin_rule": ">= 3 dB on S11/S22/S21 and >= 3 percentage points on A1/A2; max passband IL (2.0-2.8, 4.2-5.0 GHz) < 1.0 dB"}}
    # ---- 1. pure-R calibration vs frozen native.s2p
    Rfine = np.round(np.arange(100.0, 150.0001, 0.1), 3)
    cal = []
    for R in Rfine:
        S2, m = run_case(f, S4, R)
        err = np.abs(S2 - Sref)
        cal.append((R, float(np.sqrt(np.mean(err ** 2))), float(err.max()), m))
    best = min(cal, key=lambda c: c[1])
    pick = lambda R: next(c for c in cal if abs(c[0] - R) < 0.051)
    def calrow(c):
        return {"R_ohm": c[0], "rms_complex_err_vs_native": round(c[1], 6), "max_abs_err_vs_native": round(c[2], 6),
                **{f"d_{k}": round(c[3][k] - m_ref[k], 3) for k in ("sb_max_s11_db", "sb_max_s22_db", "sb_max_s21_db", "sb_min_a1_pct", "sb_min_a2_pct", "pb_lo_max_il_db", "pb_hi_max_il_db")},
                "metrics": c[3]}
    res["pure_R_calibration"] = {
        "method": "RMS over 301 points of |S_2p(term R) - S_native|, all four S entries, 2-5 GHz",
        "best_fit": calrow(best), "R_115p833_gap_adjusted": calrow(pick(115.8)), "R_139_sheet_value": calrow(pick(139.0)),
        "analytic_gap_adjusted_ohm": round(139.0 * 1.0 / 1.2, 3),
        "interpretation": ("If the best-fit R is close to 115.8 ohm, the 0.1 mm per-end overlap of the 1.2 mm RLC sheet onto copper is shorted by the "
                           "solid copper and only the 1.0 mm exposed span carries the resistance (R_eff = R_sheet x 1.0/1.2). Width spreading: the sheet width "
                           "(1.2 mm) equals the port width, and pads are wider (padS 1.6, padG 2.6 mm), so pad-side current spreading is common to both models."),
        "curve": [{"R": c[0], "rms": round(c[1], 6)} for c in cal[::10]]}
    res["pure_R_grid"] = {str(R): run_case(f, S4, R)[1] for R in sorted(set(USER_LIST + E96 + [115.833, 139.0]))}
    # ---- 2. parasitic sweep
    par = {}
    for topo in ("A", "B"):
        for ls in LS:
            for cp in CP:
                rows = {R: run_case(f, S4, R, None, ls, cp, topo)[1] for R in E96}
                bestR = max(rows, key=lambda R: (rows[R]["meets_3dB_3pp_and_il_lt_1dB"], rows[R]["score_min_margin"]))
                par[f"{topo}|Ls={ls}|Cp={cp}"] = {"topology": topo, "Ls_nH": ls, "Cp_pF": cp, "best_E96_R": bestR, "best": rows[bestR],
                                                  "at_115": rows[115], "at_118": rows[118], "at_113": rows[113]}
    res["parasitic_sweep"] = {"topology_A": "Z = (R + jwLs) || 1/(jwCp)", "topology_B": "Z = jwLs + (R || 1/(jwCp))",
                              "R_set": "E96 100-150 ohm", "cells": par}
    # ---- robust selection: thin-film corner set
    tf_set = [(ls, cp, t) for ls in (0.1, 0.15, 0.2, 0.3) for cp in (0.03, 0.05, 0.06) for t in ("A", "B")]
    tk_set = [(ls, cp, t) for ls in (0.6, 0.8, 1.0) for cp in (0.05, 0.08, 0.10) for t in ("A", "B")]
    def worst(R, sset, tol=0.0):
        ws = []
        for ls, cp, t in sset:
            for dl in ((-tol, tol) if tol else (0,)):
                for dr in ((-tol, tol) if tol else (0,)):
                    ws.append(run_case(f, S4, R * (1 + dl), R * (1 + dr), ls, cp, t)[1])
        return {"min_score": round(min(w["score_min_margin"] for w in ws), 3), "min_margin_s21_db": round(min(w["margin_s21_db"] for w in ws), 3),
                "max_pb_il_db": round(max(max(w["pb_lo_max_il_db"], w["pb_hi_max_il_db"]) for w in ws), 3),
                "max_sb_s11_db": round(max(w["sb_max_s11_db"] for w in ws), 3), "max_sb_s22_db": round(max(w["sb_max_s22_db"] for w in ws), 3),
                "min_a_pct": round(min(min(w["sb_min_a1_pct"], w["sb_min_a2_pct"]) for w in ws), 3),
                "max_sb_s21_db": round(max(w["sb_max_s21_db"] for w in ws), 3),
                "all_meet": bool(all(w["meets_3dB_3pp_and_il_lt_1dB"] for w in ws)), "n_cases": len(ws)}
    sel = {"thin_film_set": "Ls in {0.1,0.15,0.2,0.3} nH x Cp in {0.03,0.05,0.06} pF x topology {A,B}, asymmetric +-1 % corners",
           "thick_film_set": "Ls in {0.6,0.8,1.0} nH x Cp in {0.05,0.08,0.10} pF x topology {A,B}, asymmetric +-5 % corners",
           "thin_film_pm1pct": {str(R): worst(R, tf_set, 0.01) for R in E96},
           "thick_film_pm5pct": {str(R): worst(R, tk_set, 0.05) for R in E96}}
    rt = max(E96, key=lambda R: (sel["thin_film_pm1pct"][str(R)]["all_meet"], sel["thin_film_pm1pct"][str(R)]["min_score"]))
    rk = max(E96, key=lambda R: (sel["thick_film_pm5pct"][str(R)]["all_meet"], sel["thick_film_pm5pct"][str(R)]["min_score"]))
    sel["robust_E96_thin_film"] = rt
    sel["robust_E96_thick_film"] = rk
    res["robust_selection"] = sel
    # ---- 3. Monte Carlo asymmetric
    rng = np.random.default_rng(20261205)
    mc = {}
    for name, R, ls, cp, tol in (("thin_film_nominal", rt, 0.2, 0.04, 0.01), ("thin_film_nominal_5pct", rt, 0.2, 0.04, 0.05),
                                 ("thin_film_corner", rt, 0.3, 0.06, 0.01), ("thick_film_worst", rt, 1.0, 0.10, 0.05),
                                 ("thick_film_worst_at_thickR", rk, 1.0, 0.10, 0.05)):
        ws = []
        for _ in range(400):
            rl, rr = R * (1 + rng.uniform(-tol, tol)), R * (1 + rng.uniform(-tol, tol))
            ws.append(run_case(f, S4, rl, rr, ls, cp, "A")[1])
        keys = ("sb_max_s11_db", "sb_max_s22_db", "sb_max_s21_db", "pb_lo_max_il_db", "pb_hi_max_il_db")
        mc[name] = {"R_nom": R, "Ls_nH": ls, "Cp_pF": cp, "tol": tol, "n": 400, "distribution": "independent uniform Ra_L, Ra_R",
                    **{f"worst_{k}": round(max(w[k] for w in ws), 3) for k in keys},
                    "worst_min_a_pct": round(min(min(w["sb_min_a1_pct"], w["sb_min_a2_pct"]) for w in ws), 3),
                    "fraction_meeting_tapeout_margin": round(float(np.mean([w["meets_3dB_3pp_and_il_lt_1dB"] for w in ws])), 4)}
    res["monte_carlo_asymmetric"] = mc
    # ---- 4. dissipation
    nomS2, nom = run_case(f, S4, rt, None, 0.2, 0.04, "A")
    fmax = max(nom["max_frac_P1_in_RaL"], nom["max_frac_P1_in_RaR"], nom["max_frac_P2_in_RaL"], nom["max_frac_P2_in_RaR"])
    res["dissipation"] = {"case": f"R={rt} ohm, Ls=0.2 nH, Cp=0.04 pF (A)", "max_fraction_of_incident_power_in_one_resistor": round(fmax, 4),
                          "max_input_power_W_for_rating": {"0.125 W (0805 thin film, e.g. Panasonic ERA-6A)": round(0.125 / fmax, 3),
                                                           "0.100 W (0603 thin film class)": round(0.100 / fmax, 3),
                                                           "0.125 W derated 50 % (85 C ambient margin)": round(0.0625 / fmax, 3)},
                          "input_power_spec": "PENDING (not given by user); CW worst case assumes single-tone at the worst stopband frequency"}
    # ---- b9 convention
    res["b9_r3_sv_wa1_resistor_convention"] = {
        "source": str(B9 / "spec.json"), "ra_ohm_rlc_sheet": 70.0, "sheet_mm": "1.2 (X) x 1.2 (Y), current along Y, bounds y 32.9-34.1 (L), x 4.4-5.6",
        "pads_mm": {"padS_L_y": [31.4, 33.0], "padG_L_y": [34.0, 36.2], "pad_width_x": 2.6, "gap_y": 1.0, "overlap_per_end": 0.1},
        "gap_adjusted_R_ohm_analytic": round(70.0 / 1.2, 3), "nearest_E96": [57.6, 59.0],
        "status": "analytic only (same 1.0/1.2 overlap rule calibrated on c3 above); b9 has no 4-port extraction, Turn 4 should order ~57.6-59.0 ohm if the as-simulated b9 is to be reproduced"}
    (OUT / "resistor_sensitivity.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    plot(f, S4, Sref, cal, par, best[0], rt)
    summary = {"best_pure_R": calrow(best)["R_ohm"], "rms": calrow(best)["rms_complex_err_vs_native"], "robust_thin": rt, "robust_thick": rk,
               "thin_worst": sel["thin_film_pm1pct"][str(rt)], "thick_worst_at_thin_R": sel["thick_film_pm5pct"][str(rt)],
               "thick_worst_at_thick_R": sel["thick_film_pm5pct"][str(rk)], "mc": mc, "diss": res["dissipation"],
               "cal115": calrow(pick(115.8)), "cal139": calrow(pick(139.0))}
    print(json.dumps(summary, indent=1, default=float))
    return 0


def plot(f, S4, Sref, cal, par, Rbest, Rt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    db = lambda z: 20 * np.log10(np.maximum(np.abs(z), 1e-15))
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    ax = axs[0, 0]
    Rs = [c[0] for c in cal]
    ax.plot(Rs, [c[3]["sb_max_s11_db"] for c in cal], "C3-", label="SB max|S11| (dB)")
    ax.plot(Rs, [c[3]["sb_max_s22_db"] for c in cal], "C1--", label="SB max|S22| (dB)")
    ax.axhline(-15, color="k", ls=":"); ax.axhline(-18, color="gray", ls=":")
    ax.axvline(115.833, color="g", ls="--", lw=0.8, label="115.833 (139x1.0/1.2)"); ax.axvline(Rbest, color="m", ls=":", label=f"best fit {Rbest}")
    ax.set_xlabel("pure R (ohm)"); ax.set_ylabel("dB"); ax.grid(alpha=.3)
    a2 = ax.twinx(); a2.plot(Rs, [min(c[3]["sb_min_a1_pct"], c[3]["sb_min_a2_pct"]) for c in cal], "C2-", label="SB min(A1,A2) %"); a2.set_ylabel("A (%)")
    a2.axhline(98, color="C2", ls=":")
    ax.legend(loc="upper left", fontsize=8); a2.legend(loc="lower right", fontsize=8)
    ax.set_title("Stopband vs pure R (Ls=Cp=0)")
    ax = axs[0, 1]
    Ls = LS
    grid = np.array([[par[f"A|Ls={ls}|Cp=0.05"]["best"]["score_min_margin"] if False else 0 for _ in E96] for ls in Ls], float)
    for i, ls in enumerate(Ls):
        for j, R in enumerate(E96):
            grid[i, j] = run_case(f, S4, R, None, ls, 0.05, "A")[1]["score_min_margin"]
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=6, extent=[-0.5, len(E96) - 0.5, -0.5, len(Ls) - 0.5])
    ax.set_xticks(range(len(E96))); ax.set_xticklabels(E96, rotation=60, fontsize=7); ax.set_yticks(range(len(Ls))); ax.set_yticklabels(Ls)
    cs = ax.contour(np.arange(len(E96)), np.arange(len(Ls)), grid, levels=[3.0], colors="k")
    ax.set_xlabel("E96 R (ohm)"); ax.set_ylabel("Ls (nH)"); fig.colorbar(im, ax=ax, label="min stopband margin (dB / pp)")
    ax.set_title("min(S11,S22 dB margin, A pp margin), Cp=0.05 pF, topology A; black = 3.0")
    curves = [("frozen native.s2p (HFSS RLC 139 ohm)", Sref, "k-", 2.2),
              (f"best pure R {Rbest} ohm", run_case(f, S4, Rbest)[0], "C0--", 1.3),
              (f"E96 {Rt} ohm thin film Ls 0.2 nH Cp 0.04 pF", run_case(f, S4, Rt, None, 0.2, 0.04, "A")[0], "C2-", 1.3),
              (f"thick film {Rt} ohm Ls 1.0 Cp 0.10, RaL -5%/RaR +5%", run_case(f, S4, Rt * 0.95, Rt * 1.05, 1.0, 0.10, "A")[0], "C3:", 1.5)]
    for col, (k, lab, yl) in enumerate(((1, "|S21| (dB)", (-60, 1)), (0, "|S11| (dB)", (-45, 0)))):
        ax = axs[1, col]
        for name, S, sty, lw in curves:
            ax.plot(f, db(S[:, 1, 0] if k == 1 else S[:, 0, 0]), sty, lw=lw, label=name)
        ax.axvspan(3.3, 3.7, color="red", alpha=.07); ax.axvspan(2.0, 2.8, color="green", alpha=.05); ax.axvspan(4.2, 5.0, color="blue", alpha=.05)
        ax.axhline(-20 if k == 1 else -15, color="k", ls=":"); ax.set_ylim(*yl); ax.set_xlabel("GHz"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle("c3_v4_dStub2_4p.s4p: " + LABEL, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "resistor_sensitivity.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
