"""Turn 2 post-processing for c3_v4_dStub2_127ohm_0805.

Section A (direct HFSS): metrics from the new 3D native.s2p vs frozen hfss_c3_v4_dStub2/native.s2p (both full-wave HFSS 2-port solves).
Section B (equivalent-circuit parameter extraction fitting 4-port S4P termination to 3D HFSS native.s2p): Turn 1 S4P
(tapeout_resistor_audit/c3_v4_dStub2_4p.s4p) Schur-terminated with Z(R, Ls, Cp), topology A (R+jwLs)||Cp and B jwLs+(R||Cp),
fitted to the 3D native.s2p over 2-5 GHz. Section B values are a model fit, not HFSS performance results.
"""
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
import tapeout_resistor_post as t1  # noqa: E402  (reuse zl / terminate / Turn-1 metrics)

BASE = ROOT / "runs/rf_agent/research_exp/task_b_dual_bypass"
OUT = BASE / "tapeout_resistor_3d_127ohm"
SRC = BASE / "hfss_c3_v4_dStub2"
T1 = BASE / "tapeout_resistor_audit"
CASE = "c3_v4_dStub2_127ohm_0805"
FIT_LABEL = "equivalent-circuit parameter extraction fitting 4-port S4P termination to 3D HFSS native.s2p"
BOUNDS = {"R": (60.0, 250.0), "Ls": (-1.0, 3.0), "Cp": (-0.2, 0.6)}   # nH, pF; sign-unconstrained so a bound hit is not hidden


def db(z):
    return 20 * np.log10(np.maximum(np.abs(z), 1e-15))


def edges(f, il, thr):
    lo = np.where((f >= 2.0 - 1e-7) & (f <= 3.3 + 1e-7))[0]
    hi = np.where((f >= 3.7 - 1e-7) & (f <= 5.0 + 1e-7))[0]
    # lower passband: highest f such that IL <= thr continuously from 2.0 GHz
    e_lo = None
    if il[lo[0]] <= thr:
        k = lo[0]
        while k + 1 <= lo[-1] and il[k + 1] <= thr:
            k += 1
        e_lo = float(f[k])
    e_hi = None
    if il[hi[-1]] <= thr:
        k = hi[-1]
        while k - 1 >= hi[0] and il[k - 1] <= thr:
            k -= 1
        e_hi = float(f[k])
    return e_lo, e_hi


def direct_metrics(f, S):
    s11, s21, s12, s22 = S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1]
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    il = -db(s21)
    msk = lambda a, b: (f >= a - 1e-7) & (f <= b + 1e-7)
    def ext(arr, m, fn):
        idx = np.where(m)[0]
        i = idx[int(fn(arr[idx]))]
        return round(float(arr[i]), 3), round(float(f[i]), 3)
    sb = msk(3.3, 3.7)
    out = {"stopband_3p3_3p7": {}}
    for k, arr, fn in (("max_s11_db", db(s11), np.argmax), ("max_s22_db", db(s22), np.argmax), ("max_s21_db", db(s21), np.argmax),
                       ("min_a1_pct", a1, np.argmin), ("min_a2_pct", a2, np.argmin)):
        v, fv = ext(arr, sb, fn)
        out["stopband_3p3_3p7"][k] = v
        out["stopband_3p3_3p7"][k.replace("_db", "").replace("_pct", "") + "_freq_ghz"] = fv
    s = out["stopband_3p3_3p7"]
    s.update({"margin_s11_vs_-15dB": round(-15 - s["max_s11_db"], 3), "margin_s22_vs_-15dB": round(-15 - s["max_s22_db"], 3),
              "margin_s21_vs_-20dB": round(-20 - s["max_s21_db"], 3), "margin_a_vs_95pct": round(min(s["min_a1_pct"], s["min_a2_pct"]) - 95, 3)})
    for key, a, b in (("passband_lower_2p0_2p8", 2.0, 2.8), ("passband_upper_4p2_5p0", 4.2, 5.0)):
        m = msk(a, b)
        v, fv = ext(il, m, np.argmax)
        s1, s1f = ext(db(s11), m, np.argmax)
        s2, s2f = ext(db(s22), m, np.argmax)
        out[key] = {"max_il_db": v, "max_il_freq_ghz": fv, "mean_il_db": round(float(il[m].mean()), 3), "max_s11_db": s1, "max_s11_freq_ghz": s1f,
                    "max_s22_db": s2, "max_s22_freq_ghz": s2f}
    for thr in (1.0, 0.5):
        lo, hi = edges(f, il, thr)
        out["passband_lower_2p0_2p8"][f"edge_{thr:g}dB_ghz"] = lo
        out["passband_upper_4p2_5p0"][f"edge_{thr:g}dB_ghz"] = hi
    out["passband_edge_definition"] = ("lower: highest f such that IL <= thr continuously from 2.0 GHz; upper: lowest f such that IL <= thr "
                                       "continuously up to 5.0 GHz; 301-pt grid (10 MHz), no interpolation; None = threshold violated at band end")
    out["_arr"] = {"s11": db(s11), "s21": db(s21), "s22": db(s22), "a1": a1, "a2": a2}
    return out


def strip(d):
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if k != "_arr"}


def model_S(f, S4, x, topo):
    R, ls, cp = x
    z = t1.zl(f, R, ls, cp, topo) if (ls != 0 or cp != 0) else np.full(f.shape, R, complex)
    g = (z - 50.0) / (z + 50.0)
    return t1.terminate(S4, g, g)[0]


def resid(f, S4, Sd, x, topo):
    e = (model_S(f, S4, x, topo) - Sd).reshape(-1)
    return np.concatenate([e.real, e.imag])


def lm_fit(f, S4, Sd, topo, x0, free=(0, 1, 2), iters=80):
    """Levenberg-Marquardt with finite-difference Jacobian (numpy only)."""
    x = np.array(x0, float)
    lam = 1e-3
    r = resid(f, S4, Sd, x, topo)
    cost = float(r @ r)
    steps = np.array([1e-3, 1e-4, 1e-5])
    for _ in range(iters):
        J = np.zeros((r.size, len(free)))
        for j, k in enumerate(free):
            xp = x.copy(); xp[k] += steps[k]
            J[:, j] = (resid(f, S4, Sd, xp, topo) - r) / steps[k]
        A, gvec = J.T @ J, J.T @ r
        improved = False
        for _t in range(12):
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), gvec)
            xn = x.copy()
            for j, k in enumerate(free):
                xn[k] += dx[j]
            xn[0] = float(np.clip(xn[0], *BOUNDS["R"])); xn[1] = float(np.clip(xn[1], *BOUNDS["Ls"])); xn[2] = float(np.clip(xn[2], *BOUNDS["Cp"]))
            rn = resid(f, S4, Sd, xn, topo)
            cn = float(rn @ rn)
            if cn < cost:
                x, r, lam, improved = xn, rn, max(lam / 3, 1e-9), True
                if cost - cn < 1e-12 * max(cost, 1e-30):
                    cost = cn
                    return x, cost
                cost = cn
                break
            lam *= 4
        if not improved:
            break
    return x, cost


def fit_all(f, S4, Sd):
    n = Sd.size
    res = {}
    for topo in ("A", "B"):
        best = None
        for R0 in (110.0, 127.0, 145.0):
            for l0 in (0.0, 0.3, 0.8):
                for c0 in (0.0, 0.05):
                    x, c = lm_fit(f, S4, Sd, topo, (R0, l0, c0))
                    if best is None or c < best[1]:
                        best = (x, c)
        x, c = best
        Sm = model_S(f, S4, x, topo)
        err = np.abs(Sm - Sd)
        res[topo] = {"topology": "Z = (R + jwLs) || 1/(jwCp)" if topo == "A" else "Z = jwLs + (R || 1/(jwCp))",
                     "R_eff_ohm": round(float(x[0]), 3), "L_s_3D_nH": round(float(x[1]), 4), "C_p_3D_pF": round(float(x[2]), 5),
                     "rms_complex_err": round(float(np.sqrt(c / n)), 6), "max_abs_err": round(float(err.max()), 6),
                     "at_bound": {k: bool(abs(v - BOUNDS[k][0]) < 1e-6 or abs(v - BOUNDS[k][1]) < 1e-6) for k, v in zip(("R", "Ls", "Cp"), x)},
                     "_x": x, "_S": Sm}
    # pure-R reference fit (Ls = Cp = 0)
    best = None
    for R0 in (110.0, 127.0, 145.0):
        x, c = lm_fit(f, S4, Sd, "A", (R0, 0.0, 0.0), free=(0,))
        if best is None or c < best[1]:
            best = (x, c)
    Sm = model_S(f, S4, best[0], "A")
    res["pure_R"] = {"topology": "Z = R (Ls = Cp = 0)", "R_eff_ohm": round(float(best[0][0]), 3), "rms_complex_err": round(float(np.sqrt(best[1] / n)), 6),
                     "max_abs_err": round(float(np.abs(Sm - Sd).max()), 6), "_x": best[0], "_S": Sm}
    S127 = model_S(f, S4, (127.0, 0.0, 0.0), "A")
    res["nominal_127_pure_R_no_fit"] = {"R_ohm": 127.0, "rms_complex_err": round(float(np.sqrt(np.mean(np.abs(S127 - Sd) ** 2))), 6),
                                        "max_abs_err": round(float(np.abs(S127 - Sd).max()), 6), "_S": S127}
    return res


def plot(f, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(16, 11))
    def bands(ax):
        ax.axvspan(3.3, 3.7, color="red", alpha=0.07); ax.axvspan(2.0, 2.8, color="green", alpha=0.05); ax.axvspan(4.2, 5.0, color="blue", alpha=0.05)
        ax.grid(alpha=0.3)
    ax = axs[0, 0]; bands(ax)
    for name, S, sty, lw in curves:
        ax.plot(f, db(S[:, 1, 0]), sty, lw=lw, label=name)
    ax.axhline(-20, color="k", ls=":"); ax.set_ylim(-60, 1); ax.set_ylabel("|S21| (dB)"); ax.set_xlabel("GHz"); ax.legend(fontsize=7); ax.set_title("|S21| 2-5 GHz")
    ax = axs[0, 1]; bands(ax)
    for name, S, sty, lw in curves:
        ax.plot(f, db(S[:, 0, 0]), sty, lw=lw, label=f"{name} |S11|")
        ax.plot(f, db(S[:, 1, 1]), sty, lw=lw * 0.6, alpha=0.6, label=f"{name} |S22|")
    ax.axhline(-15, color="k", ls=":"); ax.set_ylim(-45, 0); ax.set_ylabel("dB"); ax.set_xlabel("GHz"); ax.legend(fontsize=6, ncol=2); ax.set_title("|S11| (thick), |S22| (thin)")
    ax = axs[1, 0]; bands(ax)
    for name, S, sty, lw in curves:
        ax.plot(f, db(S[:, 0, 0]), sty, lw=lw, label=f"{name} S11")
        ax.plot(f, db(S[:, 1, 0]), sty, lw=lw * 0.6, alpha=0.7)
    ax.axhline(-15, color="k", ls=":"); ax.axhline(-20, color="gray", ls=":")
    ax.set_xlim(3.2, 3.8); ax.set_ylim(-50, -10); ax.set_xlabel("GHz"); ax.set_ylabel("dB"); ax.legend(fontsize=7); ax.set_title("stopband zoom: S11 (thick), S21 (thin)")
    ax = axs[1, 1]; bands(ax)
    for name, S, sty, lw in curves:
        a1 = 100 * (1 - abs(S[:, 0, 0]) ** 2 - abs(S[:, 1, 0]) ** 2)
        a2 = 100 * (1 - abs(S[:, 1, 1]) ** 2 - abs(S[:, 0, 1]) ** 2)
        ax.plot(f, a1, sty, lw=lw, label=f"{name} A1"); ax.plot(f, a2, sty, lw=lw * 0.6, alpha=0.6)
    ax.axhline(95, color="k", ls=":"); ax.set_ylim(0, 100); ax.set_xlabel("GHz"); ax.set_ylabel("A (%)"); ax.legend(fontsize=7); ax.set_title("A1 (thick), A2 (thin)")
    fig.suptitle(f"{CASE}: black/blue = HFSS native.s2p; dashed red = {FIT_LABEL} (model fit, not HFSS)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


ROWS = [("SB 3.3-3.7 max|S11| (dB)", "stopband_3p3_3p7", "max_s11_db"), ("SB 3.3-3.7 max|S22| (dB)", "stopband_3p3_3p7", "max_s22_db"),
        ("SB 3.3-3.7 max|S21| (dB)", "stopband_3p3_3p7", "max_s21_db"), ("SB 3.3-3.7 min A1 (%)", "stopband_3p3_3p7", "min_a1_pct"),
        ("SB 3.3-3.7 min A2 (%)", "stopband_3p3_3p7", "min_a2_pct"),
        ("PB 2.0-2.8 max IL (dB)", "passband_lower_2p0_2p8", "max_il_db"), ("PB 2.0-2.8 mean IL (dB)", "passband_lower_2p0_2p8", "mean_il_db"),
        ("PB 2.0-2.8 max|S11| (dB)", "passband_lower_2p0_2p8", "max_s11_db"), ("PB 2.0-2.8 1 dB edge (GHz)", "passband_lower_2p0_2p8", "edge_1dB_ghz"),
        ("PB 2.0-2.8 0.5 dB edge (GHz)", "passband_lower_2p0_2p8", "edge_0.5dB_ghz"),
        ("PB 4.2-5.0 max IL (dB)", "passband_upper_4p2_5p0", "max_il_db"), ("PB 4.2-5.0 mean IL (dB)", "passband_upper_4p2_5p0", "mean_il_db"),
        ("PB 4.2-5.0 max|S11| (dB)", "passband_upper_4p2_5p0", "max_s11_db"), ("PB 4.2-5.0 1 dB edge (GHz)", "passband_upper_4p2_5p0", "edge_1dB_ghz"),
        ("PB 4.2-5.0 0.5 dB edge (GHz)", "passband_upper_4p2_5p0", "edge_0.5dB_ghz")]


def main() -> int:
    s2p, ref_p, s4p = OUT / "native.s2p", SRC / "native.s2p", T1 / "c3_v4_dStub2_4p.s4p"
    ts = parse_touchstone(s2p, n_ports=2)
    rf = parse_touchstone(ref_p, n_ports=2)
    t4 = parse_touchstone(s4p, n_ports=4)
    assert t4["port_names"] == ["P1", "P2", "P3_RaL", "P4_RaR"], t4["port_names"]
    f = np.asarray(ts["freqs_ghz"], float)
    assert np.allclose(f, rf["freqs_ghz"]) and np.allclose(f, t4["freqs_ghz"])
    Sd, Sr, S4 = np.asarray(ts["S"]), np.asarray(rf["S"]), np.asarray(t4["S"])
    ev = json.loads((OUT / "evidence.json").read_text(encoding="utf-8"))
    md, mr = direct_metrics(f, Sd), direct_metrics(f, Sr)
    table = []
    for lab, sec, k in ROWS:
        a, b = md[sec].get(k), mr[sec].get(k)
        table.append({"metric": lab, "new_3d_0805_127ohm": a, "frozen_c3_v4_dStub2": b,
                      "delta_new_minus_frozen": None if (a is None or b is None) else round(a - b, 3)})
    fits = fit_all(f, S4, Sd)
    best_topo = min(("A", "B"), key=lambda t: fits[t]["rms_complex_err"])
    best = fits[best_topo]
    Sfit = best["_S"]
    m_fit = direct_metrics(f, Sfit)
    out = {
        "case_id": CASE, "written_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"new_3d_aedt": str(OUT / f"{CASE}.aedt"), "new_3d_aedt_sha256": sha256_file(OUT / f"{CASE}.aedt"),
                   "new_3d_s2p": str(s2p), "new_3d_s2p_sha256": sha256_file(s2p),
                   "frozen_aedt": str(SRC / "c3_v4_dStub2.aedt"), "frozen_aedt_sha256": sha256_file(SRC / "c3_v4_dStub2.aedt"),
                   "frozen_s2p": str(ref_p), "frozen_s2p_sha256": sha256_file(ref_p),
                   "t1_aedt": str(T1 / "c3_v4_dStub2_res4p.aedt"), "t1_aedt_sha256": sha256_file(T1 / "c3_v4_dStub2_res4p.aedt"),
                   "t1_s4p": str(s4p), "t1_s4p_sha256": sha256_file(s4p)},
        "new_3d_gate_passed": ev.get("gate_passed"), "new_3d_convergence": {k: ev["convergence"].get(k) for k in ("passes", "delta_s", "converged", "consecutive", "gate_passed")},
        "A_direct_hfss_2port": {
            "label": "Direct full-wave HFSS 2-port results (both columns are HFSS 2026.1 native.s2p solves)",
            "frozen_model_note": "frozen c3_v4_dStub2 = planar 139-ohm Lumped RLC sheet 1.2x1.2 mm at z=t overlapping each pad by 0.1 mm, no part body",
            "new_model_note": "physical 3D face-up 0805: copper end-caps z 0.035-0.535, Al2O3 body er 9.8, 127-ohm RLC film 1.0x1.25 mm at z 0.515, +X",
            "table": table, "new_3d_0805_127ohm": strip(md), "frozen_c3_v4_dStub2": strip(mr),
            "max_abs_complex_diff_new_vs_frozen": round(float(np.abs(Sd - Sr).max()), 6)},
        "B_equivalent_circuit_extraction": {
            "label": FIT_LABEL,
            "status": "model fit (Turn-1 4-port HFSS S4P + lumped Z termination); not an HFSS performance result and not used for any pass/fail claim",
            "method": "S_2p = See + Sei G (I - Sii G)^-1 Sie, G = diag(g,g), g = (Z-50)/(Z+50); identical Z at both gaps; "
                      "least squares over all 4 complex S entries x 301 points 2-5 GHz (Levenberg-Marquardt, multi-start)",
            "bounds": BOUNDS,
            "fits": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in fits.items()},
            "best_topology": best_topo,
            "best_fit_metrics_model": strip(m_fit),
            "interpretation_note": ("R_eff/Ls_3D/Cp_3D describe what the 3D assembly (end-caps + Al2O3 body + raised film) adds relative to the clean "
                                    "1.0x1.2 mm planar gap port of Turn 1, including the extra pad-to-cap transition and film height. "
                                    "Negative values mean the 3D part is less inductive/capacitive than that planar reference plane, not a physical negative element.")},
    }
    (OUT / "comparison_3d_vs_s4p.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    curves = [("frozen c3_v4_dStub2 HFSS (139-ohm planar RLC)", Sr, "k-", 1.8),
              ("new 3D 0805 127-ohm HFSS native.s2p", Sd, "C0-", 2.0),
              (f"fit {best_topo}: R={best['R_eff_ohm']} Ls={best['L_s_3D_nH']}nH Cp={best['C_p_3D_pF']}pF (model)", Sfit, "C3--", 1.3)]
    plot(f, curves, OUT / "comparison_3d_vs_s4p.png")
    write_report(out, ev)
    print(json.dumps({"table": table, "fits": out["B_equivalent_circuit_extraction"]["fits"], "best": best_topo}, indent=1, default=float))
    return 0


def _fmt(v):
    return "None" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_report(out, ev):
    A, B = out["A_direct_hfss_2port"], out["B_equivalent_circuit_extraction"]
    inp = out["inputs"]
    aud = json.loads((OUT / "audit_3d.json").read_text(encoding="utf-8"))
    sb = A["new_3d_0805_127ohm"]["stopband_3p3_3p7"]
    pl, pu = A["new_3d_0805_127ohm"]["passband_lower_2p0_2p8"], A["new_3d_0805_127ohm"]["passband_upper_4p2_5p0"]
    crit = {"SB max|S11| <= -15 dB": sb["max_s11_db"] <= -15, "SB max|S22| <= -15 dB": sb["max_s22_db"] <= -15,
            "SB max|S21| <= -20 dB": sb["max_s21_db"] <= -20, "SB min A1,A2 >= 95 %": min(sb["min_a1_pct"], sb["min_a2_pct"]) >= 95,
            "tape-out margin >= 3 dB / 3 pp": min(sb["margin_s11_vs_-15dB"], sb["margin_s22_vs_-15dB"], sb["margin_s21_vs_-20dB"], sb["margin_a_vs_95pct"]) >= 3,
            "PB max IL < 1.0 dB (both)": max(pl["max_il_db"], pu["max_il_db"]) < 1.0}
    gate = bool(ev.get("gate_passed"))
    L = [f"# Pre-Tape-Out Turn 2 audit: {CASE}", "",
         f"Model: `{inp['new_3d_aedt']}` (SHA-256 `{inp['new_3d_aedt_sha256']}`)",
         f"Data: `{inp['new_3d_s2p']}` (SHA-256 `{inp['new_3d_s2p_sha256']}`)",
         f"Frozen reference: `{inp['frozen_aedt']}` / `{inp['frozen_s2p']}` (SHA-256 `{inp['frozen_s2p_sha256']}`)", "",
         "## 1. Model validity", "",
         f"- Convergence: passes={ev['convergence'].get('passes')}, final max dS={ev['convergence'].get('delta_s')}, "
         f"consecutive={ev['convergence'].get('consecutive')}, gate (dS<=0.01, >=2 consecutive) = {ev['convergence'].get('gate_passed')}",
         f"- Mesh: {ev['mesh'].get('total_tets')} tetrahedra",
         f"- Physical validity (passivity/reciprocity): {ev['physical_validity'].get('valid')}",
         f"- 3D audit: **{aud.get('status')}** ({sum(aud.get('checks', {}).values())}/{len(aud.get('checks', {}))} checks)",
         f"- Frozen archives unchanged (tree SHA-256 before/after): {ev['frozen_archive_verification']['unchanged']}",
         f"- Overall gate_passed: **{gate}**", "",
         "| audit check | result |", "|---|---|"] + [f"| {k} | {v} |" for k, v in aud.get("checks", {}).items()] + [
         "", "## 2. Direct HFSS 2-port performance (both columns are full-wave HFSS native.s2p)", "",
         "| metric | new 3D 0805 127 ohm | frozen c3_v4_dStub2 (139 ohm planar RLC) | delta |", "|---|---|---|---|"] + [
         f"| {r['metric']} | {_fmt(r['new_3d_0805_127ohm'])} | {_fmt(r['frozen_c3_v4_dStub2'])} | {_fmt(r['delta_new_minus_frozen'])} |" for r in A["table"]] + [
         "", f"Max |S_new - S_frozen| over 2-5 GHz, all entries: {A['max_abs_complex_diff_new_vs_frozen']}", "",
         "### Spec check on the new 3D native.s2p" + ("" if gate else " (model gate FAILED: values are UNKNOWN for acceptance, not PASS)"), "",
         "| criterion | result |", "|---|---|"] + [f"| {k} | {('PASS' if v else 'FAIL') if gate else 'UNKNOWN'} |" for k, v in crit.items()] + [
         "", f"## 3. {B['label']}", "",
         f"Status: {B['status']}. Electrical conclusions are taken only from Section 2.", "",
         "| fit | R_eff (ohm) | L_s_3D (nH) | C_p_3D (pF) | RMS complex err | max abs err |", "|---|---|---|---|---|---|"] + [
         f"| {k} | {v.get('R_eff_ohm', v.get('R_ohm'))} | {v.get('L_s_3D_nH', '-')} | {v.get('C_p_3D_pF', '-')} | {v['rms_complex_err']} | {v['max_abs_err']} |"
         for k, v in B["fits"].items()] + [
         "", f"Best topology: {B['best_topology']}. {B['interpretation_note']}", "",
         "## 4. Notes", "",
         "- Turn 1 4-port termination screening selected 127 ohm; this turn is the direct HFSS verification of that part as a 3D assembly (AGENTS.md section 1).",
         "- `view_xz_resistor.png` is the AEDT model render; `view_xz_resistor_section.png` is a supplementary section diagram drawn from the audited AEDT bounding boxes.",
         "- Not done in this turn (by instruction): edge tuning (Turn 3), SMA launch solve (Turn 4).", ""]
    (OUT / "audit_report_t2.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
