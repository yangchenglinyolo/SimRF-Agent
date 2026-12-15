"""Turn 3 post-process: 1 dB / 0.5 dB edge tuning verification across 5 HFSS 2026.1 native.s2p solves.
All electrical numbers come from the raw 301-pt native.s2p files below. The Jacobian prediction is a linear
model fitted to earlier HFSS solves and is labelled as a prediction, not a result."""
import hashlib, json, os, re, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT = B / "edge_tuning_verification"
OUT.mkdir(exist_ok=True)
CASES = [  # name, dir, len_stub_mm, len_stub2_mm, ymax
    ("c3_v4", "hfss_c3_v4", 14.7, 14.0, 17.7),
    ("c3_v4_boardctrl", "hfss_c3_v4_boardctrl", 14.7, 14.0, 18.2),
    ("c3_v4_dStub13", "hfss_c3_v4_dStub13", 15.2, 14.0, 18.2),
    ("c3_v4_dStub2", "hfss_c3_v4_dStub2", 14.7, 14.5, 17.7),
    ("c3_v4_edge_upper_ctrl", "hfss_c3_v4_edge_upper_ctrl", 14.2, 14.5, 18.2),
]
J = np.array([[-33.62, -36.86], [110.98, -117.02]])  # MHz/mm, rows (f_lo_1dB, f_hi_1dB), cols (len_stub, len_stub2); board-controlled
DX = np.array([-0.5, +0.5])
PRED_LABEL = "linear Jacobian prediction (fitted to earlier HFSS solves; prediction, not an HFSS result)"


def sha(p):
    h = hashlib.sha256()
    with open("\\\\?\\" + str(p), "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read_s2p(p):
    opt, rows = None, []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.split("!")[0].strip()
        if not s:
            continue
        if s.startswith("#"):
            opt = s.upper().split()
            continue
        rows.append([float(x) for x in s.split()])
    assert opt[1:4] == ["GHZ", "S", "MA"] and float(opt[5]) == 50.0, opt
    a = np.array(rows)
    assert a.shape == (301, 9), a.shape
    f = a[:, 0]
    S = lambda k: a[:, 1 + 2 * k] * np.exp(1j * np.deg2rad(a[:, 2 + 2 * k]))
    return f, S(0), S(1), S(2), S(3)  # S11, S21, S12, S22


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-15))


def cross(f, il, thr, lo, hi, up):
    idx = np.where((f >= lo - 1e-9) & (f <= hi + 1e-9))[0]
    seq = idx if up else idx[::-1]
    for a, b in zip(seq[:-1], seq[1:]):
        if il[a] < thr <= il[b]:
            return float(f[a] + (thr - il[a]) * (f[b] - f[a]) / (il[b] - il[a]))
    return None


def edge_out(f, il, thr, start, stop):
    """Stopband-anchored edge: walk outward from `start` (inside stopband) toward `stop`; return the interpolated
    frequency of the first IL drop below thr (the passband edge nearest the stopband)."""
    i0 = int(np.argmin(abs(f - start)))
    step = -1 if stop < start else 1
    i = i0
    while 0 <= i + step < len(f) and (f[i + step] - stop) * step <= 1e-9:
        a, b = i, i + step
        if il[a] >= thr > il[b]:
            return float(f[a] + (thr - il[a]) * (f[b] - f[a]) / (il[b] - il[a]))
        i = b
    return None


def band(f, lo, hi):
    return (f >= lo - 1e-7) & (f <= hi + 1e-7)


def metrics(f, s11, s21, s12, s22):
    il = -db(s21)
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    def ext(arr, m, fn):
        i = np.where(m)[0][fn(arr[m])]
        return round(float(arr[i]), 3), round(float(f[i]), 3)
    sb = band(f, 3.3, 3.7)
    out = {"edges_ghz": {}}
    for thr in (1.0, 0.5):
        out["edges_ghz"][f"{thr:.1f}dB"] = {"f_lo": edge_out(f, il, thr, 3.3, 2.0), "f_hi": edge_out(f, il, thr, 3.7, 5.0)}
    out["edges_ghz"]["1.0dB_legacy_ds13_il_cross"] = {"f_lo": cross(f, il, 1.0, 2.5, 3.4, True), "f_hi": cross(f, il, 1.0, 3.6, 4.5, False)}
    out["edges_ghz"]["0.5dB_legacy_ds13_il_cross"] = {"f_lo": cross(f, il, 0.5, 2.5, 3.4, True), "f_hi": cross(f, il, 0.5, 3.6, 4.5, False)}
    s21d = db(s21)
    loc = [i for i in range(2, len(f) - 2) if s21d[i] == s21d[i - 2:i + 3].min() and s21d[i] < -25 and 3.0 <= f[i] <= 4.0]
    def parab(i):
        y0, y1, y2 = s21d[i - 1], s21d[i], s21d[i + 1]; den = y0 - 2 * y1 + y2
        return float(f[i] + (0.5 * (y0 - y2) / den * (f[1] - f[0]) if den else 0.0))
    out["transmission_zeros_3p0_4p0"] = [{"f_ghz": round(parab(i), 4), "s21_db": round(float(s21d[i]), 2)} for i in loc]
    out["il_db_at"] = {f"{x:.1f}": round(float(il[int(np.argmin(abs(f - x)))]), 4) for x in (2.5, 2.8, 4.2, 4.5)}
    s = {}
    for k, arr, fn in (("max_s11_db", db(s11), np.argmax), ("max_s22_db", db(s22), np.argmax), ("max_s21_db", db(s21), np.argmax),
                       ("min_a1_pct", a1, np.argmin), ("min_a2_pct", a2, np.argmin)):
        s[k], s[k.replace("_db", "").replace("_pct", "") + "_freq_ghz"] = ext(arr, sb, fn)
    s["pass_5_hard"] = bool(s["max_s21_db"] <= -20 and s["max_s11_db"] <= -15 and s["max_s22_db"] <= -15 and s["min_a1_pct"] >= 95 and s["min_a2_pct"] >= 95)
    out["stopband_3p3_3p7"] = s
    for key, lo, hi in (("passband_2p0_2p8", 2.0, 2.8), ("passband_4p2_5p0", 4.2, 5.0)):
        m = band(f, lo, hi)
        mx, mf = ext(il, m, np.argmax)
        sx, sf = ext(db(s11), m, np.argmax)
        out[key] = {"max_il_db": mx, "max_il_freq_ghz": mf, "mean_il_db": round(float(il[m].mean()), 4), "max_s11_db": sx, "max_s11_freq_ghz": sf, "n_points": int(m.sum())}
    return out, il


def conv_and_mesh(d, name):
    ev = json.loads((d / "evidence.json").read_text(encoding="utf-8"))
    c = ev.get("convergence", {})
    mesh = None
    mp = d / "mesh_stats.txt"
    if mp.is_file():
        mm = re.search(r"Total number of mesh elements:\s*(\d+)", mp.read_text(encoding="utf-8", errors="replace"))
        mesh = int(mm.group(1)) if mm else None
    au = json.loads((d / "audit_3d.json").read_text(encoding="utf-8")) if (d / "audit_3d.json").is_file() else {}
    board = json.loads((d / "preflight.json").read_text(encoding="utf-8-sig"))["board_mm"]
    hist = c.get("history") or []
    return {"gate_passed": c.get("gate_passed"), "converged": c.get("converged"), "passes": c.get("passes"), "final_max_delta_s": c.get("final_max_delta_s"),
            "final_solved_elements": hist[-1]["solved_elements"] if hist else None, "mesh_stats_total_elements": mesh,
            "audit_3d_status": au.get("status"), "board_mm_preflight": board,
            "physical_validity": ev.get("physical_validity", {}).get("valid")}


def main():
    data, res = {}, {}
    for name, dn, ls, ls2, ymax in CASES:
        d = B / dn
        aedt, s2p = d / f"{name}.aedt", d / "native.s2p"
        f, s11, s21, s12, s22 = read_s2p(s2p)
        m, il = metrics(f, s11, s21, s12, s22)
        data[name] = (f, s11, s21, il)
        res[name] = {"len_stub_mm": ls, "len_stub2_mm": ls2, "board_ymax_mm": ymax,
                     "aedt_path": str(aedt), "aedt_sha256": sha(aedt), "s2p_path": str(s2p), "s2p_sha256": sha(s2p),
                     "solve": conv_and_mesh(d, name), **m}
        assert abs(res[name]["solve"]["board_mm_preflight"][3] - ymax) < 1e-9, (name, res[name]["solve"]["board_mm_preflight"])
    E = lambda n, t, k: res[n]["edges_ghz"][t][k]
    def shift(a, b, t="1.0dB"):
        return [None if E(a, t, k) is None or E(b, t, k) is None else round((E(a, t, k) - E(b, t, k)) * 1000, 3) for k in ("f_lo", "f_hi")]
    pred = (J @ DX).round(3).tolist()
    act = shift("c3_v4_edge_upper_ctrl", "c3_v4_boardctrl")
    act05 = shift("c3_v4_edge_upper_ctrl", "c3_v4_boardctrl", "0.5dB")
    v13_meas = shift("c3_v4_dStub13", "c3_v4_boardctrl")         # same 18.2 mm board, +0.5 mm len_stub
    v2_meas = shift("c3_v4_dStub2", "c3_v4")                     # same 17.7 mm board, +0.5 mm len_stub2
    sum_meas = [round(-v13_meas[i] + v2_meas[i], 3) for i in range(2)]  # superposition of measured single-stub steps (linear assumption)
    board_effect = shift("c3_v4_boardctrl", "c3_v4")
    cmp = {
        "reference": "c3_v4_boardctrl (same board_mm [0.0,-35.6,78.0,18.2])",
        "delta_x_mm": {"len_stub_mm": -0.5, "len_stub2_mm": +0.5},
        "hfss_actual_shift_1dB_mhz": {"d_f_lo": act[0], "d_f_hi": act[1]},
        "hfss_actual_shift_0p5dB_mhz": {"d_f_lo": act05[0], "d_f_hi": act05[1]},
        "selectivity_ratio_abs_dfhi_over_dflo_1dB": (round(abs(act[1] / act[0]), 3) if act[0] else None),
        "jacobian_prediction_mhz": {"label": PRED_LABEL, "J_MHz_per_mm": J.tolist(), "d_f_lo": pred[0], "d_f_hi": pred[1],
                                    "predicted_selectivity_ratio": round(abs(pred[1] / pred[0]), 3)},
        "actual_minus_prediction_mhz": {"d_f_lo": round(act[0] - pred[0], 3), "d_f_hi": round(act[1] - pred[1], 3)},
        "relative_error_f_hi_pct": round(100 * (act[1] - pred[1]) / abs(pred[1]), 2),
        "hfss_single_stub_steps_mhz": {
            "dStub13_minus_boardctrl (+0.5 mm len_stub, ymax 18.2)": v13_meas,
            "dStub2_minus_c3_v4 (+0.5 mm len_stub2, ymax 17.7)": v2_meas,
            "board_effect_boardctrl_minus_c3_v4 (ymax 17.7->18.2, same copper)": board_effect,
            "superposition_-dStub13_+dStub2 (linear assumption on measured HFSS steps; prediction)": sum_meas},
    }
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "source": "HFSS 2026.1 full-wave native.s2p (301 pts, 2.0-5.0 GHz), SetupMulti 2.8/3.5/4.2 GHz",
           "edge_method": "primary: stopband-anchored, linear interpolation of IL=-20log10|S21| on native grid, walking outward from 3.3 GHz (down to 2.0) and 3.7 GHz (up to 5.0) to the first IL < threshold; legacy hfss_c3_v4_ds13.il_cross (lower scanned up from 2.5, upper scanned down from 4.5) also recorded",
           "cases": res, "edge_tuning_comparison": cmp}
    (OUT / "edge_tuning_verification.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(data, res, act, pred, v13_meas, v2_meas, sum_meas)
    print(json.dumps(cmp, indent=1, ensure_ascii=False))
    return out


def plot(data, res, act, pred, v13, v2, summ):
    col = {"c3_v4": "gray", "c3_v4_boardctrl": "k", "c3_v4_dStub13": "C0", "c3_v4_dStub2": "C2", "c3_v4_edge_upper_ctrl": "C3"}
    fig = plt.figure(figsize=(16, 10))
    sub = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(sub[0, :])
    for n, (f, s11, s21, il) in data.items():
        ls = ":" if n == "c3_v4" else "-"
        ax.plot(f, db(s21), ls, color=col[n], lw=1.6 if n == "c3_v4_edge_upper_ctrl" else 1.0, label=f"|S21| {n}")
        ax.plot(f, db(s11), "--", color=col[n], lw=0.8, alpha=0.7, label=f"|S11| {n}")
    ax.axvspan(3.3, 3.7, color="r", alpha=0.06); ax.set_ylim(-60, 2); ax.set_xlim(2, 5); ax.grid(alpha=0.3)
    ax.set_xlabel("GHz"); ax.set_ylabel("dB"); ax.set_title("HFSS 2026.1 native.s2p: |S21| (solid) and |S11| (dashed)"); ax.legend(ncol=5, fontsize=7)
    for j, (lo, hi, key, ttl) in enumerate(((2.5, 3.2, "f_lo", "Lower 1 dB edge"), (3.8, 4.5, "f_hi", "Upper 1 dB edge"))):
        a = fig.add_subplot(sub[1, j])
        for n in ("c3_v4_boardctrl", "c3_v4_dStub13", "c3_v4_dStub2", "c3_v4_edge_upper_ctrl"):
            f, _, _, il = data[n]; m = band(f, lo, hi)
            a.plot(f[m], il[m], color=col[n], label=n)
            e = res[n]["edges_ghz"]["1.0dB"][key]
            if e: a.plot([e], [1.0], "o", color=col[n], ms=5)
        a.axhline(1.0, color="k", lw=0.6, ls="--"); a.axhline(0.5, color="k", lw=0.4, ls=":")
        a.set_ylim(0, 3); a.grid(alpha=0.3); a.set_xlabel("GHz"); a.set_ylabel("IL (dB)"); a.set_title(ttl); a.legend(fontsize=7)
    a = fig.add_subplot(sub[1, 2])
    o = np.zeros(2)
    a.annotate("", xy=(-v13[0], -v13[1]), xytext=o, arrowprops=dict(arrowstyle="->", color="C0"))
    a.annotate("", xy=(-v13[0] + v2[0], -v13[1] + v2[1]), xytext=(-v13[0], -v13[1]), arrowprops=dict(arrowstyle="->", color="C2"))
    a.plot([], [], color="C0", label="-(dStub13 - boardctrl) HFSS step")
    a.plot([], [], color="C2", label="+(dStub2 - c3_v4) HFSS step")
    a.plot(summ[0], summ[1], "s", mfc="none", color="C1", ms=9, label=f"superposition of HFSS steps (pred.) {summ}")
    a.plot(pred[0], pred[1], "D", mfc="none", color="m", ms=9, label=f"Jacobian prediction {pred}")
    a.plot(act[0], act[1], "*", color="C3", ms=14, label=f"HFSS edge_upper_ctrl {act}")
    a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5); a.grid(alpha=0.3)
    a.set_xlabel("delta f_lo 1 dB (MHz)"); a.set_ylabel("delta f_hi 1 dB (MHz)"); a.set_title("Edge shift vs c3_v4_boardctrl"); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "edge_tuning_verification.png", dpi=130); plt.close(fig)


def write_report(out):
    c, r = out["cases"], out["edge_tuning_comparison"]
    pre = json.loads((OUT / "frozen_presolve_sha256.json").read_text(encoding="utf-8"))["sha256"]
    post_p = OUT / "frozen_postsolve_sha256.json"
    post = json.loads(post_p.read_text(encoding="utf-8"))["sha256"] if post_p.is_file() else {}
    changed = [k for k in pre if post.get(k) != pre[k]]
    L = ["# Pre-Tape-Out Turn 3: combined-mode 1 dB edge-tuning HFSS verification (c3_v4_edge_upper_ctrl)", "",
         f"Generated {out['generated_utc']} by `research_exploration/task_b_dual_bypass/edge_tuning_post.py`.",
         "All electrical numbers below come from the HFSS 2026.1 full-wave native.s2p (301 pts, 2.0-5.0 GHz) of each listed solve.", "",
         "## 1. Evidence (model / data / SHA-256)", "", "| case | len_stub / len_stub2 (mm) | board ymax (mm) | .aedt SHA-256 | native.s2p SHA-256 |", "|---|---|---|---|---|"]
    for n, v in c.items():
        L.append(f"| {n} | {v['len_stub_mm']} / {v['len_stub2_mm']} | {v['board_ymax_mm']} | `{v['aedt_sha256']}` | `{v['s2p_sha256']}` |")
    L += ["", "Paths:", ""] + [f"- {n}: `{v['aedt_path']}` ; `{v['s2p_path']}`" for n, v in c.items()]
    L += ["", "## 2. Model validity (convergence, mesh, 3D audit)", "", "| case | gate_passed | passes | final max dS | final solved tets | mesh_stats total | audit_3d | passivity/reciprocity |", "|---|---|---|---|---|---|---|---|"]
    for n, v in c.items():
        s = v["solve"]
        L.append(f"| {n} | {s['gate_passed']} | {s['passes']} | {s['final_max_delta_s']} | {s['final_solved_elements']} | {s['mesh_stats_total_elements']} | {s['audit_3d_status']} | {s['physical_validity']} |")
    L += ["", "Setup for all five: SetupMulti 2.8/3.5/4.2 GHz, MaxDeltaS 0.01, MaxPasses 24, MinConverged 2, Interpolating Sweep1 301 pts. "
          "c3_v4_edge_upper_ctrl: own layout board ymax = 17.5 mm, overridden to board_mm [0.0, -35.6, 78.0, 18.2] (preflight.json confirms), ra_ohm 139.", "",
          "## 3. 1 dB / 0.5 dB passband edges (GHz)", "", out["edge_method"], "",
          "| case | f_lo 1 dB | f_hi 1 dB | f_lo 0.5 dB | f_hi 0.5 dB | IL@2.8 | IL@4.2 | TZs 3.0-4.0 GHz (GHz / dB) |", "|---|---|---|---|---|---|---|---|"]
    fm = lambda x: "n/a" if x is None else f"{x:.4f}"
    for n, v in c.items():
        e = v["edges_ghz"]; tz = ", ".join(f"{z['f_ghz']:.3f}/{z['s21_db']:.1f}" for z in v["transmission_zeros_3p0_4p0"])
        L.append(f"| {n} | {fm(e['1.0dB']['f_lo'])} | {fm(e['1.0dB']['f_hi'])} | {fm(e['0.5dB']['f_lo'])} | {fm(e['0.5dB']['f_hi'])} | {v['il_db_at']['2.8']} | {v['il_db_at']['4.2']} | {tz} |")
    L += ["", "Legacy `il_cross` (upper edge scanned down from 4.5 GHz) gives identical 1 dB edges; it returns n/a for the 0.5 dB upper edge of every case because that edge lies above 4.5 GHz.", "",
          "## 4. Edge shift of c3_v4_edge_upper_ctrl vs c3_v4_boardctrl (same 18.2 mm board)", "",
          "| quantity | d f_lo (MHz) | d f_hi (MHz) | abs(d f_hi / d f_lo) |", "|---|---|---|---|",
          f"| HFSS actual, 1 dB | {r['hfss_actual_shift_1dB_mhz']['d_f_lo']} | {r['hfss_actual_shift_1dB_mhz']['d_f_hi']} | {r['selectivity_ratio_abs_dfhi_over_dflo_1dB']} |",
          f"| HFSS actual, 0.5 dB | {r['hfss_actual_shift_0p5dB_mhz']['d_f_lo']} | {r['hfss_actual_shift_0p5dB_mhz']['d_f_hi']} | |", "",
          "Linear prediction (kept out of the HFSS table above; prediction only, not an HFSS result): "
          f"J = {r['jacobian_prediction_mhz']['J_MHz_per_mm']} MHz/mm, dx = (-0.5, +0.5) mm gives d f_lo = {r['jacobian_prediction_mhz']['d_f_lo']} MHz, "
          f"d f_hi = {r['jacobian_prediction_mhz']['d_f_hi']} MHz, ratio {r['jacobian_prediction_mhz']['predicted_selectivity_ratio']}. "
          f"HFSS minus prediction: d f_lo {r['actual_minus_prediction_mhz']['d_f_lo']} MHz, d f_hi {r['actual_minus_prediction_mhz']['d_f_hi']} MHz (sign of d f_hi reversed).", "",
          "HFSS single-stub steps used to build that prediction (each from two HFSS solves on a common board):", ""]
    L += [f"- {k}: {v} MHz" for k, v in r["hfss_single_stub_steps_mhz"].items()]
    L += ["", "## 5. Stopband and passbands (HFSS)", "",
          "| case | SB max S11 | SB max S22 | SB max S21 | SB min A1 % | SB min A2 % | 5 SB specs | PB-L max IL | PB-L mean IL | PB-L max S11 | PB-H max IL | PB-H mean IL | PB-H max S11 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in c.items():
        s, a, b = v["stopband_3p3_3p7"], v["passband_2p0_2p8"], v["passband_4p2_5p0"]
        L.append(f"| {n} | {s['max_s11_db']} @{s['max_s11_freq_ghz']} | {s['max_s22_db']} | {s['max_s21_db']} @{s['max_s21_freq_ghz']} | {s['min_a1_pct']} | {s['min_a2_pct']} | {'PASS' if s['pass_5_hard'] else 'FAIL'} | "
                 f"{a['max_il_db']} @{a['max_il_freq_ghz']} | {a['mean_il_db']} | {a['max_s11_db']} | {b['max_il_db']} @{b['max_il_freq_ghz']} | {b['mean_il_db']} | {b['max_s11_db']} |")
    L += ["", "Stopband specs: max S21 <= -20 dB, max S11/S22 <= -15 dB, min A1/A2 >= 95 % over 3.3-3.7 GHz.", "",
          "## 6. Findings (three layers kept separate)", "",
          "- model_validity: PASS for all five solves (gate_passed, 3D audit PASS, passive and reciprocal).",
          "- physical_consistency: the combined move did not follow the linear superposition. The two stopband zeros moved from 3.402/3.678 GHz (boardctrl) to 3.437/3.722 GHz. "
          "Both zeros moved up. Neither measured single-stub HFSS step predicts this: -(dStub13 step) gives d f_hi = -55.5 MHz and the dStub2 step gives -58.5 MHz. "
          "Hypothesis, not yet proven: the J column for len_stub comes from a one-sided +0.5 mm step (dStub13) that split the stopband into three zeros (3.322/3.512/3.625 GHz), a different regime from the two-zero baseline. "
          "Its sign therefore need not hold for a -0.5 mm step, where the outer-stub zero moves up and away from the s2 zero instead of merging with it. "
          "A discriminating single-variable test: len_stub 14.7 -> 14.2 mm alone on the 18.2 mm board (measures the negative-side outer-stub column directly); field plots at both zeros would assign each zero to a stub.",
          f"- spec_compliance: c3_v4_edge_upper_ctrl FAILS all five stopband specs (worst at 3.3 GHz: S21 {c['c3_v4_edge_upper_ctrl']['stopband_3p3_3p7']['max_s21_db']} dB, S11 {c['c3_v4_edge_upper_ctrl']['stopband_3p3_3p7']['max_s11_db']} dB, A1 {c['c3_v4_edge_upper_ctrl']['stopband_3p3_3p7']['min_a1_pct']} %). "
          "Independent upper-edge tuning by (-0.5, +0.5) mm is NOT demonstrated. c3_v4_boardctrl remains the reference geometry.", "",
          "## 7. Frozen-archive integrity", "",
          f"SHA-256 of every file under task_b_r3/ and the six frozen task_b_dual_bypass archives was recorded before the solve ({len(pre)} files, `frozen_presolve_sha256.json`) "
          f"and after it ({len(post)} files, `frozen_postsolve_sha256.json`). Changed or missing files: {len(changed)}.", ""]
    (OUT / "audit_report_t3.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_report(main())




