"""Task B dual-bypass HFSS Turn 2: EM-calibrated space mapping (c3_v1 HFSS -> circuit surrogate) and c3_v2 sizing.

ALL surrogate outputs are 候选，电路级预测，未经 HFSS 验证. Only the HFSS c3_v1 native.s2p is measured data here.
Run with C:\\Users\\admin\\anaconda3\\python.exe (needs scipy).
Surrogate = dual_bypass_circuit Core3 netlist + series padS line before Ra, with effective-length offsets dl_k added
to the physical lengths (L_eff = L_phys + dl_k). Offsets are fitted to c3_v1 complex S11/S21 (2-5 GHz, 301 pts),
then held fixed while the physical lengths / ra are re-optimised (input space mapping).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone  # noqa: E402

dbc = cl.dbc
STATUS = "候选，电路级预测，未经 HFSS 验证"
OUT = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
C3V1 = OUT / "hfss_c3_v1" / "native.s2p"
P_V1 = dict(cl.C3_V1)
LP_V1 = cl.OV + cl.PAD_S_LX_C3 + 0.5 * cl.PAD_GAP     # 1.8 mm series pad section
WP = cl.PAD_S_WY_C3
DL_KEYS = {"dl_stub13": "len_stub_mm", "dl_stub2": "len_stub2_mm", "dl_mid": "len_mid_mm", "dl_off": "len_off_mm",
           "dl_a1": "len_a1_mm", "dl_sh1": "len_sh1_mm", "dl_sh2": "len_sh2_mm", "dl_pm": "len_pm_mm", "dl_a2": "len_a2_mm"}
DL_ORDER = list(DL_KEYS)


def sparams(p: dict, dl: dict, freqs, lp=LP_V1):
    q = dict(p)
    for k, pk in DL_KEYS.items():
        q[pk] = max(0.3, p[pk] + dl.get(k, 0.0))
    lpe = max(0.05, lp + dl.get("dl_pad", 0.0))
    s11, s21 = [], []
    for f in freqs:
        n, els = dbc.build_netlist(q, float(f), None, use_L=False, use_U=False)
        new = []
        for tag, cat, nodes, y in els:
            if cat == "resistor":
                zp, gp = dbc.ms(WP, float(f))
                new += [(tag + "_pad", "abs_nonR", (nodes[0], n), dbc.y_line(zp, gp, lpe)), (tag, cat, (n,), y)]
                n += 1
            else:
                new.append((tag, cat, nodes, y))
        Y = dbc.assemble(n, new)
        Y[0, 0] += 0.02
        Y[1, 1] += 0.02
        rhs = np.zeros((n, 2), complex)
        rhs[0, 0] = rhs[1, 1] = 2 / math.sqrt(50)
        V = np.linalg.solve(Y, rhs)
        s11.append(V[0, 0] / math.sqrt(50) - 1)
        s21.append(V[1, 0] / math.sqrt(50))
    return np.array(s11), np.array(s21)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def features(f, s11, s21):
    from scipy.signal import argrelmin
    a = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    out = {"s21_minima": [[round(float(f[i]), 3), round(float(db(s21)[i]), 2)] for i in argrelmin(db(s21), order=3)[0] if db(s21)[i] < -15],
           "s11_minima": [[round(float(f[i]), 3), round(float(db(s11)[i]), 2)] for i in argrelmin(db(s11), order=3)[0] if db(s11)[i] < -15],
           "A_max": [round(float(a.max()), 2), round(float(f[a.argmax()]), 3)]}
    return out


def metrics(f, s11, s21):
    a = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    sb = (f >= 3.3 - 1e-9) & (f <= 3.7 + 1e-9)
    lo = (f >= 2.0 - 1e-9) & (f <= 2.8 + 1e-9)
    hi = (f >= 4.2 - 1e-9) & (f <= 5.0 + 1e-9)
    il = -db(s21)
    i = int(np.argmin(db(s21)[sb]))
    return {"sb_max_s21_db": round(float(db(s21)[sb].max()), 2), "sb_max_s11_db": round(float(db(s11)[sb].max()), 2),
            "sb_min_A_pct": round(float(a[sb].min()), 2), "sb_notch_f_ghz": round(float(f[sb][i]), 3),
            "pb_low_max_il_db": round(float(il[lo].max()), 3), "pb_high_max_il_db": round(float(il[hi].max()), 3),
            "pb_low_max_s11_db": round(float(db(s11)[lo].max()), 2), "pb_high_max_s11_db": round(float(db(s11)[hi].max()), 2)}


def fit():
    ts = parse_touchstone(C3V1, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"], complex)
    h11, h21 = S[:, 0, 0], S[:, 1, 0]
    fi = f[::2]
    H11, H21 = h11[::2], h21[::2]
    keys = DL_ORDER + ["dl_pad"]
    # Stage 1: lock the two HFSS transmission zeros (3.76 GHz s1/s3, 4.03 GHz s2) by a 0.02 mm grid on the stub offsets.
    from scipy.signal import argrelmin
    fz = np.arange(3.5, 4.3, 0.01)
    hz = [3.76, 4.03]
    best1 = None
    for d13 in np.arange(-1.6, -0.9, 0.02):
        for d2 in np.arange(-2.4, -1.4, 0.02):
            _, s21z = sparams(P_V1, {"dl_stub13": d13, "dl_stub2": d2}, fz)
            mins = sorted(fz[i] for i in argrelmin(db(s21z), order=2)[0])
            if len(mins) != 2:
                continue
            e = abs(mins[0] - hz[0]) + abs(mins[1] - hz[1])
            if best1 is None or e < best1[0]:
                best1 = (e, d13, d2)
    _, d13, d2 = best1
    # Stage 2: remaining offsets fitted to complex S11/S21 with stub offsets held within +-0.1 mm of stage 1.
    lo = np.full(len(keys), -5.0); hi = np.full(len(keys), 3.0)
    lo[0], hi[0], lo[1], hi[1] = d13 - 0.1, d13 + 0.1, d2 - 0.1, d2 + 0.1
    lo[-1], hi[-1] = -1.0, 1.5      # series pad section: physically 1.8 mm, allow -1.0..+1.5
    lo[8], hi[8] = -3.0, 3.0         # la2 (12.1 mm, 0.2 mm wide): bound to +-3 mm
    def res(x):
        dl = dict(zip(keys, x))
        s11, s21 = sparams(P_V1, dl, fi)
        r = np.concatenate([(s11 - H11).real, (s11 - H11).imag, 1.5 * (s21 - H21).real, 1.5 * (s21 - H21).imag,
                            0.04 * np.clip(db(s21) - db(H21), -20, 20), 0.03 * np.clip(db(s11) - db(H11), -20, 20)])
        _, s21z = sparams(P_V1, dl, fz)
        mins = sorted(fz[i] for i in argrelmin(db(s21z), order=2)[0] if db(s21z)[i] < -30)
        pe = [3.0 * (abs(mins[0] - hz[0]) + abs(mins[-1] - hz[1])) if len(mins) >= 2 else 1.0]
        return np.concatenate([r, pe, 0.01 * np.asarray(x)])
    best = None
    for x0 in (np.r_[d13, d2, 0, 0, 0, 0, 0, 0, 0, 0], np.r_[d13, d2, -0.3, -0.3, -1.0, -0.5, -0.5, 0, -0.5, 0.3],
               np.r_[d13, d2, 0.3, 0.3, -2.0, 0.3, -0.3, 0.3, -1.5, 0.8]):
        r = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=0.5, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    stage1 = {"dl_stub13": round(float(d13), 3), "dl_stub2": round(float(d2), 3), "pole_err_ghz": round(float(best1[0]), 4)}
    dl = {k: round(float(v), 3) for k, v in zip(keys, best.x)}
    s11, s21 = sparams(P_V1, dl, f)
    s11u, s21u = sparams(P_V1, {}, f)
    hfss_feat = features(f, h11, h21)
    return dl, float(best.cost), {"stage1_pole_lock": stage1, "hfss_c3_v1": {**features(f, h11, h21), **metrics(f, h11, h21)},
                                  "calibrated_surrogate_c3_v1": {**features(f, s11, s21), **metrics(f, s11, s21)},
                                  "uncalibrated_surrogate_c3_v1": {**features(f, s11u, s21u), **metrics(f, s11u, s21u)},
                                  "rms_complex_err_s21": round(float(np.sqrt(np.mean(abs(s21 - h21) ** 2))), 4),
                                  "rms_complex_err_s11": round(float(np.sqrt(np.mean(abs(s11 - h11) ** 2))), 4),
                                  "rms_complex_err_s21_uncal": round(float(np.sqrt(np.mean(abs(s21u - h21) ** 2))), 4),
                                  "rms_complex_err_s11_uncal": round(float(np.sqrt(np.mean(abs(s11u - h11) ** 2))), 4)}, (f, s11, s21, s11u, s21u, h11, h21)


DES_KEYS = ["len_stub_mm", "len_stub2_mm", "len_mid_mm", "len_off_mm", "len_a1_mm", "len_sh1_mm", "len_sh2_mm", "len_a2_mm", "len_pm_mm", "ra_ohm"]


def score(m):
    return (max(m["pb_low_max_il_db"], m["pb_high_max_il_db"]) + 0.4 * max(0, m["sb_max_s11_db"] + 18.0)
            + 0.3 * max(0, m["sb_max_s21_db"] + 27.0) + 0.15 * max(0, 98.0 - m["sb_min_A_pct"]) + 0.05 * abs(m["sb_notch_f_ghz"] - 3.5) * 10)


def design(dl):
    fd = np.concatenate([np.arange(2.0, 2.81, 0.04), np.arange(3.3, 3.701, 0.02), np.arange(4.2, 5.01, 0.04)])
    x0 = np.array([P_V1[k] for k in DES_KEYS], float)
    # first guess: physical = v1 + (v1 lengths needed for 3.5 GHz) : scale by 3.9/3.5 heuristically on resonant lengths
    def mk(x):
        return {**P_V1, **dict(zip(DES_KEYS, x))}
    def obj(x):
        s11, s21 = sparams(mk(x), dl, fd)
        return score(metrics(fd, s11, s21))
    starts = []
    for sc in (1.0, 1.06, 1.11):
        g = x0.copy()
        for i, k in enumerate(DES_KEYS[:-1]):
            if k in ("len_stub_mm", "len_stub2_mm", "len_sh1_mm", "len_sh2_mm", "len_a1_mm", "len_a2_mm"):
                g[i] = P_V1[k] * sc
        starts.append(g)
    best = None
    for g in starts:
        r = minimize(obj, g, method="Nelder-Mead", options={"maxiter": 2500, "xatol": 0.02, "fatol": 1e-4, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    # snap + local grid polish (coordinate descent on 0.1 mm / 1 ohm)
    snap = np.array([round(v) if k == "ra_ohm" else round(v * 10) / 10 for k, v in zip(DES_KEYS, x)], float)
    cur = obj(snap)
    for _ in range(4):
        improved = False
        for i, k in enumerate(DES_KEYS):
            step = 2.0 if k == "ra_ohm" else 0.1
            for d in (-step, step):
                t = snap.copy(); t[i] = round(t[i] + d, 1)
                v = obj(t)
                if v < cur - 1e-5:
                    snap, cur, improved = t, v, True
        if not improved:
            break
    p2 = mk(snap)
    p2 = {k: (round(v, 1) if k.endswith("_mm") else float(v)) for k, v in p2.items()}
    return p2, float(best.fun), cur


def main():
    dl, cost, val, arr = fit()
    print(json.dumps({"dl": dl, "cost": cost, "val": val}, indent=1, ensure_ascii=False))
    p2, fcont, fsnap = design(dl)
    f = np.arange(2.0, 5.0001, 0.01)
    s11, s21 = sparams(p2, dl, f)
    pred = {**metrics(f, s11, s21), **features(f, s11, s21)}
    print(json.dumps({"c3_v2": p2, "pred": pred, "score_cont": fcont, "score_snap": fsnap}, indent=1, ensure_ascii=False))
    out = {"label": STATUS, "circuit_level_prediction_unverified_by_hfss": True,
           "method": "input space mapping: effective length offsets fitted to HFSS c3_v1 complex S11/S21 (151 pts), then physical lengths/ra re-optimised with offsets frozen, snapped to 0.1 mm / 1 ohm grid and polished on the grid",
           "hfss_source": str(C3V1), "fitted_offsets_mm": dl, "fit_cost": cost, "validation_vs_c3_v1": val,
           "c3_v2_params": p2, "c3_v2_surrogate_prediction": pred,
           "targets": {"sb_s21_db": -25, "sb_s11_db": -17, "sb_A_pct": 97.5, "pb_il_db": "<0.90-0.95"}}
    (OUT / "turn2_space_mapping_c3_v2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(OUT / "turn2_space_mapping_arrays.npz", f=arr[0], s11_cal=arr[1], s21_cal=arr[2], s11_uncal=arr[3], s21_uncal=arr[4],
             s11_hfss=arr[5], s21_hfss=arr[6], f2=f, s11_v2=s11, s21_v2=s21)


if __name__ == "__main__":
    main()