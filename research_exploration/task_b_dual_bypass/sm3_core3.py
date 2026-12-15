"""Task B dual-bypass HFSS Turn 5: dense-mesh space mapping for c3_v4.

All surrogate outputs: 候选，电路级预测，未经 HFSS 验证. Run with C:\\Users\\admin\\anaconda3\\python.exe.
Calibration data (HFSS only):
  * hfss_c3_v3_inner_fields/inner_fields.s2p  (multi-freq dense mesh, 2.8/3.5/4.2 GHz)  weight 6 per point
  * hfss_c3_v3/native.s2p (shape, 3.5 GHz mesh) weight 0.5, with 3.95-4.45 GHz excluded (known under-resolved there)
  * hfss_c3_v2/native.s2p weight 0.5 (second geometry, fixes the length sensitivities)
Design objective = score(input-mapped surrogate) + 0.5 * score at the three dense points anchored to HFSS
(dense value + surrogate delta) + board_x > 80 mm penalty.
"""
from __future__ import annotations

import json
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
import sm_core3 as sm  # noqa: E402
import sm2_core3 as s2  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone  # noqa: E402

STATUS = sm.STATUS
OUT = sm.OUT
KEYS = s2.KEYS
DES = s2.DES
DENSE_F = np.array([2.8, 3.5, 4.2])


def load(path):
    ts = parse_touchstone(path, n_ports=2)
    S = np.asarray(ts["S"], complex)
    return np.asarray(ts["freqs_ghz"], float), S[:, 0, 0], S[:, 1, 0]


def board_x(p):
    return 2 * cl.FEED_MM + 2 * (p["len_pm_mm"] + p["len_off_mm"] + p["len_mid_mm"])


def fit():
    fd, d11, d21 = load(OUT / "hfss_c3_v3_inner_fields" / "inner_fields.s2p")
    f3, n11, n21 = load(OUT / "hfss_c3_v3" / "native.s2p")
    f2, m11, m21 = load(OUT / "hfss_c3_v2" / "native.s2p")
    k3 = (np.arange(len(f3)) % 3 == 0) & ~((f3 > 3.95) & (f3 < 4.45))
    k2 = np.arange(len(f2)) % 3 == 0
    sets = [(cl.C3_V3, fd, d11, d21, 6.0), (cl.C3_V3, f3[k3], n11[k3], n21[k3], 0.5), (cl.C3_V2, f2[k2], m11[k2], m21[k2], 0.5)]
    lo = np.full(len(KEYS), -4.0); hi = np.full(len(KEYS), 3.0)
    lo[8], hi[8] = -3.0, 3.0
    lo[-1], hi[-1] = -1.0, 1.5

    def res(x):
        dl = dict(zip(KEYS, x))
        out = []
        for p, f, H11, H21, w in sets:
            a, b = sm.sparams(p, dl, f)
            out += [w * (a - H11).real, w * (a - H11).imag, 1.5 * w * (b - H21).real, 1.5 * w * (b - H21).imag,
                    0.03 * w * np.clip(sm.db(a) - sm.db(H11), -20, 20)]
        out.append(0.01 * np.asarray(x))
        return np.concatenate(out)
    prev = json.loads((OUT / "turn3_space_mapping_c3_v3.json").read_text(encoding="utf-8"))["fitted_offsets_mm"]
    x0s = [np.array([prev[k] for k in KEYS])]
    x0s.append(np.clip(x0s[0] + np.r_[0, 0, 0, 0, 0, 0, 0, 0.5, 1.0, -0.5], lo + 1e-6, hi - 1e-6))
    best = None
    for x0 in x0s:
        r = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=0.5, max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    dl = {k: round(float(v), 3) for k, v in zip(KEYS, best.x)}
    a, b = sm.sparams(cl.C3_V3, dl, fd)
    ap, bp = sm.sparams(cl.C3_V3, prev, fd)
    val = {f"{fv:.1f}G": {"hfss_dense": {"s11_db": round(float(sm.db(d11[i])), 2), "s11_deg": round(float(np.angle(d11[i], deg=True)), 1), "s21_db": round(float(sm.db(d21[i])), 3)},
                          "surrogate_dense_fit": {"s11_db": round(float(sm.db(a[i])), 2), "s11_deg": round(float(np.angle(a[i], deg=True)), 1), "s21_db": round(float(sm.db(b[i])), 3)},
                          "surrogate_turn3_offsets": {"s11_db": round(float(sm.db(ap[i])), 2), "s11_deg": round(float(np.angle(ap[i], deg=True)), 1), "s21_db": round(float(sm.db(bp[i])), 3)}}
           for i, fv in enumerate(fd)}
    f, h11, h21 = f3, n11, n21
    a3, b3 = sm.sparams(cl.C3_V3, dl, f)
    val["c3_v3_native_shape"] = {"hfss": sm.metrics(f, h11, h21), "surrogate": sm.metrics(f, a3, b3),
                                 "rms_s21": round(float(np.sqrt(np.mean(abs(b3 - h21) ** 2))), 4), "rms_s11": round(float(np.sqrt(np.mean(abs(a3 - h11) ** 2))), 4)}
    return dl, float(best.cost), val, (fd, d11, d21)


def design(dl, dense):
    fdn, d11, d21 = dense
    b11, b21 = sm.sparams(cl.C3_V3, dl, fdn)
    mk = lambda x: {**cl.C3_V3, **dict(zip(DES, x))}

    def dense_pen(p):
        a, b = sm.sparams(p, dl, fdn)
        o11, o21 = d11 + a - b11, d21 + b - b21
        s11db, il = sm.db(o11), -sm.db(o21)
        return (max(0, il[0] - 0.95) + max(0, il[2] - 0.95) + 0.2 * max(0, s11db[2] + 18.0) + 0.2 * max(0, s11db[0] + 18.0)
                + 0.3 * max(0, sm.db(o21[1]) + 30.0)), {"il_2p8": round(float(il[0]), 3), "il_4p2": round(float(il[2]), 3),
                                                       "s11_2p8": round(float(s11db[0]), 2), "s11_4p2": round(float(s11db[2]), 2), "s21_3p5": round(float(sm.db(o21[1])), 2)}

    def obj(x):
        p = mk(x)
        a, b = sm.sparams(p, dl, s2.FD)
        m = s2.m3(s2.FD, a, b)
        sc = (m["pb_low_max_il_db"] + m["pb_high_max_il_db"] + 0.5 * max(0, m["sb_max_s21_db"] + 28.0) + 0.4 * max(0, m["sb_max_s11_db"] + 19.0)
              + 0.3 * max(0, 98.5 - m["sb_min_A_pct"]) + 0.3 * max(0, m["pb_low_max_s11_db"] + 17.0) + 0.3 * max(0, m["pb_high_max_s11_db"] + 18.0)
              + 0.1 * abs(m["sb_edge_s21_db"][0] - m["sb_edge_s21_db"][1]) / 3.0)
        return sc + 0.5 * dense_pen(p)[0] + 0.05 * max(0, board_x(p) - 80.0)
    x0 = np.array([cl.C3_V3[k] for k in DES], float)
    starts = [x0, x0 * np.r_[1, 1, 0.9, 0.9, 1, 1, 1, 1, 0.85, 1], x0 * np.r_[1, 1, 0.85, 0.8, 1, 1, 1, 1, 0.8, 1]]
    best = None
    for g in starts:
        r = minimize(obj, g, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 0.02, "fatol": 1e-4, "adaptive": True})
        print("  start", round(obj(g), 4), "->", round(r.fun, 4), flush=True)
        if best is None or r.fun < best.fun:
            best = r
    snap = np.array([round(v) if k == "ra_ohm" else round(v * 10) / 10 for k, v in zip(DES, best.x)], float)
    cur = obj(snap)
    for _ in range(6):
        imp = False
        for i, k in enumerate(DES):
            st = 2.0 if k == "ra_ohm" else 0.1
            for d in (-st, st):
                t = snap.copy(); t[i] = round(t[i] + d, 1)
                v = obj(t)
                if v < cur - 1e-5:
                    snap, cur, imp = t, v, True
        if not imp:
            break
    p = {k: (round(v, 1) if k.endswith("_mm") else float(v)) for k, v in mk(snap).items()}
    return p, float(best.fun), cur, dense_pen(p)[1]


def main():
    dl, cost, val, dense = fit()
    print(json.dumps({"dl": dl, "cost": cost, "val": {k: v for k, v in val.items() if k.endswith("G")}}, indent=1))
    p4, fc, fs, dense_pred = design(dl, dense)
    f = np.arange(2.0, 5.0001, 0.01)
    a, b = sm.sparams(p4, dl, f)
    pred = {**s2.m3(f, a, b), **sm.features(f, a, b)}
    rob = {}
    for nm, d in {"dense_fit": dl, "turn3_2pt_offsets": json.loads((OUT / "turn3_space_mapping_c3_v3.json").read_text(encoding="utf-8"))["fitted_offsets_mm"],
                  "stubs-0.1": {**dl, "dl_stub13": dl["dl_stub13"] - 0.1, "dl_stub2": dl["dl_stub2"] - 0.1},
                  "stubs+0.1": {**dl, "dl_stub13": dl["dl_stub13"] + 0.1, "dl_stub2": dl["dl_stub2"] + 0.1}}.items():
        x, y = sm.sparams(p4, d, f)
        rob[nm] = s2.m3(f, x, y)
    out = {"label": STATUS, "circuit_level_prediction_unverified_by_hfss": True,
           "method": __doc__.strip(), "fitted_offsets_mm": dl, "fit_cost": cost, "calibration_check": val,
           "c3_v4_params": p4, "board_x_mm": board_x(p4), "c3_v4_surrogate_prediction_input_mapped": pred,
           "c3_v4_prediction_dense_points_anchored_to_hfss_c3_v3_inner": dense_pred, "robustness": rob,
           "score_cont": fc, "score_snap": fs,
           "targets": {"s11_4p2_db": -18, "il_4p2_db": 0.98, "pb_low_max_il_db": 0.98, "pb_low_s11_db": -16, "sb_s21_db": -25, "sb_s11_db": -17, "sb_A_pct": 98, "board_x_mm": "<=80 preferred"}}
    (OUT / "turn5_space_mapping_c3_v4.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"c3_v4": {k: p4[k] for k in DES}, "board_x": board_x(p4), "pred": {k: v for k, v in pred.items() if not k.endswith("minima")},
                      "dense_anchored": dense_pred, "rob": rob}, indent=1))


if __name__ == "__main__":
    main()