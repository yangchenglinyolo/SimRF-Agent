"""Task B dual-bypass HFSS Turn 3: 2-point EM space mapping on HFSS c3_v1 + c3_v2, then c3_v3 sizing.

All surrogate outputs: 候选，电路级预测，未经 HFSS 验证. Run with C:\\Users\\admin\\anaconda3\\python.exe.
One shared set of effective-length offsets dl_k (L_eff = L_phys + dl_k) is fitted jointly to the complex S11/S21 of
both HFSS solves. c3_v2 (converged, gate passed) gets weight 1.0; c3_v1 (16/16 passes, not converged) gets weight 0.5.
Transmission-zero positions of both solves enter the residual as an extra term.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.signal import argrelmin

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import core3_layout as cl  # noqa: E402
import sm_core3 as sm  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone  # noqa: E402

STATUS = sm.STATUS
OUT = sm.OUT
KEYS = sm.DL_ORDER + ["dl_pad"]
SOLVES = {"c3_v1": (cl.C3_V1, 0.5), "c3_v2": (cl.C3_V2, 1.0)}
FZ = np.arange(3.1, 4.3, 0.01)


def load(case):
    ts = parse_touchstone(OUT / f"hfss_{case}" / "native.s2p", n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"], complex)
    return f, S[:, 0, 0], S[:, 1, 0]


def zeros(f, s21, thr=-30):
    d = sm.db(s21)
    return sorted(float(f[i]) for i in argrelmin(d, order=2)[0] if d[i] < thr)


def fit():
    data = {}
    for c, (p, w) in SOLVES.items():
        f, h11, h21 = load(c)
        data[c] = (p, w, f[::2], h11[::2], h21[::2], zeros(f, h21))
    lo = np.full(len(KEYS), -4.0); hi = np.full(len(KEYS), 3.0)
    lo[8], hi[8] = -3.0, 3.0       # la2
    lo[-1], hi[-1] = -1.0, 1.5     # pad series section

    def res(x):
        dl = dict(zip(KEYS, x))
        out = []
        for c, (p, w, fi, H11, H21, hz) in data.items():
            s11, s21 = sm.sparams(p, dl, fi)
            out += [w * (s11 - H11).real, w * (s11 - H11).imag, 1.5 * w * (s21 - H21).real, 1.5 * w * (s21 - H21).imag,
                    0.04 * w * np.clip(sm.db(s21) - sm.db(H21), -20, 20), 0.03 * w * np.clip(sm.db(s11) - sm.db(H11), -20, 20)]
            _, s21z = sm.sparams(p, dl, FZ)
            z = zeros(FZ, s21z)
            pe = 3.0 * w * (abs(z[0] - hz[0]) + abs(z[-1] - hz[-1])) if len(z) >= 2 else 1.0 * w
            out.append(np.array([pe]))
        out.append(0.01 * np.asarray(x))
        return np.concatenate(out)

    prev = json.loads((OUT / "turn2_space_mapping_c3_v2.json").read_text(encoding="utf-8"))["fitted_offsets_mm"]
    x_prev = np.array([prev[k] for k in KEYS])
    best = None
    for x0 in (x_prev, x_prev + np.r_[0.3, 0.3, 0, 0, 0, 0, 0, 0, 1.0, 0.5], np.r_[-1.0, -1.2, -0.2, -0.5, -1.0, -0.4, -0.2, 0.5, -1.0, 0.0]):
        r = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=0.5, max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    dl = {k: round(float(v), 3) for k, v in zip(KEYS, best.x)}
    val = {}
    for c, (p, w) in SOLVES.items():
        f, h11, h21 = load(c)
        s11, s21 = sm.sparams(p, dl, f)
        s11p, s21p = sm.sparams(p, prev, f)
        val[c] = {"hfss": {**sm.features(f, h11, h21), **sm.metrics(f, h11, h21)},
                  "surrogate_2pt": {**sm.features(f, s11, s21), **sm.metrics(f, s11, s21)},
                  "rms_s21_2pt": round(float(np.sqrt(np.mean(abs(s21 - h21) ** 2))), 4),
                  "rms_s11_2pt": round(float(np.sqrt(np.mean(abs(s11 - h11) ** 2))), 4),
                  "rms_s21_turn2_offsets": round(float(np.sqrt(np.mean(abs(s21p - h21) ** 2))), 4),
                  "rms_s11_turn2_offsets": round(float(np.sqrt(np.mean(abs(s11p - h11) ** 2))), 4)}
    return dl, float(best.cost), val


DES = ["len_stub_mm", "len_stub2_mm", "len_mid_mm", "len_off_mm", "len_a1_mm", "len_sh1_mm", "len_sh2_mm", "len_a2_mm", "len_pm_mm", "ra_ohm"]
FD = np.concatenate([np.arange(2.0, 2.81, 0.04), np.arange(3.3, 3.701, 0.02), np.arange(4.2, 5.01, 0.04)])


def m3(f, s11, s21):
    m = sm.metrics(f, s11, s21)
    a = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    sb = (f >= 3.3 - 1e-9) & (f <= 3.7 + 1e-9)
    m["sb_min_A_pct"] = round(float(a[sb].min()), 2)
    i20 = int(np.argmin(abs(f - 2.0)))
    m["il_2p0_db"] = round(float(-sm.db(s21)[i20]), 3)
    # symmetry: S21 at both stopband edges
    m["sb_edge_s21_db"] = [round(float(sm.db(s21)[np.argmin(abs(f - 3.3))]), 2), round(float(sm.db(s21)[np.argmin(abs(f - 3.7))]), 2)]
    return m


def score(m):
    return (m["pb_low_max_il_db"] + m["pb_high_max_il_db"]
            + 0.5 * max(0, m["sb_max_s21_db"] + 28.0) + 0.4 * max(0, m["sb_max_s11_db"] + 20.0)
            + 0.3 * max(0, 99.0 - m["sb_min_A_pct"]) + 0.3 * max(0, m["pb_low_max_s11_db"] + 16.0)
            + 0.1 * abs(m["sb_edge_s21_db"][0] - m["sb_edge_s21_db"][1]) / 3.0)


def design(dl):
    def mk(x):
        return {**cl.C3_V2, **dict(zip(DES, x))}

    def obj(x):
        s11, s21 = sm.sparams(mk(x), dl, FD)
        return score(m3(FD, s11, s21))
    x0 = np.array([cl.C3_V2[k] for k in DES], float)
    best = None
    for sc in (1.0, 0.975, 0.96):
        g = x0.copy()
        g[0] *= sc; g[1] *= sc
        r = minimize(obj, g, method="Nelder-Mead", options={"maxiter": 2500, "xatol": 0.02, "fatol": 1e-4, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    snap = np.array([round(v) if k == "ra_ohm" else round(v * 10) / 10 for k, v in zip(DES, best.x)], float)
    cur = obj(snap)
    for _ in range(5):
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
    p3 = {k: (round(v, 1) if k.endswith("_mm") else float(v)) for k, v in mk(snap).items()}
    return p3, float(best.fun), cur


def main():
    dl, cost, val = fit()
    print(json.dumps({"dl": dl, "cost": cost, "val": {c: {k: v for k, v in d.items() if k != "hfss"} for c, d in val.items()}}, indent=1))
    p3, fc, fs = design(dl)
    f = np.arange(2.0, 5.0001, 0.01)
    s11, s21 = sm.sparams(p3, dl, f)
    pred = {**m3(f, s11, s21), **sm.features(f, s11, s21)}
    # local delta check: HFSS c3_v2 + (surrogate c3_v3 - surrogate c3_v2), i.e. output-space-mapping correction
    fh, h11, h21 = load("c3_v2")
    s11_2, s21_2 = sm.sparams(cl.C3_V2, dl, fh)
    s11_3, s21_3 = sm.sparams(p3, dl, fh)
    osm11, osm21 = h11 + (s11_3 - s11_2), h21 + (s21_3 - s21_2)
    osm = m3(fh, osm11, osm21)
    rob = {}
    for nm, d in {"2pt_fit": dl, "turn2_offsets": json.loads((OUT / "turn2_space_mapping_c3_v2.json").read_text(encoding="utf-8"))["fitted_offsets_mm"],
                  "stubs-0.1": {**dl, "dl_stub13": dl["dl_stub13"] - 0.1, "dl_stub2": dl["dl_stub2"] - 0.1},
                  "stubs+0.1": {**dl, "dl_stub13": dl["dl_stub13"] + 0.1, "dl_stub2": dl["dl_stub2"] + 0.1}}.items():
        a, b = sm.sparams(p3, d, f)
        rob[nm] = m3(f, a, b)
    out = {"label": STATUS, "circuit_level_prediction_unverified_by_hfss": True,
           "method": "2-point input space mapping: one offset set fitted jointly to HFSS c3_v1 (w 0.5, unconverged) and c3_v2 (w 1.0, converged) complex S11/S21 + zero positions; physical lengths/ra re-optimised from c3_v2, snapped to 0.1 mm / 1 ohm, grid-polished",
           "fitted_offsets_mm": dl, "fit_cost": cost, "validation": val,
           "c3_v3_params": p3, "c3_v3_surrogate_prediction": pred,
           "output_space_mapping_check (HFSS c3_v2 + surrogate delta)": osm,
           "robustness": rob, "score_cont": fc, "score_snap": fs,
           "targets": {"sb_s21_db": -28, "sb_s11_db": -20, "sb_A_pct": 99.0, "pb_low_s11_db": -16, "pb_low_max_il_db": 1.0, "il_2p0_db": 0.8, "pb_high_max_il_db": "1.00-1.05"}}
    (OUT / "turn3_space_mapping_c3_v3.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"c3_v3": p3, "pred": pred, "osm": osm, "rob": rob}, indent=1))


def stage_b():
    """Combined objective: score(HFSS c3_v2 + surrogate delta) + 0.3 * score(pure input-mapped surrogate).
    Selected because the stage-A ISM-only candidate failed the lower passband once anchored to measured c3_v2."""
    jp = OUT / "turn3_space_mapping_c3_v3.json"
    j = json.loads(jp.read_text(encoding="utf-8"))
    dl = j["fitted_offsets_mm"]
    fh, h11, h21 = load("c3_v2")
    k = np.round(fh * 100).astype(int)
    msk = ((fh <= 2.8 + 1e-9) & (k % 4 == 0)) | ((fh >= 3.3 - 1e-9) & (fh <= 3.7 + 1e-9) & (k % 2 == 0)) | ((fh >= 4.2 - 1e-9) & (k % 4 == 0))
    fd, H11, H21 = fh[msk], h11[msk], h21[msk]
    b11, b21 = sm.sparams(cl.C3_V2, dl, fd)
    mk = lambda x: {**cl.C3_V2, **dict(zip(DES, x))}

    def obj(x):
        a, b = sm.sparams(mk(x), dl, fd)
        return score(m3(fd, H11 + a - b11, H21 + b - b21)) + 0.3 * score(m3(fd, a, b))
    x0 = np.array([cl.C3_V2[q] for q in DES], float)
    best = None
    for g in (x0, np.array([j["c3_v3_params"][q] for q in DES], float), x0 * np.r_[0.97, 0.97, 1, 1, 1, 1, 1, 1, 1, 1]):
        r = minimize(obj, g, method="Nelder-Mead", options={"maxiter": 2500, "xatol": 0.02, "fatol": 1e-4, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    snap = np.array([round(v) if q == "ra_ohm" else round(v * 10) / 10 for q, v in zip(DES, best.x)], float)
    cur = obj(snap)
    for _ in range(5):
        imp = False
        for i, q in enumerate(DES):
            st = 2.0 if q == "ra_ohm" else 0.1
            for d in (-st, st):
                tt = snap.copy(); tt[i] = round(tt[i] + d, 1)
                v = obj(tt)
                if v < cur - 1e-5:
                    snap, cur, imp = tt, v, True
        if not imp:
            break
    p = {q: (round(v, 1) if q.endswith("_mm") else float(v)) for q, v in mk(snap).items()}
    A11, A21 = sm.sparams(p, dl, fh); C11, C21 = sm.sparams(cl.C3_V2, dl, fh)
    rob = {}
    for nm, dd in {"2pt_fit": dl, "stubs-0.1": {**dl, "dl_stub13": dl["dl_stub13"] - 0.1, "dl_stub2": dl["dl_stub2"] - 0.1},
                   "stubs+0.1": {**dl, "dl_stub13": dl["dl_stub13"] + 0.1, "dl_stub2": dl["dl_stub2"] + 0.1},
                   "turn2_offsets": json.loads((OUT / "turn2_space_mapping_c3_v2.json").read_text(encoding="utf-8"))["fitted_offsets_mm"]}.items():
        a, b = sm.sparams(p, dd, fh); c, e = sm.sparams(cl.C3_V2, dd, fh)
        rob[nm] = {"osm": m3(fh, h11 + a - c, h21 + b - e), "ism": m3(fh, a, b)}
    j["stage_A_ism_only_candidate"] = {"params": j.pop("c3_v3_params"), "prediction": j.pop("c3_v3_surrogate_prediction"),
                                       "osm_check": j.pop("output_space_mapping_check (HFSS c3_v2 + surrogate delta)"), "robustness": j.pop("robustness"),
                                       "rejected_reason": "anchored to HFSS c3_v2 it predicts lower-passband max IL 1.35 dB and S11 -13.2 dB"}
    j["stage_B_selected"] = {"label": STATUS, "objective": "score(HFSS c3_v2 + surrogate delta) + 0.3*score(input-mapped surrogate)",
                             "c3_v3_params": p, "prediction_osm_anchored_to_hfss_c3_v2": m3(fh, h11 + A11 - C11, h21 + A21 - C21),
                             "prediction_input_mapped": m3(fh, A11, A21), "robustness": rob, "score_snap": cur,
                             "caveat": "large steps in len_mid/len_off/len_pm relative to c3_v2 reduce the validity of the first-order output-space correction"}
    jp.write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(j["stage_B_selected"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stage_b":
        stage_b()
    else:
        main()
        stage_b()