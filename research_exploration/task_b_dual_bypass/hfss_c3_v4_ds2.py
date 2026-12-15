"""Task B dual-bypass HFSS Turn 8: c3_v4_dStub2 (len_stub2_mm 14.0 -> 14.5 mm only) + full-wave HFSS 2x2 Jacobian.

Same protocol as hfss_c3_v4_ds13.py (SetupMulti 2.8/3.5/4.2 GHz multi-freq adaptive, MaxDeltaS 0.01, 24 passes,
SaveFields False, Sweep1 Interpolating 2-5 GHz 301 pts). Jacobian from three converged same-protocol HFSS native.s2p:
c3_v4 (base), c3_v4_dStub13 (+0.5 mm len_stub_mm), c3_v4_dStub2 (+0.5 mm len_stub2_mm).
Run: C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe hfss_c3_v4_ds2.py [--post-only]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_c3_v4_ds13 as ds  # noqa: E402  (sets hc case to dStub13 on import; overridden below)
import hfss_core3 as hc  # noqa: E402
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE, SHORT = "c3_v4_dStub2", "c3_v4_ds2"
DIFF = {k: (cl.C3_V4[k], cl.CASES[CASE][k]) for k in cl.C3_V4 if cl.C3_V4[k] != cl.CASES[CASE][k]}
assert DIFF == {"len_stub2_mm": (14.0, 14.5)}, DIFF
D_MM = 0.5
hc.set_case(CASE)
hc.SETUP_NAME = "SetupMulti"
hc.EXPECTED_RLC = 2
ARCH = hc.ARCH
B = hc.OUT_BASE
REF, D13 = B / "hfss_c3_v4", B / "hfss_c3_v4_dStub13"   # READ-ONLY
WORK_DIR = hc.WORK_ROOT / SHORT
ds.ARCH = ARCH   # ds.plot writes to ds.ARCH


def solve() -> None:
    hc.pv4.hf.configure_setup = ds.configure_setup_multi
    hc.pv4.hf.solve_and_export = ds.solve_export
    hf.assert_ascii_short_path(WORK_DIR, max_len=200)
    orig = hc.pv4.build_and_solve_parametric_v4

    def build_alias(layout_fn, params, var_meta, meta, **kw):
        assert layout_fn(params)["board_mm"] == cl.build_layout(cl.C3_V4, hc.ORIENT)["board_mm"]
        final = orig(layout_fn, params, var_meta, dict(meta, case_id=SHORT, design_name="TBBP_c3_v4_dStub2"), **kw)
        dst = final.parent / CASE
        shutil.move(hf.long_path(final), hf.long_path(dst))
        (dst / f"{SHORT}.aedt").rename(dst / f"{CASE}.aedt")
        r = dst / f"{SHORT}.aedtresults"
        if r.is_dir():
            Path(hf.long_path(r)).rename(hf.long_path(dst / f"{CASE}.aedtresults"))
        evb = json.loads((dst / "evidence.json").read_text(encoding="utf-8"))
        evb.update(model_path=str(dst / f"{CASE}.aedt"), model_sha256=sha256_file(dst / f"{CASE}.aedt"), touchstone_path=str(dst / "native.s2p"),
                   note_rename=f"solved as {SHORT} in the short work dir, archived as {CASE}")
        (dst / "evidence.json").write_text(json.dumps(evb, indent=2, ensure_ascii=False), encoding="utf-8")
        return dst
    hc.pv4.build_and_solve_parametric_v4 = build_alias
    hc.solve()
    shutil.copy2(WORK_DIR / "setupmulti_props.json", ARCH / "setupmulti_props.json")


def m(fe):
    return {"tz1": fe["all_local_minima_3p15_3p85"][0]["parabolic_ghz"] if fe["all_local_minima_3p15_3p85"] else fe["tz1"]["parabolic_ghz"],
            "tz2": fe["tz2_highest_local_minimum"]["parabolic_ghz"] if fe["tz2_highest_local_minimum"] else None,
            "f1_low": fe["lower_edge"]["f_1p0dB_ghz"], "f15_low": fe["lower_edge"]["f_1p5dB_ghz"],
            "f1_high": fe["upper_edge"]["f_1p0dB_ghz"], "f15_high": fe["upper_edge"]["f_1p5dB_ghz"],
            "il_2p8": fe["lower_edge"]["il_2p80_db"], "il_4p2": fe["upper_edge"]["il_4p20_db"]}


def post() -> None:
    from rf_agent.m5_m6_research import normalized_jacobian_analysis
    hc.report()
    ev_p = ARCH / "evidence.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    fa, fb, fc = ds.feats(ARCH / "native.s2p"), ds.feats(REF / "native.s2p"), ds.feats(D13 / "native.s2p")
    ma, mb, mc = m(fa), m(fb), m(fc)
    delta = {k: (None if ma[k] is None or mb[k] is None else round((ma[k] - mb[k]) * (1.0 if k.startswith("il") else 1000.0), 3)) for k in ma}
    units = {k: ("dB" if k.startswith("il") else "MHz") for k in ma}
    sb_new = ev[f"metrics_{CASE}"]["stopband_3p3_3p7"]
    sb_ref = json.loads((REF / "evidence.json").read_text(encoding="utf-8"))["metrics_c3_v4"]["stopband_3p3_3p7"]
    kk = ["max_s21_db", "max_s21_freq_ghz", "max_s11_db", "max_s11_freq_ghz", "max_s22_db", "min_a1_pct", "min_a1_freq_ghz", "min_a2_pct"]
    ev["single_variable_experiment"] = {
        "changed": {"len_stub2_mm (c3_l_Stub2)": list(DIFF["len_stub2_mm"]), "delta_mm": D_MM}, "board_mm_identical_to_c3_v4": True,
        "reference": {"aedt_path": str(REF / "c3_v4.aedt"), "aedt_sha256": sha256_file(REF / "c3_v4.aedt"), "touchstone_path": str(REF / "native.s2p"), "touchstone_sha256": sha256_file(REF / "native.s2p")},
        "features": {CASE: {k: v for k, v in fa.items() if k != "_arr"}, "c3_v4": {k: v for k, v in fb.items() if k != "_arr"}},
        "metrics": {CASE: ma, "c3_v4": mb}, "delta_vs_c3_v4": delta, "delta_units": units,
        "sensitivity_per_mm": {k: (None if v is None else round(v / D_MM, 3)) for k, v in delta.items()},
        "stopband_3p3_3p7": {CASE: {k: sb_new[k] for k in kk}, "c3_v4": {k: sb_ref[k] for k in kk},
                             "all_5_hard_specs_pass": {CASE: bool(all(sb_new[k] for k in ("pass_s21", "pass_s11", "pass_s22", "pass_a1", "pass_a2")))}},
        "method": "TZ_1 = lowest, TZ_2 = highest interior local minimum of |S21| < -25 dB in 3.15-3.85 GHz (3-pt parabolic); edges = linear IL crossing, lower scanned up from 2.5 GHz, upper scanned down from 4.5 GHz.",
    }
    ev_p.write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    ds.plot(fa["_arr"], fb["_arr"])
    src = ARCH / "c3_v4_dStub13_vs_c3_v4.png"
    if src.is_file():
        src.replace(ARCH / "c3_v4_dStub2_vs_c3_v4.png")
    _relabel_plot(fa["_arr"], fb["_arr"])
    # ---------------- Jacobian
    arch = {"c3_v4": REF, "c3_v4_dStub13": D13, CASE: ARCH}
    conv = {}
    for k, p in arch.items():
        e = json.loads((p / "evidence.json").read_text(encoding="utf-8"))
        conv[k] = {"gate_passed": e["convergence"]["gate_passed"], "passes": e["convergence"]["passes"], "final_max_delta_s": e["convergence"]["final_max_delta_s"],
                   "aedt_sha256": sha256_file(p / f"{k}.aedt"), "native_s2p_sha256": sha256_file(p / "native.s2p"), "native_s2p": str(p / "native.s2p")}
    assert all(v["gate_passed"] for v in conv.values())
    def col(mx, my, keys, scale):
        return [(mx[k] - my[k]) * scale / D_MM for k in keys]
    out = {"source_label": "HFSS_2026_1_FULLWAVE_NATIVE_S2P (SetupMulti 2.8/3.5/4.2 GHz multi-frequency adaptive, Sweep1 301 pts)",
           "archives": conv, "variables": ["len_stub_mm", "len_stub2_mm"], "step_mm": D_MM, "finite_difference": "forward, one-sided, base c3_v4",
           "metrics": {"c3_v4": mb, "c3_v4_dStub13": mc, CASE: ma}, "sets": {}}
    sets = {"edges_1dB": (["f1_low", "f1_high"], 1000.0, "MHz/mm", [10.0, 10.0], "dy = 10 MHz"),
            "il_edges": (["il_2p8", "il_4p2"], 1.0, "dB/mm", [0.05, 0.05], "dy = 0.05 dB"),
            "edges_1p5dB": (["f15_low", "f15_high"], 1000.0, "MHz/mm", [10.0, 10.0], "dy = 10 MHz"),
            "zeros": (["tz1", "tz2"], 1000.0, "MHz/mm", [10.0, 10.0], "dy = 10 MHz")}
    for name, (keys, sc, unit, dy, dyn) in sets.items():
        J = np.array([col(mc, mb, keys, sc), col(ma, mb, keys, sc)]).T   # rows metrics, cols vars
        na = normalized_jacobian_analysis(J, [D_MM, D_MM], dy, ["len_stub_mm", "len_stub2_mm"], keys,
                                          source_label="HFSS_2026_1_FULLWAVE_NATIVE_S2P", signed_response=True)
        c1, c2 = J[:, 0], J[:, 1]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(c1, c2) / (np.linalg.norm(c1) * np.linalg.norm(c2)))))))
        sv = np.linalg.svd(J, compute_uv=False)
        out["sets"][name] = {
            "rows": keys, "cols": ["d(len_stub_mm)", "d(len_stub2_mm)"], "J_raw": J.round(4).tolist(), "unit": unit,
            "raw_column_angle_deg": round(ang, 2), "decoupling_angle_deg_from_orthogonal": round(abs(90.0 - ang), 2),
            "raw_singular_values": sv.round(4).tolist(), "raw_condition_number": round(float(sv[0] / sv[1]), 3) if sv[1] > 1e-12 else None,
            "determinant": round(float(np.linalg.det(J)), 4),
            "cross_talk": {"knob1_offdiag_over_diag (|J[1,0]|/|J[0,0]|)": round(abs(J[1, 0]) / abs(J[0, 0]), 3) if J[0, 0] else None,
                           "knob2_offdiag_over_diag (|J[0,1]|/|J[1,1]|)": round(abs(J[0, 1]) / abs(J[1, 1]), 3) if J[1, 1] else None},
            "normalization": dyn, "normalized_jacobian_analysis": na}
    (ARCH / "fullwave_jacobian_2x2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"delta": delta, "sb": ev["single_variable_experiment"]["stopband_3p3_3p7"],
                      "J": {k: {q: v[q] for q in ("J_raw", "raw_column_angle_deg", "raw_condition_number", "raw_singular_values", "cross_talk", "determinant")} for k, v in out["sets"].items()},
                      "na_edges": {q: out["sets"]["edges_1dB"]["normalized_jacobian_analysis"].get(q) for q in ("condition_number", "singular_values", "min_pairwise_angle_deg", "effective_rank_entropy")}},
                     indent=1, default=float))


def _relabel_plot(a, b) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(15, 12))
    for col, (lo, hi) in enumerate(((2.5, 3.4), (3.6, 4.5))):
        for row, (k, lab, yl) in enumerate(((1, "|S21| (dB)", (-60, 0)), (2, "|S11| (dB)", (-40, 0)), (3, "A1 (%)", (0, 100)))):
            ax = axs[row, col]
            ax.plot(a[0], a[k], "C3-", lw=1.8, label="c3_v4_dStub2 (len_stub2 14.5)")
            ax.plot(b[0], b[k], "C0--", lw=1.4, label="c3_v4 (len_stub2 14.0)")
            ax.set_xlim(lo, hi); ax.set_ylim(*yl); ax.grid(alpha=0.3); ax.set_ylabel(lab)
            if row == 0:
                ax2 = ax.inset_axes([0.05, 0.08, 0.42, 0.42]) if col == 0 else ax.inset_axes([0.53, 0.08, 0.42, 0.42])
                ax2.plot(a[0], -a[1], "C3-"); ax2.plot(b[0], -b[1], "C0--"); ax2.set_xlim(lo, hi); ax2.set_ylim(0, 2.0)
                ax2.axhline(1.0, color="gray", ls=":"); ax2.axhline(1.5, color="gray", ls=":"); ax2.set_title("IL (dB)", fontsize=8); ax2.tick_params(labelsize=7)
            ax.axvspan(3.3, 3.7, color="red", alpha=0.06)
            ax.axvspan(*((2.0, 2.8) if col == 0 else (4.2, 5.0)), color="green" if col == 0 else "blue", alpha=0.06)
            ax.legend(fontsize=8, loc="upper right" if row else "lower left")
        axs[2, col].set_xlabel("Frequency (GHz)")
    axs[0, 0].set_title("Lower passband edge 2.5-3.4 GHz"); axs[0, 1].set_title("Upper passband edge 3.6-4.5 GHz")
    fig.suptitle("HFSS 2026.1 native.s2p (SetupMulti): c3_v4_dStub2 vs c3_v4, only len_stub2 14.0 -> 14.5 mm")
    fig.tight_layout(); fig.savefig(ARCH / "c3_v4_dStub2_vs_c3_v4.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    if not ap.parse_args().post_only:
        solve()
    post()