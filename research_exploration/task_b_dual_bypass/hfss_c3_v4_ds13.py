"""Task B dual-bypass HFSS Turn 6: c3_v4_dStub13 single-variable full-wave experiment (len_stub_mm 14.7 -> 15.2 mm).

Same protocol as hfss_c3_v4.py: SetupMulti multi-frequency adaptive 2.8/3.5/4.2 GHz, MaxDeltaS 0.01, 24 passes,
2 converged passes, Sweep1 Interpolating 2-5 GHz 301 pts under SetupMulti. Difference from c3_v4: SaveFields=False
and no field extraction. Only len_stub_mm changes (asserted).
Run: C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe hfss_c3_v4_ds13.py [--post-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_core3 as hc  # noqa: E402
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "c3_v4_dStub13"
SETUP = "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
DIFF = {k: (cl.C3_V4[k], cl.C3_V4_DSTUB13[k]) for k in cl.C3_V4 if cl.C3_V4[k] != cl.C3_V4_DSTUB13[k]}
assert DIFF == {"len_stub_mm": (14.7, 15.2)}, DIFF
D_MM = 0.5
hc.set_case(CASE)
hc.SETUP_NAME = SETUP
ARCH = hc.ARCH
REF = hc.OUT_BASE / "hfss_c3_v4"   # READ-ONLY
WORK_DIR = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\c3_v4_ds13")
hc.WORK_ROOT_CASE_DIR = "c3_v4_ds13"


def configure_setup_multi(app, center_ghz=3.5, start_ghz=2.0, stop_ghz=5.0, points=301, max_passes=24, sweep_type="Interpolating", **_kw):
    setup = app.create_setup(name=SETUP, Frequency=f"{center_ghz}GHz", MaximumPasses=max_passes, MinimumConvergedPasses=2, MaxDeltaS=0.01)
    setup.props["SaveFields"] = False
    setup.enable_adaptive_setup_multifrequency(frequencies=[f"{f:g}GHz" for f in FREQS], max_delta_s=0.01)
    setup.props["MaximumPasses"] = max_passes
    setup.props["MinimumConvergedPasses"] = 2
    setup.update()
    sweep = app.create_linear_count_sweep(setup=SETUP, unit="GHz", start_frequency=start_ghz, stop_frequency=stop_ghz,
                                          num_of_freq_points=points, name="Sweep1", save_fields=False, sweep_type=sweep_type,
                                          interpolation_tol=0.5, interpolation_max_solutions=250)
    return setup, sweep


def solve_export(app, run_dir: Path, touchstone_name: str, design_payload: dict, project_stem: str = "project", **_kw) -> dict:
    hf.assert_ascii_short_path(run_dir, max_len=200)
    project_path = run_dir / f"{project_stem}.aedt"
    so = next(s for s in app.setups if s.name == SETUP)
    hf.write_json(run_dir / "setupmulti_props.json", {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in dict(so.props).items()})
    app.save_project(str(project_path))
    t0 = time.monotonic()
    ok = app.analyze_setup(SETUP, blocking=True, use_auto_settings=False, cores=4)
    res = {"solved": bool(ok), "setup_solved_flag": bool(getattr(so, "is_solved", False)), "adaptive_s": round(time.monotonic() - t0, 1)}
    if not ok:
        hf._write_messages(app, run_dir / "solver_log.txt")
        raise RuntimeError("SetupMulti analyze failed")
    t1 = time.monotonic()
    sw = app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4)
    res["sweep_solved"], res["sweep_s"] = bool(sw), round(time.monotonic() - t1, 1)
    if not sw:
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
    tsn = run_dir / touchstone_name
    if not app.export_touchstone(setup=SETUP, sweep="Sweep1", output_file=str(tsn), renormalization=True, impedance=50) or not tsn.is_file():
        raise RuntimeError("Sweep1 touchstone export failed")
    app.save_project(str(project_path))
    res["touchstone_sha256"] = hf.sha256_file(tsn)
    res["project_sha256"] = hf.sha256_file(project_path)
    res["design_payload"] = design_payload
    hf.write_json(run_dir / "design_variables.json", design_payload)
    (run_dir / "touchstone_sha256.txt").write_text(f"{res['touchstone_sha256']}  {touchstone_name}\n", encoding="utf-8")
    hf.write_json(run_dir / "run_summary.json", res)
    return res


def solve() -> None:
    hc.pv4.hf.configure_setup = configure_setup_multi
    hc.pv4.hf.solve_and_export = solve_export
    # work dir name must be c3_v4_ds13 (short): builder uses work_root / case_id, so stage via a temporary case id alias
    hc.hf.assert_ascii_short_path(WORK_DIR, max_len=200)
    orig_build = hc.pv4.build_and_solve_parametric_v4

    def build_alias(layout_fn, params, var_meta, meta, **kw):
        meta = dict(meta)
        meta["case_id"] = "c3_v4_ds13"
        meta["design_name"] = "TBBP_c3_v4_dStub13"
        final = orig_build(layout_fn, params, var_meta, meta, **kw)
        dst = final.parent / CASE
        shutil.move(hf.long_path(final), hf.long_path(dst))
        for ext in (".aedt",):
            (dst / f"c3_v4_ds13{ext}").rename(dst / f"{CASE}{ext}")
        res_old = dst / "c3_v4_ds13.aedtresults"
        if res_old.is_dir():
            Path(hf.long_path(res_old)).rename(hf.long_path(dst / f"{CASE}.aedtresults"))
        evb = json.loads((dst / "evidence.json").read_text(encoding="utf-8"))
        evb["model_path"] = str(dst / f"{CASE}.aedt")
        evb["model_sha256"] = sha256_file(dst / f"{CASE}.aedt")
        evb["touchstone_path"] = str(dst / "native.s2p")
        evb["note_rename"] = "solved as c3_v4_ds13 in the short work dir, archived as c3_v4_dStub13 (AEDT project file renamed after solve)"
        (dst / "evidence.json").write_text(json.dumps(evb, indent=2, ensure_ascii=False), encoding="utf-8")
        return dst
    hc.pv4.build_and_solve_parametric_v4 = build_alias
    hc.solve()
    shutil.copy2(WORK_DIR / "setupmulti_props.json", ARCH / "setupmulti_props.json")


def il_cross(f, il, thr, lo, hi, rising_up=True):
    """Interpolated frequency where IL crosses thr inside [lo, hi]; scan upward (lower edge) or downward (upper edge)."""
    idx = np.where((f >= lo - 1e-9) & (f <= hi + 1e-9))[0]
    seq = idx if rising_up else idx[::-1]
    for a, b in zip(seq[:-1], seq[1:]):
        if il[a] < thr <= il[b]:
            return round(float(f[a] + (thr - il[a]) * (f[b] - f[a]) / (il[b] - il[a])), 5)
    return None


def feats(path: Path) -> dict:
    ts = parse_touchstone(path, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"], complex)
    s21 = 20 * np.log10(np.abs(S[:, 1, 0]))
    il = -s21
    s11 = 20 * np.log10(np.abs(S[:, 0, 0]))
    m1 = (f >= 3.15 - 1e-9) & (f <= 3.55 + 1e-9)
    m2 = (f >= 3.55 - 1e-9) & (f <= 3.85 + 1e-9)
    i1 = np.where(m1)[0][np.argmin(s21[m1])]
    i2 = np.where(m2)[0][np.argmin(s21[m2])]

    def parab(i):  # sub-grid zero position (3-point parabola on dB)
        if 0 < i < len(f) - 1:
            y0, y1, y2 = s21[i - 1], s21[i], s21[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                return float(f[i] + 0.5 * (y0 - y2) / den * (f[1] - f[0]))
        return float(f[i])
    i28, i42 = int(np.argmin(abs(f - 2.8))), int(np.argmin(abs(f - 4.2)))
    a1 = 100 * (1 - np.abs(S[:, 0, 0]) ** 2 - np.abs(S[:, 1, 0]) ** 2)
    loc = [i for i in range(2, len(f) - 2) if s21[i] == s21[i - 2:i + 3].min() and s21[i] < -25 and 3.15 <= f[i] <= 3.85]
    tz_all = [{"grid_ghz": round(float(f[i]), 3), "parabolic_ghz": round(parab(i), 4), "s21_db": round(float(s21[i]), 3)} for i in loc]
    # highest-frequency interior local minimum = upper zero (TZ_2); lowest = TZ_1
    tz2_int = tz_all[-1] if tz_all else None
    return {"all_local_minima_3p15_3p85": tz_all, "tz2_highest_local_minimum": tz2_int,
            "tz1": {"grid_ghz": round(float(f[i1]), 3), "parabolic_ghz": round(parab(i1), 4), "s21_db": round(float(s21[i1]), 3)},
            "tz2": {"grid_ghz": round(float(f[i2]), 3), "parabolic_ghz": round(parab(i2), 4), "s21_db": round(float(s21[i2]), 3),
                    "note": "edge-of-window minimum" if i2 in (np.where(m2)[0][0], np.where(m2)[0][-1]) else "interior minimum"},
            "lower_edge": {"f_1p0dB_ghz": il_cross(f, il, 1.0, 2.5, 3.4, True), "f_1p5dB_ghz": il_cross(f, il, 1.5, 2.5, 3.4, True),
                           "il_2p80_db": round(float(il[i28]), 4), "s11_2p80_db": round(float(s11[i28]), 3), "a1_2p80_pct": round(float(a1[i28]), 3)},
            "upper_edge": {"f_1p0dB_ghz": il_cross(f, il, 1.0, 3.6, 4.5, False), "f_1p5dB_ghz": il_cross(f, il, 1.5, 3.6, 4.5, False),
                           "il_4p20_db": round(float(il[i42]), 4), "s11_4p20_db": round(float(s11[i42]), 3), "a1_4p20_pct": round(float(a1[i42]), 3)},
            "_arr": (f, s21, s11, a1)}


def post() -> None:
    hc.report()
    ev_p = ARCH / "evidence.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    a, b = feats(ARCH / "native.s2p"), feats(REF / "native.s2p")

    def dd(x, y, scale=1000.0):
        return None if x is None or y is None else round((x - y) * scale, 2)
    delta = {
        "tz1_shift_mhz": dd(a["tz1"]["parabolic_ghz"], b["tz1"]["parabolic_ghz"]), "tz1_shift_mhz_grid": dd(a["tz1"]["grid_ghz"], b["tz1"]["grid_ghz"]),
        "tz2_shift_mhz": dd(a["tz2_highest_local_minimum"]["parabolic_ghz"], b["tz2_highest_local_minimum"]["parabolic_ghz"]),
        "tz2_shift_mhz_grid": dd(a["tz2_highest_local_minimum"]["grid_ghz"], b["tz2_highest_local_minimum"]["grid_ghz"]),
        "tz2_note": "TZ_2 = highest-frequency interior local minimum of |S21| (< -25 dB) in 3.15-3.85 GHz; the literal 3.55-3.85 window minimum of c3_v4_dStub13 falls on the 3.55 GHz window edge (shallow ripple between minima), so it is not a zero.",
        "lower_f1p0_shift_mhz": dd(a["lower_edge"]["f_1p0dB_ghz"], b["lower_edge"]["f_1p0dB_ghz"]),
        "lower_f1p5_shift_mhz": dd(a["lower_edge"]["f_1p5dB_ghz"], b["lower_edge"]["f_1p5dB_ghz"]),
        "upper_f1p0_shift_mhz": dd(a["upper_edge"]["f_1p0dB_ghz"], b["upper_edge"]["f_1p0dB_ghz"]),
        "upper_f1p5_shift_mhz": dd(a["upper_edge"]["f_1p5dB_ghz"], b["upper_edge"]["f_1p5dB_ghz"]),
        "il_2p80_delta_db": dd(a["lower_edge"]["il_2p80_db"], b["lower_edge"]["il_2p80_db"], 1.0),
        "il_4p20_delta_db": dd(a["upper_edge"]["il_4p20_db"], b["upper_edge"]["il_4p20_db"], 1.0),
    }
    per_mm = {k.replace("_note", "_note"): v for k, v in []} or {k.replace("_mhz", "_mhz_per_mm").replace("_db", "_db_per_mm"): (None if v is None else round(v / D_MM, 3)) for k, v in delta.items() if not k.endswith("_note")}
    sb_new, sb_ref = ev[f"metrics_{CASE}"]["stopband_3p3_3p7"], json.loads((REF / "evidence.json").read_text(encoding="utf-8"))["metrics_c3_v4"]["stopband_3p3_3p7"]
    keys = ["max_s21_db", "max_s21_freq_ghz", "max_s11_db", "max_s11_freq_ghz", "max_s22_db", "min_a1_pct", "min_a1_freq_ghz", "min_a2_pct"]
    ev["single_variable_experiment"] = {
        "changed": {"len_stub_mm (c3_l_Stub13)": list(DIFF["len_stub_mm"]), "delta_mm": D_MM}, "all_other_params_identical_to_c3_v4": True,
        "board_mm": {"c3_v4": json.loads((REF / "evidence.json").read_text(encoding="utf-8"))["geometry"]["board_mm"], CASE: ev["geometry"]["board_mm"]},
        "reference": {"aedt_path": str(REF / "c3_v4.aedt"), "aedt_sha256": sha256_file(REF / "c3_v4.aedt"), "touchstone_path": str(REF / "native.s2p"), "touchstone_sha256": sha256_file(REF / "native.s2p")},
        "features": {CASE: {k: v for k, v in a.items() if k != "_arr"}, "c3_v4": {k: v for k, v in b.items() if k != "_arr"}},
        "delta_vs_c3_v4": delta, "sensitivity_per_mm": per_mm,
        "stopband_3p3_3p7": {CASE: {k: sb_new[k] for k in keys}, "c3_v4": {k: sb_ref[k] for k in keys},
                             "all_5_hard_specs_pass": {CASE: bool(all(sb_new[k] for k in ("pass_s21", "pass_s11", "pass_s22", "pass_a1", "pass_a2"))),
                                                       "c3_v4": bool(all(sb_ref[k] for k in ("pass_s21", "pass_s11", "pass_s22", "pass_a1", "pass_a2")))}},
        "method": "TZ = min |S21| in window on 301-pt native.s2p (grid) plus 3-point parabolic refinement; edge frequencies = linear interpolation of IL(f) crossing; lower edge scanned upward from 2.5 GHz, upper edge downward from 4.5 GHz.",
        "surrogate_precheck": {"label": hc.STATUS, "file": str(hc.OUT_BASE / "turn6_surrogate_dStub13_precheck.json")},
    }
    ev_p.write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    plot(a["_arr"], b["_arr"])
    print(json.dumps(ev["single_variable_experiment"], indent=1, ensure_ascii=False, default=float))


def plot(a, b) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(15, 12))
    for col, (lo, hi) in enumerate(((2.5, 3.4), (3.6, 4.5))):
        for row, (k, lab, yl) in enumerate(((1, "|S21| (dB)", (-60, 0)), (2, "|S11| (dB)", (-40, 0)), (3, "A1 (%)", (0, 100)))):
            ax = axs[row, col]
            ax.plot(a[0], a[k], "C3-", lw=1.8, label="c3_v4_dStub13 (len_stub 15.2)")
            ax.plot(b[0], b[k], "C0--", lw=1.4, label="c3_v4 (len_stub 14.7)")
            ax.set_xlim(lo, hi); ax.set_ylim(*yl); ax.grid(alpha=0.3); ax.set_ylabel(lab)
            if row == 0:
                for t in (-1.0, -1.5):
                    ax.axhline(t, color="gray", ls=":", lw=0.8)
                ax2 = ax.inset_axes([0.05, 0.08, 0.42, 0.42]) if col == 0 else ax.inset_axes([0.53, 0.08, 0.42, 0.42])
                ax2.plot(a[0], -a[1], "C3-"); ax2.plot(b[0], -b[1], "C0--"); ax2.set_xlim(lo, hi); ax2.set_ylim(0, 2.0)
                ax2.axhline(1.0, color="gray", ls=":"); ax2.axhline(1.5, color="gray", ls=":"); ax2.set_title("IL (dB)", fontsize=8); ax2.tick_params(labelsize=7)
            if col == 0:
                ax.axvspan(2.0, 2.8, color="green", alpha=0.06); ax.axvspan(3.3, 3.7, color="red", alpha=0.06)
            else:
                ax.axvspan(4.2, 5.0, color="blue", alpha=0.06); ax.axvspan(3.3, 3.7, color="red", alpha=0.06)
            ax.legend(fontsize=8, loc="upper right" if row else "lower left")
        axs[2, col].set_xlabel("Frequency (GHz)")
    axs[0, 0].set_title("Lower passband edge 2.5-3.4 GHz"); axs[0, 1].set_title("Upper passband edge 3.6-4.5 GHz")
    fig.suptitle("HFSS 2026.1 native.s2p (SetupMulti): c3_v4_dStub13 vs c3_v4, only len_stub 14.7 -> 15.2 mm")
    fig.tight_layout(); fig.savefig(ARCH / "c3_v4_dStub13_vs_c3_v4.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    if not ap.parse_args().post_only:
        solve()
    post()