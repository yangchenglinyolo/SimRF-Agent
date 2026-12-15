"""Task B dual-bypass HFSS Turn 7: c3_v4_openR open-resistor causal control.

Identical to c3_v4 (same params, copper, vias, pads, ports, board 78.0 x 53.3 mm, airbox) except that the two
Lumped RLC sheets/boundaries (Ra_L_0805, Ra_R_0805) are not created: layout_fn returns resistors = [], so the 1.0 mm
padS-padG gap is left empty. Same protocol as hfss_c3_v4_ds13.py: SetupMulti multi-freq 2.8/3.5/4.2 GHz, MaxDeltaS 0.01,
24 passes, 2 converged, SaveFields False, Sweep1 Interpolating 2-5 GHz 301 pts under SetupMulti.
Run: C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe hfss_c3_v4_openr.py [--post-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_c3_v4_ds13 as ds  # reuse SetupMulti (SaveFields False) + solve/export + feature helpers  # noqa: E402
import hfss_core3 as hc  # noqa: E402
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "c3_v4_openR"
SHORT = "c3_v4_openr"
assert cl.CASES[CASE] == cl.C3_V4
hc.set_case(CASE)
hc.SETUP_NAME = "SetupMulti"
hc.EXPECTED_RLC = 0
ARCH = hc.ARCH
REF = hc.OUT_BASE / "hfss_c3_v4"   # READ-ONLY
REF_PB = REF / "c3_v4_power_balance.json"
WORK_DIR = hc.WORK_ROOT / SHORT


_ORIG_LAYOUT_FN = hc.layout_fn


def layout_open(p):
    lay = _ORIG_LAYOUT_FN(p)
    lay = dict(lay)
    lay["resistors"] = []
    return lay


def solve() -> None:
    hc.pv4.hf.configure_setup = ds.configure_setup_multi
    hc.pv4.hf.solve_and_export = ds.solve_export
    hc.layout_fn = layout_open
    hc.cl.rlc_checks = lambda lay, ra: [{"current_line_axis": "X", "current_line_bridges_padS_padG": True}]   # no RLC in this control
    hf.assert_ascii_short_path(WORK_DIR, max_len=200)
    orig_build = hc.pv4.build_and_solve_parametric_v4

    def build_alias(layout_fn, params, var_meta, meta, **kw):
        lay = layout_fn(params)
        ref_lay = cl.build_layout(cl.C3_V4, hc.ORIENT)
        assert lay["rects"] == ref_lay["rects"] and lay["vias"] == ref_lay["vias"] and lay["ports"] == ref_lay["ports"] and lay["board_mm"] == ref_lay["board_mm"]
        assert lay["resistors"] == []
        meta = dict(meta, case_id=SHORT, design_name="TBBP_c3_v4_openR")
        final = orig_build(layout_fn, params, var_meta, meta, **kw)
        dst = final.parent / CASE
        shutil.move(hf.long_path(final), hf.long_path(dst))
        (dst / f"{SHORT}.aedt").rename(dst / f"{CASE}.aedt")
        r_old = dst / f"{SHORT}.aedtresults"
        if r_old.is_dir():
            Path(hf.long_path(r_old)).rename(hf.long_path(dst / f"{CASE}.aedtresults"))
        evb = json.loads((dst / "evidence.json").read_text(encoding="utf-8"))
        evb.update(model_path=str(dst / f"{CASE}.aedt"), model_sha256=sha256_file(dst / f"{CASE}.aedt"), touchstone_path=str(dst / "native.s2p"),
                   note_rename=f"solved as {SHORT} in the short work dir, archived as {CASE}")
        (dst / "evidence.json").write_text(json.dumps(evb, indent=2, ensure_ascii=False), encoding="utf-8")
        return dst
    hc.pv4.build_and_solve_parametric_v4 = build_alias
    hc.solve()
    shutil.copy2(WORK_DIR / "setupmulti_props.json", ARCH / "setupmulti_props.json")


def pts(path: Path) -> dict:
    ts = parse_touchstone(path, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"], complex)
    db = lambda z: 20 * np.log10(np.maximum(np.abs(z), 1e-15))
    a1 = 100 * (1 - abs(S[:, 0, 0]) ** 2 - abs(S[:, 1, 0]) ** 2)
    a2 = 100 * (1 - abs(S[:, 1, 1]) ** 2 - abs(S[:, 0, 1]) ** 2)
    sb = (f >= 3.3 - 1e-9) & (f <= 3.7 + 1e-9)
    out = {}
    for fv in (2.8, 3.5, 4.2):
        i = int(np.argmin(abs(f - fv)))
        out[f"{fv:.2f}G"] = {"il_db": round(float(-db(S[i, 1, 0])), 3), "s21_db": round(float(db(S[i, 1, 0])), 3), "s11_db": round(float(db(S[i, 0, 0])), 3),
                             "s22_db": round(float(db(S[i, 1, 1])), 3), "a1_pct": round(float(a1[i]), 3), "a2_pct": round(float(a2[i]), 3)}
    j = lambda arr, fn: (round(float(fn(arr[sb])), 3), round(float(f[sb][np.argmax(arr[sb]) if fn is np.max else np.argmin(arr[sb])]), 3))
    out["stopband_3p3_3p7"] = {"min_a1_pct": j(a1, np.min), "max_a1_pct": j(a1, np.max), "min_a2_pct": j(a2, np.min), "max_a2_pct": j(a2, np.max),
                               "max_s11_db": j(db(S[:, 0, 0]), np.max), "max_s22_db": j(db(S[:, 1, 1]), np.max), "max_s21_db": j(db(S[:, 1, 0]), np.max),
                               "min_s21_db": j(db(S[:, 1, 0]), np.min), "mean_a1_pct": round(float(a1[sb].mean()), 3)}
    return out, (f, db(S[:, 1, 0]), db(S[:, 0, 0]), a1)


def post() -> None:
    hc.report()
    ev_p = ARCH / "evidence.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    o, oa = pts(ARCH / "native.s2p")
    l, la = pts(REF / "native.s2p")
    dA = {}
    for k in ("2.80G", "3.50G", "4.20G"):
        dA[k] = {q: round(l[k][q] - o[k][q], 3) for q in o[k]}
    sbo, sbl = o["stopband_3p3_3p7"], l["stopband_3p3_3p7"]
    dA["stopband_3p3_3p7"] = {q: round(sbl[q][0] - sbo[q][0], 3) if isinstance(sbl[q], tuple | list) else round(sbl[q] - sbo[q], 3) for q in sbl}
    pb = json.loads(REF_PB.read_text(encoding="utf-8"))["power_balance"]
    ev["causal_control_open_resistor"] = {
        "loaded_case": {"name": "c3_v4", "aedt_path": str(REF / "c3_v4.aedt"), "aedt_sha256": sha256_file(REF / "c3_v4.aedt"),
                        "touchstone_path": str(REF / "native.s2p"), "touchstone_sha256": sha256_file(REF / "native.s2p")},
        "open_case": {"name": CASE, "aedt_path": ev["model_path"], "aedt_sha256": ev["model_sha256"], "touchstone_path": ev["touchstone_path"], "touchstone_sha256": ev["touchstone_sha256"]},
        "only_difference": "Lumped RLC sheets + boundaries Ra_L_0805 / Ra_R_0805 removed; 1.0 mm padS-padG gap left empty. Copper rects, vias, ports, board, airbox, setup identical (asserted against core3_layout.build_layout(C3_V4)).",
        "loaded_c3_v4": l, "open_c3_v4_openR": o,
        "loaded_minus_open (A in percentage points, S in dB)": dA,
        "interpretation_rule": "A_loaded - A_open shows how much of the port power deficit depends on the resistor termination (port-level causal evidence). Exact per-channel dissipation shares (resistors / conductor / dielectric / radiation) are taken only from the 3D field integrals in hfss_c3_v4/c3_v4_power_balance.json, not from this difference.",
        "c3_v4_3d_field_shares_reference": {k: {q: pb[k][q] for q in ("p_resistors_gap_total_pct", "p_cond_pct", "p_diel_pct", "p_rad_pct", "conservation_residual_pct")} for k in pb},
        "c3_v4_3d_field_file": str(REF_PB), "c3_v4_3d_field_file_sha256": sha256_file(REF_PB),
    }
    ev_p.write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    plot(oa, la)
    print(json.dumps({"open": o, "loaded": l, "delta": dA}, indent=1, default=float))


def plot(o, l) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    for ax, k, lab, yl, thr in ((axs[0], 1, "|S21| (dB)", (-60, 1), -20), (axs[1], 2, "|S11| (dB)", (-45, 1), -15), (axs[2], 3, "A1 = 1-|S11|²-|S21|² (%)", (0, 100), 95)):
        for lo, hi, c in ((2.0, 2.8, "green"), (3.3, 3.7, "red"), (4.2, 5.0, "blue")):
            ax.axvspan(lo, hi, color=c, alpha=0.06)
        ax.plot(l[0], l[k], "C0-", lw=1.8, label="c3_v4 (Ra = 139 ohm, loaded)")
        ax.plot(o[0], o[k], "C3--", lw=1.6, label="c3_v4_openR (RLC removed, gap open)")
        ax.axhline(thr, color="k", ls=":", lw=0.9); ax.set_ylim(*yl); ax.set_ylabel(lab); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    axs[2].set_xlabel("Frequency (GHz)"); axs[2].set_xlim(2.0, 5.0)
    axs[0].set_title("HFSS 2026.1 native.s2p (SetupMulti 2.8/3.5/4.2): c3_v4 vs open-resistor control c3_v4_openR")
    fig.tight_layout(); fig.savefig(ARCH / "c3_v4_openR_vs_c3_v4.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    if not ap.parse_args().post_only:
        solve()
    post()