"""Task B dual-bypass, HFSS phase Turn 1: Core3_ctrl c3_v1 parametric HFSS 2026.1 build/solve, metrics, 3D audit, plot.

Conventions copied from research_exploration/hfss_r3_task_b_step1.py (read-only) via the same v4 builder
(rf_agent.devices_v4.parametric_hfss_v4.build_and_solve_parametric_v4): design-level variables only, RO4350B 0.762 mm,
solid 35 um copper with solve_inside=False, ground vias united with Ground (z in [-h, 0], face contact with the
bottom GND top face and the top-copper bottom face), XY RLC sheets at z=t, YZ lumped ports flush at x=0 / x=board_x
with +z integration line, 35 mm airbox with all model solids subtracted and radiation on the 6 outer faces.
Setup1 follows this turn's directive: 3.5 GHz single adaptive frequency, MaxDeltaS 0.01, 16 passes, 2 converged passes;
Sweep1 Interpolating 2-5 GHz, 301 points.

Run ONLY with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe.
  --solve   one HFSS solve (c3_v1) + archive + evidence.json
  --audit   independent headless 3D audit of the archived c3_v1.aedt (no solve)
  --report  recompute metrics from native.s2p, write evidence.json and c3_v1_sparam.png
Electrical conclusions come only from native.s2p. Circuit numbers are tagged 候选，电路级预测，未经 HFSS 验证.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time
import types
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # dual_bypass_circuit imports scipy.optimize at module level; the HFSS venv has no scipy and the layout needs none.
    import scipy.optimize  # noqa: F401
except ImportError:
    _sc, _so = types.ModuleType("scipy"), types.ModuleType("scipy.optimize")

    def _na(*_a, **_k):
        raise RuntimeError("scipy is not available in the HFSS venv (layout generation does not use it)")

    _so.differential_evolution = _na
    _so.minimize = _na
    _sc.optimize = _so
    sys.modules["scipy"], sys.modules["scipy.optimize"] = _sc, _so

import core3_layout as cl  # noqa: E402
from rf_agent.devices_v4 import parametric_hfss_v4 as pv4  # noqa: E402
from rf_agent.devices_v4.common_v4 import dry_check_layout  # noqa: E402
from rf_agent.evidence_reliability import _parse_convergence, parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "c3_v1"   # overridden by --case
SUB = pv4.SUBSTRATE_PRESETS["RO4350B_0762"]
WORK_ROOT = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp")
OUT_BASE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
STAGE_ROOT = OUT_BASE / "_stage_hfss"
ARCH = OUT_BASE / "hfss_c3_v1"
C3V1_DIR = OUT_BASE / "hfss_c3_v1"
B9_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3" / "b9_r3_sv_wa1"   # READ-ONLY
B9_FROZEN = {"sb_s11": -15.176, "sb_s22": -15.282, "sb_s21": -29.663, "sb_a1": 96.855, "sb_a2": 96.928,
             "pb_low_max_il": 1.415, "pb_low_max_il_f": 2.8, "pb_high_max_il": 1.455, "pb_high_max_il_f": 4.2}
STATUS = "候选，电路级预测，未经 HFSS 验证"
ORIENT = {"sh1": +1, "sh2": +1}    # inward/inward, as selected by core3_layout.py
MAX_DELTA_S, MAX_PASSES = 0.01, 16
PARAMS = dict(cl.C3_V1)
CASE_PASSES = {"c3_v1": 16, "c3_v2": 24, "c3_v3": 24, "c3_v4": 24, "c3_v4_dStub13": 24, "c3_v4_openR": 24, "c3_v4_dStub2": 24}
CASE_ADAPT = {"c3_v4": [2.8, 3.5, 4.2], "c3_v4_dStub13": [2.8, 3.5, 4.2], "c3_v4_openR": [2.8, 3.5, 4.2], "c3_v4_dStub2": [2.8, 3.5, 4.2]}   # multi-frequency adaptive cases (SetupMulti, see hfss_c3_v4.py)
SETUP_NAME = "Setup1"
EXPECTED_RLC = 2   # c3_v4_openR sets 0


def set_case(case: str) -> None:
    global CASE, ARCH, PARAMS, MAX_PASSES
    CASE, ARCH, PARAMS, MAX_PASSES = case, OUT_BASE / f"hfss_{case}", dict(cl.CASES[case]), CASE_PASSES[case]

_D = {
    "w50_mm": ("c3_w_Feed50", "50 ohm feed width", "Port Z0", "locked"),
    "w_pm_mm": ("c3_w_PortMatch", "Port-match section width", "Passband match"),
    "len_pm_mm": ("c3_l_PortMatch", "Port-match section length", "Passband match"),
    "w_off_mm": ("c3_w_Off", "Node-to-stub offset width", "Stopband node transform"),
    "len_off_mm": ("c3_l_Off", "Node-to-stub offset length", "Stopband node transform"),
    "w_stub_mm": ("c3_w_Stub13", "Outer open stub s1/s3 width", "Main notch Q"),
    "len_stub_mm": ("c3_l_Stub13", "Outer open stub s1/s3 length", "Main notch f0"),
    "w_stub2_mm": ("c3_w_Stub2", "Centre open stub s2 width", "Centre notch Q"),
    "len_stub2_mm": ("c3_l_Stub2", "Centre open stub s2 length", "Centre notch f0"),
    "w_mid_mm": ("c3_w_Mid", "Inter-stub line width", "Stopband impedance"),
    "len_mid_mm": ("c3_l_Mid", "Inter-stub spacing", "Pole spacing"),
    "w_a1_mm": ("c3_w_Abs1", "Absorber stage-1 width", "Absorber coupling"),
    "len_a1_mm": ("c3_l_Abs1", "Absorber stage-1 length", "Absorber phase"),
    "w_sh1_mm": ("c3_w_Sh1", "Shorted stub 1 width", "Absorber BPF BW"),
    "len_sh1_mm": ("c3_l_Sh1", "Shorted stub 1 length", "Absorber resonance 1"),
    "w_a2_mm": ("c3_w_Abs2", "Absorber stage-2 width", "Absorber inverter"),
    "len_a2_mm": ("c3_l_Abs2", "Absorber stage-2 length", "Absorber stage spacing"),
    "w_sh2_mm": ("c3_w_Sh2", "Shorted stub 2 width", "Absorber BPF selectivity"),
    "len_sh2_mm": ("c3_l_Sh2", "Shorted stub 2 length", "Absorber resonance 2"),
    "ra_ohm": ("c3_R_Abs", "0805 absorber resistor", "Stopband dissipation match"),
}
VAR_META = {k: {"var": v[0], "unit": "ohm" if k.endswith("_ohm") else "mm", "desc": v[1], "controls": v[2],
                "role": v[3] if len(v) > 3 else "independent"} for k, v in _D.items()}
assert set(VAR_META) == set(PARAMS)
assert not any(m["var"].startswith("$") for m in VAR_META.values())


def layout_fn(p: dict[str, float]) -> dict[str, Any]:
    lay = cl.build_layout(p, ORIENT)
    return {k: lay[k] for k in ("board_mm", "rects", "polygons", "vias", "resistors", "ports")}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ----------------------------------------------------------------------------------------------- metrics
def db(z) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))


def s2p_metrics(path: Path) -> dict[str, Any]:
    ts = parse_touchstone(path, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"], complex)
    s11, s21, s12, s22 = S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1]
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    il = -db(s21)
    msk = lambda lo, hi: (f >= lo - 1e-7) & (f <= hi + 1e-7)
    at = lambda arr, fv: round(float(arr[int(np.argmin(abs(f - fv)))]), 3)

    def ext(arr, m, fn):
        idx = np.where(m)[0]
        i = idx[int(fn(arr[idx]))]
        return round(float(arr[i]), 3), round(float(f[i]), 3)

    sb = msk(3.3, 3.7)
    out: dict[str, Any] = {"touchstone": str(path), "touchstone_sha256": sha256_file(path), "n_points": int(len(f)),
                           "f_start_ghz": round(float(f[0]), 4), "f_stop_ghz": round(float(f[-1]), 4),
                           "port_names": ts.get("port_names")}
    s21v, s21f = ext(db(s21), sb, np.argmax)
    s11v, s11f = ext(db(s11), sb, np.argmax)
    s22v, s22f = ext(db(s22), sb, np.argmax)
    a1v, a1f = ext(a1, sb, np.argmin)
    a2v, a2f = ext(a2, sb, np.argmin)
    nv, nf = ext(db(s21), msk(2.0, 5.0), np.argmin)
    out["stopband_3p3_3p7"] = {
        "max_s21_db": s21v, "max_s21_freq_ghz": s21f, "margin_s21_vs_-20dB": round(-20.0 - s21v, 3),
        "max_s11_db": s11v, "max_s11_freq_ghz": s11f, "margin_s11_vs_-15dB": round(-15.0 - s11v, 3),
        "max_s22_db": s22v, "max_s22_freq_ghz": s22f, "margin_s22_vs_-15dB": round(-15.0 - s22v, 3),
        "min_a1_pct": a1v, "min_a1_freq_ghz": a1f, "margin_a1_vs_95pct": round(a1v - 95.0, 3),
        "min_a2_pct": a2v, "min_a2_freq_ghz": a2f, "margin_a2_vs_95pct": round(a2v - 95.0, 3),
        "pass_s21": s21v <= -20.0, "pass_s11": s11v <= -15.0, "pass_s22": s22v <= -15.0, "pass_a1": a1v >= 95.0, "pass_a2": a2v >= 95.0,
        "at_3p5_ghz": {"s11_db": at(db(s11), 3.5), "s22_db": at(db(s22), 3.5), "s21_db": at(db(s21), 3.5), "a1_pct": at(a1, 3.5), "a2_pct": at(a2, 3.5)},
        "global_notch_2_5ghz": {"min_s21_db": nv, "freq_ghz": nf},
    }
    for key, lo, hi, edge in (("passband_lower_2p0_2p8", 2.0, 2.8, 2.8), ("passband_upper_4p2_5p0", 4.2, 5.0, 4.2)):
        m = msk(lo, hi)
        ilv, ilf = ext(il, m, np.argmax)
        s11b, s11bf = ext(db(s11), m, np.argmax)
        s22b, s22bf = ext(db(s22), m, np.argmax)
        out[key] = {"max_il_db": ilv, "max_il_freq_ghz": ilf, f"il_at_{edge}_ghz_db": at(il, edge),
                    "mean_il_db": round(float(il[m].mean()), 3), "max_s11_db": s11b, "max_s11_freq_ghz": s11bf,
                    "max_s22_db": s22b, "max_s22_freq_ghz": s22bf, "n_points": int(m.sum())}
    out["_arrays"] = {"f": f, "s11": db(s11), "s21": db(s21), "s22": db(s22), "a1": a1, "a2": a2}
    return out


def strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "_arrays"}


# ----------------------------------------------------------------------------------------------- solve
def _conv_record(path: Path, target_limit: float) -> dict[str, Any]:
    """Non-raising replacement: record the convergence gate instead of aborting before archival."""
    conv = _parse_convergence(path)
    conv["gate_passed"] = bool(conv["converged"] and conv["delta_s"] is not None and conv["target"] is not None
                               and 0 <= conv["delta_s"] <= conv["target"] <= target_limit + 1e-9
                               and (conv["consecutive"] or 0) >= (conv["required_consecutive"] or 99) >= 2)
    return conv


def solve() -> int:
    hf.assert_ascii_short_path(WORK_ROOT / CASE, max_len=200)
    lay = cl.build_layout(PARAMS, ORIENT)
    dry = dry_check_layout(layout_fn(PARAMS), expect_connected=False, expected_islands=3, case_id=CASE)
    rc = cl.rlc_checks(lay, PARAMS["ra_ohm"])
    if not all(r["current_line_axis"] == "X" and r["current_line_bridges_padS_padG"] for r in rc):
        raise RuntimeError(f"RLC current-line precheck failed: {rc}")
    pv4._verify_convergence_limit = _conv_record           # archive even if the 0.01 gate is missed (gate recorded)
    meta = {"case_id": CASE, "family_id": "task_b_dual_bypass_core3", "topology": "core3_ctrl_absf_t2lateral", "design_name": f"TBBP_{CASE}",
            "n_ports": 2, "center_ghz": 3.5, "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301,
            "airbox_margin_xy_mm": 35.0, "airbox_margin_z_mm": 35.0}
    t0, t0u = time.time(), utc()
    final = pv4.build_and_solve_parametric_v4(
        layout_fn, PARAMS, VAR_META, meta, substrate=SUB, grid_mm=0.1, max_delta_s=MAX_DELTA_S, max_passes=MAX_PASSES,
        adaptive_freqs_ghz=CASE_ADAPT.get(CASE), sweep_type="Interpolating", archive_root=STAGE_ROOT, work_root=WORK_ROOT, force_resolve=True)
    wall = time.time() - t0
    if ARCH.exists():
        raise FileExistsError(f"{ARCH} already exists; refusing to overwrite")
    shutil.move(hf.long_path(final), hf.long_path(ARCH))
    (ARCH / "evidence.json").replace(ARCH / "evidence_builder.json")
    run = {"hfss_start_utc": t0u, "hfss_end_utc": utc(), "wall_s": round(wall, 1), "dry_check": dry, "work_dir": str(WORK_ROOT / CASE),
           "stage_dir_moved_from": str(final)}
    hf.write_json(ARCH / "solve_run.json", run)
    try:
        STAGE_ROOT.rmdir()
    except OSError:
        pass
    print(f"[SOLVE] {CASE} done in {wall:.0f} s -> {ARCH}", flush=True)
    return report()


# ----------------------------------------------------------------------------------------------- report
def report() -> int:
    aedt, s2p = ARCH / f"{CASE}.aedt", ARCH / "native.s2p"
    evb = json.loads((ARCH / "evidence_builder.json").read_text(encoding="utf-8-sig"))
    conv = _conv_record(ARCH / "convergence.prop", MAX_DELTA_S)
    m = s2p_metrics(s2p)
    b9 = s2p_metrics(B9_DIR / "native.s2p")
    v1 = s2p_metrics(C3V1_DIR / "native.s2p") if CASE != "c3_v1" else None
    prev_cases = [c for c in sorted(cl.CASES) if c < CASE]
    prev = {c: s2p_metrics(OUT_BASE / f"hfss_{c}" / "native.s2p") for c in prev_cases if (OUT_BASE / f"hfss_{c}" / "native.s2p").is_file()}
    hist = _conv_history(ARCH / "convergence.prop")
    sm_p = OUT_BASE / "turn2_space_mapping_c3_v2.json"
    sm = json.loads(sm_p.read_text(encoding="utf-8")) if (CASE == "c3_v2" and sm_p.is_file()) else None
    sm3_p = OUT_BASE / "turn3_space_mapping_c3_v3.json"
    sm3 = json.loads(sm3_p.read_text(encoding="utf-8")) if (CASE == "c3_v3" and sm3_p.is_file()) else None
    lay = cl.build_layout(PARAMS, ORIENT)
    sbc, sbb = m["stopband_3p3_3p7"], b9["stopband_3p3_3p7"]
    lc, lb = m["passband_lower_2p0_2p8"], b9["passband_lower_2p0_2p8"]
    uc, ub = m["passband_upper_4p2_5p0"], b9["passband_upper_4p2_5p0"]
    cmp_rows = [
        ("SB 3.3-3.7 max S21 (dB)", sbc["max_s21_db"], sbb["max_s21_db"], B9_FROZEN["sb_s21"]),
        ("SB 3.3-3.7 max S11 (dB)", sbc["max_s11_db"], sbb["max_s11_db"], B9_FROZEN["sb_s11"]),
        ("SB 3.3-3.7 max S22 (dB)", sbc["max_s22_db"], sbb["max_s22_db"], B9_FROZEN["sb_s22"]),
        ("SB 3.3-3.7 min A1 (%)", sbc["min_a1_pct"], sbb["min_a1_pct"], B9_FROZEN["sb_a1"]),
        ("SB 3.3-3.7 min A2 (%)", sbc["min_a2_pct"], sbb["min_a2_pct"], B9_FROZEN["sb_a2"]),
        ("PB 2.0-2.8 max IL (dB)", lc["max_il_db"], lb["max_il_db"], B9_FROZEN["pb_low_max_il"]),
        ("PB 2.0-2.8 IL@2.8 (dB)", lc["il_at_2.8_ghz_db"], lb["il_at_2.8_ghz_db"], None),
        ("PB 2.0-2.8 mean IL (dB)", lc["mean_il_db"], lb["mean_il_db"], None),
        ("PB 2.0-2.8 max S11 (dB)", lc["max_s11_db"], lb["max_s11_db"], None),
        ("PB 4.2-5.0 max IL (dB)", uc["max_il_db"], ub["max_il_db"], B9_FROZEN["pb_high_max_il"]),
        ("PB 4.2-5.0 IL@4.2 (dB)", uc["il_at_4.2_ghz_db"], ub["il_at_4.2_ghz_db"], None),
        ("PB 4.2-5.0 mean IL (dB)", uc["mean_il_db"], ub["mean_il_db"], None),
        ("PB 4.2-5.0 max S11 (dB)", uc["max_s11_db"], ub["max_s11_db"], None),
    ]
    audit_p = ARCH / "audit_3d.json"
    ev = {
        "status": "SOLVED", "case_id": CASE, "solver": evb.get("solver"), "pyaedt_version": evb.get("pyaedt_version"),
        "evidence_rule": "Electrical values below are recomputed directly from native.s2p of this solve (AGENTS.md §1).",
        "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s2p), "touchstone_sha256": sha256_file(s2p),
        "convergence": {"passes": conv["passes"], "final_max_delta_s": conv["delta_s"], "target": conv["target"],
                        "consecutive": conv["consecutive"], "required_consecutive": conv["required_consecutive"],
                        "converged": conv["converged"], "gate_passed": conv["gate_passed"], "gate_limit": MAX_DELTA_S, "max_passes": MAX_PASSES,
                        "history": hist},
        "physical_validity": evb.get("physical_validity"),
        "setup": {SETUP_NAME: {"freq_ghz": 3.5, "MaxDeltaS": MAX_DELTA_S, "MaximumPasses": MAX_PASSES, "MinimumConvergedPasses": 2,
                             "adaptive": ("multi-frequency " + "/".join(f"{x:g}" for x in CASE_ADAPT[CASE]) + " GHz, SaveFields") if CASE in CASE_ADAPT else "single 3.5 GHz"},
                  "Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301, "parent_setup": SETUP_NAME},
                  "difference_vs_b9": f"b9_r3_sv_wa1 used multi-frequency adaptive (2.4/3.5/4.6 GHz) at MaxDeltaS 0.015 / 22 passes; {CASE} uses " + ("multi-frequency " + "/".join(f"{x:g}" for x in CASE_ADAPT[CASE]) + " GHz" if CASE in CASE_ADAPT else "the single 3.5 GHz adaptive point") + f" at 0.01 / {MAX_PASSES} passes."},
        "geometry": {
            "snapped_params": PARAMS, "grid_mm": 0.1, "design_variables": {VAR_META[k]["var"]: PARAMS[k] for k in PARAMS},
            "changes_vs_core3_ctrl": {"ra_ohm": [cl.CORE3["ra_ohm"], PARAMS["ra_ohm"]], "len_sh2_mm": [cl.CORE3["len_sh2_mm"], PARAMS["len_sh2_mm"]],
                                      "padS_len_x_mm": [cl.PAD_S_H, cl.PAD_S_LX_C3], "padS_width_y_mm": [cl.PAD_W, cl.PAD_S_WY_C3]},
            "ra_mode": "T2_lateral", "orientation": {"sh1": "inward", "sh2": "inward"},
            "padS_mm": {"len_x": cl.PAD_S_LX_C3, "width_y": cl.PAD_S_WY_C3, "overlap_into_arm_mm": cl.OV},
            "padG_mm": {"len_x": cl.PAD_G_H, "width_y": cl.PAD_W}, "pad_gap_mm": cl.PAD_GAP, "rlc_sheet_mm": [cl.R_SHEET, cl.R_SHEET],
            "via_radius_mm": cl.VIA_R, "via_z_span_mm": [-SUB.height_mm, 0.0],
            "via_note": "b9 convention: via cylinders z in [-h, 0] are united with Ground (face contact at z=-h) and touch the top copper bottom face at z=0; they are not extended into z in [0, t] to avoid overlapping SignalCopper.",
            "board_mm": lay["board_mm"], "nodes_x_mm": lay["nodes_x_mm"], "nodes_y_mm": lay["nodes_y_mm"],
            "resistors": evb.get("preflight", {}).get("resistors"), "ports": evb.get("preflight", {}).get("ports"),
            "airbox_extents_mm": evb.get("preflight", {}).get("airbox_extents_mm"), "copper_volume_check": evb.get("preflight", {}).get("copper_volume_check"),
            "layout_check_file": str(OUT_BASE / "turn8_core3_layout_check.json"),
        },
        f"metrics_{CASE}": strip(m),
        "baseline_b9_r3_sv_wa1": {"model_path": str(B9_DIR / "b9_r3_sv_wa1.aedt"), "model_sha256": sha256_file(B9_DIR / "b9_r3_sv_wa1.aedt"),
                                  "touchstone_path": str(B9_DIR / "native.s2p"), "touchstone_sha256": sha256_file(B9_DIR / "native.s2p"),
                                  "frozen_reference_values": B9_FROZEN, "recomputed_metrics": strip(b9)},
        "comparison_table_hfss_only": [{"metric": r[0], CASE: r[1], "b9_recomputed": r[2], "b9_frozen": r[3],
                                        f"delta_{CASE}_minus_b9": round(r[1] - r[2], 3)} for r in cmp_rows],
        "spec_compliance": {"stopband_all_pass": bool(all(sbc[k] for k in ("pass_s21", "pass_s11", "pass_s22", "pass_a1", "pass_a2"))),
                            "note": "Passband IL limit is not restated here; previous rounds used 0.5 dB (evaluate_task_b_r2_hfss)."},
        "circuit_reference_not_hfss": ({"label": STATUS, "circuit_level_prediction_unverified_by_hfss": True, "file": str(sm3_p),
                                        "space_mapping_method": sm3["method"], "fitted_offsets_mm_2pt": sm3["fitted_offsets_mm"],
                                        "calibration_check": {c: {k: v for k, v in d.items() if k.startswith("rms") or k == "surrogate_2pt"} for c, d in sm3["validation"].items()},
                                        "stage_A_rejected": sm3["stage_A_ism_only_candidate"], "stage_B_selected": sm3["stage_B_selected"]} if sm3 is not None else
                                       {"label": STATUS, "c3_v1_selection_file": str(OUT_BASE / "turn8_core3_layout_check.json") + "#c3_v1_selection"} if sm is None else
                                       {"label": STATUS, "circuit_level_prediction_unverified_by_hfss": True, "file": str(sm_p),
                                        "space_mapping_method": sm["method"], "fitted_offsets_mm": sm["fitted_offsets_mm"],
                                        "calibration_check_vs_c3_v1": {k: sm["validation_vs_c3_v1"][k] for k in sm["validation_vs_c3_v1"] if k.startswith(("rms", "stage1")) or k == "calibrated_surrogate_c3_v1"},
                                        "c3_v2_surrogate_prediction": sm["c3_v2_surrogate_prediction"],
                                        "robustness_of_prediction": sm.get("robustness_of_c3_v2_prediction")}),
        "previous_hfss_cases": {c: {"model_path": str(OUT_BASE / f"hfss_{c}" / f"{c}.aedt"), "model_sha256": sha256_file(OUT_BASE / f"hfss_{c}" / f"{c}.aedt"),
                                    "touchstone_path": str(OUT_BASE / f"hfss_{c}" / "native.s2p"), "touchstone_sha256": sha256_file(OUT_BASE / f"hfss_{c}" / "native.s2p"),
                                    "metrics": strip(mm_)} for c, mm_ in prev.items()},
        "c3_v1_reference_hfss": None if v1 is None else {"model_path": str(C3V1_DIR / "c3_v1.aedt"), "model_sha256": sha256_file(C3V1_DIR / "c3_v1.aedt"),
                                                         "touchstone_path": str(C3V1_DIR / "native.s2p"), "touchstone_sha256": sha256_file(C3V1_DIR / "native.s2p"),
                                                         "metrics": strip(v1)},
        "audit_3d": json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else "pending (run --audit)",
        "plot": str(ARCH / f"{CASE}_sparam.png"),
        "layout_check_file_case": str(OUT_BASE / (f"{CASE}_layout_check.json" if CASE != "c3_v1" else "turn8_core3_layout_check.json")),
        "written_utc": utc(),
    }
    if v1 is not None:
        for row in ev["comparison_table_hfss_only"]:
            key = row["metric"]
            for c, mm_ in prev.items():
                row[c] = _v1val(mm_, key)
    (ARCH / "evidence.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    ref_case = {"c3_v2": "c3_v1", "c3_v3": "c3_v2", "c3_v4": "c3_v3", "c3_v4_dStub13": "c3_v4", "c3_v4_openR": "c3_v4", "c3_v4_dStub2": "c3_v4"}.get(CASE, "c3_v1")
    plot(m, b9, prev.get(ref_case, v1), ref_case)
    print(json.dumps({"convergence": ev["convergence"], "table": ev["comparison_table_hfss_only"], "sb": strip(m)["stopband_3p3_3p7"]}, indent=1, ensure_ascii=False))
    return 0


def _v1val(v1, name):
    sb, lo, hi = v1["stopband_3p3_3p7"], v1["passband_lower_2p0_2p8"], v1["passband_upper_4p2_5p0"]
    return {"SB 3.3-3.7 max S21 (dB)": sb["max_s21_db"], "SB 3.3-3.7 max S11 (dB)": sb["max_s11_db"], "SB 3.3-3.7 max S22 (dB)": sb["max_s22_db"],
            "SB 3.3-3.7 min A1 (%)": sb["min_a1_pct"], "SB 3.3-3.7 min A2 (%)": sb["min_a2_pct"],
            "PB 2.0-2.8 max IL (dB)": lo["max_il_db"], "PB 2.0-2.8 IL@2.8 (dB)": lo["il_at_2.8_ghz_db"], "PB 2.0-2.8 mean IL (dB)": lo["mean_il_db"], "PB 2.0-2.8 max S11 (dB)": lo["max_s11_db"],
            "PB 4.2-5.0 max IL (dB)": hi["max_il_db"], "PB 4.2-5.0 IL@4.2 (dB)": hi["il_at_4.2_ghz_db"], "PB 4.2-5.0 mean IL (dB)": hi["mean_il_db"], "PB 4.2-5.0 max S11 (dB)": hi["max_s11_db"]}[name]


def _conv_history(path: Path) -> list[dict[str, Any]]:
    import re
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        mm = re.match(r"^\s*(\d+)\|\s*(\d+)\|\s*([0-9.eE+-]+|N/A)\|", ln)
        if mm:
            rows.append({"pass": int(mm.group(1)), "solved_elements": int(mm.group(2)),
                         "max_mag_delta_s": None if mm.group(3) == "N/A" else float(mm.group(3))})
    return rows


def plot(m, b9, v1=None, ref_name="c3_v1") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    a, b = m["_arrays"], b9["_arrays"]
    c = v1["_arrays"] if v1 is not None else None
    fig, axs = plt.subplots(3, 1, figsize=(12, 13), sharex=True)
    def bands(ax):
        ax.axvspan(3.3, 3.7, color="red", alpha=0.08, label="stopband 3.3-3.7")
        ax.axvspan(2.0, 2.8, color="green", alpha=0.06, label="passband 2.0-2.8")
        ax.axvspan(4.2, 5.0, color="blue", alpha=0.06, label="passband 4.2-5.0")
        ax.grid(alpha=0.3)
    ax = axs[0]; bands(ax)
    ax.plot(a["f"], a["s21"], "C0-", lw=1.8, label=f"{CASE} |S21|"); ax.plot(b["f"], b["s21"], "C0--", lw=1.2, label="b9_r3_sv_wa1 |S21|")
    if c is not None: ax.plot(c["f"], c["s21"], color="gray", ls=":", lw=1.2, label=f"{ref_name} |S21|")
    ax.axhline(-20, color="k", ls=":", lw=1); ax.set_ylabel("|S21| (dB)"); ax.set_ylim(-60, 1); ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"HFSS 2026.1 native.s2p: {CASE} vs " + (f"{ref_name} vs " if c is not None else "") + "frozen b9_r3_sv_wa1")
    ax = axs[1]; bands(ax)
    ax.plot(a["f"], a["s11"], "C3-", lw=1.8, label=f"{CASE} |S11|"); ax.plot(a["f"], a["s22"], "C1-", lw=1.0, label=f"{CASE} |S22|")
    if c is not None: ax.plot(c["f"], c["s11"], color="gray", ls=":", lw=1.2, label=f"{ref_name} |S11|"); ax.plot(c["f"], c["s22"], color="silver", ls=":", lw=0.8, label=f"{ref_name} |S22|")
    ax.plot(b["f"], b["s11"], "C3--", lw=1.2, label="b9 |S11|"); ax.plot(b["f"], b["s22"], "C1--", lw=0.8, label="b9 |S22|")
    ax.axhline(-15, color="k", ls=":", lw=1); ax.set_ylabel("|S11|, |S22| (dB)"); ax.set_ylim(-45, 1); ax.legend(fontsize=8, ncol=3)
    ax = axs[2]; bands(ax)
    ax.plot(a["f"], a["a1"], "C2-", lw=1.8, label=f"{CASE} A1"); ax.plot(a["f"], a["a2"], "C4-", lw=1.0, label=f"{CASE} A2")
    if c is not None: ax.plot(c["f"], c["a1"], color="gray", ls=":", lw=1.2, label=f"{ref_name} A1"); ax.plot(c["f"], c["a2"], color="silver", ls=":", lw=0.8, label=f"{ref_name} A2")
    ax.plot(b["f"], b["a1"], "C2--", lw=1.2, label="b9 A1"); ax.plot(b["f"], b["a2"], "C4--", lw=0.8, label="b9 A2")
    ax.axhline(95, color="k", ls=":", lw=1); ax.set_ylabel("A = 1-|S11|²-|S21|² (%)"); ax.set_xlabel("Frequency (GHz)"); ax.set_ylim(0, 100); ax.legend(fontsize=8, ncol=2)
    ax.set_xlim(2.0, 5.0)
    fig.tight_layout(); fig.savefig(ARCH / f"{CASE}_sparam.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------------------------- 3D audit
def _mm(v) -> float:
    s = str(v).strip().lower().replace("mm", "")
    return float(s)


def _native_current_line(aedt: Path, bname: str):
    """Read the two CurrentLine GeometryPosition XYZ entries of an RLC boundary from the native .aedt text."""
    import re
    txt = aedt.read_text(encoding="utf-8", errors="replace")
    i = txt.find(f"$begin '{bname}'")
    j = txt.find(f"$end '{bname}'", i)
    blk = txt[i:j]
    k = blk.find("$begin 'CurrentLine'")
    blk = blk[k:blk.find("$end 'CurrentLine'", k)]
    pts = re.findall(r"XPosition='([^']+)'\s+YPosition='([^']+)'\s+ZPosition='([^']+)'", blk)
    if len(pts) != 2:
        return None, None
    return [_mm(v) for v in pts[0]], [_mm(v) for v in pts[1]]


def audit() -> int:
    from ansys.aedt.core import Desktop, Hfss
    aedt_src = ARCH / f"{CASE}.aedt"
    dv = json.loads((ARCH / "design_variables.json").read_text(encoding="utf-8-sig"))
    tmp = WORK_ROOT / f"_3d_{CASE}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    staged = tmp / aedt_src.name
    shutil.copy2(aedt_src, staged)
    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    app = None
    payload: dict[str, Any] = {}
    try:
        app = Hfss(project=str(staged), version="2026.1", non_graphical=True, new_desktop=False, close_on_exit=False, remove_lock=True)
        m = app.modeler
        solids = sorted(str(n) for n in m.solid_names)
        sheets = sorted(str(n) for n in m.sheet_names)
        cu = [n for n in solids if str(m[n].material_name).lower() == "copper"]
        pec = [n for n in solids if str(m[n].material_name).lower() == "pec"]
        cu_si = {n: bool(m[n].solve_inside) for n in cu}
        proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
        des_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
        missing = sorted({v["name"] for v in dv["variables"]} - set(des_vars))
        dollar = [v for v in des_vars + proj_vars if v.startswith("$")]
        bnds, rlc, ports, rad = [], [], [], []
        for bd in app.boundaries:
            rec = {"name": str(bd.name), "type": str(bd.type)}
            props = dict(bd.props) if bd.props else {}
            if "rlc" in rec["type"].lower():
                st_f, en_f = _native_current_line(aedt_src, rec["name"])
                try:
                    along_x = abs(st_f[0] - en_f[0]) > 1e-6 and abs(st_f[1] - en_f[1]) < 1e-6 and abs(st_f[2] - en_f[2]) < 1e-6
                except Exception:
                    st_f = en_f = None
                    along_x = False
                rec.update({"current_line_start_mm": st_f, "current_line_end_mm": en_f, "current_line_along_X": bool(along_x),
                            "resistance": props.get("Resistance"), "objects": props.get("Objects")})
                rlc.append(rec)
            elif "port" in rec["type"].lower():
                ports.append(rec)
            elif "radiation" in rec["type"].lower():
                rec["faces"] = props.get("Faces")
                rad.append(rec)
            bnds.append(rec)
        sig_bb = [round(float(v), 4) for v in m["SignalCopper"].bounding_box]
        gnd_bb = [round(float(v), 4) for v in m["Ground"].bounding_box]
        sub_bb = [round(float(v), 4) for v in m["Substrate"].bounding_box]
        air_bb = [round(float(v), 4) for v in m["AirBox"].bounding_box]
        sheet_bb = {n: [round(float(v), 4) for v in m[n].bounding_box] for n in sheets}
        h, t = SUB.height_mm, SUB.copper_thickness_mm
        stack_ok = (abs(sig_bb[2]) < 1e-4 and abs(sig_bb[5] - t) < 1e-4 and abs(gnd_bb[2] + h + t) < 1e-4
                    and abs(sub_bb[2] + h) < 1e-4 and abs(sub_bb[5]) < 1e-4)
        sub_mat = app.materials[str(m["Substrate"].material_name)]
        er = float(sub_mat.permittivity.value) if hasattr(sub_mat.permittivity, "value") else float(sub_mat.permittivity)
        tdv = sub_mat.dielectric_loss_tangent
        tand = float(tdv.value) if hasattr(tdv, "value") else float(tdv)
        # views
        views = []
        orig_sig, orig_gnd = float(m["SignalCopper"].transparency), float(m["Ground"].transparency)
        for tag, vname in (("iso", "isometric"), ("xy", "xy"), ("xz", "xz")):
            if tag == "xy":
                m["SignalCopper"].transparency = 0.45
                m["Ground"].transparency = 0.78
            else:
                m["SignalCopper"].transparency = orig_sig
                m["Ground"].transparency = orig_gnd
            tp = tmp / f"view_{tag}.png"
            app.plot(show=False, output_file=str(tp), plot_air_objects=False, view=vname, show_grid=True, clean_files=True)
            if tp.is_file() and tp.stat().st_size > 512:
                shutil.copy2(tp, ARCH / f"view_{tag}.png")
                views.append({"view": vname, "path": str(ARCH / f"view_{tag}.png")})
        checks = {
            "units_mm": str(m.model_units) == "mm",
            "copper_solve_inside_false": bool(cu) and not any(cu_si.values()),
            "no_pec_solids": not pec,
            "no_dollar_project_vars": not proj_vars and not dollar,
            "all_design_vars_present": not missing,
            f"rlc_count_eq_{EXPECTED_RLC}_and_current_lines_along_X": len(rlc) == EXPECTED_RLC and all(r["current_line_along_X"] for r in rlc),
            f"rlc_sheet_objects_eq_{EXPECTED_RLC}": len([n for n in sheets if n.startswith("Ra_")]) == EXPECTED_RLC,
            "two_lumped_ports": len(ports) == 2,
            "radiation_boundary_present": len(rad) >= 1,
            "stackup_z_ok": bool(stack_ok),
            "substrate_er_tand": abs(er - SUB.er) < 1e-6 and abs(tand - SUB.tand) < 1e-9,
            "three_views": len(views) == 3,
        }
        payload = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(),
                   "aedt_path": str(aedt_src), "aedt_sha256": sha256_file(aedt_src), "units": str(m.model_units),
                   "copper_solids": cu_si, "pec_solids": pec, "project_vars": proj_vars, "design_var_count": len(des_vars),
                   "missing_vars": missing, "substrate": {"material": str(m["Substrate"].material_name), "er": er, "tand": tand},
                   "bounding_boxes_mm": {"SignalCopper": sig_bb, "Ground": gnd_bb, "Substrate": sub_bb, "AirBox": air_bb, "sheets": sheet_bb},
                   "rlc": rlc, "ports": ports, "radiation": rad, "boundaries": bnds, "views": views}
    finally:
        try:
            if app is not None:
                app.release_desktop(close_projects=True, close_desktop=True)
            else:
                desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)
    (ARCH / "audit_3d.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload.get("status"), "checks": payload.get("checks"), "rlc": payload.get("rlc")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solve", action="store_true")
    g.add_argument("--audit", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--case", default="c3_v1", choices=sorted(cl.CASES))
    a = ap.parse_args()
    set_case(a.case)
    raise SystemExit(solve() if a.solve else audit() if a.audit else report())