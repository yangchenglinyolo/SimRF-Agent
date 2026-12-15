"""Round 2 Task B (3.5 GHz ABSF) — HFSS 2026.1 Verification Loop (STRICT cap <= 5 NEW solves).

Solves:
1. b4_r2_sv_ls     : Single-variable causal test on frozen b3_absf_v3 (ls_mm: 14.1 -> 13.8 mm)
2. b5_r2_b1_sir    : Idea B1 — Stepped-impedance resonator (SIR) shorted-stub absorptive arms
3. b6_r2_b2_stagger: Idea B2 — Stagger-tuned asymmetric L/R absorptive arms (bidirectional S11 & S22)
4. b7_r2_best_rev1 : Physics-directed revision #1 on best R2 mechanism
5. b8_r2_best_rev2 : Physics-directed revision #2 (skipped if all targets already pass)

Then runs full HFSS Power Balance Audit + 3D Audit on the best Round 2 archive.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.common_v4 import _db_arr, _run_candidates_v4, _score_rows, dry_check_layout
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.evidence_reliability import sha256_file
from rf_agent.physics_reduction import compile_first_principle_symptom_vector
from research_exploration.hfss_power_balance import audit_power_balance
from research_exploration.hfss_task_b_absf import B_ABSF_VAR_META, b_absorptive_layout

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]
ARCHIVE_B2 = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r2"
WORK_B2 = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb2")
HARD_SOLVE_CAP = 5

B3_FROZEN_PARAMS = {
    "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 14.1, "wm_mm": 1.8, "l_mid_mm": 13.9,
    "l_off_mm": 14.4, "wa1_mm": 0.7, "la1_mm": 13.1, "wsh1_mm": 5.0, "lsh1_mm": 12.8,
    "wa2_mm": 0.3, "la2_mm": 15.4, "wsh2_mm": 5.0, "lsh2_mm": 12.8, "ra_ohm": 70.0,
}

B1_SIR_META = {
    "w50_mm": {"var": "y_BS_w_Feed50", "unit": "mm", "desc": "50 ohm main feed", "role": "locked", "controls": "Port Z0"},
    "ws_mm": {"var": "x_BS_w_Stub", "unit": "mm", "desc": "Main open stub width", "role": "independent", "controls": "Main stopband Q"},
    "ls_mm": {"var": "y_BS_l_Stub", "unit": "mm", "desc": "Main open stub length", "role": "independent", "controls": "Main notch f0"},
    "wm_mm": {"var": "y_BS_w_Mid", "unit": "mm", "desc": "Mid line width", "role": "independent", "controls": "Mid match"},
    "l_mid_mm": {"var": "x_BS_l_Mid", "unit": "mm", "desc": "Main stub spacing", "role": "independent", "controls": "2-pole flatness"},
    "l_off_mm": {"var": "x_BS_l_Off", "unit": "mm", "desc": "Offset line length", "role": "independent", "controls": "Absorptive phase"},
    "wa1_mm": {"var": "x_BS_w_Abs1", "unit": "mm", "desc": "Absorber stage 1 width", "role": "independent", "controls": "Absorber coupling"},
    "la1_mm": {"var": "y_BS_l_Abs1", "unit": "mm", "desc": "Absorber stage 1 length", "role": "independent", "controls": "Absorber phase"},
    "wa2_mm": {"var": "x_BS_w_Abs2", "unit": "mm", "desc": "Absorber stage 2 width", "role": "independent", "controls": "Impedance inverter"},
    "la2_mm": {"var": "y_BS_l_Abs2", "unit": "mm", "desc": "Absorber stage 2 length", "role": "independent", "controls": "Stage 2 spacing"},
    "wsh1a_mm": {"var": "y_BS_w_Sh1a", "unit": "mm", "desc": "SIR stub 1 inner width", "role": "independent", "controls": "SIR step 1 impedance"},
    "lsh1a_mm": {"var": "x_BS_l_Sh1a", "unit": "mm", "desc": "SIR stub 1 inner length", "role": "independent", "controls": "SIR step 1 length"},
    "wsh1b_mm": {"var": "y_BS_w_Sh1b", "unit": "mm", "desc": "SIR stub 1 shorted tip width", "role": "independent", "controls": "SIR step 1 tip Z"},
    "lsh1b_mm": {"var": "x_BS_l_Sh1b", "unit": "mm", "desc": "SIR stub 1 shorted tip length", "role": "independent", "controls": "SIR step 1 resonance"},
    "wsh2a_mm": {"var": "y_BS_w_Sh2a", "unit": "mm", "desc": "SIR stub 2 inner width", "role": "independent", "controls": "SIR step 2 impedance"},
    "lsh2a_mm": {"var": "x_BS_l_Sh2a", "unit": "mm", "desc": "SIR stub 2 inner length", "role": "independent", "controls": "SIR step 2 length"},
    "wsh2b_mm": {"var": "y_BS_w_Sh2b", "unit": "mm", "desc": "SIR stub 2 shorted tip width", "role": "independent", "controls": "SIR step 2 tip Z"},
    "lsh2b_mm": {"var": "x_BS_l_Sh2b", "unit": "mm", "desc": "SIR stub 2 shorted tip length", "role": "independent", "controls": "SIR step 2 resonance"},
    "ra_ohm": {"var": "g_BS_R_Abs", "unit": "ohm", "desc": "0805 resistor", "role": "independent", "controls": "Dissipation match"},
}

B2_STAG_META = {
    "w50_mm": {"var": "y_BT_w_Feed50", "unit": "mm", "desc": "50 ohm feed", "role": "locked", "controls": "Port Z0"},
    "ws_mm": {"var": "x_BT_w_Stub", "unit": "mm", "desc": "Main stub width", "role": "independent", "controls": "Stopband BW"},
    "ls_mm": {"var": "y_BT_l_Stub", "unit": "mm", "desc": "Main stub length", "role": "independent", "controls": "Main notch f0"},
    "wm_mm": {"var": "y_BT_w_Mid", "unit": "mm", "desc": "Mid line width", "role": "independent", "controls": "Mid match"},
    "l_mid_mm": {"var": "x_BT_l_Mid", "unit": "mm", "desc": "Mid separation", "role": "independent", "controls": "2-pole flatness"},
    "l_off_l_mm": {"var": "x_BT_l_OffL", "unit": "mm", "desc": "Left offset length", "role": "independent", "controls": "Left phase"},
    "l_off_r_mm": {"var": "x_BT_l_OffR", "unit": "mm", "desc": "Right offset length", "role": "independent", "controls": "Right phase"},
    "wa1_l_mm": {"var": "x_BT_w_Abs1L", "unit": "mm", "desc": "Left arm width", "role": "independent", "controls": "Left coupling"},
    "la1_l_mm": {"var": "y_BT_l_Abs1L", "unit": "mm", "desc": "Left arm length", "role": "independent", "controls": "Left phase"},
    "wsh1_l_mm": {"var": "y_BT_w_Sh1L", "unit": "mm", "desc": "Left stub 1 width", "role": "independent", "controls": "Left BW"},
    "lsh1_l_mm": {"var": "x_BT_l_Sh1L", "unit": "mm", "desc": "Left stub 1 length", "role": "independent", "controls": "Left f1"},
    "lsh2_l_mm": {"var": "x_BT_l_Sh2L", "unit": "mm", "desc": "Left stub 2 length", "role": "independent", "controls": "Left f2"},
    "ra_l_ohm": {"var": "g_BT_R_AbsL", "unit": "ohm", "desc": "Left 0805 R", "role": "independent", "controls": "Left match"},
    "wa1_r_mm": {"var": "x_BT_w_Abs1R", "unit": "mm", "desc": "Right arm width", "role": "independent", "controls": "Right coupling"},
    "la1_r_mm": {"var": "y_BT_l_Abs1R", "unit": "mm", "desc": "Right arm length", "role": "independent", "controls": "Right phase"},
    "wsh1_r_mm": {"var": "y_BT_w_Sh1R", "unit": "mm", "desc": "Right stub 1 width", "role": "independent", "controls": "Right BW"},
    "lsh1_r_mm": {"var": "x_BT_l_Sh1R", "unit": "mm", "desc": "Right stub 1 length", "role": "independent", "controls": "Right f1"},
    "lsh2_r_mm": {"var": "x_BT_l_Sh2R", "unit": "mm", "desc": "Right stub 2 length", "role": "independent", "controls": "Right f2"},
    "ra_r_ohm": {"var": "g_BT_R_AbsR", "unit": "ohm", "desc": "Right 0805 R", "role": "independent", "controls": "Right match"},
    "wa2_mm": {"var": "x_BT_w_Abs2", "unit": "mm", "desc": "Stage 2 width", "role": "independent", "controls": "Inverter Z"},
    "la2_mm": {"var": "y_BT_l_Abs2", "unit": "mm", "desc": "Stage 2 length", "role": "independent", "controls": "Stage 2 phase"},
    "wsh2_mm": {"var": "y_BT_w_Sh2", "unit": "mm", "desc": "Stub 2 width", "role": "independent", "controls": "Upper selectivity"},
}


def b1_sir_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, ws, ls, wm, l_mid, l_off = p["w50_mm"], p["ws_mm"], p["ls_mm"], p["wm_mm"], p["l_mid_mm"], p["l_off_mm"]
    wa1, la1, wa2, la2 = p["wa1_mm"], p["la1_mm"], p["wa2_mm"], p["la2_mm"]
    wsh1a, lsh1a, wsh1b, lsh1b = p["wsh1a_mm"], p["lsh1a_mm"], p["wsh1b_mm"], p["lsh1b_mm"]
    wsh2a, lsh2a, wsh2b, lsh2b = p["wsh2a_mm"], p["lsh2a_mm"], p["wsh2b_mm"], p["lsh2b_mm"]

    feed = 5.0
    x_p1 = feed
    x_s1 = round(x_p1 + l_off, 6)
    x_s2 = round(x_s1 + l_mid, 6)
    x_p2 = round(x_s2 + l_off, 6)
    x_tot = round(x_p2 + feed, 6)

    y_a1 = round(la1, 6)
    y_a2 = round(la1 + la2, 6)
    y_gap_c = round(y_a2 + 0.5 * max(wsh2a, wsh2b) + 2.5, 6)

    rects: list[list[float]] = [
        [0.0, round(-0.5 * w50, 6), round(feed + l_off + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-0.5 * wm, 6), round(l_mid + ws, 6), wm],
        [round(x_s2 - 0.5 * ws, 6), round(-0.5 * w50, 6), round(l_off + feed + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
        [round(x_s2 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
    ]
    vias: list[dict[str, Any]] = []
    resistors: list[dict[str, Any]] = []

    for xp, tag, sgn in [(x_p1, "L", 1.0), (x_p2, "R", -1.0)]:
        rects.append([round(xp - 0.5 * wa1, 6), 0.0, wa1, round(la1 + 0.5 * wsh1a, 6)])
        # SIR stub 1 (segment a then stepped segment b with 0.2 mm overlap)
        s1a_x0 = xp if sgn > 0 else round(xp - lsh1a, 6)
        s1b_x0 = round(xp + lsh1a - 0.2, 6) if sgn > 0 else round(xp - lsh1a - lsh1b, 6)
        rects.append([round(s1a_x0, 6), round(y_a1 - 0.5 * wsh1a, 6), lsh1a, wsh1a])
        rects.append([round(s1b_x0, 6), round(y_a1 - 0.5 * wsh1b, 6), round(lsh1b + 0.2, 6), wsh1b])
        v1_x = round(xp + sgn * (lsh1a + lsh1b - 0.6), 6)
        vias.append({"name": f"Via_{tag}1_A", "x": v1_x, "y": round(y_a1 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}1_B", "x": v1_x, "y": round(y_a1 + 1.2, 6), "radius": 0.3})

        rects.append([round(xp - 0.5 * wa2, 6), y_a1, wa2, round(y_gap_c - 0.5 - y_a1 + 0.2, 6)])
        # SIR stub 2
        s2a_x0 = xp if sgn > 0 else round(xp - lsh2a, 6)
        s2b_x0 = round(xp + lsh2a - 0.2, 6) if sgn > 0 else round(xp - lsh2a - lsh2b, 6)
        rects.append([round(s2a_x0, 6), round(y_a2 - 0.5 * wsh2a, 6), lsh2a, wsh2a])
        rects.append([round(s2b_x0, 6), round(y_a2 - 0.5 * wsh2b, 6), round(lsh2b + 0.2, 6), wsh2b])
        v2_x = round(xp + sgn * (lsh2a + lsh2b - 0.6), 6)
        vias.append({"name": f"Via_{tag}2_A", "x": v2_x, "y": round(y_a2 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}2_B", "x": v2_x, "y": round(y_a2 + 1.2, 6), "radius": 0.3})

        rects.append([round(xp - 1.3, 6), round(y_gap_c - 2.1, 6), 2.6, 1.6])
        rects.append([round(xp - 1.3, 6), round(y_gap_c + 0.5, 6), 2.6, 2.2])
        vias.append({"name": f"Via_{tag}G_A", "x": round(xp - 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}G_B", "x": round(xp + 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})
        resistors.append({
            "name": f"Ra_{tag}_0805", "package": "0805", "param_key": "ra_ohm",
            "x0": round(xp - 0.6, 6), "y0": round(y_gap_c - 0.6, 6),
            "x1": round(xp + 0.6, 6), "y1": round(y_gap_c + 0.6, 6), "axis": "Y",
        })

    return {
        "board_mm": [0.0, round(-ls - 3.0, 6), x_tot, round(y_gap_c + 5.0, 6)],
        "rects": rects, "polygons": [], "vias": vias, "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_tot, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


def b2_stagger_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, ws, ls, wm, l_mid = p["w50_mm"], p["ws_mm"], p["ls_mm"], p["wm_mm"], p["l_mid_mm"]
    l_off_l, l_off_r = p["l_off_l_mm"], p["l_off_r_mm"]
    wa2, la2, wsh2 = p["wa2_mm"], p["la2_mm"], p["wsh2_mm"]

    feed = 5.0
    x_p1 = feed
    x_s1 = round(x_p1 + l_off_l, 6)
    x_s2 = round(x_s1 + l_mid, 6)
    x_p2 = round(x_s2 + l_off_r, 6)
    x_tot = round(x_p2 + feed, 6)

    y_top_max = max(p["la1_l_mm"], p["la1_r_mm"]) + la2 + 0.5 * wsh2 + 2.5

    rects: list[list[float]] = [
        [0.0, round(-0.5 * w50, 6), round(feed + l_off_l + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-0.5 * wm, 6), round(l_mid + ws, 6), wm],
        [round(x_s2 - 0.5 * ws, 6), round(-0.5 * w50, 6), round(l_off_r + feed + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
        [round(x_s2 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
    ]
    vias: list[dict[str, Any]] = []
    resistors: list[dict[str, Any]] = []

    arms = [
        (x_p1, "L", 1.0, p["wa1_l_mm"], p["la1_l_mm"], p["wsh1_l_mm"], p["lsh1_l_mm"], p["lsh2_l_mm"], "ra_l_ohm"),
        (x_p2, "R", -1.0, p["wa1_r_mm"], p["la1_r_mm"], p["wsh1_r_mm"], p["lsh1_r_mm"], p["lsh2_r_mm"], "ra_r_ohm"),
    ]
    for xp, tag, sgn, wa1, la1, wsh1, lsh1, lsh2, rkey in arms:
        y_a1 = round(la1, 6)
        y_a2 = round(la1 + la2, 6)
        y_gap_c = round(y_a2 + 0.5 * wsh2 + 2.5, 6)
        rects.append([round(xp - 0.5 * wa1, 6), 0.0, wa1, round(la1 + 0.5 * wsh1, 6)])
        sx1_x0 = xp if sgn > 0 else round(xp - lsh1, 6)
        rects.append([round(sx1_x0, 6), round(y_a1 - 0.5 * wsh1, 6), lsh1, wsh1])
        v1_x = round(xp + sgn * (lsh1 - 0.6), 6)
        vias.append({"name": f"Via_{tag}1_A", "x": v1_x, "y": round(y_a1 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}1_B", "x": v1_x, "y": round(y_a1 + 1.2, 6), "radius": 0.3})

        rects.append([round(xp - 0.5 * wa2, 6), y_a1, wa2, round(y_gap_c - 0.5 - y_a1 + 0.2, 6)])
        sx2_x0 = xp if sgn > 0 else round(xp - lsh2, 6)
        rects.append([round(sx2_x0, 6), round(y_a2 - 0.5 * wsh2, 6), lsh2, wsh2])
        v2_x = round(xp + sgn * (lsh2 - 0.6), 6)
        vias.append({"name": f"Via_{tag}2_A", "x": v2_x, "y": round(y_a2 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}2_B", "x": v2_x, "y": round(y_a2 + 1.2, 6), "radius": 0.3})

        rects.append([round(xp - 1.3, 6), round(y_gap_c - 2.1, 6), 2.6, 1.6])
        rects.append([round(xp - 1.3, 6), round(y_gap_c + 0.5, 6), 2.6, 2.2])
        vias.append({"name": f"Via_{tag}G_A", "x": round(xp - 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}G_B", "x": round(xp + 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})
        resistors.append({
            "name": f"Ra_{tag}_0805", "package": "0805", "param_key": rkey,
            "x0": round(xp - 0.6, 6), "y0": round(y_gap_c - 0.6, 6),
            "x1": round(xp + 0.6, 6), "y1": round(y_gap_c + 0.6, 6), "axis": "Y",
        })

    return {
        "board_mm": [0.0, round(-ls - 3.0, 6), x_tot, round(y_top_max + 5.0, 6)],
        "rects": rects, "polygons": [], "vias": vias, "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_tot, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


def evaluate_task_b_r2_hfss(ts: dict[str, Any]) -> dict[str, Any]:
    """Evaluate FULL stopband (3.3-3.7) & FULL passbands (2.0-2.8 & 4.2-5.0) bidirectionally (S11 & S22)."""
    f = ts["freqs_ghz"]
    s = ts["S"]
    s11_db = _db_arr(s[:, 0, 0])
    s21_db = _db_arr(s[:, 1, 0])
    s22_db = _db_arr(s[:, 1, 1])
    a1_pct = [100.0 * max(0.0, 1.0 - abs(s[i, 0, 0]) ** 2 - abs(s[i, 1, 0]) ** 2) for i in range(len(f))]
    a2_pct = [100.0 * max(0.0, 1.0 - abs(s[i, 1, 1]) ** 2 - abs(s[i, 0, 1]) ** 2) for i in range(len(f))]

    sb = [i for i, fv in enumerate(f) if 3.3 - 1e-7 <= float(fv) <= 3.7 + 1e-7]
    pb = [i for i, fv in enumerate(f) if (2.0 - 1e-7 <= float(fv) <= 2.8 + 1e-7) or (4.2 - 1e-7 <= float(fv) <= 5.0 + 1e-7)]

    i_s21 = max(sb, key=lambda i: s21_db[i])
    i_s11 = max(sb, key=lambda i: s11_db[i])
    i_s22 = max(sb, key=lambda i: s22_db[i])
    i_a1 = min(sb, key=lambda i: a1_pct[i])
    i_a2 = min(sb, key=lambda i: a2_pct[i])
    i_il = min(pb, key=lambda i: s21_db[i])
    i_notch = min(range(len(f)), key=lambda i: s21_db[i])
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    i24 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.4))
    i46 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 4.6))

    rows = [
        ("stopband_max_s21_db", float(s21_db[i_s21]), float(f[i_s21]), -20.0, "dB", "lte"),
        ("stopband_max_s11_db", float(s11_db[i_s11]), float(f[i_s11]), -15.0, "dB", "lte"),
        ("stopband_max_s22_db", float(s22_db[i_s22]), float(f[i_s22]), -15.0, "dB", "lte"),
        ("stopband_min_a1_pct", float(a1_pct[i_a1]), float(f[i_a1]), 95.0, "%", "gte"),
        ("stopband_min_a2_pct", float(a2_pct[i_a2]), float(f[i_a2]), 95.0, "%", "gte"),
        ("passband_max_il_db", float(-s21_db[i_il]), float(f[i_il]), 0.5, "dB", "lte"),
    ]
    res = _score_rows(rows, (3.3, 3.7))
    res["extra"] = {
        "notch_min_s21_freq_ghz": round(float(f[i_notch]), 3),
        "notch_min_s21_db": round(float(s21_db[i_notch]), 3),
        "s11_at_3p5_db": round(float(s11_db[i35]), 3),
        "s22_at_3p5_db": round(float(s22_db[i35]), 3),
        "s21_at_3p5_db": round(float(s21_db[i35]), 3),
        "abs_p1_at_3p5_pct": round(float(a1_pct[i35]), 2),
        "abs_p2_at_3p5_pct": round(float(a2_pct[i35]), 2),
        "il_at_2p4_db": round(float(-s21_db[i24]), 3),
        "il_at_4p6_db": round(float(-s21_db[i46]), 3),
        "passband_max_s11_db": round(float(max(s11_db[i] for i in pb)), 3),
        "passband_max_s22_db": round(float(max(s22_db[i] for i in pb)), 3),
    }
    return res


def _snap01(x: float) -> float:
    return round(round(float(x) / 0.1) * 0.1, 4)


def _scale_lengths(p: dict[str, float], factor: float, keys: tuple[str, ...]) -> dict[str, float]:
    out = dict(p)
    for k in keys:
        if k in out:
            out[k] = _snap01(out[k] * factor)
    return out


def _solve_b_r2(case_id: str, topo: str, layout_fn: Any, var_meta: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    dry_check_layout(layout_fn(params), expect_connected=False, expected_islands=3, case_id=case_id)
    res = _run_candidates_v4(
        case_id, "absf_diplexer_2r", topo, f"TB2_{case_id}",
        layout_fn, var_meta, (3.5, 2.0, 5.0, 301), [params], evaluate_task_b_r2_hfss, 2,
        substrate=SUB, grid_mm=0.1, max_delta_s=0.015, max_passes=22, adaptive_freqs_ghz=[2.4, 3.5, 4.6],
        archive_root=ARCHIVE_B2, work_root=WORK_B2, force_resolve=False,
    )
    arch = Path(res["archive"]).resolve()
    ts_path = arch / "native.s2p"
    aedt_path = arch / f"{arch.name}.aedt"
    conv = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))["convergence"]
    m_rows = {r["metric"]: round(float(r["worst_value"]), 3) for r in res["metrics"]}
    print(f"[HFSS B-R2 {case_id}] passed={res['passed']} pvs={res['pvs']:.5f} conv=({conv['passes']}p, dS={conv['delta_s']}) extra={res['extra']} m={m_rows}", flush=True)
    return {
        **res,
        "aedt_path": str(aedt_path),
        "aedt_sha256": sha256_file(aedt_path),
        "touchstone_path": str(ts_path),
        "touchstone_sha256": sha256_file(ts_path),
        "convergence": conv,
        "summary_metrics": m_rows,
    }


def _hfss_3d_audit(arch_dir: Path) -> dict[str, Any]:
    from ansys.aedt.core import Desktop, Hfss
    aedt_src = arch_dir / f"{arch_dir.name}.aedt"
    tmp_dir = WORK_B2 / f"_3d_{arch_dir.name}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged = tmp_dir / aedt_src.name
    shutil.copy2(aedt_src, staged)
    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        app = Hfss(project=str(staged), version="2026.1", non_graphical=True, new_desktop=False, close_on_exit=False)
        try:
            m = app.modeler
            solids = sorted(str(n) for n in m.solid_names)
            cu = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "copper"]
            cu_si_ok = bool(cu) and all(not bool(m[n].solve_inside) for n in cu)
            pec = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "pec"]
            dv = json.loads((arch_dir / "design_variables.json").read_text(encoding="utf-8-sig"))
            live_v = set(app.variable_manager.independent_variable_names) | set(app.variable_manager.dependent_variable_names)
            missing_v = [v["name"] for v in dv["variables"] if v["name"] not in live_v]
            out_dir = arch_dir / "audit_3d"
            out_dir.mkdir(parents=True, exist_ok=True)
            views = []
            for vtag, vname in (("iso", "isometric"), ("top", "xy")):
                tmp_png = tmp_dir / f"{vtag}.png"
                dst_png = out_dir / f"{vtag}.png"
                app.plot(show=False, output_file=str(tmp_png), plot_air_objects=False, view=vname, show_grid=True, clean_files=True)
                if tmp_png.is_file() and tmp_png.stat().st_size > 512:
                    shutil.copy2(tmp_png, dst_png)
                    views.append({"view": vtag, "path": str(dst_png)})
            passed = bool(str(m.model_units) == "mm" and cu_si_ok and not pec and not missing_v and len(views) >= 1)
            payload = {
                "status": "PASS" if passed else "FAIL",
                "checks_passed": passed,
                "aedt_path": str(aedt_src),
                "aedt_sha256": sha256_file(aedt_src),
                "copper_solids_count": len(cu),
                "copper_solve_inside_false": cu_si_ok,
                "pec_solids": pec,
                "missing_vars": missing_v,
                "views": views,
            }
            (out_dir / "audit_3d.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return payload
        finally:
            try:
                app.close_project(save=False)
            except Exception:
                pass
    finally:
        try:
            desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ARCHIVE_B2.mkdir(parents=True, exist_ok=True)
    WORK_B2.mkdir(parents=True, exist_ok=True)
    scr = json.loads((ARCHIVE_B2 / "task_b_r2_screening.json").read_text(encoding="utf-8-sig"))
    runs: list[dict[str, Any]] = []

    # 1. Single-variable causal test on frozen b3_absf_v3: ls_mm 14.1 -> 13.8 mm
    p_sv = dict(B3_FROZEN_PARAMS); p_sv["ls_mm"] = 13.8
    r_sv = _solve_b_r2("b4_r2_sv_ls", "diplexer_2r", b_absorptive_layout, B_ABSF_VAR_META, p_sv)
    runs.append(r_sv)

    # 2. Idea B1: SIR shorted-stub absorptive arms (scaled x1.055 for microstrip T-jct HFSS alignment)
    p_b1_raw = dict(scr["candidates"]["B1_r2_sir_absorber"]["params"])
    b1_lkeys = ("ls_mm", "l_mid_mm", "l_off_mm", "la1_mm", "la2_mm", "lsh1a_mm", "lsh1b_mm", "lsh2a_mm", "lsh2b_mm")
    p_b1 = _scale_lengths(p_b1_raw, 1.055, b1_lkeys)
    r_b1 = _solve_b_r2("b5_r2_b1_sir", "sir_diplexer_2r", b1_sir_layout, B1_SIR_META, p_b1)
    runs.append(r_b1)

    # 3. Idea B2: Stagger-tuned asymmetric arms (scaled x1.055, bidirectional S11/S22 check)
    p_b2_raw = dict(scr["candidates"]["B2_r2_stagger_arms"]["params"])
    b2_lkeys = ("ls_mm", "l_mid_mm", "l_off_l_mm", "l_off_r_mm", "la1_l_mm", "lsh1_l_mm", "lsh2_l_mm", "la1_r_mm", "lsh1_r_mm", "lsh2_r_mm", "la2_mm")
    p_b2 = _scale_lengths(p_b2_raw, 1.055, b2_lkeys)
    r_b2 = _solve_b_r2("b6_r2_b2_stagger", "stagger_diplexer_2r", b2_stagger_layout, B2_STAG_META, p_b2)
    runs.append(r_b2)

    # 4 & 5. Physics-directed revisions on the top Round 2 candidate (up to 2 more solves -> total <= 5)
    best_so_far = max(runs, key=lambda r: float(r["pvs"]))
    if not bool(best_so_far["passed"]) and len(runs) < HARD_SOLVE_CAP:
        cid = best_so_far["case_id"]
        if cid == "b6_r2_b2_stagger":
            lfn, vmeta, lkeys, rkeys = b2_stagger_layout, B2_STAG_META, b2_lkeys, ("ra_l_ohm", "ra_r_ohm")
        elif cid == "b5_r2_b1_sir":
            lfn, vmeta, lkeys, rkeys = b1_sir_layout, B1_SIR_META, b1_lkeys, ("ra_ohm",)
        else:
            lfn, vmeta, lkeys, rkeys = b_absorptive_layout, B_ABSF_VAR_META, ("ls_mm", "l_mid_mm", "l_off_mm", "la1_mm", "lsh1_mm", "la2_mm"), ("ra_ohm",)

        f_obs = float(best_so_far["extra"]["notch_min_s21_freq_ghz"])
        p_rev1 = _scale_lengths(best_so_far["params"], f_obs / 3.5, lkeys) if abs(f_obs - 3.5) >= 0.03 else dict(best_so_far["params"])
        # Match tune resistor toward 75-85 ohm if S11/S22 still > -15
        for rk in rkeys:
            if p_rev1[rk] > 95.0:
                p_rev1[rk] = 80.0
            elif p_rev1[rk] > 65.0:
                p_rev1[rk] = 55.0
        r_rev1 = _solve_b_r2("b7_r2_best_rev1", best_so_far["case_id"], lfn, vmeta, p_rev1)
        runs.append(r_rev1)

        if not bool(r_rev1["passed"]) and len(runs) < HARD_SOLVE_CAP:
            f_obs2 = float(r_rev1["extra"]["notch_min_s21_freq_ghz"])
            p_rev2 = _scale_lengths(r_rev1["params"], f_obs2 / 3.5, lkeys) if abs(f_obs2 - 3.5) >= 0.03 else dict(r_rev1["params"])
            # Single-step edge coupling / bandwidth tuning
            if "ws_mm" in p_rev2 and r_rev1["extra"]["il_at_2p4_db"] < 0.6:
                p_rev2["wa1_mm" if "wa1_mm" in p_rev2 else "wa1_l_mm"] = round(min(1.2, p_rev2.get("wa1_mm", p_rev2.get("wa1_l_mm", 0.7)) + 0.2), 4)
            if "wa1_r_mm" in p_rev2:
                p_rev2["wa1_r_mm"] = round(min(1.2, p_rev2["wa1_r_mm"] + 0.2), 4)
            r_rev2 = _solve_b_r2("b8_r2_best_rev2", best_so_far["case_id"], lfn, vmeta, p_rev2)
            runs.append(r_rev2)

    assert len(runs) <= HARD_SOLVE_CAP, f"Exceeded Task B budget {len(runs)} > {HARD_SOLVE_CAP}"
    best_r2 = max(runs, key=lambda r: float(r["pvs"]))
    best_arch = Path(best_r2["archive"])
    pbal_best = audit_power_balance(best_arch, freq_ghz=3.5)
    audit_best = _hfss_3d_audit(best_arch)

    out_summary = {
        "new_hfss_solves_count": len(runs),
        "solve_budget_cap": HARD_SOLVE_CAP,
        "best_case": str(best_arch),
        "power_balance_best": pbal_best,
        "audit_3d_best": audit_best,
        "runs": runs,
    }
    (ARCHIVE_B2 / "task_b_r2_hfss_summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[TASK B R2 DONE] solves={len(runs)}/{HARD_SOLVE_CAP} best={best_r2['case_id']} pvs={best_r2['pvs']:.5f} audit={audit_best['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
