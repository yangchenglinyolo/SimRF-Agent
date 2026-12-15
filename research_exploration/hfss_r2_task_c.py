"""Round 2 Task C (3.0-4.0 GHz BLC) — HFSS 2026.1 Verification & Normalized J_HFSS (STRICT cap <= 8 NEW solves).

Solves:
1. c_r2_c4_multipath : C4_r2_multipath_bridge (3-branch planar single-section ring)
2. c_r2_c2_port_comp : C2_r2_port_phase_comp (single ring + 2-step port xfmr + shunt stub)
3. c_r2_c5_sir_ring  : C5_r2_sir_ring (3-segment SIR series/shunt ring + port xfmr)
4-5. c_r2_sr_sv1 / sv2: Controlled single-variable HFSS perturbations on top single-ring M6 topology
                        -> computes unit-invariant J_tilde_HFSS (fixed-freq signed & worst-in-band)
6. c_r2_sr_rev1      : Directed 0.1 mm revision of top single-ring M6 topology
7-8. c_r2_c6_2sec_v1 / v2: C6 two-section BLC benchmark control on unchanged 3.0-4.0 GHz band

Then runs independent 3D Audit on BOTH best single-ring and best C6 control.
"""

from __future__ import annotations

import cmath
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

from rf_agent.devices_v4.common_v4 import _db_arr, _run_candidates_v4, dry_check_layout
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.evidence_reliability import parse_touchstone, sha256_file
from rf_agent.m5_m6_research import normalized_jacobian_analysis
from research_exploration.hfss_task_c_decoupled_blc import evaluate_task_c_blc

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]
ARCHIVE_C2 = ROOT / "runs" / "rf_agent" / "research_exp" / "task_c_r2"
WORK_C2 = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tc2")
HARD_SOLVE_CAP = 8

FIXED_FREQS_C = [3.0, 3.25, 3.5, 3.75, 4.0]


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def extract_signed_responses_s4p(ts: dict[str, Any], fixed_quad_sign: float = -90.0) -> dict[str, Any]:
    """Extract fixed-frequency signed (S21-S31 dB, wrapped phase err deg, |S11| dB, |S41| dB) + worst-in-band."""
    f = ts["freqs_ghz"]
    s = ts["S"]
    sel = [i for i, fv in enumerate(f) if 3.0 - 1e-7 <= float(fv) <= 4.0 + 1e-7]
    s11_db = np.array([20.0 * math.log10(max(abs(s[i, 0, 0]), 1e-15)) for i in range(len(f))])
    s41_db = np.array([20.0 * math.log10(max(abs(s[i, 3, 0]), 1e-15)) for i in range(len(f))])
    s21_db = np.array([20.0 * math.log10(max(abs(s[i, 1, 0]), 1e-15)) for i in range(len(f))])
    s31_db = np.array([20.0 * math.log10(max(abs(s[i, 2, 0]), 1e-15)) for i in range(len(f))])
    fixed_rows: dict[str, float] = {}
    for fq in FIXED_FREQS_C:
        idx = min(sel, key=lambda i: abs(float(f[i]) - fq))
        tag = f"{fq:.2f}G".replace(".", "p")
        fixed_rows[f"amp_{tag}_db"] = float(s21_db[idx] - s31_db[idx])
        fixed_rows[f"ph_{tag}_deg"] = _wrap_deg(math.degrees(cmath.phase(s[idx, 1, 0] / s[idx, 2, 0])) - fixed_quad_sign)
        fixed_rows[f"s11_{tag}_db"] = float(s11_db[idx])
    imb_abs = [abs(s21_db[i] - s31_db[i]) for i in sel]
    ph_abs = [abs(_wrap_deg(math.degrees(cmath.phase(s[i, 1, 0] / s[i, 2, 0])) - fixed_quad_sign)) for i in sel]
    return {
        "worst_amp_imbalance_db": max(imb_abs),
        "worst_phase_err_deg": max(ph_abs),
        "worst_s11_db": max(float(s11_db[i]) for i in sel),
        "worst_s41_db": max(float(s41_db[i]) for i in sel),
        "fixed": fixed_rows,
    }


def _snap01(x: float) -> float:
    return round(round(float(x) / 0.1) * 0.1, 4)


# --- Parametric Layout 1: C4_r2_multipath_bridge ---
C4_MP_META = {
    "w50_mm": {"var": "y_CM_w_Feed50", "unit": "mm", "desc": "50 ohm port feed", "role": "locked", "controls": "Port Z0"},
    "w_ser_mm": {"var": "y_CM_w_Ser", "unit": "mm", "desc": "Series arm width", "role": "independent", "controls": "Even/odd coupling"},
    "w_sh_mm": {"var": "x_CM_w_Sh", "unit": "mm", "desc": "Outer shunt arm width", "role": "independent", "controls": "Shunt Z"},
    "l_ser_mm": {"var": "x_CM_l_Ser", "unit": "mm", "desc": "Series arm length", "role": "independent", "controls": "Center phase"},
    "l_sh_mm": {"var": "y_CM_l_Sh", "unit": "mm", "desc": "Shunt arm height", "role": "independent", "controls": "Shunt electrical length"},
    "w_br_mm": {"var": "x_CM_w_Bridge", "unit": "mm", "desc": "Internal vertical bridge width", "role": "independent", "controls": "Multipath interference"},
    "w_xf_mm": {"var": "y_CM_w_Xfmr", "unit": "mm", "desc": "Port transformer width", "role": "independent", "controls": "Broadband port match"},
    "l_xf_mm": {"var": "x_CM_l_Xfmr", "unit": "mm", "desc": "Port transformer length", "role": "independent", "controls": "Match phase"},
}


def c4_mp_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, w_ser, w_sh, l_ser, l_sh, w_br, w_xf, l_xf = (
        p["w50_mm"], p["w_ser_mm"], p["w_sh_mm"], p["l_ser_mm"], p["l_sh_mm"], p["w_br_mm"], p["w_xf_mm"], p["l_xf_mm"]
    )
    hx, hy = 0.5 * l_ser, 0.5 * l_sh
    feed = 4.0
    x_xf_l = round(-hx - 0.5 * w_sh - l_xf, 6)
    x_xf_r = round(hx + 0.5 * w_sh - 0.2, 6)
    x_min = round(x_xf_l - feed, 6)
    x_max = round(-x_min, 6)
    rects = [
        [round(-hx - 0.5 * w_sh, 6), round(hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        [round(hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        # Internal center vertical bridge at x=0 overlapping top & bottom series arms by 0.2 mm
        [round(-0.5 * w_br, 6), round(-hy - 0.5 * w_ser + 0.2, 6), w_br, round(l_sh + w_ser - 0.4, 6)],
        # 4 port transformers + 50 ohm feeds
        [x_xf_l, round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_l, round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_r, round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_r, round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_min, round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [x_min, round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(hx + 0.5 * w_sh + l_xf - 0.2, 6), round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(hx + 0.5 * w_sh + l_xf - 0.2, 6), round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
    ]
    y_bnd = round(hy + 0.5 * max(w_ser, w_xf, w50) + 5.0, 6)
    return {
        "board_mm": [x_min, -y_bnd, x_max, y_bnd],
        "rects": rects, "polygons": [], "vias": [], "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


# --- Parametric Layout 2: C2_r2_port_phase_comp ---
C2_PC_META = {
    "w50_mm": {"var": "y_CP_w_Feed50", "unit": "mm", "desc": "50 ohm feed", "role": "locked", "controls": "Port Z0"},
    "w_ser_mm": {"var": "y_CP_w_Ser", "unit": "mm", "desc": "Series arm width", "role": "independent", "controls": "Phase/Z"},
    "w_sh_mm": {"var": "x_CP_w_Sh", "unit": "mm", "desc": "Shunt arm width", "role": "independent", "controls": "Amplitude split"},
    "l_ser_mm": {"var": "x_CP_l_Ser", "unit": "mm", "desc": "Series arm length", "role": "independent", "controls": "Center frequency"},
    "l_sh_mm": {"var": "y_CP_l_Sh", "unit": "mm", "desc": "Shunt arm length", "role": "independent", "controls": "Shunt phase"},
    "w_xf1_mm": {"var": "y_CP_w_Xf1", "unit": "mm", "desc": "Inner port xfmr width", "role": "independent", "controls": "Inner port match"},
    "l_xf1_mm": {"var": "x_CP_l_Xf1", "unit": "mm", "desc": "Inner port xfmr length", "role": "independent", "controls": "Inner xfmr phase"},
    "w_xf2_mm": {"var": "y_CP_w_Xf2", "unit": "mm", "desc": "Outer port xfmr width", "role": "independent", "controls": "Outer port match"},
    "l_xf2_mm": {"var": "x_CP_l_Xf2", "unit": "mm", "desc": "Outer port xfmr length", "role": "independent", "controls": "Outer xfmr phase"},
    "w_pst_mm": {"var": "x_CP_w_Pst", "unit": "mm", "desc": "Port phase stub width", "role": "independent", "controls": "Port phase slope"},
    "l_pst_mm": {"var": "y_CP_l_Pst", "unit": "mm", "desc": "Port phase stub length", "role": "independent", "controls": "Phase dispersion comp"},
}


def c2_port_comp_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, w_ser, w_sh, l_ser, l_sh = p["w50_mm"], p["w_ser_mm"], p["w_sh_mm"], p["l_ser_mm"], p["l_sh_mm"]
    w_xf1, l_xf1, w_xf2, l_xf2, w_pst, l_pst = p["w_xf1_mm"], p["l_xf1_mm"], p["w_xf2_mm"], p["l_xf2_mm"], p["w_pst_mm"], p["l_pst_mm"]
    hx, hy = 0.5 * l_ser, 0.5 * l_sh
    feed = 4.0
    x_st_l = round(-hx - 0.5 * w_sh - l_xf1, 6)
    x_st_r = round(hx + 0.5 * w_sh + l_xf1, 6)
    x_x2_l = round(x_st_l - l_xf2, 6)
    x_x2_r = round(x_st_r - 0.2, 6)
    x_min = round(x_x2_l - feed, 6)
    x_max = round(-x_min, 6)
    rects = [
        [round(-hx - 0.5 * w_sh, 6), round(hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        [round(hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        # Inner xf1 (overlap 0.2 mm into ring shunt arm)
        [round(x_st_l, 6), round(hy - 0.5 * w_xf1, 6), round(l_xf1 + 0.2, 6), w_xf1],
        [round(x_st_l, 6), round(-hy - 0.5 * w_xf1, 6), round(l_xf1 + 0.2, 6), w_xf1],
        [round(hx + 0.5 * w_sh - 0.2, 6), round(hy - 0.5 * w_xf1, 6), round(l_xf1 + 0.2, 6), w_xf1],
        [round(hx + 0.5 * w_sh - 0.2, 6), round(-hy - 0.5 * w_xf1, 6), round(l_xf1 + 0.2, 6), w_xf1],
        # Outer xf2 (overlap 0.2 mm into xf1)
        [x_x2_l, round(hy - 0.5 * w_xf2, 6), round(l_xf2 + 0.2, 6), w_xf2],
        [x_x2_l, round(-hy - 0.5 * w_xf2, 6), round(l_xf2 + 0.2, 6), w_xf2],
        [x_x2_r, round(hy - 0.5 * w_xf2, 6), round(l_xf2 + 0.2, 6), w_xf2],
        [x_x2_r, round(-hy - 0.5 * w_xf2, 6), round(l_xf2 + 0.2, 6), w_xf2],
        # Outward port open stubs at +/- x_st (between xf1 and xf2, +Y for top ports, -Y for bottom ports, 0.2 mm overlap)
        [round(x_st_l - 0.5 * w_pst, 6), round(hy + 0.5 * min(w_xf1, w_xf2) - 0.2, 6), w_pst, round(l_pst + 0.2, 6)],
        [round(x_st_l - 0.5 * w_pst, 6), round(-hy - 0.5 * min(w_xf1, w_xf2) - l_pst, 6), w_pst, round(l_pst + 0.2, 6)],
        [round(x_st_r - 0.5 * w_pst, 6), round(hy + 0.5 * min(w_xf1, w_xf2) - 0.2, 6), w_pst, round(l_pst + 0.2, 6)],
        [round(x_st_r - 0.5 * w_pst, 6), round(-hy - 0.5 * min(w_xf1, w_xf2) - l_pst, 6), w_pst, round(l_pst + 0.2, 6)],
        # 50 ohm feeds
        [x_min, round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [x_min, round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(x_st_r + l_xf2 - 0.2, 6), round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(x_st_r + l_xf2 - 0.2, 6), round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
    ]
    y_bnd = round(hy + 0.5 * max(w_ser, w_xf1, w_xf2, w50) + l_pst + 4.0, 6)
    return {
        "board_mm": [x_min, -y_bnd, x_max, y_bnd],
        "rects": rects, "polygons": [], "vias": [], "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


# --- Parametric Layout 3: C5_r2_sir_ring ---
C5_SIR_META = {
    "w50_mm": {"var": "y_CS_w_Feed50", "unit": "mm", "desc": "50 ohm feed", "role": "locked", "controls": "Port Z0"},
    "w_sera_mm": {"var": "y_CS_w_Sera", "unit": "mm", "desc": "Series SIR outer width", "role": "independent", "controls": "Series step Z1"},
    "l_sera_mm": {"var": "x_CS_l_Sera", "unit": "mm", "desc": "Series SIR outer length", "role": "independent", "controls": "Series step L1"},
    "w_serb_mm": {"var": "y_CS_w_Serb", "unit": "mm", "desc": "Series SIR mid width", "role": "independent", "controls": "Series step Z2"},
    "l_serb_mm": {"var": "x_CS_l_Serb", "unit": "mm", "desc": "Series SIR mid length", "role": "independent", "controls": "Series step L2"},
    "w_sha_mm": {"var": "x_CS_w_Sha", "unit": "mm", "desc": "Shunt SIR outer width", "role": "independent", "controls": "Shunt step Z1"},
    "l_sha_mm": {"var": "y_CS_l_Sha", "unit": "mm", "desc": "Shunt SIR outer length", "role": "independent", "controls": "Shunt step L1"},
    "w_shb_mm": {"var": "x_CS_w_Shb", "unit": "mm", "desc": "Shunt SIR mid width", "role": "independent", "controls": "Shunt step Z2"},
    "l_shb_mm": {"var": "y_CS_l_Shb", "unit": "mm", "desc": "Shunt SIR mid length", "role": "independent", "controls": "Shunt step L2"},
    "w_xf_mm": {"var": "y_CS_w_Xfmr", "unit": "mm", "desc": "Port xfmr width", "role": "independent", "controls": "Port match"},
    "l_xf_mm": {"var": "x_CS_l_Xfmr", "unit": "mm", "desc": "Port xfmr length", "role": "independent", "controls": "Match phase"},
}


def c5_sir_ring_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, w_sa, l_sa, w_sb, l_sb, w_ha, l_ha, w_hb, l_hb, w_xf, l_xf = (
        p["w50_mm"], p["w_sera_mm"], p["l_sera_mm"], p["w_serb_mm"], p["l_serb_mm"],
        p["w_sha_mm"], p["l_sha_mm"], p["w_shb_mm"], p["l_shb_mm"], p["w_xf_mm"], p["l_xf_mm"]
    )
    l_ser = 2.0 * l_sa + l_sb
    l_sh = 2.0 * l_ha + l_hb
    hx, hy = 0.5 * l_ser, 0.5 * l_sh
    feed = 4.0
    x_xf_l = round(-hx - 0.5 * w_ha - l_xf, 6)
    x_xf_r = round(hx + 0.5 * w_ha - 0.2, 6)
    x_min = round(x_xf_l - feed, 6)
    x_max = round(-x_min, 6)
    rects = []
    # Top & bottom series SIR arms: outer [-hx-0.5*w_ha .. -hx+l_sa], mid [-hx+l_sa-0.2 .. hx-l_sa+0.2], outer right
    for sy in (hy, -hy):
        rects.append([round(-hx - 0.5 * w_ha, 6), round(sy - 0.5 * w_sa, 6), round(l_sa + 0.5 * w_ha + 0.2, 6), w_sa])
        rects.append([round(-0.5 * l_sb - 0.2, 6), round(sy - 0.5 * w_sb, 6), round(l_sb + 0.4, 6), w_sb])
        rects.append([round(hx - l_sa - 0.2, 6), round(sy - 0.5 * w_sa, 6), round(l_sa + 0.5 * w_ha + 0.2, 6), w_sa])
    # Left & right shunt SIR arms: top/bot outer segments + center segment
    for sx in (-hx, hx):
        rects.append([round(sx - 0.5 * w_ha, 6), round(hy - l_ha - 0.2, 6), w_ha, round(l_ha + 0.5 * w_sa + 0.2, 6)])
        rects.append([round(sx - 0.5 * w_hb, 6), round(-0.5 * l_hb - 0.2, 6), w_hb, round(l_hb + 0.4, 6)])
        rects.append([round(sx - 0.5 * w_ha, 6), round(-hy - 0.5 * w_sa, 6), w_ha, round(l_ha + 0.5 * w_sa + 0.2, 6)])
    # Port transformers + 50 ohm feeds
    rects.extend([
        [x_xf_l, round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_l, round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_r, round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_r, round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_min, round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [x_min, round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(hx + 0.5 * w_ha + l_xf - 0.2, 6), round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(hx + 0.5 * w_ha + l_xf - 0.2, 6), round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
    ])
    y_bnd = round(hy + 0.5 * max(w_sa, w_xf, w50) + 5.0, 6)
    return {
        "board_mm": [x_min, -y_bnd, x_max, y_bnd],
        "rects": rects, "polygons": [], "vias": [], "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


# --- Parametric Layout 4: C6_r2_two_section_ctrl ---
C6_2SEC_META = {
    "w50_mm": {"var": "y_C6_w_Feed50", "unit": "mm", "desc": "50 ohm feed", "role": "locked", "controls": "Port Z0"},
    "w_ser1_mm": {"var": "y_C6_w_Ser1", "unit": "mm", "desc": "Sec 1 series width", "role": "independent", "controls": "Outer match"},
    "l_ser1_mm": {"var": "x_C6_l_Ser1", "unit": "mm", "desc": "Sec 1 series length", "role": "independent", "controls": "Outer phase"},
    "w_ser2_mm": {"var": "y_C6_w_Ser2", "unit": "mm", "desc": "Sec 2 series width", "role": "independent", "controls": "Inner coupling"},
    "l_ser2_mm": {"var": "x_C6_l_Ser2", "unit": "mm", "desc": "Sec 2 series length", "role": "independent", "controls": "Inner phase"},
    "w_sho_mm": {"var": "x_C6_w_Sho", "unit": "mm", "desc": "Outer shunt branch width", "role": "independent", "controls": "Broadband ripple"},
    "w_shm_mm": {"var": "x_C6_w_Shm", "unit": "mm", "desc": "Center shunt branch width", "role": "independent", "controls": "Main coupling"},
    "l_sh_mm": {"var": "y_C6_l_Sh", "unit": "mm", "desc": "Shunt branch height", "role": "independent", "controls": "Center frequency"},
}


def c6_two_section_layout(p: dict[str, float]) -> dict[str, Any]:
    w50, ws1, ls1, ws2, ls2, w_ho, w_hm, l_sh = (
        p["w50_mm"], p["w_ser1_mm"], p["l_ser1_mm"], p["w_ser2_mm"], p["l_ser2_mm"], p["w_sho_mm"], p["w_shm_mm"], p["l_sh_mm"]
    )
    hy = 0.5 * l_sh
    x_outer = round(0.5 * (ls1 + ls2), 6)  # outer vertical shunts at +/- x_outer? Wait: Sec1 is between outer shunt and mid shunt!
    # Left outer shunt at x_o_l = -ls1, center shunt at x=0, right outer shunt at +ls2 (if symmetric sec1=sec2; here ls1 left/right!)
    # Actually C6 symmetric model had ms1 then shunt_m then ms2 -> x_l = -ls1, x_m = 0, x_r = +ls2!
    x_l, x_m, x_r = -ls1, 0.0, ls2
    feed = 5.0
    x_min = round(x_l - 0.5 * w_ho - feed, 6)
    x_max = round(x_r + 0.5 * w_ho + feed, 6)
    rects = []
    for sy in (hy, -hy):
        rects.append([round(x_l - 0.5 * w_ho, 6), round(sy - 0.5 * ws1, 6), round(ls1 + 0.5 * w_ho + 0.2, 6), ws1])
        rects.append([round(-0.2, 6), round(sy - 0.5 * ws2, 6), round(ls2 + 0.5 * w_ho + 0.2, 6), ws2])
    # 3 vertical shunt branches
    w_top = max(ws1, ws2)
    rects.append([round(x_l - 0.5 * w_ho, 6), round(-hy - 0.5 * ws1, 6), w_ho, round(l_sh + ws1, 6)])
    rects.append([round(x_m - 0.5 * w_hm, 6), round(-hy - 0.5 * w_top, 6), w_hm, round(l_sh + w_top, 6)])
    rects.append([round(x_r - 0.5 * w_ho, 6), round(-hy - 0.5 * ws2, 6), w_ho, round(l_sh + ws2, 6)])
    # 4 port 50 ohm feeds
    rects.extend([
        [x_min, round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [x_min, round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(x_r + 0.5 * w_ho - 0.2, 6), round(hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
        [round(x_r + 0.5 * w_ho - 0.2, 6), round(-hy - 0.5 * w50, 6), round(feed + 0.2, 6), w50],
    ])
    y_bnd = round(hy + 0.5 * max(w_top, w50) + 5.0, 6)
    return {
        "board_mm": [x_min, -y_bnd, x_max, y_bnd],
        "rects": rects, "polygons": [], "vias": [], "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


def _solve_c_r2(case_id: str, topo: str, layout_fn: Any, var_meta: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    dry_check_layout(layout_fn(params), case_id=case_id)
    res = _run_candidates_v4(
        case_id, "decoupled_blc", topo, f"TC2_{case_id}",
        layout_fn, var_meta, (3.5, 2.5, 4.5, 201), [params], evaluate_task_c_blc, 4,
        substrate=SUB, grid_mm=0.1, max_delta_s=0.015, max_passes=22, adaptive_freqs_ghz=[3.1, 3.5, 3.9],
        archive_root=ARCHIVE_C2, work_root=WORK_C2, force_resolve=True,
    )
    arch = Path(res["archive"]).resolve()
    ts_path = arch / "native.s4p"
    aedt_path = arch / f"{arch.name}.aedt"
    conv = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))["convergence"]
    m_rows = {r["metric"]: round(float(r["worst_value"]), 3) for r in res["metrics"]}
    print(f"[HFSS C-R2 {case_id}] passed={res['passed']} pvs={res['pvs']:.5f} conv=({conv['passes']}p, dS={conv['delta_s']}) 3.0-4.0={m_rows}", flush=True)
    return {
        **res,
        "aedt_path": str(aedt_path),
        "aedt_sha256": sha256_file(aedt_path),
        "touchstone_path": str(ts_path),
        "touchstone_sha256": sha256_file(ts_path),
        "convergence": conv,
        "summary_3p0_4p0": m_rows,
    }


def _hfss_3d_audit(arch_dir: Path) -> dict[str, Any]:
    from ansys.aedt.core import Desktop, Hfss
    aedt_src = arch_dir / f"{arch_dir.name}.aedt"
    tmp_dir = WORK_C2 / f"_3d_{arch_dir.name}"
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
    ARCHIVE_C2.mkdir(parents=True, exist_ok=True)
    WORK_C2.mkdir(parents=True, exist_ok=True)
    scr = json.loads((ARCHIVE_C2 / "task_c_r2_screening.json").read_text(encoding="utf-8-sig"))
    runs: list[dict[str, Any]] = []

    p_c4 = {"w50_mm": 1.7, **scr["candidates"]["C4_r2_multipath_bridge"]["params"]}
    p_c2 = {"w50_mm": 1.7, **scr["candidates"]["C2_r2_port_phase_comp"]["params"]}
    p_c5 = {"w50_mm": 1.7, **scr["candidates"]["C5_r2_sir_ring"]["params"]}
    p_c6 = {"w50_mm": 1.7, **scr["candidates"]["C6_r2_two_section_ctrl"]["params"]}

    # Solves 1-3: Top 3 single-ring M6 mechanisms
    r_c4 = _solve_c_r2("c_r2_c4_multipath", "multipath_bridge_ring", c4_mp_layout, C4_MP_META, p_c4)
    runs.append(r_c4)
    r_c2 = _solve_c_r2("c_r2_c2_port_comp", "port_phase_comp_ring", c2_port_comp_layout, C2_PC_META, p_c2)
    runs.append(r_c2)
    r_c5 = _solve_c_r2("c_r2_c5_sir_ring", "sir_ring_blc", c5_sir_ring_layout, C5_SIR_META, p_c5)
    runs.append(r_c5)

    # Select winning single-ring M6 topology -> Solves 4-5: 2 orthogonal HFSS perturbations -> Solve 6: directed revision
    sr_map = {
        "c_r2_c4_multipath": (r_c4, c4_mp_layout, C4_MP_META, ("w_sh_mm", -0.3), ("l_ser_mm", 0.8), "multipath_bridge_ring"),
        "c_r2_c2_port_comp": (r_c2, c2_port_comp_layout, C2_PC_META, ("w_sh_mm", -0.3), ("l_ser_mm", 0.8), "port_phase_comp_ring"),
        "c_r2_c5_sir_ring": (r_c5, c5_sir_ring_layout, C5_SIR_META, ("w_sha_mm", -0.3), ("l_serb_mm", 0.8), "sir_ring_blc"),
    }
    best_sr = max([r_c4, r_c2, r_c5], key=lambda r: float(r["pvs"]))
    r_base, lfn, vmeta, (v1, dv1), (v2, dv2), sr_topo = sr_map[best_sr["case_id"]]
    p_base = dict(r_base["params"])

    p_sv1 = dict(p_base); p_sv1[v1] = _snap01(max(0.4, p_base[v1] + dv1))
    r_sv1 = _solve_c_r2("c_r2_sr_sv1", sr_topo, lfn, vmeta, p_sv1)
    runs.append(r_sv1)

    p_sv2 = dict(p_base); p_sv2[v2] = _snap01(p_base[v2] + dv2)
    r_sv2 = _solve_c_r2("c_r2_sr_sv2", sr_topo, lfn, vmeta, p_sv2)
    runs.append(r_sv2)

    # Compute unit-invariant normalized HFSS Jacobian (BOTH fixed-freq signed & worst-in-band)
    ts_b = parse_touchstone(r_base["touchstone_path"])
    f_arr = ts_b["freqs_ghz"]
    i35 = int(np.argmin(np.abs(f_arr - 3.5)))
    ph35 = math.degrees(cmath.phase(ts_b["S"][i35, 1, 0] / ts_b["S"][i35, 2, 0]))
    qsign = 90.0 if abs(((ph35 - 90.0 + 180.0) % 360.0) - 180.0) <= abs(((ph35 + 90.0 + 180.0) % 360.0) - 180.0) else -90.0

    pr_b = extract_signed_responses_s4p(ts_b, fixed_quad_sign=qsign)
    pr_1 = extract_signed_responses_s4p(parse_touchstone(r_sv1["touchstone_path"]), fixed_quad_sign=qsign)
    pr_2 = extract_signed_responses_s4p(parse_touchstone(r_sv2["touchstone_path"]), fixed_quad_sign=qsign)

    d1 = p_sv1[v1] - p_base[v1]
    d2 = p_sv2[v2] - p_base[v2]
    fkeys, J_rows, dy_tol, res_vec = [], [], [], []
    for fq in FIXED_FREQS_C:
        tag = f"{fq:.2f}G".replace(".", "p")
        for mkey, tol in ((f"amp_{tag}_db", 0.3), (f"ph_{tag}_deg", 3.0), (f"s11_{tag}_db", 20.0)):
            fkeys.append(mkey)
            dy_tol.append(tol)
            J_rows.append([(pr_1["fixed"][mkey] - pr_b["fixed"][mkey]) / d1, (pr_2["fixed"][mkey] - pr_b["fixed"][mkey]) / d2])
            res_vec.append(pr_b["fixed"][mkey] if not mkey.startswith("s11") else (pr_b["fixed"][mkey] + 20.0))

    jac_hfss_signed = normalized_jacobian_analysis(
        np.array(J_rows, dtype=float), [abs(d1), abs(d2)], dy_tol, [v1, v2], fkeys,
        source_label="HFSS_2026_1_S4P_R2_FIXED_FREQ_SIGNED",
        signed_response=True,
        residual_vector=res_vec,
    )
    J_worst = np.array([
        [(pr_1["worst_amp_imbalance_db"] - pr_b["worst_amp_imbalance_db"]) / d1, (pr_2["worst_amp_imbalance_db"] - pr_b["worst_amp_imbalance_db"]) / d2],
        [(pr_1["worst_phase_err_deg"] - pr_b["worst_phase_err_deg"]) / d1, (pr_2["worst_phase_err_deg"] - pr_b["worst_phase_err_deg"]) / d2],
        [(pr_1["worst_s11_db"] - pr_b["worst_s11_db"]) / d1, (pr_2["worst_s11_db"] - pr_b["worst_s11_db"]) / d2],
    ], dtype=float)
    jac_hfss_worst = normalized_jacobian_analysis(
        J_worst, [abs(d1), abs(d2)], [0.3, 3.0, 20.0], [v1, v2], ["worst_amp_db", "worst_phase_deg", "worst_s11_db"],
        source_label="HFSS_2026_1_S4P_R2_WORST_IN_BAND",
        signed_response=False,
        residual_vector=[pr_b["worst_amp_imbalance_db"], pr_b["worst_phase_err_deg"], pr_b["worst_s11_db"] + 20.0],
    )

    # Solve 6: Directed step from J_tilde least-squares (bounded 2*dx step, snapped to 0.1 mm)
    J_t = np.array(jac_hfss_signed["J_tilde"], dtype=float)
    r_t = np.array(res_vec, dtype=float) / np.array(dy_tol, dtype=float)
    u_ls, *_ = np.linalg.lstsq(J_t, -r_t, rcond=0.08)
    u_norm = float(np.linalg.norm(u_ls))
    if u_norm > 1.8:
        u_ls = u_ls * (1.8 / u_norm)
    p_rev = dict(p_base)
    p_rev[v1] = _snap01(min(4.0, max(0.5, p_base[v1] + u_ls[0] * abs(d1))))
    p_rev[v2] = _snap01(min(18.0, max(0.5, p_base[v2] + u_ls[1] * abs(d2))))
    if p_rev == p_base or p_rev == p_sv1 or p_rev == p_sv2:
        p_rev[v2] = _snap01(p_base[v2] + (1.2 if r_sv2["pvs"] >= r_base["pvs"] else -1.0))
    r_sr_rev = _solve_c_r2("c_r2_sr_rev1", sr_topo, lfn, vmeta, p_rev)
    runs.append(r_sr_rev)

    # Solves 7-8: C6 Extended-Topology Control (2-section BLC on identical 3.0-4.0 GHz band)
    r_c6_1 = _solve_c_r2("c_r2_c6_2sec_v1", "two_section_blc", c6_two_section_layout, C6_2SEC_META, p_c6)
    runs.append(r_c6_1)
    # Physics-directed revision of C6: find S11 minimum freq -> scale vertical/horizontal lengths toward 3.5 GHz
    ts_c6 = parse_touchstone(r_c6_1["touchstone_path"])
    f_c6 = ts_c6["freqs_ghz"]
    s11_c6 = _db_arr(ts_c6["S"][:, 0, 0])
    sel_c6 = [i for i, fv in enumerate(f_c6) if 2.8 <= float(fv) <= 4.3]
    f_min_c6 = float(f_c6[min(sel_c6, key=lambda i: s11_c6[i])])
    sc6 = f_min_c6 / 3.5
    p_c6_2 = dict(p_c6)
    if abs(sc6 - 1.0) >= 0.015:
        for lk in ("l_ser1_mm", "l_ser2_mm", "l_sh_mm"):
            p_c6_2[lk] = _snap01(p_c6_2[lk] * sc6)
    else:
        p_c6_2["w_sho_mm"] = _snap01(min(1.6, p_c6_2["w_sho_mm"] + 0.3))
        p_c6_2["w_shm_mm"] = _snap01(max(1.8, p_c6_2["w_shm_mm"] - 0.3))
    r_c6_2 = _solve_c_r2("c_r2_c6_2sec_v2", "two_section_blc", c6_two_section_layout, C6_2SEC_META, p_c6_2)
    runs.append(r_c6_2)

    assert len(runs) <= HARD_SOLVE_CAP, f"Exceeded Task C budget {len(runs)} > {HARD_SOLVE_CAP}"
    single_ring_runs = [r for r in runs if "c6_2sec" not in r["case_id"]]
    c6_runs = [r for r in runs if "c6_2sec" in r["case_id"]]
    best_sr_final = max(single_ring_runs, key=lambda r: float(r["pvs"]))
    best_c6_final = max(c6_runs, key=lambda r: float(r["pvs"]))

    audit_sr = _hfss_3d_audit(Path(best_sr_final["archive"]))
    audit_c6 = _hfss_3d_audit(Path(best_c6_final["archive"]))

    out = {
        "new_hfss_solves_count": len(runs),
        "solve_budget_cap": HARD_SOLVE_CAP,
        "best_single_ring_case": best_sr_final["archive"],
        "best_c6_control_case": best_c6_final["archive"],
        "empirical_normalized_jacobian_fixed_signed": jac_hfss_signed,
        "empirical_normalized_jacobian_worst_in_band": jac_hfss_worst,
        "audit_3d_single_ring": audit_sr,
        "audit_3d_c6_control": audit_c6,
        "runs": runs,
    }
    (ARCHIVE_C2 / "task_c_r2_hfss_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[TASK C R2 DONE] solves={len(runs)}/{HARD_SOLVE_CAP} best_sr={best_sr_final['case_id']}({best_sr_final['pvs']:.5f}) best_c6={best_c6_final['case_id']}({best_c6_final['pvs']:.5f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
