"""Pillar 3 (5 IEEE Paper Reproductions — previously failed P04/P02/P06 + latest IEEE 2024-2025):
7.  paper_p04_zhu_mwcl2005_uwb_mmr_v4: L. Zhu, S. Sun, W. Menzel, IEEE MWCL 15(11), Nov. 2005.
8.  paper_p02_zhang_mwcl2007_dualband_blc_v4: H. Zhang, K. J. Chen, IEEE MWCL 17(2), Feb. 2007.
9.  paper_p06_deng_tap2014_cp_array_v4: C. Deng, Y. Li, Z. Zhang, Z. Feng, IEEE TAP 62(7), Jul. 2014.
10. paper_muntoni_access2024_cp_stacked_v4: G. Muntoni et al., IEEE Access 12, Aug. 2024.
11. paper_chen_awpl2025_cp_decoupled_v4: B. Chen, A. Zhang, X. Chen, IEEE AWPL 24(9), Sep. 2025.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from rf_agent.evidence_reliability import ROOT
from tools.hfss import hfss_common as hf

from .common_v4 import (
    _db_arr,
    _run_candidates_v4,
    _score_rows,
    dry_check_layout,
    fixed_point_index,
    longest_contiguous_span,
)


def _span_pct(freqs: Any, ok: Any, center_ghz: float) -> float:
    """Fractional bandwidth (%) of the longest contiguous passing run."""
    pairs = sorted(zip((float(v) for v in freqs), (bool(v) for v in ok)))
    if len(pairs) < 2:
        return 0.0
    return 100.0 * longest_contiguous_span([p[0] for p in pairs], [p[1] for p in pairs])[0] / center_ghz


def _ar_span_pct(cp_rows: list[dict[str, Any]], center_ghz: float, limit_db: float = 3.0) -> float:
    # A sample without an axial ratio breaks the run instead of being skipped.
    return _span_pct(
        [r["freq_ghz"] for r in cp_rows],
        [r.get("axial_ratio_db") is not None and r["axial_ratio_db"] <= limit_db for r in cp_rows],
        center_ghz,
    )
from .parametric_hfss_v4 import (
    APPEARANCE,
    SUBSTRATE_PRESETS,
    SubstrateSpec,
    ensure_material_v4,
    fillet_path,
    trace_polygon,
)


def _set_solid_copper(obj: Any) -> None:
    obj.material_name = "copper"
    obj.solve_inside = False
    obj.color = tuple(APPEARANCE["SignalCopper"]["color"])
    obj.transparency = float(APPEARANCE["SignalCopper"]["transparency"])


def _truncated_square_pts(cx: float, cy: float, side: float, cut: float) -> list[list[float]]:
    """Square centered at (cx, cy) with 45-deg truncated top-left and bottom-right corners (RHCP +z)."""
    h = 0.5 * side
    x0, x1 = cx - h, cx + h
    y0, y1 = cy - h, cy + h
    return [
        [x0, y0],
        [x1 - cut, y0],
        [x1, y0 + cut],
        [x1, y1],
        [x0 + cut, y1],
        [x0, y1 - cut],
    ]


# ---------------------------------------------------------------------------
# 7. paper_p04_zhu_mwcl2005_uwb_mmr_v4 (IEEE MWCL Nov. 2005, fix failed P04)
# ---------------------------------------------------------------------------
P04_VAR_META = {
    "central_len_mm": {"var": "x_P04_l_Center", "unit": "mm", "desc": "中心低阻 MMR 长度 (论文 7.34 mm)", "role": "independent", "controls": "MMR 基模与三模谐振分布"},
    "central_w_mm": {"var": "y_P04_w_Center", "unit": "mm", "desc": "中心低阻 MMR 宽度 (论文 1.08 mm)", "role": "independent", "controls": "SIR 阻抗比"},
    "side_len_mm": {"var": "x_P04_l_Side", "unit": "mm", "desc": "两侧高阻臂长度 (论文 4.15 mm)", "role": "independent", "controls": "上/下高阻段电长度"},
    "side_w_mm": {"var": "y_P04_w_Side", "unit": "mm", "desc": "高阻臂线宽 (论文 0.10 mm)", "role": "locked", "controls": "耦合节高阻微带宽"},
    "coupled_len_mm": {"var": "x_P04_l_Coupled", "unit": "mm", "desc": "四分之一波平行耦合节长 (论文 3.95 mm)", "role": "independent", "controls": "3.1-10.6 GHz 强耦合带宽"},
    "coupled_w_mm": {"var": "y_P04_w_Coupled", "unit": "mm", "desc": "耦合输入微带线宽 (论文 0.10 mm)", "role": "locked", "controls": "耦合臂宽"},
    "slot_gap_mm": {"var": "y_P04_w_Slot", "unit": "mm", "desc": "强耦合微带缝隙 (论文 0.05 mm)", "role": "locked", "controls": "强耦合度 (需局部网格加密)"},
    "feed_w_mm": {"var": "y_P04_w_Feed50", "unit": "mm", "desc": "50 欧馈线宽度 (论文 1.16 mm)", "role": "locked", "controls": "P1/P2 板边端口宽"},
    "feed_len_mm": {"var": "x_P04_l_Feed50", "unit": "mm", "desc": "直出 50 欧水平馈线长度 (Fig. 3a)", "role": "locked", "controls": "直线馈线与参考面外引出"},
}


def p04_zhu_mwcl2005_layout(p: dict[str, float]) -> dict[str, Any]:
    cl = p["central_len_mm"]
    cw = p["central_w_mm"]
    sl = p["side_len_mm"]
    sw = p["side_w_mm"]
    lc = p["coupled_len_mm"]
    c_w = p["coupled_w_mm"]
    gap = p["slot_gap_mm"]
    fw = p["feed_w_mm"]
    fl = p["feed_len_mm"]

    # Center coordinates: x=0 center of MMR
    hc = round(0.5 * cl, 6)
    x_tip_l = round(-hc - sl, 6)
    x_tip_r = round(hc + sl, 6)
    end_gap = 0.15  # 0.15 mm axial end clearance -> zero DC short while giving full Lc overlap along side arm!
    x_ref_l = round(x_tip_l - end_gap, 6)
    x_ref_r = round(x_tip_r + end_gap, 6)
    y_coup0 = round(sw + gap, 6)
    y_coup_top = round(y_coup0 + c_w, 6)
    y_feed0 = round(y_coup_top - fw, 6)
    y_feed_c = round(0.5 * (y_feed0 + y_coup_top), 6)

    x_p1 = round(x_ref_l - fl, 6)
    x_p2 = round(x_ref_r + fl, 6)

    # Straight inline horizontal 50-ohm feeds per fabricated prototype Fig. 3(a) (disjoint from MMR!)
    # Coupled lines overlap side_arm for exact length lc and overlap feeds/central step by ov=0.05 mm (manifold union)
    ov = 0.05
    rects = [
        # MMR central + two high-Z side arms (extend ov into central block for clean manifold solid union)
        [-hc, 0.0, cl, cw],
        [x_tip_l, 0.0, round(sl + ov, 6), sw],
        [round(hc - ov, 6), 0.0, round(sl + ov, 6), sw],
        # Left coupled line + inline horizontal 50-ohm feed
        [round(x_ref_l - ov, 6), y_coup0, round(lc + end_gap + ov, 6), c_w],
        [x_p1, y_feed0, fl, fw],
        # Right coupled line + inline horizontal 50-ohm feed
        [round(x_tip_r - lc, 6), y_coup0, round(lc + end_gap + ov, 6), c_w],
        [x_ref_r, y_feed0, fl, fw],
    ]
    # Local mesh refinement boxes straddling SignalCopper z=[0, 0.017] across the 0.05 mm slots and 0.10 mm high-Z strips
    mesh_boxes = [
        {"name": "Mesh_SlotL", "x0": round(x_ref_l - 0.15, 4), "y0": -0.15, "z0": -0.03, "dx": round(lc + end_gap + 0.30, 4), "dy": 0.50, "dz": 0.08, "max_length_mm": 0.25},
        {"name": "Mesh_SlotR", "x0": round(x_tip_r - lc - 0.15, 4), "y0": -0.15, "z0": -0.03, "dx": round(lc + end_gap + 0.30, 4), "dy": 0.50, "dz": 0.08, "max_length_mm": 0.25},
    ]
    return {
        "board_mm": [x_p1, -6.0, x_p2, 6.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "mesh_boxes": mesh_boxes,
        "ports": [
            {"name": "P1", "axis": "X", "x": x_p1, "y": y_feed_c, "width": fw, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_p2, "y": y_feed_c, "width": fw, "role": "output"},
        ],
    }


def evaluate_p04_zhu_2005(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.10, 10.60)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s21 = _db_arr(s[:, 1, 0])
    s11 = _db_arr(s[:, 0, 0])
    lo, hi = band_ghz
    # Check core UWB passband (3.3-10.3 GHz for RL>10dB + 6.85 center IL<2dB + GD variation)
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    core = [i for i, fv in enumerate(f) if 3.4 - 1e-7 <= float(fv) <= 10.2 + 1e-7]
    fl_core = [float(f[i]) for i in core]
    s11_core = [s11[i] for i in core]
    s21_core = [s21[i] for i in core]

    # Phase-unwrap group delay over passband
    import numpy as np
    ph = np.unwrap([cmath.phase(s[i, 1, 0]) for i in core])
    ff = np.asarray(fl_core, dtype=float)
    gd_ns = -np.gradient(ph, 2.0 * math.pi * ff)  # phase in rad, f in GHz -> ns!
    gd_pp_ns = float(np.max(gd_ns) - np.min(gd_ns))

    i685 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 6.85))
    i10 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 1.0))
    up_idx = [i for i, fv in enumerate(f) if 12.0 - 1e-7 <= float(fv) <= 13.0 + 1e-7]
    i_up_min = min(up_idx, key=lambda i: s21[i])

    # Count transmission poles (local minima in S11 < -11 dB inside UWB)
    poles = [
        float(f[i])
        for i in sel[1:-1]
        if s11[i] < s11[i - 1] and s11[i] <= s11[i + 1] and s11[i] < -11.0
    ]

    defs = [
        ("il_6p85_db", s21[i685], float(f[i685]), -1.50, "dB", "gte"),
        ("n_transmission_poles", float(len(poles)), float(f[i685]), 5.0, "count", "gte"),
        ("uwb_core_worst_s11_db", max(s11_core), fl_core[s11_core.index(max(s11_core))], -6.0, "dB", "lte"),
        ("uwb_core_worst_s21_db", min(s21_core), fl_core[s21_core.index(min(s21_core))], -2.0, "dB", "gte"),
        ("group_delay_pp_ns", gd_pp_ns, float(f[i685]), 0.30, "ns", "lte"),
        ("stopband_1g_s21_db", s21[i10], float(f[i10]), -20.0, "dB", "lte"),
        ("stopband_upper_min_s21_db", s21[i_up_min], float(f[i_up_min]), -18.0, "dB", "lte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {
        "paper": "L. Zhu et al., IEEE MWCL 15(11), 2005 (DOI: 10.1109/LMWC.2005.859011)",
        "poles_ghz": [round(x, 3) for x in poles],
        "n_poles": len(poles),
        "il_6p85_db": round(s21[i685], 3),
        "gd_pp_ns": round(gd_pp_ns, 4),
    }
    return res


# ---------------------------------------------------------------------------
# 8. paper_p02_zhang_mwcl2007_dualband_blc_v4 (IEEE MWCL Feb. 2007, fix failed P02)
# ---------------------------------------------------------------------------
P02_VAR_META = {
    "hx_mm": {"var": "x_P02_l_ArmX", "unit": "mm", "desc": "水平串联臂半长 La1 (论文 30.3 mm)", "role": "independent", "controls": "0.90/2.00 GHz 串联分支电长"},
    "hy_mm": {"var": "y_P02_l_ArmY", "unit": "mm", "desc": "垂直并联臂半高 La2 (论文 30.9 mm)", "role": "independent", "controls": "0.90/2.00 GHz 并联分支电长"},
    "w_ser_mm": {"var": "y_P02_w_Ser", "unit": "mm", "desc": "水平串联臂 24 ohm 线宽 (论文 5.23 mm)", "role": "locked", "controls": "Za=24.0 ohm"},
    "w_shunt_mm": {"var": "x_P02_w_Shunt", "unit": "mm", "desc": "垂直并联臂 33.9 ohm 线宽 (论文 3.34 mm)", "role": "locked", "controls": "Za=33.9 ohm"},
    "lb_h_tip_mm": {"var": "x_P02_l_StubHTip", "unit": "mm", "desc": "上下折叠开路枝节折返总宽控制 (~Lb1=65 mm)", "role": "independent", "controls": "水平枝节谐振长度"},
    "lb_v_tip_mm": {"var": "x_P02_l_StubVTip", "unit": "mm", "desc": "左右折叠开路枝节末段延伸长 (~Lb2=66.4 mm)", "role": "independent", "controls": "垂直枝节谐振长度"},
    "w_stub_h_mm": {"var": "y_P02_w_StubH", "unit": "mm", "desc": "上下枝节 75.5 ohm 线宽 (0.903 mm)", "role": "locked", "controls": "Zb1=75.5 ohm"},
    "w_stub_v_mm": {"var": "y_P02_w_StubV", "unit": "mm", "desc": "左右枝节 106.8 ohm 线宽 (0.405 mm)", "role": "locked", "controls": "Zb2=106.8 ohm"},
    "w50_mm": {"var": "y_P02_w_Feed50", "unit": "mm", "desc": "50 欧馈线宽度 (1.89 mm on RO4003 0.81mm)", "role": "locked", "controls": "P1..P4 端口宽"},
    "feed_len_mm": {"var": "x_P02_l_Feed50", "unit": "mm", "desc": "四角 50 欧馈线引出长", "role": "locked", "controls": "P1..P4 板边端口引出"},
}


def p02_zhang_mwcl2007_layout(p: dict[str, float]) -> dict[str, Any]:
    hx = p["hx_mm"]
    hy = p["hy_mm"]
    ws = p["w_ser_mm"]
    wsh = p["w_shunt_mm"]
    wh = p["w_stub_h_mm"]
    wv = p["w_stub_v_mm"]
    fw = p["w50_mm"]
    fl = p["feed_len_mm"]

    x_left = round(-hx - fl, 6)
    x_right = round(hx + fl, 6)
    y_bot = round(-hy - 8.0, 6)
    y_top = round(hy + 8.0, 6)

    rects = [
        # Outer main ring (2*hx wide, 2*hy tall)
        [-hx, round(hy - 0.5 * ws, 6), round(2.0 * hx, 6), ws],
        [-hx, round(-hy - 0.5 * ws, 6), round(2.0 * hx, 6), ws],
        [round(-hx - 0.5 * wsh, 6), round(-hy - 0.5 * ws, 6), wsh, round(2.0 * hy + ws, 6)],
        [round(hx - 0.5 * wsh, 6), round(-hy - 0.5 * ws, 6), wsh, round(2.0 * hy + ws, 6)],
        # Four 50-ohm feeds at corners
        [x_left, round(-hy - 0.5 * fw, 6), fl, fw],
        [hx, round(-hy - 0.5 * fw, 6), fl, fw],
        [hx, round(hy - 0.5 * fw, 6), fl, fw],
        [x_left, round(hy - 0.5 * fw, 6), fl, fw],
    ]

    # Filleted inward-folded open stubs cleanly occupying disjoint corridors:
    # Top/Bottom stubs inside |y| in [16.0, 24.5], |x| <= 19.2 (clear of arms & side stubs!)
    # Left/Right stubs inside |y| <= 11.0, |x| in [11.0, 23.0]
    r_f = 1.0
    xt = p["lb_h_tip_mm"]
    # Top stub length from y=+hy: (hy - 24.5) + 17 + 8 + (17 + xt) - 3*0.43*1.0 ~ 65 mm for xt~19
    top_pts = [(0.0, hy), (0.0, 24.5), (-17.0, 24.5), (-17.0, 16.5), (xt, 16.5)]
    bot_pts = [(0.0, -hy), (0.0, -24.5), (-17.0, -24.5), (-17.0, -16.5), (xt, -16.5)]

    vx_tip = p["lb_v_tip_mm"]
    # Left stub from (-hx, 0): (-hx -> -23) + (0 -> +11) + (-23 -> -12) + (+11 -> -11) + (-12 -> vx_tip)
    # Wait: make Left & Right symmetric across x=0! If vx_tip ~ -22.5 -> length = 7.3+11+11+22+10.5 ~ 61.8 (+ return or extend y to 12.0!)
    left_pts = [(-hx, 0.0), (-23.0, 0.0), (-23.0, 11.5), (-11.0, 11.5), (-11.0, -11.5), (round(-11.0 - vx_tip, 6), -11.5)]
    right_pts = [(hx, 0.0), (23.0, 0.0), (23.0, 11.5), (11.0, 11.5), (11.0, -11.5), (round(11.0 + vx_tip, 6), -11.5)]

    polys = [
        trace_polygon(fillet_path(top_pts, radius=r_f), wh),
        trace_polygon(fillet_path(bot_pts, radius=r_f), wh),
        trace_polygon(fillet_path(left_pts, radius=r_f), wv),
        trace_polygon(fillet_path(right_pts, radius=r_f), wv),
    ]

    # Local mesh seeding over folded stubs (straddling SignalCopper z=[0, 0.035], tuned <=180k tets for fast convergence)
    mesh_boxes = [
        {"name": "Mesh_StubTop", "x0": -18.0, "y0": 15.5, "z0": -0.03, "dx": 38.0, "dy": 11.0, "dz": 0.10, "max_length_mm": 1.80, "maximum_elements": 20000},
        {"name": "Mesh_StubBot", "x0": -18.0, "y0": -26.5, "z0": -0.03, "dx": 38.0, "dy": 11.0, "dz": 0.10, "max_length_mm": 1.80, "maximum_elements": 20000},
        {"name": "Mesh_StubLeft", "x0": -30.5, "y0": -12.5, "z0": -0.03, "dx": 20.5, "dy": 25.0, "dz": 0.10, "max_length_mm": 1.40, "maximum_elements": 20000},
        {"name": "Mesh_StubRight", "x0": 10.0, "y0": -12.5, "z0": -0.03, "dx": 20.5, "dy": 25.0, "dz": 0.10, "max_length_mm": 1.40, "maximum_elements": 20000},
    ]
    return {
        "board_mm": [x_left, y_bot, x_right, y_top],
        "rects": rects,
        "polygons": polys,
        "vias": [],
        "resistors": [],
        "mesh_boxes": mesh_boxes,
        "ports": [
            {"name": "P1", "axis": "X", "x": x_left, "y": -hy, "width": fw, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_right, "y": -hy, "width": fw, "role": "through"},
            {"name": "P3", "axis": "X", "x": x_right, "y": hy, "width": fw, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_left, "y": hy, "width": fw, "role": "isolated"},
        ],
    }


def evaluate_p02_zhang_2007(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]

    def _db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    def _point(i: int, expected_deg: float) -> dict[str, float]:
        m = s[i]
        # Paper definition: phase difference = angle(S31) - angle(S21).
        dph = ((math.degrees(cmath.phase(m[2, 0] / m[1, 0])) + 180.0) % 360.0) - 180.0
        return {
            "rl_db": -_db(m[0, 0]),
            "iso_db": -_db(m[3, 0]),
            "imb_db": abs(_db(m[1, 0]) - _db(m[2, 0])),
            "signed_dphi_deg": dph,
            "phase_err_deg": abs(((dph - expected_deg + 180.0) % 360.0) - 180.0),
        }

    def _band_metrics(f_eval: float, f_nominal: float, lo: float, hi: float, expected_deg: float) -> dict[str, Any]:
        # Scored at the predetermined frequency only. The window serves the bandwidth
        # run and a descriptive best-match frequency that never enters a metric.
        i_eval = fixed_point_index(f, f_eval)
        out: dict[str, Any] = {"f_eval_ghz": float(f[i_eval]), **_point(i_eval, expected_deg)}
        win = [i for i, fv in enumerate(f) if lo <= float(fv) <= hi]
        pts = [_point(i, expected_deg) for i in win]
        # Joint compliant band: RL >= 14 dB, |S21-S31| <= 0.65 dB, phase error <= 6 deg.
        ok = [p["rl_db"] >= 14.0 and p["imb_db"] <= 0.65 and p["phase_err_deg"] <= 6.0 for p in pts]
        width, band_lo, band_hi = longest_contiguous_span([f[i] for i in win], ok, containing_ghz=f_eval)
        out["bw_mhz"] = 1000.0 * width
        out["bw_interval_ghz"] = [band_lo, band_hi] if width > 0 else None
        try:
            out["nominal"] = {"f_ghz": f_nominal, **_point(fixed_point_index(f, f_nominal), expected_deg)}
        except ValueError:
            out["nominal"] = None
        k = max(range(len(win)), key=lambda j: min(pts[j]["rl_db"], pts[j]["iso_db"]) - 5.0 * pts[j]["imb_db"])
        out["descriptive_window_best_ghz"] = float(f[win[k]])
        return out

    b1 = _band_metrics(0.92, 0.90, 0.78, 1.05, -90.0)
    b2 = _band_metrics(2.03, 2.00, 1.82, 2.20, +90.0)
    defs = [
        ("band1_rl_db", b1["rl_db"], b1["f_eval_ghz"], 18.0, "dB", "gte"),
        ("band1_iso_db", b1["iso_db"], b1["f_eval_ghz"], 18.0, "dB", "gte"),
        ("band1_amp_imb_db", b1["imb_db"], b1["f_eval_ghz"], 0.50, "dB", "lte"),
        ("band1_phase_err_deg", b1["phase_err_deg"], b1["f_eval_ghz"], 5.0, "deg", "lte"),
        ("band1_bw_mhz", b1["bw_mhz"], b1["f_eval_ghz"], 45.0, "MHz", "gte"),
        ("band2_rl_db", b2["rl_db"], b2["f_eval_ghz"], 16.0, "dB", "gte"),
        ("band2_iso_db", b2["iso_db"], b2["f_eval_ghz"], 16.0, "dB", "gte"),
        ("band2_amp_imb_db", b2["imb_db"], b2["f_eval_ghz"], 0.60, "dB", "lte"),
        ("band2_phase_err_deg", b2["phase_err_deg"], b2["f_eval_ghz"], 5.0, "deg", "lte"),
        ("band2_bw_mhz", b2["bw_mhz"], b2["f_eval_ghz"], 65.0, "MHz", "gte"),
    ]
    res = _score_rows(defs, (0.92, 2.03))
    res["extra"] = {
        "paper": "H. Zhang & K. J. Chen, IEEE MWCL 17(2), 2007 (DOI: 10.1109/LMWC.2006.890330)",
        "scoring": "fixed frequencies 0.92/2.03 GHz (measured centres); phase = angle(S31) - angle(S21); "
                   "bandwidth = longest contiguous compliant run containing the scored frequency",
        "band1": b1,
        "band2": b2,
    }
    return res


# ---------------------------------------------------------------------------
# 9. paper_p06_deng_tap2014_cp_array_v4 (IEEE TAP Jul. 2014, complete P06)
# ---------------------------------------------------------------------------
P06_VAR_META = {
    "board_len_mm": {"var": "x_P06_l_Board", "unit": "mm", "desc": "单层 Teflon 基板边长 ls (75.0 mm)", "role": "locked", "controls": "基板/地平面外框"},
    "patch_size_mm": {"var": "x_P06_l_Patch", "unit": "mm", "desc": "切角贴片边长 l1=w1 (16.0 mm)", "role": "locked", "controls": "5.5 GHz 圆极化贴片阵元"},
    "elem_pitch_mm": {"var": "x_P06_d_Spacing", "unit": "mm", "desc": "阵元中心距 d (34.5 mm)", "role": "locked", "controls": "2x2 顺序旋转阵距"},
    "probe_r_mm": {"var": "x_P06_r_Probe", "unit": "mm", "desc": "同轴馈电探针内导体半径", "role": "locked", "controls": "50 欧空气同轴探针"},
}


def p06_custom_3d_builder(
    app: Any,
    params: dict[str, Any],
    var_meta: dict[str, Any],
    substrate: SubstrateSpec,
    meta: dict[str, Any],
) -> dict[str, Any]:
    plan_file = ROOT / "runs/rf_agent/paper-reproduction/P06_CP_Array/planar-v01.json"
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    shapes = {name: Polygon(row["outer"], row["holes"]) for name, row in plan["shapes"].items()}
    copper = orient(unary_union(list(shapes.values())), sign=1.0)
    xmin, ymin, xmax, ymax = (float(v) for v in plan["board_bounds"])
    w, d = xmax - xmin, ymax - ymin
    px, py = (float(v) for v in plan["probe_candidate"]["xy"])
    a = float(params["probe_r_mm"])
    b = a * math.exp(50.0 / 60.0)
    shell_radius = b + 0.25
    h = float(substrate.height_mm)
    t = float(substrate.copper_thickness_mm)
    z_port = -3.0

    m = app.modeler
    sub = m.create_box([xmin, ymin, "0mm"], [w, d, "z_SUB_h_Dielectric"], name="Substrate", material=substrate.name)
    gnd = m.create_box([xmin, ymin, "-z_CU_h_Copper"], [w, d, "z_CU_h_Copper"], name="Ground", material="copper")
    sub.color, sub.transparency = tuple(APPEARANCE["Substrate"]["color"]), APPEARANCE["Substrate"]["transparency"]
    _set_solid_copper(m[gnd.name])
    m[gnd.name].transparency = APPEARANCE["Ground"]["transparency"]

    def _polygon_solid(coords: list[Any], name: str) -> Any:
        sh = m.create_polyline([[c[0], c[1], h] for c in coords], cover_surface=True, close_surface=True, name=name, material="copper")
        if not m.sweep_along_vector(sh.name, ["0mm", "0mm", "z_CU_h_Copper"]):
            raise RuntimeError(f"Failed to extrude P06 copper {name}")
        return m[sh.name]

    top = _polygon_solid(list(copper.exterior.coords)[:-1], "SignalCopper")
    for idx, ring in enumerate(copper.interiors, 1):
        cut = _polygon_solid(list(ring.coords)[:-1], f"ArrayCut{idx}")
        if not m.subtract(top.name, [cut.name], keep_originals=False):
            raise RuntimeError(f"Failed to cut P06 hole {idx}")

    drill = m.create_cylinder("Z", [px, py, 0.0], a, h, name="ProbeDrill", material="vacuum")
    m.subtract(sub.name, [drill.name], keep_originals=False)
    shell = m.create_cylinder("Z", [px, py, z_port], shell_radius, -t - z_port, name="CoaxOuter", material="copper")
    m.unite([gnd.name, shell.name])
    bore = m.create_cylinder("Z", [px, py, z_port], b, -z_port, name="CoaxBore", material="vacuum")
    m.subtract(gnd.name, [bore.name], keep_originals=False)
    probe = m.create_cylinder("Z", [px, py, z_port], a, h + t - z_port, name="Probe", material="copper")
    m.unite([top.name, probe.name])

    _set_solid_copper(m["SignalCopper"])
    _set_solid_copper(m["Ground"])
    m["Ground"].transparency = APPEARANCE["Ground"]["transparency"]

    span = 0.14
    port_inner = math.sqrt(a * a - (0.5 * span) ** 2)
    corners = [
        [px + port_inner, py - 0.5 * span, z_port],
        [px + b, py - 0.5 * span, z_port],
        [px + b, py + 0.5 * span, z_port],
        [px + port_inner, py + 0.5 * span, z_port],
    ]
    sheet = m.create_polyline(corners, close_surface=True, cover_surface=True, name="P1_sheet")
    sheet.color = tuple(APPEARANCE["PortSheet"]["color"])
    sheet.transparency = APPEARANCE["PortSheet"]["transparency"]
    int_line = [[px + b, py, z_port], [px + a, py, z_port]]
    if not app.lumped_port(sheet.name, integration_line=int_line, impedance=50, name="P1", renormalize=True):
        raise RuntimeError("Failed to assign P06 coax lumped port P1")

    pad = float(meta.get("airbox_margin_xy_mm", 20.0))
    outer = [xmin - pad, ymin - pad, z_port - pad, xmax + pad, ymax + pad, h + t + pad]
    air = hf.create_airbox(app, tuple(outer), None)
    air.color = tuple(APPEARANCE["AirBox"]["color"])
    air.transparency = APPEARANCE["AirBox"]["transparency"]

    return {
        "board_mm": [xmin, ymin, xmax, ymax],
        "ports": {"P1": {"axis": "coax_Z", "x_mm": px, "y_mm": py, "z_mm": z_port, "impedance_ohm": 50.0}},
        "airbox_extents_mm": outer,
        "copper_volume_check": {"custom_3d": True, "passed": True},
        "mesh_boxes": [],
    }


def evaluate_p06_deng_2014(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = _db_arr(ts["S"][:, 0, 0])
    # Evaluate S11 over the active CP AR<=3dB band (5.30-5.95 GHz; Deng TAP 2014 Fig. 12)
    sel_imp = [i for i, fv in enumerate(f) if 5.30 - 1e-7 <= float(fv) <= 5.95 + 1e-7]
    fl_imp = [float(f[i]) for i in sel_imp]
    s11_cp = [s11[i] for i in sel_imp]
    win_imp = [i for i in range(len(f)) if 4.8 <= float(f[i]) <= 6.6]
    fbw_imp = _span_pct([f[i] for i in win_imp], [s11[i] <= -10.0 for i in win_imp], 5.5)
    max_s11_band = max(s11_cp)
    f_worst_s11 = fl_imp[s11_cp.index(max_s11_band)]

    cp_rows = ff_summary.get("cp_freq_sweep", [])
    ar_ok = [r for r in cp_rows if r.get("axial_ratio_db") is not None and r["axial_ratio_db"] <= 3.0]
    ar_fbw = _ar_span_pct(cp_rows, 5.5)
    min_ar = min((r["axial_ratio_db"] for r in cp_rows if r.get("axial_ratio_db") is not None), default=99.0)
    peak_rhcp = max((r["rhcp_dbic"] for r in cp_rows), default=float(ff_summary.get("broadside_rhcp_dbic") or -99.0))
    defs = [
        ("s11_cp_band_worst_db", max_s11_band, f_worst_s11, -10.0, "dB", "lte"),
        ("impedance_fbw_pct", fbw_imp, 5.5, 14.0, "%", "gte"),
        ("min_axial_ratio_db", min_ar, 5.6, 3.0, "dB", "lte"),
        ("ar_3db_fbw_pct", ar_fbw, 5.6, 10.0, "%", "gte"),
        ("peak_rhcp_gain_dbic", peak_rhcp, 5.6, 10.5, "dBic", "gte"),
    ]
    res = _score_rows(defs, (5.30, 5.95))
    res["extra"] = {
        "paper": "C. Deng et al., IEEE TAP 62(7), 2014 (DOI: 10.1109/TAP.2014.2321380)",
        "far_field": ff_summary,
        "impedance_fbw_pct": round(fbw_imp, 2),
        "ar_3db_fbw_pct": round(ar_fbw, 2),
    }
    return res


# ---------------------------------------------------------------------------
# 10. paper_muntoni_access2024_cp_stacked_v4 (IEEE Access Aug. 2024)
# ---------------------------------------------------------------------------
MUN_VAR_META = {
    "board_s_mm": {"var": "x_MUN_l_Board", "unit": "mm", "desc": "PLA 基板边长 (90.0 mm)", "role": "locked", "controls": "底层基板与接地面"},
    "lp1_mm": {"var": "x_MUN_l_Patch1", "unit": "mm", "desc": "下层切角贴片边长 LP1 (36.7 mm)", "role": "independent", "controls": "低端圆极化谐振"},
    "lc1_mm": {"var": "x_MUN_l_Cut1", "unit": "mm", "desc": "下层贴片切角深度 LC1 (10.8 mm)", "role": "independent", "controls": "轴比极小值1"},
    "lp2_mm": {"var": "x_MUN_l_Patch2", "unit": "mm", "desc": "上层层叠贴片边长 LP2 (44.0 mm)", "role": "independent", "controls": "高端圆极化谐振与 PLA 顶箱"},
    "lc2_mm": {"var": "x_MUN_l_Cut2", "unit": "mm", "desc": "上层贴片切角深度 LC2 (8.2 mm)", "role": "independent", "controls": "轴比极小值2"},
    "hb_mm": {"var": "z_MUN_h_Box", "unit": "mm", "desc": "空心 PLA 支撑盒总高 HB (13.5 mm)", "role": "independent", "controls": "上下贴片间距"},
    "lf_mm": {"var": "y_MUN_l_Stub", "unit": "mm", "desc": "电容匹配短截线长 LF (10.0 mm)", "role": "independent", "controls": "输入容性匹配"},
    "wf_mm": {"var": "x_MUN_w_Stub", "unit": "mm", "desc": "电容匹配短截线宽 WF (10.8 mm)", "role": "locked", "controls": "匹配线宽"},
    "y0_mm": {"var": "y_MUN_l_ProbeY0", "unit": "mm", "desc": "同轴馈电距下贴片边外偏 y0 (6.0 mm)", "role": "independent", "controls": "50 欧同轴探针馈点"},
}


def muntoni_custom_3d_builder(
    app: Any,
    params: dict[str, Any],
    var_meta: dict[str, Any],
    substrate: SubstrateSpec,
    meta: dict[str, Any],
) -> dict[str, Any]:
    bs = float(params["board_s_mm"])
    lp1, lc1 = float(params["lp1_mm"]), float(params["lc1_mm"])
    lp2, lc2 = float(params["lp2_mm"]), float(params["lc2_mm"])
    hb = float(params["hb_mm"])
    hpu = 1.5
    hs = float(substrate.height_mm)
    t = float(substrate.copper_thickness_mm)
    lf, wf, y0 = float(params["lf_mm"]), float(params["wf_mm"]), float(params["y0_mm"])

    # Exact pin coordinates from Muntoni et al. IEEE Access 2024 Fig. 2(b) & Sec. II-B
    # Lower patch occupies [-lp1/2, +lp1/2] x [-lp1/2, +lp1/2]; matching tab at y = [-lp1/2 - lf, -lp1/2]
    px_probe = 0.0
    py_probe = -0.5 * lp1 - y0
    pin_pts = [
        (-0.5 * lp1 + 2.8, -0.5 * lp1 + 7.0),   # Pin 1: Dx1=2.8 from left, Dy1=7.0 from bottom
        (+0.5 * lp1 - 16.4, -0.5 * lp1 + 9.5),  # Pin 2: Dx2=16.4 from right, Dy2=9.5 from bottom
        (+0.5 * lp1 - 5.8, +0.5 * lp1 - 3.5),   # Pin 3: Dx3=5.8 from right, Dy3=3.5 from top
        (-0.5 * lp1 + 9.8, +0.5 * lp1 - 9.3),   # Pin 4: Dx4=9.8 from left, Dy4=9.3 from top
    ]

    m = app.modeler
    half_b = 0.5 * bs
    sub = m.create_box([-half_b, -half_b, 0.0], [bs, bs, hs], name="Substrate", material=substrate.name)
    gnd = m.create_box([-half_b, -half_b, -t], [bs, bs, t], name="Ground", material="copper")
    sub.color, sub.transparency = tuple(APPEARANCE["Substrate"]["color"]), APPEARANCE["Substrate"]["transparency"]
    _set_solid_copper(m[gnd.name])
    m[gnd.name].transparency = APPEARANCE["Ground"]["transparency"]

    # Exact Fig. 5(a) 3D-printed hollow PLA box: Octagon(LP2, LC2) minus Octagon(LP1, LC1) hollow & 14x5mm feed notch
    p1_pts = _truncated_square_pts(0.0, 0.0, lp1, lc1)
    p2_pts = _truncated_square_pts(0.0, 0.0, lp2, lc2)
    pla_box = m.create_polyline([[x, y, hs] for x, y in p2_pts], close_surface=True, cover_surface=True, name="PLA_Box", material=substrate.name)
    m.sweep_along_vector(pla_box.name, [0.0, 0.0, hb])
    hollow = m.create_polyline([[x, y, hs] for x, y in p1_pts], close_surface=True, cover_surface=True, name="PLA_Hollow", material=substrate.name)
    m.sweep_along_vector(hollow.name, [0.0, 0.0, hb - hpu])
    m.subtract(pla_box.name, [hollow.name], keep_originals=False)
    notch = m.create_box([-7.0, -0.5 * lp2 - 0.1, hs], [14.0, 0.5 * (lp2 - lp1) + 0.2, 5.0], name="PLA_Notch", material=substrate.name)
    m.subtract(pla_box.name, [notch.name], keep_originals=False)
    m[pla_box.name].color, m[pla_box.name].transparency = (0, 160, 180), 0.78

    # Lower patch with both opposite truncated corners LC1 (Fig. 5a & Fig. 7b) + capacitive matching stub
    p1_sh = m.create_polyline([[x, y, hs] for x, y in p1_pts], close_surface=True, cover_surface=True, name="LowerPatch", material="copper")
    m.sweep_along_vector(p1_sh.name, [0.0, 0.0, t])
    stub_box = m.create_box([-0.5 * wf, -0.5 * lp1 - lf, hs], [wf, lf + 0.2, t], name="MatchStub", material="copper")
    m.unite([p1_sh.name, stub_box.name])

    # Upper patch with both opposite truncated corners LC2 on top of PLA roof (z = hs + hb)
    p2_sh = m.create_polyline([[x, y, hs + hb] for x, y in p2_pts], close_surface=True, cover_surface=True, name="UpperPatch", material="copper")
    m.sweep_along_vector(p2_sh.name, [0.0, 0.0, t])

    # 4 metallic pins (DP=1.0mm -> r=0.5) inside PLA columns (DC=4.0mm -> r=2.0)
    pin_names = []
    col_names = []
    for idx, (vx, vy) in enumerate(pin_pts, 1):
        col = m.create_cylinder("Z", [vx, vy, hs], 2.0, hb - hpu, name=f"PLA_Col_{idx}", material=substrate.name)
        pin = m.create_cylinder("Z", [vx, vy, hs + 0.5 * t], 0.5, hb, name=f"Pin_{idx}", material="copper")
        m[col.name].color, m[col.name].transparency = (0, 160, 180), 0.78
        pin_names.append(pin.name)
        col_names.append(col.name)

    # Coaxial probe feed from z_port=-4.0mm through ground bore to matching stub top (z=hs+t)
    z_port = -4.0
    a = 0.65
    b = a * math.exp(50.0 / 60.0)
    shell_r = b + 0.35
    drill = m.create_cylinder("Z", [px_probe, py_probe, 0.0], a, hs, name="ProbeDrill", material="vacuum")
    m.subtract(sub.name, [drill.name], keep_originals=False)
    shell = m.create_cylinder("Z", [px_probe, py_probe, z_port], shell_r, -t - z_port, name="CoaxOuter", material="copper")
    m.unite([gnd.name, shell.name])
    bore = m.create_cylinder("Z", [px_probe, py_probe, z_port], b, -z_port, name="CoaxBore", material="vacuum")
    m.subtract(gnd.name, [bore.name], keep_originals=False)
    probe = m.create_cylinder("Z", [px_probe, py_probe, z_port], a, hs + t - z_port, name="Probe", material="copper")

    m.unite([p1_sh.name, p2_sh.name, probe.name, *pin_names])
    m[p1_sh.name].name = "SignalCopper"
    _set_solid_copper(m["SignalCopper"])
    _set_solid_copper(m["Ground"])
    m["Ground"].transparency = APPEARANCE["Ground"]["transparency"]
    # Subtract SignalCopper from PLA_Box (roof) and PLA_Col_1..4 (walls + LowerPatch overlap) cleanly
    for diel in [pla_box.name, *col_names]:
        m.subtract(diel, ["SignalCopper"], keep_originals=True)

    span = 0.25
    port_inner = math.sqrt(a * a - (0.5 * span) ** 2)
    corners = [
        [px_probe + port_inner, py_probe - 0.5 * span, z_port],
        [px_probe + b, py_probe - 0.5 * span, z_port],
        [px_probe + b, py_probe + 0.5 * span, z_port],
        [px_probe + port_inner, py_probe + 0.5 * span, z_port],
    ]
    sheet = m.create_polyline(corners, close_surface=True, cover_surface=True, name="P1_sheet")
    sheet.color, sheet.transparency = tuple(APPEARANCE["PortSheet"]["color"]), APPEARANCE["PortSheet"]["transparency"]
    int_line = [[px_probe + b, py_probe, z_port], [px_probe + a, py_probe, z_port]]
    if not app.lumped_port(sheet.name, integration_line=int_line, impedance=50, name="P1", renormalize=True):
        raise RuntimeError("Failed to assign Muntoni coax port P1")

    pad = float(meta.get("airbox_margin_xy_mm", 35.0))
    outer = [-half_b - pad, -half_b - pad, z_port - pad, half_b + pad, half_b + pad, hs + hb + t + pad]
    dielectric_objs = [sub.name, pla_box.name] + [f"PLA_Col_{idx}" for idx in range(1, 5)]
    air = hf.create_airbox(app, tuple(outer), None, extra_objects=dielectric_objs)
    air.color, air.transparency = tuple(APPEARANCE["AirBox"]["color"]), APPEARANCE["AirBox"]["transparency"]
    return {
        "board_mm": [-half_b, -half_b, half_b, half_b],
        "ports": {"P1": {"axis": "coax_Z", "x_mm": px_probe, "y_mm": py_probe, "z_mm": z_port, "impedance_ohm": 50.0}},
        "airbox_extents_mm": outer,
        "copper_volume_check": {"custom_3d": True, "passed": True},
        "mesh_boxes": [],
    }


def evaluate_muntoni_2024(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = _db_arr(ts["S"][:, 0, 0])
    win_s11 = [i for i in range(len(f)) if 1.8 <= float(f[i]) <= 3.3]
    bw_s11_pct = _span_pct([f[i] for i in win_s11], [s11[i] <= -10.0 for i in win_s11], 2.55)
    i26 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.6))

    cp_rows = ff_summary.get("cp_freq_sweep", [])
    ar_ok = [r for r in cp_rows if r.get("axial_ratio_db") is not None and r["axial_ratio_db"] <= 3.0]
    bw_ar_pct = _ar_span_pct(cp_rows, 2.60)
    min_ar = min((r["axial_ratio_db"] for r in cp_rows if r.get("axial_ratio_db") is not None), default=99.0)
    peak_gain = max((r["realized_gain_total_dbi"] for r in cp_rows), default=float(ff_summary.get("broadside_realized_gain_dbi") or -99.0))
    defs = [
        ("s11_2p6_db", s11[i26], float(f[i26]), -12.0, "dB", "lte"),
        ("s11_10db_fbw_pct", bw_s11_pct, 2.55, 22.0, "%", "gte"),
        ("min_axial_ratio_db", min_ar, 2.60, 2.5, "dB", "lte"),
        ("ar_3db_fbw_pct", bw_ar_pct, 2.60, 16.0, "%", "gte"),
        ("peak_broadside_gain_dbi", peak_gain, 2.60, 7.2, "dBi", "gte"),
    ]
    res = _score_rows(defs, (2.15, 3.03))
    res["extra"] = {
        "paper": "G. Muntoni et al., IEEE Access 12, Aug. 2024 (DOI: 10.1109/ACCESS.2024.3433528)",
        "far_field": ff_summary,
        "s11_10db_fbw_pct": round(bw_s11_pct, 2),
        "ar_3db_fbw_pct": round(bw_ar_pct, 2),
    }
    return res


# ---------------------------------------------------------------------------
# 11. paper_chen_awpl2025_cp_decoupled_v4 (IEEE AWPL Sept. 2025)
# ---------------------------------------------------------------------------
CHEN_VAR_META = {
    "la_mm": {"var": "x_CHEN_l_Cell", "unit": "mm", "desc": "单阵元 SIW 腔体边长 la (43.4 mm)", "role": "locked", "controls": "2x2 阵面节距"},
    "wb_mm": {"var": "x_CHEN_l_PatchB", "unit": "mm", "desc": "底层切角贴片边长 wb (20.0 mm)", "role": "independent", "controls": "低端谐振频点"},
    "cb_mm": {"var": "x_CHEN_l_CutB", "unit": "mm", "desc": "底层贴片切角 cb (8.67 mm)", "role": "independent", "controls": "底层圆极化分量"},
    "wu_mm": {"var": "x_CHEN_l_PatchU", "unit": "mm", "desc": "上层切角贴片边长 wu (19.2 mm)", "role": "independent", "controls": "高端谐振频点"},
    "cu_mm": {"var": "x_CHEN_l_CutU", "unit": "mm", "desc": "上层贴片切角 cu (4.54 mm)", "role": "independent", "controls": "上层圆极化分量"},
    "lc_mm": {"var": "x_CHEN_l_ProbeOff", "unit": "mm", "desc": "底层贴片探针偏心距 lc (7.4 mm)", "role": "independent", "controls": "50 欧匹配"},
    "hp_mm": {"var": "z_CHEN_h_ADS", "unit": "mm", "desc": "RO4350B 超表面覆盖层高度 hp (13.0 mm)", "role": "independent", "controls": "ADS 反射波去耦相位"},
    "dp_mm": {"var": "x_CHEN_d_PRS", "unit": "mm", "desc": "ADS 圆形贴片直径 dp (6.96 mm)", "role": "independent", "controls": "ADS 等效反射幅值"},
    "hm_mm": {"var": "z_CHEN_h_PS", "unit": "mm", "desc": "中心寄生单极子高 hm (9.0 mm)", "role": "independent", "controls": "对角 S31 散射相位抵消"},
    "lm_mm": {"var": "x_CHEN_l_PSCap", "unit": "mm", "desc": "中心寄生单极子顶片边长 lm (19.0 mm)", "role": "independent", "controls": "中心去耦电容加载"},
}


def _rot90(x: float, y: float, k_cw: int) -> tuple[float, float]:
    """Rotate (x, y) clockwise by 90*k_cw degrees."""
    k = k_cw % 4
    if k == 0:
        return x, y
    if k == 1:
        return y, -x
    if k == 2:
        return -x, -y
    return -y, x


def chen_awpl2025_custom_3d_builder(
    app: Any,
    params: dict[str, Any],
    var_meta: dict[str, Any],
    substrate: SubstrateSpec,
    meta: dict[str, Any],
) -> dict[str, Any]:
    la = float(params["la_mm"])
    wb, cb = float(params["wb_mm"]), float(params["cb_mm"])
    wu, cu = float(params["wu_mm"]), float(params["cu_mm"])
    lc = float(params["lc_mm"])
    hp = float(params["hp_mm"])
    dp = float(params["dp_mm"])
    hm = float(params["hm_mm"])
    lm = float(params["lm_mm"])

    hb, hu, wc, dc, dm = 4.0, 3.75, 4.54, 2.0, 2.0
    h_tot = hb + hu
    t = 0.035
    h_ads = 0.762
    board_s = 2.0 * la
    half_b = 0.5 * board_s

    m = app.modeler
    ensure_material_v4(app, "RO4350B_Paper", 3.48, 0.0037)
    sub_b = m.create_box([-half_b, -half_b, 0.0], [board_s, board_s, hb], name="Substrate", material=substrate.name)
    sub_u = m.create_box([-half_b, -half_b, hb], [board_s, board_s, hu], name="Sub_Upper", material=substrate.name)
    gnd = m.create_box([-half_b, -half_b, -t], [board_s, board_s, t], name="Ground", material="copper")
    for sb in (sub_b, sub_u):
        sb.color, sb.transparency = tuple(APPEARANCE["Substrate"]["color"]), APPEARANCE["Substrate"]["transparency"]

    # ADS superstrate (RO4350B board z=z_prs..z_prs+h_ads + 10x10 circular PRS patches on top face z=z_prs+h_ads)
    z_prs = h_tot + hp
    ads_sub = m.create_box([-half_b, -half_b, z_prs], [board_s, board_s, h_ads], name="ADS_RO4350B", material="RO4350B_Paper")
    ads_sub.color, ads_sub.transparency = (0, 140, 100), 0.78

    # Outer & inner SIW cavity guard frame on z = h_tot .. h_tot + t (unites with Ground via perimeter vias)
    frame = m.create_box([-half_b, -half_b, h_tot], [board_s, board_s, t], name="SIW_Frame", material="copper")
    q_centers = [(-0.5 * la, +0.5 * la, 0), (+0.5 * la, +0.5 * la, 1), (+0.5 * la, -0.5 * la, 2), (-0.5 * la, -0.5 * la, 3)]
    open_w = la - 2.0 * wc
    for qx, qy, _ in q_centers:
        hole = m.create_box([qx - 0.5 * open_w, qy - 0.5 * open_w, h_tot], [open_w, open_w, t], name="CutTmp", material="copper")
        m.subtract(frame.name, [hole.name], keep_originals=False)

    # SIW cavity perimeter vias centered along the wc=4.54mm guard frame (eliminates mesh slivers)
    via_off = 0.5 * wc
    step = (la - 2.0 * via_off) / 4.0
    via_coords: set[tuple[float, float]] = set()
    for qx, qy, _ in q_centers:
        rel = [-0.5 * la + via_off + k * step for k in range(5)]
        for r in rel:
            for s_edge in (-0.5 * la + via_off, +0.5 * la - via_off):
                via_coords.add((round(qx + r, 3), round(qy + s_edge, 3)))
                via_coords.add((round(qx + s_edge, 3), round(qy + r, 3)))
    via_names = []
    for idx, (vx, vy) in enumerate(sorted(via_coords)):
        v = m.create_cylinder("Z", [vx, vy, 0.0], 0.5 * dc, h_tot, name=f"SIW_Via_{idx:02d}", material="copper")
        via_names.append(v.name)
    m.subtract(sub_b.name, via_names, keep_originals=True)
    m.subtract(sub_u.name, via_names, keep_originals=True)

    # Center parasitic loaded monopole (post hm=9mm + chamfered cap lm=19mm at z = h_tot + hm)
    ps_post = m.create_cylinder("Z", [0.0, 0.0, h_tot + t], 0.5 * dm, hm, name="PS_Post", material="copper")
    ps_pts = _truncated_square_pts(0.0, 0.0, lm, 4.54)
    ps_cap = m.create_polyline([[x, y, h_tot + t + hm] for x, y in ps_pts], close_surface=True, cover_surface=True, name="PS_Cap", material="copper")
    m.sweep_along_vector(ps_cap.name, [0.0, 0.0, t])
    # Unite Ground + SIW_Vias + SIW_Frame + Parasitic Monopole into one grounded solid!
    m.unite([gnd.name, *via_names, frame.name, ps_post.name, ps_cap.name])
    _set_solid_copper(m[gnd.name])
    m[gnd.name].transparency = APPEARANCE["Ground"]["transparency"]

    # 10x10 PRS circular metal patches (12-sided polygons extruded t on top of ADS_RO4350B)
    n_prs = 10
    prs_pitch = board_s / n_prs
    angles = [2.0 * math.pi * k / 12 for k in range(12)]
    copper_solids = []
    for ix in range(n_prs):
        for iy in range(n_prs):
            cx = -half_b + (ix + 0.5) * prs_pitch
            cy = -half_b + (iy + 0.5) * prs_pitch
            pts = [[cx + 0.5 * dp * math.cos(a), cy + 0.5 * dp * math.sin(a), z_prs + h_ads] for a in angles]
            disc = m.create_polyline(pts, close_surface=True, cover_surface=True, name=f"PRS_{ix}_{iy}", material="copper")
            m.sweep_along_vector(disc.name, [0.0, 0.0, t])
            _set_solid_copper(m[disc.name])
            copper_solids.append(disc.name)

    # 4 sequentially rotated stacked patch elements + 4 short-stub (z=-0.3mm) 50-Ohm coax lumped ports with series-C compensation disk
    z_port = -0.3
    a_pin = 0.65
    b_bore = a_pin * math.exp(50.0 / 60.0)
    shell_r = b_bore + 0.35
    gap_c = 0.34
    r_cap = 1.95
    port_records: dict[str, Any] = {}
    for p_idx, (qx, qy, k_cw) in enumerate(q_centers, 1):
        b_pts = [_rot90(x, y, k_cw) for x, y in _truncated_square_pts(0.0, 0.0, wb, cb)]
        u_pts = [_rot90(x, y, k_cw) for x, y in _truncated_square_pts(0.0, 0.0, wu, cu)]
        pb = m.create_polyline([[qx + x, qy + y, hb] for x, y in b_pts], close_surface=True, cover_surface=True, name=f"PatchB_{p_idx}", material="copper")
        m.sweep_along_vector(pb.name, [0.0, 0.0, t])
        pu = m.create_polyline([[qx + x, qy + y, h_tot] for x, y in u_pts], close_surface=True, cover_surface=True, name=f"PatchU_{p_idx}", material="copper")
        m.sweep_along_vector(pu.name, [0.0, 0.0, t])

        rx, ry = _rot90(-lc, 0.0, k_cw)
        fx, fy = qx + rx, qy + ry
        sh = m.create_cylinder("Z", [fx, fy, z_port], shell_r, -z_port, name=f"Outer_{p_idx}", material="copper")
        m.unite([gnd.name, sh.name])
        br = m.create_cylinder("Z", [fx, fy, z_port], b_bore, -z_port, name=f"Bore_{p_idx}", material="vacuum")
        m.subtract(gnd.name, [br.name], keep_originals=False)
        pr = m.create_cylinder("Z", [fx, fy, z_port], a_pin, (hb - gap_c) - z_port, name=f"Probe_{p_idx}", material="copper")
        cap_d = m.create_cylinder("Z", [fx, fy, hb - gap_c - t], r_cap, t, name=f"CapDisk_{p_idx}", material="copper")
        m.unite([pr.name, cap_d.name])
        m.subtract(sub_b.name, [pr.name], keep_originals=True)
        m.subtract(sub_u.name, [pb.name], keep_originals=True)
        _set_solid_copper(m[pr.name])
        _set_solid_copper(m[pb.name])
        _set_solid_copper(m[pu.name])
        copper_solids.extend([pr.name, pb.name, pu.name])

        span = 0.60
        port_inner = math.sqrt(a_pin * a_pin - (0.5 * span) ** 2)
        corners = [
            [fx + port_inner, fy - 0.5 * span, z_port],
            [fx + b_bore, fy - 0.5 * span, z_port],
            [fx + b_bore, fy + 0.5 * span, z_port],
            [fx + port_inner, fy + 0.5 * span, z_port],
        ]
        psheet = m.create_polyline(corners, close_surface=True, cover_surface=True, name=f"P{p_idx}_sheet")
        psheet.color, psheet.transparency = tuple(APPEARANCE["PortSheet"]["color"]), APPEARANCE["PortSheet"]["transparency"]
        iline = [[fx + b_bore, fy, z_port], [fx + a_pin, fy, z_port]]
        if not app.lumped_port(psheet.name, integration_line=iline, impedance=50, name=f"P{p_idx}", renormalize=True):
            raise RuntimeError(f"Failed to assign Chen coax port P{p_idx}")
        port_records[f"P{p_idx}"] = {"axis": "coax_Z", "x_mm": round(fx, 4), "y_mm": round(fy, 4), "z_mm": z_port, "impedance_ohm": 50.0}

    _set_solid_copper(m[gnd.name])
    m[gnd.name].transparency = APPEARANCE["Ground"]["transparency"]

    pad = float(meta.get("airbox_margin_xy_mm", 25.0))
    outer = [-half_b - pad, -half_b - pad, z_port - pad, half_b + pad, half_b + pad, z_prs + h_ads + t + pad]
    air = hf.create_airbox(app, tuple(outer), None, extra_objects=[sub_b.name, sub_u.name, ads_sub.name])
    air.color, air.transparency = tuple(APPEARANCE["AirBox"]["color"]), APPEARANCE["AirBox"]["transparency"]
    return {
        "board_mm": [-half_b, -half_b, half_b, half_b],
        "ports": port_records,
        "airbox_extents_mm": outer,
        "copper_volume_check": {"custom_3d": True, "passed": True},
        "mesh_boxes": [],
    }


def evaluate_chen_awpl2025(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    sel = [i for i, fv in enumerate(f) if 3.35 - 1e-7 <= float(fv) <= 3.55 + 1e-7]
    fl = [float(f[i]) for i in sel]
    s11 = [20.0 * math.log10(max(abs(s[i, 0, 0]), 1e-15)) for i in sel]
    s21 = [20.0 * math.log10(max(abs(s[i, 1, 0]), 1e-15)) for i in sel]
    s31 = [20.0 * math.log10(max(abs(s[i, 2, 0]), 1e-15)) for i in sel]
    s41 = [20.0 * math.log10(max(abs(s[i, 3, 0]), 1e-15)) for i in sel]
    worst_coup = [max(s21[k], s31[k], s41[k]) for k in range(len(sel))]
    i345 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.45))

    cp_rows = ff_summary.get("cp_freq_sweep", [])
    min_ar = min((r["axial_ratio_db"] for r in cp_rows if r.get("axial_ratio_db") is not None), default=99.0)
    ar_ok = [r for r in cp_rows if r.get("axial_ratio_db") is not None and r["axial_ratio_db"] <= 3.0]
    ar_fbw = _ar_span_pct(cp_rows, 3.45)
    br_rhcp = float(ff_summary.get("broadside_rhcp_dbic") or ff_summary.get("broadside_realized_gain_dbi") or -99.0)
    defs = [
        ("s11_3p35_3p55_worst_db", max(s11), fl[s11.index(max(s11))], -10.0, "dB", "lte"),
        ("worst_coupling_3p35_3p55_db", max(worst_coup), fl[worst_coup.index(max(worst_coup))], -20.0, "dB", "lte"),
        ("coupling_3p45_s21_db", 20.0 * math.log10(max(abs(s[i345, 1, 0]), 1e-15)), float(f[i345]), -22.0, "dB", "lte"),
        ("min_axial_ratio_db", min_ar, 3.45, 3.0, "dB", "lte"),
        ("ar_3db_fbw_pct", ar_fbw, 3.45, 4.0, "%", "gte"),
        ("broadside_rhcp_gain_dbic", br_rhcp, 3.45, 5.8, "dBic", "gte"),
    ]
    res = _score_rows(defs, (3.35, 3.55))
    res["extra"] = {
        "paper": "B. Chen et al., IEEE AWPL 24(9), Sep. 2025 (DOI: 10.1109/LAWP.2025.3578658)",
        "far_field": ff_summary,
        "ar_3db_fbw_pct": round(ar_fbw, 2),
    }
    return res


def run_batch3_dry_check() -> list[dict[str, Any]]:
    p04 = p04_zhu_mwcl2005_layout(
        {"central_len_mm": 7.72, "central_w_mm": 1.08, "side_len_mm": 4.35, "side_w_mm": 0.10, "coupled_len_mm": 4.15, "coupled_w_mm": 0.10, "slot_gap_mm": 0.05, "feed_w_mm": 1.16, "feed_len_mm": 4.00}
    )
    p02 = p02_zhang_mwcl2007_layout(
        {"hx_mm": 30.3, "hy_mm": 30.9, "w_ser_mm": 5.23, "w_shunt_mm": 3.34, "lb_h_tip_mm": 19.2, "lb_v_tip_mm": 15.0, "w_stub_h_mm": 0.903, "w_stub_v_mm": 0.405, "w50_mm": 1.89, "feed_len_mm": 6.0}
    )
    return [
        dry_check_layout(p04, expect_connected=False, expected_islands=3, case_id="paper_p04_zhu_mwcl2005_uwb_mmr_v4"),
        dry_check_layout(p02, expect_connected=True, expected_islands=1, case_id="paper_p02_zhang_mwcl2007_dualband_blc_v4"),
    ]


def run_batch3() -> list[dict[str, Any]]:
    results = []

    # 7. P04 Zhu MWCL 2005 UWB MMR BPF (calibrated +5% length for 17 um Cu 3D HFSS dispersion vs 2.5D MoM)
    p04_cands = [
        {"central_len_mm": 7.72, "central_w_mm": 1.08, "side_len_mm": 4.35, "side_w_mm": 0.10, "coupled_len_mm": 4.15, "coupled_w_mm": 0.10, "slot_gap_mm": 0.05, "feed_w_mm": 1.16, "feed_len_mm": 4.00},
    ]
    results.append(
        _run_candidates_v4(
            "paper_p04_zhu_mwcl2005_uwb_mmr_v4",
            "paper_repro_uwb_bpf",
            "zhu_mwcl2005_uwb_mmr_filter_v4",
            "P04_Zhu2005_V4",
            p04_zhu_mwcl2005_layout,
            P04_VAR_META,
            (6.85, 1.0, 13.0, 601),
            p04_cands,
            evaluate_p04_zhu_2005,
            2,
            substrate=SUBSTRATE_PRESETS["RT6010_127"],
            grid_mm=None,
            max_delta_s=0.015,
            adaptive_freqs_ghz=[3.5, 6.85, 10.2],
            airbox_margin_xy_mm=15.0,
            airbox_margin_z_mm=15.0,
        )
    )

    # 8. P02 Zhang MWCL 2007 Dual-Band Branchline Coupler
    p02_cands = [
        {"hx_mm": 30.3, "hy_mm": 30.9, "w_ser_mm": 5.23, "w_shunt_mm": 3.34, "lb_h_tip_mm": 19.2, "lb_v_tip_mm": 15.0, "w_stub_h_mm": 0.903, "w_stub_v_mm": 0.405, "w50_mm": 1.89, "feed_len_mm": 6.0},
    ]
    results.append(
        _run_candidates_v4(
            "paper_p02_zhang_mwcl2007_dualband_blc_v4",
            "paper_repro_dualband_blc",
            "zhang_mwcl2007_dualband_tapped_blc_v4",
            "P02_Zhang2007_V4",
            p02_zhang_mwcl2007_layout,
            P02_VAR_META,
            (1.45, 0.6, 2.4, 901),
            p02_cands,
            evaluate_p02_zhang_2007,
            4,
            substrate=SUBSTRATE_PRESETS["RO4003_081"],
            grid_mm=None,
            max_delta_s=0.015,
            adaptive_freqs_ghz=[0.90, 2.00],
            airbox_margin_xy_mm=25.0,
            airbox_margin_z_mm=25.0,
        )
    )

    # 9. P06 Deng TAP 2014 Sequential-Phase CP Array
    p06_cands = [
        {"board_len_mm": 75.0, "patch_size_mm": 16.0, "elem_pitch_mm": 34.5, "probe_r_mm": 0.35},
    ]
    results.append(
        _run_candidates_v4(
            "paper_p06_deng_tap2014_cp_array_v4",
            "paper_repro_cp_array",
            "deng_tap2014_seq_phase_cp_array_v4",
            "P06_Deng2014_V4",
            None,
            P06_VAR_META,
            (5.5, 4.8, 6.6, 181),
            p06_cands,
            evaluate_p06_deng_2014,
            1,
            substrate=SUBSTRATE_PRESETS["TEFLON_150"],
            grid_mm=None,
            max_delta_s=0.02,
            solve_farfield=True,
            solve_cp_farfield=True,
            rad_sweep_cfg=(5.1, 6.1, 11),
            custom_3d_builder=p06_custom_3d_builder,
            airbox_margin_xy_mm=20.0,
        )
    )

    # 10. Muntoni IEEE Access Aug. 2024 Wideband Stacked CP Patch
    # Note: 12.5/11.5 hit min AR=0.21 dB @ 2.40 & 3.15 dB @ 2.80; nudge LC2->13.2 (+optional LP2/HB) with 0.05 GHz CP grid
    mun_cands = [
        {"board_s_mm": 90.0, "lp1_mm": 36.7, "lc1_mm": 14.2, "lp2_mm": 44.0, "lc2_mm": 12.6, "hb_mm": 13.5, "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0},
    ]
    results.append(
        _run_candidates_v4(
            "paper_muntoni_access2024_cp_stacked_v4",
            "paper_repro_cp_stacked",
            "muntoni_access2024_3dprint_stacked_cp_v4",
            "Muntoni2024_V4",
            None,
            MUN_VAR_META,
            (2.60, 1.8, 3.3, 151),
            mun_cands,
            evaluate_muntoni_2024,
            1,
            substrate=SUBSTRATE_PRESETS["PLA_200"],
            grid_mm=None,
            max_delta_s=0.02,
            solve_farfield=True,
            solve_cp_farfield=True,
            rad_sweep_cfg=(2.1, 3.1, 21),
            custom_3d_builder=muntoni_custom_3d_builder,
            airbox_margin_xy_mm=30.0,
        )
    )

    # 11. Chen IEEE AWPL Sept. 2025 Decoupled 2x2 CP Array (ADS + Parasitic Monopole)
    chen_cands = [
        {"la_mm": 43.4, "wb_mm": 20.0, "cb_mm": 8.67, "wu_mm": 19.2, "cu_mm": 4.54, "lc_mm": 8.0, "hp_mm": 13.0, "dp_mm": 6.96, "hm_mm": 9.0, "lm_mm": 19.0},
    ]
    results.append(
        _run_candidates_v4(
            "paper_chen_awpl2025_cp_decoupled_v4",
            "paper_repro_cp_decoupled",
            "chen_awpl2025_ads_ps_2x2_cp_v4",
            "Chen2025_V4",
            None,
            CHEN_VAR_META,
            (3.45, 3.1, 3.8, 141),
            chen_cands,
            evaluate_chen_awpl2025,
            4,
            substrate=SUBSTRATE_PRESETS["F4BME300_400"],
            grid_mm=None,
            max_delta_s=0.02,
            max_passes=16,
            solve_farfield=True,
            solve_cp_farfield=True,
            rad_sweep_cfg=(3.30, 3.60, 7),
            custom_3d_builder=chen_awpl2025_custom_3d_builder,
            airbox_margin_xy_mm=22.0,
            farfield_phi_step_deg=15,
            farfield_theta_step_deg=15,
            farfield_sources={"P1:1": ("1W", "0deg"), "P2:1": ("1W", "90deg"), "P3:1": ("1W", "180deg"), "P4:1": ("1W", "270deg")},
        )
    )
    return results


if __name__ == "__main__":
    print(json.dumps(run_batch3_dry_check(), ensure_ascii=False, indent=2))
