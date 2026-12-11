"""Pillar 2 (3 millimeter-wave 28 GHz / 5G FR2 devices on RT/duroid 5880 h=0.254mm, 0.05mm grid):
4. mmw_28g_siw_bpf_v4: 28 GHz 3rd-order SIW inductive-post bandpass filter.
5. mmw_28g_siw_coupler_v4: 28 GHz SIW H-plane Riblet short-slot 3dB quadrature coupler.
6. mmw_28g_patch_array_2x2_v4: 28 GHz 2x2 inset-fed patch array with equal-path corporate feed.
"""

from __future__ import annotations

import cmath
import json
import math
from typing import Any

from .common_v4 import _db_arr, _passband_split_dip_db, _run_candidates_v4, _score_rows, dry_check_layout
from .parametric_hfss_v4 import SUBSTRATE_PRESETS, fillet_path, trace_polygon


# ---------------------------------------------------------------------------
# 4. mmw_28g_siw_bpf_v4 (28 GHz 3rd-order SIW inductive-post BPF)
# ---------------------------------------------------------------------------
MMW_BPF_VAR_META = {
    "a_siw_mm": {"var": "y_MBPF_w_SIW", "unit": "mm", "desc": "SIW 过孔中心有效宽度", "role": "independent", "controls": "主模截止频率与通带位置"},
    "cav1_len_mm": {"var": "x_MBPF_l_Cav1", "unit": "mm", "desc": "首尾谐振腔长度 (Iris1-2 / Iris3-4)", "role": "independent", "controls": "外腔 TE101 谐振频率"},
    "cav2_len_mm": {"var": "x_MBPF_l_Cav2", "unit": "mm", "desc": "中心谐振腔长度 (Iris2-3)", "role": "independent", "controls": "中腔 TE101 谐振频率"},
    "iris_ext_y_mm": {"var": "y_MBPF_w_IrisExt", "unit": "mm", "desc": "外部耦合膜片过孔半宽", "role": "independent", "controls": "外部品质因数 Qe"},
    "iris_int_y_mm": {"var": "y_MBPF_w_IrisInt", "unit": "mm", "desc": "内部耦合膜片过孔半宽", "role": "independent", "controls": "腔间耦合系数 k12"},
    "taper_len_mm": {"var": "x_MBPF_l_Taper", "unit": "mm", "desc": "微带-SIW 渐变过渡长", "role": "independent", "controls": "28 GHz 过渡回损"},
    "taper_w_mm": {"var": "y_MBPF_w_Taper", "unit": "mm", "desc": "渐变过渡末端宽度", "role": "independent", "controls": "SIW 馈电匹配"},
    "w50_mm": {"var": "y_MBPF_w_Feed", "unit": "mm", "desc": "50 欧微带馈线宽 (RT5880 0.254mm)", "role": "locked", "controls": "P1/P2 端口宽度"},
    "feed_len_mm": {"var": "x_MBPF_l_Feed", "unit": "mm", "desc": "50 欧输入输出馈线长度", "role": "locked", "controls": "板边端口引出长"},
}


def mmw_28g_siw_bpf_v4_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    a = p["a_siw_mm"]
    vh = round(0.5 * a, 6)
    c1 = p["cav1_len_mm"]
    c2 = p["cav2_len_mm"]
    tl = p["taper_len_mm"]
    tw = p["taper_w_mm"]
    fl = p["feed_len_mm"]
    via_r = 0.20
    margin_end = 1.35

    siw_len = round(2.0 * margin_end + 2.0 * c1 + c2, 6)
    plate_hy = round(vh + 0.55, 6)
    x_t1 = fl
    x_s0 = round(x_t1 + tl, 6)
    x_s1 = round(x_s0 + siw_len, 6)
    x_t2 = round(x_s1 + tl, 6)
    total_x = round(x_t2 + fl, 6)

    ir1 = round(x_s0 + margin_end, 6)
    ir2 = round(ir1 + c1, 6)
    ir3 = round(ir2 + c2, 6)
    ir4 = round(ir3 + c1, 6)

    rects = [
        [0.0, round(-0.5 * w50, 6), fl, w50],
        [x_s0, -plate_hy, siw_len, round(2.0 * plate_hy, 6)],
        [x_t2, round(-0.5 * w50, 6), fl, w50],
    ]
    polygons = [
        [[x_t1, round(-0.5 * w50, 6)], [x_s0, round(-0.5 * tw, 6)], [x_s0, round(0.5 * tw, 6)], [x_t1, round(0.5 * w50, 6)]],
        [[x_s1, round(-0.5 * tw, 6)], [x_t2, round(-0.5 * w50, 6)], [x_t2, round(0.5 * w50, 6)], [x_s1, round(0.5 * tw, 6)]],
    ]
    vias = []
    # Sidewall via rows (fixed count on uniform spacing across siw_len)
    n_wall = 21
    for k in range(n_wall):
        vx = round(x_s0 + 0.35 + k * (siw_len - 0.70) / (n_wall - 1), 6)
        vias.append({"name": f"WallT_{k:02d}", "x": vx, "y": vh, "radius": via_r})
        vias.append({"name": f"WallB_{k:02d}", "x": vx, "y": -vh, "radius": via_r})

    # 4 inductive-post iris pairs
    for name, ix, iy in [
        ("Ir1", ir1, p["iris_ext_y_mm"]),
        ("Ir2", ir2, p["iris_int_y_mm"]),
        ("Ir3", ir3, p["iris_int_y_mm"]),
        ("Ir4", ir4, p["iris_ext_y_mm"]),
    ]:
        vias.append({"name": f"{name}_T", "x": ix, "y": iy, "radius": via_r})
        vias.append({"name": f"{name}_B", "x": ix, "y": -iy, "radius": via_r})

    return {
        "board_mm": [0.0, round(-(plate_hy + 2.5), 6), total_x, round(plate_hy + 2.5, 6)],
        "rects": rects,
        "polygons": polygons,
        "vias": vias,
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


def evaluate_mmw_bpf_v4(ts: dict[str, Any], band_ghz: tuple[float, float] = (27.3, 28.7)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s21 = _db_arr(s[:, 1, 0])
    s11 = _db_arr(s[:, 0, 0])
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    fl = [float(f[i]) for i in sel]
    s11_in = [s11[i] for i in sel]
    s21_in = [s21[i] for i in sel]
    dip_db, dip_f = _passband_split_dip_db(f, s21, 26.2, 29.8)
    i24 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 24.0))
    i32 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 32.0))
    win = [i for i, fv in enumerate(f) if 26.0 <= float(fv) <= 30.0]
    ipk = max(win, key=lambda i: s21[i])
    defs = [
        ("passband_worst_s11_db", max(s11_in), fl[s11_in.index(max(s11_in))], -13.0, "dB", "lte"),
        ("passband_worst_s21_db", min(s21_in), fl[s21_in.index(min(s21_in))], -2.6, "dB", "gte"),
        ("passband_dip_db", dip_db, dip_f, 0.70, "dB", "lte"),
        ("peak_offset_ghz", abs(float(f[ipk]) - 28.0), float(f[ipk]), 0.35, "GHz", "lte"),
        ("stopband_24g_s21_db", s21[i24], float(f[i24]), -25.0, "dB", "lte"),
        ("stopband_32g_s21_db", s21[i32], float(f[i32]), -22.0, "dB", "lte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {"peak_ghz": float(f[ipk]), "peak_s21_db": float(s21[ipk]), "passband_dip_db": dip_db}
    return res


# ---------------------------------------------------------------------------
# 5. mmw_28g_siw_coupler_v4 (28 GHz SIW H-plane Riblet short-slot 3dB coupler)
# ---------------------------------------------------------------------------
MMW_CPL_VAR_META = {
    "a_wg_mm": {"var": "y_MCPL_w_WG", "unit": "mm", "desc": "单路输入输出 SIW 波导宽度", "role": "independent", "controls": "主模 TE10 传输波导宽"},
    "w_coup_mm": {"var": "y_MCPL_w_Coup", "unit": "mm", "desc": "双模耦合区全宽 (TE10+TE20)", "role": "independent", "controls": "TE10/TE20 相位常数差"},
    "l_ap_mm": {"var": "x_MCPL_l_Aperture", "unit": "mm", "desc": "中间共墙开孔耦合长度", "role": "independent", "controls": "3dB 功分耦合比"},
    "taper_len_mm": {"var": "x_MCPL_l_Taper", "unit": "mm", "desc": "微带-SIW 渐变过渡长", "role": "independent", "controls": "四端口输入回损"},
    "taper_w_mm": {"var": "y_MCPL_w_Taper", "unit": "mm", "desc": "渐变过渡末端宽度", "role": "independent", "controls": "渐变过渡匹配"},
    "w50_mm": {"var": "y_MCPL_w_Feed", "unit": "mm", "desc": "50 欧微带线宽 (RT5880 0.254mm)", "role": "locked", "controls": "P1..P4 端口线宽"},
    "out_y_mm": {"var": "y_MCPL_l_PortY", "unit": "mm", "desc": "微带引出半间距", "role": "locked", "controls": "P1/P4 与 P2/P3 端口 Y 距"},
}


def mmw_28g_siw_coupler_v4_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    awg = p["a_wg_mm"]
    wc = p["w_coup_mm"]
    lap = p["l_ap_mm"]
    tl = p["taper_len_mm"]
    tw = p["taper_w_mm"]
    oy = p["out_y_mm"]
    via_r = 0.20

    wg_wing = 2.0  # enclosed dual-SIW length before/after aperture
    siw_total = round(lap + 2.0 * wg_wing, 6)
    x_feed = 2.5
    x_t1 = round(x_feed + 2.0, 6)
    x_s0 = round(x_t1 + tl, 6)
    x_ap0 = round(x_s0 + wg_wing, 6)
    x_ap1 = round(x_ap0 + lap, 6)
    x_s1 = round(x_ap1 + wg_wing, 6)
    x_t2 = round(x_s1 + tl, 6)
    total_x = round(x_t2 + 4.5, 6)

    y_wg_c = round(0.5 * awg, 6)
    plate_top_y = round(max(awg, 0.5 * wc) + 0.55, 6)

    # Top copper plates: separate upper & lower dual-wall plates merged across [x_ap0-0.4, x_ap1+0.4]
    rects = [
        [x_s0, -plate_top_y, siw_total, round(2.0 * plate_top_y, 6)],
    ]
    polys = [
        # 4 microstrip tapers at y = +/- y_wg_c
        [[x_t1, round(y_wg_c - 0.5 * w50, 6)], [x_s0, round(y_wg_c - 0.5 * tw, 6)], [x_s0, round(y_wg_c + 0.5 * tw, 6)], [x_t1, round(y_wg_c + 0.5 * w50, 6)]],
        [[x_t1, round(-y_wg_c - 0.5 * w50, 6)], [x_s0, round(-y_wg_c - 0.5 * tw, 6)], [x_s0, round(-y_wg_c + 0.5 * tw, 6)], [x_t1, round(-y_wg_c + 0.5 * w50, 6)]],
        [[x_s1, round(y_wg_c - 0.5 * tw, 6)], [x_t2, round(y_wg_c - 0.5 * w50, 6)], [x_t2, round(y_wg_c + 0.5 * w50, 6)], [x_s1, round(y_wg_c + 0.5 * tw, 6)]],
        [[x_s1, round(-y_wg_c - 0.5 * tw, 6)], [x_t2, round(-y_wg_c - 0.5 * w50, 6)], [x_t2, round(-y_wg_c + 0.5 * w50, 6)], [x_s1, round(-y_wg_c + 0.5 * tw, 6)]],
        # 4 smooth 50-ohm S-bends to ports P1..P4 at y = +/- oy (P1 bot-left, P4 top-left, P2 bot-right, P3 top-right)
        trace_polygon(fillet_path([(0.0, -oy), (x_feed, -oy), (x_feed, -y_wg_c), (x_t1, -y_wg_c)], radius=0.65), w50),
        trace_polygon(fillet_path([(0.0, oy), (x_feed, oy), (x_feed, y_wg_c), (x_t1, y_wg_c)], radius=0.65), w50),
        trace_polygon(fillet_path([(x_t2, -y_wg_c), (round(x_t2 + 2.0, 6), -y_wg_c), (round(x_t2 + 2.0, 6), -oy), (total_x, -oy)], radius=0.65), w50),
        trace_polygon(fillet_path([(x_t2, y_wg_c), (round(x_t2 + 2.0, 6), y_wg_c), (round(x_t2 + 2.0, 6), oy), (total_x, oy)], radius=0.65), w50),
    ]

    vias = []
    # Outer wall vias along dual waveguides [x_s0..x_s1]: smoothly use +/- awg on wings and +/- 0.5*wc inside aperture
    n_wing = 4
    for k in range(n_wing):
        vx_l = round(x_s0 + 0.25 + k * (wg_wing - 0.25) / (n_wing - 1), 6)
        vx_r = round(x_ap1 + k * (wg_wing - 0.25) / (n_wing - 1), 6)
        for idx_tag, vx in [(f"L{k}", vx_l), (f"R{k}", vx_r)]:
            vias.append({"name": f"OutT_{idx_tag}", "x": vx, "y": awg, "radius": via_r})
            vias.append({"name": f"OutB_{idx_tag}", "x": vx, "y": -awg, "radius": via_r})
            vias.append({"name": f"Mid_{idx_tag}", "x": vx, "y": 0.0, "radius": via_r})

    n_ap = 12
    hy_c = round(0.5 * wc, 6)
    for k in range(n_ap):
        vx = round(x_ap0 + 0.5 + k * (lap - 1.0) / (n_ap - 1), 6)
        vias.append({"name": f"ApT_{k:02d}", "x": vx, "y": hy_c, "radius": via_r})
        vias.append({"name": f"ApB_{k:02d}", "x": vx, "y": -hy_c, "radius": via_r})

    return {
        "board_mm": [0.0, round(-(max(plate_top_y, oy) + 2.5), 6), total_x, round(max(plate_top_y, oy) + 2.5, 6)],
        "rects": rects,
        "polygons": polys,
        "vias": vias,
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": -oy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": -oy, "width": w50, "role": "through"},
            {"name": "P3", "axis": "X", "x": total_x, "y": oy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": 0.0, "y": oy, "width": w50, "role": "isolated"},
        ],
    }


def evaluate_mmw_coupler_v4(ts: dict[str, Any], band_ghz: tuple[float, float] = (27.3, 28.7)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, isos, imbs, ph_errs, fl = [], [], [], [], []
    for i in sel:
        m = s[i]
        rl = min(-20.0 * math.log10(max(abs(m[k, k]), 1e-15)) for k in range(4))
        iso = -20.0 * math.log10(max(abs(m[3, 0]), 1e-15))
        s21 = 20.0 * math.log10(max(abs(m[1, 0]), 1e-15))
        s31 = 20.0 * math.log10(max(abs(m[2, 0]), 1e-15))
        dph = abs(((math.degrees(cmath.phase(m[1, 0] / m[2, 0])) + 180.0) % 360.0) - 180.0)
        rls.append(rl)
        isos.append(iso)
        imbs.append(abs(s21 - s31))
        ph_errs.append(abs(dph - 90.0))
        fl.append(float(f[i]))
    defs = [
        ("worst_rl_db", min(rls), fl[rls.index(min(rls))], 15.0, "dB", "gte"),
        ("min_isolation_db", min(isos), fl[isos.index(min(isos))], 15.0, "dB", "gte"),
        ("max_amp_imbalance_db", max(imbs), fl[imbs.index(max(imbs))], 0.90, "dB", "lte"),
        ("max_quad_phase_err_deg", max(ph_errs), fl[ph_errs.index(max(ph_errs))], 5.5, "deg", "lte"),
    ]
    return _score_rows(defs, band_ghz)


# ---------------------------------------------------------------------------
# 6. mmw_28g_patch_array_2x2_v4 (28 GHz 2x2 patch array on RT/duroid 5880)
# ---------------------------------------------------------------------------
MMW_PA_VAR_META = {
    "patch_len_mm": {"var": "x_MPA_l_Patch", "unit": "mm", "desc": "28 GHz 贴片谐振长", "role": "independent", "controls": "28 GHz 谐振中心频率"},
    "patch_width_mm": {"var": "y_MPA_w_Patch", "unit": "mm", "desc": "28 GHz 贴片辐射宽", "role": "independent", "controls": "辐射电导与方向图增益"},
    "inset_depth_mm": {"var": "x_MPA_l_Inset", "unit": "mm", "desc": "嵌入式凹槽切深", "role": "independent", "controls": "贴片输入实部匹配"},
    "inset_gap_mm": {"var": "y_MPA_w_Gap", "unit": "mm", "desc": "嵌入式槽缝宽", "role": "locked", "controls": "凹槽边界"},
    "dx_mm": {"var": "x_MPA_l_SpacingX", "unit": "mm", "desc": "X 向阵元间距 (~0.6 lambda0)", "role": "locked", "controls": "阵列口径与栅瓣抑制"},
    "dy_mm": {"var": "y_MPA_l_SpacingY", "unit": "mm", "desc": "Y 向阵元间距", "role": "locked", "controls": "阵列口径"},
    "w50_mm": {"var": "y_MPA_w_Feed50", "unit": "mm", "desc": "50 欧微带宽 (RT5880 0.254mm)", "role": "locked", "controls": "馈线宽"},
    "w70_mm": {"var": "y_MPA_w_Feed70", "unit": "mm", "desc": "70.7 欧四分之一波宽", "role": "independent", "controls": "功分变换段"},
    "qw_len_mm": {"var": "x_MPA_l_QWave", "unit": "mm", "desc": "70.7 欧四分之一波长度", "role": "independent", "controls": "T 结阻抗匹配"},
}


def mmw_28g_patch_array_2x2_v4_layout(p: dict[str, float]) -> dict[str, Any]:
    pl = p["patch_len_mm"]
    pw = p["patch_width_mm"]
    ins = p["inset_depth_mm"]
    igap = p["inset_gap_mm"]
    dx = p["dx_mm"]
    dy = p["dy_mm"]
    w50 = p["w50_mm"]
    w70 = p["w70_mm"]
    qw = p["qw_len_mm"]

    half_dy = round(0.5 * dy, 6)
    x_w = 9.0
    x_e = round(x_w + dx, 6)
    x_w_left = round(x_w - 0.5 * pl, 6)
    x_e_left = round(x_e - 0.5 * pl, 6)

    x_s1 = 1.2
    y_split2 = 0.70
    s1_horiz = round(max(0.9, qw - y_split2 + 0.25), 6)
    x_s2 = round(x_s1 + s1_horiz, 6)
    x_e_turn = round(x_e_left - 1.2, 6)
    x_w_turn = round(x_w_left - 1.2, 6)
    y_detour = round(half_dy + 0.5 * dx, 6)

    rects: list[list[float]] = [
        [0.0, round(-0.5 * w50, 6), x_s1, w50],
    ]
    polys: list[Any] = [
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, y_split2), (x_s2, y_split2)], radius=0.55), w70),
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, -y_split2), (x_s2, -y_split2)], radius=0.55), w70),
    ]

    x_e_qw2 = round(x_s2 + qw, 6)
    for sign in (1.0, -1.0):
        ys = sign * y_split2
        yd = sign * y_detour
        yp = sign * half_dy
        rects.append([x_s2, round(ys - 0.5 * w70, 6), qw, w70])
        e_pts = [(x_e_qw2 - 0.1, ys), (x_e_turn, ys), (x_e_turn, yp), (round(x_e_left + ins + 0.15, 6), yp)]
        polys.append(trace_polygon(fillet_path(e_pts, radius=0.55), w50))

        y_w_qw2 = round(ys + sign * qw, 6)
        rects.append([round(x_s2 - 0.5 * w70, 6), min(ys, y_w_qw2), w70, qw])
        w_pts = [(x_s2, y_w_qw2 - sign * 0.1), (x_s2, yd), (x_w_turn, yd), (x_w_turn, yp), (round(x_w_left + ins + 0.15, 6), yp)]
        polys.append(trace_polygon(fillet_path(w_pts, radius=0.55), w50))

    slot_outer = round(0.5 * w50 + igap, 6)
    half_pw = round(0.5 * pw, 6)
    for x_left in (x_w_left, x_e_left):
        for yc in (half_dy, -half_dy):
            rects.append([x_left, round(yc + slot_outer, 6), ins, round(half_pw - slot_outer, 6)])
            rects.append([x_left, round(yc - half_pw, 6), ins, round(half_pw - slot_outer, 6)])
            rects.append([round(x_left + ins - 0.05, 6), round(yc - half_pw, 6), round(pl - ins + 0.05, 6), pw])

    board_x = round(x_e + 0.5 * pl + 3.0, 6)
    board_y = round(y_detour + 2.5, 6)
    return {
        "board_mm": [0.0, -board_y, board_x, board_y],
        "rects": rects,
        "polygons": polys,
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "radiating_input"},
        ],
    }


def evaluate_mmw_patch_array_v4(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = _db_arr(ts["S"][:, 0, 0])
    i_res = min(range(len(f)), key=lambda i: s11[i])
    f_res = float(f[i_res])
    i28 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 28.0))
    brg = float(ff_summary["broadside_realized_gain_dbi"])
    eff = float(ff_summary.get("radiation_efficiency") or 0.0)
    defs = [
        ("S11_28p0_db", s11[i28], float(f[i28]), -14.0, "dB", "lte"),
        ("resonance_offset_ghz", abs(f_res - 28.0), f_res, 0.35, "GHz", "lte"),
        ("broadside_realized_gain_dbi", brg, 28.0, 11.0, "dBi", "gte"),
        ("radiation_efficiency", eff, 28.0, 0.80, "ratio", "gte"),
    ]
    res = _score_rows(defs, (28.0, 28.0))
    res["extra"] = {"f_res_ghz": f_res, "s11_min_db": float(s11[i_res]), "far_field": ff_summary}
    return res


def run_batch2_dry_check() -> list[dict[str, Any]]:
    checks = [
        (
            "mmw_28g_siw_bpf_v4",
            mmw_28g_siw_bpf_v4_layout(
                {"a_siw_mm": 5.40, "cav1_len_mm": 4.25, "cav2_len_mm": 4.65, "iris_ext_y_mm": 1.65, "iris_int_y_mm": 1.20, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50}
            ),
        ),
        (
            "mmw_28g_siw_coupler_v4",
            mmw_28g_siw_coupler_v4_layout(
                {"a_wg_mm": 5.70, "w_coup_mm": 11.20, "l_ap_mm": 9.10, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "out_y_mm": 4.50}
            ),
        ),
        (
            "mmw_28g_patch_array_2x2_v4",
            mmw_28g_patch_array_2x2_v4_layout(
                {"patch_len_mm": 3.55, "patch_width_mm": 4.20, "inset_depth_mm": 1.10, "inset_gap_mm": 0.25, "dx_mm": 7.00, "dy_mm": 7.60, "w50_mm": 0.80, "w70_mm": 0.45, "qw_len_mm": 1.95}
            ),
        ),
    ]
    return [dry_check_layout(lay, expect_connected=True, case_id=cid) for cid, lay in checks]


def run_batch2() -> list[dict[str, Any]]:
    results = []
    sub = SUBSTRATE_PRESETS["RT5880_0254"]

    # 4. 28 GHz SIW BPF (Cohn direct-coupled Chebyshev N=3: diff = cav2 - cav1 = 0.40 mm)
    bpf_cands = [
        {"a_siw_mm": 5.40, "cav1_len_mm": 4.25, "cav2_len_mm": 4.65, "iris_ext_y_mm": 1.65, "iris_int_y_mm": 1.20, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
        {"a_siw_mm": 5.40, "cav1_len_mm": 4.20, "cav2_len_mm": 4.60, "iris_ext_y_mm": 1.70, "iris_int_y_mm": 1.25, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
        {"a_siw_mm": 5.40, "cav1_len_mm": 4.25, "cav2_len_mm": 4.65, "iris_ext_y_mm": 1.70, "iris_int_y_mm": 1.25, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
    ]
    results.append(
        _run_candidates_v4(
            "mmw_28g_siw_bpf_v4",
            "mmw_siw_bpf",
            "siw_inductive_post_3rd_order_28g_v4",
            "MMW_SIW_BPF_V4",
            mmw_28g_siw_bpf_v4_layout,
            MMW_BPF_VAR_META,
            (28.0, 23.0, 33.0, 251),
            bpf_cands,
            evaluate_mmw_bpf_v4,
            2,
            substrate=sub,
            grid_mm=0.05,
            airbox_margin_xy_mm=8.0,
            airbox_margin_z_mm=8.0,
        )
    )

    # 5. 28 GHz SIW Short-Slot 3dB Coupler (scale a_wg=5.70, w_coup=11.20, l_ap=9.10 to center 28.0 GHz)
    cpl_cands = [
        {"a_wg_mm": 5.70, "w_coup_mm": 11.20, "l_ap_mm": 9.10, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "out_y_mm": 4.50},
        {"a_wg_mm": 5.75, "w_coup_mm": 11.30, "l_ap_mm": 9.20, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "out_y_mm": 4.50},
    ]
    results.append(
        _run_candidates_v4(
            "mmw_28g_siw_coupler_v4",
            "mmw_siw_coupler",
            "siw_riblet_short_slot_coupler_28g_v4",
            "MMW_SIW_Coupler_V4",
            mmw_28g_siw_coupler_v4_layout,
            MMW_CPL_VAR_META,
            (28.0, 25.0, 31.0, 201),
            cpl_cands,
            evaluate_mmw_coupler_v4,
            4,
            substrate=sub,
            grid_mm=0.05,
            airbox_margin_xy_mm=8.0,
            airbox_margin_z_mm=8.0,
        )
    )

    # 6. 28 GHz 2x2 Corporate Patch Array (PASSED PVS=1.000 with patch_len=3.55, inset=1.10)
    pa_cands = [
        {"patch_len_mm": 3.55, "patch_width_mm": 4.20, "inset_depth_mm": 1.10, "inset_gap_mm": 0.25, "dx_mm": 7.00, "dy_mm": 7.60, "w50_mm": 0.80, "w70_mm": 0.45, "qw_len_mm": 1.95},
    ]
    results.append(
        _run_candidates_v4(
            "mmw_28g_patch_array_2x2_v4",
            "mmw_patch_array_2x2",
            "equal_path_corporate_2x2_patch_array_28g_v4",
            "MMW_Patch2x2_V4",
            mmw_28g_patch_array_2x2_v4_layout,
            MMW_PA_VAR_META,
            (28.0, 25.0, 31.0, 151),
            pa_cands,
            evaluate_mmw_patch_array_v4,
            1,
            substrate=sub,
            grid_mm=0.05,
            solve_farfield=True,
            airbox_margin_xy_mm=8.0,
            airbox_margin_z_mm=8.0,
        )
    )
    return results


if __name__ == "__main__":
    print(json.dumps(run_batch2_dry_check(), ensure_ascii=False, indent=2))
