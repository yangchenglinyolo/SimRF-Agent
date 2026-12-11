"""Pillar 1 (3 complex multi-port & array v4 devices):
1. wilkinson_1to4_wideband_v4: 2-section wideband (2.8-4.2 GHz) 1-to-4 Wilkinson with 6x 0805 resistors.
2. butler_matrix_4x4_v4: Planar 8-port 4x4 Butler Matrix (3.5 GHz, 4x BLC + 2x 0dB crossover + 45deg meanders).
3. patch_array_2x2_corp_v4: 3.5 GHz 2x2 inset-fed patch array with equal-path 1:4 corporate feed.
"""

from __future__ import annotations

import cmath
import json
import math
from typing import Any

from .common_v4 import _db_arr, _run_candidates_v4, _score_rows, dry_check_layout
from .parametric_hfss_v4 import SUBSTRATE_PRESETS, fillet_path, trace_polygon


# ---------------------------------------------------------------------------
# 1. wilkinson_1to4_wideband_v4 (5-port, 2.8-4.2 GHz Chebyshev 2-section 1:4)
# ---------------------------------------------------------------------------
WK4_WB_VAR_META = {
    "w50_mm": {"var": "y_WK4W_w_Feed", "unit": "mm", "desc": "50 欧公共与输出馈线宽度", "role": "locked", "controls": "P1..P5 与级间 50 欧连线"},
    "w_sec1_mm": {"var": "y_WK4W_w_Sec1", "unit": "mm", "desc": "第一级高阻分支臂线宽 (~80 ohm)", "role": "independent", "controls": "宽带功分第一级分支阻抗"},
    "w_sec2_mm": {"var": "y_WK4W_w_Sec2", "unit": "mm", "desc": "第二级低阻分支臂线宽 (~61 ohm)", "role": "independent", "controls": "宽带功分第二级分支阻抗"},
    "sec1_horiz_mm": {"var": "x_WK4W_l_Sec1", "unit": "mm", "desc": "第一级折返臂水平跨度", "role": "independent", "controls": "第一级电长度与 R1 X坐标"},
    "sec2_len_mm": {"var": "x_WK4W_l_Sec2", "unit": "mm", "desc": "第二级直段分支长度", "role": "independent", "controls": "第二级电长度与 R2 X坐标"},
    "arm_y_mm": {"var": "y_WK4W_l_ArmY", "unit": "mm", "desc": "第一级支臂外扩半高", "role": "independent", "controls": "第一级折返臂电长度"},
    "inter_stage_mm": {"var": "x_WK4W_l_Inter", "unit": "mm", "desc": "两级之间 50 欧互连跨度", "role": "locked", "controls": "第一/二两级间距"},
    "out_feed_mm": {"var": "x_WK4W_l_Out", "unit": "mm", "desc": "东侧输出 50 欧直线段长", "role": "locked", "controls": "P2..P5 输出引出长度"},
    "r1_ohm": {"var": "g_WK4W_R_Sec1", "unit": "ohm", "desc": "第一级 0805 隔离电阻阻值 (~100 ohm)", "role": "independent", "controls": "R1 隔离电阻"},
    "r2_ohm": {"var": "g_WK4W_R_Sec2", "unit": "ohm", "desc": "第二级 0805 隔离电阻阻值 (~200 ohm)", "role": "independent", "controls": "R2 隔离电阻"},
}


def wilkinson_1to4_wideband_v4_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w1 = p["w_sec1_mm"]
    w2 = p["w_sec2_mm"]
    arm_y = p["arm_y_mm"]
    pad_y = 1.3  # 1.6 mm landing pads centered at +/-1.3 -> exact 1.0 mm gap ([-0.5, +0.5])

    x_s1 = 5.0
    x_r1_1 = round(x_s1 + p["sec1_horiz_mm"], 6)
    x_r2_1 = round(x_r1_1 + p["sec2_len_mm"], 6)
    x_fan1 = round(x_r2_1 + 3.0, 6)
    x_s2 = round(x_fan1 + p["inter_stage_mm"], 6)
    x_r1_2 = round(x_s2 + p["sec1_horiz_mm"], 6)
    x_r2_2 = round(x_r1_2 + p["sec2_len_mm"], 6)
    x_fan2 = round(x_r2_2 + 3.0, 6)
    total_x = round(x_fan2 + p["out_feed_mm"], 6)

    polys: list[Any] = []
    rects: list[list[float]] = [
        [0.0, round(-0.5 * w50, 6), x_s1, w50],
    ]
    resistors: list[dict[str, Any]] = []

    def _add_two_sec_splitter(yc: float, x0: float, xr1: float, xr2: float, prefix: str) -> None:
        # Section 1 arms (U-bent from T-junction to R1 pads)
        polys.append(trace_polygon(fillet_path([(x0, yc), (x0, yc + arm_y), (xr1, yc + arm_y), (xr1, yc + pad_y)], radius=0.8), w1))
        polys.append(trace_polygon(fillet_path([(x0, yc), (x0, yc - arm_y), (xr1, yc - arm_y), (xr1, yc - pad_y)], radius=0.8), w1))
        # R1 pads
        rects.append([round(xr1 - 1.3, 6), round(yc + pad_y - 0.8, 6), 2.6, 1.6])
        rects.append([round(xr1 - 1.3, 6), round(yc - pad_y - 0.8, 6), 2.6, 1.6])
        # Section 2 straight arms (from R1 pads to R2 pads)
        sec2_len = round(xr2 - xr1, 6)
        rects.append([xr1, round(yc + pad_y - 0.5 * w2, 6), sec2_len, w2])
        rects.append([xr1, round(yc - pad_y - 0.5 * w2, 6), sec2_len, w2])
        # R2 pads
        rects.append([round(xr2 - 1.3, 6), round(yc + pad_y - 0.8, 6), 2.6, 1.6])
        rects.append([round(xr2 - 1.3, 6), round(yc - pad_y - 0.8, 6), 2.6, 1.6])

        resistors.append(
            {
                "name": f"{prefix}_R1_0805",
                "package": "0805",
                "param_key": "r1_ohm",
                "x0": round(xr1 - 0.6, 6),
                "y0": round(yc - 0.6, 6),
                "x1": round(xr1 + 0.6, 6),
                "y1": round(yc + 0.6, 6),
                "axis": "Y",
            }
        )
        resistors.append(
            {
                "name": f"{prefix}_R2_0805",
                "package": "0805",
                "param_key": "r2_ohm",
                "x0": round(xr2 - 0.6, 6),
                "y0": round(yc - 0.6, 6),
                "x1": round(xr2 + 0.6, 6),
                "y1": round(yc + 0.6, 6),
                "axis": "Y",
            }
        )

    # Stage 1 splitter at y=0
    _add_two_sec_splitter(0.0, x_s1, x_r1_1, x_r2_1, "S1")
    # Inter-stage 50-ohm fanout to y = +/-12.0 mm
    polys.append(trace_polygon(fillet_path([(x_r2_1, pad_y), (x_fan1, pad_y), (x_fan1, 12.0), (x_s2, 12.0)], radius=1.0), w50))
    polys.append(trace_polygon(fillet_path([(x_r2_1, -pad_y), (x_fan1, -pad_y), (x_fan1, -12.0), (x_s2, -12.0)], radius=1.0), w50))

    # Stage 2 splitters at y = +/-12.0 mm -> 4 outputs at +18, +6, -6, -18 mm (12.0 mm pitch)
    for yc, prefix, y_hi, y_lo in [(12.0, "S2U", 18.0, 6.0), (-12.0, "S2L", -6.0, -18.0)]:
        _add_two_sec_splitter(yc, x_s2, x_r1_2, x_r2_2, prefix)
        polys.append(trace_polygon(fillet_path([(x_r2_2, yc + pad_y), (x_fan2, yc + pad_y), (x_fan2, y_hi), (total_x, y_hi)], radius=1.0), w50))
        polys.append(trace_polygon(fillet_path([(x_r2_2, yc - pad_y), (x_fan2, yc - pad_y), (x_fan2, y_lo), (total_x, y_lo)], radius=1.0), w50))

    return {
        "board_mm": [0.0, -25.0, total_x, 25.0],
        "rects": rects,
        "polygons": polys,
        "vias": [],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": 18.0, "width": w50, "role": "output"},
            {"name": "P3", "axis": "X", "x": total_x, "y": 6.0, "width": w50, "role": "output"},
            {"name": "P4", "axis": "X", "x": total_x, "y": -6.0, "width": w50, "role": "output"},
            {"name": "P5", "axis": "X", "x": total_x, "y": -18.0, "width": w50, "role": "output"},
        ],
    }


def evaluate_wilkinson_1to4_wideband_v4(
    ts: dict[str, Any], band_ghz: tuple[float, float] = (2.8, 4.2)
) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, rl1s, isos, imbs, phs, eils, fl = [], [], [], [], [], [], []
    for i in sel:
        m = s[i]
        rl1 = -20.0 * math.log10(max(abs(m[0, 0]), 1e-15))
        rl = min(-20.0 * math.log10(max(abs(m[k, k]), 1e-15)) for k in range(5))
        iso = min(-20.0 * math.log10(max(abs(m[a, b]), 1e-15)) for a in range(1, 5) for b in range(a + 1, 5))
        mags = [20.0 * math.log10(max(abs(m[k, 0]), 1e-15)) for k in range(1, 5)]
        imb = max(mags) - min(mags)
        dph = max(
            abs(((math.degrees(cmath.phase(m[a, 0] / m[b, 0])) + 180.0) % 360.0) - 180.0)
            for a in range(1, 5)
            for b in range(a + 1, 5)
        )
        p_sum = sum(abs(m[k, 0]) ** 2 for k in range(1, 5))
        eil = -10.0 * math.log10(max(p_sum, 1e-15))
        rls.append(rl)
        rl1s.append(rl1)
        isos.append(iso)
        imbs.append(imb)
        phs.append(dph)
        eils.append(eil)
        fl.append(float(f[i]))
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    rl1_35 = -20.0 * math.log10(max(abs(s[i35, 0, 0]), 1e-15))
    defs = [
        ("wideband_min_rl1_db", min(rl1s), fl[rl1s.index(min(rl1s))], 14.0, "dB", "gte"),
        ("wideband_min_rl_all_db", min(rls), fl[rls.index(min(rls))], 13.5, "dB", "gte"),
        ("center_rl1_3p5_db", rl1_35, float(f[i35]), 18.0, "dB", "gte"),
        ("wideband_min_iso_db", min(isos), fl[isos.index(min(isos))], 14.0, "dB", "gte"),
        ("wideband_max_amp_imb_db", max(imbs), fl[imbs.index(max(imbs))], 0.35, "dB", "lte"),
        ("wideband_max_phase_err_deg", max(phs), fl[phs.index(max(phs))], 4.0, "deg", "lte"),
        ("wideband_max_excess_il_db", max(eils), fl[eils.index(max(eils))], 0.90, "dB", "lte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {"fbw_pct": round(100.0 * (hi - lo) / 3.5, 1), "resistor_count": 6}
    return res


# ---------------------------------------------------------------------------
# 2. butler_matrix_4x4_v4 (8-port planar 4x4 Butler Matrix @ 3.5 GHz)
# ---------------------------------------------------------------------------
BM4_VAR_META = {
    "w50_mm": {"var": "y_BM_w_Feed", "unit": "mm", "desc": "50 欧公共输入/输出线宽", "role": "locked", "controls": "P1..P8 端口与互连线宽"},
    "w_series_mm": {"var": "y_BM_w_Series", "unit": "mm", "desc": "电桥/交叉结 35.4 欧串联臂线宽", "role": "independent", "controls": "BLC 与交叉结串联臂"},
    "w_shunt_mm": {"var": "x_BM_w_Shunt", "unit": "mm", "desc": "电桥/交叉结 50 欧并联臂线宽", "role": "independent", "controls": "BLC 与交叉结外并联臂"},
    "w_xmid_mm": {"var": "x_BM_w_XMid", "unit": "mm", "desc": "0 dB 交叉结中心 25 欧合用并联臂宽", "role": "independent", "controls": "级联交叉结中心 2*Y50 臂"},
    "lx_mm": {"var": "x_BM_l_ArmX", "unit": "mm", "desc": "四分之一波串联臂水平节距", "role": "independent", "controls": "BLC 与交叉结 X 长度"},
    "ly_mm": {"var": "y_BM_l_ArmY", "unit": "mm", "desc": "四分之一波并联臂垂直高度 (轨道间距)", "role": "independent", "controls": "四条并行轨道间距与并联臂长"},
    "delay45_h_mm": {"var": "y_BM_l_Del45H", "unit": "mm", "desc": "中段外轨 -315° 相移折线外凸高度", "role": "independent", "controls": "-45° 相对交叉结附加延迟"},
    "delay0_h_mm": {"var": "y_BM_l_Del0H", "unit": "mm", "desc": "末段外轨 -270° 等相折线外凸高度", "role": "independent", "controls": "末级交叉结等相延迟补偿"},
    "feed_len_mm": {"var": "x_BM_l_Feed", "unit": "mm", "desc": "输入/输出 50 欧端口引线长", "role": "locked", "controls": "P1..P8 板边端口引出"},
}


def _add_blc_box(rects: list[list[float]], x0: float, y_bot: float, lx: float, ly: float, ws: float, wsh_l: float, wsh_r: float) -> None:
    rects.append([round(x0, 6), round(y_bot - 0.5 * ws, 6), round(lx, 6), ws])
    rects.append([round(x0, 6), round(y_bot + ly - 0.5 * ws, 6), round(lx, 6), ws])
    rects.append([round(x0 - 0.5 * wsh_l, 6), round(y_bot - 0.5 * ws, 6), wsh_l, round(ly + ws, 6)])
    rects.append([round(x0 + lx - 0.5 * wsh_r, 6), round(y_bot - 0.5 * ws, 6), wsh_r, round(ly + ws, 6)])


def butler_matrix_4x4_v4_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    ws = p["w_series_mm"]
    wsh = p["w_shunt_mm"]
    wxm = p["w_xmid_mm"]
    lx = p["lx_mm"]
    ly = p["ly_mm"]
    fl = p["feed_len_mm"]
    gap_x = 4.0

    # Four horizontal signal rails spaced uniformly by ly
    y0, y1, y2, y3 = (1.5 * ly, 0.5 * ly, -0.5 * ly, -1.5 * ly)

    x_b1 = fl
    x_x1 = round(x_b1 + lx + gap_x, 6)
    x_b2 = round(x_x1 + 2.0 * lx + gap_x, 6)
    x_x2 = round(x_b2 + lx + gap_x, 6)
    x_end_x2 = round(x_x2 + 2.0 * lx, 6)
    total_x = round(x_end_x2 + fl, 6)

    rects: list[list[float]] = []
    polys: list[Any] = []

    # Input feeds (P1..P4 on West) & Output feeds (P5..P8 on East)
    for yr in (y0, y1, y2, y3):
        rects.append([0.0, round(yr - 0.5 * w50, 6), fl, w50])
        rects.append([x_end_x2, round(yr - 0.5 * w50, 6), fl, w50])

    # Stage 1 (West): BLC_W_top (y1..y0), BLC_W_bot (y3..y2)
    _add_blc_box(rects, x_b1, y1, lx, ly, ws, wsh, wsh)
    _add_blc_box(rects, x_b1, y3, lx, ly, ws, wsh, wsh)

    # Inter-stage 50-ohm horizontal ties on inner rails (B1 -> X1 -> B2 -> X2)
    for xb_end in (round(x_b1 + lx, 6), round(x_x1 + 2.0 * lx, 6), round(x_b2 + lx, 6)):
        rects.append([xb_end, round(y1 - 0.5 * w50, 6), gap_x, w50])
        rects.append([xb_end, round(y2 - 0.5 * w50, 6), gap_x, w50])

    # Stage 2 (Mid): 0 dB double-BLC crossover on inner rails (y2..y1)
    _add_blc_box(rects, x_x1, y2, lx, ly, ws, wsh, wxm)
    _add_blc_box(rects, round(x_x1 + lx, 6), y2, lx, ly, ws, wxm, wsh)

    # Stage 3 (East): BLC_E_top (y1..y0), BLC_E_bot (y3..y2)
    _add_blc_box(rects, x_b2, y1, lx, ly, ws, wsh, wsh)
    _add_blc_box(rects, x_b2, y3, lx, ly, ws, wsh, wsh)

    # Stage 4 (Out): 0 dB double-BLC crossover on inner rails (y2..y1)
    _add_blc_box(rects, x_x2, y2, lx, ly, ws, wsh, wxm)
    _add_blc_box(rects, round(x_x2 + lx, 6), y2, lx, ly, ws, wxm, wsh)

    # Straight outer rails through BLC_W <-> BLC_E gaps where not meandering
    # Wait: outer rails connect continuously across (x_b1+lx -> x_b2) and (x_b2+lx -> x_end_x2) via meanders!
    def _outer_meander(x_start: float, x_stop: float, y_rail: float, sign: float, h_bump: float) -> Any:
        xm1 = round(x_start + gap_x + 4.0, 6)
        xm2 = round(x_stop - gap_x - 4.0, 6)
        pts = [
            (x_start, y_rail),
            (xm1, y_rail),
            (xm1, y_rail + sign * h_bump),
            (xm2, y_rail + sign * h_bump),
            (xm2, y_rail),
            (x_stop, y_rail),
        ]
        return trace_polygon(fillet_path(pts, radius=1.6), w50)

    polys.append(_outer_meander(round(x_b1 + lx, 6), x_b2, y0, +1.0, p["delay45_h_mm"]))
    polys.append(_outer_meander(round(x_b1 + lx, 6), x_b2, y3, -1.0, p["delay45_h_mm"]))
    polys.append(_outer_meander(round(x_b2 + lx, 6), x_end_x2, y0, +1.0, p["delay0_h_mm"]))
    polys.append(_outer_meander(round(x_b2 + lx, 6), x_end_x2, y3, -1.0, p["delay0_h_mm"]))

    max_bump = max(p["delay45_h_mm"], p["delay0_h_mm"])
    half_y = round(abs(y0) + max_bump + 6.0, 6)
    return {
        "board_mm": [0.0, -half_y, total_x, half_y],
        "rects": rects,
        "polygons": polys,
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": round(y0, 6), "width": w50, "role": "beam_m45"},
            {"name": "P2", "axis": "X", "x": 0.0, "y": round(y1, 6), "width": w50, "role": "beam_p135"},
            {"name": "P3", "axis": "X", "x": 0.0, "y": round(y2, 6), "width": w50, "role": "beam_m135"},
            {"name": "P4", "axis": "X", "x": 0.0, "y": round(y3, 6), "width": w50, "role": "beam_p45"},
            {"name": "P5", "axis": "X", "x": total_x, "y": round(y0, 6), "width": w50, "role": "ant_1"},
            {"name": "P6", "axis": "X", "x": total_x, "y": round(y1, 6), "width": w50, "role": "ant_2"},
            {"name": "P7", "axis": "X", "x": total_x, "y": round(y2, 6), "width": w50, "role": "ant_3"},
            {"name": "P8", "axis": "X", "x": total_x, "y": round(y3, 6), "width": w50, "role": "ant_4"},
        ],
    }


def evaluate_butler_matrix_v4(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.40, 3.60)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]

    def _wrap180(deg: float) -> float:
        return ((deg + 180.0) % 360.0) - 180.0

    expected_beams = {0: -45.0, 1: 135.0, 2: -135.0, 3: 45.0}
    m35 = s[i35]
    rl_in_35 = min(-20.0 * math.log10(max(abs(m35[k, k]), 1e-15)) for k in range(4))
    iso_in_35 = min(-20.0 * math.log10(max(abs(m35[a, b]), 1e-15)) for a in range(4) for b in range(a + 1, 4))

    max_imb_35 = 0.0
    max_phase_err_35 = 0.0
    beam_details = {}
    min_tot_pwr_35 = 1.0
    for inp in range(4):
        mags = [20.0 * math.log10(max(abs(m35[out_i, inp]), 1e-15)) for out_i in range(4, 8)]
        max_imb_35 = max(max_imb_35, max(mags) - min(mags))
        pwr = sum(abs(m35[out_i, inp]) ** 2 for out_i in range(4, 8))
        min_tot_pwr_35 = min(min_tot_pwr_35, pwr)
        angs = [math.degrees(cmath.phase(m35[out_i, inp])) for out_i in range(4, 8)]
        diffs = [_wrap180(angs[k + 1] - angs[k]) for k in range(3)]
        tgt = expected_beams[inp]
        errs = [abs(_wrap180(d - tgt)) for d in diffs]
        max_phase_err_35 = max(max_phase_err_35, max(errs))
        beam_details[f"P{inp+1}"] = {
            "out_mags_db": [round(v, 2) for v in mags],
            "step_dphi_deg": [round(v, 2) for v in diffs],
            "target_dphi_deg": tgt,
            "max_phase_err_deg": round(max(errs), 2),
        }

    rl_band = [
        min(-20.0 * math.log10(max(abs(s[i][k, k]), 1e-15)) for k in range(4))
        for i in sel
    ]
    defs = [
        ("center_min_rl_in_3p5_db", rl_in_35, float(f[i35]), 15.0, "dB", "gte"),
        ("band_min_rl_in_db", min(rl_band), float(f[sel[rl_band.index(min(rl_band))]]), 12.0, "dB", "gte"),
        ("center_min_iso_in_3p5_db", iso_in_35, float(f[i35]), 15.0, "dB", "gte"),
        ("center_max_amp_imb_3p5_db", max_imb_35, float(f[i35]), 1.60, "dB", "lte"),
        ("center_max_phase_err_3p5_deg", max_phase_err_35, float(f[i35]), 12.0, "deg", "lte"),
        ("center_min_thru_efficiency", min_tot_pwr_35, float(f[i35]), 0.65, "linear", "gte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {"beams_3p5_ghz": beam_details}
    return res


# ---------------------------------------------------------------------------
# 3. patch_array_2x2_corp_v4 (3.5 GHz 2x2 Corporate Array on RO4350B h=1.524mm)
# ---------------------------------------------------------------------------
PA2X2_VAR_META = {
    "patch_len_mm": {"var": "x_PA4_l_Patch", "unit": "mm", "desc": "贴片谐振边长 (X向)", "role": "independent", "controls": "3.5 GHz 主模谐振频率"},
    "patch_width_mm": {"var": "y_PA4_w_Patch", "unit": "mm", "desc": "贴片正交宽度 (Y向)", "role": "independent", "controls": "单元辐射电导"},
    "inset_depth_mm": {"var": "x_PA4_l_Inset", "unit": "mm", "desc": "贴片嵌入式凹槽深度", "role": "independent", "controls": "单单元 100->50 欧匹配"},
    "inset_gap_mm": {"var": "y_PA4_w_Gap", "unit": "mm", "desc": "嵌入式槽缝宽度", "role": "locked", "controls": "馈线凹槽净距"},
    "dx_mm": {"var": "x_PA4_l_SpacingX", "unit": "mm", "desc": "阵列 X 向单元间距", "role": "locked", "controls": "东西两列贴片间距"},
    "dy_mm": {"var": "y_PA4_l_SpacingY", "unit": "mm", "desc": "阵列 Y 向单元间距", "role": "locked", "controls": "上下两行贴片间距"},
    "w50_mm": {"var": "y_PA4_w_Feed50", "unit": "mm", "desc": "50 欧微带线宽 (h=1.524mm)", "role": "locked", "controls": "P1 与末端等长线宽"},
    "w70_mm": {"var": "y_PA4_w_Feed70", "unit": "mm", "desc": "70.7 欧四分之一波变换器宽", "role": "independent", "controls": "一级与二级功分变换段"},
    "qw_len_mm": {"var": "x_PA4_l_QWave", "unit": "mm", "desc": "70.7 欧四分之一波变换长度", "role": "independent", "controls": "T 结阻抗匹配"},
}


def patch_array_2x2_corp_v4_layout(p: dict[str, float]) -> dict[str, Any]:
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
    x_w = 50.0  # West column patch center X
    x_e = round(x_w + dx, 6)  # East column patch center X
    x_w_left = round(x_w - 0.5 * pl, 6)
    x_e_left = round(x_e - 0.5 * pl, 6)

    # Equal-orientation (-X fed) 2x2 patches, symmetric top/bottom, exact 50->70.7->50->70.7->50 match!
    x_s1 = 6.0
    x_qw1_end = round(x_s1 + qw, 6)
    y_split2 = 6.0
    x_s2 = x_qw1_end
    x_e_turn = round(x_e_left - 6.0, 6)
    x_w_turn = round(x_w_left - 6.0, 6)
    # Match West branch 50-ohm length == East branch 50-ohm length after equal qw (w70) transformers:
    y_detour = round(half_dy + 0.5 * dx, 6)

    rects: list[list[float]] = [
        [0.0, round(-0.5 * w50, 6), x_s1, w50],
    ]
    # Stage 1 split: 70.7-ohm QW transformers from (x_s1, 0) to (x_s2, +/-y_split2)
    # Make exact path length of each Stage-1 arm equal to qw (~13.0 mm) via fillet_path
    s1_horiz = round(max(4.0, qw - y_split2 + 0.9), 6)
    x_s2 = round(x_s1 + s1_horiz, 6)
    polys: list[Any] = [
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, y_split2), (x_s2, y_split2)], radius=1.2), w70),
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, -y_split2), (x_s2, -y_split2)], radius=1.2), w70),
    ]

    # Top and bottom sub-trees:
    # Stage 2 split at (x_s2, +/-y_split2): each branch starts with a qw (13.0 mm) 70.7-ohm section,
    # then continues with equal-length 50-ohm feedline into the 50-ohm inset-fed patch.
    x_e_qw2 = round(x_s2 + qw, 6)
    for sign in (1.0, -1.0):
        ys = sign * y_split2
        yd = sign * y_detour
        yp = sign * half_dy
        # Stage 2 East QW (horizontal along ys, length qw) + 50-ohm continuation
        rects.append([x_s2, round(ys - 0.5 * w70, 6), qw, w70])
        e_pts = [(x_e_qw2 - 0.2, ys), (x_e_turn, ys), (x_e_turn, yp), (round(x_e_left + ins + 0.5, 6), yp)]
        polys.append(trace_polygon(fillet_path(e_pts, radius=2.2), w50))

        # Stage 2 West QW (vertical upward/downward along x_s2, length qw) + 50-ohm continuation
        y_w_qw2 = round(ys + sign * qw, 6)
        y_lo = min(ys, y_w_qw2)
        rects.append([round(x_s2 - 0.5 * w70, 6), y_lo, w70, qw])
        w_pts = [(x_s2, y_w_qw2 - sign * 0.2), (x_s2, yd), (x_w_turn, yd), (x_w_turn, yp), (round(x_w_left + ins + 0.5, 6), yp)]
        polys.append(trace_polygon(fillet_path(w_pts, radius=2.2), w50))

    # Add 4 inset-fed patches
    slot_outer = round(0.5 * w50 + igap, 6)
    half_pw = round(0.5 * pw, 6)
    for x_left in (x_w_left, x_e_left):
        for yc in (half_dy, -half_dy):
            rects.append([x_left, round(yc + slot_outer, 6), ins, round(half_pw - slot_outer, 6)])
            rects.append([x_left, round(yc - half_pw, 6), ins, round(half_pw - slot_outer, 6)])
            rects.append([round(x_left + ins - 0.1, 6), round(yc - half_pw, 6), round(pl - ins + 0.1, 6), pw])

    board_x = round(x_e + 0.5 * pl + 16.0, 6)
    board_y = round(y_detour + 14.0, 6)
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


def evaluate_patch_array_2x2_v4(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = _db_arr(ts["S"][:, 0, 0])
    i_res = min(range(len(f)), key=lambda i: s11[i])
    f_res = float(f[i_res])
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    brg = float(ff_summary["broadside_realized_gain_dbi"])
    eff = float(ff_summary.get("radiation_efficiency") or 0.0)
    sll = ff_summary.get("side_lobe_level_db")
    sll_val = float(sll) if sll is not None else 0.0
    defs = [
        ("S11_3p5_db", s11[i35], float(f[i35]), -15.0, "dB", "lte"),
        ("resonance_offset_ghz", abs(f_res - 3.5), f_res, 0.05, "GHz", "lte"),
        ("broadside_realized_gain_dbi", brg, 3.5, 10.5, "dBi", "gte"),
        ("radiation_efficiency", eff, 3.5, 0.75, "ratio", "gte"),
        ("side_lobe_level_db", sll_val, 3.5, -9.5, "dB", "lte"),
    ]
    res = _score_rows(defs, (3.5, 3.5))
    res["extra"] = {"f_res_ghz": f_res, "s11_min_db": float(s11[i_res]), "far_field": ff_summary}
    return res


def run_batch1_dry_check() -> list[dict[str, Any]]:
    checks = [
        (
            "wilkinson_1to4_wideband_v4",
            wilkinson_1to4_wideband_v4_layout(
                {"w50_mm": 1.6, "w_sec1_mm": 0.6, "w_sec2_mm": 1.2, "sec1_horiz_mm": 6.1, "sec2_len_mm": 9.4, "arm_y_mm": 3.0, "inter_stage_mm": 5.0, "out_feed_mm": 5.0, "r1_ohm": 100.0, "r2_ohm": 200.0}
            ),
        ),
        (
            "butler_matrix_4x4_v4",
            butler_matrix_4x4_v4_layout(
                {"w50_mm": 1.6, "w_series_mm": 2.7, "w_shunt_mm": 1.6, "w_xmid_mm": 4.4, "lx_mm": 13.7, "ly_mm": 13.7, "delay45_h_mm": 10.0, "delay0_h_mm": 6.9, "feed_len_mm": 5.0}
            ),
        ),
        (
            "patch_array_2x2_corp_v4",
            patch_array_2x2_corp_v4_layout(
                {"patch_len_mm": 21.9, "patch_width_mm": 28.0, "inset_depth_mm": 8.0, "inset_gap_mm": 1.0, "dx_mm": 52.0, "dy_mm": 52.0, "w50_mm": 3.3, "w70_mm": 1.8, "qw_len_mm": 13.0}
            ),
        ),
    ]
    return [dry_check_layout(lay, expect_connected=True, case_id=cid) for cid, lay in checks]


def run_batch1() -> list[dict[str, Any]]:
    results = []

    # 1. Wideband 2-section 1-to-4 Wilkinson (2.8-4.2 GHz) — centered dead-on 3.50 GHz
    wk_cands = [
        {"w50_mm": 1.6, "w_sec1_mm": 0.6, "w_sec2_mm": 1.2, "sec1_horiz_mm": 6.1, "sec2_len_mm": 9.4, "arm_y_mm": 3.0, "inter_stage_mm": 5.0, "out_feed_mm": 5.0, "r1_ohm": 100.0, "r2_ohm": 200.0},
        {"w50_mm": 1.6, "w_sec1_mm": 0.6, "w_sec2_mm": 1.2, "sec1_horiz_mm": 6.2, "sec2_len_mm": 9.6, "arm_y_mm": 3.0, "inter_stage_mm": 5.0, "out_feed_mm": 5.0, "r1_ohm": 100.0, "r2_ohm": 200.0},
    ]
    results.append(
        _run_candidates_v4(
            "wilkinson_1to4_wideband_v4",
            "wilkinson_1to4_wideband",
            "chebyshev_2sec_1to4_wilkinson_2p8_4p2_v4",
            "WK4_Wideband_V4",
            wilkinson_1to4_wideband_v4_layout,
            WK4_WB_VAR_META,
            (3.5, 2.2, 4.8, 261),
            wk_cands,
            evaluate_wilkinson_1to4_wideband_v4,
            5,
            substrate=SUBSTRATE_PRESETS["RO4350B_0762"],
            grid_mm=0.1,
        )
    )

    # 2. 4x4 Planar Butler Matrix (8-port, 3.5 GHz) — centered at 3.50 GHz with exact meander delays
    bm_cands = [
        {"w50_mm": 1.6, "w_series_mm": 2.7, "w_shunt_mm": 1.6, "w_xmid_mm": 4.4, "lx_mm": 13.7, "ly_mm": 13.7, "delay45_h_mm": 10.0, "delay0_h_mm": 6.9, "feed_len_mm": 5.0},
    ]
    results.append(
        _run_candidates_v4(
            "butler_matrix_4x4_v4",
            "butler_matrix_4x4",
            "planar_4x4_butler_matrix_0db_xover_3p5_v4",
            "Butler4x4_V4",
            butler_matrix_4x4_v4_layout,
            BM4_VAR_META,
            (3.5, 2.8, 4.2, 201),
            bm_cands,
            evaluate_butler_matrix_v4,
            8,
            substrate=SUBSTRATE_PRESETS["RO4350B_0762"],
            grid_mm=0.1,
            max_passes=20,
        )
    )

    # 3. 3.5 GHz 2x2 Corporate Patch Array on RO4350B h=1.524 mm
    pa_cands = [
        {"patch_len_mm": 21.9, "patch_width_mm": 28.0, "inset_depth_mm": 8.0, "inset_gap_mm": 1.0, "dx_mm": 52.0, "dy_mm": 52.0, "w50_mm": 3.3, "w70_mm": 1.8, "qw_len_mm": 13.0},
        {"patch_len_mm": 22.0, "patch_width_mm": 28.0, "inset_depth_mm": 7.8, "inset_gap_mm": 1.0, "dx_mm": 52.0, "dy_mm": 52.0, "w50_mm": 3.3, "w70_mm": 1.8, "qw_len_mm": 13.0},
    ]
    results.append(
        _run_candidates_v4(
            "patch_array_2x2_corp_v4",
            "patch_array_2x2",
            "equal_path_corporate_2x2_patch_array_3p5_v4",
            "PatchArray2x2_V4",
            patch_array_2x2_corp_v4_layout,
            PA2X2_VAR_META,
            (3.5, 3.0, 4.0, 151),
            pa_cands,
            evaluate_patch_array_2x2_v4,
            1,
            substrate=SUBSTRATE_PRESETS["RO4350B_1524"],
            grid_mm=0.1,
            solve_farfield=True,
            airbox_margin_xy_mm=35.0,
            airbox_margin_z_mm=35.0,
        )
    )
    return results


if __name__ == "__main__":
    print(json.dumps(run_batch1_dry_check(), ensure_ascii=False, indent=2))
