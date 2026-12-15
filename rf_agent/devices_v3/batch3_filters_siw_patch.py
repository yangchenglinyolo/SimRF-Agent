"""Batch 3 (5 parametric v3 devices): Coupled BPF, Hairpin BPF, 2.4/3.5 Diplexer, MS-SIW Transition, Patch Antenna."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone

from .batch1_core import _db_arr, _run_candidates, _score_rows, _update_metrics
from .parametric_hfss import ARCHIVE_V3, build_and_solve_parametric


# ---------------------------------------------------------------------------
# 9. coupled_bpf_v3 (2.4 GHz symmetric 3-section parallel-coupled BPF)
# ---------------------------------------------------------------------------
CBPF_VAR_META = {
    "coupled_len_mm": {"var": "x_CBPF_l_Coupled", "unit": "mm", "desc": "四分之一波平行耦合节长度", "role": "independent", "controls": "中心频率与级联总长"},
    "gap_outer_mm": {"var": "y_CBPF_w_GapOut", "unit": "mm", "desc": "外侧输入/输出耦合缝隙", "role": "independent", "controls": "外部品质因数 Qe"},
    "gap_inner_mm": {"var": "y_CBPF_w_GapIn", "unit": "mm", "desc": "内部谐振器间耦合缝隙", "role": "independent", "controls": "通带带宽与匹配"},
    "res_width_mm": {"var": "y_CBPF_w_Res", "unit": "mm", "desc": "中间半波长谐振器线宽", "role": "independent", "controls": "谐振线特性阻抗"},
    "x_clear_mm": {"var": "x_CBPF_l_XClear", "unit": "mm", "desc": "错开耦合谐振器级间 X 净距", "role": "locked", "controls": "开路端对地隔离间隙"},
    "feed_ext_mm": {"var": "x_CBPF_l_FeedExt", "unit": "mm", "desc": "端头 50 欧引出馈线长度", "role": "locked", "controls": "P1/P2 板边端口引出"},
    "w50_mm": {"var": "y_CBPF_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1/P2 端口宽度"},
}


def coupled_bpf_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    wres = p["res_width_mm"]
    lc = p["coupled_len_mm"]
    xc = p["x_clear_mm"]
    fe = p["feed_ext_mm"]

    len_f1 = round(fe + lc, 6)
    len_r = round(2.0 * lc + xc, 6)
    x_r1 = fe
    x_r2 = round(fe + lc + xc, 6)
    x_f2 = round(fe + 2.0 * lc + 2.0 * xc, 6)
    total_x = round(x_r2 + len_r + fe, 6)

    y0 = round(-0.5 * w50, 6)
    y1 = round(y0 + w50 + p["gap_outer_mm"], 6)
    y2 = round(y1 + wres + p["gap_inner_mm"], 6)
    y3 = round(y2 + wres + p["gap_outer_mm"], 6)
    p2_y = round(y3 + 0.5 * w50, 6)

    rects = [
        [0.0, y0, len_f1, w50],
        [x_r1, y1, len_r, wres],
        [x_r2, y2, len_r, wres],
        [x_f2, y3, round(total_x - x_f2, 6), w50],
    ]
    return {
        "board_mm": [0.0, -6.0, total_x, round(y3 + w50 + 6.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": p2_y, "width": w50, "role": "output"},
        ],
    }


def _passband_split_dip_db(
    f: Any,
    s_db: list[float],
    lo_ghz: float,
    hi_ghz: float,
    peak_floor_db: float = -6.0,
) -> tuple[float, float]:
    """Detect overcoupled double-hump splitting and return the in-band dip depth (dB)."""
    idxs = [i for i, fv in enumerate(f) if lo_ghz - 1e-7 <= float(fv) <= hi_ghz + 1e-7]
    if len(idxs) < 3:
        return 0.0, 0.5 * (lo_ghz + hi_ghz)
    peaks = [
        i for i in idxs[1:-1]
        if s_db[i] >= s_db[i - 1] and s_db[i] >= s_db[i + 1] and s_db[i] >= peak_floor_db
    ]
    if len(peaks) >= 2:
        p_lo, p_hi = peaks[0], peaks[-1]
        valley_i = min(range(p_lo, p_hi + 1), key=lambda i: s_db[i])
        dip = max(0.0, max(s_db[p_lo], s_db[p_hi]) - s_db[valley_i])
        return float(dip), float(f[valley_i])
    i_best = max(idxs, key=lambda i: s_db[i])
    return 0.0, float(f[i_best])


def evaluate_cbpf_v3(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s21 = _db_arr(s[:, 1, 0])
    s11 = _db_arr(s[:, 0, 0])
    i12 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 1.2))
    i24 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.4))
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    win = [i for i, fv in enumerate(f) if 1.6 <= float(fv) <= 3.2]
    ipk = max(win, key=lambda i: s21[i])
    dip_db, dip_f = _passband_split_dip_db(f, s21, 1.6, 3.2)
    defs = [
        ("S21_2p4_db", s21[i24], float(f[i24]), -2.0, "dB", "gte"),
        ("S11_2p4_db", s11[i24], float(f[i24]), -16.0, "dB", "lte"),
        ("peak_offset_ghz", abs(float(f[ipk]) - 2.4), float(f[ipk]), 0.04, "GHz", "lte"),
        ("passband_dip_db", dip_db, dip_f, 0.50, "dB", "lte"),
        ("S21_1p2_db", s21[i12], float(f[i12]), -38.0, "dB", "lte"),
        ("S21_3p5_db", s21[i35], float(f[i35]), -32.0, "dB", "lte"),
    ]
    res = _score_rows(defs, (1.2, 4.8))
    res["extra"] = {"peak_ghz": float(f[ipk]), "peak_s21_db": float(s21[ipk]), "passband_dip_db": dip_db}
    return res


# ---------------------------------------------------------------------------
# 10. hairpin_bpf_v3 (2.4 GHz 3-resonator alternating U + inverted-U + U hairpin)
# ---------------------------------------------------------------------------
HP_VAR_META = {
    "leg_len_mm": {"var": "y_HP_l_Leg", "unit": "mm", "desc": "发夹谐振器单臂高度", "role": "independent", "controls": "谐振中心频率"},
    "base_width_mm": {"var": "x_HP_w_Base", "unit": "mm", "desc": "单只发夹横向总宽", "role": "independent", "controls": "谐振器总长与级间耦合"},
    "res_width_mm": {"var": "x_HP_w_Res", "unit": "mm", "desc": "发夹微带臂线宽", "role": "independent", "controls": "谐振臂特性阻抗"},
    "coupling_gap_mm": {"var": "x_HP_w_Gap", "unit": "mm", "desc": "相邻 U/倒U 谐振器耦合间隙", "role": "independent", "controls": "通带耦合系数与带宽"},
    "tap_offset_mm": {"var": "y_HP_l_Tap", "unit": "mm", "desc": "馈线抽头至底部短路端距离", "role": "independent", "controls": "Qe 与 4.8GHz 传输零点"},
    "feed_len_mm": {"var": "x_HP_l_Feed", "unit": "mm", "desc": "输入输出 50 欧馈线长度", "role": "locked", "controls": "P1/P2 板边引入"},
    "w50_mm": {"var": "y_HP_w_Feed", "unit": "mm", "desc": "50 欧抽头馈线宽度", "role": "locked", "controls": "P1/P2 端口宽度"},
}


def hairpin_bpf_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    leg = p["leg_len_mm"]
    bw = p["base_width_mm"]
    rw = p["res_width_mm"]
    gap = p["coupling_gap_mm"]
    tap = p["tap_offset_mm"]
    fl = p["feed_len_mm"]

    x_r1 = fl
    x_r2 = round(x_r1 + bw + gap, 6)
    x_r3 = round(x_r2 + bw + gap, 6)
    total_x = round(x_r3 + bw + fl, 6)

    rects = [
        [0.0, round(tap - 0.5 * w50, 6), round(x_r1 + 0.3, 6), w50],
        # Resonator 1 (upright U)
        [x_r1, 0.0, bw, rw],
        [x_r1, 0.0, rw, leg],
        [round(x_r1 + bw - rw, 6), 0.0, rw, leg],
        # Resonator 2 (inverted U)
        [x_r2, round(leg - rw, 6), bw, rw],
        [x_r2, 0.0, rw, leg],
        [round(x_r2 + bw - rw, 6), 0.0, rw, leg],
        # Resonator 3 (upright U)
        [x_r3, 0.0, bw, rw],
        [x_r3, 0.0, rw, leg],
        [round(x_r3 + bw - rw, 6), 0.0, rw, leg],
        # Output feed 2
        [round(x_r3 + bw - 0.3, 6), round(tap - 0.5 * w50, 6), round(fl + 0.3, 6), w50],
    ]
    return {
        "board_mm": [0.0, -6.0, total_x, round(leg + 6.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": tap, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": tap, "width": w50, "role": "output"},
        ],
    }


def evaluate_hairpin_v3(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s21 = _db_arr(s[:, 1, 0])
    s11 = _db_arr(s[:, 0, 0])
    i12 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 1.2))
    i24 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.4))
    i48 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 4.8))
    ipk = max(range(len(f)), key=lambda i: s21[i])
    defs = [
        ("S21_2p4_db", s21[i24], float(f[i24]), -1.0, "dB", "gte"),
        ("S11_2p4_db", s11[i24], float(f[i24]), -22.0, "dB", "lte"),
        ("peak_offset_ghz", abs(float(f[ipk]) - 2.4), float(f[ipk]), 0.04, "GHz", "lte"),
        ("S21_1p2_db", s21[i12], float(f[i12]), -30.0, "dB", "lte"),
        ("S21_4p8_db", s21[i48], float(f[i48]), -45.0, "dB", "lte"),
    ]
    res = _score_rows(defs, (1.2, 4.8))
    res["extra"] = {"peak_ghz": float(f[ipk]), "peak_s21_db": float(s21[ipk])}
    return res


# ---------------------------------------------------------------------------
# 11. diplexer_2p4_3p5_v3 (2.4 GHz P2 + 3.5 GHz P3 dual-BPF diplexer)
# ---------------------------------------------------------------------------
DPX_VAR_META = {
    "phase_2p4_mm": {"var": "x_DPX_l_Phase24", "unit": "mm", "desc": "2.4 GHz 支路相位匹配线长", "role": "independent", "controls": "3.5 GHz 时 2.4 通道呈开路"},
    "phase_3p5_mm": {"var": "x_DPX_l_Phase35", "unit": "mm", "desc": "3.5 GHz 支路相位匹配线长", "role": "independent", "controls": "2.4 GHz 时 3.5 通道呈开路"},
    "bpf24_coup_len_mm": {"var": "x_DPX_l_Coup24", "unit": "mm", "desc": "2.4 GHz 滤波器耦合长度", "role": "independent", "controls": "2.4 GHz 通带居中"},
    "bpf35_coup_len_mm": {"var": "x_DPX_l_Coup35", "unit": "mm", "desc": "3.5 GHz 滤波器耦合长度", "role": "independent", "controls": "3.5 GHz 通带居中"},
    "gap_outer_mm": {"var": "y_DPX_w_GapOut", "unit": "mm", "desc": "外侧耦合间隙", "role": "independent", "controls": "两通道外部耦合"},
    "gap_inner_mm": {"var": "y_DPX_w_GapIn", "unit": "mm", "desc": "内部耦合间隙", "role": "independent", "controls": "两通道带宽"},
    "w_res_mm": {"var": "y_DPX_w_Res", "unit": "mm", "desc": "谐振器线宽", "role": "locked", "controls": "两通道谐振微带宽"},
    "w50_mm": {"var": "y_DPX_w_Feed", "unit": "mm", "desc": "50 欧公共与输出馈线宽", "role": "locked", "controls": "T 结与 P1/P2/P3 宽度"},
}


def diplexer_2p4_3p5_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    wres = p["w_res_mm"]
    go = p["gap_outer_mm"]
    gi = p["gap_inner_mm"]
    x_tee = 5.0
    branch_y = 4.0
    xc = 0.4

    # Upper branch: 2.4 GHz BPF
    yu0 = round(branch_y - 0.5 * w50, 6)
    yu1 = round(yu0 + w50 + go, 6)
    yu2 = round(yu1 + wres + gi, 6)
    yu3 = round(yu2 + wres + go, 6)
    p2_y = round(yu3 + 0.5 * w50, 6)

    len24_f1 = round(p["phase_2p4_mm"] + p["bpf24_coup_len_mm"], 6)
    len24_r = round(2.0 * p["bpf24_coup_len_mm"] + xc, 6)
    x24_r1 = round(x_tee + p["phase_2p4_mm"], 6)
    x24_r2 = round(x_tee + len24_f1 + xc, 6)
    x24_f2 = round(x24_r1 + len24_r + xc, 6)
    x24_end = round(x24_r2 + len24_r + 4.0, 6)

    # Lower branch: 3.5 GHz BPF
    yb0 = round(-branch_y - 0.5 * w50, 6)
    yb1 = round(yb0 - go - wres, 6)
    yb2 = round(yb1 - gi - wres, 6)
    yb3 = round(yb2 - go - w50, 6)
    p3_y = round(yb3 + 0.5 * w50, 6)

    len35_f1 = round(p["phase_3p5_mm"] + p["bpf35_coup_len_mm"], 6)
    len35_r = round(2.0 * p["bpf35_coup_len_mm"] + xc, 6)
    x35_r1 = round(x_tee + p["phase_3p5_mm"], 6)
    x35_r2 = round(x_tee + len35_f1 + xc, 6)
    x35_f2 = round(x35_r1 + len35_r + xc, 6)
    x35_end = round(x35_r2 + len35_r + 4.0, 6)

    total_x = round(max(x24_end, x35_end), 6)
    rects = [
        [0.0, round(-0.5 * w50, 6), x_tee, w50],
        [round(x_tee - 0.5 * w50, 6), round(-branch_y - 0.5 * w50, 6), w50, round(2.0 * branch_y + w50, 6)],
        [x_tee, yu0, len24_f1, w50],
        [x24_r1, yu1, len24_r, wres],
        [x24_r2, yu2, len24_r, wres],
        [x24_f2, yu3, round(total_x - x24_f2, 6), w50],
        [x_tee, yb0, len35_f1, w50],
        [x35_r1, yb1, len35_r, wres],
        [x35_r2, yb2, len35_r, wres],
        [x35_f2, yb3, round(total_x - x35_f2, 6), w50],
    ]
    return {
        "board_mm": [0.0, round(p3_y - 6.0, 6), total_x, round(p2_y + 6.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "common_input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": p2_y, "width": w50, "role": "ch_2p4"},
            {"name": "P3", "axis": "X", "x": total_x, "y": p3_y, "width": w50, "role": "ch_3p5"},
        ],
    }


def evaluate_diplexer_v3(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]

    def _idx(target: float) -> int:
        return min(range(len(f)), key=lambda i: abs(float(f[i]) - target))

    def _db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    i24, i35 = _idx(2.4), _idx(3.5)
    m24, m35 = s[i24], s[i35]
    s21_db = _db_arr(s[:, 1, 0])
    s31_db = _db_arr(s[:, 2, 0])
    ch24_dip, ch24_f = _passband_split_dip_db(f, s21_db, 1.6, 2.9)
    ch35_dip, ch35_f = _passband_split_dip_db(f, s31_db, 2.8, 4.1)
    defs = [
        ("S21_2p4_db", _db(m24[1, 0]), float(f[i24]), -2.2, "dB", "gte"),
        ("S11_2p4_db", _db(m24[0, 0]), float(f[i24]), -12.0, "dB", "lte"),
        ("S31_2p4_db", _db(m24[2, 0]), float(f[i24]), -38.0, "dB", "lte"),
        ("ch24_passband_dip_db", ch24_dip, ch24_f, 0.60, "dB", "lte"),
        ("S31_3p5_db", _db(m35[2, 0]), float(f[i35]), -2.2, "dB", "gte"),
        ("S11_3p5_db", _db(m35[0, 0]), float(f[i35]), -12.0, "dB", "lte"),
        ("S21_3p5_db", _db(m35[1, 0]), float(f[i35]), -32.0, "dB", "lte"),
        ("ch35_passband_dip_db", ch35_dip, ch35_f, 0.60, "dB", "lte"),
        ("iso_S32_worst_db", max(_db(m24[2, 1]), _db(m35[2, 1])), float(f[i24]), -32.0, "dB", "lte"),
    ]
    res = _score_rows(defs, (2.4, 3.5))
    res["extra"] = {"ch24_passband_dip_db": ch24_dip, "ch35_passband_dip_db": ch35_dip}
    return res


# ---------------------------------------------------------------------------
# 12. ms_to_siw_v3 (5.8 GHz back-to-back SIW with 34 parametric Phi 0.6mm vias)
# ---------------------------------------------------------------------------
SIW_VAR_META = {
    "via_half_y_mm": {"var": "y_SIW_l_ViaHalf", "unit": "mm", "desc": "过孔墙中心半宽 (决定截止频率)", "role": "independent", "controls": "上下排 17 颗过孔 Y 坐标"},
    "via_pitch_mm": {"var": "x_SIW_l_ViaPitch", "unit": "mm", "desc": "过孔纵向节距", "role": "independent", "controls": "SIW 长度与 34 颗过孔 X"},
    "taper_len_mm": {"var": "x_SIW_l_Taper", "unit": "mm", "desc": "微带-波导渐变过渡段长度", "role": "independent", "controls": "5.5-6.1 GHz 回损"},
    "taper_w_mm": {"var": "y_SIW_w_Taper", "unit": "mm", "desc": "渐变过渡末端宽度", "role": "independent", "controls": "渐变阻抗匹配"},
    "feed_len_mm": {"var": "x_SIW_l_Feed", "unit": "mm", "desc": "50 欧微带馈线长度", "role": "locked", "controls": "P1/P2 引入长度"},
    "w50_mm": {"var": "y_SIW_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1/P2 端口宽度"},
}


def ms_to_siw_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    vh = p["via_half_y_mm"]
    vp = p["via_pitch_mm"]
    tl = p["taper_len_mm"]
    tw = p["taper_w_mm"]
    fl = p["feed_len_mm"]

    n_per_row = 17
    siw_len = round((n_per_row - 1) * vp + 1.2, 6)
    plate_hy = round(vh + 0.8, 6)
    x_t1 = fl
    x_s0 = round(x_t1 + tl, 6)
    x_s1 = round(x_s0 + siw_len, 6)
    x_t2 = round(x_s1 + tl, 6)
    total_x = round(x_t2 + fl, 6)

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
    for k in range(n_per_row):
        vx = round(x_s0 + 0.6 + k * vp, 6)
        vias.append({"name": f"Via_T_{k:02d}", "x": vx, "y": vh, "radius": 0.3})
        vias.append({"name": f"Via_B_{k:02d}", "x": vx, "y": -vh, "radius": 0.3})

    return {
        "board_mm": [0.0, round(-(plate_hy + 4.0), 6), total_x, round(plate_hy + 4.0, 6)],
        "rects": rects,
        "polygons": polygons,
        "vias": vias,
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


def evaluate_siw_v3(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    sel = [i for i, fv in enumerate(f) if 5.5 - 1e-7 <= float(fv) <= 6.1 + 1e-7]
    s11_l = [20.0 * math.log10(max(abs(s[i, 0, 0]), 1e-15)) for i in sel]
    s21_l = [20.0 * math.log10(max(abs(s[i, 1, 0]), 1e-15)) for i in sel]
    fl = [float(f[i]) for i in sel]
    i30 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.0))
    defs = [
        ("S11_5p5_6p1_worst_db", max(s11_l), fl[s11_l.index(max(s11_l))], -19.0, "dB", "lte"),
        ("S21_5p5_6p1_worst_db", min(s21_l), fl[s21_l.index(min(s21_l))], -0.50, "dB", "gte"),
        ("S21_3p0_cutoff_db", 20.0 * math.log10(max(abs(s[i30, 1, 0]), 1e-15)), float(f[i30]), -20.5, "dB", "lte"),
    ]
    return _score_rows(defs, (5.5, 6.1))


# ---------------------------------------------------------------------------
# 13. patch_antenna_v3 (3.5 GHz inset-fed patch with InfiniteSphere1 far-field)
# ---------------------------------------------------------------------------
PATCH_VAR_META = {
    "patch_len_mm": {"var": "x_ANT_l_Patch", "unit": "mm", "desc": "贴片辐射谐振边长", "role": "independent", "controls": "3.5 GHz 主模谐振频率"},
    "patch_width_mm": {"var": "y_ANT_w_Patch", "unit": "mm", "desc": "贴片正交宽度", "role": "independent", "controls": "输入辐射电导与增益"},
    "inset_depth_mm": {"var": "x_ANT_l_Inset", "unit": "mm", "desc": "嵌入式凹槽切深", "role": "independent", "controls": "50 欧实部匹配深度"},
    "inset_gap_mm": {"var": "y_ANT_w_Gap", "unit": "mm", "desc": "馈线两侧嵌入式槽缝宽", "role": "locked", "controls": "凹槽边界"},
    "feed_len_mm": {"var": "x_ANT_l_Feed", "unit": "mm", "desc": "50 欧馈线引入长度", "role": "locked", "controls": "P1 端口到贴片前缘距"},
    "w50_mm": {"var": "y_ANT_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1 馈线宽度"},
}


def patch_antenna_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    pl = p["patch_len_mm"]
    pw = p["patch_width_mm"]
    ins = p["inset_depth_mm"]
    igap = p["inset_gap_mm"]
    fl = p["feed_len_mm"]

    y_half = round(0.5 * pw, 6)
    slot_outer = round(0.5 * w50 + igap, 6)
    rects = [
        [0.0, round(-0.5 * w50, 6), round(fl + ins, 6), w50],
        [fl, slot_outer, ins, round(y_half - slot_outer, 6)],
        [fl, -y_half, ins, round(y_half - slot_outer, 6)],
        [round(fl + ins - 0.1, 6), -y_half, round(pl - ins + 0.1, 6), pw],
    ]
    return {
        "board_mm": [0.0, -24.0, round(fl + pl + 16.0, 6), 24.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "radiating_input"},
        ],
    }


def evaluate_patch_v3(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = _db_arr(ts["S"][:, 0, 0])
    i_res = min(range(len(f)), key=lambda i: s11[i])
    f_res = float(f[i_res])
    i35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    brg = float(ff_summary["broadside_realized_gain_dbi"])
    defs = [
        ("S11_3p5_db", s11[i35], float(f[i35]), -20.0, "dB", "lte"),
        ("resonance_offset_ghz", abs(f_res - 3.5), f_res, 0.02, "GHz", "lte"),
        ("broadside_realized_gain_dbi", brg, 3.5, 5.5, "dBi", "gte"),
    ]
    res = _score_rows(defs, (3.5, 3.5))
    res["extra"] = {"f_res_ghz": f_res, "s11_min_db": float(s11[i_res]), "far_field": ff_summary}
    return res


def run_batch3() -> list[dict[str, Any]]:
    results = []

    # 9. coupled_bpf_v3 (critical coupling: single flat passband centered at 2.40 GHz)
    cbpf_cands = [
        {"coupled_len_mm": 18.4, "gap_outer_mm": 0.2, "gap_inner_mm": 1.3, "res_width_mm": 1.4, "x_clear_mm": 0.4, "feed_ext_mm": 4.0, "w50_mm": 1.6},
        {"coupled_len_mm": 18.2, "gap_outer_mm": 0.2, "gap_inner_mm": 1.2, "res_width_mm": 1.4, "x_clear_mm": 0.4, "feed_ext_mm": 4.0, "w50_mm": 1.6},
        {"coupled_len_mm": 18.3, "gap_outer_mm": 0.2, "gap_inner_mm": 1.1, "res_width_mm": 1.4, "x_clear_mm": 0.4, "feed_ext_mm": 4.0, "w50_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "coupled_bpf_v3", "parallel_coupled_bpf", "symmetric_3sec_coupled_bpf_2p4_v3",
            "CoupledBPF_V3", coupled_bpf_v3_layout, CBPF_VAR_META, (2.4, 1.2, 4.8, 301),
            cbpf_cands, evaluate_cbpf_v3, 2,
        )
    )

    # 10. hairpin_bpf_v3
    hp_cands = [
        {"leg_len_mm": 18.7, "base_width_mm": 5.4, "res_width_mm": 1.4, "coupling_gap_mm": 0.4, "tap_offset_mm": 9.7, "feed_len_mm": 5.0, "w50_mm": 1.6},
        {"leg_len_mm": 18.8, "base_width_mm": 5.4, "res_width_mm": 1.4, "coupling_gap_mm": 0.4, "tap_offset_mm": 9.8, "feed_len_mm": 5.0, "w50_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "hairpin_bpf_v3", "hairpin_bpf", "alternating_3res_hairpin_bpf_2p4_v3",
            "HairpinBPF_V3", hairpin_bpf_v3_layout, HP_VAR_META, (2.4, 1.2, 4.8, 301),
            hp_cands, evaluate_hairpin_v3, 2,
        )
    )

    # 12. ms_to_siw_v3
    siw_cands = [
        {"via_half_y_mm": 9.1, "via_pitch_mm": 1.3, "taper_len_mm": 9.6, "taper_w_mm": 4.4, "feed_len_mm": 5.0, "w50_mm": 1.6},
        {"via_half_y_mm": 9.1, "via_pitch_mm": 1.4, "taper_len_mm": 9.6, "taper_w_mm": 4.4, "feed_len_mm": 5.0, "w50_mm": 1.6},
        {"via_half_y_mm": 9.0, "via_pitch_mm": 1.3, "taper_len_mm": 10.0, "taper_w_mm": 4.5, "feed_len_mm": 5.0, "w50_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "ms_to_siw_v3", "ms_to_siw", "parametric_ms_to_siw_5p8_v3",
            "MS_SIW_V3", ms_to_siw_v3_layout, SIW_VAR_META, (5.8, 3.0, 8.0, 251),
            siw_cands, evaluate_siw_v3, 2,
        )
    )

    # 13. patch_antenna_v3 (solve_farfield=True)
    patch_meta = {
        "case_id": "patch_antenna_v3",
        "family_id": "patch_antenna",
        "topology": "parametric_inset_patch_3p5_v3",
        "design_name": "PatchAntenna_V3",
        "center_ghz": 3.5,
        "start_ghz": 3.0,
        "stop_ghz": 4.0,
        "points": 201,
        "airbox_margin_xy_mm": 35.0,
        "airbox_margin_z_mm": 35.0,
    }
    patch_cands = [
        {"patch_len_mm": 22.1, "patch_width_mm": 28.0, "inset_depth_mm": 7.4, "inset_gap_mm": 0.8, "feed_len_mm": 10.0, "w50_mm": 1.6},
        {"patch_len_mm": 22.1, "patch_width_mm": 28.0, "inset_depth_mm": 7.2, "inset_gap_mm": 0.8, "feed_len_mm": 10.0, "w50_mm": 1.6},
        {"patch_len_mm": 22.1, "patch_width_mm": 28.0, "inset_depth_mm": 7.6, "inset_gap_mm": 0.8, "feed_len_mm": 10.0, "w50_mm": 1.6},
    ]
    best_patch: dict[str, Any] | None = None
    best_pp: dict[str, float] | None = None
    for cand in patch_cands:
        final = build_and_solve_parametric(patch_antenna_v3_layout, cand, PATCH_VAR_META, patch_meta, solve_farfield=True)
        ts = parse_touchstone(final / "native.s1p", n_ports=1)
        ff = json.loads((final / "far_field_summary.json").read_text(encoding="utf-8-sig"))
        m = evaluate_patch_v3(ts, ff)
        _update_metrics(final, m)
        rec = {
            "case_id": "patch_antenna_v3",
            "family_id": "patch_antenna",
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "extra": m.get("extra"),
            "params": cand,
            "archive": str(final),
        }
        if best_patch is None or rec["pvs"] > best_patch["pvs"]:
            best_patch = rec
            best_pp = cand
        if rec["passed"]:
            break
    if best_patch is not None and not best_patch["passed"] and best_pp is not None:
        final = build_and_solve_parametric(patch_antenna_v3_layout, best_pp, PATCH_VAR_META, patch_meta, solve_farfield=True)
        ts = parse_touchstone(final / "native.s1p", n_ports=1)
        ff = json.loads((final / "far_field_summary.json").read_text(encoding="utf-8-sig"))
        _update_metrics(final, evaluate_patch_v3(ts, ff))
    assert best_patch is not None
    results.append(best_patch)

    # 11. diplexer_2p4_3p5_v3 (critical-coupled single-passband branches)
    dpx_cands = [
        {"phase_2p4_mm": 3.0, "phase_3p5_mm": 20.9, "bpf24_coup_len_mm": 18.3, "bpf35_coup_len_mm": 12.4, "gap_outer_mm": 0.2, "gap_inner_mm": 1.3, "w_res_mm": 1.4, "w50_mm": 1.6},
        {"phase_2p4_mm": 2.9, "phase_3p5_mm": 20.8, "bpf24_coup_len_mm": 18.4, "bpf35_coup_len_mm": 12.5, "gap_outer_mm": 0.2, "gap_inner_mm": 1.2, "w_res_mm": 1.4, "w50_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "diplexer_2p4_3p5_v3", "diplexer", "dual_bpf_diplexer_2p4_3p5_v3",
            "Diplexer_V3", diplexer_2p4_3p5_v3_layout, DPX_VAR_META, (2.95, 1.2, 4.8, 301),
            dpx_cands, evaluate_diplexer_v3, 3,
        )
    )

    return results


if __name__ == "__main__":
    print(json.dumps(run_batch3(), ensure_ascii=False, indent=2))
