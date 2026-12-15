"""Batch 1 (5 optimized parametric v3 devices): LPF, Single/Two-Section BLC, Equal Wilkinson, Gysel."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone
from tools.hfss import hfss_common as hf

from .parametric_hfss import ARCHIVE_V3, build_and_solve_parametric, fillet_path, trace_polygon


def _db_arr(vals: Any) -> list[float]:
    return [20.0 * math.log10(max(abs(z), 1e-15)) for z in vals]


def _score_rows(defs: list[tuple[str, float, float, float, str, str]], band: Any) -> dict[str, Any]:
    rows, vsum = [], 0.0
    for name, val, fw, th, unit, direction in defs:
        viol = max(0.0, th - val) if direction == "gte" else max(0.0, val - th)
        vsum += viol / max(abs(th), 1.0)
        rows.append(
            {
                "metric": name,
                "worst_value": float(val),
                "worst_frequency_ghz": float(fw),
                "threshold": float(th),
                "unit": unit,
                "passed": viol <= 1e-12,
                "violation": float(viol),
            }
        )
    return {
        "evaluation_band_ghz": list(band),
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
    }


def _update_metrics(final: Path, metrics: dict[str, Any]) -> None:
    hf.write_json(final / "metrics.json", metrics)
    ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
    ev["metrics"] = metrics
    hf.write_json(final / "evidence.json", ev)


# ---------------------------------------------------------------------------
# 1. stepped_lpf_v3 (5th-order symmetric stepped-impedance LPF, 2.4 GHz)
# ---------------------------------------------------------------------------
LPF_VAR_META = {
    "feed_len_mm": {"var": "x_LPF_l_Feed", "unit": "mm", "desc": "50欧输入输出馈线长度", "role": "locked", "controls": "Input/Output 50ohm feeds & Port X"},
    "w50_mm": {"var": "y_LPF_w_Feed", "unit": "mm", "desc": "50欧馈线宽度", "role": "locked", "controls": "Input/Output feeds & Port width"},
    "w_ind_mm": {"var": "y_LPF_w_Ind", "unit": "mm", "desc": "高阻串联电感段线宽", "role": "independent", "controls": "L1/L2/L3 宽度"},
    "w_cap_mm": {"var": "y_LPF_w_Cap", "unit": "mm", "desc": "低阻并联电容贴片宽度", "role": "independent", "controls": "C1/C2 贴片宽度"},
    "l_ind_end_mm": {"var": "x_LPF_l_IndEnd", "unit": "mm", "desc": "两端高阻电感段长度(L1=L3)", "role": "independent", "controls": "L1/L3 长度"},
    "l_cap_mm": {"var": "x_LPF_l_Cap", "unit": "mm", "desc": "低阻电容段长度(C1=C2)", "role": "independent", "controls": "C1/C2 长度"},
    "l_ind_mid_mm": {"var": "x_LPF_l_IndMid", "unit": "mm", "desc": "中间高阻电感段长度(L2)", "role": "independent", "controls": "L2 长度"},
}


def stepped_lpf_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    sections = [
        (p["feed_len_mm"], p["w50_mm"]),
        (p["l_ind_end_mm"], p["w_ind_mm"]),
        (p["l_cap_mm"], p["w_cap_mm"]),
        (p["l_ind_mid_mm"], p["w_ind_mm"]),
        (p["l_cap_mm"], p["w_cap_mm"]),
        (p["l_ind_mid_mm"], p["w_ind_mm"]),
        (p["l_cap_mm"], p["w_cap_mm"]),
        (p["l_ind_end_mm"], p["w_ind_mm"]),
        (p["feed_len_mm"], p["w50_mm"]),
    ]
    x = 0.0
    rects = []
    for seg_l, seg_w in sections:
        rects.append([round(x, 6), round(-0.5 * seg_w, 6), round(seg_l, 6), round(seg_w, 6)])
        x += seg_l
    total_x = round(x, 6)
    half_y = round(0.5 * p["w_cap_mm"] + 6.0, 6)
    return {
        "board_mm": [0.0, -half_y, total_x, half_y],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": p["w50_mm"], "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": p["w50_mm"], "role": "output"},
        ],
    }


def evaluate_lpf_v3(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s21 = _db_arr(s[:, 1, 0])
    s11 = _db_arr(s[:, 0, 0])
    i12 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 1.2))
    i48 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 4.8))
    fc = next((float(f[i]) for i in range(len(f)) if s21[i] <= -3.0), float(f[-1]))
    defs = [
        ("S21_1p2_db", s21[i12], float(f[i12]), -0.35, "dB", "gte"),
        ("S11_1p2_db", s11[i12], float(f[i12]), -18.0, "dB", "lte"),
        ("cutoff_offset_ghz", abs(fc - 2.4), fc, 0.12, "GHz", "lte"),
        ("S21_4p8_db", s21[i48], float(f[i48]), -30.0, "dB", "lte"),
    ]
    res = _score_rows(defs, (1.2, 4.8))
    res["extra"] = {"cutoff_3db_ghz": fc}
    return res


# ---------------------------------------------------------------------------
# 2. branchline_single_v3 (locked 1.6x5.0 mm 50-ohm feeds, 3.325-3.675 GHz)
# ---------------------------------------------------------------------------
BLC1_VAR_META = {
    "series_width_mm": {"var": "y_BLC_w_Series", "unit": "mm", "desc": "串联 35.4 欧支臂线宽", "role": "independent", "controls": "上下串联支臂"},
    "shunt_width_mm": {"var": "x_BLC_w_Shunt", "unit": "mm", "desc": "并联 50 欧支臂线宽", "role": "independent", "controls": "左右并联支臂"},
    "series_length_mm": {"var": "x_BLC_l_Series", "unit": "mm", "desc": "串联支臂中心线长度", "role": "independent", "controls": "P2/P3 X坐标"},
    "shunt_length_mm": {"var": "y_BLC_l_Shunt", "unit": "mm", "desc": "并联支臂中心线长度(端口距)", "role": "independent", "controls": "P3/P4 Y坐标"},
    "feed_length_mm": {"var": "x_BLC_l_Feed", "unit": "mm", "desc": "锁定 50 欧馈线长度", "role": "locked", "controls": "四角馈线与端口板边X"},
    "feed_width_mm": {"var": "y_BLC_w_Feed", "unit": "mm", "desc": "锁定 50 欧馈线宽度", "role": "locked", "controls": "四角馈线与端口宽度"},
}


def branchline_single_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w = p["series_width_mm"]
    s = p["shunt_width_mm"]
    lx = p["series_length_mm"]
    ly = p["shunt_length_mm"]
    fw = p["feed_width_mm"]
    fl = p["feed_length_mm"]
    rects = [
        [0.0, -0.5 * w, lx, w],
        [0.0, ly - 0.5 * w, lx, w],
        [-0.5 * s, 0.0, s, ly],
        [lx - 0.5 * s, 0.0, s, ly],
        [-fl, -0.5 * fw, fl, fw],
        [lx, -0.5 * fw, fl, fw],
        [lx, ly - 0.5 * fw, fl, fw],
        [-fl, ly - 0.5 * fw, fl, fw],
    ]
    return {
        "board_mm": [-fl, -12.0, round(lx + fl, 6), round(ly + 12.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": -fl, "y": 0.0, "width": fw, "role": "input"},
            {"name": "P2", "axis": "X", "x": round(lx + fl, 6), "y": 0.0, "width": fw, "role": "through"},
            {"name": "P3", "axis": "X", "x": round(lx + fl, 6), "y": ly, "width": fw, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": -fl, "y": ly, "width": fw, "role": "isolated"},
        ],
    }


def evaluate_branchline_v3(ts: dict[str, Any], band_ghz: tuple[float, float], *, two_section: bool = False) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, isos, imbs, dcs, phs, fl = [], [], [], [], [], []
    for i in sel:
        m = s[i]
        rl = min(-20.0 * math.log10(max(abs(m[k, k]), 1e-15)) for k in range(4))
        iso = -20.0 * math.log10(max(abs(m[3, 0]), 1e-15))
        s21_db = 20.0 * math.log10(max(abs(m[1, 0]), 1e-15))
        s31_db = 20.0 * math.log10(max(abs(m[2, 0]), 1e-15))
        imb = abs(s21_db - s31_db)
        dc = max(abs(s21_db + 3.0103), abs(s31_db + 3.0103))
        dph = abs(((math.degrees(cmath.phase(m[1, 0] / m[2, 0])) + 180.0) % 360.0 - 180.0))
        ph_err = abs(dph - 90.0)
        rls.append(rl); isos.append(iso); imbs.append(imb); dcs.append(dc); phs.append(ph_err)
        fl.append(float(f[i]))

    if two_section:
        th = (16.0, 16.0, 0.90, 0.80, 2.0)
    else:
        th = (18.0, 18.5, 0.60, 0.65, 1.5)
    defs = [
        ("return_loss_db", min(rls), fl[rls.index(min(rls))], th[0], "dB", "gte"),
        ("isolation_db", min(isos), fl[isos.index(min(isos))], th[1], "dB", "gte"),
        ("amplitude_imbalance_db", max(imbs), fl[imbs.index(max(imbs))], th[2], "dB", "lte"),
        ("coupling_error_db", max(dcs), fl[dcs.index(max(dcs))], th[3], "dB", "lte"),
        ("phase_imbalance_deg", max(phs), fl[phs.index(max(phs))], th[4], "deg", "lte"),
    ]
    return _score_rows(defs, band_ghz)


# ---------------------------------------------------------------------------
# 3. branchline_two_section_v3 (locked 1.6x5.0 mm feeds, full 3.1-3.9 GHz)
# ---------------------------------------------------------------------------
BLC2_VAR_META = {
    "shunt_outer_width_mm": {"var": "x_BLC2_w_ShuntOut", "unit": "mm", "desc": "外侧并联高阻支臂线宽", "role": "independent", "controls": "左右外侧并臂"},
    "shunt_mid_width_mm": {"var": "x_BLC2_w_ShuntMid", "unit": "mm", "desc": "中间并联支臂线宽", "role": "independent", "controls": "中间公共并臂"},
    "series_width_mm": {"var": "y_BLC2_w_Series", "unit": "mm", "desc": "两节串联支臂线宽", "role": "independent", "controls": "上下两级串联臂"},
    "series_length_mm": {"var": "x_BLC2_l_Series", "unit": "mm", "desc": "单节串联支臂长度", "role": "independent", "controls": "中并臂与右端口X"},
    "shunt_length_mm": {"var": "y_BLC2_l_Shunt", "unit": "mm", "desc": "并联支臂高度(端口距)", "role": "independent", "controls": "上层串联臂与P3/P4 Y"},
    "feed_length_mm": {"var": "x_BLC2_l_Feed", "unit": "mm", "desc": "锁定 50 欧馈线长度", "role": "locked", "controls": "四角馈线与端口X"},
    "feed_width_mm": {"var": "y_BLC2_w_Feed", "unit": "mm", "desc": "锁定 50 欧馈线宽度", "role": "locked", "controls": "四角馈线与端口宽度"},
}


def branchline_two_section_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    wo = p["shunt_outer_width_mm"]
    wm = p["shunt_mid_width_mm"]
    ws = p["series_width_mm"]
    lx = p["series_length_mm"]
    ly = p["shunt_length_mm"]
    fw = p["feed_width_mm"]
    fl = p["feed_length_mm"]
    total_span = round(2.0 * lx, 6)
    rects = [
        [0.0, -0.5 * ws, total_span, ws],
        [0.0, ly - 0.5 * ws, total_span, ws],
        [-0.5 * wo, 0.0, wo, ly],
        [lx - 0.5 * wm, 0.0, wm, ly],
        [total_span - 0.5 * wo, 0.0, wo, ly],
        [-fl, -0.5 * fw, fl, fw],
        [total_span, -0.5 * fw, fl, fw],
        [total_span, ly - 0.5 * fw, fl, fw],
        [-fl, ly - 0.5 * fw, fl, fw],
    ]
    return {
        "board_mm": [-fl, -12.0, round(total_span + fl, 6), round(ly + 12.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": -fl, "y": 0.0, "width": fw, "role": "input"},
            {"name": "P2", "axis": "X", "x": round(total_span + fl, 6), "y": 0.0, "width": fw, "role": "through"},
            {"name": "P3", "axis": "X", "x": round(total_span + fl, 6), "y": ly, "width": fw, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": -fl, "y": ly, "width": fw, "role": "isolated"},
        ],
    }


# ---------------------------------------------------------------------------
# 4. wilkinson_0805_v3 (filleted R=1.0 bends, 1.0mm pad gap + 1.2x1.2mm 100-ohm sheet, 12mm SMA pitch)
# ---------------------------------------------------------------------------
WK_EQ_VAR_META = {
    "w50_mm": {"var": "y_PD_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1/P2/P3 馈线及焊盘宽度"},
    "w70_mm": {"var": "y_PD_w_Branch", "unit": "mm", "desc": "70.7 欧四分之一波圆角支臂宽度", "role": "independent", "controls": "上下圆角变换臂宽"},
    "arm_horiz_mm": {"var": "x_PD_l_ArmHoriz", "unit": "mm", "desc": "圆角折叠支臂水平跨度", "role": "independent", "controls": "电阻焊盘及输出端 X 坐标"},
    "arm_y_mm": {"var": "y_PD_l_ArmY", "unit": "mm", "desc": "分支臂外扩 Y 半高", "role": "independent", "controls": "上下臂电长度微调"},
    "out_y_mm": {"var": "y_PD_l_OutY", "unit": "mm", "desc": "输出端口 Y 偏移 (P2-P3 间距 = 2*out_y = 12mm)", "role": "locked", "controls": "P2/P3 同边 SMA 间距"},
    "feed_len_mm": {"var": "x_PD_l_Feed", "unit": "mm", "desc": "输入与输出直段 50 欧馈线长度", "role": "locked", "controls": "板边端口引入长度"},
    "res_ohm": {"var": "g_PD_R_Isolation", "unit": "ohm", "desc": "0805 隔离电阻标称阻值", "role": "independent", "controls": "Riso_0805 集总 RLC"},
}


def wilkinson_0805_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w70 = p["w70_mm"]
    x_tee = p["feed_len_mm"]
    x_fold = round(x_tee + p["arm_horiz_mm"], 6)
    arm_y = p["arm_y_mm"]
    out_y = p["out_y_mm"]
    pad_y = 1.3  # 1.6 mm pads at +/-1.3 -> exact inner gap 1.0 mm ([-0.5, +0.5])
    x_fan = round(x_fold + 3.0, 6)
    total_x = round(x_fan + p["feed_len_mm"], 6)

    arm_top = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, arm_y), (x_fold, arm_y), (x_fold, pad_y)], radius=1.0), w70)
    arm_bot = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, -arm_y), (x_fold, -arm_y), (x_fold, -pad_y)], radius=1.0), w70)
    out_top = trace_polygon(fillet_path([(x_fold, pad_y), (x_fan, pad_y), (x_fan, out_y), (total_x, out_y)], radius=1.0), w50)
    out_bot = trace_polygon(fillet_path([(x_fold, -pad_y), (x_fan, -pad_y), (x_fan, -out_y), (total_x, -out_y)], radius=1.0), w50)

    rects = [
        [0.0, round(-0.5 * w50, 6), x_tee, w50],
        # 0805 pads: X in [x_fold - 1.3, x_fold + 1.3] (width 2.6), height 1.6 -> inner gap y in [-0.5, +0.5]
        [round(x_fold - 1.3, 6), round(pad_y - 0.8, 6), 2.6, 1.6],
        [round(x_fold - 1.3, 6), round(-pad_y - 0.8, 6), 2.6, 1.6],
    ]
    resistors = [
        {
            "name": "Riso_0805",
            "package": "0805",
            "param_key": "res_ohm",
            "x0": round(x_fold - 0.6, 6),
            "y0": -0.6,
            "x1": round(x_fold + 0.6, 6),
            "y1": 0.6,
            "axis": "Y",
        }
    ]
    return {
        "board_mm": [0.0, -14.0, total_x, 14.0],
        "rects": rects,
        "polygons": [arm_top, arm_bot, out_top, out_bot],
        "vias": [],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": out_y, "width": w50, "role": "output"},
            {"name": "P3", "axis": "X", "x": total_x, "y": -out_y, "width": w50, "role": "output"},
        ],
    }


def evaluate_divider_v3(
    ts: dict[str, Any],
    *,
    band_ghz: tuple[float, float] = (3.325, 3.675),
    rl_min: float = 20.0,
    iso_min: float = 24.0,
    imb_max: float = 0.10,
    eil_max: float = 0.25,
) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, isos, imbs, eils, fl = [], [], [], [], []
    rl1_l, rl2_l, rl3_l = [], [], []
    for i in sel:
        m = s[i]
        r1 = -20.0 * math.log10(max(abs(m[0, 0]), 1e-15))
        r2 = -20.0 * math.log10(max(abs(m[1, 1]), 1e-15))
        r3 = -20.0 * math.log10(max(abs(m[2, 2]), 1e-15))
        rl1_l.append(r1); rl2_l.append(r2); rl3_l.append(r3)
        rls.append(min(r1, r2, r3))
        isos.append(-20.0 * math.log10(max(abs(m[1, 2]), 1e-15)))
        s21_db = 20.0 * math.log10(max(abs(m[1, 0]), 1e-15))
        s31_db = 20.0 * math.log10(max(abs(m[2, 0]), 1e-15))
        imbs.append(abs(s21_db - s31_db))
        p_tot = abs(m[1, 0]) ** 2 + abs(m[2, 0]) ** 2
        eils.append(-10.0 * math.log10(max(p_tot, 1e-15)))
        fl.append(float(f[i]))
    defs = [
        ("worst_return_loss_db", min(rls), fl[rls.index(min(rls))], rl_min, "dB", "gte"),
        ("isolation_s23_db", min(isos), fl[isos.index(min(isos))], iso_min, "dB", "gte"),
        ("amplitude_imbalance_db", max(imbs), fl[imbs.index(max(imbs))], imb_max, "dB", "lte"),
        ("excess_insertion_loss_db", max(eils), fl[eils.index(max(eils))], eil_max, "dB", "lte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {"min_rl1_db": min(rl1_l), "min_rl2_db": min(rl2_l), "min_rl3_db": min(rl3_l)}
    return res


# ---------------------------------------------------------------------------
# 5. gysel_divider_0805_v3 (true 50-ohm 1.2x1.2mm 0805 sheets, 4x Phi 0.6mm vias)
# ---------------------------------------------------------------------------
GYSEL_VAR_META = {
    "w50_mm": {"var": "y_GY_w_Feed", "unit": "mm", "desc": "50 欧端口与并联臂宽度", "role": "locked", "controls": "P1/P2/P3 与 50 欧支路"},
    "w70_mm": {"var": "y_GY_w_Arm70", "unit": "mm", "desc": "70.7 欧分支臂线宽", "role": "independent", "controls": "上下 70.7 欧传输臂"},
    "w_bridge_mm": {"var": "y_GY_w_Bridge", "unit": "mm", "desc": "U 形半波隔离桥线宽", "role": "independent", "controls": "U 形半波长桥宽"},
    "arm_70_len_mm": {"var": "x_GY_l_Arm70", "unit": "mm", "desc": "70.7 欧臂中心线长度", "role": "independent", "controls": "功分节点 X 坐标"},
    "shunt_50_len_mm": {"var": "x_GY_l_Shunt50", "unit": "mm", "desc": "50 欧电阻分支长度", "role": "independent", "controls": "0805 电阻与过孔 X 坐标"},
    "bridge_len_mm": {"var": "x_GY_l_Bridge", "unit": "mm", "desc": "U 形桥总中心线长度", "role": "independent", "controls": "U 形桥右折返位置"},
    "arm_y_mm": {"var": "y_GY_l_ArmY", "unit": "mm", "desc": "上下分支臂半间距", "role": "locked", "controls": "P2/P3 支臂与接地电阻 Y"},
    "res_ohm": {"var": "g_GY_R_Load", "unit": "ohm", "desc": "0805 接地负载电阻标称阻值", "role": "independent", "controls": "R_top/R_bot 0805 阻值"},
}


def gysel_divider_0805_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w70 = p["w70_mm"]
    wbr = p["w_bridge_mm"]
    arm_y = p["arm_y_mm"]
    x_tee = 5.0
    arm_horiz = round(p["arm_70_len_mm"] - arm_y, 6)
    x_node = round(x_tee + arm_horiz, 6)
    x_res = round(x_node + p["shunt_50_len_mm"], 6)
    b_dx = round(0.5 * (p["bridge_len_mm"] - 2.0 * arm_y), 6)
    x_bridge = round(x_res + b_dx, 6)
    y_max = round(arm_y + 8.0, 6)
    y_min = -y_max
    total_x = round(x_bridge + 6.0, 6)

    # 1.0 mm gap: top pad edge at arm_y + 0.8 -> ground via pad starts at arm_y + 1.8
    # 0805 sheet: y in [arm_y + 0.7, arm_y + 1.9] (1.2x1.2mm, 0.1mm face contact per pad)
    pad_gnd_y = round(arm_y + 1.8, 6)
    via_pad_h = 1.4
    via_y = round(pad_gnd_y + 0.65, 6)

    arm_top = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, arm_y), (x_node, arm_y)], radius=1.0), w70)
    arm_bot = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, -arm_y), (x_node, -arm_y)], radius=1.0), w70)
    bridge_poly = trace_polygon(
        fillet_path([(x_res, arm_y), (x_bridge, arm_y), (x_bridge, -arm_y), (x_res, -arm_y)], radius=1.5),
        wbr,
    )

    rects = [
        [0.0, round(-0.5 * w50, 6), round(x_tee + 0.5 * w70, 6), w50],
        [round(x_node - 0.5 * w50, 6), round(arm_y - 0.5, 6), w50, round(y_max - (arm_y - 0.5), 6)],
        [round(x_node - 0.5 * w50, 6), y_min, w50, round((-arm_y + 0.5) - y_min, 6)],
        [round(x_node - 0.5 * w50, 6), round(arm_y - 0.5 * w50, 6), round(p["shunt_50_len_mm"] + 0.5 * w50 + 1.0, 6), w50],
        [round(x_node - 0.5 * w50, 6), round(-arm_y - 0.5 * w50, 6), round(p["shunt_50_len_mm"] + 0.5 * w50 + 1.0, 6), w50],
        [round(x_res - 1.3, 6), pad_gnd_y, 2.6, via_pad_h],
        [round(x_res - 1.3, 6), round(-pad_gnd_y - via_pad_h, 6), 2.6, via_pad_h],
    ]
    resistors = [
        {
            "name": "R_top_0805",
            "package": "0805",
            "param_key": "res_ohm",
            "x0": round(x_res - 0.6, 6),
            "y0": round(arm_y + 0.7, 6),
            "x1": round(x_res + 0.6, 6),
            "y1": round(arm_y + 1.9, 6),
            "axis": "Y",
        },
        {
            "name": "R_bot_0805",
            "package": "0805",
            "param_key": "res_ohm",
            "x0": round(x_res - 0.6, 6),
            "y0": round(-arm_y - 1.9, 6),
            "x1": round(x_res + 0.6, 6),
            "y1": round(-arm_y - 0.7, 6),
            "axis": "Y",
        },
    ]
    vias = [
        {"name": "Via_TopL", "x": round(x_res - 0.6, 6), "y": via_y, "radius": 0.3},
        {"name": "Via_TopR", "x": round(x_res + 0.6, 6), "y": via_y, "radius": 0.3},
        {"name": "Via_BotL", "x": round(x_res - 0.6, 6), "y": -via_y, "radius": 0.3},
        {"name": "Via_BotR", "x": round(x_res + 0.6, 6), "y": -via_y, "radius": 0.3},
    ]
    return {
        "board_mm": [0.0, y_min, total_x, y_max],
        "rects": rects,
        "polygons": [arm_top, arm_bot, bridge_poly],
        "vias": vias,
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "Y", "x": x_node, "y": y_max, "width": w50, "role": "output"},
            {"name": "P3", "axis": "Y", "x": x_node, "y": y_min, "width": w50, "role": "output"},
        ],
    }


def _run_candidates(
    case_id: str,
    family_id: str,
    topology: str,
    design_name: str,
    layout_fn: Any,
    var_meta: dict[str, dict[str, str]],
    band_setup: tuple[float, float, float, int],
    candidates: list[dict[str, float]],
    eval_fn: Any,
    n_ports: int,
) -> dict[str, Any]:
    center, start, stop, pts = band_setup
    meta = {
        "case_id": case_id,
        "family_id": family_id,
        "topology": topology,
        "design_name": design_name,
        "center_ghz": center,
        "start_ghz": start,
        "stop_ghz": stop,
        "points": pts,
        "airbox_margin_xy_mm": 32.0,
        "airbox_margin_z_mm": 30.0,
    }
    best: dict[str, Any] | None = None
    best_params: dict[str, float] | None = None
    for cand in candidates:
        final = build_and_solve_parametric(layout_fn, cand, var_meta, meta)
        ts = parse_touchstone(final / f"native.s{n_ports}p", n_ports=n_ports)
        m = eval_fn(ts)
        _update_metrics(final, m)
        rec = {
            "case_id": case_id,
            "family_id": family_id,
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "extra": m.get("extra"),
            "params": cand,
            "archive": str(final),
        }
        if best is None or rec["pvs"] > best["pvs"]:
            best = rec
            best_params = cand
        if rec["passed"]:
            break
    if best is not None and not best["passed"] and best_params is not None:
        # Ensure archived folder matches best PVS candidate
        final = build_and_solve_parametric(layout_fn, best_params, var_meta, meta)
        ts = parse_touchstone(final / f"native.s{n_ports}p", n_ports=n_ports)
        _update_metrics(final, eval_fn(ts))
    assert best is not None
    return best


def run_batch1() -> list[dict[str, Any]]:
    results = []

    # 1. stepped_lpf_v3
    lpf_cands = [
        {"feed_len_mm": 4.0, "w50_mm": 1.6, "w_ind_mm": 0.4, "w_cap_mm": 5.2, "l_ind_end_mm": 5.0, "l_cap_mm": 7.0, "l_ind_mid_mm": 11.5},
        {"feed_len_mm": 4.0, "w50_mm": 1.6, "w_ind_mm": 0.4, "w_cap_mm": 5.2, "l_ind_end_mm": 5.2, "l_cap_mm": 7.4, "l_ind_mid_mm": 11.8},
        {"feed_len_mm": 4.0, "w50_mm": 1.6, "w_ind_mm": 0.4, "w_cap_mm": 5.4, "l_ind_end_mm": 4.8, "l_cap_mm": 6.6, "l_ind_mid_mm": 11.0},
    ]
    results.append(
        _run_candidates(
            "stepped_lpf_v3", "stepped_impedance_lpf", "7th_order_stepped_impedance_lpf_2p4_v3",
            "SteppedLPF_V3", stepped_lpf_v3_layout, LPF_VAR_META, (2.4, 1.2, 4.8, 301),
            lpf_cands, evaluate_lpf_v3, 2,
        )
    )

    # 2. branchline_single_v3
    blc1_cands = [
        {"series_width_mm": 2.7, "shunt_width_mm": 1.6, "series_length_mm": 13.6, "shunt_length_mm": 13.6, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
        {"series_width_mm": 2.7, "shunt_width_mm": 1.6, "series_length_mm": 13.5, "shunt_length_mm": 13.6, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
        {"series_width_mm": 2.7, "shunt_width_mm": 1.6, "series_length_mm": 13.6, "shunt_length_mm": 13.7, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "branchline_single_v3", "branchline", "parametric_single_branchline_3p5_v3",
            "BranchlineSingle_V3", branchline_single_v3_layout, BLC1_VAR_META, (3.5, 3.0, 4.0, 201),
            blc1_cands, lambda ts: evaluate_branchline_v3(ts, (3.325, 3.675), two_section=False), 4,
        )
    )

    # 3. branchline_two_section_v3
    blc2_cands = [
        {"shunt_outer_width_mm": 0.3, "shunt_mid_width_mm": 1.6, "series_width_mm": 2.5, "series_length_mm": 13.8, "shunt_length_mm": 14.2, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
        {"shunt_outer_width_mm": 0.3, "shunt_mid_width_mm": 1.6, "series_width_mm": 2.5, "series_length_mm": 13.9, "shunt_length_mm": 14.3, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
        {"shunt_outer_width_mm": 0.3, "shunt_mid_width_mm": 1.6, "series_width_mm": 2.5, "series_length_mm": 13.7, "shunt_length_mm": 14.1, "feed_length_mm": 5.0, "feed_width_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "branchline_two_section_v3", "branchline_two_section", "parametric_two_section_branchline_3p5_v3",
            "BranchlineTwoSec_V3", branchline_two_section_v3_layout, BLC2_VAR_META, (3.5, 2.9, 4.1, 241),
            blc2_cands, lambda ts: evaluate_branchline_v3(ts, (3.1, 3.9), two_section=True), 4,
        )
    )

    # 4. wilkinson_0805_v3 (filleted R=1.0 bends, 1.2x1.2mm 100-ohm sheet, 12mm SMA pitch)
    wk_cands = [
        {"w50_mm": 1.6, "w70_mm": 0.9, "arm_horiz_mm": 9.6, "arm_y_mm": 3.8, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 100.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "arm_horiz_mm": 9.5, "arm_y_mm": 3.8, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 100.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "arm_horiz_mm": 9.7, "arm_y_mm": 3.8, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 100.0},
    ]
    results.append(
        _run_candidates(
            "wilkinson_0805_v3", "wilkinson", "filleted_0805_wilkinson_3p5_v3",
            "Wilkinson0805_V3", wilkinson_0805_v3_layout, WK_EQ_VAR_META, (3.5, 2.5, 4.5, 401),
            wk_cands, lambda ts: evaluate_divider_v3(ts, rl_min=20.0, iso_min=24.0, imb_max=0.10, eil_max=0.25), 3,
        )
    )

    # 5. gysel_divider_0805_v3 (filleted bends, true 50-ohm 1.2x1.2mm sheets, 4x Phi 0.6mm vias)
    gy_cands = [
        {"w50_mm": 1.6, "w70_mm": 0.9, "w_bridge_mm": 1.6, "arm_70_len_mm": 10.1, "shunt_50_len_mm": 11.0, "bridge_len_mm": 26.0, "arm_y_mm": 6.0, "res_ohm": 50.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "w_bridge_mm": 1.6, "arm_70_len_mm": 10.2, "shunt_50_len_mm": 11.2, "bridge_len_mm": 26.4, "arm_y_mm": 6.0, "res_ohm": 50.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "w_bridge_mm": 1.6, "arm_70_len_mm": 10.0, "shunt_50_len_mm": 10.8, "bridge_len_mm": 25.6, "arm_y_mm": 6.0, "res_ohm": 50.0},
    ]
    results.append(
        _run_candidates(
            "gysel_divider_0805_v3", "gysel_divider", "filleted_gysel_0805_3p5_v3",
            "Gysel0805_V3", gysel_divider_0805_v3_layout, GYSEL_VAR_META, (3.5, 2.5, 4.5, 401),
            gy_cands, lambda ts: evaluate_divider_v3(ts, rl_min=17.5, iso_min=18.5, imb_max=0.10, eil_max=0.35), 3,
        )
    )

    return results


if __name__ == "__main__":
    print(json.dumps(run_batch1(), ensure_ascii=False, indent=2))
