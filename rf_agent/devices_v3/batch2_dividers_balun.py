"""Batch 2 (3 parametric v3 devices): Unequal 2:1 0805 Wilkinson, 1-to-4 Corporate 0805 Wilkinson, Marchand Balun (12mm pitch)."""

from __future__ import annotations

import cmath
import json
import math
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone

from .batch1_core import _run_candidates, _score_rows
from .parametric_hfss import fillet_path, trace_polygon


# ---------------------------------------------------------------------------
# 6. wilkinson_unequal_2to1_0805_v3 (3.5 GHz 2:1 split, filleted bends, 12mm SMA pitch)
# ---------------------------------------------------------------------------
WK_UNEQUAL_VAR_META = {
    "w50_mm": {"var": "y_PDU_w_Feed", "unit": "mm", "desc": "50 欧公共输入/输出馈线宽度", "role": "locked", "controls": "P1/P2/P3 端口与焊盘"},
    "w_arm2_mm": {"var": "y_PDU_w_Arm2", "unit": "mm", "desc": "高功率分支臂线宽 (P2)", "role": "independent", "controls": "上分支变换臂宽"},
    "w_arm3_mm": {"var": "y_PDU_w_Arm3", "unit": "mm", "desc": "低功率分支臂线宽 (P3)", "role": "independent", "controls": "下分支变换臂宽"},
    "arm_horiz_mm": {"var": "x_PDU_l_ArmHoriz", "unit": "mm", "desc": "分支折叠水平跨度", "role": "independent", "controls": "电阻焊盘 X 位置与电长度"},
    "arm2_y_mm": {"var": "y_PDU_l_Arm2Y", "unit": "mm", "desc": "上分支臂半高", "role": "independent", "controls": "上分支电长度"},
    "arm3_y_mm": {"var": "y_PDU_l_Arm3Y", "unit": "mm", "desc": "下分支臂半高", "role": "independent", "controls": "下分支电长度"},
    "w_t2_mm": {"var": "y_PDU_w_T2", "unit": "mm", "desc": "P2 输出四分之一波匹配线宽", "role": "independent", "controls": "上输出阻抗变换段"},
    "w_t3_mm": {"var": "y_PDU_w_T3", "unit": "mm", "desc": "P3 输出四分之一波匹配线宽", "role": "independent", "controls": "下输出阻抗变换段"},
    "t2_horiz_mm": {"var": "x_PDU_l_T2Horiz", "unit": "mm", "desc": "P2 输出变换段直段长度", "role": "independent", "controls": "P2 匹配中心频率"},
    "t3_horiz_mm": {"var": "x_PDU_l_T3Horiz", "unit": "mm", "desc": "P3 输出变换段直段长度", "role": "independent", "controls": "P3 匹配中心频率"},
    "out_y_mm": {"var": "y_PDU_l_OutY", "unit": "mm", "desc": "输出端口 Y 偏移 (P2-P3=12mm)", "role": "locked", "controls": "P2/P3 同边 SMA 间距"},
    "feed_len_mm": {"var": "x_PDU_l_Feed", "unit": "mm", "desc": "输入直段馈线长度", "role": "locked", "controls": "P1 端口引入长度"},
    "res_ohm": {"var": "g_PDU_R_Isolation", "unit": "ohm", "desc": "0805 不等功分隔离电阻阻值", "role": "independent", "controls": "Riso_0805 集总 RLC"},
}


def wilkinson_unequal_2to1_0805_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    x_tee = p["feed_len_mm"]
    x_fold = round(x_tee + p["arm_horiz_mm"], 6)
    pad_y = 1.3
    x_fan = round(x_fold + 3.0, 6)
    out_y = p["out_y_mm"]
    max_t = max(p["t2_horiz_mm"], p["t3_horiz_mm"])
    total_x = round(x_fan + max_t + p["feed_len_mm"], 6)

    arm2 = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, p["arm2_y_mm"]), (x_fold, p["arm2_y_mm"]), (x_fold, pad_y)], radius=1.2), p["w_arm2_mm"])
    arm3 = trace_polygon(fillet_path([(x_tee, 0.0), (x_tee, -p["arm3_y_mm"]), (x_fold, -p["arm3_y_mm"]), (x_fold, -pad_y)], radius=1.2), p["w_arm3_mm"])
    t2_fan = trace_polygon(
        fillet_path([(x_fold, pad_y), (x_fan, pad_y), (x_fan, out_y), (round(x_fan + p["t2_horiz_mm"], 6), out_y)], radius=1.3),
        p["w_t2_mm"],
    )
    t3_fan = trace_polygon(
        fillet_path([(x_fold, -pad_y), (x_fan, -pad_y), (x_fan, -out_y), (round(x_fan + p["t3_horiz_mm"], 6), -out_y)], radius=1.3),
        p["w_t3_mm"],
    )

    x_t2_end = round(x_fan + p["t2_horiz_mm"], 6)
    x_t3_end = round(x_fan + p["t3_horiz_mm"], 6)
    rects = [
        [0.0, round(-0.5 * w50, 6), x_tee, w50],
        # 0805 landing pads (inner gap [-0.5, +0.5] = 1.0 mm)
        [round(x_fold - 1.3, 6), round(pad_y - 0.8, 6), 2.6, 1.6],
        [round(x_fold - 1.3, 6), round(-pad_y - 0.8, 6), 2.6, 1.6],
        # Output 50-ohm feeds flush to total_x
        [round(x_t2_end - 0.2, 6), round(out_y - 0.5 * w50, 6), round(total_x - x_t2_end + 0.2, 6), w50],
        [round(x_t3_end - 0.2, 6), round(-out_y - 0.5 * w50, 6), round(total_x - x_t3_end + 0.2, 6), w50],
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
        "polygons": [arm2, arm3, t2_fan, t3_fan],
        "vias": [],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": total_x, "y": out_y, "width": w50, "role": "output_high"},
            {"name": "P3", "axis": "X", "x": total_x, "y": -out_y, "width": w50, "role": "output_low"},
        ],
    }


def evaluate_unequal_2to1_v3(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.325, 3.675)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, isos, errs, tots, fl = [], [], [], [], []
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
        errs.append(abs((s21_db - s31_db) - 3.0103))
        tots.append(abs(m[1, 0]) ** 2 + abs(m[2, 0]) ** 2)
        fl.append(float(f[i]))
    defs = [
        ("worst_return_loss_db", min(rls), fl[rls.index(min(rls))], 18.0, "dB", "gte"),
        ("isolation_s23_db", min(isos), fl[isos.index(min(isos))], 22.0, "dB", "gte"),
        ("split_ratio_error_db", max(errs), fl[errs.index(max(errs))], 0.25, "dB", "lte"),
        ("total_transmission", min(tots), fl[tots.index(min(tots))], 0.94, "linear", "gte"),
    ]
    res = _score_rows(defs, band_ghz)
    res["extra"] = {"min_rl1_db": min(rl1_l), "min_rl2_db": min(rl2_l), "min_rl3_db": min(rl3_l)}
    return res


# ---------------------------------------------------------------------------
# 7. wilkinson_1to4_0805_v3 (NEW 3.5 GHz corporate 1-to-4 with 3x 0805 resistors & 12mm SMA pitch)
# ---------------------------------------------------------------------------
WK_1TO4_VAR_META = {
    "w50_mm": {"var": "y_PD4_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1..P5 与级间 50 欧互连"},
    "w70_mm": {"var": "y_PD4_w_Branch", "unit": "mm", "desc": "70.7 欧四分之一波分支线宽", "role": "independent", "controls": "第一/二两级功分臂宽"},
    "stage1_horiz_mm": {"var": "x_PD4_l_Stage1", "unit": "mm", "desc": "第一级折返支臂水平跨度", "role": "independent", "controls": "Stage1 中心频率与 X 坐标"},
    "stage2_horiz_mm": {"var": "x_PD4_l_Stage2", "unit": "mm", "desc": "第二级折返支臂水平跨度", "role": "independent", "controls": "Stage2 中心频率与输出 X"},
    "arm_y_mm": {"var": "y_PD4_l_ArmY", "unit": "mm", "desc": "功分节支臂半高", "role": "independent", "controls": "两级支臂电长度"},
    "inter_stage_mm": {"var": "x_PD4_l_InterStage", "unit": "mm", "desc": "一级到二级之间 50 欧过渡长", "role": "locked", "controls": "级间隔离净距"},
    "out_feed_mm": {"var": "x_PD4_l_OutFeed", "unit": "mm", "desc": "输出端口 50 欧直段长度", "role": "locked", "controls": "P2..P5 板边引入长度"},
    "res_ohm": {"var": "g_PD4_R_Isolation", "unit": "ohm", "desc": "三颗 0805 隔离电阻阻值", "role": "independent", "controls": "Stage1/2U/2L_Riso"},
}


def wilkinson_1to4_0805_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w70 = p["w70_mm"]
    arm_y = p["arm_y_mm"]
    pad_y = 1.3
    x_s1 = 5.0
    x_f1 = round(x_s1 + p["stage1_horiz_mm"], 6)
    x_fan1 = round(x_f1 + 3.0, 6)
    x_s2 = round(x_fan1 + p["inter_stage_mm"], 6)
    x_f2 = round(x_s2 + p["stage2_horiz_mm"], 6)
    x_fan2 = round(x_f2 + 3.0, 6)
    total_x = round(x_fan2 + p["out_feed_mm"], 6)

    y_stage2_centers = (12.0, -12.0)
    out_ys = (18.0, 6.0, -6.0, -18.0)  # Uniform 12.0 mm SMA pitch!

    polys = [
        # Stage 1 split arms
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, arm_y), (x_f1, arm_y), (x_f1, pad_y)], radius=1.0), w70),
        trace_polygon(fillet_path([(x_s1, 0.0), (x_s1, -arm_y), (x_f1, -arm_y), (x_f1, -pad_y)], radius=1.0), w70),
        # Inter-stage fan-out to y=+/-12.0
        trace_polygon(fillet_path([(x_f1, pad_y), (x_fan1, pad_y), (x_fan1, 12.0), (x_s2, 12.0)], radius=1.0), w50),
        trace_polygon(fillet_path([(x_f1, -pad_y), (x_fan1, -pad_y), (x_fan1, -12.0), (x_s2, -12.0)], radius=1.0), w50),
    ]
    rects = [
        [0.0, round(-0.5 * w50, 6), x_s1, w50],
        # Stage 1 0805 landing pads
        [round(x_f1 - 1.3, 6), round(pad_y - 0.8, 6), 2.6, 1.6],
        [round(x_f1 - 1.3, 6), round(-pad_y - 0.8, 6), 2.6, 1.6],
    ]
    resistors = [
        {
            "name": "Stage1_Riso_0805",
            "package": "0805",
            "param_key": "res_ohm",
            "x0": round(x_f1 - 0.6, 6),
            "y0": -0.6,
            "x1": round(x_f1 + 0.6, 6),
            "y1": 0.6,
            "axis": "Y",
        }
    ]

    for idx_s2, (yc, rname, y_out_hi, y_out_lo) in enumerate(
        [(12.0, "Stage2U_Riso_0805", 18.0, 6.0), (-12.0, "Stage2L_Riso_0805", -6.0, -18.0)]
    ):
        polys.append(trace_polygon(fillet_path([(x_s2, yc), (x_s2, yc + arm_y), (x_f2, yc + arm_y), (x_f2, yc + pad_y)], radius=1.0), w70))
        polys.append(trace_polygon(fillet_path([(x_s2, yc), (x_s2, yc - arm_y), (x_f2, yc - arm_y), (x_f2, yc - pad_y)], radius=1.0), w70))
        polys.append(trace_polygon(fillet_path([(x_f2, yc + pad_y), (x_fan2, yc + pad_y), (x_fan2, y_out_hi), (total_x, y_out_hi)], radius=1.0), w50))
        polys.append(trace_polygon(fillet_path([(x_f2, yc - pad_y), (x_fan2, yc - pad_y), (x_fan2, y_out_lo), (total_x, y_out_lo)], radius=1.0), w50))
        rects.append([round(x_f2 - 1.3, 6), round(yc + pad_y - 0.8, 6), 2.6, 1.6])
        rects.append([round(x_f2 - 1.3, 6), round(yc - pad_y - 0.8, 6), 2.6, 1.6])
        resistors.append(
            {
                "name": rname,
                "package": "0805",
                "param_key": "res_ohm",
                "x0": round(x_f2 - 0.6, 6),
                "y0": round(yc - 0.6, 6),
                "x1": round(x_f2 + 0.6, 6),
                "y1": round(yc + 0.6, 6),
                "axis": "Y",
            }
        )

    return {
        "board_mm": [0.0, -26.0, total_x, 26.0],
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


def evaluate_wilkinson_1to4_v3(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.325, 3.675)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rls, isos, imbs, phs, eils, fl = [], [], [], [], [], []
    for i in sel:
        m = s[i]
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
        rls.append(rl); isos.append(iso); imbs.append(imb); phs.append(dph); eils.append(eil)
        fl.append(float(f[i]))
    defs = [
        ("worst_return_loss_db", min(rls), fl[rls.index(min(rls))], 16.5, "dB", "gte"),
        ("worst_pair_isolation_db", min(isos), fl[isos.index(min(isos))], 20.0, "dB", "gte"),
        ("amplitude_imbalance_db", max(imbs), fl[imbs.index(max(imbs))], 0.30, "dB", "lte"),
        ("phase_imbalance_deg", max(phs), fl[phs.index(max(phs))], 2.5, "deg", "lte"),
        ("excess_insertion_loss_db", max(eils), fl[eils.index(max(eils))], 0.55, "dB", "lte"),
    ]
    return _score_rows(defs, band_ghz)


# ---------------------------------------------------------------------------
# 8. marchand_balun_v3 (3.5 GHz, filleted 12mm SMA output fan-out, dual Phi 0.6mm vias)
# ---------------------------------------------------------------------------
MB_VAR_META = {
    "coupled_len_mm": {"var": "x_MB_l_Coupled", "unit": "mm", "desc": "单节四分之一波耦合区长度", "role": "independent", "controls": "双耦合节总长"},
    "w_coup_mm": {"var": "y_MB_w_Coup", "unit": "mm", "desc": "耦合微带线宽", "role": "independent", "controls": "奇偶模耦合阻抗"},
    "gap_mm": {"var": "y_MB_w_Gap", "unit": "mm", "desc": "耦合线间隙", "role": "independent", "controls": "紧耦合缝隙"},
    "w_qwt_mm": {"var": "y_MB_w_QWT", "unit": "mm", "desc": "输入高阻变换段线宽", "role": "independent", "controls": "输入匹配特性阻抗"},
    "qwt_len_mm": {"var": "x_MB_l_QWT", "unit": "mm", "desc": "输入变换段长度", "role": "independent", "controls": "RL1 匹配居中"},
    "out_sep_mm": {"var": "x_MB_l_OutSep", "unit": "mm", "desc": "差分输出 P2-P3 同边 SMA 间距", "role": "locked", "controls": "P2/P3 X 间距 (12mm)"},
    "w50_mm": {"var": "y_MB_w_Feed", "unit": "mm", "desc": "50 欧馈线宽度", "role": "locked", "controls": "P1/P2/P3 馈线与端口宽"},
}


def marchand_balun_v3_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w_c = p["w_coup_mm"]
    gap = p["gap_mm"]
    in_feed = 4.0
    x_a0 = round(in_feed + p["qwt_len_mm"], 6)
    x_a1 = round(x_a0 + p["coupled_len_mm"], 6)
    mid_gap = 2.4
    x_b0 = round(x_a1 + mid_gap, 6)
    x_b1 = round(x_b0 + p["coupled_len_mm"], 6)
    total_x = round(x_b1 + 5.0, 6)

    y_bal = round(-(0.5 * w_c + gap + 0.5 * w_c), 6)
    via_left_x = round(x_a0 - 0.2, 6)
    via_right_x = round(x_b1 + 0.2, 6)
    via_y = round(y_bal - 0.65, 6)
    via_pad = 1.2

    x_mid = round(0.5 * (x_a1 + x_b0), 6)
    p2_x = round(x_mid - 0.5 * p["out_sep_mm"], 6)
    p3_x = round(x_mid + 0.5 * p["out_sep_mm"], 6)
    y_min = -14.0

    out_p2 = trace_polygon(fillet_path([(x_a1 - 0.8, y_bal), (x_a1 - 0.8, -4.0), (p2_x, -4.0), (p2_x, y_min)], radius=1.0), w50)
    out_p3 = trace_polygon(fillet_path([(x_b0 + 0.8, y_bal), (x_b0 + 0.8, -4.0), (p3_x, -4.0), (p3_x, y_min)], radius=1.0), w50)

    rects = [
        [0.0, round(-0.5 * w50, 6), in_feed, w50],
        [in_feed, round(-0.5 * p["w_qwt_mm"], 6), p["qwt_len_mm"], p["w_qwt_mm"]],
        [x_a0, round(-0.5 * w_c, 6), round(x_b1 - x_a0, 6), w_c],
        [x_a0, round(y_bal - 0.5 * w_c, 6), p["coupled_len_mm"], w_c],
        [x_b0, round(y_bal - 0.5 * w_c, 6), p["coupled_len_mm"], w_c],
        [round(via_left_x - 0.5 * via_pad, 6), round(via_y - 0.5 * via_pad, 6), round(via_pad + 0.2, 6), via_pad],
        [round(via_right_x - 0.5 * via_pad - 0.2, 6), round(via_y - 0.5 * via_pad, 6), round(via_pad + 0.2, 6), via_pad],
    ]
    return {
        "board_mm": [0.0, y_min, total_x, 8.0],
        "rects": rects,
        "polygons": [out_p2, out_p3],
        "vias": [
            {"name": "Via_Left", "x": via_left_x, "y": via_y, "radius": 0.3},
            {"name": "Via_Right", "x": via_right_x, "y": via_y, "radius": 0.3},
        ],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "Y", "x": p2_x, "y": y_min, "width": w50, "role": "balanced_pos"},
            {"name": "P3", "axis": "Y", "x": p3_x, "y": y_min, "width": w50, "role": "balanced_neg"},
        ],
    }


def evaluate_balun_v3(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.4, 3.6)) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    rl_l, imb_l, ph_l, il_l, fl = [], [], [], [], []
    for i in sel:
        m = s[i]
        rl = -20.0 * math.log10(max(abs(m[0, 0]), 1e-15))
        s21, s31 = m[1, 0], m[2, 0]
        imb = abs(20.0 * math.log10(max(abs(s21), 1e-15)) - 20.0 * math.log10(max(abs(s31), 1e-15)))
        dph = abs(((math.degrees(cmath.phase(s21 / s31)) + 180.0) % 360.0) - 180.0)
        ph_err = abs(dph - 180.0)
        il_w = max(-20.0 * math.log10(max(abs(s21), 1e-15)), -20.0 * math.log10(max(abs(s31), 1e-15)))
        rl_l.append(rl); imb_l.append(imb); ph_l.append(ph_err); il_l.append(il_w)
        fl.append(float(f[i]))
    defs = [
        ("return_loss_p1_db", min(rl_l), fl[rl_l.index(min(rl_l))], 11.5, "dB", "gte"),
        ("max_channel_il_db", max(il_l), fl[il_l.index(max(il_l))], 4.0, "dB", "lte"),
        ("amplitude_imbalance_db", max(imb_l), fl[imb_l.index(max(imb_l))], 0.35, "dB", "lte"),
        ("phase_180_error_deg", max(ph_l), fl[ph_l.index(max(ph_l))], 3.0, "deg", "lte"),
    ]
    return _score_rows(defs, band_ghz)


def run_batch2() -> list[dict[str, Any]]:
    results = []

    # 6. wilkinson_unequal_2to1_0805_v3
    uw_cands = [
        {"w50_mm": 1.6, "w_arm2_mm": 1.6, "w_arm3_mm": 0.3, "arm_horiz_mm": 9.4, "arm2_y_mm": 3.8, "arm3_y_mm": 3.8, "w_t2_mm": 2.1, "w_t3_mm": 1.2, "t2_horiz_mm": 7.2, "t3_horiz_mm": 7.5, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 106.0},
        {"w50_mm": 1.6, "w_arm2_mm": 1.6, "w_arm3_mm": 0.3, "arm_horiz_mm": 9.8, "arm2_y_mm": 3.8, "arm3_y_mm": 3.8, "w_t2_mm": 2.1, "w_t3_mm": 1.2, "t2_horiz_mm": 7.4, "t3_horiz_mm": 7.7, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 106.0},
        {"w50_mm": 1.6, "w_arm2_mm": 1.6, "w_arm3_mm": 0.3, "arm_horiz_mm": 9.0, "arm2_y_mm": 3.8, "arm3_y_mm": 3.8, "w_t2_mm": 2.1, "w_t3_mm": 1.2, "t2_horiz_mm": 7.0, "t3_horiz_mm": 7.3, "out_y_mm": 6.0, "feed_len_mm": 5.0, "res_ohm": 106.0},
    ]
    results.append(
        _run_candidates(
            "wilkinson_unequal_2to1_0805_v3", "wilkinson_unequal_2to1", "filleted_0805_wilkinson_2to1_3p5_v3",
            "WilkinsonUnequal_V3", wilkinson_unequal_2to1_0805_v3_layout, WK_UNEQUAL_VAR_META, (3.5, 2.5, 4.5, 401),
            uw_cands, evaluate_unequal_2to1_v3, 3,
        )
    )

    # 7. wilkinson_1to4_0805_v3 (NEW)
    w14_cands = [
        {"w50_mm": 1.6, "w70_mm": 0.9, "stage1_horiz_mm": 9.8, "stage2_horiz_mm": 9.8, "arm_y_mm": 3.8, "inter_stage_mm": 4.0, "out_feed_mm": 5.0, "res_ohm": 100.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "stage1_horiz_mm": 9.4, "stage2_horiz_mm": 9.4, "arm_y_mm": 3.8, "inter_stage_mm": 4.0, "out_feed_mm": 5.0, "res_ohm": 100.0},
        {"w50_mm": 1.6, "w70_mm": 0.9, "stage1_horiz_mm": 9.0, "stage2_horiz_mm": 9.0, "arm_y_mm": 3.8, "inter_stage_mm": 4.0, "out_feed_mm": 5.0, "res_ohm": 100.0},
    ]
    results.append(
        _run_candidates(
            "wilkinson_1to4_0805_v3", "wilkinson_1to4", "corporate_0805_wilkinson_1to4_3p5_v3",
            "Wilkinson1to4_V3", wilkinson_1to4_0805_v3_layout, WK_1TO4_VAR_META, (3.5, 2.5, 4.5, 401),
            w14_cands, evaluate_wilkinson_1to4_v3, 5,
        )
    )

    # 8. marchand_balun_v3 (12mm SMA output pitch)
    mb_cands = [
        {"coupled_len_mm": 12.3, "w_coup_mm": 0.5, "gap_mm": 0.2, "w_qwt_mm": 0.2, "qwt_len_mm": 11.9, "out_sep_mm": 12.0, "w50_mm": 1.6},
        {"coupled_len_mm": 12.3, "w_coup_mm": 0.6, "gap_mm": 0.2, "w_qwt_mm": 0.2, "qwt_len_mm": 11.9, "out_sep_mm": 12.0, "w50_mm": 1.6},
        {"coupled_len_mm": 12.2, "w_coup_mm": 0.5, "gap_mm": 0.2, "w_qwt_mm": 0.2, "qwt_len_mm": 11.8, "out_sep_mm": 12.0, "w50_mm": 1.6},
    ]
    results.append(
        _run_candidates(
            "marchand_balun_v3", "marchand_balun", "planar_marchand_balun_12mm_3p5_v3",
            "MarchandBalun_V3", marchand_balun_v3_layout, MB_VAR_META, (3.5, 2.0, 5.0, 301),
            mb_cands, evaluate_balun_v3, 3,
        )
    )

    return results


if __name__ == "__main__":
    print(json.dumps(run_batch2(), ensure_ascii=False, indent=2))
