"""New Benchmark Reproductions from hub/papers/tools (HFSS 2026.1 / PyAEDT 1.9.0):

12. paper_alazemi_jmw2025_triband_blc_v4:
    A. J. Alazemi & M. A. Koura, "Optimization-Based Design of Multi-Band Branch-Line
    Coupler With Arbitrary and Band-Distinct Power Division Ratios and Phase Differences,"
    IEEE Journal of Microwaves, vol. 5, no. 1, pp. 224-239, Jan. 2025.
    (Tri-band microstrip prototype: 1.5 / 2.4 / 4.2 GHz on 1.524 mm RO4003C)

13. paper_yang_tmtt2025_wr34_fdc_5_4_v4:
    Y. Yang, B. Liu, Q. Wu, and M. Yu, "General Synthesis for Microwave Filters With
    Frequency Linear Dependent Couplings Using Circuit Approach,"
    IEEE Trans. Microw. Theory Techn., vol. 73, no. 1, pp. 286-297, Jan. 2025.
    (25 GHz, 300 MHz BW, 5-pole 4-TZ inline WR34 waveguide filter with off-center screws)
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
from typing import Any

from .common_v4 import _db_arr, _run_candidates_v4, _score_rows, dry_check_layout, longest_contiguous_span
from .parametric_hfss_v4 import SubstrateSpec

RO4003C_ALAZEMI = SubstrateSpec(
    name="RO4003C_Alazemi",
    er=3.54,
    tand=0.003,
    height_mm=1.524,
    copper_thickness_mm=0.035,
    via_diameter_mm=1.5,
)

# ---------------------------------------------------------------------------
# 12. paper_alazemi_jmw2025_triband_blc_v4 (IEEE JMW Jan. 2025 Tri-Band BLC)
# ---------------------------------------------------------------------------
ALAZEMI_TRIBAND_VAR_META = {
    "l1_mm": {"var": "x_ALZ_l_H1", "unit": "mm", "desc": "水平串联臂长度 L1 (论文 11.1 mm)", "role": "independent", "controls": "串联耦合枝节电长度与Zm2"},
    "w1_mm": {"var": "y_ALZ_w_H1", "unit": "mm", "desc": "水平串联臂宽度 w1 (论文 1.0 mm)", "role": "independent", "controls": "串联高阻臂特性阻抗Zm2=91.6 ohm"},
    "l2_mm": {"var": "y_ALZ_l_V2", "unit": "mm", "desc": "垂直并联臂间距 L2 (论文 8.2 mm)", "role": "independent", "controls": "并联分支电长度与Zm1"},
    "w2_mm": {"var": "x_ALZ_w_V2", "unit": "mm", "desc": "垂直并联臂宽度 w2 (论文 3.4 mm)", "role": "independent", "controls": "并联臂特性阻抗Zm1=49 ohm"},
    "lf_mm": {"var": "x_ALZ_l_Feed50", "unit": "mm", "desc": "50欧端口馈线长 Lf (论文 36.0 mm)", "role": "locked", "controls": "P1..P4板边引出长度"},
    "wf_mm": {"var": "y_ALZ_w_Feed50", "unit": "mm", "desc": "50欧线宽与缓冲器统一线宽 wf (论文 3.4 mm)", "role": "locked", "controls": "50 ohm特性阻抗"},
    "l3_mm": {"var": "y_ALZ_l_L3", "unit": "mm", "desc": "左端缓冲器第1段纵长 L3 (论文 6.7 mm)", "role": "independent", "controls": "Bt1 4.2 GHz阻抗匹配相位"},
    "l4_mm": {"var": "y_ALZ_l_L4", "unit": "mm", "desc": "右端缓冲器第1段纵长 L4 (论文 2.47 mm)", "role": "independent", "controls": "Bt2 4.2 GHz阻抗匹配相位"},
    "l5_mm": {"var": "x_ALZ_l_L5", "unit": "mm", "desc": "左端缓冲器第1开路支节长 L5 (论文 9.4 mm)", "role": "independent", "controls": "Bt1 4.2 GHz串联谐振极点"},
    "l6_mm": {"var": "x_ALZ_l_L6", "unit": "mm", "desc": "右端缓冲器第1开路支节长 L6 (论文 9.4 mm)", "role": "independent", "controls": "Bt2 4.2 GHz串联谐振极点"},
    "l7_mm": {"var": "y_ALZ_l_L7", "unit": "mm", "desc": "左端缓冲器第2段纵长 L7 (论文 6.2 mm)", "role": "independent", "controls": "Bt1 2.4 GHz串联段电长度"},
    "l8_mm": {"var": "y_ALZ_l_L8", "unit": "mm", "desc": "右端缓冲器第2段纵长 L8 (论文 11.3 mm)", "role": "independent", "controls": "Bt2 2.4 GHz串联段电长度"},
    "l9_mm": {"var": "x_ALZ_l_L9", "unit": "mm", "desc": "左端缓冲器第2开路支节长 L9 (论文 18.5 mm)", "role": "independent", "controls": "Bt1 2.4 GHz串联谐振极点"},
    "l10_mm": {"var": "x_ALZ_l_L10", "unit": "mm", "desc": "右端缓冲器第2开路支节长 L10 (论文 18.5 mm)", "role": "independent", "controls": "Bt2 2.4 GHz串联谐振极点"},
    "l11_mm": {"var": "y_ALZ_l_L11", "unit": "mm", "desc": "左端缓冲器末端短路支节总长 L11 (论文 8.9 mm)", "role": "independent", "controls": "Bt1 1.5 GHz短路电纳"},
    "l12_mm": {"var": "y_ALZ_l_L12", "unit": "mm", "desc": "右端缓冲器末端短路支节总长 L12 (论文 9.2 mm)", "role": "independent", "controls": "Bt2 1.5 GHz短路电纳"},
    "via_pad_mm": {"var": "y_ALZ_l_ViaPad", "unit": "mm", "desc": "短路过孔中心距铜箔末端的内缩量 (Fig.8 实测 ~1.6 mm)", "role": "locked", "controls": "直径1.5 mm过孔至末端焊盘中心距"},
}

ALAZEMI_TRIBAND_PAPER_CAND = {
    "l1_mm": 11.1,
    "w1_mm": 1.0,
    "l2_mm": 8.2,
    "w2_mm": 3.4,
    "lf_mm": 36.0,
    "wf_mm": 3.4,
    "l3_mm": 6.7,
    "l4_mm": 2.47,
    "l5_mm": 9.4,
    "l6_mm": 9.4,
    "l7_mm": 6.2,
    "l8_mm": 11.3,
    "l9_mm": 18.5,
    "l10_mm": 18.5,
    "l11_mm": 8.9,
    "l12_mm": 9.2,
    "via_pad_mm": 1.6,
}


def alazemi_triband_layout(p: dict[str, float]) -> dict[str, Any]:
    """Build planar layout for Alazemi & Koura IEEE JMW 2025 tri-band BLC (Fig. 8)."""
    l1 = float(p["l1_mm"])
    w1 = float(p["w1_mm"])
    l2 = float(p["l2_mm"])
    w2 = float(p["w2_mm"])
    lf = float(p["lf_mm"])
    wf = float(p["wf_mm"])
    l3, l4 = float(p["l3_mm"]), float(p["l4_mm"])
    l5, l6 = float(p["l5_mm"]), float(p["l6_mm"])
    l7, l8 = float(p["l7_mm"]), float(p["l8_mm"])
    l9, l10 = float(p["l9_mm"]), float(p["l10_mm"])
    l11, l12 = float(p["l11_mm"]), float(p["l12_mm"])
    via_pad = float(p["via_pad_mm"])

    ov = 0.2  # manifold overlap into junctions
    hx_in = 0.5 * l1
    x_out_l = -hx_in - w2
    x_out_r = hx_in + w2
    x_c_l = -hx_in - 0.5 * w2
    x_c_r = hx_in + 0.5 * w2
    x_min = x_out_l - lf
    x_max = x_out_r + lf

    y_port = 0.5 * l2 + 0.5 * wf
    y_base = 0.5 * l2 + wf

    rects: list[list[float]] = [
        # Core vertical branches (left & right, full height across ports)
        [x_out_l, -y_base, w2, 2.0 * y_base],
        [hx_in, -y_base, w2, 2.0 * y_base],
        # Core horizontal branches (top & bottom, outer edges flush with +/-y_base per Fig. 8 photo)
        [-hx_in - ov, y_base - w1, l1 + 2.0 * ov, w1],
        [-hx_in - ov, -y_base, l1 + 2.0 * ov, w1],
        # 50-ohm port feeds: P1 (top-left), P2 (top-right), P3 (bot-right), P4 (bot-left)
        [x_min, y_port - 0.5 * wf, lf + ov, wf],
        [x_out_r - ov, y_port - 0.5 * wf, lf + ov, wf],
        [x_out_r - ov, -y_port - 0.5 * wf, lf + ov, wf],
        [x_min, -y_port - 0.5 * wf, lf + ov, wf],
    ]

    vias: list[dict[str, Any]] = []
    # Four symmetric impedance buffers (top-left, bot-left, top-right, bot-right)
    # Left uses (l3, l5, l7, l9, l11) with open stubs pointing -X; Right uses (l4, l6, l8, l10, l12) pointing +X.
    # Per Fig. 8 photo, L11/L12 extend to the outer copper tip and the 1.5 mm GND via sits via_pad inward from the tip.
    buf_specs = [
        ("L", +1.0, x_out_l, x_c_l, l3, l5, l7, l9, l11),
        ("L", -1.0, x_out_l, x_c_l, l3, l5, l7, l9, l11),
        ("R", +1.0, x_out_r, x_c_r, l4, l6, l8, l10, l12),
        ("R", -1.0, x_out_r, x_c_r, l4, l6, l8, l10, l12),
    ]
    y_ends: list[float] = []
    for tag, sgn, x_outer, x_ctr, ls1, lo1, ls2, lo2, lsh in buf_specs:
        total_len = ls1 + wf + ls2 + wf + lsh + ov
        x_tr = x_ctr - 0.5 * wf
        if sgn > 0:
            rects.append([x_tr, y_base - ov, wf, total_len])
            y_s1 = y_base + ls1
            y_s2 = y_base + ls1 + wf + ls2
            y_via = y_base + ls1 + 2.0 * wf + ls2 + lsh - via_pad
        else:
            y_end = -y_base - (ls1 + 2.0 * wf + ls2 + lsh)
            rects.append([x_tr, y_end, wf, total_len])
            y_s1 = -y_base - ls1 - wf
            y_s2 = -y_base - ls1 - wf - ls2 - wf
            y_via = -y_base - ls1 - 2.0 * wf - ls2 - lsh + via_pad
        y_ends.append(y_base + ls1 + 2.0 * wf + ls2 + lsh)

        # Open stub 1 & 2 extending outward by lo1 / lo2 from the outer edge of the buffer trunk
        # (trunk outer edge is x_ctr +/- 0.5*wf; for L, x_tr = x_out_l since wf == w2, keep generic via x_ctr)
        if tag == "L":
            rects.append([x_ctr - 0.5 * wf - lo1, y_s1, lo1 + ov, wf])
            rects.append([x_ctr - 0.5 * wf - lo2, y_s2, lo2 + ov, wf])
        else:
            rects.append([x_ctr + 0.5 * wf - ov, y_s1, lo1 + ov, wf])
            rects.append([x_ctr + 0.5 * wf - ov, y_s2, lo2 + ov, wf])

        v_name = f"Via_{tag}_{'T' if sgn > 0 else 'B'}"
        vias.append({"name": v_name, "x": x_ctr, "y": y_via, "radius": 0.75})

    y_board_half = max(y_ends) + 6.0
    return {
        "board_mm": [x_min, -y_board_half, x_max, y_board_half],
        "rects": rects,
        "polygons": [],
        "vias": vias,
        "resistors": [],
        "mesh_boxes": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": y_port, "width": wf, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": y_port, "width": wf, "role": "isolated"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -y_port, "width": wf, "role": "output_s31"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -y_port, "width": wf, "role": "output_s41"},
        ],
    }


def _nearest_phase_diff_deg(s41: complex, s31: complex, target_deg: float) -> float:
    raw = math.degrees(cmath.phase(s41) - cmath.phase(s31))
    # Wrap raw + 360*k closest to target_deg
    best = raw
    best_err = abs(raw - target_deg)
    for k in range(-3, 4):
        cand = raw + 360.0 * k
        err = abs(cand - target_deg)
        if err < best_err:
            best = cand
            best_err = err
    return float(best)


def evaluate_alazemi_triband_2025(ts: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 3-band arbitrary PDR & phase coupler against Alazemi 2025 Table 1/2."""
    f = [float(x) for x in ts["freqs_ghz"]]
    s = ts["S"]
    s11_db = _db_arr(s[:, 0, 0])
    s21_db = _db_arr(s[:, 1, 0])
    s31_db = _db_arr(s[:, 2, 0])
    s41_db = _db_arr(s[:, 3, 0])

    # Targets from Table 1: (freq_ghz, Kd_dB, Psi_d_deg)
    bands = [
        (1.50, 0.00, 90.0),
        (2.40, 1.76, 100.0),
        (4.20, 6.02, 60.0),
    ]
    defs: list[tuple[str, float, float, float, str, str]] = []
    band_report: list[dict[str, Any]] = []
    for f_tgt, kd_tgt, psi_tgt in bands:
        idx = min(range(len(f)), key=lambda i: abs(f[i] - f_tgt))
        fi = f[idx]
        kr_db = s41_db[idx] - s31_db[idx]
        psi_r = _nearest_phase_diff_deg(s[idx, 3, 0], s[idx, 2, 0], psi_tgt)
        kr_err = abs(kr_db - kd_tgt)
        psi_err = abs(psi_r - psi_tgt)
        tag = f"{f_tgt:.1f}g".replace(".", "p")
        defs.extend(
            [
                (f"s11_{tag}_db", s11_db[idx], fi, -11.0, "dB", "lte"),
                (f"s21_{tag}_db", s21_db[idx], fi, -11.0, "dB", "lte"),
                (f"kr_err_{tag}_db", kr_err, fi, 1.0, "dB", "lte"),
                (f"phase_err_{tag}_deg", psi_err, fi, 8.0, "deg", "lte"),
            ]
        )
        band_report.append(
            {
                "freq_ghz": round(fi, 4),
                "s11_db": round(s11_db[idx], 3),
                "s21_db": round(s21_db[idx], 3),
                "s31_db": round(s31_db[idx], 3),
                "s41_db": round(s41_db[idx], 3),
                "kr_db": round(kr_db, 3),
                "kd_target_db": kd_tgt,
                "psi_r_deg": round(psi_r, 3),
                "psi_d_target_deg": psi_tgt,
            }
        )

    # Also find actual local S11 minima around each nominal band for diagnostic clarity
    minima = [
        (round(f[i], 3), round(s11_db[i], 2))
        for i in range(1, len(f) - 1)
        if s11_db[i] < s11_db[i - 1] and s11_db[i] <= s11_db[i + 1] and s11_db[i] < -8.0
    ]
    res = _score_rows(defs, (1.50, 4.20))
    res["extra"] = {
        "paper": "A. J. Alazemi & M. A. Koura, IEEE JMW 5(1), Jan. 2025 (DOI: 10.1109/JMW.2024.3506603)",
        "band_summary": band_report,
        "s11_local_minima_ghz_db": minima,
    }
    return res


def run_batch4_dry_check() -> list[dict[str, Any]]:
    alz = alazemi_triband_layout(ALAZEMI_TRIBAND_PAPER_CAND)
    p = YANG_WR34_PAPER_CAND
    a_half = 0.5 * float(p["a_mm"])
    r_pin = 0.5 * float(p["d_pin_mm"])
    r_scr = 0.5 * float(p["d_screw_mm"])
    posts = [
        ("K01", float(p["l_io_mm"]), float(p["off_01_mm"]), r_pin, float(p["b_mm"])),
        ("K12", float(p["l_io_mm"]) + float(p["lc1_mm"]), float(p["off_12_mm"]), r_scr, float(p["h_12_mm"])),
        ("K23", float(p["l_io_mm"]) + float(p["lc1_mm"]) + float(p["lc2_mm"]), float(p["off_23_mm"]), r_scr, float(p["h_23_mm"])),
        ("K34", float(p["l_io_mm"]) + float(p["lc1_mm"]) + float(p["lc2_mm"]) + float(p["lc3_mm"]), float(p["off_34_mm"]), r_scr, float(p["h_34_mm"])),
        ("K45", float(p["l_io_mm"]) + float(p["lc1_mm"]) + float(p["lc2_mm"]) + float(p["lc3_mm"]) + float(p["lc4_mm"]), float(p["off_45_mm"]), r_scr, float(p["h_45_mm"])),
        ("K5L", float(p["l_io_mm"]) + float(p["lc1_mm"]) + float(p["lc2_mm"]) + float(p["lc3_mm"]) + float(p["lc4_mm"]) + float(p["lc5_mm"]), float(p["off_5l_mm"]), r_pin, float(p["b_mm"])),
    ]
    for name, _, off, rad, h in posts:
        if off + rad >= a_half or off - rad <= -a_half:
            raise ValueError(f"WR34 post {name} intersects sidewall: off={off}, r={rad}, a/2={a_half}")
        if h <= 0 or h > float(p["b_mm"]) + 1e-6:
            raise ValueError(f"WR34 post {name} invalid height {h} vs b={p['b_mm']}")
    return [
        dry_check_layout(alz, expect_connected=True, expected_islands=1, case_id="paper_alazemi_jmw2025_triband_blc_v4"),
        {
            "case_id": "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
            "total_length_mm": round(2.0 * float(p["l_io_mm"]) + sum(float(p[f"lc{i}_mm"]) for i in range(1, 6)), 3),
            "post_count": len(posts),
            "ok": True,
        },
    ]


# ---------------------------------------------------------------------------
# 13. paper_yang_tmtt2025_wr34_fdc_5_4_v4 (IEEE TMTT Jan. 2025 WR34 5-4 FDC Filter)
# ---------------------------------------------------------------------------
WR34_VACUUM_SUB = SubstrateSpec(
    name="WR34_Vacuum",
    er=1.0,
    tand=0.0,
    height_mm=4.318,
    copper_thickness_mm=0.035,
    via_diameter_mm=1.0,
)

YANG_WR34_VAR_META = {
    "a_mm": {"var": "y_YANG_w_WR34_a", "unit": "mm", "desc": "WR34宽边尺寸 a (8.636 mm)", "role": "locked", "controls": "TE10截止频率 17.36 GHz"},
    "b_mm": {"var": "z_YANG_h_WR34_b", "unit": "mm", "desc": "WR34窄边尺寸 b (4.318 mm)", "role": "locked", "controls": "波导高度与I/O定位销高度"},
    "l_io_mm": {"var": "x_YANG_l_IO", "unit": "mm", "desc": "输入输出波导过渡段长 (10.0 mm)", "role": "locked", "controls": "P1/P2波端口至K01/K5L距离"},
    "d_screw_mm": {"var": "x_YANG_d_Screw", "unit": "mm", "desc": "偏心耦合螺钉直径 (论文p.291: 1.2 mm)", "role": "locked", "controls": "K12..K45 FDC谐振耦合"},
    "d_pin_mm": {"var": "x_YANG_d_Pin", "unit": "mm", "desc": "满高I/O定位销直径 (单柱校准 0.985 mm)", "role": "locked", "controls": "K01=K5L=0.3349耦合强度"},
    "off_01_mm": {"var": "y_YANG_y_Off01", "unit": "mm", "desc": "K01定位销偏心距 (Table V: 1.37 mm)", "role": "independent", "controls": "输入外部Q与加载相位"},
    "off_12_mm": {"var": "y_YANG_y_Off12", "unit": "mm", "desc": "K12偏心螺钉偏移 (Table V: 2.94 mm)", "role": "independent", "controls": "K12耦合斜率与-j3零点"},
    "off_23_mm": {"var": "y_YANG_y_Off23", "unit": "mm", "desc": "K23偏心螺钉偏移 (Table V: 3.21 mm)", "role": "independent", "controls": "K23耦合斜率与-j2零点"},
    "off_34_mm": {"var": "y_YANG_y_Off34", "unit": "mm", "desc": "K34偏心螺钉偏移 (Table V: 3.02 mm)", "role": "independent", "controls": "K34耦合斜率与+j2零点"},
    "off_45_mm": {"var": "y_YANG_y_Off45", "unit": "mm", "desc": "K45偏心螺钉偏移 (Table V: 2.80 mm)", "role": "independent", "controls": "K45耦合斜率与+j3零点"},
    "off_5l_mm": {"var": "y_YANG_y_Off5L", "unit": "mm", "desc": "K5L定位销偏心距 (Table V: 1.37 mm)", "role": "independent", "controls": "输出外部Q与加载相位"},
    "h_12_mm": {"var": "z_YANG_h_Screw12", "unit": "mm", "desc": "K12偏心螺钉插入高度 (Table V: 2.446 mm)", "role": "independent", "controls": "下阻带TZ (-j3)频率位置"},
    "h_23_mm": {"var": "z_YANG_h_Screw23", "unit": "mm", "desc": "K23偏心螺钉插入高度 (Table V: 2.454 mm)", "role": "independent", "controls": "下阻带TZ (-j2)频率位置"},
    "h_34_mm": {"var": "z_YANG_h_Screw34", "unit": "mm", "desc": "K34偏心螺钉插入高度 (Table V: 2.345 mm)", "role": "independent", "controls": "上阻带TZ (+j2)频率位置"},
    "h_45_mm": {"var": "z_YANG_h_Screw45", "unit": "mm", "desc": "K45偏心螺钉插入高度 (Table V: 2.321 mm)", "role": "independent", "controls": "上阻带TZ (+j3)频率位置"},
    "lc1_mm": {"var": "x_YANG_l_Cav1", "unit": "mm", "desc": "第1谐振腔长 Lc1 (Table V: 15.816 mm)", "role": "independent", "controls": "腔1 TE102谐振频率"},
    "lc2_mm": {"var": "x_YANG_l_Cav2", "unit": "mm", "desc": "第2谐振腔长 Lc2 (Table V: 16.421 mm)", "role": "independent", "controls": "腔2 TE102谐振频率"},
    "lc3_mm": {"var": "x_YANG_l_Cav3", "unit": "mm", "desc": "第3谐振腔长 Lc3 (Table V: 16.744 mm)", "role": "independent", "controls": "腔3 TE102谐振频率"},
    "lc4_mm": {"var": "x_YANG_l_Cav4", "unit": "mm", "desc": "第4谐振腔长 Lc4 (Table V: 17.067 mm)", "role": "independent", "controls": "腔4 TE102谐振频率"},
    "lc5_mm": {"var": "x_YANG_l_Cav5", "unit": "mm", "desc": "第5谐振腔长 Lc5 (Table V: 16.129 mm)", "role": "independent", "controls": "腔5 TE102谐振频率"},
}

YANG_WR34_PAPER_CAND = {
    "a_mm": 8.636,
    "b_mm": 4.318,
    "l_io_mm": 10.0,
    "d_screw_mm": 1.2,
    "d_pin_mm": 0.985,
    "off_01_mm": 1.37,
    "off_12_mm": 2.94,
    "off_23_mm": 3.21,
    "off_34_mm": 3.02,
    "off_45_mm": 2.80,
    "off_5l_mm": 1.37,
    "h_12_mm": 2.446,
    "h_23_mm": 2.454,
    "h_34_mm": 2.345,
    "h_45_mm": 2.321,
    "lc1_mm": 15.816,
    "lc2_mm": 16.421,
    "lc3_mm": 16.744,
    "lc4_mm": 17.067,
    "lc5_mm": 16.129,
}


def yang_wr34_fdc_5_4_custom_3d_builder(
    app: Any,
    params: dict[str, Any],
    var_meta: dict[str, Any],
    substrate: SubstrateSpec,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Build 3D parametric WR34 5-pole 4-TZ FDC waveguide filter (Yang et al., IEEE TMTT 2025)."""
    m = app.modeler
    va = var_meta["a_mm"]["var"]
    vb = var_meta["b_mm"]["var"]
    vl_io = var_meta["l_io_mm"]["var"]
    vd_screw = var_meta["d_screw_mm"]["var"]
    vd_pin = var_meta["d_pin_mm"]["var"]
    vlc = [var_meta[f"lc{i}_mm"]["var"] for i in range(1, 6)]

    l_tot_expr = f"2*({vl_io})+" + "+".join(vlc)
    a_val = float(params["a_mm"])
    b_val = float(params["b_mm"])
    l_tot_val = 2.0 * float(params["l_io_mm"]) + sum(float(params[f"lc{i}_mm"]) for i in range(1, 6))

    wg = m.create_box(
        ["0mm", f"-({va})/2", "0mm"],
        [l_tot_expr, va, vb],
        name="WaveguideAir",
        material="vacuum",
    )
    if not wg:
        raise RuntimeError("Failed to create WR34 WaveguideAir box")
    wg = m[wg.name]
    wg.color = (160, 210, 255)
    wg.transparency = 0.75

    # Six cylindrical posts along Z: two full-height I/O dowel pins + four off-center FDC screws
    post_specs = [
        ("Post_K01", vl_io, float(params["l_io_mm"]), "off_01_mm", vd_pin, vb, False),
        ("Screw_K12", f"{vl_io}+{vlc[0]}", float(params["l_io_mm"]) + float(params["lc1_mm"]), "off_12_mm", vd_screw, var_meta["h_12_mm"]["var"], True),
        ("Screw_K23", f"{vl_io}+{vlc[0]}+{vlc[1]}", float(params["l_io_mm"]) + float(params["lc1_mm"]) + float(params["lc2_mm"]), "off_23_mm", vd_screw, var_meta["h_23_mm"]["var"], True),
        ("Screw_K34", f"{vl_io}+{vlc[0]}+{vlc[1]}+{vlc[2]}", float(params["l_io_mm"]) + float(params["lc1_mm"]) + float(params["lc2_mm"]) + float(params["lc3_mm"]), "off_34_mm", vd_screw, var_meta["h_34_mm"]["var"], True),
        ("Screw_K45", f"{vl_io}+{vlc[0]}+{vlc[1]}+{vlc[2]}+{vlc[3]}", float(params["l_io_mm"]) + float(params["lc1_mm"]) + float(params["lc2_mm"]) + float(params["lc3_mm"]) + float(params["lc4_mm"]), "off_45_mm", vd_screw, var_meta["h_45_mm"]["var"], True),
        ("Post_K5L", f"{vl_io}+" + "+".join(vlc), l_tot_val - float(params["l_io_mm"]), "off_5l_mm", vd_pin, vb, False),
    ]
    post_names: list[str] = []
    mesh_boxes: list[dict[str, Any]] = []
    for pname, x_expr, x_val, off_key, diam_var, h_expr, is_screw in post_specs:
        cyl = m.create_cylinder(
            "Z",
            [x_expr, var_meta[off_key]["var"], "0mm"],
            f"({diam_var})/2",
            h_expr,
            name=pname,
            material="vacuum",
        )
        if not cyl:
            raise RuntimeError(f"Failed to create cylinder {pname}")
        post_names.append(cyl.name)
        if is_screw:
            off_val = float(params[off_key])
            h_key = f"h_{pname.split('_K')[1]}_mm"
            h_val = float(params[h_key])
            mesh_boxes.append(
                {
                    "name": f"Mesh_{pname}",
                    "x0": round(x_val - 1.4, 4),
                    "y0": round(off_val - 1.4, 4),
                    "z0": -0.1,
                    "dx": 2.8,
                    "dy": 2.8,
                    "dz": round(h_val + 1.0, 4),
                    "max_length_mm": 0.45,
                    "maximum_elements": 40000,
                }
            )

    if not m.subtract(wg.name, post_names, keep_originals=False):
        raise RuntimeError("Failed to subtract WR34 posts/screws from WaveguideAir")

    wg = m[wg.name]
    f_p1 = min(wg.faces, key=lambda fc: fc.center[0])
    f_p2 = max(wg.faces, key=lambda fc: fc.center[0])
    wp1 = app.wave_port(
        f_p1,
        integration_line=[[0.0, 0.0, 0.0], [0.0, 0.0, b_val]],
        modes=1,
        name="P1",
        renormalize=False,
    )
    wp2 = app.wave_port(
        f_p2,
        integration_line=[[l_tot_val, 0.0, 0.0], [l_tot_val, 0.0, b_val]],
        modes=1,
        name="P2",
        renormalize=False,
    )
    if not wp1 or not wp2:
        raise RuntimeError("Failed to assign WR34 WavePorts P1/P2")

    return {
        "board_mm": [0.0, -0.5 * a_val, l_tot_val, 0.5 * a_val],
        "ports": {
            "P1": {"axis": "X", "type": "WavePort", "x_mm": 0.0, "y_mm": 0.0, "a_mm": a_val, "b_mm": b_val, "renormalize": False},
            "P2": {"axis": "X", "type": "WavePort", "x_mm": round(l_tot_val, 4), "y_mm": 0.0, "a_mm": a_val, "b_mm": b_val, "renormalize": False},
        },
        "airbox_extents_mm": [0.0, -0.5 * a_val, 0.0, l_tot_val, 0.5 * a_val, b_val],
        "copper_volume_check": {"custom_3d": True, "waveguide_cavity": True, "passed": True},
        "mesh_boxes": mesh_boxes,
    }


def evaluate_yang_wr34_fdc_2025(ts: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 25 GHz 5-pole 4-TZ WR34 FDC waveguide filter against Yang et al. TMTT 2025 Fig. 14."""
    f = [float(x) for x in ts["freqs_ghz"]]
    s = ts["S"]
    s11_db = _db_arr(s[:, 0, 0])
    s21_db = _db_arr(s[:, 1, 0])

    pb_idx = [i for i, fv in enumerate(f) if 24.85 - 1e-7 <= fv <= 25.15 + 1e-7]
    sb_lo_idx = [i for i, fv in enumerate(f) if 24.00 - 1e-7 <= fv <= 24.65 + 1e-7]
    sb_hi_idx = [i for i, fv in enumerate(f) if 25.35 - 1e-7 <= fv <= 26.00 + 1e-7]
    sb_all_idx = sb_lo_idx + sb_hi_idx

    i_pb_rl = max(pb_idx, key=lambda i: s11_db[i])
    i_pb_il = min(pb_idx, key=lambda i: s21_db[i])
    i_sb_rej = max(sb_all_idx, key=lambda i: s21_db[i])

    # Local minima in |S21| representing transmission zeros (< -40 dB)
    tz_lo = [
        (round(f[i], 4), round(s21_db[i], 2))
        for i in range(1, len(f) - 1)
        if 24.30 <= f[i] <= 24.80 and s21_db[i] < s21_db[i - 1] and s21_db[i] <= s21_db[i + 1] and s21_db[i] < -40.0
    ]
    tz_hi = [
        (round(f[i], 4), round(s21_db[i], 2))
        for i in range(1, len(f) - 1)
        if 25.20 <= f[i] <= 25.70 and s21_db[i] < s21_db[i - 1] and s21_db[i] <= s21_db[i + 1] and s21_db[i] < -40.0
    ]

    # 3 dB bandwidth around 25 GHz
    # Longest contiguous run only; separate passing intervals are not merged.
    bw3_win = [i for i in range(len(f)) if 24.5 <= f[i] <= 25.5]
    bw3_mhz = 1000.0 * longest_contiguous_span([f[i] for i in bw3_win], [s21_db[i] >= -3.0 for i in bw3_win])[0]

    # Reflection poles inside 24.75..25.25 GHz
    r_poles = [
        (round(f[i], 4), round(s11_db[i], 2))
        for i in range(1, len(f) - 1)
        if 24.75 <= f[i] <= 25.25 and s11_db[i] < s11_db[i - 1] and s11_db[i] <= s11_db[i + 1] and s11_db[i] < -10.0
    ]

    defs = [
        ("passband_worst_s11_db", s11_db[i_pb_rl], f[i_pb_rl], -15.0, "dB", "lte"),
        ("passband_worst_s21_db", s21_db[i_pb_il], f[i_pb_il], -1.0, "dB", "gte"),
        ("lower_tz_count", float(len(tz_lo)), 24.55, 2.0, "count", "gte"),
        ("upper_tz_count", float(len(tz_hi)), 25.45, 2.0, "count", "gte"),
        ("stopband_worst_s21_db", s21_db[i_sb_rej], f[i_sb_rej], -35.0, "dB", "lte"),
    ]
    res = _score_rows(defs, (24.85, 25.15))
    res["extra"] = {
        "paper": "Y. Yang, B. Liu, Q. Wu, and M. Yu, IEEE TMTT 73(1), Jan. 2025 (DOI: 10.1109/TMTT.2024.3461211)",
        "lower_tz_ghz_db": tz_lo,
        "upper_tz_ghz_db": tz_hi,
        "reflection_poles_ghz_db": r_poles,
        "bw_3db_mhz": round(bw3_mhz, 2),
        "center_25g_s11_db": round(s11_db[min(range(len(f)), key=lambda i: abs(f[i] - 25.0))], 2),
        "center_25g_s21_db": round(s21_db[min(range(len(f)), key=lambda i: abs(f[i] - 25.0))], 4),
    }
    return res


def solve_yang_wr34_fdc(force_resolve: bool = False) -> dict[str, Any]:
    return _run_candidates_v4(
        "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
        "paper_repro_wr34_fdc_waveguide_filter",
        "yang_tmtt2025_wr34_fdc_5_4_v4",
        "Yang2025_WR34_FDC54_V4",
        None,
        YANG_WR34_VAR_META,
        (25.0, 24.0, 26.0, 401),
        [YANG_WR34_PAPER_CAND],
        evaluate_yang_wr34_fdc_2025,
        2,
        substrate=WR34_VACUUM_SUB,
        grid_mm=None,
        max_delta_s=0.01,
        max_passes=24,
        adaptive_freqs_ghz=[24.85, 25.00, 25.15],
        custom_3d_builder=yang_wr34_fdc_5_4_custom_3d_builder,
        touchstone_renormalize=False,
        force_resolve=force_resolve,
    )


def solve_alazemi_triband(force_resolve: bool = False) -> dict[str, Any]:
    return _run_candidates_v4(
        "paper_alazemi_jmw2025_triband_blc_v4",
        "paper_repro_triband_arbitrary_blc",
        "alazemi_jmw2025_triband_blc_v4",
        "Alazemi2025_TriBLC_V4",
        alazemi_triband_layout,
        ALAZEMI_TRIBAND_VAR_META,
        (2.4, 1.0, 5.0, 401),
        [ALAZEMI_TRIBAND_PAPER_CAND],
        evaluate_alazemi_triband_2025,
        4,
        substrate=RO4003C_ALAZEMI,
        grid_mm=None,
        max_delta_s=0.015,
        adaptive_freqs_ghz=[1.50, 4.20],
        airbox_margin_xy_mm=20.0,
        airbox_margin_z_mm=20.0,
        force_resolve=force_resolve,
    )


if __name__ == "__main__":
    print(json.dumps(run_batch4_dry_check(), ensure_ascii=False, indent=2))
