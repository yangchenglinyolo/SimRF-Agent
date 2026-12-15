"""Wave 1B (3.5 GHz couplers + 0805 Wilkinson): locked 50-ohm feeds, 0805 SMD footprint, unified ports."""

from __future__ import annotations

import json
import math
from typing import Any

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline
from rf_agent.evidence_reliability import parse_touchstone
from src.emdesignarena.metrics import Dataset, SPoint, db20
from tools.hfss import hfss_common as hf

from .hfss_planar_v2 import ARCHIVE_V2, build_and_solve_planar


def evaluate_wilkinson_v2(
    ts: dict[str, Any],
    *,
    band_ghz: tuple[float, float] = (3.325, 3.675),
    split_ratio_target_db: float = 0.0,
) -> dict[str, Any]:
    """Evaluate 3-port Wilkinson/Gysel divider on normalized acceptance metrics."""
    freqs = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, f in enumerate(freqs) if lo - 1e-7 <= f <= hi + 1e-7]
    if len(sel) < 5:
        raise ValueError(f"Fewer than 5 points in band {band_ghz}")

    def _mag_db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    rl1_list, rl2_list, rl3_list, iso_list, imb_list, eil_list, sdiff_list, tot_p_list = (
        [] for _ in range(8)
    )
    f_sel = [float(freqs[i]) for i in sel]
    for i in sel:
        mat = s[i]
        rl1 = -_mag_db(mat[0, 0])
        rl2 = -_mag_db(mat[1, 1])
        rl3 = -_mag_db(mat[2, 2])
        iso = -_mag_db(mat[1, 2])
        s21_db = _mag_db(mat[1, 0])
        s31_db = _mag_db(mat[2, 0])
        p_sum = abs(mat[1, 0]) ** 2 + abs(mat[2, 0]) ** 2
        rl1_list.append(rl1)
        rl2_list.append(rl2)
        rl3_list.append(rl3)
        iso_list.append(iso)
        imb_list.append(abs(s21_db - s31_db))
        eil_list.append(-10.0 * math.log10(max(p_sum, 1e-15)))
        sdiff_list.append(abs((s21_db - s31_db) - split_ratio_target_db))
        tot_p_list.append(p_sum)

    worst_rl_i = min(range(len(sel)), key=lambda k: min(rl1_list[k], rl2_list[k], rl3_list[k]))
    worst_rl = min(rl1_list[worst_rl_i], rl2_list[worst_rl_i], rl3_list[worst_rl_i])
    worst_iso_i = min(range(len(sel)), key=iso_list.__getitem__)
    worst_imb_i = max(range(len(sel)), key=imb_list.__getitem__)
    worst_eil_i = max(range(len(sel)), key=eil_list.__getitem__)
    worst_sdiff_i = max(range(len(sel)), key=sdiff_list.__getitem__)

    if abs(split_ratio_target_db) < 1e-6:
        defs = [
            ("worst_return_loss_db", worst_rl, f_sel[worst_rl_i], 15.0, "dB", "gte"),
            ("isolation_s23_db", iso_list[worst_iso_i], f_sel[worst_iso_i], 15.0, "dB", "gte"),
            ("amplitude_imbalance_db", imb_list[worst_imb_i], f_sel[worst_imb_i], 0.5, "dB", "lte"),
            ("excess_insertion_loss_db", eil_list[worst_eil_i], f_sel[worst_eil_i], 0.6, "dB", "lte"),
        ]
    else:
        # Unequal divider (e.g., 2:1 -> 3.0103 dB)
        min_p_i = min(range(len(sel)), key=tot_p_list.__getitem__)
        defs = [
            ("worst_return_loss_db", worst_rl, f_sel[worst_rl_i], 12.0, "dB", "gte"),
            ("isolation_s23_db", iso_list[worst_iso_i], f_sel[worst_iso_i], 15.0, "dB", "gte"),
            ("split_ratio_error_db", sdiff_list[worst_sdiff_i], f_sel[worst_sdiff_i], 0.6, "dB", "lte"),
            ("total_transmission", tot_p_list[min_p_i], f_sel[min_p_i], 0.85, "linear", "gte"),
        ]

    rows = []
    vsum = 0.0
    for name, val, fw, thresh, unit, direction in defs:
        viol = max(0.0, thresh - val) if direction == "gte" else max(0.0, val - thresh)
        vsum += viol / max(abs(thresh), 1.0)
        rows.append(
            {
                "metric": name,
                "worst_value": float(val),
                "worst_frequency_ghz": float(fw),
                "threshold": float(thresh),
                "unit": unit,
                "passed": viol <= 1e-12,
                "violation": float(viol),
            }
        )
    return {
        "evaluation_band_ghz": [lo, hi],
        "frequency_points": len(sel),
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
        "extra": {
            "min_rl1_db": float(min(rl1_list)),
            "min_rl2_db": float(min(rl2_list)),
            "min_rl3_db": float(min(rl3_list)),
            "worst_s21_minus_s31_db": float(
                sdiff_list[worst_sdiff_i] + split_ratio_target_db
            ),
        },
    }


def branchline_single_v2_spec(
    case_id: str = "branchline_single_v2",
    *,
    series_width_mm: float = 2.8,
    shunt_width_mm: float = 1.6,
    arm_length_mm: float = 12.6,
    feed_width_mm: float = 1.6,
    feed_length_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz single-section branchline coupler with LOCKED 50-ohm feeds (1.6 mm x 5.0 mm)."""
    if not (math.isclose(feed_width_mm, 1.6) and math.isclose(feed_length_mm, 5.0)):
        raise ValueError("50-ohm feed lines must stay locked at feed_width_mm=1.6, feed_length_mm=5.0")
    total_x = round(arm_length_mm + 2.0 * feed_length_mm, 1)
    y_min = -12.0
    y_max = round(arm_length_mm + 12.0, 1)
    x0 = feed_length_mm
    x1 = round(feed_length_mm + arm_length_mm, 1)
    rects = [
        [x0, round(-series_width_mm / 2.0, 2), arm_length_mm, series_width_mm],
        [x0, round(arm_length_mm - series_width_mm / 2.0, 2), arm_length_mm, series_width_mm],
        [round(x0 - shunt_width_mm / 2.0, 2), 0.0, shunt_width_mm, arm_length_mm],
        [round(x1 - shunt_width_mm / 2.0, 2), 0.0, shunt_width_mm, arm_length_mm],
        [0.0, round(-feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [x1, round(-feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [x1, round(arm_length_mm - feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [0.0, round(arm_length_mm - feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "branchline",
        "design_name": "BranchlineSingleV2",
        "board_mm": [0.0, y_min, total_x, y_max],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": feed_width_mm},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": feed_width_mm},
            {"name": "P3", "axis": "X", "x": total_x, "y": arm_length_mm, "width": feed_width_mm},
            {"name": "P4", "axis": "X", "x": 0.0, "y": arm_length_mm, "width": feed_width_mm},
        ],
        "center_ghz": 3.5,
        "start_ghz": 3.1,
        "stop_ghz": 3.9,
        "points": 161,
        "airbox_margin_xy_mm": 30.0,
        "airbox_margin_z_mm": 30.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "single_section_branchline_3p5_v2",
        "units": "mm",
        "parameters": {
            "series_width_mm": series_width_mm,
            "shunt_width_mm": shunt_width_mm,
            "arm_length_mm": arm_length_mm,
            "feed_width_mm": feed_width_mm,
            "feed_length_mm": feed_length_mm,
        },
    }
    return spec, ir


def branchline_two_section_v2_spec(
    case_id: str = "branchline_two_section_v2",
    *,
    shunt_outer_width_mm: float = 0.4,
    shunt_mid_width_mm: float = 2.4,
    series_width_mm: float = 2.8,
    series_length_mm: float = 12.6,
    shunt_length_mm: float = 13.0,
    feed_width_mm: float = 1.6,
    feed_length_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wideband (3.1-3.9 GHz) two-section branchline coupler with LOCKED 50-ohm feeds."""
    if not (math.isclose(feed_width_mm, 1.6) and math.isclose(feed_length_mm, 5.0)):
        raise ValueError("50-ohm feed lines must stay locked at feed_width_mm=1.6, feed_length_mm=5.0")
    x_l = feed_length_mm
    x_m = round(feed_length_mm + series_length_mm, 1)
    x_r = round(feed_length_mm + 2.0 * series_length_mm, 1)
    total_x = round(x_r + feed_length_mm, 1)
    y_min = -12.0
    y_max = round(shunt_length_mm + 12.0, 1)

    ser_x0 = round(x_l - shunt_outer_width_mm / 2.0, 2)
    ser_len = round((x_r + shunt_outer_width_mm / 2.0) - ser_x0, 2)
    rects = [
        [ser_x0, round(-series_width_mm / 2.0, 2), ser_len, series_width_mm],
        [ser_x0, round(shunt_length_mm - series_width_mm / 2.0, 2), ser_len, series_width_mm],
        [round(x_l - shunt_outer_width_mm / 2.0, 2), 0.0, shunt_outer_width_mm, shunt_length_mm],
        [round(x_m - shunt_mid_width_mm / 2.0, 2), 0.0, shunt_mid_width_mm, shunt_length_mm],
        [round(x_r - shunt_outer_width_mm / 2.0, 2), 0.0, shunt_outer_width_mm, shunt_length_mm],
        [0.0, round(-feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [x_r, round(-feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [x_r, round(shunt_length_mm - feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
        [0.0, round(shunt_length_mm - feed_width_mm / 2.0, 2), feed_length_mm, feed_width_mm],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "branchline_two_section",
        "design_name": "BranchlineTwoSecV2",
        "board_mm": [0.0, y_min, total_x, y_max],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": feed_width_mm},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": feed_width_mm},
            {"name": "P3", "axis": "X", "x": total_x, "y": shunt_length_mm, "width": feed_width_mm},
            {"name": "P4", "axis": "X", "x": 0.0, "y": shunt_length_mm, "width": feed_width_mm},
        ],
        "center_ghz": 3.5,
        "start_ghz": 3.1,
        "stop_ghz": 3.9,
        "points": 161,
        "airbox_margin_xy_mm": 30.0,
        "airbox_margin_z_mm": 30.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "two_section_branchline_3p5_v2",
        "units": "mm",
        "parameters": {
            "shunt_outer_width_mm": shunt_outer_width_mm,
            "shunt_mid_width_mm": shunt_mid_width_mm,
            "series_width_mm": series_width_mm,
            "series_length_mm": series_length_mm,
            "shunt_length_mm": shunt_length_mm,
            "feed_width_mm": feed_width_mm,
            "feed_length_mm": feed_length_mm,
        },
    }
    return spec, ir


def _diag_45_poly(x_a: float, y_a: float, x_b: float, y_b: float, width: float) -> list[list[float]]:
    """Build an exact constant-width 45-deg diagonal copper strip from (x_a, y_a) to (x_b, y_b)."""
    dx = x_b - x_a
    dy = y_b - y_a
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy * (width / 2.0), ux * (width / 2.0)
    # Extend endpoints slightly by width/2 so junctions merge cleanly without notches
    ex, ey = ux * (width / 2.0), uy * (width / 2.0)
    return [
        [round(x_a - ex + nx, 4), round(y_a - ey + ny, 4)],
        [round(x_b + ex + nx, 4), round(y_b + ey + ny, 4)],
        [round(x_b + ex - nx, 4), round(y_b + ey - ny, 4)],
        [round(x_a - ex - nx, 4), round(y_a - ey - ny, 4)],
    ]


def wilkinson_0805_v2_spec(
    case_id: str = "wilkinson_0805_v2",
    *,
    w50_mm: float = 1.6,
    w70_mm: float = 0.9,
    arm_y_mm: float = 3.5,
    arm_horiz_mm: float = 7.2,
    pad_len_mm: float = 1.6,
    out_y_mm: float = 5.0,
    out_feed_mm: float = 5.0,
    in_feed_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz Wilkinson divider with inward-folded lambda/4 arms and real 0805 resistor footprint (1.0 mm gap, 1.2x2.0 mm)."""
    if not math.isclose(w50_mm, 1.6):
        raise ValueError("50-ohm lines must stay at w50_mm=1.6")
    pad_y_center = 1.3  # pad width 1.6 -> inner edge at 1.3 - 0.8 = 0.5 mm -> 1.0 mm inner gap!
    x_tee = in_feed_mm
    x_fold = round(x_tee + arm_horiz_mm, 1)
    x_pad_end = round(x_fold + pad_len_mm, 1)
    fan_dx = round(out_y_mm - pad_y_center, 1)
    x_fan_end = round(x_pad_end + fan_dx, 1)
    total_x = round(x_fan_end + out_feed_mm, 1)

    rects = [
        # Input 50-ohm feed
        [0.0, round(-w50_mm / 2.0, 2), x_tee, w50_mm],
        # Vertical tee split bar
        [round(x_tee - w70_mm / 2.0, 2), round(-arm_y_mm - w70_mm / 2.0, 2), w70_mm, round(2.0 * arm_y_mm + w70_mm, 2)],
        # Horizontal 70.7-ohm arms (+Y and -Y)
        [round(x_tee - w70_mm / 2.0, 2), round(arm_y_mm - w70_mm / 2.0, 2), round(arm_horiz_mm + w70_mm, 2), w70_mm],
        [round(x_tee - w70_mm / 2.0, 2), round(-arm_y_mm - w70_mm / 2.0, 2), round(arm_horiz_mm + w70_mm, 2), w70_mm],
        # Inward fold vertical segments down to pads at +/-1.3 mm
        [round(x_fold - w70_mm / 2.0, 2), round(pad_y_center - 0.4, 2), w70_mm, round(arm_y_mm - pad_y_center + 0.4 + w70_mm / 2.0, 2)],
        [round(x_fold - w70_mm / 2.0, 2), round(-arm_y_mm - w70_mm / 2.0, 2), w70_mm, round(arm_y_mm - pad_y_center + 0.4 + w70_mm / 2.0, 2)],
        # 50-ohm resistor landing pads (inner edges at y = +/-0.5 mm -> exact 1.0 mm 0805 gap)
        [round(x_fold - 0.4, 2), round(pad_y_center - w50_mm / 2.0, 2), round(pad_len_mm + 0.4, 2), w50_mm],
        [round(x_fold - 0.4, 2), round(-pad_y_center - w50_mm / 2.0, 2), round(pad_len_mm + 0.4, 2), w50_mm],
        # Output straight 50-ohm feeds at +/-5.0 mm (10 mm port separation)
        [x_fan_end, round(out_y_mm - w50_mm / 2.0, 2), out_feed_mm, w50_mm],
        [x_fan_end, round(-out_y_mm - w50_mm / 2.0, 2), out_feed_mm, w50_mm],
    ]
    polygons = [
        _diag_45_poly(x_pad_end, pad_y_center, x_fan_end, out_y_mm, w50_mm),
        _diag_45_poly(x_pad_end, -pad_y_center, x_fan_end, -out_y_mm, w50_mm),
    ]
    # 0805 resistor sheet: 1.2 mm (X) x 2.0 mm (Y in [-1.0, +1.0]), centered on pads (0.5 mm overlap each side)
    res_x0 = round(x_fold - 0.1, 2)
    res_x1 = round(res_x0 + 1.2, 2)
    resistors = [
        {
            "name": "Riso_0805",
            "package": "0805",
            "x0": res_x0,
            "y0": -1.0,
            "x1": res_x1,
            "y1": 1.0,
            "resistance_ohm": 100.0,
            "axis": "Y",
        }
    ]
    spec = {
        "case_id": case_id,
        "family_id": "wilkinson",
        "design_name": "Wilkinson0805V2",
        "board_mm": [0.0, -14.0, total_x, 14.0],
        "rects": rects,
        "polygons": polygons,
        "vias": [],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50_mm},
            {"name": "P2", "axis": "X", "x": total_x, "y": out_y_mm, "width": w50_mm},
            {"name": "P3", "axis": "X", "x": total_x, "y": -out_y_mm, "width": w50_mm},
        ],
        "center_ghz": 3.5,
        "start_ghz": 2.5,
        "stop_ghz": 4.5,
        "points": 401,
        "airbox_margin_xy_mm": 30.0,
        "airbox_margin_z_mm": 30.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "folded_0805_wilkinson_3p5_v2",
        "units": "mm",
        "parameters": {
            "w50_mm": w50_mm,
            "w70_mm": w70_mm,
            "arm_y_mm": arm_y_mm,
            "arm_horiz_mm": arm_horiz_mm,
            "pad_len_mm": pad_len_mm,
            "out_y_mm": out_y_mm,
            "res_gap_mm": 1.0,
            "res_width_mm": 1.2,
            "res_ohm": 100.0,
        },
    }
    return spec, ir


def _solve_branchline_variant(spec_fn, band_ghz: tuple[float, float], params: dict[str, Any]) -> dict[str, Any]:
    spec, ir = spec_fn(**params)
    final = build_and_solve_planar(spec, ir)
    m = evaluate_branchline(final / "native.s4p", band_ghz)
    hf.write_json(final / "metrics.json", m)
    ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
    ev["metrics"] = m
    hf.write_json(final / "evidence.json", ev)
    return {
        "case_id": spec["case_id"],
        "family_id": spec["family_id"],
        "passed": m["all_constraints_passed"],
        "pvs": m["pvs"],
        "metrics": m["metrics"],
        "params": ir["parameters"],
        "archive": str(final),
    }


def _solve_wilkinson_variant(spec_fn, eval_fn, params: dict[str, Any], band_ghz=(3.325, 3.675)) -> dict[str, Any]:
    spec, ir = spec_fn(**params)
    final = build_and_solve_planar(spec, ir)
    ts = parse_touchstone(final / "native.s3p", n_ports=3)
    m = eval_fn(ts, band_ghz=band_ghz)
    hf.write_json(final / "metrics.json", m)
    ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
    ev["metrics"] = m
    hf.write_json(final / "evidence.json", ev)
    return {
        "case_id": spec["case_id"],
        "family_id": spec["family_id"],
        "passed": m["all_constraints_passed"],
        "pvs": m["pvs"],
        "metrics": m["metrics"],
        "extra": m.get("extra"),
        "params": ir["parameters"],
        "archive": str(final),
    }


def run_wave1b() -> list[dict[str, Any]]:
    results = []

    # 6. branchline_single_v2 (eval band 3.325-3.675 GHz, <=3 tuning runs)
    bl1_params = {"arm_length_mm": 12.6, "series_width_mm": 2.8, "shunt_width_mm": 1.6}
    res_bl1 = _solve_branchline_variant(branchline_single_v2_spec, (3.325, 3.675), bl1_params)
    if not res_bl1["passed"]:
        for step in (0.4, -0.4, 0.8):
            bl1_params_try = dict(bl1_params, arm_length_mm=round(12.6 + step, 1))
            res_bl1 = _solve_branchline_variant(branchline_single_v2_spec, (3.325, 3.675), bl1_params_try)
            if res_bl1["passed"]:
                break
    results.append(res_bl1)

    # 7. branchline_two_section_v2 (eval band 3.1-3.9 GHz, <=4 tuning runs)
    bl2_candidates = [
        {"series_length_mm": 13.0, "shunt_length_mm": 13.4, "shunt_outer_width_mm": 0.4, "shunt_mid_width_mm": 1.3, "series_width_mm": 2.7},
        {"series_length_mm": 13.2, "shunt_length_mm": 13.6, "shunt_outer_width_mm": 0.4, "shunt_mid_width_mm": 1.4, "series_width_mm": 2.7},
        {"series_length_mm": 13.2, "shunt_length_mm": 13.6, "shunt_outer_width_mm": 0.4, "shunt_mid_width_mm": 1.2, "series_width_mm": 2.6},
    ]
    res_bl2 = None
    for cand in bl2_candidates:
        res_bl2 = _solve_branchline_variant(branchline_two_section_v2_spec, (3.1, 3.9), cand)
        if res_bl2["passed"]:
            break
    results.append(res_bl2)

    # 8. wilkinson_0805_v2 (eval band 3.325-3.675 GHz, <=4 tuning runs)
    wk_candidates = [
        {"arm_horiz_mm": 9.4, "arm_y_mm": 3.5, "w70_mm": 0.9},
        {"arm_horiz_mm": 9.8, "arm_y_mm": 3.5, "w70_mm": 0.9},
        {"arm_horiz_mm": 9.0, "arm_y_mm": 3.5, "w70_mm": 0.9},
        {"arm_horiz_mm": 10.2, "arm_y_mm": 3.5, "w70_mm": 0.9},
    ]
    res_wk = None
    for cand in wk_candidates:
        res_wk = _solve_wilkinson_variant(wilkinson_0805_v2_spec, evaluate_wilkinson_v2, cand)
        if res_wk["passed"]:
            break
    results.append(res_wk)

    return results


if __name__ == "__main__":
    print(json.dumps(run_wave1b(), ensure_ascii=False, indent=2))
