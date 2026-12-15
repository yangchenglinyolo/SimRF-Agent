"""Wave 2 (new P0 devices): 2.4 GHz hairpin BPF and 3.5 GHz 2:1 unequal Wilkinson with 0805 resistor."""

from __future__ import annotations

import json
import math
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.passive_families import evaluate_passive_2port
from tools.hfss import hfss_common as hf

from .hfss_planar_v2 import ARCHIVE_V2, build_and_solve_planar
from .wave1_3p5 import _diag_45_poly, evaluate_wilkinson_v2


def hairpin_bpf_v2_spec(
    case_id: str = "hairpin_bpf_v2",
    *,
    leg_len_mm: float = 16.8,
    base_width_mm: float = 5.4,
    res_width_mm: float = 1.4,
    coupling_gap_mm: float = 0.5,
    tap_offset_mm: float = 5.0,
    feed_len_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Alternating U + inverted-U + U 3-resonator 2.4 GHz hairpin BPF with symmetric 50-ohm feeds."""
    w_feed = 1.6
    x_r1 = feed_len_mm
    x_r2 = round(x_r1 + base_width_mm + coupling_gap_mm, 1)
    x_r3 = round(x_r2 + base_width_mm + coupling_gap_mm, 1)
    total_x = round(x_r3 + base_width_mm + feed_len_mm, 1)
    p1_y = round(tap_offset_mm, 1)
    p2_y = round(tap_offset_mm, 1)
    rects = [
        # Feed 1 (flush left edge x=0 -> outer left leg of U Resonator 1)
        [0.0, round(p1_y - w_feed / 2.0, 2), round(x_r1 + 0.3, 2), w_feed],
        # Resonator 1 (upright U: bottom bar y=0..res_width, two legs up to y=leg_len)
        [x_r1, 0.0, base_width_mm, res_width_mm],
        [x_r1, 0.0, res_width_mm, leg_len_mm],
        [round(x_r1 + base_width_mm - res_width_mm, 2), 0.0, res_width_mm, leg_len_mm],
        # Resonator 2 (inverted-U cap: top bar y=leg_len-res_width..leg_len, two legs down to y=0)
        [x_r2, round(leg_len_mm - res_width_mm, 2), base_width_mm, res_width_mm],
        [x_r2, 0.0, res_width_mm, leg_len_mm],
        [round(x_r2 + base_width_mm - res_width_mm, 2), 0.0, res_width_mm, leg_len_mm],
        # Resonator 3 (upright U: bottom bar y=0..res_width, two legs up to y=leg_len)
        [x_r3, 0.0, base_width_mm, res_width_mm],
        [x_r3, 0.0, res_width_mm, leg_len_mm],
        [round(x_r3 + base_width_mm - res_width_mm, 2), 0.0, res_width_mm, leg_len_mm],
        # Feed 2 (outer right leg of upright U Resonator 3 -> flush right edge x=total_x)
        [round(x_r3 + base_width_mm - 0.3, 2), round(p2_y - w_feed / 2.0, 2), round(feed_len_mm + 0.3, 2), w_feed],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "hairpin_bpf",
        "design_name": "HairpinBPF_V2",
        "board_mm": [0.0, -6.0, total_x, round(leg_len_mm + 6.0, 1)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": p1_y, "width": w_feed},
            {"name": "P2", "axis": "X", "x": total_x, "y": p2_y, "width": w_feed},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 40.0,
        "airbox_margin_z_mm": 35.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "alternating_3res_hairpin_bpf_2p4_v2",
        "units": "mm",
        "parameters": {
            "leg_len_mm": leg_len_mm,
            "base_width_mm": base_width_mm,
            "res_width_mm": res_width_mm,
            "coupling_gap_mm": coupling_gap_mm,
            "tap_offset_mm": tap_offset_mm,
            "feed_len_mm": feed_len_mm,
        },
    }
    return spec, ir


def wilkinson_unequal_2to1_0805_spec(
    case_id: str = "wilkinson_unequal_2to1_0805",
    *,
    w_arm2_mm: float = 1.6,
    w_arm3_mm: float = 0.3,
    arm2_y_mm: float = 3.5,
    arm3_y_mm: float = 3.8,
    arm_horiz_mm: float = 7.0,
    w_t2_mm: float = 2.1,
    w_t3_mm: float = 1.2,
    t2_horiz_mm: float = 7.3,
    t3_horiz_mm: float = 7.6,
    res_ohm: float = 106.0,
    out_y_mm: float = 5.0,
    in_feed_mm: float = 5.0,
    out_feed_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz 2:1 unequal Wilkinson divider (P2=-1.76 dB, P3=-4.77 dB) with 0805 resistor."""
    w50 = 1.6
    pad_y = 1.3  # 1.6 mm wide pads centered at +/-1.3 mm -> 1.0 mm inner gap for 0805
    pad_len = 1.6
    x_tee = in_feed_mm
    x_fold = round(x_tee + arm_horiz_mm, 1)
    x_pad_end = round(x_fold + pad_len, 1)
    fan_dx = round(out_y_mm - pad_y, 1)
    x_fan_end = round(x_pad_end + fan_dx, 1)
    x_t_end = round(x_fan_end + max(t2_horiz_mm, t3_horiz_mm), 1)
    total_x = round(x_t_end + out_feed_mm, 1)

    rects = [
        # Input 50-ohm feed
        [0.0, round(-w50 / 2.0, 2), x_tee, w50],
        # Top high-power arm (+Y): vertical segment + horizontal segment + inward drop to pad
        [round(x_tee - w_arm2_mm / 2.0, 2), 0.0, w_arm2_mm, round(arm2_y_mm + w_arm2_mm / 2.0, 2)],
        [round(x_tee - w_arm2_mm / 2.0, 2), round(arm2_y_mm - w_arm2_mm / 2.0, 2), round(arm_horiz_mm + w_arm2_mm, 2), w_arm2_mm],
        [round(x_fold - w_arm2_mm / 2.0, 2), round(pad_y, 2), w_arm2_mm, round(arm2_y_mm - pad_y + w_arm2_mm / 2.0, 2)],
        # Bottom low-power arm (-Y): vertical segment + horizontal segment + inward rise to pad
        [round(x_tee - w_arm3_mm / 2.0, 2), round(-arm3_y_mm - w_arm3_mm / 2.0, 2), w_arm3_mm, round(arm3_y_mm + w_arm3_mm / 2.0, 2)],
        [round(x_tee - w_arm3_mm / 2.0, 2), round(-arm3_y_mm - w_arm3_mm / 2.0, 2), round(arm_horiz_mm + w_arm3_mm, 2), w_arm3_mm],
        [round(x_fold - w_arm3_mm / 2.0, 2), round(-arm3_y_mm - w_arm3_mm / 2.0, 2), w_arm3_mm, round(arm3_y_mm - pad_y + w_arm3_mm / 2.0, 2)],
        # 0805 Resistor landing pads (width 1.6 mm -> inner edges at +/-0.5 mm -> exact 1.0 mm gap)
        [round(x_fold - 0.8, 2), round(pad_y - 0.8, 2), round(pad_len + 0.8, 2), 1.6],
        [round(x_fold - 0.4, 2), round(-pad_y - 0.8, 2), round(pad_len + 0.4, 2), 1.6],
        # Straight horizontal transformer continuation after 45-deg fan-out
        [x_fan_end, round(out_y_mm - w_t2_mm / 2.0, 2), t2_horiz_mm, w_t2_mm],
        [x_fan_end, round(-out_y_mm - w_t3_mm / 2.0, 2), t3_horiz_mm, w_t3_mm],
        # 50-ohm output feeds to flush right edge
        [round(x_fan_end + t2_horiz_mm - 0.1, 2), round(out_y_mm - w50 / 2.0, 2), round(total_x - (x_fan_end + t2_horiz_mm) + 0.1, 2), w50],
        [round(x_fan_end + t3_horiz_mm - 0.1, 2), round(-out_y_mm - w50 / 2.0, 2), round(total_x - (x_fan_end + t3_horiz_mm) + 0.1, 2), w50],
    ]
    polygons = [
        _diag_45_poly(x_pad_end, pad_y, x_fan_end, out_y_mm, w_t2_mm),
        _diag_45_poly(x_pad_end, -pad_y, x_fan_end, -out_y_mm, w_t3_mm),
    ]
    res_x0 = round(x_fold - 0.1, 2)
    resistors = [
        {
            "name": "Riso_0805",
            "package": "0805",
            "x0": res_x0,
            "y0": -1.0,
            "x1": round(res_x0 + 1.2, 2),
            "y1": 1.0,
            "resistance_ohm": res_ohm,
            "axis": "Y",
        }
    ]
    spec = {
        "case_id": case_id,
        "family_id": "wilkinson_unequal_2to1",
        "design_name": "WilkinsonUnequal2to1V2",
        "board_mm": [0.0, -14.0, total_x, 14.0],
        "rects": rects,
        "polygons": polygons,
        "vias": [],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50},
            {"name": "P2", "axis": "X", "x": total_x, "y": out_y_mm, "width": w50},
            {"name": "P3", "axis": "X", "x": total_x, "y": -out_y_mm, "width": w50},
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
        "topology": "folded_0805_wilkinson_2to1_3p5_v2",
        "units": "mm",
        "parameters": {
            "w_arm2_mm": w_arm2_mm,
            "w_arm3_mm": w_arm3_mm,
            "arm2_y_mm": arm2_y_mm,
            "arm3_y_mm": arm3_y_mm,
            "arm_horiz_mm": arm_horiz_mm,
            "w_t2_mm": w_t2_mm,
            "w_t3_mm": w_t3_mm,
            "t2_horiz_mm": t2_horiz_mm,
            "t3_horiz_mm": t3_horiz_mm,
            "res_ohm": res_ohm,
        },
    }
    return spec, ir


def run_wave2() -> list[dict[str, Any]]:
    results = []

    # 9. hairpin_bpf_v2 (<=4 tuning runs)
    def _solve_hp(params: dict[str, Any]) -> dict[str, Any]:
        spec, ir = hairpin_bpf_v2_spec(**params)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s2p", n_ports=2)
        m = evaluate_passive_2port("parallel_coupled_bpf", ts)
        # Allow Hairpin stopband -20 dB at 1.2/4.8 and S21@2.4 >= -2.5 dB per protocol
        hp_rows = []
        vsum = 0.0
        for row in m["metrics"]:
            r = dict(row)
            if r["metric"] == "S21_2p4_db":
                r["threshold"] = -2.5
                r["violation"] = max(0.0, -2.5 - r["worst_value"])
                r["passed"] = r["violation"] <= 1e-12
            elif r["metric"] in ("S21_1p2_db", "S21_4p8_db"):
                r["threshold"] = -20.0
                r["violation"] = max(0.0, r["worst_value"] - (-20.0))
                r["passed"] = r["violation"] <= 1e-12
            vsum += r["violation"] / max(abs(r["threshold"]), 1.0)
            hp_rows.append(r)
        m["metrics"] = hp_rows
        m["all_constraints_passed"] = all(r["passed"] for r in hp_rows)
        m["pvs"] = float(math.exp(-vsum))
        hf.write_json(final / "metrics.json", m)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        ev["metrics"] = m
        hf.write_json(ev_path := (final / "evidence.json"), ev)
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

    hp_cands = [
        {"leg_len_mm": 18.7, "base_width_mm": 5.4, "coupling_gap_mm": 0.4, "tap_offset_mm": 9.7},
        {"leg_len_mm": 18.7, "base_width_mm": 5.4, "coupling_gap_mm": 0.5, "tap_offset_mm": 9.7},
        {"leg_len_mm": 18.9, "base_width_mm": 5.4, "coupling_gap_mm": 0.4, "tap_offset_mm": 9.9},
        {"leg_len_mm": 18.8, "base_width_mm": 5.4, "coupling_gap_mm": 0.5, "tap_offset_mm": 9.5},
    ]
    res_hp = None
    for cand in hp_cands:
        res_hp = _solve_hp(cand)
        if res_hp["passed"]:
            break
    results.append(res_hp)

    # 10. wilkinson_unequal_2to1_0805 (<=4 tuning runs)
    uw_candidates = [
        {"arm_horiz_mm": 9.2, "t2_horiz_mm": 7.3, "t3_horiz_mm": 7.6, "res_ohm": 106.0},
        {"arm_horiz_mm": 9.6, "t2_horiz_mm": 7.1, "t3_horiz_mm": 7.4, "res_ohm": 106.0},
        {"arm_horiz_mm": 8.8, "t2_horiz_mm": 7.3, "t3_horiz_mm": 7.6, "res_ohm": 106.0},
        {"arm_horiz_mm": 10.0, "t2_horiz_mm": 7.3, "t3_horiz_mm": 7.6, "res_ohm": 106.0},
    ]
    res_uw = None
    for cand in uw_candidates:
        spec, ir = wilkinson_unequal_2to1_0805_spec(**cand)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s3p", n_ports=3)
        m = evaluate_wilkinson_v2(ts, band_ghz=(3.325, 3.675), split_ratio_target_db=3.0103)
        hf.write_json(final / "metrics.json", m)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        ev["metrics"] = m
        hf.write_json(final / "evidence.json", ev)
        res_uw = {
            "case_id": spec["case_id"],
            "family_id": spec["family_id"],
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "extra": m.get("extra"),
            "params": ir["parameters"],
            "archive": str(final),
        }
        if res_uw["passed"]:
            break
    results.append(res_uw)

    return results


if __name__ == "__main__":
    print(json.dumps(run_wave2(), ensure_ascii=False, indent=2))
