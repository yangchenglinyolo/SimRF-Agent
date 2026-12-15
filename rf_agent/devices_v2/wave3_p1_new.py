"""Wave 3 (new P1 devices): Marchand Balun, Gysel Divider (0805), 2.4/3.5 Diplexer, MS-to-SIW (5.8GHz), Patch Antenna (3.5GHz)."""

from __future__ import annotations

import cmath
import json
import math
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone
from tools.hfss import hfss_common as hf

from .hfss_planar_v2 import ARCHIVE_V2, build_and_solve_planar
from .wave1_3p5 import _diag_45_poly, evaluate_wilkinson_v2


def marchand_balun_v2_spec(
    case_id: str = "marchand_balun_v2",
    *,
    coupled_len_mm: float = 13.0,
    w_coup_mm: float = 0.4,
    gap_mm: float = 0.2,
    w_qwt_mm: float = 0.4,
    qwt_len_mm: float = 13.2,
    via_pad_mm: float = 1.2,
    out_sep_y_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz planar coupled-line Marchand balun with input QWT match and Ø 0.6 mm ground vias."""
    w50 = 1.6
    in_feed = 4.0
    x_qwt = round(in_feed, 1)
    x_a0 = round(x_qwt + qwt_len_mm, 1)
    # Two cascaded lambda/4 coupled sections along X with gap=0.8 mm between balanced outputs P2, P3
    mid_gap_x = 1.6
    x_a1 = round(x_a0 + coupled_len_mm, 1)
    x_b0 = round(x_a1 + mid_gap_x, 1)
    x_b1 = round(x_b0 + coupled_len_mm, 1)
    total_x = round(x_b1 + 5.0, 1)

    y_driven = 0.0
    # Lower balanced coupled strips sit below the driven line at -Y
    y_bal = round(-(w_coup_mm / 2.0 + gap_mm + w_coup_mm / 2.0), 2)  # -0.6 mm centerline
    # Ground via pads at outer ends: left of Section A, right of Section B (>=0.3 mm annular ring, >=0.2 mm clearance to driven line)
    via_left_x = round(x_a0 - 0.3, 1)
    via_right_x = round(x_b1 + 0.3, 1)
    via_y = round(y_bal - 0.4, 2)

    rects = [
        # Input 50-ohm feed
        [0.0, round(-w50 / 2.0, 2), in_feed, w50],
        # Input quarter-wave matching transformer (transforms 50 ohm to ~180 ohm Marchand Zin)
        [x_qwt, round(-w_qwt_mm / 2.0, 2), qwt_len_mm, w_qwt_mm],
        # Continuous driven line across Section A + bridge + Section B (open circuited at x_b1)
        [x_a0, round(y_driven - w_coup_mm / 2.0, 2), round(x_b1 - x_a0, 2), w_coup_mm],
        # Coupled balanced resonator A (x_a0 .. x_a1)
        [x_a0, round(y_bal - w_coup_mm / 2.0, 2), coupled_len_mm, w_coup_mm],
        # Coupled balanced resonator B (x_b0 .. x_b1)
        [x_b0, round(y_bal - w_coup_mm / 2.0, 2), coupled_len_mm, w_coup_mm],
        # Left via pad on resonator A outer end
        [round(via_left_x - via_pad_mm / 2.0, 2), round(via_y - via_pad_mm / 2.0, 2), round(via_pad_mm + 0.3, 2), via_pad_mm],
        # Right via pad on resonator B outer end
        [round(via_right_x - via_pad_mm / 2.0 - 0.3, 2), round(via_y - via_pad_mm / 2.0, 2), round(via_pad_mm + 0.3, 2), via_pad_mm],
        # Balanced output P2 drop down from x_a1 (inner right of Sec A) to board bottom y_min
        [round(x_a1 - w50 / 2.0, 2), -10.0, w50, round(10.0 + y_bal + w_coup_mm / 2.0, 2)],
        # Balanced output P3 drop down from x_b0 (inner left of Sec B) to board bottom y_min
        [round(x_b0 + mid_gap_x - w50 / 2.0 - mid_gap_x, 2), -10.0, w50, round(10.0 + y_bal + w_coup_mm / 2.0, 2)],
    ]
    # Add short horizontal bridge from resonator ends to 1.6 mm output feeds cleanly (already overlaps at x_a1 and x_b0)
    # Wait: ensure P2 and P3 edges have >= 1.6 mm gap between vertical feeds (x_b0 - x_a1 = 1.6 -> edges at x_a1+0.8 and x_b0-0.8? Overlap would happen if center at x_a1 and x_b0 with width 1.6!)
    # Shift vertical drop lines outward by 0.6 mm? Better: make mid_gap_x = 4.0 mm and bridge with 1.6 mm feeds centered at x_a1 - 0.8 and x_b0 + 0.8 -> gap = 4.0 mm!
    rects[-2] = [round(x_a1 - w50, 2), -10.0, w50, round(10.0 + y_bal + w_coup_mm / 2.0, 2)]
    rects[-1] = [x_b0, -10.0, w50, round(10.0 + y_bal + w_coup_mm / 2.0, 2)]
    p2_x = round(x_a1 - w50 / 2.0, 2)
    p3_x = round(x_b0 + w50 / 2.0, 2)

    spec = {
        "case_id": case_id,
        "family_id": "marchand_balun",
        "design_name": "MarchandBalunV2",
        "board_mm": [0.0, -10.0, total_x, 8.0],
        "rects": rects,
        "polygons": [],
        "vias": [
            {"x": via_left_x, "y": via_y, "radius": 0.3},
            {"x": via_right_x, "y": via_y, "radius": 0.3},
        ],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50},
            {"name": "P2", "axis": "Y", "x": p2_x, "y": -10.0, "width": w50},
            {"name": "P3", "axis": "Y", "x": p3_x, "y": -10.0, "width": w50},
        ],
        "center_ghz": 3.5,
        "start_ghz": 2.0,
        "stop_ghz": 5.0,
        "points": 301,
        "airbox_margin_xy_mm": 30.0,
        "airbox_margin_z_mm": 30.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "planar_coupled_marchand_balun_3p5_v2",
        "units": "mm",
        "parameters": {
            "coupled_len_mm": coupled_len_mm,
            "w_coup_mm": w_coup_mm,
            "gap_mm": gap_mm,
            "w_qwt_mm": w_qwt_mm,
            "qwt_len_mm": qwt_len_mm,
            "via_pad_mm": via_pad_mm,
        },
    }
    return spec, ir


def evaluate_balun_v2(ts: dict[str, Any], band_ghz: tuple[float, float] = (3.4, 3.6)) -> dict[str, Any]:
    """Evaluate 3-port balun on RL(P1), excess IL, amplitude imbalance, and 180-deg phase balance."""
    freqs = ts["freqs_ghz"]
    s = ts["S"]
    lo, hi = band_ghz
    sel = [i for i, f in enumerate(freqs) if lo - 1e-7 <= f <= hi + 1e-7]
    if len(sel) < 5:
        raise ValueError(f"Fewer than 5 points in band {band_ghz}")

    def _db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    rl_l, imb_l, ph_l, il_l, f_l = [], [], [], [], []
    for i in sel:
        m = s[i]
        rl = -_db(m[0, 0])
        s21, s31 = m[1, 0], m[2, 0]
        imb = abs(_db(s21) - _db(s31))
        dph = abs(((math.degrees(cmath.phase(s21 / s31)) + 180.0) % 360.0 - 180.0))
        ph_err = abs(dph - 180.0)
        il_worst = max(-_db(s21), -_db(s31))
        rl_l.append(rl)
        imb_l.append(imb)
        ph_l.append(ph_err)
        il_l.append(il_worst)
        f_l.append(float(freqs[i]))

    defs = [
        ("return_loss_p1_db", min(rl_l), f_l[rl_l.index(min(rl_l))], 10.0, "dB", "gte"),
        ("max_channel_il_db", max(il_l), f_l[il_l.index(max(il_l))], 4.8, "dB", "lte"),
        ("amplitude_imbalance_db", max(imb_l), f_l[imb_l.index(max(imb_l))], 1.0, "dB", "lte"),
        ("phase_180_error_deg", max(ph_l), f_l[ph_l.index(max(ph_l))], 10.0, "deg", "lte"),
    ]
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
        "evaluation_band_ghz": [lo, hi],
        "frequency_points": len(sel),
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
    }


def gysel_divider_0805_v2_spec(
    case_id: str = "gysel_divider_0805_v2",
    *,
    arm_70_len_mm: float = 12.9,
    shunt_50_len_mm: float = 12.6,
    bridge_35_len_mm: float = 24.8,
    w70_mm: float = 0.9,
    w50_mm: float = 1.6,
    w35_mm: float = 2.8,
    arm_y_mm: float = 6.0,
    res_ohm: float = 90.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz Gysel power divider with two grounded 50-ohm 0805 resistors & Ø 0.6 mm vias."""
    # Geometry along X:
    # Input feed [0..5], Tee at x_tee=5.0 -> 70.7-ohm arms up/down to +/-arm_y and right to x_out.
    # Arm length centerline: arm_y + arm_70_horiz = arm_70_len_mm
    x_tee = 5.0
    arm_70_horiz = round(arm_70_len_mm - arm_y_mm, 1)
    x_node = round(x_tee + arm_70_horiz, 1)
    # Output P2/P3 ports exit rightward from x_node along y=+/-arm_y to x_total? Wait:
    # Let shunt 50-ohm branches drop vertically/inward from x_node toward resistor nodes at +/-y_res, OR outward vertically!
    # Going OUTWARD from y=+/-arm_y to y=+/-(arm_y + shunt_50_len_mm) keeps output P2/P3 clean on right edge!
    # Wait: if resistors are at y_res = +/-(arm_y + shunt_50_len_mm), how does lambda/2 35.4-ohm bridge connect them without crossing outputs?
    # Bridge runs to the RIGHT of x_node? Or better: put the 50-ohm shunt arms going UP/DOWN from x_node? Wait: bridge is 24.8 mm, 2*arm_y is 12 mm -> bridge goes UP/RIGHT/DOWN cleanly behind? Or put outputs going RIGHT (`x_node -> total_x`) and put shunt arms going LEFT (`x_node -> x_shunt`)? If shunt goes right or left, a U-loop bridge connects the two resistor nodes at x = x_res_node!
    # Even simpler and 100% planar with zero crossings:
    # From output nodes (x_node, +/-arm_y):
    #   - P2, P3 exit straight RIGHT to xmax = x_node + 6.0!
    #   - 50-ohm shunt arms go INWARD? Wait: 2*arm_y = 12 mm is too short for two 12.6 mm arms.
    #   - Go VERTICALLY outward from (x_node, +/-arm_y) to (x_node, +/-y_mid), wait: if outputs exit RIGHT along +/-arm_y, then vertically outward along x = x_node doesn't cross outputs at all!
    #   - Then from top resistor node (x_node, y_res_node) and bottom resistor node (x_node, -y_res_node), the lambda/2 (24.8 mm) 35.4-ohm bridge loops around the LEFT side of the tee? Wait: no, loop around LEFT of x_tee? No, P1 feed is at y=0, x<5!
    #   - Loop outputs UP/DOWN and bridge through center?! Wait:
    #     Traditional planar Gysel layout:
    #     - P1 enters at (0, 0), splits at Tee (x=5, y=0) into two 70.7-ohm arms forming top/bottom arcs to P2 (y=+arm_y) and P3 (y=-arm_y) at x = x_node.
    #     - From P2/P3 nodes (x_node, +/-arm_y), P2/P3 exit to RIGHT edge (x_node -> total_x).
    #     - From P2/P3 nodes, two 50-ohm (12.6 mm) branches go VERTICALLY OUTWARD (+/-Y) to y_r = +/-(arm_y + 7.6) then LEFT 5.0 mm to (x_node - 5.0, +/-y_r)? No, bridge connecting (+y_r) and (-y_r) at x < x_tee hits P1 feed!
    #     - Solution without any crossing: Route bridge between (+y_r) and (-y_r) at x > x_node?! No, P2/P3 are at y=+/-arm_y exiting right.
    #     - Route P2 and P3 VERTICALLY OUTWARD? Or simpler: put P2 on TOP edge (`axis="Y"`), P3 on BOTTOM edge (`axis="Y"`), and P1 on LEFT edge (`axis="X"`), just like traditional cross-shaped Gysel!!
    #     HOLD ON!! Look how clean a cross-shaped Gysel is:
    #     - P1 enters from LEFT edge `(0, 0)` to Tee `(5.0, 0)`.
    #     - Two 70.7-ohm arms go UP/DOWN from Tee `(5.0, 0)` to P2_node `(x_n, +arm_y)` and P3_node `(x_n, -arm_y)`.
    #     - Output P2 exits UP to TOP board edge `(x_n, ymax)` (`axis="Y"`), P3 exits DOWN to BOTTOM board edge `(x_n, ymin)` (`axis="Y"`)!
    #     - Then the ENTIRE RIGHT HALF (`x > x_n`) is 100% FREE for the two 50-ohm shunt arms (going rightward from `(x_n, +/-arm_y)` to resistor nodes at `(x_res, +/-arm_y)`) AND the 24.8 mm lambda/2 35.4-ohm U-shaped bridge connecting `(x_res, +arm_y)` to `(x_res, -arm_y)` on the right, PLUS the two 0805 grounded 50-ohm resistors sitting above `(x_res, +arm_y)` and below `(x_res, -arm_y)`!
    #     ZERO crossovers, 100% planar, textbook Gysel symmetry!!
    arm_horiz = round(arm_70_len_mm - arm_y_mm, 1)  # e.g. 12.9 - 6.0 = 6.9 mm
    x_node = round(x_tee + arm_horiz, 1)
    x_res = round(x_node + shunt_50_len_mm, 1)
    # U-bridge from (x_res, +arm_y) -> (x_res + b_dx, +arm_y) -> (x_res + b_dx, -arm_y) -> (x_res, -arm_y)
    # Centerline length = 2 * b_dx + 2 * arm_y = bridge_35_len_mm -> b_dx = (bridge_35_len_mm - 2*arm_y) / 2
    b_dx = round((bridge_35_len_mm - 2.0 * arm_y_mm) / 2.0, 1)
    x_bridge = round(x_res + b_dx, 1)
    y_max = round(arm_y_mm + 8.0, 1)
    y_min = -y_max
    total_x = round(x_bridge + 6.0, 1)

    # 0805 grounded resistor pads at (x_res, +arm_y) going +Y to grounded pad, and (x_res, -arm_y) going -Y to grounded pad
    # Pad at y = arm_y has top edge at arm_y + 0.8; 1.0 mm gap -> ground via pad bottom edge at arm_y + 1.8!
    # Resistor sheet y in [arm_y + 0.3, arm_y + 2.3] (2.0 mm long, 0.5 mm overlap each side), width 1.2 mm in X!
    pad_gnd_y_top = round(arm_y_mm + 1.8, 2)
    via_pad_h = 1.4
    via_top_y = round(pad_gnd_y_top + 0.7, 2)  # r=0.3 -> 0.4 mm annular ring on top/bottom/sides inside 1.6x1.4 pad
    rects = [
        # P1 input 50-ohm
        [0.0, round(-w50_mm / 2.0, 2), x_tee, w50_mm],
        # Split tee vertical
        [round(x_tee - w70_mm / 2.0, 2), round(-arm_y_mm - w70_mm / 2.0, 2), w70_mm, round(2.0 * arm_y_mm + w70_mm, 2)],
        # Two 70.7-ohm horizontal arms to x_node
        [round(x_tee - w70_mm / 2.0, 2), round(arm_y_mm - w70_mm / 2.0, 2), round(arm_horiz + w70_mm, 2), w70_mm],
        [round(x_tee - w70_mm / 2.0, 2), round(-arm_y_mm - w70_mm / 2.0, 2), round(arm_horiz + w70_mm, 2), w70_mm],
        # Output P2 vertical up to y_max, P3 vertical down to y_min
        [round(x_node - w50_mm / 2.0, 2), round(arm_y_mm - 0.5, 2), w50_mm, round(y_max - (arm_y_mm - 0.5), 2)],
        [round(x_node - w50_mm / 2.0, 2), y_min, w50_mm, round((-arm_y_mm + 0.5) - y_min, 2)],
        # Two 50-ohm shunt arms from x_node to x_res (includes 0805 signal landing pad)
        [round(x_node - 0.4, 2), round(arm_y_mm - w50_mm / 2.0, 2), round(shunt_50_len_mm + 1.2, 2), w50_mm],
        [round(x_node - 0.4, 2), round(-arm_y_mm - w50_mm / 2.0, 2), round(shunt_50_len_mm + 1.2, 2), w50_mm],
        # Lambda/2 35.4-ohm U-bridge: horizontal stubs to x_bridge + vertical bar
        [round(x_res - 0.5, 2), round(arm_y_mm - w35_mm / 2.0, 2), round(b_dx + 0.5 + w35_mm / 2.0, 2), w35_mm],
        [round(x_res - 0.5, 2), round(-arm_y_mm - w35_mm / 2.0, 2), round(b_dx + 0.5 + w35_mm / 2.0, 2), w35_mm],
        [round(x_bridge - w35_mm / 2.0, 2), round(-arm_y_mm - w35_mm / 2.0, 2), w35_mm, round(2.0 * arm_y_mm + w35_mm, 2)],
        # Grounded via pads for top & bottom 0805 50-ohm resistors (dual Ø 0.6 mm vias per pad)
        [round(x_res - 1.3, 2), pad_gnd_y_top, 2.6, via_pad_h],
        [round(x_res - 1.3, 2), round(-pad_gnd_y_top - via_pad_h, 2), 2.6, via_pad_h],
    ]
    resistors = [
        {
            "name": "R_top_0805",
            "package": "0805",
            "x0": round(x_res - 0.6, 2),
            "y0": round(arm_y_mm + 0.3, 2),
            "x1": round(x_res + 0.6, 2),
            "y1": round(arm_y_mm + 2.3, 2),
            "resistance_ohm": res_ohm,
            "axis": "Y",
        },
        {
            "name": "R_bot_0805",
            "package": "0805",
            "x0": round(x_res - 0.6, 2),
            "y0": round(-arm_y_mm - 2.3, 2),
            "x1": round(x_res + 0.6, 2),
            "y1": round(-arm_y_mm - 0.3, 2),
            "resistance_ohm": res_ohm,
            "axis": "Y",
        },
    ]
    spec = {
        "case_id": case_id,
        "family_id": "gysel_divider",
        "design_name": "Gysel0805V2",
        "board_mm": [0.0, y_min, total_x, y_max],
        "rects": rects,
        "polygons": [],
        "vias": [
            {"x": round(x_res - 0.6, 2), "y": via_top_y, "radius": 0.3},
            {"x": round(x_res + 0.6, 2), "y": via_top_y, "radius": 0.3},
            {"x": round(x_res - 0.6, 2), "y": -via_top_y, "radius": 0.3},
            {"x": round(x_res + 0.6, 2), "y": -via_top_y, "radius": 0.3},
        ],
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50_mm},
            {"name": "P2", "axis": "Y", "x": x_node, "y": y_max, "width": w50_mm},
            {"name": "P3", "axis": "Y", "x": x_node, "y": y_min, "width": w50_mm},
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
        "topology": "gysel_0805_grounded_3p5_v2",
        "units": "mm",
        "parameters": {
            "arm_70_len_mm": arm_70_len_mm,
            "shunt_50_len_mm": shunt_50_len_mm,
            "bridge_35_len_mm": bridge_35_len_mm,
            "w_bridge_mm": w35_mm,
            "arm_y_mm": arm_y_mm,
            "res_ohm": res_ohm,
            "via_diameter_mm": 0.6,
        },
    }
    return spec, ir


def diplexer_2p4_3p5_v2_spec(
    case_id: str = "diplexer_2p4_3p5_v2",
    *,
    phase_2p4_mm: float = 1.6,
    phase_3p5_mm: float = 2.0,
    bpf24_coup_len_mm: float = 19.7,
    bpf35_coup_len_mm: float = 12.8,
    gap_outer_mm: float = 0.3,
    gap_inner_mm: float = 0.3,
    w_res_mm: float = 1.4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """2.4 GHz (P2 BPF) / 3.5 GHz (P3 BPF) dual-bandpass microstrip diplexer with P1 T-junction."""
    w50 = 1.6
    x_tee = 5.0
    branch_y = 4.0
    xclear = 0.4

    # P2 branch (2.4 GHz 3-section coupled BPF stepping +Y from y=+branch_y)
    yu0 = round(branch_y - w50 / 2.0, 2)
    yu1 = round(yu0 + w50 + gap_outer_mm, 2)
    yu2 = round(yu1 + w_res_mm + gap_inner_mm, 2)
    yu3 = round(yu2 + w_res_mm + gap_outer_mm, 2)
    p2_y = round(yu3 + w50 / 2.0, 2)

    len24_f1 = round(phase_2p4_mm + bpf24_coup_len_mm, 1)
    len24_r = round(2.0 * bpf24_coup_len_mm + xclear, 1)
    x24_r1 = round(x_tee + phase_2p4_mm, 1)
    x24_r2 = round(x_tee + len24_f1 + xclear, 1)
    x24_f2 = round(x24_r1 + len24_r + xclear, 1)
    x24_end = round(x24_r2 + len24_r + 4.0, 1)

    # P3 branch (3.5 GHz 3-section coupled BPF stepping -Y from y=-branch_y)
    yb0 = round(-branch_y - w50 / 2.0, 2)
    yb1 = round(yb0 - gap_outer_mm - w_res_mm, 2)
    yb2 = round(yb1 - gap_inner_mm - w_res_mm, 2)
    yb3 = round(yb2 - gap_outer_mm - w50, 2)
    p3_y = round(yb3 + w50 / 2.0, 2)

    len35_f1 = round(phase_3p5_mm + bpf35_coup_len_mm, 1)
    len35_r = round(2.0 * bpf35_coup_len_mm + xclear, 1)
    x35_r1 = round(x_tee + phase_3p5_mm, 1)
    x35_r2 = round(x_tee + len35_f1 + xclear, 1)
    x35_f2 = round(x35_r1 + len35_r + xclear, 1)
    x35_end = round(x35_r2 + len35_r + 4.0, 1)

    total_x = round(max(x24_end, x35_end), 1)

    rects = [
        [0.0, round(-w50 / 2.0, 2), x_tee, w50],
        [round(x_tee - w50 / 2.0, 2), round(-branch_y - w50 / 2.0, 2), w50, round(2.0 * branch_y + w50, 2)],
        # 2.4 GHz BPF channel
        [x_tee, yu0, len24_f1, w50],
        [x24_r1, yu1, len24_r, w_res_mm],
        [x24_r2, yu2, len24_r, w_res_mm],
        [x24_f2, yu3, round(total_x - x24_f2, 2), w50],
        # 3.5 GHz BPF channel
        [x_tee, yb0, len35_f1, w50],
        [x35_r1, yb1, len35_r, w_res_mm],
        [x35_r2, yb2, len35_r, w_res_mm],
        [x35_f2, yb3, round(total_x - x35_f2, 2), w50],
    ]

    spec = {
        "case_id": case_id,
        "family_id": "diplexer",
        "design_name": "DiplexerV2",
        "board_mm": [0.0, round(p3_y - 6.0, 1), total_x, round(p2_y + 6.0, 1)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50},
            {"name": "P2", "axis": "X", "x": total_x, "y": p2_y, "width": w50},
            {"name": "P3", "axis": "X", "x": total_x, "y": p3_y, "width": w50},
        ],
        "center_ghz": 2.95,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 40.0,
        "airbox_margin_z_mm": 35.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "dual_bpf_diplexer_2p4_3p5_v2",
        "units": "mm",
        "parameters": {
            "phase_2p4_mm": phase_2p4_mm,
            "phase_3p5_mm": phase_3p5_mm,
            "bpf24_coup_len_mm": bpf24_coup_len_mm,
            "bpf35_coup_len_mm": bpf35_coup_len_mm,
            "gap_outer_mm": gap_outer_mm,
            "gap_inner_mm": gap_inner_mm,
        },
    }
    return spec, ir


def evaluate_diplexer_v2(ts: dict[str, Any]) -> dict[str, Any]:
    freqs = ts["freqs_ghz"]
    s = ts["S"]

    def _idx(target_f: float) -> int:
        return min(range(len(freqs)), key=lambda i: abs(float(freqs[i]) - target_f))

    def _db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    i24, i35 = _idx(2.4), _idx(3.5)
    m24, m35 = s[i24], s[i35]
    defs = [
        ("S21_2p4_db", _db(m24[1, 0]), float(freqs[i24]), -2.5, "dB", "gte"),
        ("S11_2p4_db", _db(m24[0, 0]), float(freqs[i24]), -10.0, "dB", "lte"),
        ("S31_2p4_db", _db(m24[2, 0]), float(freqs[i24]), -15.0, "dB", "lte"),
        ("S31_3p5_db", _db(m35[2, 0]), float(freqs[i35]), -2.5, "dB", "gte"),
        ("S11_3p5_db", _db(m35[0, 0]), float(freqs[i35]), -10.0, "dB", "lte"),
        ("S21_3p5_db", _db(m35[1, 0]), float(freqs[i35]), -15.0, "dB", "lte"),
        ("iso_S32_worst_db", max(_db(m24[2, 1]), _db(m35[2, 1])), float(freqs[i24]), -15.0, "dB", "lte"),
    ]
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
        "evaluation_points_ghz": [float(freqs[i24]), float(freqs[i35])],
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
    }


def ms_to_siw_v2_spec(
    case_id: str = "ms_to_siw_v2",
    *,
    via_row_half_y_mm: float = 9.2,
    siw_len_mm: float = 20.4,
    via_pitch_mm: float = 1.2,
    taper_len_mm: float = 6.0,
    taper_width_mm: float = 3.6,
    feed_len_mm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """5.8 GHz back-to-back Microstrip-to-SIW transition with Ø 0.6 mm cylindrical via fence."""
    w50 = 1.6
    siw_plate_half_y = round(via_row_half_y_mm + 0.8, 1)  # 0.5 mm annular copper clearance outside Ø0.6 vias
    x_t1_start = feed_len_mm
    x_siw_start = round(x_t1_start + taper_len_mm, 1)
    x_siw_end = round(x_siw_start + siw_len_mm, 1)
    x_t2_end = round(x_siw_end + taper_len_mm, 1)
    total_x = round(x_t2_end + feed_len_mm, 1)

    rects = [
        [0.0, round(-w50 / 2.0, 2), feed_len_mm, w50],
        [x_siw_start, -siw_plate_half_y, siw_len_mm, round(2.0 * siw_plate_half_y, 2)],
        [x_t2_end, round(-w50 / 2.0, 2), feed_len_mm, w50],
    ]
    polygons = [
        [
            [x_t1_start, -w50 / 2.0],
            [x_siw_start, -taper_width_mm / 2.0],
            [x_siw_start, taper_width_mm / 2.0],
            [x_t1_start, w50 / 2.0],
        ],
        [
            [x_siw_end, -taper_width_mm / 2.0],
            [x_t2_end, -w50 / 2.0],
            [x_t2_end, w50 / 2.0],
            [x_siw_end, taper_width_mm / 2.0],
        ],
    ]
    vias = []
    vx = round(x_siw_start + 0.6, 2)
    while vx <= x_siw_end - 0.6 + 1e-6:
        vias.append({"x": vx, "y": via_row_half_y_mm, "radius": 0.3})
        vias.append({"x": vx, "y": -via_row_half_y_mm, "radius": 0.3})
        vx = round(vx + via_pitch_mm, 2)

    spec = {
        "case_id": case_id,
        "family_id": "ms_to_siw",
        "design_name": "MS_SIW_V2",
        "board_mm": [0.0, round(-(siw_plate_half_y + 4.0), 1), total_x, round(siw_plate_half_y + 4.0, 1)],
        "rects": rects,
        "polygons": polygons,
        "vias": vias,
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": w50},
        ],
        "center_ghz": 5.8,
        "start_ghz": 3.0,
        "stop_ghz": 8.0,
        "points": 251,
        "airbox_margin_xy_mm": 25.0,
        "airbox_margin_z_mm": 25.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "microstrip_to_siw_5p8_v2",
        "units": "mm",
        "parameters": {
            "via_row_half_y_mm": via_row_half_y_mm,
            "siw_len_mm": siw_len_mm,
            "via_pitch_mm": via_pitch_mm,
            "taper_len_mm": taper_len_mm,
            "taper_width_mm": taper_width_mm,
            "feed_len_mm": feed_len_mm,
            "via_diameter_mm": 0.6,
        },
    }
    return spec, ir


def evaluate_siw_v2(ts: dict[str, Any]) -> dict[str, Any]:
    freqs = ts["freqs_ghz"]
    s = ts["S"]

    def _db(z: complex) -> float:
        return 20.0 * math.log10(max(abs(z), 1e-15))

    sel = [i for i, f in enumerate(freqs) if 5.5 - 1e-7 <= f <= 6.1 + 1e-7]
    s11_l = [_db(s[i, 0, 0]) for i in sel]
    s21_l = [_db(s[i, 1, 0]) for i in sel]
    f_l = [float(freqs[i]) for i in sel]
    i30 = min(range(len(freqs)), key=lambda i: abs(float(freqs[i]) - 3.0))
    defs = [
        ("S11_5p5_6p1_worst_db", max(s11_l), f_l[s11_l.index(max(s11_l))], -15.0, "dB", "lte"),
        ("S21_5p5_6p1_worst_db", min(s21_l), f_l[s21_l.index(min(s21_l))], -1.5, "dB", "gte"),
        ("S21_3p0_cutoff_db", _db(s[i30, 1, 0]), float(freqs[i30]), -20.0, "dB", "lte"),
    ]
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
        "evaluation_band_ghz": [5.5, 6.1],
        "frequency_points": len(sel),
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
    }


def patch_antenna_v2_spec(
    case_id: str = "patch_antenna_v2",
    *,
    patch_len_mm: float = 22.0,
    patch_width_mm: float = 28.0,
    inset_depth_mm: float = 7.2,
    inset_gap_mm: float = 0.8,
    feed_len_mm: float = 10.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """3.5 GHz inset-fed microstrip patch antenna on RO4350B with far-field InfiniteSphere setup."""
    w50 = 1.6
    y_half = round(patch_width_mm / 2.0, 2)
    slot_outer = round(w50 / 2.0 + inset_gap_mm, 2)
    # Build patch out of 3 non-overlapping rectangles around the inset notch + 50-ohm feed
    rects = [
        # Feed from flush left edge x=0 into inset depth
        [0.0, round(-w50 / 2.0, 2), round(feed_len_mm + inset_depth_mm, 2), w50],
        # Top patch wing over inset region
        [feed_len_mm, slot_outer, inset_depth_mm, round(y_half - slot_outer, 2)],
        # Bottom patch wing over inset region
        [feed_len_mm, -y_half, inset_depth_mm, round(y_half - slot_outer, 2)],
        # Main rear body of patch beyond inset_depth
        [round(feed_len_mm + inset_depth_mm - 0.1, 2), -y_half, round(patch_len_mm - inset_depth_mm + 0.1, 2), patch_width_mm],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "patch_antenna",
        "design_name": "PatchAntennaV2",
        "board_mm": [0.0, -24.0, round(feed_len_mm + patch_len_mm + 16.0, 1), 24.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50},
        ],
        "center_ghz": 3.5,
        "start_ghz": 3.0,
        "stop_ghz": 4.0,
        "points": 201,
        "airbox_margin_xy_mm": 35.0,
        "airbox_margin_z_mm": 35.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "inset_fed_patch_antenna_3p5_v2",
        "units": "mm",
        "parameters": {
            "patch_len_mm": patch_len_mm,
            "patch_width_mm": patch_width_mm,
            "inset_depth_mm": inset_depth_mm,
            "inset_gap_mm": inset_gap_mm,
            "feed_len_mm": feed_len_mm,
        },
    }
    return spec, ir


def evaluate_patch_v2(ts: dict[str, Any], ff_summary: dict[str, Any]) -> dict[str, Any]:
    freqs = ts["freqs_ghz"]
    s11_db = [20.0 * math.log10(max(abs(z), 1e-15)) for z in ts["S"][:, 0, 0]]
    i_res = min(range(len(freqs)), key=lambda i: s11_db[i])
    f_res = float(freqs[i_res])
    i_35 = min(range(len(freqs)), key=lambda i: abs(float(freqs[i]) - 3.5))
    broadside_rg = float(ff_summary["broadside_realized_gain_dbi"])
    defs = [
        ("S11_3p5_db", s11_db[i_35], float(freqs[i_35]), -15.0, "dB", "lte"),
        ("resonance_offset_ghz", abs(f_res - 3.5), f_res, 0.03, "GHz", "lte"),
        ("broadside_realized_gain_dbi", broadside_rg, 3.5, 5.0, "dBi", "gte"),
    ]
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
        "evaluation_frequency_ghz": 3.5,
        "all_constraints_passed": all(r["passed"] for r in rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": rows,
        "extra": {
            "f_res_ghz": f_res,
            "s11_min_db": float(s11_db[i_res]),
            "far_field": ff_summary,
        },
    }


def run_wave3() -> list[dict[str, Any]]:
    results = []

    # 11. marchand_balun_v2
    def _solve_mb(params: dict[str, Any]) -> dict[str, Any]:
        spec, ir = marchand_balun_v2_spec(**params)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s3p", n_ports=3)
        m = evaluate_balun_v2(ts, band_ghz=(3.4, 3.6))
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

    mb_cands = [
        {"coupled_len_mm": 12.8, "w_coup_mm": 0.3, "w_qwt_mm": 0.2, "qwt_len_mm": 12.4},
        {"coupled_len_mm": 13.0, "w_coup_mm": 0.4, "w_qwt_mm": 0.2, "qwt_len_mm": 12.6},
        {"coupled_len_mm": 13.0, "w_coup_mm": 0.3, "w_qwt_mm": 0.3, "qwt_len_mm": 12.6},
    ]
    res_mb = None
    for cand in mb_cands:
        res_mb = _solve_mb(cand)
        if res_mb["passed"]:
            break
    results.append(res_mb)

    # 12. gysel_divider_0805_v2
    gy_cands = [
        {"arm_70_len_mm": 11.2, "shunt_50_len_mm": 11.8, "bridge_35_len_mm": 24.4, "w35_mm": 1.6, "res_ohm": 90.0},
        {"arm_70_len_mm": 11.4, "shunt_50_len_mm": 12.0, "bridge_35_len_mm": 25.0, "w35_mm": 1.6, "res_ohm": 90.0},
        {"arm_70_len_mm": 11.0, "shunt_50_len_mm": 11.6, "bridge_35_len_mm": 23.6, "w35_mm": 1.6, "res_ohm": 100.0},
        {"arm_70_len_mm": 11.6, "shunt_50_len_mm": 12.0, "bridge_35_len_mm": 25.6, "w35_mm": 1.6, "res_ohm": 80.0},
    ]
    res_gy = None
    for cand in gy_cands:
        spec, ir = gysel_divider_0805_v2_spec(**cand)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s3p", n_ports=3)
        m = evaluate_wilkinson_v2(ts, band_ghz=(3.325, 3.675))
        hf.write_json(final / "metrics.json", m)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        ev["metrics"] = m
        hf.write_json(final / "evidence.json", ev)
        res_gy = {
            "case_id": spec["case_id"],
            "family_id": spec["family_id"],
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "params": ir["parameters"],
            "archive": str(final),
        }
        if res_gy["passed"]:
            break
    results.append(res_gy)

    # 13. diplexer_2p4_3p5_v2
    dp_cands = [
        {"phase_2p4_mm": 1.6, "phase_3p5_mm": 20.0, "bpf24_coup_len_mm": 19.7, "bpf35_coup_len_mm": 13.3},
        {"phase_2p4_mm": 1.6, "phase_3p5_mm": 20.0, "bpf24_coup_len_mm": 19.7, "bpf35_coup_len_mm": 13.4},
        {"phase_2p4_mm": 1.6, "phase_3p5_mm": 19.4, "bpf24_coup_len_mm": 19.7, "bpf35_coup_len_mm": 13.3},
    ]
    res_dp = None
    for cand in dp_cands:
        spec, ir = diplexer_2p4_3p5_v2_spec(**cand)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s3p", n_ports=3)
        m = evaluate_diplexer_v2(ts)
        hf.write_json(final / "metrics.json", m)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        ev["metrics"] = m
        hf.write_json(final / "evidence.json", ev)
        res_dp = {
            "case_id": spec["case_id"],
            "family_id": spec["family_id"],
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "params": ir["parameters"],
            "archive": str(final),
        }
        if res_dp["passed"]:
            break
    results.append(res_dp)

    # 14. ms_to_siw_v2
    siw_cands = [
        {"taper_len_mm": 8.0, "taper_width_mm": 4.0},
        {"taper_len_mm": 6.0, "taper_width_mm": 3.6},
        {"taper_len_mm": 7.0, "taper_width_mm": 3.4},
    ]
    res_siw = None
    for cand in siw_cands:
        spec, ir = ms_to_siw_v2_spec(**cand)
        final = build_and_solve_planar(spec, ir)
        ts = parse_touchstone(final / "native.s2p", n_ports=2)
        m = evaluate_siw_v2(ts)
        hf.write_json(final / "metrics.json", m)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        ev["metrics"] = m
        hf.write_json(final / "evidence.json", ev)
        res_siw = {
            "case_id": spec["case_id"],
            "family_id": spec["family_id"],
            "passed": m["all_constraints_passed"],
            "pvs": m["pvs"],
            "metrics": m["metrics"],
            "params": ir["parameters"],
            "archive": str(final),
        }
        if res_siw["passed"]:
            break
    results.append(res_siw)

    # 15. patch_antenna_v2
    def _solve_patch(params: dict[str, Any]) -> dict[str, Any]:
        spec, ir = patch_antenna_v2_spec(**params)
        final = build_and_solve_planar(spec, ir, solve_farfield=True)
        ts = parse_touchstone(final / "native.s1p", n_ports=1)
        ff = json.loads((final / "far_field_summary.json").read_text(encoding="utf-8-sig"))
        m = evaluate_patch_v2(ts, ff)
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

    p_params = {"patch_len_mm": 22.1, "patch_width_mm": 28.0, "inset_depth_mm": 7.2}
    res_patch = _solve_patch(p_params)
    for _ in range(2):
        if res_patch["passed"]:
            break
        f_res = float(res_patch["extra"]["f_res_ghz"])
        new_L = round(p_params["patch_len_mm"] * (f_res / 3.5), 1)
        s11_min = float(res_patch["extra"]["s11_min_db"])
        new_inset = p_params["inset_depth_mm"]
        if abs(new_L - p_params["patch_len_mm"]) < 0.15 and s11_min > -15.0:
            new_inset = round(new_inset - 1.0, 1)
        p_params = {**p_params, "patch_len_mm": new_L, "inset_depth_mm": new_inset}
        res_patch = _solve_patch(p_params)
    results.append(res_patch)

    return results


if __name__ == "__main__":
    print(json.dumps(run_wave3(), ensure_ascii=False, indent=2))
