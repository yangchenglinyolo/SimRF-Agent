"""Wave 1A (2.4 GHz core 5 models): unified port convention, cylindrical via, flush board, zero overlap."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.passive_families import evaluate_passive_2port
from tools.hfss import hfss_common as hf

from .hfss_planar_v2 import ARCHIVE_V2, build_and_solve_planar


def open_match_v2_spec(
    case_id: str = "open_match_v2",
    *,
    stub_length_mm: float = 6.9,
    line_d_mm: float = 25.8,
    stub_width_mm: float = 1.6,
    feed_len_mm: float = 8.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """2.4 GHz open-stub matching network with flush board-edge 50-ohm ports."""
    total_x = round(feed_len_mm + line_d_mm, 1)
    y_margin = round(max(6.0, stub_length_mm + 4.0), 1)
    rects = [
        [0.0, -0.8, total_x, 1.6],
        [round(feed_len_mm - stub_width_mm / 2.0, 2), 0.0, stub_width_mm, stub_length_mm],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "stub_matching",
        "design_name": "OpenStubMatchV2",
        "board_mm": [0.0, -y_margin, total_x, y_margin],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": 1.6},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 45.0,
        "airbox_margin_z_mm": 40.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "open_shunt_stub_match_2p4_v2",
        "units": "mm",
        "parameters": {
            "feed_len_mm": feed_len_mm,
            "line_d_mm": line_d_mm,
            "stub_length_mm": stub_length_mm,
            "stub_width_mm": stub_width_mm,
            "short_via": False,
        },
    }
    return spec, ir


def short_match_v2_spec(
    case_id: str = "short_match_v2",
    *,
    stub_length_mm: float = 11.5,
    line_d_mm: float = 11.4,
    stub_width_mm: float = 1.6,
    feed_len_mm: float = 8.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """2.4 GHz short-stub matching network with cylindrical Ø 0.6 mm plated via (>=0.3 mm annular ring)."""
    total_x = round(feed_len_mm + line_d_mm, 1)
    y_margin = round(max(6.0, stub_length_mm + 4.0), 1)
    via_y = round(stub_length_mm - 0.6, 1)  # Ø0.6mm (r=0.3) -> 0.3 mm copper annular ring to stub tip
    rects = [
        [0.0, -0.8, total_x, 1.6],
        [round(feed_len_mm - stub_width_mm / 2.0, 2), 0.0, stub_width_mm, stub_length_mm],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "stub_matching",
        "design_name": "ShortStubMatchV2",
        "board_mm": [0.0, -y_margin, total_x, y_margin],
        "rects": rects,
        "polygons": [],
        "vias": [{"x": feed_len_mm, "y": via_y, "radius": 0.3}],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": total_x, "y": 0.0, "width": 1.6},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 45.0,
        "airbox_margin_z_mm": 40.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "short_shunt_stub_match_2p4_v2",
        "units": "mm",
        "parameters": {
            "feed_len_mm": feed_len_mm,
            "line_d_mm": line_d_mm,
            "stub_length_mm": stub_length_mm,
            "stub_width_mm": stub_width_mm,
            "via_diameter_mm": 0.6,
            "short_via": True,
        },
    }
    return spec, ir


def two_section_v2_spec(
    case_id: str = "two_section_v2",
    *,
    sec1_length_mm: float = 18.7,
    sec1_width_mm: float = 1.3,
    sec2_length_mm: float = 19.1,
    sec2_width_mm: float = 0.7,
    in_feed_mm: float = 4.0,
    out_feed_mm: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """2.4 GHz two-section QWT with >=4.0 mm 100-ohm output feed and flush board-edge ports."""
    parts = [
        (in_feed_mm, 1.6),
        (sec1_length_mm, sec1_width_mm),
        (sec2_length_mm, sec2_width_mm),
        (out_feed_mm, 0.4),
    ]
    x = 0.0
    rects = []
    for length, width in parts:
        rects.append([round(x, 3), round(-width / 2.0, 3), length, width])
        x = round(x + length, 1)
    spec = {
        "case_id": case_id,
        "family_id": "two_section_transformer",
        "design_name": "TwoSectionQWT_V2",
        "board_mm": [0.0, -8.0, x, 8.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": x, "y": 0.0, "width": 0.4},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 45.0,
        "airbox_margin_z_mm": 40.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "two_section_qwt_2p4_v2",
        "units": "mm",
        "parameters": {
            "in_feed_mm": in_feed_mm,
            "sec1_length_mm": sec1_length_mm,
            "sec1_width_mm": sec1_width_mm,
            "sec2_length_mm": sec2_length_mm,
            "sec2_width_mm": sec2_width_mm,
            "out_feed_mm": out_feed_mm,
        },
    }
    return spec, ir


def stepped_lpf_v2_spec(
    case_id: str = "stepped_lpf_v2",
    *,
    cap_length_mm: float = 7.8,
    cap_width_mm: float = 4.7,
    ind_width_mm: float = 0.5,
    end_ind_length_mm: float = 3.4,
    mid_ind_length_mm: float = 10.9,
    feed_len_mm: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """2.4 GHz 5-section stepped-impedance LPF with flush board-edge 50-ohm ports."""
    parts = [
        (feed_len_mm, 1.6),
        (end_ind_length_mm, ind_width_mm),
        (cap_length_mm, cap_width_mm),
        (mid_ind_length_mm, ind_width_mm),
        (cap_length_mm, cap_width_mm),
        (end_ind_length_mm, ind_width_mm),
        (feed_len_mm, 1.6),
    ]
    x = 0.0
    rects = []
    for length, width in parts:
        rects.append([round(x, 3), round(-width / 2.0, 3), length, width])
        x = round(x + length, 1)
    spec = {
        "case_id": case_id,
        "family_id": "stepped_impedance_lpf",
        "design_name": "SteppedLPF_V2",
        "board_mm": [0.0, -9.0, x, 9.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": x, "y": 0.0, "width": 1.6},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 45.0,
        "airbox_margin_z_mm": 40.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "stepped_impedance_lpf_2p4_v2",
        "units": "mm",
        "parameters": {
            "feed_len_mm": feed_len_mm,
            "cap_length_mm": cap_length_mm,
            "cap_width_mm": cap_width_mm,
            "ind_width_mm": ind_width_mm,
            "end_ind_length_mm": end_ind_length_mm,
            "mid_ind_length_mm": mid_ind_length_mm,
        },
    }
    return spec, ir


def coupled_bpf_v2_spec(
    case_id: str = "coupled_bpf_v2",
    *,
    coupled_len_mm: float = 19.7,
    gap_outer_mm: float = 0.3,
    gap_inner_mm: float = 0.3,
    res_width_mm: float = 1.4,
    x_clear_mm: float = 0.4,
    feed_ext_mm: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strictly symmetric 2.4 GHz 3-section coupled-line BPF with zero x-overlap."""
    w_feed = 1.6
    # Feed1 from x=0 to feed_ext + coupled_len
    x_f1 = 0.0
    len_f1 = round(feed_ext_mm + coupled_len_mm, 1)
    # Res1 starts at feed_ext, length = 2*coupled_len + x_clear
    x_r1 = feed_ext_mm
    len_r = round(2.0 * coupled_len_mm + x_clear_mm, 1)
    # Res2 starts after Feed1 tail + x_clear_mm
    x_r2 = round(len_f1 + x_clear_mm, 1)
    # Feed2 starts after Res1 tail + x_clear_mm, ends at x_r2 + len_r + feed_ext_mm
    x_f2 = round(x_r1 + len_r + x_clear_mm, 1)
    total_x = round(x_r2 + len_r + feed_ext_mm, 1)
    len_f2 = round(total_x - x_f2, 1)
    assert math.isclose(len_f1, len_f2, abs_tol=1e-6), (len_f1, len_f2)

    y0 = -w_feed / 2.0
    y1 = round(w_feed / 2.0 + gap_outer_mm, 2)
    y2 = round(y1 + res_width_mm + gap_inner_mm, 2)
    y3 = round(y2 + res_width_mm + gap_outer_mm, 2)
    p2_y = round(y3 + w_feed / 2.0, 2)

    rects = [
        [x_f1, y0, len_f1, w_feed],
        [x_r1, y1, len_r, res_width_mm],
        [x_r2, y2, len_r, res_width_mm],
        [x_f2, y3, len_f2, w_feed],
    ]
    spec = {
        "case_id": case_id,
        "family_id": "parallel_coupled_bpf",
        "design_name": "CoupledBPF_V2",
        "board_mm": [0.0, round(-6.0, 1), total_x, round(p2_y + 6.0, 1)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w_feed},
            {"name": "P2", "axis": "X", "x": total_x, "y": p2_y, "width": w_feed},
        ],
        "center_ghz": 2.4,
        "start_ghz": 1.2,
        "stop_ghz": 4.8,
        "points": 301,
        "airbox_margin_xy_mm": 45.0,
        "airbox_margin_z_mm": 40.0,
    }
    ir = {
        "design_id": case_id,
        "revision": 2,
        "topology": "symmetric_3sec_coupled_bpf_2p4_v2",
        "units": "mm",
        "parameters": {
            "coupled_len_mm": coupled_len_mm,
            "gap_outer_mm": gap_outer_mm,
            "gap_inner_mm": gap_inner_mm,
            "res_width_mm": res_width_mm,
            "x_clear_mm": x_clear_mm,
            "feed_ext_mm": feed_ext_mm,
        },
    }
    return spec, ir


def solve_and_eval_2port(spec: dict[str, Any], ir: dict[str, Any]) -> dict[str, Any]:
    final = build_and_solve_planar(spec, ir)
    ts = parse_touchstone(final / "native.s2p", n_ports=2)
    m = evaluate_passive_2port(spec["family_id"], ts)
    hf.write_json(final / "metrics.json", m)
    ev_path = final / "evidence.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8-sig"))
    ev["metrics"] = m
    hf.write_json(ev_path, ev)
    return {
        "case_id": spec["case_id"],
        "family_id": spec["family_id"],
        "passed": m["all_constraints_passed"],
        "pvs": m["pvs"],
        "metrics": m["metrics"],
        "extra": m.get("extra"),
        "archive": str(final),
    }


def run_wave1a() -> list[dict[str, Any]]:
    results = []
    # 1. open_match_v2
    results.append(solve_and_eval_2port(*open_match_v2_spec()))
    # 2. short_match_v2
    results.append(solve_and_eval_2port(*short_match_v2_spec()))
    # 3. two_section_v2
    results.append(solve_and_eval_2port(*two_section_v2_spec()))
    # 4. stepped_lpf_v2
    results.append(solve_and_eval_2port(*stepped_lpf_v2_spec()))

    # 5. coupled_bpf_v2 with bounded <=4-iteration HFSS tuning if needed
    bpf_res = solve_and_eval_2port(*coupled_bpf_v2_spec())
    if not bpf_res["passed"]:
        for cand in [
            {"coupled_len_mm": 19.6, "gap_outer_mm": 0.3, "gap_inner_mm": 0.3},
            {"coupled_len_mm": 19.8, "gap_outer_mm": 0.3, "gap_inner_mm": 0.2},
        ]:
            bpf_res = solve_and_eval_2port(*coupled_bpf_v2_spec(**cand))
            if bpf_res["passed"]:
                break
    results.append(bpf_res)
    return results


if __name__ == "__main__":
    out = run_wave1a()
    print(json.dumps(out, ensure_ascii=False, indent=2))
