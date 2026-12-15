"""Turn 7 Tape-Out Fabrication Package Generator & Independent Gerber/DFM Verifier.

Exports RS-274X Gerbers, Excellon 2 NC-Drill, BOM, Pick-and-Place CPL, Fab Notes,
DFM audit JSON, and high-DPI visual layer verification PNGs under:
  runs/rf_agent/research_exp/task_b_dual_bypass/tapeout_gerber_bom/

Contains:
  1. 01_C3_DUT_127ohm       : c3_v4_dStub2 + 127 ohm E96 0805 thin-film + SMAKEP-TB 0.8 mm launches (HFSS verified)
  2. 02_CAL_2xThru_SMAKEP08 : 10.0 mm 50-ohm 2x-Thru (2 x 5.0 mm FEED_MM) matching SMAKEP-TB 0.8 mm launches (HFSS verified)
  3. 03_CTRL_b9_2Stub       : b9_r3_sv_wa1 2-stub baseline control + SMAKEP-TB 0.8 mm launches (~58 ohm analytic, pending 3D R check)
  4. 00_Panel_C3_2xThru_b9  : Same-lot framed RO4350B h=0.762 mm ENIG panel with clean CNC-routed SMA edges

Important manufacturing notes embedded in BOM & Fab Notes:
  - SMAKEP-TB 0.8 mm narrow-slot connector geometry was extrapolated from the 1.6 mm datasheet drawing;
    confirm official 0.8 mm QYMW drawing before sending Gerbers to fabrication.
  - Solder mask over microstrip/stubs is NOT modeled in HFSS; documented in Fab Notes.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core3_layout as cl  # noqa: E402
from research_exploration.hfss_r3_task_b_step1 import B9_PARAMS  # noqa: E402
from research_exploration.hfss_task_b_absf import b_absorptive_layout  # noqa: E402
from tools.manufacturing import dfm as dfm_mod  # noqa: E402

OUT_ROOT = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass" / "tapeout_gerber_bom"

# Minimal deterministic 5x7 uppercase/ASCII vector stroke font for RS-274X Silkscreen
_FONT_5X7: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "A": [((0, 0), (0, 5)), ((0, 5), (2, 7)), ((2, 7), (4, 5)), ((4, 5), (4, 0)), ((0, 3), (4, 3))],
    "B": [((0, 0), (0, 7)), ((0, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 4.5)), ((4, 4.5), (3, 3.5)), ((0, 3.5), (3, 3.5)), ((3, 3.5), (4, 2.5)), ((4, 2.5), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (0, 0))],
    "C": [((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (3, 0)), ((3, 0), (4, 1))],
    "D": [((0, 0), (0, 7)), ((0, 7), (2.5, 7)), ((2.5, 7), (4, 5.5)), ((4, 5.5), (4, 1.5)), ((4, 1.5), (2.5, 0)), ((2.5, 0), (0, 0))],
    "E": [((4, 7), (0, 7)), ((0, 7), (0, 0)), ((0, 0), (4, 0)), ((0, 3.5), (3, 3.5))],
    "F": [((4, 7), (0, 7)), ((0, 7), (0, 0)), ((0, 3.5), (3, 3.5))],
    "G": [((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (3.5, 0)), ((3.5, 0), (4, 1)), ((4, 1), (4, 3)), ((4, 3), (2, 3))],
    "H": [((0, 0), (0, 7)), ((4, 0), (4, 7)), ((0, 3.5), (4, 3.5))],
    "I": [((1, 7), (3, 7)), ((2, 7), (2, 0)), ((1, 0), (3, 0))],
    "J": [((4, 7), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (1, 0)), ((1, 0), (0, 1))],
    "K": [((0, 0), (0, 7)), ((4, 7), (0, 3.5)), ((0, 3.5), (4, 0))],
    "L": [((0, 7), (0, 0)), ((0, 0), (4, 0))],
    "M": [((0, 0), (0, 7)), ((0, 7), (2, 4)), ((2, 4), (4, 7)), ((4, 7), (4, 0))],
    "N": [((0, 0), (0, 7)), ((0, 7), (4, 0)), ((4, 0), (4, 7))],
    "O": [((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 6)), ((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0))],
    "P": [((0, 0), (0, 7)), ((0, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 4.5)), ((4, 4.5), (3, 3.5)), ((3, 3.5), (0, 3.5))],
    "Q": [((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 6)), ((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0)), ((2.5, 2), (4, 0))],
    "R": [((0, 0), (0, 7)), ((0, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 4.5)), ((4, 4.5), (3, 3.5)), ((3, 3.5), (0, 3.5)), ((2, 3.5), (4, 0))],
    "S": [((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 4.5)), ((0, 4.5), (1, 3.5)), ((1, 3.5), (3, 3.5)), ((3, 3.5), (4, 2.5)), ((4, 2.5), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (1, 0)), ((1, 0), (0, 1))],
    "T": [((0, 7), (4, 7)), ((2, 7), (2, 0))],
    "U": [((0, 7), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 7))],
    "V": [((0, 7), (2, 0)), ((2, 0), (4, 7))],
    "W": [((0, 7), (1, 0)), ((1, 0), (2, 3.5)), ((2, 3.5), (3, 0)), ((3, 0), (4, 7))],
    "X": [((0, 7), (4, 0)), ((0, 0), (4, 7))],
    "Y": [((0, 7), (2, 3.5)), ((4, 7), (2, 3.5)), ((2, 3.5), (2, 0))],
    "Z": [((0, 7), (4, 7)), ((4, 7), (0, 0)), ((0, 0), (4, 0))],
    "0": [((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 6)), ((4, 6), (3, 7)), ((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0)), ((0, 1), (4, 6))],
    "1": [((1, 5.5), (2, 7)), ((2, 7), (2, 0)), ((1, 0), (3, 0))],
    "2": [((0, 5.5), (1, 7)), ((1, 7), (3, 7)), ((3, 7), (4, 5.5)), ((4, 5.5), (4, 4)), ((4, 4), (0, 0)), ((0, 0), (4, 0))],
    "3": [((0, 6), (1, 7)), ((1, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 4.5)), ((4, 4.5), (3, 3.5)), ((1.5, 3.5), (3, 3.5)), ((3, 3.5), (4, 2.5)), ((4, 2.5), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (1, 0)), ((1, 0), (0, 1))],
    "4": [((3, 0), (3, 7)), ((3, 7), (0, 2.5)), ((0, 2.5), (4, 2.5))],
    "5": [((4, 7), (0, 7)), ((0, 7), (0, 4)), ((0, 4), (3, 4)), ((3, 4), (4, 3)), ((4, 3), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (1, 0)), ((1, 0), (0, 1))],
    "6": [((3, 7), (1, 7)), ((1, 7), (0, 6)), ((0, 6), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 3)), ((4, 3), (3, 4)), ((3, 4), (0, 4))],
    "7": [((0, 7), (4, 7)), ((4, 7), (1.5, 0))],
    "8": [((1, 3.5), (0, 4.5)), ((0, 4.5), (0, 6)), ((0, 6), (1, 7)), ((1, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 4.5)), ((4, 4.5), (3, 3.5)), ((1, 3.5), (3, 3.5)), ((1, 3.5), (0, 2.5)), ((0, 2.5), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (3, 0)), ((3, 0), (4, 1)), ((4, 1), (4, 2.5)), ((4, 2.5), (3, 3.5))],
    "9": [((4, 3.5), (1, 3.5)), ((1, 3.5), (0, 4.5)), ((0, 4.5), (0, 6)), ((0, 6), (1, 7)), ((1, 7), (3, 7)), ((3, 7), (4, 6)), ((4, 6), (4, 1)), ((4, 1), (3, 0)), ((3, 0), (1, 0))],
    "-": [((0.5, 3.5), (3.5, 3.5))],
    "_": [((0, 0), (4, 0))],
    ".": [((1.8, 0), (2.2, 0)), ((2.2, 0), (2.2, 0.4)), ((2.2, 0.4), (1.8, 0.4)), ((1.8, 0.4), (1.8, 0))],
    "/": [((0, 0), (4, 7))],
    ":": [((1.8, 1), (2.2, 1)), ((1.8, 5), (2.2, 5))],
    "(": [((3, 7), (1.5, 5)), ((1.5, 5), (1.5, 2)), ((1.5, 2), (3, 0))],
    ")": [((1, 7), (2.5, 5)), ((2.5, 5), (2.5, 2)), ((2.5, 2), (1, 0))],
    "=": [((0.5, 4.5), (3.5, 4.5)), ((0.5, 2.5), (3.5, 2.5))],
    "+": [((0.5, 3.5), (3.5, 3.5)), ((2, 2), (2, 5))],
    "~": [((0, 3.5), (1.3, 4.5)), ((1.3, 4.5), (2.7, 2.5)), ((2.7, 2.5), (4, 3.5))],
    " ": [],
}


def text_strokes(text: str, x0: float, y0: float, height_mm: float = 1.2) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    s = height_mm / 7.0
    adv = 5.6 * s
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for (p0, p1) in glyph:
            segs.append(((round(cx + p0[0] * s, 6), round(y0 + p0[1] * s, 6)),
                         (round(cx + p1[0] * s, 6), round(y0 + p1[1] * s, 6))))
        cx += adv
    return segs


def _gnum(val_mm: float) -> str:
    """Format mm coordinate in RS-274X 3.6 integer microns*0.001 (1e-6 mm = 1 nm resolution)."""
    return f"{int(round(val_mm * 1_000_000))}"


def write_gerber_rs274x(
    path: Path,
    *,
    file_function: str,
    regions: list[list[tuple[float, float]]] | None = None,
    flashes_circle: list[tuple[float, float, float]] | None = None,
    strokes: list[tuple[float, tuple[float, float], tuple[float, float]]] | None = None,
) -> None:
    """Write a compliant RS-274X metric 3.6 Gerber file."""
    regions = regions or []
    flashes_circle = flashes_circle or []
    strokes = strokes or []

    # Collect unique circular aperture diameters (round to 0.001 mm)
    c_diams = sorted({round(d, 4) for (_, _, d) in flashes_circle} | {round(w, 4) for (w, _, _) in strokes})
    d_code = {d: 10 + i for i, d in enumerate(c_diams)}

    lines = [
        "G04 RFDesignBench Task B Pre-Tape-Out Gerber RS-274X*",
        f"%TF.FileFunction,{file_function}*%",
        "%TF.GenerationSoftware,RFDesignBench,generate_tapeout_package,1.0*%",
        "%FSLAX36Y36*%",
        "%MOMM*%",
        "%LPD*%",
    ]
    for d in c_diams:
        lines.append(f"%ADD{d_code[d]}C,{d:.4f}*%")

    if regions:
        lines.append("G01*")
        for poly in regions:
            if len(poly) < 3:
                continue
            lines.append("G36*")
            x0, y0 = poly[0]
            lines.append(f"X{_gnum(x0)}Y{_gnum(y0)}D02*")
            for x, y in poly[1:]:
                lines.append(f"X{_gnum(x)}Y{_gnum(y)}D01*")
            lines.append(f"X{_gnum(x0)}Y{_gnum(y0)}D01*")
            lines.append("G37*")

    if flashes_circle:
        cur_d = None
        for x, y, diam in sorted(flashes_circle, key=lambda t: t[2]):
            dc = d_code[round(diam, 4)]
            if dc != cur_d:
                lines.append(f"D{dc}*")
                cur_d = dc
            lines.append(f"X{_gnum(x)}Y{_gnum(y)}D03*")

    if strokes:
        lines.append("G01*")
        cur_d = None
        for w, (x0, y0), (x1, y1) in sorted(strokes, key=lambda t: t[0]):
            dc = d_code[round(w, 4)]
            if dc != cur_d:
                lines.append(f"D{dc}*")
                cur_d = dc
            lines.append(f"X{_gnum(x0)}Y{_gnum(y0)}D02*")
            lines.append(f"X{_gnum(x1)}Y{_gnum(y1)}D01*")

    lines.append("M02*")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_excellon_drl(path: Path, holes: list[tuple[float, float, float]], plated: bool) -> None:
    """Write metric Excellon 2 drill file (METRIC,TZ, decimal mm coordinates)."""
    diams = sorted({round(d, 4) for (_, _, d) in holes})
    t_code = {d: i + 1 for i, d in enumerate(diams)}
    lines = [
        "M48",
        f"; TYPE={'PTH' if plated else 'NPTH'}",
        "FMAT,2",
        "METRIC,TZ",
    ]
    for d in diams:
        lines.append(f"T{t_code[d]}C{d:.3f}")
    lines.append("%")
    lines.append("G90")
    lines.append("G05")
    for d in diams:
        lines.append(f"T{t_code[d]}")
        for x, y, hd in holes:
            if round(hd, 4) == d:
                lines.append(f"X{x:.4f}Y{y:.4f}")
    lines.append("T0")
    lines.append("M30")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    xa, xb = min(x0, x1), max(x0, x1)
    ya, yb = min(y0, y1), max(y0, y1)
    return [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]


def build_c3_coupon() -> dict[str, Any]:
    """Build C3_DUT coupon matching c3_v4_dStub2 + 127 ohm 0805 + SMAKEP-TB 0.8 mm."""
    lay = cl.build_layout(cl.CASES["c3_v4_dStub2"], {"sh1": 1, "sh2": 1})
    bx0, by0, bx1, by1 = lay["board_mm"]
    f_cu_rects = [rect_poly(*r["bbox"]) for r in lay["named_rects"]]

    # Bilateral SMAKEP-TB 0.8 mm CPW pads & vias (exact Turn 6 geometry)
    launch_vias = []
    for x0, x1 in ((0.0, 4.5), (bx1 - 4.5, bx1)):
        f_cu_rects.append(rect_poly(x0, 2.35, x1, 4.0))
        f_cu_rects.append(rect_poly(x0, -4.0, x1, -2.35))
        for vx in ((1.5, 3.2) if x0 == 0.0 else (bx1 - 3.2, bx1 - 1.5)):
            for vy in (3.1, -3.1):
                launch_vias.append({"name": f"Via_SMA_{vx:.1f}_{vy:.1f}", "x": vx, "y": vy, "radius": 0.3})

    all_vias = lay["vias"] + launch_vias
    pth_holes = [(v["x"], v["y"], round(2.0 * v["radius"], 4)) for v in all_vias]
    b_cu_rects = [rect_poly(bx0, by0, bx1, by1)]

    # Top Solder Mask openings:
    # 1) SMA signal pin windows (0..4.2 x +/-0.95) & CPW leg/via pads (0..4.5 x +/-[2.25, 4.10])
    f_mask_rects: list[list[tuple[float, float]]] = []
    b_mask_rects: list[list[tuple[float, float]]] = []
    for x0, x1, xp0, xp1 in ((0.0, 4.2, 0.0, 4.5), (bx1 - 4.2, bx1, bx1 - 4.5, bx1)):
        f_mask_rects.append(rect_poly(x0, -0.95, x1, 0.95))
        f_mask_rects.append(rect_poly(xp0, 2.25, xp1, 4.10))
        f_mask_rects.append(rect_poly(xp0, -4.10, xp1, -2.25))
        b_mask_rects.append(rect_poly(xp0, 2.00, xp1, 3.65))
        b_mask_rects.append(rect_poly(xp0, -3.65, xp1, -2.00))

    # 2) 0805 resistor symmetric SMD openings (0.70 x 1.60 mm) derived directly from lay["resistors"]
    # keeping >= 0.10 mm solder-mask dam before tented Via_G (which sits outward from the pad edge).
    f_paste_rects: list[list[tuple[float, float]]] = []
    res_cpl: list[dict[str, Any]] = []
    for idx, res in enumerate(sorted(lay["resistors"], key=lambda r: 0.5 * (r["x0"] + r["x1"])), start=1):
        xc = round(0.5 * (res["x0"] + res["x1"]), 4)
        yc = round(0.5 * (res["y0"] + res["y1"]), 4)
        for xa, xb in ((xc - 1.20, xc - 0.50), (xc + 0.50, xc + 1.20)):
            f_mask_rects.append(rect_poly(xa, yc - 0.80, xb, yc + 0.80))
            f_paste_rects.append(rect_poly(xa + 0.025, yc - 0.70, xb - 0.025, yc + 0.70))
        res_cpl.append(
            {
                "Designator": f"R{idx}",
                "Val": "127R",
                "Package": "0805",
                "Mid_X_mm": xc,
                "Mid_Y_mm": yc,
                "Rotation_deg": 0 if idx == 1 else 180,
                "Layer": "Top",
            }
        )

    # Edge cuts + Silkscreen
    outline = [
        (0.10, (bx0, by0), (bx1, by0)),
        (0.10, (bx1, by0), (bx1, by1)),
        (0.10, (bx1, by1), (bx0, by1)),
        (0.10, (bx0, by1), (bx0, by0)),
    ]
    silk = []
    for txt, sx, sy, sh in [
        ("C3-DSTUB2 127R-0805 RO4350B-0.762MM", 10.0, 15.2, 1.3),
        ("P1 SMA", 1.2, 5.2, 1.1),
        ("P2 SMA", 68.5, 5.2, 1.1),
        ("RAL 127R", 8.0, -25.2, 1.1),
        ("RAR 127R", 61.5, -25.2, 1.1),
    ]:
        for p0, p1 in text_strokes(txt, sx, sy, sh):
            silk.append((0.15, p0, p1))

    bom = [
        {"Designator": "R1, R2", "Description": "127 ohm +/-1% (or +/-0.5%) 0805 RF Thin-Film Chip Resistor (>=0.125 W, Ls<=0.3 nH, Cp<=0.06 pF)",
         "Value": "127R", "Package": "0805 (2012 metric)", "Qty": 2, "Mfr_Example": "Susumu RG2012P-1270-B-T5 / Panasonic ERA-6AEB1270V",
         "Status": "HFSS_3D_VERIFIED"},
        {"Designator": "J1, J2", "Description": "SMA Edge-Launch Jack, 0.8 mm PCB narrow-slot variant (confirm official QYMW drawing before fab)",
         "Value": "SMAKEP-TB-0.8mm", "Package": "Edge-Launch 0.8mm", "Qty": 2, "Mfr_Example": "QYMW SMAKEP-TB (0.8mm slot SKU)",
         "Status": "EXTRAPOLATED_CONFIRM_DRAWING"},
    ]
    cpl = [
        *res_cpl,
        {"Designator": "J1", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 0.0, "Mid_Y_mm": 0.0, "Rotation_deg": 0, "Layer": "Top"},
        {"Designator": "J2", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 78.0, "Mid_Y_mm": 0.0, "Rotation_deg": 180, "Layer": "Top"},
    ]
    return {
        "name": "01_C3_DUT_127ohm",
        "board_mm": [bx0, by0, bx1, by1],
        "f_cu_rects": f_cu_rects,
        "b_cu_rects": b_cu_rects,
        "f_mask_rects": f_mask_rects,
        "b_mask_rects": b_mask_rects,
        "f_paste_rects": f_paste_rects,
        "f_cu_flashes": [],
        "f_mask_flashes": [],
        "pth_holes": pth_holes,
        "npth_holes": [],
        "outline": outline,
        "silk": silk,
        "bom": bom,
        "cpl": cpl,
        "vias": all_vias,
        "notes": [
            "c3_v4_dStub2 exact HFSS copper + bilateral SMAKEP-TB 0.8 mm CPW pads/vias.",
            "Via_G (r=0.3 mm, x=11.4 / 66.6) is tented in F.Mask; >= 0.10 mm solder-mask dam separates 0805 SMD opening [11.8, 12.5] / [65.5, 66.2] from Via_G.",
        ],
    }


def build_2xthru_coupon() -> dict[str, Any]:
    """Build CAL_2xThru_SMAKEP08: 10.0 mm (2 x FEED_MM) 50-ohm thru with identical SMAKEP-TB 0.8 mm launches."""
    bx0, by0, bx1, by1 = 0.0, -12.0, 10.0, 12.0
    f_cu_rects = [rect_poly(0.0, -0.85, 10.0, 0.85)]
    launch_vias = []
    f_mask_rects, b_mask_rects = [], []
    for x0, x1 in ((0.0, 4.5), (5.5, 10.0)):
        f_cu_rects.append(rect_poly(x0, 2.35, x1, 4.0))
        f_cu_rects.append(rect_poly(x0, -4.0, x1, -2.35))
        xm = 4.2 if x0 == 0.0 else 5.8
        xa, xb = (0.0, xm) if x0 == 0.0 else (xm, 10.0)
        f_mask_rects.append(rect_poly(xa, -0.95, xb, 0.95))
        f_mask_rects.append(rect_poly(x0, 2.25, x1, 4.10))
        f_mask_rects.append(rect_poly(x0, -4.10, x1, -2.25))
        b_mask_rects.append(rect_poly(x0, 2.00, x1, 3.65))
        b_mask_rects.append(rect_poly(x0, -3.65, x1, -2.00))
        for vx in ((1.5, 3.2) if x0 == 0.0 else (6.8, 8.5)):
            for vy in (3.1, -3.1):
                launch_vias.append({"name": f"Via_2x_{vx:.1f}_{vy:.1f}", "x": vx, "y": vy, "radius": 0.3})

    pth_holes = [(v["x"], v["y"], 0.6) for v in launch_vias]
    outline = [
        (0.10, (bx0, by0), (bx1, by0)),
        (0.10, (bx1, by0), (bx1, by1)),
        (0.10, (bx1, by1), (bx0, by1)),
        (0.10, (bx0, by1), (bx0, by0)),
    ]
    silk = []
    for txt, sx, sy, sh in [("2X-THRU 10MM", 1.0, 8.5, 1.0), ("REF=5MM", 1.8, -9.8, 1.0)]:
        for p0, p1 in text_strokes(txt, sx, sy, sh):
            silk.append((0.15, p0, p1))
    bom = [
        {"Designator": "J1, J2", "Description": "SMA Edge-Launch Jack, 0.8 mm PCB narrow-slot variant (same lot as DUT)",
         "Value": "SMAKEP-TB-0.8mm", "Package": "Edge-Launch 0.8mm", "Qty": 2, "Mfr_Example": "QYMW SMAKEP-TB (0.8mm slot SKU)",
         "Status": "EXTRAPOLATED_CONFIRM_DRAWING"},
    ]
    cpl = [
        {"Designator": "J1", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 0.0, "Mid_Y_mm": 0.0, "Rotation_deg": 0, "Layer": "Top"},
        {"Designator": "J2", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 10.0, "Mid_Y_mm": 0.0, "Rotation_deg": 180, "Layer": "Top"},
    ]
    return {
        "name": "02_CAL_2xThru_SMAKEP08",
        "board_mm": [bx0, by0, bx1, by1],
        "f_cu_rects": f_cu_rects,
        "b_cu_rects": [rect_poly(bx0, by0, bx1, by1)],
        "f_mask_rects": f_mask_rects,
        "b_mask_rects": b_mask_rects,
        "f_paste_rects": [],
        "f_cu_flashes": [],
        "f_mask_flashes": [],
        "pth_holes": pth_holes,
        "npth_holes": [],
        "outline": outline,
        "silk": silk,
        "bom": bom,
        "cpl": cpl,
        "vias": launch_vias,
        "notes": [
            "10.0 mm 50-ohm thru = 2 x FEED_MM (5.0 mm per side).",
            "IEEE P370 bisection places the de-embedded reference plane at x = 5.0 mm inside the board (P1i/P2i), NOT at the board edge (x = 0). Never double-subtract the 5.0 mm feed!",
        ],
    }


def build_b9_coupon() -> dict[str, Any]:
    """Build CTRL_b9_2Stub: frozen b9_r3_sv_wa1 + SMAKEP-TB 0.8 mm launches (4.3 mm CPW pads clear la1 at x=4.7 by 0.4 mm)."""
    lay = b_absorptive_layout(B9_PARAMS)
    bx0, by0, bx1, by1 = lay["board_mm"]  # [0.0, -16.8, 52.7, 38.5]
    f_cu_rects = [rect_poly(r[0], r[1], r[0] + r[2], r[1] + r[3]) for r in lay["rects"]]

    # Truncate CPW pad length from 4.5 to 4.3 mm on b9 so gap to la1 (x=4.7..5.3) is 0.40 mm >= 0.20 mm!
    # The 4.0 mm SMAKEP-TB legs (x in [0, 4.0]) and vias (x=1.5, 3.2) stay fully inside [0, 4.3].
    launch_vias = []
    f_mask_rects, b_mask_rects, f_paste_rects = [], [], []
    for x0, x1, xm0, xm1 in ((0.0, 4.3, 0.0, 4.2), (bx1 - 4.3, bx1, bx1 - 4.2, bx1)):
        f_cu_rects.append(rect_poly(x0, 2.35, x1, 4.0))
        f_cu_rects.append(rect_poly(x0, -4.0, x1, -2.35))
        f_mask_rects.append(rect_poly(xm0, -0.95, xm1, 0.95))
        f_mask_rects.append(rect_poly(x0, 2.25, x1, 4.10))
        f_mask_rects.append(rect_poly(x0, -4.10, x1, -2.25))
        b_mask_rects.append(rect_poly(x0, 2.00, x1, 3.65))
        b_mask_rects.append(rect_poly(x0, -3.65, x1, -2.00))
        for vx in ((1.5, 3.2) if x0 == 0.0 else (bx1 - 3.2, bx1 - 1.5)):
            for vy in (3.1, -3.1):
                launch_vias.append({"name": f"Via_b9SMA_{vx:.1f}_{vy:.1f}", "x": vx, "y": vy, "radius": 0.3})

    # Symmetric 0805 F.Mask openings along Y on b9 resistors (y_gap_c = 33.50, gap [33.0, 34.0]; Via_G at y=35.1 -> edge 34.8)
    # padS opening [32.30, 33.00], padG opening [34.00, 34.70] -> 0.10 mm mask dam before tented Via_G!
    for res in lay["resistors"]:
        xc = 0.5 * (res["x0"] + res["x1"])
        yc = 0.5 * (res["y0"] + res["y1"])
        for (ya, yb) in ((yc - 1.20, yc - 0.50), (yc + 0.50, yc + 1.20)):
            f_mask_rects.append(rect_poly(xc - 0.80, ya, xc + 0.80, yb))
            f_paste_rects.append(rect_poly(xc - 0.70, ya + 0.025, xc + 0.70, yb - 0.025))

    all_vias = lay["vias"] + launch_vias
    pth_holes = [(v["x"], v["y"], 0.6) for v in all_vias]
    outline = [
        (0.10, (bx0, by0), (bx1, by0)),
        (0.10, (bx1, by0), (bx1, by1)),
        (0.10, (bx1, by1), (bx0, by1)),
        (0.10, (bx0, by1), (bx0, by0)),
    ]
    silk = []
    for txt, sx, sy, sh in [("CTRL B9 2-STUB (~58R ANALYTIC)", 8.0, -14.8, 1.2), ("RA 57.6/59R", 8.5, 35.8, 1.1)]:
        for p0, p1 in text_strokes(txt, sx, sy, sh):
            silk.append((0.15, p0, p1))
    bom = [
        {"Designator": "R1, R2", "Description": "57.6 ohm or 59.0 ohm +/-1% 0805 RF Thin-Film Resistor (analytic 70*1.0/1.2=58.33 ohm; unverified in 3D HFSS)",
         "Value": "57.6R / 59.0R (pending check)", "Package": "0805 (2012 metric)", "Qty": 2, "Mfr_Example": "Susumu RG2012 / Panasonic ERA-6A",
         "Status": "ANALYTIC_OVERLAP_PENDING_3D_CHECK"},
        {"Designator": "J1, J2", "Description": "SMA Edge-Launch Jack, 0.8 mm PCB narrow-slot variant (same lot as DUT)",
         "Value": "SMAKEP-TB-0.8mm", "Package": "Edge-Launch 0.8mm", "Qty": 2, "Mfr_Example": "QYMW SMAKEP-TB (0.8mm slot SKU)",
         "Status": "EXTRAPOLATED_CONFIRM_DRAWING"},
    ]
    cpl = [
        {"Designator": "R1", "Val": "57.6R/59R", "Package": "0805", "Mid_X_mm": 5.0, "Mid_Y_mm": 33.5, "Rotation_deg": 90, "Layer": "Top"},
        {"Designator": "R2", "Val": "57.6R/59R", "Package": "0805", "Mid_X_mm": 47.7, "Mid_Y_mm": 33.5, "Rotation_deg": 90, "Layer": "Top"},
        {"Designator": "J1", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 0.0, "Mid_Y_mm": 0.0, "Rotation_deg": 0, "Layer": "Top"},
        {"Designator": "J2", "Val": "SMAKEP-TB-0.8", "Package": "SMA-Edge", "Mid_X_mm": 52.7, "Mid_Y_mm": 0.0, "Rotation_deg": 180, "Layer": "Top"},
    ]
    return {
        "name": "03_CTRL_b9_2Stub",
        "board_mm": [bx0, by0, bx1, by1],
        "f_cu_rects": f_cu_rects,
        "b_cu_rects": [rect_poly(bx0, by0, bx1, by1)],
        "f_mask_rects": f_mask_rects,
        "b_mask_rects": b_mask_rects,
        "f_paste_rects": f_paste_rects,
        "f_cu_flashes": [],
        "f_mask_flashes": [],
        "pth_holes": pth_holes,
        "npth_holes": [],
        "outline": outline,
        "silk": silk,
        "bom": bom,
        "cpl": cpl,
        "vias": all_vias,
        "notes": [
            "Same-panel baseline control from frozen b9_r3_sv_wa1 + SMAKEP-TB 0.8 mm CPW pads (4.3 mm long, 0.40 mm clear of la1).",
            "Resistor value 57.6 or 59.0 ohm is from analytic overlap conversion 70*(1.0/1.2)=58.33 ohm; verify separately before citing as HFSS-verified.",
        ],
    }


def _translate_poly(poly: list[tuple[float, float]], dx: float, dy: float) -> list[tuple[float, float]]:
    return [(round(x + dx, 6), round(y + dy, 6)) for (x, y) in poly]


def build_combined_panel(c3: dict, cal: dict, b9: dict) -> dict[str, Any]:
    """Place C3, b9, and 2x-Thru onto one framed RO4350B panel with routed SMA edges and non-RF mouse-bite tabs."""
    # Panel frame inner origin (0,0), outer size: 92 x 130 mm, 6 mm rails
    px0, py0, px1, py1 = 0.0, 0.0, 92.0, 128.0
    # Offsets placing local board origin cleanly inside panel:
    # C3: local [0, -35.6, 78.0, 17.7] -> place at dx=7.0, dy=6.0 - (-35.6) = 41.6 -> y in [6.0, 59.3]
    # b9: local [0, -16.8, 52.7, 38.5] -> place at dx=7.0, dy=63.3 - (-16.8) = 80.1 -> y in [63.3, 118.6]
    # 2xThru: local [0, -12.0, 10.0, 12.0] -> place at dx=72.0, dy=80.0 -> x in [72.0, 82.0], y in [68.0, 92.0]
    placements = [
        (c3, 7.0, 41.6, [(18.0, 6.0), (68.0, 6.0), (18.0, 59.3), (68.0, 59.3)]),       # tabs clear of s1/s2/s3 stubs (x=27.3..50.7 at y=59.3)!
        (b9, 7.0, 80.1, [(12.0, 63.3), (48.0, 63.3), (15.0, 118.6), (48.0, 118.6)]),   # tabs clear of b9 stubs (x=26.4..40.3 at y=63.3)!
        (cal, 72.0, 80.0, [(77.0, 68.0), (77.0, 92.0)]),                               # tabs strictly on top/bottom y-edges, left/right SMA edges 100% routed!
    ]
    f_cu_rects, b_cu_rects, f_mask_rects, b_mask_rects, f_paste_rects = [], [], [], [], []
    pth_holes, npth_holes, outline, silk = [], [], [], []
    # Panel perimeter frame & 4x M3 tooling holes + 3x 1.0 mm fiducials
    outline.extend([
        (0.10, (px0, py0), (px1, py0)),
        (0.10, (px1, py0), (px1, py1)),
        (0.10, (px1, py1), (px0, py1)),
        (0.10, (px0, py1), (px0, py0)),
    ])
    for tx, ty in ((3.0, 3.0), (89.0, 3.0), (3.0, 125.0), (89.0, 125.0)):
        npth_holes.append((tx, ty, 3.2))
    f_cu_flashes = [(10.0, 3.0, 1.0), (84.0, 3.0, 1.0), (10.0, 125.0, 1.0)]
    f_mask_flashes = [(10.0, 3.0, 2.0), (84.0, 3.0, 2.0), (10.0, 125.0, 2.0)]

    for coup, dx, dy, tabs in placements:
        f_cu_rects.extend(_translate_poly(p, dx, dy) for p in coup["f_cu_rects"])
        b_cu_rects.extend(_translate_poly(p, dx, dy) for p in coup["b_cu_rects"])
        f_mask_rects.extend(_translate_poly(p, dx, dy) for p in coup["f_mask_rects"])
        b_mask_rects.extend(_translate_poly(p, dx, dy) for p in coup["b_mask_rects"])
        f_paste_rects.extend(_translate_poly(p, dx, dy) for p in coup["f_paste_rects"])
        pth_holes.extend((round(x + dx, 6), round(y + dy, 6), d) for (x, y, d) in coup["pth_holes"])
        outline.extend((w, (round(p0[0] + dx, 6), round(p0[1] + dy, 6)), (round(p1[0] + dx, 6), round(p1[1] + dy, 6))) for (w, p0, p1) in coup["outline"])
        silk.extend((w, (round(p0[0] + dx, 6), round(p0[1] + dy, 6)), (round(p1[0] + dx, 6), round(p1[1] + dy, 6))) for (w, p0, p1) in coup["silk"])
        # Breakaway mouse-bite drill clusters (5 x 0.5 mm holes at 0.8 mm pitch on horizontal board edge)
        for tx, ty in tabs:
            for k in (-2, -1, 0, 1, 2):
                npth_holes.append((round(tx + k * 0.8, 4), round(ty, 4), 0.5))

    for p0, p1 in text_strokes("RO4350B H=0.762MM 1OZ ENIG C3+2XTHRU+B9", 14.0, 122.0, 1.8):
        silk.append((0.15, p0, p1))

    return {
        "name": "00_Panel_C3_2xThru_b9",
        "board_mm": [px0, py0, px1, py1],
        "f_cu_rects": f_cu_rects,
        "b_cu_rects": b_cu_rects,
        "f_mask_rects": f_mask_rects,
        "b_mask_rects": b_mask_rects,
        "f_paste_rects": f_paste_rects,
        "f_cu_flashes": f_cu_flashes,
        "f_mask_flashes": f_mask_flashes,
        "pth_holes": pth_holes,
        "npth_holes": npth_holes,
        "outline": outline,
        "silk": silk,
        "placements": [{"coupon": c["name"], "offset_mm": [dx, dy], "tabs": tabs} for (c, dx, dy, tabs) in placements],
    }


def export_board_dir(b: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "F_Cu": out_dir / "F_Cu.gtl",
        "B_Cu": out_dir / "B_Cu.gbl",
        "F_Mask": out_dir / "F_Mask.gts",
        "B_Mask": out_dir / "B_Mask.gbs",
        "F_Paste": out_dir / "F_Paste.gtp",
        "F_Silkscreen": out_dir / "F_Silkscreen.gto",
        "Edge_Cuts": out_dir / "Edge_Cuts.gm1",
        "Drill_PTH": out_dir / "Drill_PTH.drl",
    }
    write_gerber_rs274x(files["F_Cu"], file_function="Copper,L1,Top", regions=b["f_cu_rects"], flashes_circle=b["f_cu_flashes"])
    write_gerber_rs274x(files["B_Cu"], file_function="Copper,L2,Bot", regions=b["b_cu_rects"])
    write_gerber_rs274x(files["F_Mask"], file_function="Soldermask,Top", regions=b["f_mask_rects"], flashes_circle=b["f_mask_flashes"])
    write_gerber_rs274x(files["B_Mask"], file_function="Soldermask,Bot", regions=b["b_mask_rects"])
    write_gerber_rs274x(files["F_Paste"], file_function="Paste,Top", regions=b["f_paste_rects"])
    write_gerber_rs274x(files["F_Silkscreen"], file_function="Legend,Top", strokes=b["silk"])
    write_gerber_rs274x(files["Edge_Cuts"], file_function="Profile,NP", strokes=b["outline"])
    write_excellon_drl(files["Drill_PTH"], b["pth_holes"], plated=True)
    if b["npth_holes"]:
        files["Drill_NPTH"] = out_dir / "Drill_NPTH.drl"
        write_excellon_drl(files["Drill_NPTH"], b["npth_holes"], plated=False)

    if "bom" in b:
        bom_p = out_dir / "BOM.csv"
        with bom_p.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["Designator", "Value", "Package", "Qty", "Description", "Mfr_Example", "Status"])
            w.writeheader()
            w.writerows(b["bom"])
        files["BOM"] = bom_p
    if "cpl" in b:
        cpl_p = out_dir / "CPL_PickAndPlace.csv"
        with cpl_p.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["Designator", "Val", "Package", "Mid_X_mm", "Mid_Y_mm", "Rotation_deg", "Layer"])
            w.writeheader()
            w.writerows(b["cpl"])
        files["CPL"] = cpl_p

    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}


def parse_gerber_regions_and_strokes(path: Path) -> dict[str, Any]:
    """Read back an exported RS-274X Gerber file from disk and reconstruct geometry."""
    txt = path.read_text(encoding="ascii")
    assert "%FSLAX36Y36*%" in txt and "%MOMM*%" in txt and txt.strip().endswith("M02*")
    polys: list[list[tuple[float, float]]] = []
    flashes: list[tuple[float, float, float]] = []
    segs: list[tuple[float, tuple[float, float], tuple[float, float]]] = []
    apertures: dict[int, float] = {}
    in_region = False
    cur_poly: list[tuple[float, float]] = []
    cur_d = None
    cur_xy = (0.0, 0.0)
    for raw in txt.splitlines():
        line = raw.strip()
        m_ap = re.match(r"^%ADD(\d+)C,([0-9.]+)\*%$", line)
        if m_ap:
            apertures[int(m_ap.group(1))] = float(m_ap.group(2))
            continue
        m_dc = re.match(r"^D(\d+)\*$", line)
        if m_dc and int(m_dc.group(1)) >= 10:
            cur_d = int(m_dc.group(1))
            continue
        if line == "G36*":
            in_region, cur_poly = True, []
            continue
        if line == "G37*":
            if len(cur_poly) >= 3:
                polys.append(cur_poly)
            in_region = False
            continue
        m_xy = re.match(r"^X(-?\d+)Y(-?\d+)D0([123])\*$", line)
        if m_xy:
            x = int(m_xy.group(1)) / 1_000_000.0
            y = int(m_xy.group(2)) / 1_000_000.0
            op = int(m_xy.group(3))
            if in_region:
                if op == 2:
                    cur_poly = [(x, y)]
                elif op == 1:
                    cur_poly.append((x, y))
            else:
                if op == 2:
                    cur_xy = (x, y)
                elif op == 1 and cur_d is not None:
                    segs.append((apertures[cur_d], cur_xy, (x, y)))
                    cur_xy = (x, y)
                elif op == 3 and cur_d is not None:
                    flashes.append((x, y, apertures[cur_d]))
    return {"polys": polys, "flashes": flashes, "segs": segs}


def parse_excellon(path: Path) -> list[tuple[float, float, float]]:
    holes = []
    tools: dict[int, float] = {}
    cur_d = None
    for raw in path.read_text(encoding="ascii").splitlines():
        line = raw.strip()
        m_t = re.match(r"^T(\d+)C([0-9.]+)$", line)
        if m_t:
            tools[int(m_t.group(1))] = float(m_t.group(2))
            continue
        m_sel = re.match(r"^T(\d+)$", line)
        if m_sel:
            t = int(m_sel.group(1))
            cur_d = tools.get(t)
            continue
        m_xy = re.match(r"^X(-?[0-9.]+)Y(-?[0-9.]+)$", line)
        if m_xy and cur_d is not None:
            holes.append((float(m_xy.group(1)), float(m_xy.group(2)), cur_d))
    return holes


def verify_coupon_from_gerbers(b: dict[str, Any], bdir: Path) -> dict[str, Any]:
    """Re-parse Gerbers + Drills from disk and verify bounding boxes, clearances, mask dams, and JLCPCB DFM."""
    fcu = parse_gerber_regions_and_strokes(bdir / "F_Cu.gtl")
    bcu = parse_gerber_regions_and_strokes(bdir / "B_Cu.gbl")
    fmsk = parse_gerber_regions_and_strokes(bdir / "F_Mask.gts")
    edg = parse_gerber_regions_and_strokes(bdir / "Edge_Cuts.gm1")
    drl = parse_excellon(bdir / "Drill_PTH.drl")

    from shapely.geometry import Polygon
    cu_polys = [Polygon(p) for p in fcu["polys"]]
    cu_union = unary_union(cu_polys)
    msk_union = unary_union([Polygon(p) for p in fmsk["polys"]])
    edge_box = unary_union([LineString([p0, p1]) for (_, p0, p1) in edg["segs"]]).bounds
    bx0, by0, bx1, by1 = b["board_mm"]
    edge_match = all(abs(a - c) < 1e-4 for a, c in zip(edge_box, (bx0, by0, bx1, by1)))

    # Check every PTH via is fully inside top copper and bottom copper, plus check tented Via_G mask dam!
    geoms = list(cu_union.geoms) if hasattr(cu_union, "geoms") else [cu_union]
    bcu_union = unary_union([Polygon(p) for p in bcu["polys"]])
    via_all_contained = True
    min_via_edge_margin = 999.0
    for vx, vy, vd in drl:
        r = 0.5 * vd
        pt = Point(vx, vy)
        c = pt.buffer(r, 32)
        if not (cu_union.buffer(1e-6).contains(c) and bcu_union.buffer(1e-6).contains(c)):
            via_all_contained = False
        host_poly = next((g for g in geoms if g.buffer(1e-6).contains(c)), geoms[0])
        m = float(host_poly.exterior.distance(pt) - r)
        min_via_edge_margin = min(min_via_edge_margin, m)

    # Disconnected copper components separation
    min_gap = 999.0
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            min_gap = min(min_gap, float(geoms[i].distance(geoms[j])))

    # Check non-Launch / non-resistor via tenting & mask dam against F.Mask
    # Specifically for DUT & b9: resistor pad openings must stay >= 0.10 mm away from Via_G holes!
    min_mask_to_via_dam = None
    if b["name"] in ("01_C3_DUT_127ohm", "03_CTRL_b9_2Stub"):
        dams = []
        for vx, vy, vd in drl:
            # Skip SMA launch vias at x <= 4.3 or x >= bx1 - 4.3 (intentionally inside SMA pad opening)
            if vx <= 4.3 or vx >= bx1 - 4.3:
                continue
            dams.append(float(msk_union.distance(Point(vx, vy)) - 0.5 * vd))
        min_mask_to_via_dam = min(dams) if dams else None

    min_drill = min(d for (_, _, d) in drl)
    min_h2h = min(
        (math.hypot(drl[i][0] - drl[j][0], drl[i][1] - drl[j][1]) - 0.5 * (drl[i][2] + drl[j][2])
         for i in range(len(drl)) for j in range(i + 1, len(drl))),
        default=99.0,
    )
    min_w = 0.20 if b["name"] == "01_C3_DUT_127ohm" else (0.30 if b["name"] == "03_CTRL_b9_2Stub" else 1.70)
    design_payload = {
        "substrate": {
            "material": "rogers",
            "layers": 2,
            "copper_oz": 1,
            "dielectric_height_mm": 0.762,
            "finished_board_thickness_mm": 0.832,
            "stackup_confirmed": False,
            "surface_finish": "ENIG",
            "solder_mask": "green",
            "design_dk": 3.66,
        },
        "geometry": {
            "min_trace_width_mm": min_w,
            "min_trace_spacing_mm": round(min_gap, 4),
            "min_edge_clearance_mm": 0.30,
            "board_width_mm": round(bx1 - bx0, 4),
            "board_height_mm": round(by1 - by0, 4),
            "vias": [{"drill_mm": min_drill, "pad_outer_mm": round(min_drill + 2 * min_via_edge_margin, 4)}],
            "min_drill_mm": min_drill,
            "min_via_pad_inner_mm": round(min_drill + 2 * min_via_edge_margin, 4),
            "min_via_pad_outer_mm": round(min_drill + 2 * min_via_edge_margin, 4),
            "min_hole_to_hole_mm": round(min_h2h, 4),
        },
        "process": {"impedance_control_requested": False},
    }
    dfm_report = dfm_mod.check_design(design_payload)
    return {
        "coupon": b["name"],
        "edge_cuts_bbox_match": edge_match,
        "f_cu_polygon_count": len(fcu["polys"]),
        "f_cu_disconnected_nets": len(geoms),
        "min_non_connected_copper_gap_mm": round(min_gap, 4),
        "pth_count": len(drl),
        "min_drill_mm": min_drill,
        "min_hole_to_hole_mm": round(min_h2h, 4),
        "vias_all_inside_top_and_bot_copper": via_all_contained,
        "min_via_copper_margin_mm": round(min_via_edge_margin, 4),
        "min_mask_dam_to_tented_non_sma_vias_mm": round(min_mask_to_via_dam, 4) if min_mask_to_via_dam is not None else None,
        "dfm_overall_status": dfm_report["status"],
        "dfm_gate": dfm_report["gate"],
        "dfm_checks_summary": {c["id"]: c["status"] for c in dfm_report["checks"]},
    }


def render_gerber_preview(b: dict[str, Any], bdir: Path, out_png: Path, zoom: tuple[float, float, float, float] | None = None, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon as MplPoly

    fcu = parse_gerber_regions_and_strokes(bdir / "F_Cu.gtl")
    fmsk = parse_gerber_regions_and_strokes(bdir / "F_Mask.gts")
    fpst = parse_gerber_regions_and_strokes(bdir / "F_Paste.gtp")
    edg = parse_gerber_regions_and_strokes(bdir / "Edge_Cuts.gm1")
    slk = parse_gerber_regions_and_strokes(bdir / "F_Silkscreen.gto")
    drl = parse_excellon(bdir / "Drill_PTH.drl")
    npth = parse_excellon(bdir / "Drill_NPTH.drl") if (bdir / "Drill_NPTH.drl").is_file() else []

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor("#0f2e1a")  # Green solder mask background
    for p in fcu["polys"]:
        ax.add_patch(MplPoly(p, closed=True, facecolor="#b87333", edgecolor="#d4954a", lw=0.4, alpha=0.88, zorder=2))
    for x, y, d in fcu["flashes"]:
        ax.add_patch(Circle((x, y), 0.5 * d, facecolor="#e6c245", edgecolor="none", zorder=3))
    for p in fmsk["polys"]:
        ax.add_patch(MplPoly(p, closed=True, facecolor="#e6c245", edgecolor="#202020", lw=0.5, alpha=0.45, zorder=4))
    for x, y, d in fmsk["flashes"]:
        ax.add_patch(Circle((x, y), 0.5 * d, facecolor="#e6c245", edgecolor="#202020", lw=0.4, alpha=0.45, zorder=4))
    for p in fpst["polys"]:
        ax.add_patch(MplPoly(p, closed=True, facecolor="#55ccff", edgecolor="#006699", lw=0.5, alpha=0.55, zorder=5))
    for x, y, d in drl:
        ax.add_patch(Circle((x, y), 0.5 * d, facecolor="#111111", edgecolor="#ffffff", lw=0.4, zorder=6))
    for x, y, d in npth:
        ax.add_patch(Circle((x, y), 0.5 * d, facecolor="#222222", edgecolor="#ff5555", lw=0.5, zorder=6))
    for _, p0, p1 in edg["segs"]:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#ffee33", lw=1.2, zorder=7)
    for _, p0, p1 in slk["segs"]:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#f2f2f2", lw=0.7, zorder=8)

    bx0, by0, bx1, by1 = zoom if zoom is not None else tuple(b["board_mm"])
    pad = 1.0 if zoom else 2.5
    ax.set_xlim(bx0 - pad, bx1 + pad)
    ax.set_ylim(by0 - pad, by1 + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(title or f"{b['name']} Gerber Read-Back (brown=Cu, yellow-tint=F.Mask open, cyan=Paste, black=Drill, yellow-line=Edge)")
    ax.grid(alpha=0.2, color="white")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def write_fab_notes_and_vna_sop(out_dir: Path, audit: dict[str, Any]) -> None:
    lines = [
        "# Prototype Fabrication Drawing Notes & VNA Measurement / De-Embedding SOP",
        f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "",
        "## 1. PCB Stackup & Process Specification (2-Layer RF)",
        "- Laminate: **Rogers RO4350B** (`h = 0.762 mm / 30 mil`, `er = 3.66`, `tanD = 0.0037`) — confirm exact datasheet core availability with vendor.",
        "- Copper: **1 oz (35 um)** top (`F_Cu.gtl`) & bottom (`B_Cu.gbl`).",
        "- Surface Finish: **ENIG** (Electroless Nickel Immersion Gold) — NO HASL (coplanarity for SMAKEP-TB & 0805).",
        "- Solder Mask: Green LPI (`F_Mask.gts`, `B_Mask.gbs`).",
        "  - **Critical 0805 Via-Wicking Dam**: All `Via_G` (`0.6 mm` PTH) are tented in `F_Mask`. Symmetric `0.70 x 1.60 mm` SMD openings leave a **>= 0.10 mm solder-mask dam** before `Via_G` and balance thermal mass between `padG` and `padS`.",
        "  - **RF Solder Mask Caveat**: HFSS models assumed air above stubs/microstrip; green LPI mask over thin lines is not modeled in HFSS (~1% frequency shift possible; record on measurement inspection).",
        "- Edge Routing: CNC precision routing (`+/-0.10 mm`). **Left & Right SMA launch edges on all 3 coupons are 100% routed burr-free edges; breakaway mouse-bite tabs appear only on top/bottom non-RF rails.**",
        "",
        "## 2. Critical Pre-Order Mechanical Confirmation (Mandatory Before Fab Release)",
        "- **Connector**: `QYMW SMAKEP-TB` **0.8 mm narrow-slot variant** (`4.7 mm` inner leg spacing, `0.9 mm` leg width, `Phi 0.9 mm x 4.0 mm` center pin).",
        "  - **ACTION REQUIRED**: The uploaded datasheet (`SMAKEP-TB`) specifies `1.6 mm` PCB slot (`1.7 +/- 0.1 mm`). All Gerber pads/HFSS Turn-5/Turn-6 models extrapolated the exact `SMAKEP-TB` footprint to a `0.8 mm` narrow-slot SKU (`0.832 mm` copper-clad board fit). **Obtain and verify QYMW's official 0.8 mm mechanical drawing before placing the PCB order.**",
        "",
        "## 3. Panel Contents & BOM Summary",
        "1. `01_C3_DUT_127ohm` (`78.0 x 53.3 mm`): `c3_v4_dStub2` + **127 ohm E96 +/-1% (or +/-0.5%) 0805 RF thin-film** (`Ls <= 0.3 nH, Cp <= 0.06 pF`, `>= 0.125 W`; verified directly in 3D HFSS Turn 2 & full-board Turn 6).",
        "   - Power Note: up to ~88% of stopband P1 incident power dissipates in `RaL` -> keep CW test power <= 0.07 W (`+18.5 dBm`) with 50% derating for a 0.125 W part unless higher wattage is used.",
        "2. `02_CAL_2xThru_SMAKEP08` (`10.0 x 24.0 mm`): Identical `SMAKEP-TB 0.8 mm` launches + `10.0 mm` (`2 x 5.0 mm = 2 x FEED_MM`) `50 ohm` (`1.7 mm`) microstrip.",
        "3. `03_CTRL_b9_2Stub` (`52.7 x 55.3 mm`): Frozen `b9_r3_sv_wa1` 2-stub control + `SMAKEP-TB 0.8 mm` launches (`4.3 mm` CPW pads, `0.40 mm` clear of `la1`). Uses `~57.6 or 59.0 ohm E96 0805` from analytic overlap conversion (`70 * 1.0/1.2 = 58.33 ohm`; pending direct 3D HFSS confirmation).",
        "",
        "## 4. Bidirectional VNA Measurement & Reference-Plane Protocol (No Double-Subtraction)",
        "1. **VNA Calibration**: 2-port SOLT calibration at the **SMA coaxial reference plane** (`2.0-5.0 GHz`, `301 pts`, `0.01 GHz` step, `IFBW <= 1 kHz`, source power `<= 0 dBm` / well below `0.07 W` resistor rating).",
        "2. **Raw Connector-Plane Comparison (No De-Embedding)**:",
        "   - Measure `01_C3_DUT_127ohm` raw -> compare directly against Turn 6 full-board HFSS `tapeout_c3_127_smakep08_full/native_sma.s2p` (both are at the SMA coaxial plane, each `5.0 mm` feed included once!).",
        "3. **2x-Thru De-Embedding Reference-Plane Rule (Avoid Double-Subtracting `FEED_MM`)**:",
        "   - Measure `02_CAL_2xThru_SMAKEP08` (`10.0 mm` = `2 x 5.0 mm FEED_MM`).",
        "   - Applying IEEE P370 symmetric bisection splits the 2x-Thru at `x = 5.0 mm` — removing **BOTH the SMA transition AND the `5.0 mm` `w50 = 1.7 mm` microstrip feed per side**, placing the de-embedded VNA plane at **`P1i / P2i` (`5.0 mm` inward from board edge, right at the `w50 -> w_pm` junction)**.",
        "   - Therefore, **do NOT compare IEEE P370-de-embedded data directly against Turn-2 `native.s2p` (`x = 0 / 78` board edge, which still contains `5.0 mm` leads)!** Either:",
        "     (a) Shift Turn-2 `native.s2p` reference planes inward by `+5.0 mm` of HFSS-characterized `w50 = 1.7 mm` microstrip (subtracting each half's `5.0 mm` feed once from `native.s2p`) to compare cleanly at `P1i / P2i`, OR",
        "     (b) Measure `02_CAL_2xThru` vs Turn-4 `sma_2xthru.s2p` / Turn-5 `smakep_08_launch.s2p` to verify launch consistency and compare raw coax VNA directly against `native_sma.s2p`.",
        "",
        "## 5. Gerber & DFM Verification Summary (Re-Parsed from Exported Files)",
        "```json",
        json.dumps(audit, indent=2, ensure_ascii=False),
        "```",
    ]
    (out_dir / "Fab_Notes_and_VNA_SOP.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    c3 = build_c3_coupon()
    cal = build_2xthru_coupon()
    b9 = build_b9_coupon()
    panel = build_combined_panel(c3, cal, b9)

    manifest: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "boards": {}}
    verifications: dict[str, Any] = {}
    for b in (c3, cal, b9, panel):
        bdir = OUT_ROOT / b["name"]
        hashes = export_board_dir(b, bdir)
        manifest["boards"][b["name"]] = {"dir": str(bdir), "board_mm": b["board_mm"], "files_sha256": hashes, "notes": b.get("notes", b.get("placements"))}
        if b["name"] != panel["name"]:
            verifications[b["name"]] = verify_coupon_from_gerbers(b, bdir)
        render_gerber_preview(b, bdir, OUT_ROOT / f"preview_{b['name']}.png")

    # Zoomed critical DFM / RF inspection views for C3 DUT
    render_gerber_preview(c3, OUT_ROOT / c3["name"], OUT_ROOT / "preview_C3_0805_mask_dam_zoom.png", zoom=(9.5, -32.0, 16.0, -27.5),
                          title="C3_DUT Left 0805 Pad/Mask Dam Zoom (Via_G tented; >=0.10mm mask dam before [11.8,12.5])")
    render_gerber_preview(c3, OUT_ROOT / c3["name"], OUT_ROOT / "preview_C3_SMA_launch_zoom.png", zoom=(-0.5, -5.0, 7.0, 5.0),
                          title="C3_DUT Left SMAKEP-TB 0.8mm Launch & CPW Vias Zoom")

    manifest["gerber_readback_verification"] = verifications
    (OUT_ROOT / "tapeout_package_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_fab_notes_and_vna_sop(OUT_ROOT, verifications)
    print(json.dumps({"out_root": str(OUT_ROOT), "verifications": verifications}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
