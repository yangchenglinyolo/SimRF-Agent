"""Task B Turn 8: Core3_ctrl planar 2D layout generator + Shapely / dry_check_layout / realizability audit.

STRICT AGENTS.md COMPLIANCE:
- ZERO HFSS solves. Geometry only. Circuit numbers quoted here are CIRCUIT-LEVEL PREDICTIONS
  (circuit_level_prediction_unverified_by_hfss = True, "候选，电路级预测，未经 HFSS 验证").
- Read-only reuse of the frozen b9 conventions (research_exploration/hfss_task_b_absf.py::b_absorptive_layout,
  rf_agent/devices_v4/parametric_hfss_v4.py builder). Nothing under runs/rf_agent/research_exp/task_b_r3/ is touched.

Reference-plane / length convention (identical to b9 b_absorptive_layout, mirrored so arms point -y):
  * Main line on y = 0. Junction nodes: P1i = x 5.0 (feed end), A = P1i + len_pm, s1 = A + len_off, s2 = s1 + len_mid,
    s3 = s2 + len_mid, B = s3 + len_off, P2i = B + len_pm. All main-line lengths are CENTRE-TO-CENTRE between nodes
    (= the circuit-model line lengths). Width steps occur exactly at the node x; the narrower rect extends 0.1 mm into
    the wider one (fully covered -> no copper change) only to guarantee face contact for the constraint graph.
  * Open stubs s1/s2/s3: rect from the main-line CENTRELINE (y = 0) to y = len_stub (tip). The part inside the main
    line (w_main/2) is included in len_stub, i.e. len_stub = centreline-to-open-end (b9 convention, T-junction
    reference plane at the line centre).
  * Absorber arm: la1 from main centreline (y = 0) down to the sh1 centreline (y = -len_a1 = node T1);
    sh1 rect centred on y = -len_a1, from the arm centreline to arm_x +/- len_sh1 (len_sh1 = arm-centreline-to-stub-end);
    two r = 0.3 mm ground vias at 0.6 mm from the stub end, y = T1 +/- 1.2 mm (b9).
    la2 from T1 to T2 (y = -len_a1 - len_a2) = sh2 centreline, same via rule for sh2.
  * Ra (0805): exactly as b9 — la2 continues past T2 by l_ext = w_sh2/2 + 2.5 - 2.1 mm to the signal pad
    (2.6 x 1.6 mm); 1.0 mm pad gap; ground pad 2.6 x 2.2 mm with two r = 0.3 mm vias; RLC sheet 1.2 x 1.2 mm
    overlapping each pad by 0.1 mm (FACE contact). Electrical Ra node is therefore 5.25 mm (0.5*w_sh2 + 2.5)
    beyond T2 along the w_a2 trace + pad: an unmodelled series section in the circuit model (quantified below).
  * Ports: lumped, X-axis, flush at x = 0 and x = board_x, width w50, sheet in YZ from z = -h - t to z = +t,
    integration line (x, 0, -h) -> (x, 0, 0) (+z), 50 ohm, renormalised (parametric_hfss_v4 convention).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from shapely.geometry import Point, box
from shapely.ops import nearest_points, unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dual_bypass_circuit as dbc  # noqa: E402
from rf_agent.devices_v4.common_v4 import dry_check_layout  # noqa: E402
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS  # noqa: E402
from rf_agent.m3_coopt_and_routing import l4_realizability_gate, run_dual_loop_preflight  # noqa: E402

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT_JSON = OUT_DIR / "turn8_core3_layout_check.json"
OUT_PNG = OUT_DIR / "turn8_core3_layout_preview.png"
OUT_GRAPH = OUT_DIR / "turn8_core3_constraint_graph.json"
STATUS = "候选，电路级预测，未经 HFSS 验证"
SUB = SUBSTRATE_PRESETS["RO4350B_0762"]

FEED_MM = 5.0
VIA_R = 0.3
VIA_INSET = 0.6       # via centre from shorted-stub end (b9)
VIA_DY = 1.2          # via offset from stub centreline (b9)
PAD_W, PAD_S_H, PAD_G_H, PAD_GAP = 2.6, 1.6, 2.2, 1.0
R_SHEET = 1.2
R_SPACING = 2.5       # b9: sheet centre = T2 + w_sh2/2 + 2.5
EDGE_MARGIN = 3.0
CLR_TARGET = 2.0
OV = 0.1              # face-contact overlap of narrower rect into wider rect

CORE3 = dict(dbc.CORE3_CTRL_SAME_ORDER)
assert CORE3["w_pm_mm"] == 2.5 and CORE3["len_off_mm"] == 10.8 and CORE3["ra_ohm"] == 126.0

# HFSS Turn 1 (c3_v1) fixes, auditor #1:
#  (1) RLC current line now follows the resistor axis (X for T2_lateral: padS -> gap -> padG along X).
#  (2) Compact T2_lateral signal pad: 1.2 mm along X (series length) x 1.6 mm along Y, plus re-tuned
#      ra_ohm 126 -> 130 and len_sh2 12.1 -> 11.6 (0.1 mm grid). Selection basis is circuit-level only
#      (候选，电路级预测，未经 HFSS 验证); see pad_compensation_recommendation_turn9 / c3_v1_selection in the JSON.
PAD_S_LX_C3, PAD_S_WY_C3 = 1.2, 1.6
C3_V1 = {**CORE3, "ra_ohm": 130.0, "len_sh2_mm": 11.6}
# HFSS Turn 2 (c3_v2): input space mapping calibrated on HFSS c3_v1 native.s2p (sm_core3.py); widths unchanged.
# Sizing basis is circuit-level (候选，电路级预测，未经 HFSS 验证), see turn2_space_mapping_c3_v2.json.
C3_V2 = {**C3_V1, "len_pm_mm": 8.9, "len_off_mm": 11.7, "len_stub_mm": 14.8, "len_stub2_mm": 14.9, "len_mid_mm": 10.1,
         "len_a1_mm": 12.1, "len_sh1_mm": 13.4, "len_a2_mm": 14.7, "len_sh2_mm": 12.0, "ra_ohm": 126.0}
# HFSS Turn 3 (c3_v3): 2-point space mapping (HFSS c3_v1 + c3_v2), stage B (output-space anchored to HFSS c3_v2).
# Sizing basis is circuit-level (候选，电路级预测，未经 HFSS 验证), see turn3_space_mapping_c3_v3.json.
C3_V3 = {**C3_V2, "len_pm_mm": 11.1, "len_off_mm": 13.3, "len_stub_mm": 14.7, "len_stub2_mm": 13.9, "len_mid_mm": 13.1,
         "len_a1_mm": 13.2, "len_sh1_mm": 13.3, "len_a2_mm": 14.4, "len_sh2_mm": 12.1, "ra_ohm": 121.0}
# HFSS Turn 5 (c3_v4): dense-mesh space mapping (HFSS c3_v3_inner_fields + c3_v3 + c3_v2), board_x <= 80 mm.
# Sizing basis is circuit-level (候选，电路级预测，未经 HFSS 验证), see turn5_space_mapping_c3_v4.json.
C3_V4 = {**C3_V3, "len_stub_mm": 14.7, "len_stub2_mm": 14.0, "len_mid_mm": 11.7, "len_off_mm": 12.5, "len_a1_mm": 13.2,
         "len_sh1_mm": 13.0, "len_sh2_mm": 11.7, "len_a2_mm": 16.6, "len_pm_mm": 9.8, "ra_ohm": 139.0}
# HFSS Turn 6 (c3_v4_dStub13): single-variable experiment, only len_stub_mm 14.7 -> 15.2 mm vs c3_v4.
C3_V4_DSTUB13 = {**C3_V4, "len_stub_mm": 15.2}
# HFSS Turn 7 (c3_v4_openR): identical copper/params to c3_v4; only the two lumped RLC sheets/boundaries are removed (in hfss_c3_v4_openr.py).
CASES = {"c3_v1": C3_V1, "c3_v2": C3_V2, "c3_v3": C3_V3, "c3_v4": C3_V4, "c3_v4_dStub13": C3_V4_DSTUB13, "c3_v4_openR": dict(C3_V4),
         "c3_v4_dStub2": {**C3_V4, "len_stub2_mm": 14.5}}   # HFSS Turn 8: only len_stub2_mm 14.0 -> 14.5 mm vs c3_v4


def r6(v: float) -> float:
    return round(float(v), 6)


def build_layout(p: dict[str, float], orient: dict[str, int], ra_mode: str = "T2_lateral", pad_s_lx: float = PAD_S_LX_C3, pad_s_wy: float = PAD_S_WY_C3) -> dict[str, Any]:
    """orient: {'sh1': +1 inward / -1 outward, 'sh2': ...} (left arm; right arm mirrored)."""
    w50 = p["w50_mm"]
    x_p1i = FEED_MM
    x_a = x_p1i + p["len_pm_mm"]
    x_s1 = x_a + p["len_off_mm"]
    x_s2 = x_s1 + p["len_mid_mm"]
    x_s3 = x_s2 + p["len_mid_mm"]
    x_b = x_s3 + p["len_off_mm"]
    x_p2i = x_b + p["len_pm_mm"]
    x_tot = x_p2i + FEED_MM
    named: list[dict[str, Any]] = []

    def add(name, group, x0, y0, x1, y1):
        named.append({"name": name, "group": group, "bbox": [r6(min(x0, x1)), r6(min(y0, y1)), r6(max(x0, x1)), r6(max(y0, y1))]})

    hw = lambda w: 0.5 * w
    add("feed_L", "feed_pm_L", 0.0, -hw(w50), x_p1i + OV, hw(w50))
    add("pm_L", "feed_pm_L", x_p1i, -hw(p["w_pm_mm"]), x_a + OV, hw(p["w_pm_mm"]))
    add("off_L", "main_core", x_a, -hw(p["w_off_mm"]), x_s1 + OV, hw(p["w_off_mm"]))
    add("mid", "main_core", x_s1, -hw(p["w_mid_mm"]), x_s3, hw(p["w_mid_mm"]))
    add("off_R", "main_core", x_s3 - OV, -hw(p["w_off_mm"]), x_b, hw(p["w_off_mm"]))
    add("pm_R", "feed_pm_R", x_b - OV, -hw(p["w_pm_mm"]), x_p2i, hw(p["w_pm_mm"]))
    add("feed_R", "feed_pm_R", x_p2i - OV, -hw(w50), x_tot, hw(w50))
    for nm, xs, w, ln in (("stub_s1", x_s1, p["w_stub_mm"], p["len_stub_mm"]), ("stub_s2", x_s2, p["w_stub2_mm"], p["len_stub2_mm"]),
                          ("stub_s3", x_s3, p["w_stub_mm"], p["len_stub_mm"])):
        add(nm, nm, xs - hw(w), 0.0, xs + hw(w), ln)
    vias, resistors = [], []
    y_t1 = -p["len_a1_mm"]
    y_t2 = y_t1 - p["len_a2_mm"]
    y_rc = y_t2 - (0.5 * p["w_sh2_mm"] + R_SPACING) if ra_mode == "b9_inline" else y_t2   # RLC sheet centre
    y_ps_top = y_rc + 0.5 * PAD_GAP + PAD_S_H                  # signal pad top edge
    for side, xa, sgn in (("L", x_a, +1), ("R", x_b, -1)):
        add(f"la1_{side}", f"arm_{side}", xa - hw(p["w_a1_mm"]), y_t1, xa + hw(p["w_a1_mm"]), 0.0)
        for st, yc, w, ln in (("sh1", y_t1, p["w_sh1_mm"], p["len_sh1_mm"]), ("sh2", y_t2, p["w_sh2_mm"], p["len_sh2_mm"])):
            d = sgn * orient[st]
            add(f"{st}_{side}", f"{st}_{side}", xa, yc - hw(w), xa + d * ln, yc + hw(w))
            xv = xa + d * (ln - VIA_INSET)
            for k, dy in (("A", -VIA_DY), ("B", +VIA_DY)):
                vias.append({"name": f"Via_{st}_{side}_{k}", "x": r6(xv), "y": r6(yc + dy), "radius": VIA_R, "host": f"{st}_{side}"})
        if ra_mode == "b9_inline":
            add(f"la2_{side}", f"arm_{side}", xa - hw(p["w_a2_mm"]), y_ps_top - OV, xa + hw(p["w_a2_mm"]), y_t1 + OV)
            add(f"padS_{side}", f"arm_{side}", xa - hw(PAD_W), y_rc + 0.5 * PAD_GAP, xa + hw(PAD_W), y_ps_top)
            add(f"padG_{side}", f"padG_{side}", xa - hw(PAD_W), y_rc - 0.5 * PAD_GAP - PAD_G_H, xa + hw(PAD_W), y_rc - 0.5 * PAD_GAP)
            for k, dx in (("A", -0.6), ("B", +0.6)):
                vias.append({"name": f"Via_G_{side}_{k}", "x": r6(xa + dx), "y": r6(y_rc - 0.5 * PAD_GAP - 0.5 * PAD_G_H), "radius": VIA_R, "host": f"padG_{side}"})
            resistors.append({"name": f"Ra_{side}_0805", "package": "0805", "param_key": "ra_ohm", "x0": r6(xa - 0.5 * R_SHEET), "y0": r6(y_rc - 0.5 * R_SHEET),
                              "x1": r6(xa + 0.5 * R_SHEET), "y1": r6(y_rc + 0.5 * R_SHEET), "axis": "Y"})
        else:  # "T2_lateral": 0805 rotated 90 deg, directly at node T2 on the OUTWARD side (sh2 is inward); same pad sizes / 1.0 mm gap as b9
            o = -sgn * orient["sh2"]          # outward direction in x
            add(f"la2_{side}", f"arm_{side}", xa - hw(p["w_a2_mm"]), y_t2 - OV, xa + hw(p["w_a2_mm"]), y_t1 + OV)
            xs0 = xa - o * OV                 # signal pad starts 0.1 mm across the arm centreline (face contact with la2 / sh2 root)
            xs1 = xa + o * (OV + pad_s_lx)
            add(f"padS_{side}", f"arm_{side}", xs0, y_t2 - hw(pad_s_wy), xs1, y_t2 + hw(pad_s_wy))
            xg0 = xs1 + o * PAD_GAP
            xg1 = xg0 + o * PAD_G_H
            add(f"padG_{side}", f"padG_{side}", xg0, y_t2 - hw(PAD_W), xg1, y_t2 + hw(PAD_W))
            xgc = 0.5 * (xg0 + xg1)
            for k, dy in (("A", -0.6), ("B", +0.6)):
                vias.append({"name": f"Via_G_{side}_{k}", "x": r6(xgc), "y": r6(y_t2 + dy), "radius": VIA_R, "host": f"padG_{side}"})
            xc = xs1 + o * 0.5 * PAD_GAP
            resistors.append({"name": f"Ra_{side}_0805", "package": "0805", "param_key": "ra_ohm", "x0": r6(min(xc - 0.5 * R_SHEET, xc + 0.5 * R_SHEET)), "y0": r6(y_t2 - 0.5 * R_SHEET),
                              "x1": r6(max(xc - 0.5 * R_SHEET, xc + 0.5 * R_SHEET)), "y1": r6(y_t2 + 0.5 * R_SHEET), "axis": "X"})
    cu = unary_union([box(*n["bbox"]) for n in named])
    bx0, by0, bx1, by1 = cu.bounds
    board = [0.0, r6(math.floor((by0 - EDGE_MARGIN) * 10 + 1e-9) / 10), r6(x_tot), r6(math.ceil((by1 + EDGE_MARGIN) * 10 - 1e-9) / 10)]
    return {
        "board_mm": board, "rects": [[n["bbox"][0], n["bbox"][1], r6(n["bbox"][2] - n["bbox"][0]), r6(n["bbox"][3] - n["bbox"][1])] for n in named],
        "named_rects": named, "polygons": [], "vias": vias, "resistors": resistors,
        "ports": [{"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
                  {"name": "P2", "axis": "X", "x": r6(x_tot), "y": 0.0, "width": w50, "role": "output"}],
        "nodes_x_mm": {"P1i": r6(x_p1i), "A": r6(x_a), "s1": r6(x_s1), "s2": r6(x_s2), "s3": r6(x_s3), "B": r6(x_b), "P2i": r6(x_p2i), "board_x": r6(x_tot)},
        "nodes_y_mm": {"main": 0.0, "T1": r6(y_t1), "T2": r6(y_t2), "Ra_sheet_centre": r6(y_rc)},
        "orientation": orient, "ra_mode": ra_mode, "pad_s_mm": {"len_x": pad_s_lx, "width_y": pad_s_wy} if ra_mode != "b9_inline" else {"len_y": PAD_S_H, "width_x": PAD_W},
    }


ADJ = {("feed_pm_L", "main_core"), ("feed_pm_R", "main_core"), ("stub_s1", "main_core"), ("stub_s2", "main_core"), ("stub_s3", "main_core"),
       ("arm_L", "feed_pm_L"), ("arm_L", "main_core"), ("arm_R", "feed_pm_R"), ("arm_R", "main_core"),
       ("arm_L", "sh1_L"), ("arm_L", "sh2_L"), ("arm_R", "sh1_R"), ("arm_R", "sh2_R")}


def groups(lay) -> dict[str, Any]:
    g: dict[str, list] = {}
    for n in lay["named_rects"]:
        g.setdefault(n["group"], []).append(box(*n["bbox"]))
    return {k: unary_union(v) for k, v in g.items()}


def clearance_matrix(lay) -> dict[str, Any]:
    G = groups(lay)
    names = sorted(G)
    mat, pairs = {}, []
    for a, b in itertools.combinations(names, 2):
        adj = (a, b) in ADJ or (b, a) in ADJ or {a, b} in ({"arm_L", "padG_L"}, {"arm_R", "padG_R"})  # 0805 gap bridged by Ra (fixed 1.0 mm)
        d = float(G[a].distance(G[b]))
        mat[f"{a}|{b}"] = {"distance_mm": round(d, 4), "electrically_adjacent": adj}
        if not adj:
            pa, pb = nearest_points(G[a], G[b])
            pairs.append((d, a, b, (pa.x, pa.y), (pb.x, pb.y)))
    pairs.sort()
    return {"matrix": mat, "min_non_adjacent": {"distance_mm": round(pairs[0][0], 4), "pair": [pairs[0][1], pairs[0][2]]}, "_pairs": pairs, "_G": G}


def requested_pairs(lay, cm) -> dict[str, float]:
    G = cm["_G"]
    nm = {n["name"]: box(*n["bbox"]) for n in lay["named_rects"]}
    d = lambda a, b: round(float(a.distance(b)), 4)
    xb0, yb0, xb1, yb1 = lay["board_mm"]
    edge = box(xb0, yb0, xb1, yb1).exterior
    non_port = unary_union([v for k, v in G.items() if not k.startswith("feed_pm")] + [nm["pm_L"], nm["pm_R"]])
    return {
        "stub_s1-stub_s2": d(G["stub_s1"], G["stub_s2"]), "stub_s2-stub_s3": d(G["stub_s2"], G["stub_s3"]),
        "sh1_L-sh2_L": d(G["sh1_L"], G["sh2_L"]), "sh1_R-sh2_R": d(G["sh1_R"], G["sh2_R"]),
        "arm_L-arm_R (all arm copper incl. sh1/sh2/pads)": d(unary_union([G["arm_L"], G["sh1_L"], G["sh2_L"], G["padG_L"]]), unary_union([G["arm_R"], G["sh1_R"], G["sh2_R"], G["padG_R"]])),
        "sh1_L-sh1_R": d(G["sh1_L"], G["sh1_R"]), "sh2_L-sh2_R": d(G["sh2_L"], G["sh2_R"]),
        "sh1_L-feed_pm_L": d(G["sh1_L"], G["feed_pm_L"]), "sh1_R-feed_pm_R": d(G["sh1_R"], G["feed_pm_R"]),
        "sh2_L-feed_pm_L": d(G["sh2_L"], G["feed_pm_L"]), "sh1_L-main_core": d(G["sh1_L"], G["main_core"]),
        "sh2_L-padS_L (same net, via la2)": d(G["sh2_L"], nm["padS_L"]), "padS_L-padG_L (0805 gap)": d(nm["padS_L"], nm["padG_L"]),
        "copper(excl. port feeds)-board_edge": round(float(min(edge.distance(Point(c)) for c in [])) if False else float(edge.distance(non_port) if not non_port.is_empty else 0.0), 4),
        "copper-board_edge_x (non-port features)": round(min(float(non_port.bounds[0] - xb0), float(xb1 - non_port.bounds[2])), 4),
        "copper-board_edge_y": round(min(float(unary_union(list(G.values())).bounds[1] - yb0), float(yb1 - unary_union(list(G.values())).bounds[3])), 4),
    }


def via_checks(lay) -> dict[str, Any]:
    nm = {n["name"]: box(*n["bbox"]) for n in lay["named_rects"]}
    out, ok = [], True
    for v in lay["vias"]:
        c = Point(v["x"], v["y"]).buffer(v["radius"], 64)
        host = nm[v["host"]]
        inside = bool(host.buffer(1e-9).contains(c))
        margin = float(host.exterior.distance(Point(v["x"], v["y"])) - v["radius"])
        ok &= inside and margin >= 0.2 - 1e-9
        out.append({**v, "inside_host_copper": inside, "edge_margin_mm": round(margin, 4)})
    vv = [(a["name"], b["name"], math.hypot(a["x"] - b["x"], a["y"] - b["y"]) - 2 * VIA_R) for a, b in itertools.combinations(lay["vias"], 2)]
    mn = min(vv, key=lambda t: t[2])
    return {"vias": out, "all_inside_with_ge_0p2mm_margin": bool(ok), "min_via_to_via_edge_gap": {"pair": [mn[0], mn[1]], "gap_mm": round(mn[2], 4)}, "count": len(lay["vias"])}


def rlc_checks(lay, ra_ohm: float) -> list[dict[str, Any]]:
    nm = {n["name"]: box(*n["bbox"]) for n in lay["named_rects"]}
    res = []
    for r in lay["resistors"]:
        side = r["name"].split("_")[1]
        sh = box(r["x0"], r["y0"], r["x1"], r["y1"])
        a_s, a_g = sh.intersection(nm[f"padS_{side}"]).area, sh.intersection(nm[f"padG_{side}"]).area
        t = SUB.copper_thickness_mm
        if r["axis"] == "X":   # current line strictly along X, bridging padS <-> padG across the X gap
            yc = r6(0.5 * (r["y0"] + r["y1"]))
            cl = [[r["x0"], yc, t], [r["x1"], yc, t]]
        else:
            xc = r6(0.5 * (r["x0"] + r["x1"]))
            cl = [[xc, r["y0"], t], [xc, r["y1"], t]]
        gap_axis_ok = _current_line_crosses_gap(cl, nm[f"padS_{side}"], nm[f"padG_{side}"])
        res.append({**r, "resistance_ohm": ra_ohm, "sheet_z_mm": t, "current_line_mm": cl,
                    "current_line_axis": r["axis"], "current_line_bridges_padS_padG": gap_axis_ok,
                    "overlap_x_signal_pad_mm": round(sh.intersection(nm[f"padS_{side}"]).bounds[2] - sh.intersection(nm[f"padS_{side}"]).bounds[0], 4) if r["axis"] == "X" else None,
                    "overlap_x_ground_pad_mm": round(sh.intersection(nm[f"padG_{side}"]).bounds[2] - sh.intersection(nm[f"padG_{side}"]).bounds[0], 4) if r["axis"] == "X" else None,
                    "overlap_area_signal_pad_mm2": round(a_s, 4), "overlap_area_ground_pad_mm2": round(a_g, 4),
                    "face_contact_both_pads": bool(a_s > 1e-3 and a_g > 1e-3), "pad_gap_mm": PAD_GAP})
    return res


def _current_line_crosses_gap(cl, pad_s, pad_g) -> bool:
    """Current line must start in one pad, end in the other and be parallel to the pad-separation axis."""
    from shapely.geometry import LineString
    (xa, ya, _), (xb, yb, _) = cl
    ln = LineString([(xa, ya), (xb, yb)])
    sep_x = abs(pad_s.centroid.x - pad_g.centroid.x) > abs(pad_s.centroid.y - pad_g.centroid.y)
    parallel = (abs(ya - yb) < 1e-9) if sep_x else (abs(xa - xb) < 1e-9)
    ends = {Point(xa, ya).within(pad_s.buffer(1e-9)), Point(xb, yb).within(pad_s.buffer(1e-9))}
    ende = {Point(xa, ya).within(pad_g.buffer(1e-9)), Point(xb, yb).within(pad_g.buffer(1e-9))}
    return bool(parallel and True in ends and True in ende and ln.intersects(pad_s) and ln.intersects(pad_g))


def constraint_graph(lay) -> dict[str, Any]:
    nodes = {n["name"]: n["bbox"] for n in lay["named_rects"]}
    for r in lay["resistors"]:
        nodes[r["name"] + "_sheet"] = [r["x0"], r["y0"], r["x1"], r["y1"]]
    rects = {k: box(*v) for k, v in nodes.items()}
    edges = [[a, b, "face_contact"] for a, b in itertools.combinations(sorted(rects), 2) if rects[a].intersection(rects[b]).area > 1e-6]
    return {"nodes": nodes, "conn_edges": edges, "substrate_bbox": lay["board_mm"]}


def ext_section_effect() -> dict[str, Any]:
    """CIRCUIT-LEVEL ONLY: Core3_ctrl with the layout Ra offset (trace + pad section between T2 and the RLC sheet) inserted."""
    p = CORE3
    l_trace_b9 = 0.5 * p["w_sh2_mm"] + R_SPACING - 0.5 * PAD_GAP - PAD_S_H
    out = {}
    cases = {"ideal_Ra_at_T2 (Core3_ctrl model)": None,
             "b9_inline_Ra_offset": (p["w_a2_mm"], l_trace_b9, PAD_W, PAD_S_H + 0.5 * PAD_GAP),
             "T2_lateral_Ra_offset (selected)": (p["w_a2_mm"], 0.0, PAD_W, OV + PAD_S_H + 0.5 * PAD_GAP)}
    for lab, ext in cases.items():
        rows = []
        for f in dbc.FREQS_301:
            n, els = dbc.build_netlist(p, float(f), None, use_L=False, use_U=False)
            if ext:
                new = []
                for tag, cat, nodes, y in els:
                    if cat == "resistor":
                        n1, n2 = n, n + 1
                        n += 2
                        wt, lt, wp, lp = ext
                        zt, gt = dbc.ms(wt, float(f))
                        zp, gp = dbc.ms(wp, float(f))
                        tr = dbc.y_line(zt, gt, lt) if lt > 0 else np.array([[1e9, -1e9], [-1e9, 1e9]], complex)
                        new += [(tag + "_trace", "abs_nonR", (nodes[0], n1), tr),
                                (tag + "_pad", "abs_nonR", (n1, n2), dbc.y_line(zp, gp, lp)),
                                (tag, cat, (n2,), y)]
                    else:
                        new.append((tag, cat, nodes, y))
                els = new
            Y = dbc.assemble(n, els)
            Y[0, 0] += 0.02
            Y[1, 1] += 0.02
            rhs = np.zeros((n, 2), complex)
            rhs[0, 0] = rhs[1, 1] = 2 / math.sqrt(50)
            V = np.linalg.solve(Y, rhs)
            rows.append((V[0, 0] / math.sqrt(50) - 1, V[1, 0] / math.sqrt(50)))
        S = np.array(rows)
        s21, s11 = dbc.db(S[:, 1]), dbc.db(S[:, 0])
        a = 100 * (1 - abs(S[:, 0]) ** 2 - abs(S[:, 1]) ** 2)
        L, H, SB = dbc.PB_LOW_MASK_301, dbc.PB_HIGH_MASK_301, dbc.SB_MASK_301
        out[lab] = {"pb_low_worst_db": round(float(-s21[L].min()), 4), "pb_low_worst_f": round(float(dbc.FREQS_301[L][np.argmin(s21[L])]), 3),
                    "pb_high_worst_db": round(float(-s21[H].min()), 4), "pb_high_worst_f": round(float(dbc.FREQS_301[H][np.argmin(s21[H])]), 3),
                    "sb_max_s21_db": round(float(s21[SB].max()), 3), "sb_max_s11_db": round(float(s11[SB].max()), 3), "sb_min_A_pct": round(float(a[SB].min()), 3)}
    return {"circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS,
            "offset_sections_(w_trace,l_trace,w_pad,l_pad)_mm": {k: v for k, v in cases.items()}, **out}


def pad_compensation_scan() -> dict[str, Any]:
    """CIRCUIT-LEVEL ONLY: with the selected T2-lateral b9 0805 pad section modelled, rescan ra_ohm / len_a2 / len_sh2
    (0.1 mm / 1 ohm grid) to restore the stopband; recommendation for the Turn 9 pre-solve card, NOT applied to layout."""
    p0 = dict(CORE3)
    lp = OV + PAD_S_H + 0.5 * PAD_GAP

    def ev(p):
        rows = []
        for f in np.concatenate([dbc.OPT_FREQS, dbc.FREQS_301[::6]]):
            n, els = dbc.build_netlist(p, float(f), None, use_L=False, use_U=False)
            new = []
            for tag, cat, nodes, y in els:
                if cat == "resistor":
                    zp, gp = dbc.ms(PAD_W, float(f))
                    new += [(tag + "_pad", "abs_nonR", (nodes[0], n), dbc.y_line(zp, gp, lp)), (tag, cat, (n,), y)]
                    n += 1
                else:
                    new.append((tag, cat, nodes, y))
            Y = dbc.assemble(n, new)
            Y[0, 0] += 0.02
            Y[1, 1] += 0.02
            rhs = np.zeros((n, 2), complex)
            rhs[0, 0] = rhs[1, 1] = 2 / math.sqrt(50)
            V = np.linalg.solve(Y, rhs)
            rows.append((float(f), V[0, 0] / math.sqrt(50) - 1, V[1, 0] / math.sqrt(50)))
        fr = np.array([r[0] for r in rows]); s11 = np.array([r[1] for r in rows]); s21 = np.array([r[2] for r in rows])
        sb = (fr >= 3.3 - 1e-9) & (fr <= 3.7 + 1e-9)
        pb = (fr <= 2.8 + 1e-9) | (fr >= 4.2 - 1e-9)
        a = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
        return {"pb_worst_db": float(-dbc.db(s21[pb]).min()), "sb_s21": float(dbc.db(s21[sb]).max()), "sb_s11": float(dbc.db(s11[sb]).max()), "sb_A": float(a[sb].min())}
    best = None
    for ra in range(60, 241, 4):
        for da2 in np.arange(-3.0, 3.01, 0.5):
            for dsh in (-0.4, -0.2, 0.0, 0.2):
                q = {**p0, "ra_ohm": float(ra), "len_a2_mm": round(p0["len_a2_mm"] + da2, 1), "len_sh2_mm": round(p0["len_sh2_mm"] + dsh, 1)}
                m = ev(q)
                sc = m["pb_worst_db"] + 0.3 * max(0, m["sb_s11"] + 17.0) + 0.3 * max(0, m["sb_s21"] + 24.0) + 0.1 * max(0, 97.5 - m["sb_A"])
                if best is None or sc < best[0]:
                    best = (sc, q, m)
    return {"circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS, "applied_to_layout": False,
            "model": "Core3_ctrl + T2-lateral 0805 signal-pad section (w 2.6 mm, l 2.2 mm) in series before Ra (sampled 2-5 GHz, 76 pts)",
            "scan": "ra 60..240 step 4 ohm, len_a2 +-3.0 step 0.5 mm, len_sh2 -0.4..+0.2 step 0.2 mm",
            "best_changes": {k: best[1][k] for k in ("ra_ohm", "len_a2_mm", "len_sh2_mm")}, "best_metrics": {k: round(v, 4) for k, v in best[2].items()},
            "uncompensated_metrics": {k: round(v, 4) for k, v in ev(p0).items()}}


def _ev_pad(p, lp, wp, freqs):
    rows = []
    for f in freqs:
        n, els = dbc.build_netlist(p, float(f), None, use_L=False, use_U=False)
        new = []
        for tag, cat, nodes, y in els:
            if cat == "resistor":
                zp, gp = dbc.ms(wp, float(f))
                new += [(tag + "_pad", "abs_nonR", (nodes[0], n), dbc.y_line(zp, gp, lp)), (tag, cat, (n,), y)]
                n += 1
            else:
                new.append((tag, cat, nodes, y))
        Y = dbc.assemble(n, new)
        Y[0, 0] += 0.02
        Y[1, 1] += 0.02
        rhs = np.zeros((n, 2), complex)
        rhs[0, 0] = rhs[1, 1] = 2 / math.sqrt(50)
        V = np.linalg.solve(Y, rhs)
        rows.append((float(f), V[0, 0] / math.sqrt(50) - 1, V[1, 0] / math.sqrt(50)))
    fr = np.array([r[0] for r in rows]); s11 = np.array([r[1] for r in rows]); s21 = np.array([r[2] for r in rows])
    sb = (fr >= 3.3 - 1e-9) & (fr <= 3.7 + 1e-9)
    pb = (fr <= 2.8 + 1e-9) | (fr >= 4.2 - 1e-9)
    a = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    return {"pb_worst_db": round(float(-dbc.db(s21[pb]).min()), 4), "sb_s21": round(float(dbc.db(s21[sb]).max()), 3),
            "sb_s11": round(float(dbc.db(s11[sb]).max()), 3), "sb_A": round(float(a[sb].min()), 3)}


def c3_v1_selection() -> dict[str, Any]:
    """CIRCUIT-LEVEL ONLY: compare pad-compensation options for Solve #1 (151 pts, 2-5 GHz)."""
    fr = dbc.FREQS_301[::2]
    opts = {
        "A_b9_pad_2p6x1p6_uncomp (ra126, sh2 12.1)": (CORE3, OV + PAD_S_H + 0.5 * PAD_GAP, PAD_W),
        "B_b9_pad_turn8_rec (ra108, sh2 11.7)": ({**CORE3, "ra_ohm": 108.0, "len_sh2_mm": 11.7}, OV + PAD_S_H + 0.5 * PAD_GAP, PAD_W),
        "C_compact_pad_1p2x1p6_uncomp (ra126, sh2 12.1)": (CORE3, OV + PAD_S_LX_C3 + 0.5 * PAD_GAP, PAD_S_WY_C3),
        "D_compact_pad_1p2x1p6_c3_v1 (ra130, sh2 11.6) SELECTED": (C3_V1, OV + PAD_S_LX_C3 + 0.5 * PAD_GAP, PAD_S_WY_C3),
    }
    return {"circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS,
            "model": "Core3_ctrl + series signal-pad line (len = 0.1 overlap + pad_len_x + 0.5*gap) before Ra",
            "scan_basis": "ra 120..144 step 2 ohm x len_sh2 11.3..11.8 step 0.1 mm for compact pad; score = pb + 0.3*max(0,S11+17) + 0.3*max(0,S21+24) + 0.1*max(0,97.5-A)",
            "options": {k: {"ra_ohm": q["ra_ohm"], "len_sh2_mm": q["len_sh2_mm"], "pad_series_len_mm": round(lp, 3), "pad_width_mm": wp, **_ev_pad(q, lp, wp, fr)}
                        for k, (q, lp, wp) in opts.items()},
            "selected": "D", "reason": "compact pad cuts the unmodelled series section 2.2 -> 1.8 mm; with ra 130 / sh2 11.6 the circuit model restores SB S11 to about -18 dB with A about 98.4 % and keeps passband IL near the ideal Core3_ctrl value (circuit-level only)."}


def plot(lay, cm, req, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    col = {"feed_pm_L": "#d4a017", "feed_pm_R": "#d4a017", "main_core": "#c87533", "stub_s1": "#b8860b", "stub_s2": "#b8860b", "stub_s3": "#b8860b",
           "arm_L": "#cd853f", "arm_R": "#cd853f", "sh1_L": "#a0522d", "sh1_R": "#a0522d", "sh2_L": "#8b4513", "sh2_R": "#8b4513", "padG_L": "#555555", "padG_R": "#555555"}
    fig, axs = plt.subplots(1, 2, figsize=(22, 10), gridspec_kw={"width_ratios": [1.7, 1]})
    xb0, yb0, xb1, yb1 = lay["board_mm"]
    for k, ax in enumerate(axs):
        ax.add_patch(Rectangle((xb0, yb0), xb1 - xb0, yb1 - yb0, fc="#e8f0e0", ec="k", lw=1.2))
        for n in lay["named_rects"]:
            x0, y0, x1, y1 = n["bbox"]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=col.get(n["group"], "#c87533"), ec="k", lw=0.3, alpha=0.95))
        for r in lay["resistors"]:
            ax.add_patch(Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], fc="#1f77b4", ec="navy", hatch="///", lw=0.8, alpha=0.85))
        for v in lay["vias"]:
            ax.add_patch(Circle((v["x"], v["y"]), v["radius"], fc="white", ec="k", lw=0.6))
        for prt in lay["ports"]:
            ax.plot([prt["x"], prt["x"]], [-prt["width"] / 2, prt["width"] / 2], "r-", lw=4)
        ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax = axs[0]
    ax.set_xlim(xb0 - 2, xb1 + 2); ax.set_ylim(yb0 - 2, yb1 + 2)
    nx = lay["nodes_x_mm"]
    for prt in lay["ports"]:
        ax.annotate(prt["name"], (prt["x"], 0), xytext=(prt["x"] + (-4 if prt["x"] > 0 else 1.0), 3), color="r", fontsize=12, weight="bold")
    for k in ("A", "s1", "s2", "s3", "B"):
        ax.axvline(nx[k], color="gray", ls=":", lw=0.7); ax.text(nx[k], yb1 - 1.5, k, ha="center", fontsize=10)
    ax.text(nx["s2"], 6, "Main Core (3 open stubs)", ha="center", fontsize=10, bbox=dict(fc="w", alpha=0.7))
    ax.text(nx["A"] + 6, lay["nodes_y_mm"]["T1"] + 3.5, "Absorber arm L: la1→sh1→la2→sh2→Ra_L", fontsize=9, bbox=dict(fc="w", alpha=0.7))
    ax.text(nx["B"] - 6, lay["nodes_y_mm"]["T1"] + 3.5, "Absorber arm R → Ra_R", fontsize=9, ha="right", bbox=dict(fc="w", alpha=0.7))
    for d, a, b, pa, pb in cm["_pairs"][:6]:
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], "m--", lw=1)
        ax.text(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), f"{d:.2f}", color="m", fontsize=8)
    ax.annotate("", (xb0, yb0 - 1), (xb1, yb0 - 1), arrowprops=dict(arrowstyle="<->"))
    ax.text(0.5 * (xb0 + xb1), yb0 - 1.8, f"board {xb1 - xb0:.1f} mm", ha="center")
    ax.annotate("", (xb1 + 1, yb0), (xb1 + 1, yb1), arrowprops=dict(arrowstyle="<->"))
    ax.text(xb1 + 1.3, 0.5 * (yb0 + yb1), f"{yb1 - yb0:.1f} mm", rotation=90, va="center")
    ax.set_title(f"Core3_ctrl planar layout, RO4350B 0.762 mm, board {xb1 - xb0:.1f} x {yb1 - yb0:.1f} mm, min non-adjacent clearance "
                 f"{cm['min_non_adjacent']['distance_mm']:.2f} mm ({'/'.join(cm['min_non_adjacent']['pair'])})\n"
                 f"layout geometry only — electrical: 候选，电路级预测，未经 HFSS 验证", fontsize=10)
    ax = axs[1]
    xa = nx["A"]; yn = lay["nodes_y_mm"]
    ax.set_xlim(xa - 8, xa + 15); ax.set_ylim(yn["T2"] - 6, 3)
    for key, lbl in (("T1", "T1 (sh1 centreline)"), ("T2", "T2 (sh2 centreline)"), ("Ra_sheet_centre", "Ra sheet centre")):
        ax.axhline(yn[key], color="gray", ls=":", lw=0.8); ax.text(xa + 14.5, yn[key] + 0.2, lbl, ha="right", fontsize=8)
    r = lay["resistors"][0]
    ax.annotate("Ra_L 0805 RLC sheet 1.2x1.2 (axis X)\n0.1 mm face overlap on both pads, 1.0 mm gap", ((r["x0"] + r["x1"]) / 2, r["y0"]), xytext=(xa - 7.5, yn["T2"] - 4.5),
                arrowprops=dict(arrowstyle="->"), fontsize=8)
    gx = [v for v in lay["vias"] if v["name"].startswith("Via_G_L")][0]
    ax.annotate("ground pad + 2 vias r=0.3", (gx["x"], gx["y"] + 0.6), xytext=(xa - 7.5, yn["T2"] + 3.5), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.annotate("sh1 shorted stub (vias r=0.3, 0.6 mm from end)", (xa + CORE3["len_sh1_mm"] - 0.6, yn["T1"]), xytext=(xa + 2, yn["T1"] + 4), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.annotate("sh2 shorted stub", (xa + C3_V1["len_sh2_mm"] - 0.6, yn["T2"]), xytext=(xa + 6, yn["T2"] + 4), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.text(xa + 0.6, -6, f"la1 w={CORE3['w_a1_mm']} L={CORE3['len_a1_mm']}", rotation=90, fontsize=8)
    ax.text(xa + 0.4, yn["T1"] - 8, f"la2 w={CORE3['w_a2_mm']} L={CORE3['len_a2_mm']}", rotation=90, fontsize=8)
    ax.set_title(f"Zoom: absorber arm L (A → sh1 → sh2 → Ra_L); sh2–padS gap {req['sh2_L-padS_L (same net, via la2)']:.2f} mm", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def var_meta(p):
    return {k: {"var": f"p_{k}", "unit": ("ohm" if k.endswith("_ohm") else "mm"), "role": ("locked" if k == "w50_mm" else "independent")} for k in p}


def main(case: str = "c3_v1") -> int:
    global OUT_JSON, OUT_PNG, OUT_GRAPH
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = CASES[case]
    if case != "c3_v1":   # keep the refreshed Turn-8/c3_v1 files untouched; write per-case files
        OUT_JSON, OUT_PNG, OUT_GRAPH = (OUT_DIR / f"{case}_layout_check.json", OUT_DIR / f"{case}_layout_preview.png", OUT_DIR / f"{case}_constraint_graph.json")
    # orientation enumeration (sh1/sh2 inward=+1 / outward=-1), mirrored L/R
    options = []
    for o1, o2 in itertools.product((+1, -1), repeat=2):
        lay = build_layout(p, {"sh1": o1, "sh2": o2})
        cm = clearance_matrix(lay)
        req = requested_pairs(lay, cm)
        feasible = bool(req["copper-board_edge_x (non-port features)"] >= EDGE_MARGIN - 1e-9 and cm["min_non_adjacent"]["distance_mm"] >= CLR_TARGET - 1e-9)
        options.append({"orient": {"sh1": "inward" if o1 > 0 else "outward", "sh2": "inward" if o2 > 0 else "outward"}, "_o": (o1, o2),
                        "min_non_adjacent_mm": cm["min_non_adjacent"]["distance_mm"], "min_pair": cm["min_non_adjacent"]["pair"],
                        "edge_margin_x_mm": req["copper-board_edge_x (non-port features)"], "board_mm": lay["board_mm"], "feasible": feasible})
    feas = [o for o in options if o["feasible"]] or options
    best = max(feas, key=lambda o: (o["min_non_adjacent_mm"], -(o["board_mm"][3] - o["board_mm"][1])))
    lay_b9 = build_layout(p, {"sh1": best["_o"][0], "sh2": best["_o"][1]}, ra_mode="b9_inline")
    b9_opt = {"board_mm": lay_b9["board_mm"], "min_non_adjacent": clearance_matrix(lay_b9)["min_non_adjacent"]}
    lay = build_layout(p, {"sh1": best["_o"][0], "sh2": best["_o"][1]})
    cm = clearance_matrix(lay)
    req = requested_pairs(lay, cm)
    dry = dry_check_layout({k: lay[k] for k in ("board_mm", "rects", "polygons", "vias", "resistors", "ports")}, expect_connected=False, expected_islands=3, case_id="core3_ctrl_layout")
    vc = via_checks(lay)
    rc = rlc_checks(lay, p["ra_ohm"])
    graph = constraint_graph(lay)
    OUT_GRAPH.write_text(json.dumps(graph, indent=1), encoding="utf-8")
    pre = run_dual_loop_preflight(
        graph_inputs={**graph, "min_spacing_mm": 0.2, "expected_components": 1},
        presolve_inputs={"eps_r": SUB.er, "h_mm": SUB.height_mm, "z0_ohm": 50.0, "actual_w_mm": p["w50_mm"], "f_min_ghz": 2.0, "f_max_ghz": 5.0},
        realizability_inputs={"params": p, "var_meta": var_meta(p), "grid_mm": 0.1, "min_trace_mm": 0.2, "min_gap_mm": 0.2, "f0_ghz": 3.5})
    l4 = l4_realizability_gate(p, var_meta=var_meta(p), grid_mm=0.1, min_trace_mm=0.2, min_gap_mm=0.2, f0_ghz=3.5)
    on = lambda v, g: abs(v / g - round(v / g)) < 1e-6
    param_grid_ok = all(on(v, 0.1) for k, v in p.items() if k.endswith("_mm"))
    grid_ok = param_grid_ok and all(on(v, 0.05) for n in lay["named_rects"] for v in n["bbox"]) and \
        all(on(v[c], 0.05) for v in lay["vias"] for c in ("x", "y")) and all(on(r[c], 0.05) for r in lay["resistors"] for c in ("x0", "y0", "x1", "y1"))
    off01 = sorted({round(v, 4) for n in lay["named_rects"] for v in n["bbox"] if not on(v, 0.1)})
    cu = unary_union([box(*n["bbox"]) for n in lay["named_rects"]])
    islands = [list(map(lambda v: round(v, 4), g.bounds)) for g in (cu.geoms if cu.geom_type == "MultiPolygon" else [cu])]
    h, t = SUB.height_mm, SUB.copper_thickness_mm
    ports = [{**prt, "sheet_plane": "YZ", "sheet_bounds_mm": [prt["x"], -prt["width"] / 2, -h - t, prt["x"], prt["width"] / 2, t],
              "integration_line_mm": [[prt["x"], 0.0, -h], [prt["x"], 0.0, 0.0]], "integration_direction": "+z (ground -> trace)", "impedance_ohm": 50.0,
              "renormalize": True, "flush_with_board_edge": True} for prt in lay["ports"]]
    ext = ext_section_effect()
    checks = {
        "dry_check_layout_ok": bool(dry.get("ok")), "copper_islands_3 (1 signal net + 2 isolated ground pads)": len(islands) == 3,
        "rlc_face_contact_both_pads": all(r["face_contact_both_pads"] for r in rc),
        "rlc_current_line_along_X_bridging_padS_padG": all(r["current_line_axis"] == "X" and r["current_line_bridges_padS_padG"] and abs(r["current_line_mm"][0][1] - r["current_line_mm"][1][1]) < 1e-9 for r in rc),
        "rlc_overlap_ge_0p1mm_both_pads": all(min(r["overlap_x_signal_pad_mm"], r["overlap_x_ground_pad_mm"]) >= 0.1 - 1e-9 for r in rc), "vias_inside_host_ge_0p2mm": vc["all_inside_with_ge_0p2mm_margin"],
        "grid_params_0p1mm_and_coords_0p05mm (centred odd-tenth widths, b9 convention)": bool(grid_ok), "min_trace_ge_0p2": bool(min(v for k, v in p.items() if k.startswith("w")) >= 0.2),
        "min_non_adjacent_clearance_ge_2p0mm": bool(cm["min_non_adjacent"]["distance_mm"] >= CLR_TARGET),
        "edge_margin_ge_3p0mm_non_port": bool(req["copper-board_edge_x (non-port features)"] >= EDGE_MARGIN and req["copper-board_edge_y"] >= EDGE_MARGIN - 1e-9),
        "constraint_graph_passed": bool(pre["constraint_graph"]["passed"]), "l4_realizable": bool(l4.get("realizable")),
        "dual_loop_preflight_allow_hfss": bool(pre["allow_hfss_outer_loop"]),
    }
    report = {
        "case_id": "core3_ctrl_layout_turn8 (refreshed for HFSS c3_v1)", "hfss_solves_launched": 0, "geometry_only": True, "refreshed_for": case,
        "electrical_reference": {"circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS,
                                 "core3_ctrl_circuit_prediction": "0.853 / 0.853 dB worst passband IL; SB S21 -28.7 dB, S11 -17.6 dB, A 98.3 % (候选，电路级预测，未经 HFSS 验证)"},
        "substrate": {"name": "RO4350B_0762", "er": SUB.er, "tand": SUB.tand, "h_mm": SUB.height_mm, "t_mm": SUB.copper_thickness_mm, "via_radius_mm": VIA_R},
        "params_snapped": p, "feed_mm": FEED_MM,
        "length_reference_convention": __doc__.split("Reference-plane / length convention")[1].split('"""')[0].strip(),
        "orientation_enumeration": [{k: v for k, v in o.items() if k != "_o"} for o in options], "selected_orientation": best["orient"], "ra_placement": "T2_lateral (selected)", "ra_placement_alternative_b9_inline": b9_opt,
        "board_mm": lay["board_mm"], "board_size_mm": [round(lay["board_mm"][2] - lay["board_mm"][0], 3), round(lay["board_mm"][3] - lay["board_mm"][1], 3)],
        "nodes_x_mm": lay["nodes_x_mm"], "nodes_y_mm": lay["nodes_y_mm"],
        "polygon_bboxes": lay["named_rects"], "copper_islands_bboxes": islands,
        "clearance": {"min_non_adjacent": cm["min_non_adjacent"], "requested_pairs_mm": req, "group_matrix": cm["matrix"]},
        "ground_vias": vc, "rlc_sheets": rc, "ports": ports,
        "dry_check_layout": dry, "constraint_graph_file": str(OUT_GRAPH.relative_to(ROOT)),
        "constraint_graph_summary": {"n_nodes": len(graph["nodes"]), "n_face_contact_edges": len(graph["conn_edges"])},
        "dual_loop_preflight_inscript": pre, "l4_realizability_gate_inscript": l4,
        "ra_offset_b9_convention_effect": ext,
        "pad_compensation_recommendation_turn9": pad_compensation_scan(),
        "c3_v1_selection": c3_v1_selection() if case == "c3_v1" else "see turn8_core3_layout_check.json",
        "case_changes_vs_core3_ctrl": {k: [CORE3[k], p[k]] for k in p if p[k] != CORE3[k]},
        "c3_v1_changes_vs_core3_ctrl": {"ra_ohm": [CORE3["ra_ohm"], p["ra_ohm"]], "len_sh2_mm": [CORE3["len_sh2_mm"], p["len_sh2_mm"]],
                                        "padS_T2_lateral_mm (len_x x width_y)": [[PAD_S_H, PAD_W], [PAD_S_LX_C3, PAD_S_WY_C3]],
                                        "rlc_current_line": ["Y (bug, Turn 8)", "X (fixed)"]},
        "turn8_backup_dir": "runs/rf_agent/research_exp/task_b_dual_bypass/_turn8_backup",
        "grid_note": {"parameters_on_0p1mm": bool(param_grid_ok), "coordinates_off_0p1_grid_due_to_half_widths": off01[:40],
                      "explanation": "All design parameters are on the 0.1 mm grid; copper edges of centred traces with odd-tenth widths (e.g. w50=1.7 -> +/-0.85) fall on 0.05 mm, identical to the frozen b9 layout."},
        "ra_bridged_gap_mm": {"arm_L-padG_L": cm["matrix"].get("arm_L|padG_L", {}).get("distance_mm"), "arm_R-padG_R": cm["matrix"].get("arm_R|padG_R", {}).get("distance_mm")},
        "checks": checks, "all_layout_checks_pass": bool(all(checks.values())),
    }
    plot(lay, cm, req, OUT_PNG)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({"checks": checks, "board": report["board_size_mm"], "orient": best["orient"], "min_clear": cm["min_non_adjacent"], "req": req, "ext": ext}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "c3_v1"))


