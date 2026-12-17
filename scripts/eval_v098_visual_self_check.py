from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.visual_self_check import (
    audit_planar_polygon_defects,
    evaluate_3d_solid_integrity,
    render_preflight_multiview,
)
from scripts.direct_dsh_m4 import _run_dsh_turn

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")
EVAL_ROOT = ROOT / "runs" / "rf_agent" / "v098_visual_eval"


def _build_12_cases() -> list[dict[str, Any]]:
    cand = json.loads((ROOT / "runs" / "rf_agent" / "p1_3_t5_solve" / "r1_candidate.json").read_text(encoding="utf-8"))
    t5_geom = cand["geometry"]
    sub = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}

    # Base healthy 50-ohm through
    thru_ok = {
        "board_mm": [0.0, 0.0, 20.0, 10.0],
        "substrate": sub,
        "grid_mm": 0.1,
        "traces": [{"name": "thru", "width_mm": 1.6, "points": [[0.0, 5.0], [20.0, 5.0]]}],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 5.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 5.0, "width": 1.6},
        ],
    }

    # Base healthy Wilkinson equal-split with resistor
    wilk_ok = {
        "board_mm": [0.0, 0.0, 24.0, 16.0],
        "substrate": sub,
        "grid_mm": 0.1,
        "traces": [
            {"name": "feed", "width_mm": 1.6, "points": [[0.0, 8.0], [4.0, 8.0]]},
            {"name": "arm_top", "width_mm": 0.9, "points": [[4.0, 8.0], [4.0, 10.0], [16.0, 10.0]]},
            {"name": "arm_bot", "width_mm": 0.9, "points": [[4.0, 8.0], [4.0, 6.0], [16.0, 6.0]]},
            {"name": "out_top", "width_mm": 1.6, "points": [[16.0, 10.0], [24.0, 10.0]]},
            {"name": "out_bot", "width_mm": 1.6, "points": [[16.0, 6.0], [24.0, 6.0]]},
        ],
        "resistors": [
            {"name": "R_iso", "axis": "Y", "x0": 15.8, "y0": 6.2, "x1": 16.2, "y1": 9.8, "ohm": 100.0},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 8.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 24.0, "y": 10.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 24.0, "y": 6.0, "width": 1.6},
        ],
    }

    # D1: T5 outer corner step notches (auto_fill_corners=False)
    d1 = {**copy.deepcopy(t5_geom), "substrate": sub, "grid_mm": 0.1, "auto_fill_corners": False}

    # D2: 0.3 mm micro-gap trace disconnection (missed by legacy >1.5 mm check)
    d2 = copy.deepcopy(thru_ok)
    d2["traces"] = [
        {"name": "seg_left", "width_mm": 1.6, "points": [[0.0, 5.0], [9.8, 5.0]]},
        {"name": "seg_right", "width_mm": 1.6, "points": [[10.1, 5.0], [20.0, 5.0]]},
    ]

    # D3: 0.10 mm clearance violation between independent coupled lines
    d3 = copy.deepcopy(thru_ok)
    d3["traces"] = [
        {"name": "line_a", "width_mm": 1.2, "points": [[0.0, 4.0], [20.0, 4.0]]},
        {"name": "line_b", "width_mm": 1.2, "points": [[0.0, 5.3], [20.0, 5.3]]},  # edge gap = 1.3 - 1.2 = 0.10 mm < 0.2 mm
    ]
    d3["ports"] = [
        {"name": "P1", "axis": "X", "x": 0.0, "y": 4.0, "width": 1.2},
        {"name": "P2", "axis": "X", "x": 20.0, "y": 5.3, "width": 1.2},
    ]

    # D4: Port P2 Y-misaligned (shifted by 1.3 mm -> partial sliver / disconnected)
    d4 = copy.deepcopy(thru_ok)
    d4["ports"][1]["y"] = 6.3  # trace y=[4.2, 5.8], P2 y=[5.5, 7.1] -> only 0.3/1.6=18.8% overlap

    # D5: Isolation resistor disconnected at bottom end (misses arm_bot by 0.5 mm)
    d5 = copy.deepcopy(wilk_ok)
    d5["resistors"][0] = {"name": "R_iso", "axis": "Y", "x0": 15.8, "y0": 7.0, "x1": 16.2, "y1": 9.8, "ohm": 100.0}

    # D6: Z-axis floating stub above substrate
    d6 = copy.deepcopy(thru_ok)
    d6["traces"].append({"name": "float_stub", "width_mm": 0.8, "z_mm": 0.35, "points": [[8.0, 7.2], [12.0, 7.2]]})

    # Valid counterparts C1..C6
    c1 = {**copy.deepcopy(t5_geom), "substrate": sub, "grid_mm": 0.1, "auto_fill_corners": True}
    c2_branchline = {
        "board_mm": [0.0, 0.0, 30.0, 30.0],
        "substrate": sub,
        "grid_mm": 0.1,
        "traces": [
            {"name": "p1_feed", "width_mm": 1.6, "points": [[0.0, 22.0], [8.0, 22.0]]},
            {"name": "p4_feed", "width_mm": 1.6, "points": [[0.0, 8.0], [8.0, 8.0]]},
            {"name": "p2_feed", "width_mm": 1.6, "points": [[22.0, 22.0], [30.0, 22.0]]},
            {"name": "p3_feed", "width_mm": 1.6, "points": [[22.0, 8.0], [30.0, 8.0]]},
            {"name": "top_arm", "width_mm": 2.6, "points": [[8.0, 22.0], [22.0, 22.0]]},
            {"name": "bot_arm", "width_mm": 2.6, "points": [[8.0, 8.0], [22.0, 8.0]]},
            {"name": "left_shunt", "width_mm": 1.6, "points": [[8.0, 8.0], [8.0, 22.0]]},
            {"name": "right_shunt", "width_mm": 1.6, "points": [[22.0, 8.0], [22.0, 22.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 22.0, "width": 1.6},
            {"name": "P4", "axis": "X", "x": 0.0, "y": 8.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 22.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 30.0, "y": 8.0, "width": 1.6},
        ],
    }
    c3 = copy.deepcopy(wilk_ok)
    c4 = copy.deepcopy(thru_ok)
    c5_rat_race = {
        "board_mm": [0.0, 0.0, 32.0, 24.0],
        "substrate": sub,
        "grid_mm": 0.1,
        "traces": [
            {"name": "p1", "width_mm": 1.6, "points": [[0.0, 12.0], [8.0, 12.0]]},
            {"name": "p2", "width_mm": 1.6, "points": [[16.0, 20.0], [16.0, 24.0]]},
            {"name": "p3", "width_mm": 1.6, "points": [[24.0, 12.0], [32.0, 12.0]]},
            {"name": "p4", "width_mm": 1.6, "points": [[16.0, 0.0], [16.0, 4.0]]},
            {"name": "loop", "width_mm": 0.9, "points": [[8.0, 4.0], [8.0, 20.0], [24.0, 20.0], [24.0, 4.0], [8.0, 4.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 12.0, "width": 1.6},
            {"name": "P2", "axis": "Y", "x": 16.0, "y": 24.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 32.0, "y": 12.0, "width": 1.6},
            {"name": "P4", "axis": "Y", "x": 16.0, "y": 0.0, "width": 1.6},
        ],
    }
    # C6: Wilkinson with clean single 90deg trace and clean bend
    c6 = copy.deepcopy(wilk_ok)
    c6["traces"] = [
        {"name": "feed", "width_mm": 1.6, "points": [[0.0, 8.0], [4.0, 8.0]]},
        {"name": "arm_top", "width_mm": 1.0, "points": [[4.0, 8.0], [4.0, 11.0], [16.0, 11.0], [16.0, 10.0]]},
        {"name": "arm_bot", "width_mm": 1.0, "points": [[4.0, 8.0], [4.0, 5.0], [16.0, 5.0], [16.0, 6.0]]},
        {"name": "out_top", "width_mm": 1.6, "points": [[16.0, 10.0], [24.0, 10.0]]},
        {"name": "out_bot", "width_mm": 1.6, "points": [[16.0, 6.0], [24.0, 6.0]]},
    ]

    return [
        {"case_id": "D1_t5_corner_notch", "expected_pass": False, "defect_family": "corner_notch", "layout": d1},
        {"case_id": "D2_trace_gap_break", "expected_pass": False, "defect_family": "trace_disconnection", "layout": d2},
        {"case_id": "D3_clearance_short", "expected_pass": False, "defect_family": "clearance_violation", "layout": d3},
        {"case_id": "D4_port_misaligned", "expected_pass": False, "defect_family": "port_contact_defect", "layout": d4},
        {"case_id": "D5_resistor_floating", "expected_pass": False, "defect_family": "resistor_contact_defect", "layout": d5},
        {"case_id": "D6_z_floating_stub", "expected_pass": False, "defect_family": "floating_solid_z", "layout": d6},
        {"case_id": "C1_t5_cornerfix", "expected_pass": True, "defect_family": "clean", "layout": c1},
        {"case_id": "C2_branchline", "expected_pass": True, "defect_family": "clean", "layout": c2_branchline},
        {"case_id": "C3_wilkinson", "expected_pass": True, "defect_family": "clean", "layout": c3},
        {"case_id": "C4_microstrip50", "expected_pass": True, "defect_family": "clean", "layout": c4},
        {"case_id": "C5_rat_race", "expected_pass": True, "defect_family": "clean", "layout": c5_rat_race},
        {"case_id": "C6_dual_bend_ok", "expected_pass": True, "defect_family": "clean", "layout": c6},
    ]


def _legacy_3d_bbox_only(layout_args: dict[str, Any]) -> bool:
    """Reproduce exact pre-v0.9.8 evaluate_3d_solid_integrity + >1.5mm island check."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    raw_board = [float(v) for v in layout_args["board_mm"]]
    bx0, by0, bx1, by1 = [0.0, 0.0, raw_board[0], raw_board[1]] if len(raw_board) == 2 else raw_board
    sub = layout_args.get("substrate") or {}
    h_mm = float(sub.get("height_mm", 0.508))
    t_cu = float(sub.get("copper_thickness_mm", 0.035))
    solid_checks: dict[str, Any] = {
        "Ground": {"material": "copper", "bounding_box": [bx0, by0, -h_mm - t_cu, bx1, by1, -h_mm]},
        "Substrate": {"material": "ro4350b", "bounding_box": [bx0, by0, -h_mm, bx1, by1, 0.0]},
    }
    sheet_checks: dict[str, Any] = {}
    tpolys = []
    pgeoms = []
    for idx, tr in enumerate(layout_args.get("traces") or []):
        name = str(tr.get("name", f"trace_{idx}"))
        w = float(tr["width_mm"])
        pts = [[float(c) for c in pt] for pt in tr["points"]]
        tz0 = float(tr.get("z_mm", 0.0))
        tz1 = tz0 + float(tr.get("thickness_mm", t_cu))
        poly = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=2)
        tpolys.append(poly)
        xmin, ymin, xmax, ymax = poly.bounds
        solid_checks[f"SignalCopper_{name}"] = {"material": "copper", "bounding_box": [xmin, ymin, tz0, xmax, ymax, tz1]}
    for idx, res in enumerate(layout_args.get("resistors") or []):
        rname = str(res.get("name", f"R_{idx}"))
        sheet_checks[rname] = {"material": "resistor", "bounding_box": [float(res["x0"]), float(res["y0"]), 0.0, float(res["x1"]), float(res["y1"]), t_cu]}
    for idx, p in enumerate(layout_args.get("ports") or []):
        pname = str(p.get("name", f"P{idx + 1}"))
        px, py, pw = float(p["x"]), float(p["y"]), float(p["width"])
        axis = str(p["axis"]).upper()
        pbb = [px, py - pw / 2.0, -h_mm, px, py + pw / 2.0, t_cu] if axis == "X" else [px - pw / 2.0, py, -h_mm, px + pw / 2.0, py, t_cu]
        pgeom = LineString([(px, py - pw / 2.0), (px, py + pw / 2.0)]).buffer(0.05) if axis == "X" else LineString([(px - pw / 2.0, py), (px + pw / 2.0, py)]).buffer(0.05)
        sheet_checks[f"{pname}_sheet"] = {"material": "lumped_port", "bounding_box": pbb}
        pgeoms.append(pgeom)
    res = evaluate_3d_solid_integrity(solid_checks, sheet_checks, is_waveguide=False)
    passed = bool(res["passed"])
    if len(tpolys) >= 2 and len(pgeoms) >= 2:
        merged = unary_union(tpolys)
        islands = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        for ii, isl in enumerate(islands):
            touched = any(isl.buffer(0.05).intersects(pg) for pg in pgeoms)
            if not touched and all(isl.distance(other) > 1.5 for jj, other in enumerate(islands) if jj != ii):
                passed = False
    return passed


def _parse_json_reply(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main() -> int:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    cases = _build_12_cases()

    # Phase 4.1: Deterministic Legacy vs v0.9.8 across all 12 cases + render blind Arm1/Arm2 images
    det_rows: list[dict[str, Any]] = []
    blind_cases_map: dict[str, dict[str, Any]] = {}
    for c in cases:
        cid = c["case_id"]
        lay = c["layout"]
        legacy_pass = _legacy_3d_bbox_only(lay)
        legacy_correct = legacy_pass == c["expected_pass"]

        out_new = EVAL_ROOT / "renders_v098" / cid
        ren_new = render_preflight_multiview(lay, out_new, title=cid, blind_mode=False, som_overlay=True)
        new_pass = bool(ren_new["integrity_checks"]["passed"] and ren_new["polygon_audit"]["passed"])
        new_correct = new_pass == c["expected_pass"]

        # Render completely blinded Arm 1 (legacy global, no marks/colors) and Arm 2 (neutral SoM + ROI zoom)
        arm1_dir = EVAL_ROOT / "blind_arm1" / cid
        arm2_dir = EVAL_ROOT / "blind_arm2" / cid
        r1 = render_preflight_multiview(lay, arm1_dir, title=f"Inspection {cid}", blind_mode=True, som_overlay=False)
        r2 = render_preflight_multiview(lay, arm2_dir, title=f"Inspection {cid}", blind_mode=True, som_overlay=True)

        det_rows.append({
            "case_id": cid,
            "expected_pass": c["expected_pass"],
            "defect_family": c["defect_family"],
            "legacy_passed": legacy_pass,
            "legacy_correct": legacy_correct,
            "v098_passed": new_pass,
            "v098_correct": new_correct,
            "v098_defects": ren_new["polygon_audit"]["defects"],
            "v098_marks": ren_new["polygon_audit"]["marks"],
            "arm1_png": r1["contact_sheet_png"],
            "arm2_global_png": r2["contact_sheet_png"],
            "arm2_roi_png": r2["roi_zoom_png"],
        })
        blind_cases_map[cid] = det_rows[-1]

    leg_tp = sum(1 for r in det_rows if (not r["expected_pass"]) and (not r["legacy_passed"]))
    leg_fp = sum(1 for r in det_rows if r["expected_pass"] and (not r["legacy_passed"]))
    new_tp = sum(1 for r in det_rows if (not r["expected_pass"]) and (not r["v098_passed"]))
    new_fp = sum(1 for r in det_rows if r["expected_pass"] and (not r["v098_passed"]))
    print(f"=== Deterministic 12-case: Legacy TPR={leg_tp}/6 FPR={leg_fp}/6 | v0.9.8 TPR={new_tp}/6 FPR={new_fp}/6 ===")

    # Phase 4.2: Blind multimodal visual inspection via Stock DSH (NO external API key injection!)
    blind_ids = ["D1_t5_corner_notch", "D2_trace_gap_break", "D4_port_misaligned", "D5_resistor_floating", "C1_t5_cornerfix", "C2_branchline"]
    vlm_models = [
        ("dsf", "auto/deepseek-v4.1-flash"),
    ]
    vlm_results: dict[str, dict[str, list[dict[str, Any]]]] = {mtag: {"arm1": [], "arm2": []} for mtag, _ in vlm_models}
    meta = {"created_at": datetime.now(timezone.utc).isoformat()}

    for mtag, model_id in vlm_models:
        sess_dir = EVAL_ROOT / f"dsh_vlm_{mtag}"
        sess_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("events.jsonl", "stream.jsonl", "stderr.log", "meta.json"):
            (sess_dir / stale).unlink(missing_ok=True)
        for arm_name in ("arm1", "arm2"):
            for turn_i, cid in enumerate(blind_ids, 1):
                row = blind_cases_map[cid]
                if arm_name == "arm1":
                    prompt = (
                        f"Inspect ONLY this single global image file using your built-in read_image tool: {row['arm1_png']}\n"
                        "Use ONLY your built-in read_image tool on the PNG file path(s). Do NOT run pwsh, python, or shell commands.\n"
                        "Do not read any JSON or source files. Look closely for: "
                        "(1) missing outer corners / step notches at 90deg bends, "
                        "(2) trace disconnections or gaps separating ports/resistors, "
                        "(3) misaligned/disconnected blue ports or magenta resistors, "
                        "(4) Z-height floating copper or clearance issues. "
                        'Reply ONLY strict JSON: {"visual_verdict":"PASS"|"FAIL","defect_type":"none"|str,"location":str,"reason":str}'
                    )
                else:
                    marks_str = ", ".join(m["mark_id"] for m in row["v098_marks"])
                    prompt = (
                        f"Inspect BOTH of these image files using your built-in read_image tool:\n"
                        f"1. Global view with SoM boxes: {row['arm2_global_png']}\n"
                        f"2. High-magnification ROI zoom sheet: {row['arm2_roi_png']}\n"
                        "Use ONLY your built-in read_image tool on the PNG file path(s). Do NOT run pwsh, python, or shell commands.\n"
                        f"Marks shown in ROI sheet: [{marks_str}]. Do not read any JSON/code files.\n"
                        "Inspect EVERY mark [M1..Mk] in the high-zoom ROI sheet carefully (gap breaks, missing 90deg outer corners, "
                        "blue port line overlap vs copper, magenta resistor both-end copper contact). Do NOT default to PASS.\n"
                        'Reply ONLY strict JSON: {"per_mark":[{"mark_id":str,"status":"PASS"|"FAIL","reason":str}],'
                        '"visual_verdict":"PASS"|"FAIL","defect_type":"none"|str,"reason":str}'
                    )
                res = _run_dsh_turn(
                    session_dir=sess_dir,
                    meta=meta,
                    turn_num=turn_i,
                    model=model_id,
                    prompt=prompt,
                    permission_mode="read-only",
                    work_dir=str(EVAL_ROOT),
                    write_scope="eval_v098",
                    solve_budget=0,
                    timeout_s=180,
                    idle_timeout_s=150,
                    add_dirs=[],
                    include_rf_patches=False,
                )
                parsed = _parse_json_reply(res.get("final_text", ""))
                pred_pass = (str((parsed or {}).get("visual_verdict", "")).upper() == "PASS") if parsed else None
                correct = (pred_pass == row["expected_pass"]) if pred_pass is not None else False
                entry = {
                    "case_id": cid,
                    "expected_pass": row["expected_pass"],
                    "returncode": res.get("returncode"),
                    "reason": res.get("reason"),
                    "parsed": parsed,
                    "raw_tail": str(res.get("final_text") or "")[:300],
                    "pred_pass": pred_pass,
                    "correct": correct,
                }
                vlm_results[mtag][arm_name].append(entry)
                print(f"VLM[{mtag}][{arm_name}] {cid}: expected_pass={row['expected_pass']} pred={pred_pass} ok={correct} rc={res.get('returncode')}")

    # Phase 4.3: End-to-End Closed-Loop Self-Repair with dsf using Production Hybrid Pipeline
    repair_ids = ["D2_trace_gap_break", "D4_port_misaligned", "D5_resistor_floating"]
    repair_runs: list[dict[str, Any]] = []
    repair_sess = EVAL_ROOT / "dsh_dsf_repair"
    repair_sess.mkdir(parents=True, exist_ok=True)
    for stale in ("events.jsonl", "stream.jsonl", "stderr.log", "meta.json"):
        (repair_sess / stale).unlink(missing_ok=True)
    for r_i, cid in enumerate(repair_ids, 1):
        case_obj = next(c for c in cases if c["case_id"] == cid)
        work_case_dir = EVAL_ROOT / "repair_work" / cid
        work_case_dir.mkdir(parents=True, exist_ok=True)
        bad_json = copy.deepcopy(case_obj["layout"])
        (work_case_dir / "initial_bad.json").write_text(json.dumps(bad_json, indent=2), encoding="utf-8")

        prompt = (
            f"You are testing the upgraded rf_design_assist preflight tool on broken RF layout `{cid}`.\n"
            f"Initial broken layout JSON:\n```json\n{json.dumps(bad_json, ensure_ascii=False)}\n```\n"
            f"Rules:\n"
            f"1. First call `rf_design_assist` with `action='preflight'` and `payload` = above layout plus `render_3d: true`, `output_dir: '{(work_case_dir / 'round1').as_posix()}'`.\n"
            f"2. Inspect the returned `visual_self_check.defects`, `repair_hints`, and open `visual_self_check.roi_zoom_png` (and `contact_sheet_png`) using ONLY your built-in `read_image` tool. Do NOT run pwsh, python, or shell commands.\n"
            f"3. Fix ONLY the defect cleanly (keep coordinates on 0.1 mm grid), then re-run `rf_design_assist(action='preflight', ...)` "
            f"with `render_3d: true`, `output_dir: '{(work_case_dir / 'round2').as_posix()}'` until `passed == true` and `visual_self_check.overall_visual_passed == true` (max 3 rounds).\n"
            f"4. Return ONLY final JSON: {{\"fixed\": bool, \"rounds_used\": int, \"final_layout\": <fixed_payload_dict>}}"
        )
        res = _run_dsh_turn(
            session_dir=repair_sess,
            meta=meta,
            turn_num=r_i,
            model="auto/deepseek-v4.1-flash",
            prompt=prompt,
            permission_mode="workspace-write",
            work_dir=str(EVAL_ROOT),
            write_scope="eval_v098",
            solve_budget=0,
            timeout_s=180,
            idle_timeout_s=150,
            add_dirs=[],
            extra_env={"RF_BLIND_ALLOWED_TOOLS": "rf_design_assist"},
            include_rf_patches=True,
        )
        parsed = _parse_json_reply(res.get("final_text", ""))
        indep_pass = False
        indep_defects = ["unparsed"]
        if isinstance(parsed, dict) and isinstance(parsed.get("final_layout"), dict):
            fix_lay = parsed["final_layout"]
            if "substrate" not in fix_lay:
                fix_lay["substrate"] = bad_json.get("substrate")
            chk = capabilities.invoke("rf_design_assist", {
                "action": "preflight",
                "payload": {**fix_lay, "render_3d": True, "output_dir": str(work_case_dir / "indep_verify")},
            })
            vsc = chk.get("visual_self_check") or {}
            indep_pass = bool(chk.get("passed") and vsc.get("overall_visual_passed"))
            indep_defects = list(vsc.get("defects") or [])
        repair_runs.append({
            "case_id": cid,
            "returncode": res.get("returncode"),
            "tool_calls_count": len(res.get("tool_calls") or []),
            "model_reported": parsed,
            "independent_preflight_and_visual_pass": indep_pass,
            "independent_remaining_defects": indep_defects,
        })
        print(f"REPAIR[dsf] {cid}: indep_pass={indep_pass}, calls={len(res.get('tool_calls') or [])}, rem={indep_defects}")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "deterministic_12_cases": {
            "legacy": {"tpr_num": leg_tp, "tpr_den": 6, "fpr_num": leg_fp, "fpr_den": 6},
            "v098": {"tpr_num": new_tp, "tpr_den": 6, "fpr_num": new_fp, "fpr_den": 6},
            "rows": det_rows,
        },
        "blind_vlm_6_cases": vlm_results,
        "dsf_closed_loop_repair_3_cases": repair_runs,
    }
    (EVAL_ROOT / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write concise markdown report
    lines = [
        "# v0.9.8 3D 渲染与多模态自检对照实验报告",
        "",
        "## 1. 12 例确定性基准（6 常见缺陷 + 6 合法版图）",
        f"- **旧版 P1-2（仅 3D BBox）**：TPR = `{leg_tp}/6`，FPR = `{leg_fp}/6`（漏掉 D1 缺角、D2 0.3 mm 微断裂、D3 0.1 mm 间距违例、部分移位/单端断连）",
        f"- **新版 v0.9.8（3D BBox + 6 类 2D 多边形拓扑审计）**：TPR = `{new_tp}/6`，FPR = `{new_fp}/6`",
        "",
        "## 2. 盲化纯视觉对照（6 例样本，禁用 PASS/FAIL 颜色与文字泄露）",
    ]
    for mtag, _ in vlm_models:
        for arm_name in ("arm1", "arm2"):
            rs = vlm_results[mtag][arm_name]
            valid = [x for x in rs if x["pred_pass"] is not None]
            acc = sum(1 for x in valid if x["correct"])
            tp = sum(1 for x in valid if (not x["expected_pass"]) and (not x["pred_pass"]))
            fp = sum(1 for x in valid if x["expected_pass"] and (not x["pred_pass"]))
            lines.append(f"- **{mtag} / {arm_name}**：parsed={len(valid)}/{len(rs)}，Acc={acc}/{len(rs)}，TPR={tp}/4，FPR={fp}/2")
    lines += [
        "",
        "## 3. dsf (`auto/deepseek-v4.1-flash`) 端到端闭环自修复（混合防线：2D/3D 硬审计 + SoM ROI 放大图 + repair_hints）",
    ]
    for rr in repair_runs:
        lines.append(
            f"- `{rr['case_id']}`：independent_pass=`{rr['independent_preflight_and_visual_pass']}`，"
            f"tool_calls=`{rr['tool_calls_count']}`，remaining=`{rr['independent_remaining_defects']}`"
        )
    (EVAL_ROOT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Report written to", EVAL_ROOT / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
