"""Side-by-side showcase: 4 self-modeled RF structures vs 3 Stock DSH dsf (auto/deepseek-v4.1-flash) models in HFSS 2026.1."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.modeling import (
    ComponentInstanceIR,
    ConnectionIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    Solid3DIR,
    Solid3DOpIR,
    SubstrateSpecIR,
    build_wilkinson_graph,
    compile_planar_graph,
    compile_solid_3d,
    import_step_and_solve_hfss,
)
from scripts.direct_dsh_m4 import _run_dsh_turn

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")

SHOWCASE_ROOT = ROOT / "runs" / "rf_agent" / "modeling_v010_showcase"
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(name="RO4350B", er=3.66, tand=0.0037, height_mm=0.762, copper_thickness_mm=0.035)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db(x: complex) -> float:
    return round(20.0 * math.log10(max(abs(x), 1e-12)), 3)


def _parse_json_reply(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    for cand in [s] + re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _solve_planar_layout_in_hfss(
    case_id: str,
    layout: dict[str, Any],
    *,
    n_ports: int,
    center_ghz: float,
    start_ghz: float,
    stop_ghz: float,
    points: int,
    work_tag: str,
    f_eval_ghz: float | None = None,
) -> dict[str, Any]:
    work_root = Path(rf"C:\hfss_v4_work\v010_show\{work_tag}")
    work_root.mkdir(parents=True, exist_ok=True)
    case_dir_existing = SHOWCASE_ROOT / case_id
    if case_dir_existing.exists():
        shutil.rmtree(case_dir_existing, ignore_errors=True)

    meta = {
        "case_id": case_id,
        "family_id": f"showcase_{case_id}",
        "topology": f"showcase_{case_id}",
        "n_ports": n_ports,
        "center_ghz": center_ghz,
        "start_ghz": start_ghz,
        "stop_ghz": stop_ghz,
        "points": points,
        "airbox_margin_xy_mm": 35,
        "airbox_margin_z_mm": 35,
    }
    case_dir = build_and_solve_parametric_v4(
        layout_fn=None,
        params={},
        var_meta={},
        meta=meta,
        substrate=SUB_SPEC,
        grid_mm=None,
        max_delta_s=0.02,
        max_passes=20,
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(layout),
        archive_root=SHOWCASE_ROOT,
        work_root=work_root,
        force_resolve=True,
    )
    aedt_path = case_dir / f"{case_id}.aedt"
    ts_path = case_dir / f"native.s{n_ports}p"
    audit3d = audit_and_render_aedt_3d(
        aedt_path,
        case_dir / "audit3d",
        device_id=case_id,
        work_root=work_root,
        layout_args={**layout, "substrate": SUB_DICT},
    )

    ts = parse_touchstone(ts_path, n_ports=n_ports)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    f_tgt = f_eval_ghz if f_eval_ghz is not None else center_ghz
    i0 = int(np.argmin(np.abs(freqs - f_tgt)))

    metrics: dict[str, Any] = {
        "f_eval_ghz": round(float(freqs[i0]), 4),
        "s11_at_eval_db": _db(S[i0, 0, 0]),
        "s11_min_db": round(float(np.min(20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12)))), 3),
        "s11_min_ghz": round(float(freqs[int(np.argmin(np.abs(S[:, 0, 0])))]), 4),
    }
    if n_ports >= 2:
        metrics["s21_at_eval_db"] = _db(S[i0, 1, 0])
        metrics["s21_max_db"] = round(float(np.max(20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12)))), 3)
    if n_ports >= 3:
        metrics["s31_at_eval_db"] = _db(S[i0, 2, 0])
        metrics["s32_at_eval_db"] = _db(S[i0, 2, 1])

    vsc = audit3d.get("visual_self_check") or {}
    return {
        "case_id": case_id,
        "solved": True,
        "aedt": str(aedt_path),
        "aedt_sha256": _sha256(aedt_path),
        "touchstone": str(ts_path),
        "touchstone_sha256": _sha256(ts_path),
        "audit3d_checks_passed": audit3d.get("checks_passed"),
        "multiview_grid_png": audit3d.get("multiview_grid_png"),
        "roi_zoom_png": vsc.get("roi_zoom_png"),
        "metrics": metrics,
    }


def run_self_models() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. self_wilkinson_2p45g (reuse already-verified solve from Showcase if present)
    wk_dir = SHOWCASE_ROOT / "self_wilkinson_2p45g"
    if (wk_dir / "native.s3p").is_file() and (wk_dir / "audit3d" / "audit_3d.json").is_file():
        ts_wk = parse_touchstone(wk_dir / "native.s3p", n_ports=3)
        f_wk = np.array(ts_wk["freqs_ghz"], dtype=float)
        S_wk = np.array(ts_wk["S"], dtype=complex)
        i0_wk = int(np.argmin(np.abs(f_wk - 2.45)))
        a3_wk = json.loads((wk_dir / "audit3d" / "audit_3d.json").read_text(encoding="utf-8"))
        out["self_wilkinson_2p45g"] = {
            "case_id": "self_wilkinson_2p45g",
            "solved": True,
            "aedt": str(wk_dir / "self_wilkinson_2p45g.aedt"),
            "aedt_sha256": _sha256(wk_dir / "self_wilkinson_2p45g.aedt"),
            "touchstone": str(wk_dir / "native.s3p"),
            "touchstone_sha256": _sha256(wk_dir / "native.s3p"),
            "audit3d_checks_passed": a3_wk.get("checks_passed"),
            "multiview_grid_png": str(wk_dir / "audit3d" / "multiview_grid.png"),
            "roi_zoom_png": str(wk_dir / "audit3d" / "roi_zoom_sheet.png"),
            "metrics": {
                "f_eval_ghz": round(float(f_wk[i0_wk]), 4),
                "s11_at_eval_db": _db(S_wk[i0_wk, 0, 0]),
                "s11_min_db": round(float(np.min(20.0 * np.log10(np.maximum(np.abs(S_wk[:, 0, 0]), 1e-12)))), 3),
                "s11_min_ghz": round(float(f_wk[int(np.argmin(np.abs(S_wk[:, 0, 0])))]), 4),
                "s21_at_eval_db": _db(S_wk[i0_wk, 1, 0]),
                "s21_max_db": round(float(np.max(20.0 * np.log10(np.maximum(np.abs(S_wk[:, 1, 0]), 1e-12)))), 3),
                "s31_at_eval_db": _db(S_wk[i0_wk, 2, 0]),
                "s32_at_eval_db": _db(S_wk[i0_wk, 2, 1]),
            },
        }
    else:
        wk_graph = build_wilkinson_graph(
            w50_mm=1.6,
            w_arm_mm=0.9,
            l_arm_mm=17.4,
            gap_mm=2.0,
            feed_l_mm=5.0,
            r_ohm=100.0,
            substrate=SUB_DICT,
            grid_mm=0.1,
        )
        for c in wk_graph.components:
            if c.pcell == "bend90":
                c.params["miter_frac"] = 0.35
        c_wk = compile_planar_graph(wk_graph)
        assert c_wk.drc_summary["passed"] is True, c_wk.drc_summary
        out["self_wilkinson_2p45g"] = _solve_planar_layout_in_hfss(
            "self_wilkinson_2p45g",
            c_wk.legacy_layout,
            n_ports=3,
            center_ghz=2.45,
            start_ghz=1.5,
            stop_ghz=3.5,
            points=101,
            work_tag="s_wk",
        )
    print("SELF wilkinson DONE:", out["self_wilkinson_2p45g"]["metrics"])

    # 2. self_patch_5p8g (Port-Snapping Inset-Fed 5.8 GHz Patch)
    patch_graph = PlanarGraphIR(
        board_margin_mm=10.0,
        grid_mm=0.1,
        substrate=SubstrateSpecIR(**SUB_DICT),
        components=[
            ComponentInstanceIR(id="feed", pcell="straight", params={"length_mm": 6.0, "width_mm": 1.6}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
            ComponentInstanceIR(
                id="ant",
                pcell="patch",
                params={"length_mm": 12.8, "width_mm": 16.8, "inset_depth_mm": 3.6, "inset_gap_mm": 0.6, "feed_width_mm": 1.6},
            ),
        ],
        connections=[ConnectionIR(src="feed.o2", dst="ant.o1")],
        ports=[ExternalPortBindIR(name="P1", target="feed.o1", port_type="lumped", extend_to_board_edge=True)],
    )
    c_pat = compile_planar_graph(patch_graph)
    assert c_pat.drc_summary["passed"] is True, c_pat.drc_summary
    out["self_patch_5p8g"] = _solve_planar_layout_in_hfss(
        "self_patch_5p8g",
        c_pat.legacy_layout,
        n_ports=1,
        center_ghz=5.8,
        start_ghz=4.8,
        stop_ghz=6.8,
        points=101,
        work_tag="s_pat",
    )
    print("SELF patch DONE:", out["self_patch_5p8g"]["metrics"])

    # 3. self_stub_filter_3p5g (Port-Snapping Tapers + Shunt Tees + Mitered Bent Stubs)
    filt_graph = PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=0.1,
        substrate=SubstrateSpecIR(**SUB_DICT),
        components=[
            ComponentInstanceIR(id="f_in", pcell="straight", params={"length_mm": 5.0, "width_mm": 1.6}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
            ComponentInstanceIR(id="tap_in", pcell="taper", params={"length_mm": 3.0, "w1_mm": 1.6, "w2_mm": 2.4}),
            ComponentInstanceIR(id="t1", pcell="tee", params={"w_in_mm": 2.4, "w_left_mm": 1.6, "w_right_mm": 2.4, "style": "shunt", "direction": "left"}),
            ComponentInstanceIR(id="b1", pcell="bend90", params={"width_mm": 1.6, "direction": "right", "miter_frac": 0.35, "ext_mm": 2.0}),
            ComponentInstanceIR(id="s1", pcell="open_stub", params={"length_mm": 6.4, "width_mm": 1.6}),
            ComponentInstanceIR(id="mid", pcell="straight", params={"length_mm": 12.0, "width_mm": 2.4}),
            ComponentInstanceIR(id="t2", pcell="tee", params={"w_in_mm": 2.4, "w_left_mm": 1.6, "w_right_mm": 2.4, "style": "shunt", "direction": "right"}),
            ComponentInstanceIR(id="b2", pcell="bend90", params={"width_mm": 1.6, "direction": "left", "miter_frac": 0.35, "ext_mm": 2.0}),
            ComponentInstanceIR(id="s2", pcell="open_stub", params={"length_mm": 6.4, "width_mm": 1.6}),
            ComponentInstanceIR(id="tap_out", pcell="taper", params={"length_mm": 3.0, "w1_mm": 2.4, "w2_mm": 1.6}),
            ComponentInstanceIR(id="f_out", pcell="straight", params={"length_mm": 5.0, "width_mm": 1.6}),
        ],
        connections=[
            ConnectionIR(src="f_in.o2", dst="tap_in.o1"),
            ConnectionIR(src="tap_in.o2", dst="t1.o1"),
            ConnectionIR(src="t1.o2", dst="b1.o1"),
            ConnectionIR(src="b1.o2", dst="s1.o1"),
            ConnectionIR(src="t1.o3", dst="mid.o1"),
            ConnectionIR(src="mid.o2", dst="t2.o1"),
            ConnectionIR(src="t2.o2", dst="b2.o1"),
            ConnectionIR(src="b2.o2", dst="s2.o1"),
            ConnectionIR(src="t2.o3", dst="tap_out.o1"),
            ConnectionIR(src="tap_out.o2", dst="f_out.o1"),
        ],
        ports=[
            ExternalPortBindIR(name="P1", target="f_in.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="f_out.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )
    c_flt = compile_planar_graph(filt_graph)
    assert c_flt.drc_summary["passed"] is True, c_flt.drc_summary
    out["self_stub_filter_3p5g"] = _solve_planar_layout_in_hfss(
        "self_stub_filter_3p5g",
        c_flt.legacy_layout,
        n_ports=2,
        center_ghz=3.5,
        start_ghz=1.5,
        stop_ghz=5.5,
        points=161,
        work_tag="s_flt",
    )
    print("SELF stub filter DONE:", out["self_stub_filter_3p5g"]["metrics"])

    # 4. self_wr34_horn_step (True 3D OCCT pyramidal horn transition loft + STEP -> HFSS)
    horn_dir = SHOWCASE_ROOT / "self_wr34_horn_step"
    if horn_dir.exists():
        shutil.rmtree(horn_dir, ignore_errors=True)
    horn_dir.mkdir(parents=True, exist_ok=True)
    horn_ir = Solid3DIR(
        name="self_wr34_horn_step",
        material="vacuum",
        er=1.0,
        ops=[
            Solid3DOpIR(
                name="WR34_Feed",
                op="union",
                shape="box",
                origin_mm=[0.0, -4.318, -2.159],
                size_mm=[8.0, 8.636, 4.318],
            ),
            Solid3DOpIR(
                name="Horn_Flare",
                op="union",
                shape="loft_rect",
                origin_mm=[8.0, 0.0, 0.0],
                axis="X",
                profile_start_mm=[8.636, 4.318],
                profile_end_mm=[20.0, 14.0],
                length_mm=24.0,
            ),
        ],
        ports=[
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, 0.0], "a_mm": 8.636, "b_mm": 4.318, "modes": 3},
            {"name": "P2", "axis": "X", "coord_mm": 32.0, "center_mm": [32.0, 0.0, 0.0], "a_mm": 20.0, "b_mm": 14.0, "modes": 3},
        ],
    )
    c_horn = compile_solid_3d(horn_ir, horn_dir / "self_wr34_horn_step.step")
    horn_solve = import_step_and_solve_hfss(
        c_horn,
        horn_dir,
        freq_ghz=25.0,
        sweep_ghz=(22.0, 28.0, 61),
        aedt_version="2026.1",
        max_delta_s=0.02,
        mesh_max_length_mm=1.0,
        audit_3d=True,
    )
    ts_horn = parse_touchstone(horn_solve["touchstone"], n_ports=6)
    f_h = np.array(ts_horn["freqs_ghz"], dtype=float)
    S_h = np.array(ts_horn["S"], dtype=complex)
    i_h = int(np.argmin(np.abs(f_h - 25.0)))
    out["self_wr34_horn_step"] = {
        "case_id": "self_wr34_horn_step",
        "solved": True,
        "brep_audit": c_horn.brep_audit,
        "solve": horn_solve,
        "metrics_te10_25ghz": {
            "f_ghz": round(float(f_h[i_h]), 4),
            "s11_db": _db(S_h[i_h, 0, 0]),
            "s21_te10_db": _db(S_h[i_h, 3, 0]),
        },
        "multiview_grid_png": horn_solve.get("multiview_grid_png"),
    }
    print("SELF horn DONE:", out["self_wr34_horn_step"]["metrics_te10_25ghz"])
    return out


def _extract_layout_from_dsh_session(events_path: Path, parsed_reply: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(parsed_reply, dict):
        if isinstance(parsed_reply.get("final_layout"), dict) and (
            parsed_reply["final_layout"].get("polygons") or parsed_reply["final_layout"].get("traces")
        ):
            return parsed_reply["final_layout"]
        p_str = parsed_reply.get("compiled_layout_path")
        if isinstance(p_str, str) and Path(p_str).is_file():
            try:
                return json.loads(Path(p_str).read_text(encoding="utf-8"))
            except Exception:
                pass
    # Fallback: scan events.jsonl tool_result from last successful compile_topology/preflight
    if events_path.is_file():
        last_cand: dict[str, Any] | None = None
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("type") == "tool_result" and ev.get("status") == "completed":
                res_raw = ev.get("result")
                if isinstance(res_raw, str):
                    try:
                        res_obj = json.loads(res_raw)
                    except Exception:
                        continue
                    if isinstance(res_obj.get("legacy_layout"), dict):
                        last_cand = res_obj["legacy_layout"]
                    elif isinstance(res_obj.get("compiled_layout_path"), str) and Path(res_obj["compiled_layout_path"]).is_file():
                        last_cand = json.loads(Path(res_obj["compiled_layout_path"]).read_text(encoding="utf-8"))
                    elif res_obj.get("truncated") and isinstance(res_obj.get("detail_path"), str) and Path(res_obj["detail_path"]).is_file():
                        det = json.loads(Path(res_obj["detail_path"]).read_text(encoding="utf-8"))
                        if isinstance(det.get("legacy_layout"), dict):
                            last_cand = det["legacy_layout"]
                        elif isinstance(det.get("compiled_layout_path"), str) and Path(det["compiled_layout_path"]).is_file():
                            last_cand = json.loads(Path(det["compiled_layout_path"]).read_text(encoding="utf-8"))
        if last_cand is not None:
            return last_cand
    return None


def run_dsf_models() -> dict[str, Any]:
    tasks = [
        {
            "case_id": "dsf_wilkinson_2p45g",
            "n_ports": 3,
            "center_ghz": 2.45,
            "start_ghz": 1.5,
            "stop_ghz": 3.5,
            "points": 101,
            "work_tag": "d_wk",
            "task_prompt": (
                "Design a 2.45 GHz equal-split microstrip Wilkinson power divider on RO4350B "
                "(er=3.66, tand=0.0037, h_mm=0.762, t_mm=0.035), 0.1 mm grid.\n"
                "Workflow:\n"
                "1. Call `rf_design_assist(action='microstrip')` for 50 ohm and 70.71 ohm at 2.45 GHz.\n"
                "2. Call `rf_design_assist(action='compile_topology')` with `payload` using either `template='wilkinson'` or explicit `PlanarGraphIR` (`components`, `connections`, `ports`, `resistors`, `substrate`, `render_3d: true`, `output_dir: '<OUT_DIR>'`).\n"
                "3. Inspect `visual_self_check.contact_sheet_png` and `roi_zoom_png` using ONLY your built-in `read_image` tool (DO NOT run pwsh/python/shell). If any defect appears, refine and re-compile until `passed == true`.\n"
                '4. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}'
            ),
        },
        {
            "case_id": "dsf_patch_5p8g",
            "n_ports": 1,
            "center_ghz": 5.8,
            "start_ghz": 5.0,
            "stop_ghz": 6.6,
            "points": 81,
            "work_tag": "d_pat",
            "task_prompt": (
                "Design a 5.8 GHz 50-ohm inset-fed rectangular microstrip patch antenna on RO4350B "
                "(er=3.66, tand=0.0037, h_mm=0.762, t_mm=0.035), 0.1 mm grid.\n"
                "Workflow:\n"
                "1. Call `rf_design_assist(action='microstrip')` for 50 ohm at 5.8 GHz (also estimate half-wave patch length ~12.8 mm, width ~16.8 mm, inset_depth_mm ~3.6, inset_gap_mm ~0.6).\n"
                "2. Call `rf_design_assist(action='compile_topology')` with a port-snapping `PlanarGraphIR` using `straight` feed + `patch` PCell (`anchor: {x:0, y:0, angle_deg:0}`, `connections: [{src:'feed.o2', dst:'ant.o1'}]`, `ports: [{name:'P1', target:'feed.o1', port_type:'lumped', extend_to_board_edge:true}]`, `render_3d: true`, `output_dir: '<OUT_DIR>'`).\n"
                "3. Inspect `visual_self_check.contact_sheet_png` & `roi_zoom_png` via `read_image` only (no pwsh/shell). Ensure `passed == true`.\n"
                '4. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}'
            ),
        },
        {
            "case_id": "dsf_stub_filter_3p5g",
            "n_ports": 2,
            "center_ghz": 3.5,
            "start_ghz": 1.5,
            "stop_ghz": 5.5,
            "points": 161,
            "work_tag": "d_flt",
            "task_prompt": (
                "Design a 3.5 GHz 2-port stub-loaded microstrip filter on RO4350B "
                "(er=3.66, tand=0.0037, h_mm=0.762, t_mm=0.035), 0.1 mm grid.\n"
                "Workflow:\n"
                "1. Call `rf_design_assist(action='microstrip')` for 50 ohm at 3.5 GHz.\n"
                "2. Call `rf_design_assist(action='compile_topology')` building a port-snapping `PlanarGraphIR` with 50-ohm feeds (`straight`), `tee` (`style='shunt'`), mitered `bend90` (`miter_frac=0.35`), and open-circuit `open_stub` (keep stub spacing wide enough so stubs do not touch/violate 0.2 mm clearance), plus `render_3d: true`, `output_dir: '<OUT_DIR>'`.\n"
                "3. Inspect `visual_self_check.contact_sheet_png` & `roi_zoom_png` via `read_image` only (no pwsh/shell). If any defect appears, fix parameters and re-run `compile_topology`.\n"
                '4. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}'
            ),
        },
    ]

    meta = {"showcase": "v0.10.0_dsf"}
    out: dict[str, Any] = {}
    sess_root = SHOWCASE_ROOT / "dsh_dsf_sessions"
    sess_root.mkdir(parents=True, exist_ok=True)

    for idx, t in enumerate(tasks, 1):
        cid = t["case_id"]
        sess_dir = sess_root / cid
        if sess_dir.exists():
            shutil.rmtree(sess_dir, ignore_errors=True)
        sess_dir.mkdir(parents=True, exist_ok=True)
        render_out = (SHOWCASE_ROOT / f"{cid}_dsf_preflight").as_posix()
        prompt = t["task_prompt"].replace("<OUT_DIR>", render_out)
        res = _run_dsh_turn(
            session_dir=sess_dir,
            meta=meta,
            turn_num=idx,
            model="auto/deepseek-v4.1-flash",
            prompt=prompt,
            permission_mode="workspace-write",
            work_dir=str(SHOWCASE_ROOT),
            write_scope="show_dsf",
            solve_budget=0,
            timeout_s=240,
            idle_timeout_s=150,
            add_dirs=[],
            extra_env={"RF_BLIND_ALLOWED_TOOLS": "rf_design_assist"},
            include_rf_patches=True,
        )
        parsed = _parse_json_reply(res.get("final_text", ""))
        layout = _extract_layout_from_dsh_session(sess_dir / "events.jsonl", parsed)
        entry: dict[str, Any] = {
            "case_id": cid,
            "dsh_returncode": res.get("returncode"),
            "dsh_reason": res.get("reason"),
            "tool_calls_count": len(res.get("tool_calls") or []),
            "tool_calls": [tc.get("tool") for tc in (res.get("tool_calls") or [])],
            "summary_from_dsf": (parsed or {}).get("summary") if isinstance(parsed, dict) else res.get("final_text", "")[:300],
            "layout_extracted": layout is not None,
        }
        if layout is not None:
            if "substrate" not in layout:
                layout["substrate"] = SUB_DICT
            pf = capabilities.invoke(
                "rf_design_assist",
                {"action": "preflight", "payload": {**layout, "render_3d": True, "output_dir": str(SHOWCASE_ROOT / f"{cid}_indep_pf")}},
            )
            entry["independent_preflight_passed"] = bool(pf.get("passed"))
            entry["independent_issues"] = list(pf.get("issues") or [])
            entry["preflight_multiview_png"] = (pf.get("visual_self_check") or {}).get("contact_sheet_png")
            try:
                hfss_res = _solve_planar_layout_in_hfss(
                    cid,
                    layout,
                    n_ports=int(t["n_ports"]),
                    center_ghz=float(t["center_ghz"]),
                    start_ghz=float(t["start_ghz"]),
                    stop_ghz=float(t["stop_ghz"]),
                    points=int(t["points"]),
                    work_tag=str(t["work_tag"]),
                )
                entry.update(hfss_res)
            except Exception as exc:
                entry["solved"] = False
                entry["hfss_error"] = repr(exc)
        else:
            entry["solved"] = False
        out[cid] = entry
        print(f"DSF {cid}: rc={entry['dsh_returncode']} calls={entry['tool_calls_count']} pf={entry.get('independent_preflight_passed')} solved={entry.get('solved')} metrics={entry.get('metrics')}")
    return out


def main() -> int:
    SHOWCASE_ROOT.mkdir(parents=True, exist_ok=True)
    self_res = run_self_models()
    dsf_res = run_dsf_models()
    summary = {"self_models": self_res, "dsf_models": dsf_res}
    out_file = SHOWCASE_ROOT / "showcase_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SHOWCASE SUMMARY WRITTEN:", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
