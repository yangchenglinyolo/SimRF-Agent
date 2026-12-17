"""Complex RF Modeling Showcase: 4 advanced self-built structures + 2 Stock DSH dsf runs in HFSS 2026.1."""
from __future__ import annotations

import argparse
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
from rf_agent.devices_v4.unified_planar_builder import _validate_layout, make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.modeling import (
    ComponentInstanceIR,
    ConnectionIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    ResistorBindIR,
    Solid3DIR,
    Solid3DOpIR,
    SubstrateSpecIR,
    compile_planar_graph,
    compile_solid_3d,
    export_compiled_to_edb,
    import_step_and_solve_hfss,
)
from scripts.direct_dsh_m4 import _run_dsh_turn

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")

SHOWCASE_ROOT = ROOT / "runs" / "rf_agent" / "modeling_v010_complex_showcase"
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


def _extract_layout_from_dsh_session(events_path: Path, parsed_reply: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(parsed_reply, dict):
        fl = parsed_reply.get("final_layout")
        if isinstance(fl, dict) and (fl.get("polygons") or fl.get("traces")):
            return fl
        p_str = parsed_reply.get("compiled_layout_path")
        if isinstance(p_str, str) and Path(p_str).is_file():
            try:
                return json.loads(Path(p_str).read_text(encoding="utf-8"))
            except Exception:
                pass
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


def _build_1to4_wilkinson_3p5g() -> Any:
    """Build 5-port 2-stage corporate Wilkinson divider (3.5 GHz, 3 resistors) via PlanarGraphIR."""
    w50, w70, l_arm, stem_wk = 1.6, 0.9, 12.9, 0.6
    sub = SubstrateSpecIR(**SUB_DICT)
    comps = [
        # Stage 1
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": 5.0, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
        ComponentInstanceIR(id="s1_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_wk}),
        ComponentInstanceIR(id="s1_b_t", pcell="bend90", params={"width_mm": w70, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="s1_b_b", pcell="bend90", params={"width_mm": w70, "direction": "left", "miter_frac": 0.35}),
        ComponentInstanceIR(id="s1_arm_t", pcell="straight", params={"length_mm": l_arm, "width_mm": w70}),
        ComponentInstanceIR(id="s1_arm_b", pcell="straight", params={"length_mm": l_arm, "width_mm": w70}),
        ComponentInstanceIR(id="s1_pad_t", pcell="tee", params={"w_in_mm": w70, "w_left_mm": 0.8, "w_right_mm": w50, "style": "shunt", "direction": "right", "stem_mm": 0.2}),
        ComponentInstanceIR(id="s1_pad_b", pcell="tee", params={"w_in_mm": w70, "w_left_mm": 0.8, "w_right_mm": w50, "style": "shunt", "direction": "left", "stem_mm": 0.2}),
        # Symmetric S-jog fan-out (+-4.6 mm in Y) separating Stage 2 branches cleanly
        ComponentInstanceIR(id="jt_1", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
        ComponentInstanceIR(id="jt_b1", pcell="bend90", params={"width_mm": w50, "direction": "left", "miter_frac": 0.35}),
        ComponentInstanceIR(id="jt_v", pcell="straight", params={"length_mm": 3.0, "width_mm": w50}),
        ComponentInstanceIR(id="jt_b2", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="jb_1", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
        ComponentInstanceIR(id="jb_b1", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="jb_v", pcell="straight", params={"length_mm": 3.0, "width_mm": w50}),
        ComponentInstanceIR(id="jb_b2", pcell="bend90", params={"width_mm": w50, "direction": "left", "miter_frac": 0.35}),
    ]
    conns = [
        ConnectionIR(src="feed1.o2", dst="s1_split.o1"),
        ConnectionIR(src="s1_split.o2", dst="s1_b_t.o1"),
        ConnectionIR(src="s1_split.o3", dst="s1_b_b.o1"),
        ConnectionIR(src="s1_b_t.o2", dst="s1_arm_t.o1"),
        ConnectionIR(src="s1_b_b.o2", dst="s1_arm_b.o1"),
        ConnectionIR(src="s1_arm_t.o2", dst="s1_pad_t.o1"),
        ConnectionIR(src="s1_arm_b.o2", dst="s1_pad_b.o1"),
        ConnectionIR(src="s1_pad_t.o3", dst="jt_1.o1"),
        ConnectionIR(src="jt_1.o2", dst="jt_b1.o1"),
        ConnectionIR(src="jt_b1.o2", dst="jt_v.o1"),
        ConnectionIR(src="jt_v.o2", dst="jt_b2.o1"),
        ConnectionIR(src="s1_pad_b.o3", dst="jb_1.o1"),
        ConnectionIR(src="jb_1.o2", dst="jb_b1.o1"),
        ConnectionIR(src="jb_b1.o2", dst="jb_v.o1"),
        ConnectionIR(src="jb_v.o2", dst="jb_b2.o1"),
    ]
    resistors = [
        ResistorBindIR(name="R1", p1="s1_pad_t.o2", p2="s1_pad_b.o2", resistance_ohm=100.0, width_mm=0.8, overlap_mm=0.2),
    ]
    ports = [ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True)]

    for tag, jog_out, rname, p_a, p_b in [
        ("s2t", "jt_b2.o2", "R2", "P2", "P3"),
        ("s2b", "jb_b2.o2", "R3", "P4", "P5"),
    ]:
        comps.extend([
            ComponentInstanceIR(id=f"{tag}_in", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_wk}),
            ComponentInstanceIR(id=f"{tag}_bt", pcell="bend90", params={"width_mm": w70, "direction": "right", "miter_frac": 0.35}),
            ComponentInstanceIR(id=f"{tag}_bb", pcell="bend90", params={"width_mm": w70, "direction": "left", "miter_frac": 0.35}),
            ComponentInstanceIR(id=f"{tag}_at", pcell="straight", params={"length_mm": l_arm, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_ab", pcell="straight", params={"length_mm": l_arm, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_pt", pcell="tee", params={"w_in_mm": w70, "w_left_mm": 0.8, "w_right_mm": w50, "style": "shunt", "direction": "right", "stem_mm": 0.2}),
            ComponentInstanceIR(id=f"{tag}_pb", pcell="tee", params={"w_in_mm": w70, "w_left_mm": 0.8, "w_right_mm": w50, "style": "shunt", "direction": "left", "stem_mm": 0.2}),
            ComponentInstanceIR(id=f"{tag}_ft", pcell="straight", params={"length_mm": 4.5, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_fb", pcell="straight", params={"length_mm": 4.5, "width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src=jog_out, dst=f"{tag}_in.o1"),
            ConnectionIR(src=f"{tag}_in.o2", dst=f"{tag}_split.o1"),
            ConnectionIR(src=f"{tag}_split.o2", dst=f"{tag}_bt.o1"),
            ConnectionIR(src=f"{tag}_split.o3", dst=f"{tag}_bb.o1"),
            ConnectionIR(src=f"{tag}_bt.o2", dst=f"{tag}_at.o1"),
            ConnectionIR(src=f"{tag}_bb.o2", dst=f"{tag}_ab.o1"),
            ConnectionIR(src=f"{tag}_at.o2", dst=f"{tag}_pt.o1"),
            ConnectionIR(src=f"{tag}_ab.o2", dst=f"{tag}_pb.o1"),
            ConnectionIR(src=f"{tag}_pt.o3", dst=f"{tag}_ft.o1"),
            ConnectionIR(src=f"{tag}_pb.o3", dst=f"{tag}_fb.o1"),
        ])
        resistors.append(
            ResistorBindIR(name=rname, p1=f"{tag}_pt.o2", p2=f"{tag}_pb.o2", resistance_ohm=100.0, width_mm=0.8, overlap_mm=0.2)
        )
        ports.extend([
            ExternalPortBindIR(name=p_a, target=f"{tag}_ft.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name=p_b, target=f"{tag}_fb.o2", port_type="lumped", extend_to_board_edge=True),
        ])

    ir = PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=0.1,
        auto_fill_corners=True,
        substrate=sub,
        components=comps,
        connections=conns,
        ports=ports,
        resistors=resistors,
    )
    return compile_planar_graph(ir)


def _build_2x2_patch_array_5p8g() -> Any:
    """Build equal-path 2x2 in-phase corporate-fed inset microstrip patch array (5.8 GHz)."""
    w50, w70, l_qw = 1.6, 0.9, 8.0
    sub = SubstrateSpecIR(**SUB_DICT)
    comps = [
        # Main bottom feed entering +Y at x=-10.0 so Left and Right horizontal runs are IDENTICAL (equal phase)
        ComponentInstanceIR(id="p1_feed", pcell="straight", params={"length_mm": 5.0, "width_mm": w50}, anchor={"x": -10.0, "y": -23.0, "angle_deg": 90.0}),
        ComponentInstanceIR(id="t_main", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": 0.4}),
        # Left column trunk (-X -> +Y -> +X into t_colL)
        ComponentInstanceIR(id="qw_L", pcell="straight", params={"length_mm": l_qw, "width_mm": w70}),
        ComponentInstanceIR(id="h_L", pcell="straight", params={"length_mm": 5.0, "width_mm": w50}),
        ComponentInstanceIR(id="bL_up", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="v_L", pcell="straight", params={"length_mm": 28.0, "width_mm": w50}),
        ComponentInstanceIR(id="bL_in", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="s_L", pcell="straight", params={"length_mm": 1.0, "width_mm": w50}),
        # Right column trunk (+X -> +Y -> +X into t_colR, exact same length as Left!)
        ComponentInstanceIR(id="qw_R", pcell="straight", params={"length_mm": l_qw, "width_mm": w70}),
        ComponentInstanceIR(id="h_R", pcell="straight", params={"length_mm": 5.0, "width_mm": w50}),
        ComponentInstanceIR(id="bR_up", pcell="bend90", params={"width_mm": w50, "direction": "left", "miter_frac": 0.35}),
        ComponentInstanceIR(id="v_R", pcell="straight", params={"length_mm": 28.0, "width_mm": w50}),
        ComponentInstanceIR(id="bR_in", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
        ComponentInstanceIR(id="s_R", pcell="straight", params={"length_mm": 1.0, "width_mm": w50}),
    ]
    conns = [
        ConnectionIR(src="p1_feed.o2", dst="t_main.o1"),
        ConnectionIR(src="t_main.o2", dst="qw_L.o1"),
        ConnectionIR(src="qw_L.o2", dst="h_L.o1"),
        ConnectionIR(src="h_L.o2", dst="bL_up.o1"),
        ConnectionIR(src="bL_up.o2", dst="v_L.o1"),
        ConnectionIR(src="v_L.o2", dst="bL_in.o1"),
        ConnectionIR(src="bL_in.o2", dst="s_L.o1"),
        ConnectionIR(src="t_main.o3", dst="qw_R.o1"),
        ConnectionIR(src="qw_R.o2", dst="h_R.o1"),
        ConnectionIR(src="h_R.o2", dst="bR_up.o1"),
        ConnectionIR(src="bR_up.o2", dst="v_R.o1"),
        ConnectionIR(src="v_R.o2", dst="bR_in.o1"),
        ConnectionIR(src="bR_in.o2", dst="s_R.o1"),
    ]

    for col, s_out in [("cL", "s_L.o2"), ("cR", "s_R.o2")]:
        comps.extend([
            ComponentInstanceIR(id=f"{col}_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": 0.4}),
            ComponentInstanceIR(id=f"{col}_qw_t", pcell="straight", params={"length_mm": l_qw, "width_mm": w70}),
            ComponentInstanceIR(id=f"{col}_vt", pcell="straight", params={"length_mm": 3.0, "width_mm": w50}),
            ComponentInstanceIR(id=f"{col}_bt", pcell="bend90", params={"width_mm": w50, "direction": "right", "miter_frac": 0.35}),
            ComponentInstanceIR(id=f"{col}_ft", pcell="straight", params={"length_mm": 2.4, "width_mm": w50}),
            ComponentInstanceIR(id=f"{col}_pt", pcell="patch", params={"length_mm": 12.8, "width_mm": 16.8, "inset_depth_mm": 3.6, "inset_gap_mm": 0.6, "feed_width_mm": w50}),
            ComponentInstanceIR(id=f"{col}_qw_b", pcell="straight", params={"length_mm": l_qw, "width_mm": w70}),
            ComponentInstanceIR(id=f"{col}_vb", pcell="straight", params={"length_mm": 3.0, "width_mm": w50}),
            ComponentInstanceIR(id=f"{col}_bb", pcell="bend90", params={"width_mm": w50, "direction": "left", "miter_frac": 0.35}),
            ComponentInstanceIR(id=f"{col}_fb", pcell="straight", params={"length_mm": 2.4, "width_mm": w50}),
            ComponentInstanceIR(id=f"{col}_pb", pcell="patch", params={"length_mm": 12.8, "width_mm": 16.8, "inset_depth_mm": 3.6, "inset_gap_mm": 0.6, "feed_width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src=s_out, dst=f"{col}_split.o1"),
            ConnectionIR(src=f"{col}_split.o2", dst=f"{col}_qw_t.o1"),
            ConnectionIR(src=f"{col}_qw_t.o2", dst=f"{col}_vt.o1"),
            ConnectionIR(src=f"{col}_vt.o2", dst=f"{col}_bt.o1"),
            ConnectionIR(src=f"{col}_bt.o2", dst=f"{col}_ft.o1"),
            ConnectionIR(src=f"{col}_ft.o2", dst=f"{col}_pt.o1"),
            ConnectionIR(src=f"{col}_split.o3", dst=f"{col}_qw_b.o1"),
            ConnectionIR(src=f"{col}_qw_b.o2", dst=f"{col}_vb.o1"),
            ConnectionIR(src=f"{col}_vb.o2", dst=f"{col}_bb.o1"),
            ConnectionIR(src=f"{col}_bb.o2", dst=f"{col}_fb.o1"),
            ConnectionIR(src=f"{col}_fb.o2", dst=f"{col}_pb.o1"),
        ])

    ir = PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=0.1,
        auto_fill_corners=True,
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[ExternalPortBindIR(name="P1", target="p1_feed.o1", port_type="lumped", extend_to_board_edge=True)],
    )
    return compile_planar_graph(ir)


def _build_siw_bpf_10g() -> tuple[Any, dict[str, Any]]:
    """Build X-band 10 GHz 2-cavity SIW inductive-post BPF with via fences + iris posts."""
    feed_l, tap_l, siw_l, siw_w = 4.0, 4.0, 24.0, 12.6
    ir = PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=0.1,
        auto_fill_corners=True,
        substrate=SubstrateSpecIR(**SUB_DICT),
        components=[
            ComponentInstanceIR(id="f1", pcell="straight", params={"length_mm": feed_l, "width_mm": 1.6}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
            ComponentInstanceIR(id="t1", pcell="taper", params={"length_mm": tap_l, "w1_mm": 1.6, "w2_mm": 3.6}),
            ComponentInstanceIR(id="siw", pcell="straight", params={"length_mm": siw_l, "width_mm": siw_w}),
            ComponentInstanceIR(id="t2", pcell="taper", params={"length_mm": tap_l, "w1_mm": 3.6, "w2_mm": 1.6}),
            ComponentInstanceIR(id="f2", pcell="straight", params={"length_mm": feed_l, "width_mm": 1.6}),
        ],
        connections=[
            ConnectionIR(src="f1.o2", dst="t1.o1"),
            ConnectionIR(src="t1.o2", dst="siw.o1"),
            ConnectionIR(src="siw.o2", dst="t2.o1"),
            ConnectionIR(src="t2.o2", dst="f2.o1"),
        ],
        ports=[
            ExternalPortBindIR(name="P1", target="f1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="f2.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )
    compiled = compile_planar_graph(ir)
    # Locate exact compiled SIW body start in board coordinates
    p1 = next(p for p in compiled.port_anchors if p.name == "P1")
    x_siw0 = round(float(p1.x) + feed_l + tap_l, 4)
    x_siw1 = round(x_siw0 + siw_l, 4)
    y_mid = round(float(p1.y), 4)

    via_fences = [
        {
            "name": "SIW_Wall_Bot",
            "role": "siw_wall",
            "points": [[x_siw0 + 0.8, y_mid - 5.6], [x_siw1 - 0.8, y_mid - 5.6]],
            "pitch_mm": 0.95,
            "drill_mm": 0.5,
            "solid": True,
            "siw_max_freq_ghz": 12.0,
            "er": 3.66,
        },
        {
            "name": "SIW_Wall_Top",
            "role": "siw_wall",
            "points": [[x_siw0 + 0.8, y_mid + 5.6], [x_siw1 - 0.8, y_mid + 5.6]],
            "pitch_mm": 0.95,
            "drill_mm": 0.5,
            "solid": True,
            "siw_max_freq_ghz": 12.0,
            "er": 3.66,
        },
    ]
    iris_vias = [
        {"name": "Iris_In_Bot", "x": round(x_siw0 + 2.0, 3), "y": round(y_mid - 2.8, 3), "drill_mm": 0.6, "solid": True},
        {"name": "Iris_In_Top", "x": round(x_siw0 + 2.0, 3), "y": round(y_mid + 2.8, 3), "drill_mm": 0.6, "solid": True},
        {"name": "Iris_Mid_Bot", "x": round(x_siw0 + 12.0, 3), "y": round(y_mid - 2.2, 3), "drill_mm": 0.6, "solid": True},
        {"name": "Iris_Mid_Top", "x": round(x_siw0 + 12.0, 3), "y": round(y_mid + 2.2, 3), "drill_mm": 0.6, "solid": True},
        {"name": "Iris_Out_Bot", "x": round(x_siw0 + 22.0, 3), "y": round(y_mid - 2.8, 3), "drill_mm": 0.6, "solid": True},
        {"name": "Iris_Out_Top", "x": round(x_siw0 + 22.0, 3), "y": round(y_mid + 2.8, 3), "drill_mm": 0.6, "solid": True},
    ]
    compiled.legacy_layout["via_fences"] = via_fences
    compiled.legacy_layout["vias"] = iris_vias
    vinfo = _validate_layout(compiled.legacy_layout)
    return compiled, vinfo


def _build_wr34_hplane_tee_ir() -> Solid3DIR:
    """Build Ka-band 25 GHz WR34 H-plane power divider with matching post, septum & CNC fillets."""
    a, b = 8.636, 4.318
    return Solid3DIR(
        name="complex_wr34_hplane_tee_step",
        material="vacuum",
        er=1.0,
        fillet_edges_mm=0.4,
        ops=[
            Solid3DOpIR(name="InputArm", op="union", shape="box", origin_mm=[0.0, -a / 2.0, 0.0], size_mm=[14.0 + a, a, b]),
            Solid3DOpIR(name="OutputArms", op="union", shape="box", origin_mm=[14.0, -(12.0 + a / 2.0), 0.0], size_mm=[a, 24.0 + a, b]),
            Solid3DOpIR(name="MatchPost", op="subtract", shape="cylinder", axis="Z", origin_mm=[15.8, 0.0, 0.0], radius_mm=0.75, height_mm=b),
            Solid3DOpIR(name="MatchSeptum", op="subtract", shape="box", origin_mm=[20.236, -0.7, 0.0], size_mm=[2.4, 1.4, b]),
        ],
        ports=[
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
            {"name": "P2", "axis": "Y", "coord_mm": 16.318, "center_mm": [18.318, 16.318, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
            {"name": "P3", "axis": "Y", "coord_mm": -16.318, "center_mm": [18.318, -16.318, b / 2.0], "a_mm": a, "b_mm": b, "e_field_axis": "Z", "modes": 2},
        ],
    )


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
    max_delta_s: float = 0.02,
    max_passes: int = 16,
    air_xy: float = 35.0,
    air_z: float = 35.0,
) -> dict[str, Any]:
    work_root = Path(rf"C:\hfss_v4_work\v010_cplx\{work_tag}")
    work_root.mkdir(parents=True, exist_ok=True)
    case_dir_existing = SHOWCASE_ROOT / case_id
    if case_dir_existing.exists():
        shutil.rmtree(case_dir_existing, ignore_errors=True)

    meta = {
        "case_id": case_id,
        "family_id": f"cplx_{case_id}",
        "topology": f"cplx_{case_id}",
        "n_ports": n_ports,
        "center_ghz": center_ghz,
        "start_ghz": start_ghz,
        "stop_ghz": stop_ghz,
        "points": points,
        "airbox_margin_xy_mm": air_xy,
        "airbox_margin_z_mm": air_z,
    }
    case_dir = build_and_solve_parametric_v4(
        layout_fn=None,
        params={},
        var_meta={},
        meta=meta,
        substrate=SUB_SPEC,
        grid_mm=None,
        max_delta_s=max_delta_s,
        max_passes=max_passes,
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
    i0 = int(np.argmin(np.abs(freqs - center_ghz)))

    metrics: dict[str, Any] = {
        "f_eval_ghz": round(float(freqs[i0]), 4),
        "s11_at_eval_db": _db(S[i0, 0, 0]),
        "s11_min_db": round(float(np.min(20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12)))), 3),
        "s11_min_ghz": round(float(freqs[int(np.argmin(np.abs(S[:, 0, 0])))]), 4),
    }
    if n_ports >= 2:
        metrics["s21_at_eval_db"] = _db(S[i0, 1, 0])
        metrics["s21_max_db"] = round(float(np.max(20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12)))), 3)
        metrics["s21_min_db"] = round(float(np.min(20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12)))), 3)
    if n_ports >= 3:
        metrics["s31_at_eval_db"] = _db(S[i0, 2, 0])
        metrics["s32_at_eval_db"] = _db(S[i0, 2, 1])
    if n_ports >= 4:
        metrics["s41_at_eval_db"] = _db(S[i0, 3, 0])
    if n_ports == 5:
        outs = [_db(S[i0, p, 0]) for p in range(1, 5)]
        metrics["s51_at_eval_db"] = outs[3]
        metrics["out_spread_db"] = round(max(outs) - min(outs), 3)
        metrics["s54_at_eval_db"] = _db(S[i0, 4, 3])
        metrics["s42_at_eval_db"] = _db(S[i0, 3, 1])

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


def run_dry_run() -> dict[str, Any]:
    """Compile all 4 complex models locally, validate DRC, PyEDB export, and OCCT STEP B-Rep."""
    dry_dir = SHOWCASE_ROOT / "_dry_run"
    if dry_dir.exists():
        shutil.rmtree(dry_dir, ignore_errors=True)
    dry_dir.mkdir(parents=True, exist_ok=True)

    c_14 = _build_1to4_wilkinson_3p5g()
    assert c_14.drc_summary["passed"] is True, c_14.drc_summary
    edb_14 = export_compiled_to_edb(c_14, dry_dir / "complex_1to4_wilkinson_3p5g.aedb", edb_version="2026.1")

    c_arr = _build_2x2_patch_array_5p8g()
    assert c_arr.drc_summary["passed"] is True, c_arr.drc_summary

    c_siw, vinfo_siw = _build_siw_bpf_10g()
    assert c_siw.drc_summary["passed"] is True, c_siw.drc_summary
    edb_siw = export_compiled_to_edb(c_siw, dry_dir / "complex_siw_bpf_10g.aedb", edb_version="2026.1")

    wr34_ir = _build_wr34_hplane_tee_ir()
    c_tee = compile_solid_3d(wr34_ir, dry_dir / "complex_wr34_hplane_tee_step.step")
    assert c_tee.brep_audit["is_valid"] and c_tee.brep_audit["is_manifold"], c_tee.brep_audit

    out = {
        "complex_1to4_wilkinson_3p5g": {
            "board_mm": c_14.board_mm,
            "area_mm2": c_14.layer_areas_mm2,
            "ports": len(c_14.port_anchors),
            "resistors": len(c_14.resistors),
            "drc_passed": c_14.drc_summary["passed"],
            "drc_defects": c_14.drc_summary["defects"],
            "edb_ports": edb_14["ports_created"],
        },
        "complex_2x2_patch_array_5p8g": {
            "board_mm": c_arr.board_mm,
            "area_mm2": c_arr.layer_areas_mm2,
            "ports": len(c_arr.port_anchors),
            "drc_passed": c_arr.drc_summary["passed"],
            "drc_defects": c_arr.drc_summary["defects"],
        },
        "complex_siw_bpf_10g": {
            "board_mm": c_siw.board_mm,
            "area_mm2": c_siw.layer_areas_mm2,
            "vias_total": len(vinfo_siw["vias"]),
            "fence_audits": vinfo_siw["fence_audits"],
            "drc_passed": c_siw.drc_summary["passed"],
            "edb_vias": edb_siw["vias_created"],
            "edb_ports": edb_siw["ports_created"],
        },
        "complex_wr34_hplane_tee_step": {
            "volume_mm3": c_tee.brep_audit["volume_mm3"],
            "solids": c_tee.brep_audit["solids_count"],
            "faces": c_tee.brep_audit["faces_count"],
            "grounded_ports": [p["name"] for p in c_tee.brep_audit["grounded_ports"]],
        },
    }
    print("DRY_RUN_OK:", json.dumps(out, indent=2))
    return out


def run_self_complex() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. complex_1to4_wilkinson_3p5g (reuse if already solved & audited)
    d_14 = SHOWCASE_ROOT / "complex_1to4_wilkinson_3p5g"
    if (d_14 / "native.s5p").is_file() and (d_14 / "audit3d" / "audit_3d.json").is_file():
        ts_14 = parse_touchstone(d_14 / "native.s5p", n_ports=5)
        f14 = np.array(ts_14["freqs_ghz"], dtype=float)
        S14 = np.array(ts_14["S"], dtype=complex)
        i14 = int(np.argmin(np.abs(f14 - 3.5)))
        a3_14 = json.loads((d_14 / "audit3d" / "audit_3d.json").read_text(encoding="utf-8"))
        outs = [_db(S14[i14, p, 0]) for p in range(1, 5)]
        res_14 = {
            "case_id": "complex_1to4_wilkinson_3p5g",
            "solved": True,
            "aedt": str(d_14 / "complex_1to4_wilkinson_3p5g.aedt"),
            "aedt_sha256": _sha256(d_14 / "complex_1to4_wilkinson_3p5g.aedt"),
            "touchstone": str(d_14 / "native.s5p"),
            "touchstone_sha256": _sha256(d_14 / "native.s5p"),
            "audit3d_checks_passed": a3_14.get("checks_passed"),
            "multiview_grid_png": str(d_14 / "audit3d" / "multiview_grid.png"),
            "roi_zoom_png": str(d_14 / "audit3d" / "roi_zoom_sheet.png"),
            "aedb_export": {"edb_path": str(SHOWCASE_ROOT / "complex_1to4_wilkinson_3p5g.aedb")},
            "metrics": {
                "f_eval_ghz": round(float(f14[i14]), 4),
                "s11_at_eval_db": _db(S14[i14, 0, 0]),
                "s11_min_db": round(float(np.min(20.0 * np.log10(np.maximum(np.abs(S14[:, 0, 0]), 1e-12)))), 3),
                "s11_min_ghz": round(float(f14[int(np.argmin(np.abs(S14[:, 0, 0])))]), 4),
                "s21_at_eval_db": outs[0],
                "s31_at_eval_db": outs[1],
                "s41_at_eval_db": outs[2],
                "s51_at_eval_db": outs[3],
                "out_spread_db": round(max(outs) - min(outs), 3),
                "s32_at_eval_db": _db(S14[i14, 2, 1]),
                "s54_at_eval_db": _db(S14[i14, 4, 3]),
                "s42_at_eval_db": _db(S14[i14, 3, 1]),
            },
        }
    else:
        c_14 = _build_1to4_wilkinson_3p5g()
        assert c_14.drc_summary["passed"] is True, c_14.drc_summary
        edb_14 = export_compiled_to_edb(c_14, SHOWCASE_ROOT / "complex_1to4_wilkinson_3p5g.aedb", edb_version="2026.1")
        res_14 = _solve_planar_layout_in_hfss(
            "complex_1to4_wilkinson_3p5g",
            c_14.legacy_layout,
            n_ports=5,
            center_ghz=3.5,
            start_ghz=2.5,
            stop_ghz=4.5,
            points=41,
            work_tag="c_1to4",
        )
        res_14["aedb_export"] = edb_14
    out["complex_1to4_wilkinson_3p5g"] = res_14
    print("SELF complex_1to4 DONE:", res_14["metrics"])

    # 2. complex_2x2_patch_array_5p8g
    c_arr = _build_2x2_patch_array_5p8g()
    assert c_arr.drc_summary["passed"] is True, c_arr.drc_summary
    res_arr = _solve_planar_layout_in_hfss(
        "complex_2x2_patch_array_5p8g",
        c_arr.legacy_layout,
        n_ports=1,
        center_ghz=5.8,
        start_ghz=5.0,
        stop_ghz=6.6,
        points=41,
        work_tag="c_arr2x2",
        max_delta_s=0.025,
        max_passes=22,
        air_xy=20.0,
        air_z=25.0,
    )
    out["complex_2x2_patch_array_5p8g"] = res_arr
    print("SELF complex_2x2 DONE:", res_arr["metrics"])

    # 3. complex_siw_bpf_10g
    c_siw, vinfo_siw = _build_siw_bpf_10g()
    assert c_siw.drc_summary["passed"] is True, c_siw.drc_summary
    edb_siw = export_compiled_to_edb(c_siw, SHOWCASE_ROOT / "complex_siw_bpf_10g.aedb", edb_version="2026.1")
    res_siw = _solve_planar_layout_in_hfss(
        "complex_siw_bpf_10g",
        c_siw.legacy_layout,
        n_ports=2,
        center_ghz=10.0,
        start_ghz=7.0,
        stop_ghz=13.0,
        points=61,
        work_tag="c_siw",
    )
    res_siw["fence_audits"] = vinfo_siw["fence_audits"]
    res_siw["aedb_export"] = edb_siw
    out["complex_siw_bpf_10g"] = res_siw
    print("SELF complex_siw DONE:", res_siw["metrics"])

    # 4. complex_wr34_hplane_tee_step
    tee_dir = SHOWCASE_ROOT / "complex_wr34_hplane_tee_step"
    if tee_dir.exists():
        shutil.rmtree(tee_dir, ignore_errors=True)
    tee_dir.mkdir(parents=True, exist_ok=True)
    c_tee = compile_solid_3d(_build_wr34_hplane_tee_ir(), tee_dir / "complex_wr34_hplane_tee_step.step")
    tee_solve = import_step_and_solve_hfss(
        c_tee,
        tee_dir,
        freq_ghz=25.0,
        sweep_ghz=(22.0, 28.0, 61),
        aedt_version="2026.1",
        max_delta_s=0.015,
        max_passes=14,
        mesh_max_length_mm=0.85,
        audit_3d=True,
    )
    ts_t = parse_touchstone(tee_solve["touchstone"], n_ports=6)
    f_t = np.array(ts_t["freqs_ghz"], dtype=float)
    S_t = np.array(ts_t["S"], dtype=complex)
    i_t = int(np.argmin(np.abs(f_t - 25.0)))
    # Touchstone 2-mode ports: P1(0,1), P2(2,3), P3(4,5) -> TE10 indices 0, 2, 4
    s21_te10 = _db(S_t[i_t, 2, 0])
    s31_te10 = _db(S_t[i_t, 4, 0])
    out["complex_wr34_hplane_tee_step"] = {
        "case_id": "complex_wr34_hplane_tee_step",
        "solved": True,
        "brep_audit": c_tee.brep_audit,
        "solve": tee_solve,
        "metrics_te10_25ghz": {
            "f_ghz": round(float(f_t[i_t]), 4),
            "s11_db": _db(S_t[i_t, 0, 0]),
            "s21_te10_db": s21_te10,
            "s31_te10_db": s31_te10,
            "split_imbalance_db": round(abs(s21_te10 - s31_te10), 4),
            "s32_te10_db": _db(S_t[i_t, 4, 2]),
        },
        "multiview_grid_png": tee_solve.get("multiview_grid_png"),
    }
    print("SELF wr34_tee DONE:", out["complex_wr34_hplane_tee_step"]["metrics_te10_25ghz"])
    return out


def run_dsf_complex() -> dict[str, Any]:
    tasks = [
        {
            "case_id": "dsf_branchline_3p5g",
            "n_ports": 4,
            "center_ghz": 3.5,
            "start_ghz": 2.5,
            "stop_ghz": 4.5,
            "points": 41,
            "work_tag": "d_bl35",
            "task_prompt": (
                "Design a 3.5 GHz 4-port 90-degree microstrip branchline hybrid coupler on RO4350B "
                "(er=3.66, tand=0.0037, h_mm=0.762, t_mm=0.035), 0.1 mm grid.\n"
                "Rules & Workflow:\n"
                "1. DO NOT invoke pwsh/shell (Windows sandbox blocks pwsh). Use ONLY `rf_design_assist` (and `read_image` if available).\n"
                "2. Call `rf_design_assist(action='compile_topology', payload={'describe_schema': true})` FIRST if you need parameter/PCell names.\n"
                "3. Call `rf_design_assist(action='microstrip')` for 50 ohm and 35.355 ohm at 3.5 GHz to get widths and quarter-wave lengths.\n"
                "4. Call `rf_design_assist(action='compile_topology')` with `template='branchline'` (`w_series_mm`, `w_shunt_mm`, `l_series_mm`, `l_shunt_mm`, `feed_w_mm`, `feed_l_mm`, `substrate`, `render_3d: true`, `output_dir: '<OUT_DIR>'`).\n"
                "5. Verify `passed == true`; inspect `visual_self_check` images ONLY if `read_image` exists.\n"
                '6. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}'
            ),
        },
        {
            "case_id": "dsf_stub_filter_3p5g_v2",
            "n_ports": 2,
            "center_ghz": 3.5,
            "start_ghz": 2.0,
            "stop_ghz": 5.0,
            "points": 41,
            "work_tag": "d_flt2",
            "task_prompt": (
                "Design a 3.5 GHz 2-port dual-stub bandstop microstrip filter on RO4350B "
                "(er=3.66, tand=0.0037, h_mm=0.762, t_mm=0.035), 0.1 mm grid.\n"
                "Rules & Workflow:\n"
                "1. DO NOT invoke pwsh/shell or grep files. Use ONLY `rf_design_assist` (and `read_image` if available).\n"
                "2. Call `rf_design_assist(action='compile_topology', payload={'describe_schema': true})` FIRST to see exact `PlanarGraphIR` and PCell signatures (`straight`, `tee`, `bend90`, `open_stub`).\n"
                "3. Call `rf_design_assist(action='microstrip')` for 50 ohm at 3.5 GHz.\n"
                "4. Call `rf_design_assist(action='compile_topology')` with `PlanarGraphIR` (`components`, `connections`, `ports`, `substrate`, `render_3d: true`, `output_dir: '<OUT_DIR>'`), building 50-ohm feeds + two shunt `tee` (`style='shunt'`, opposite directions or separated by >=12 mm) + mitered `bend90` + ~6.4 mm `open_stub`s.\n"
                "5. Ensure `passed == true` (fix and re-compile if any DRC defect occurs).\n"
                '6. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}'
            ),
        },
    ]

    meta = {"showcase": "v0.10.0_complex_dsf"}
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
            write_scope="cplx_dsf",
            solve_budget=0,
            timeout_s=300,
            idle_timeout_s=180,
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
            "summary_from_dsf": (parsed or {}).get("summary") if isinstance(parsed, dict) else res.get("final_text", "")[:350],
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["all", "self", "dsf"], default="all")
    args = ap.parse_args()

    SHOWCASE_ROOT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        run_dry_run()
        return 0

    summary: dict[str, Any] = {}
    if args.only in ("all", "self"):
        summary["self_models"] = run_self_complex()
    if args.only in ("all", "dsf"):
        summary["dsf_models"] = run_dsf_complex()

    out_file = SHOWCASE_ROOT / "complex_showcase_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("COMPLEX SHOWCASE WRITTEN:", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
