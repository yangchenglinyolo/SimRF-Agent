"""Unit tests for rf_agent/modeling/ (Phase 1 PCells & 2D IR, Phase 2 PyEDB backend, Phase 3 OCCT/STEP 3D)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from rf_agent import capabilities
from rf_agent.devices_v4.unified_planar_builder import _auto_fill_orthogonal_corners, _extract_polygons
from rf_agent.devices_v4.waveguide_3d_builder import build_wr34_fdc_filter_spec, validate_waveguide_3d_spec
from rf_agent.modeling import (
    PCELL_REGISTRY,
    PlanarGraphIR,
    Solid3DIR,
    Solid3DOpIR,
    build_branchline_graph,
    build_pcell,
    build_wilkinson_graph,
    compile_legacy_planar_layout,
    compile_planar_graph,
    compile_solid_3d,
    export_compiled_to_edb,
    waveguide_spec_to_solid3d_ir,
)


def test_pcell_registry_and_miter_bend():
    expected = {"bend90", "coupled_line", "cross", "open_stub", "pad", "patch", "straight", "taper", "tee"}
    assert expected <= set(PCELL_REGISTRY)

    # Filled bend90 vs 45-deg mitered bend90
    p_fill, ports_fill = build_pcell("bend90", {"width_mm": 2.0, "direction": "left", "miter_frac": 0.0})
    p_mit, ports_mit = build_pcell("bend90", {"width_mm": 2.0, "direction": "left", "miter_frac": 0.35})
    area_fill = unary_union(p_fill).area
    area_mit = unary_union(p_mit).area
    assert area_fill == pytest.approx(4.0, abs=1e-4)
    assert area_mit == pytest.approx(3.51, abs=0.02)
    assert ports_fill["o1"].angle_deg == 180.0 and ports_fill["o2"].angle_deg == 90.0

    # Taper, coupled line & inset-fed patch
    p_tap, tp_ports = build_pcell("taper", {"length_mm": 4.0, "w1_mm": 2.6, "w2_mm": 1.6})
    assert unary_union(p_tap).area == pytest.approx(4.0 * 2.1, abs=1e-4)
    assert tp_ports["o1"].width_mm == 2.6 and tp_ports["o2"].width_mm == 1.6

    p_cl, cl_ports = build_pcell("coupled_line", {"length_mm": 10.0, "width_mm": 1.0, "gap_mm": 0.4})
    assert len(p_cl) == 2 and set(cl_ports) == {"o1", "o2", "o3", "o4"}

    p_pat, pat_ports = build_pcell("patch", {"length_mm": 20.0, "width_mm": 26.0, "inset_depth_mm": 5.0, "inset_gap_mm": 0.8, "feed_width_mm": 1.6})
    assert unary_union(p_pat).area < 20.0 * 26.0
    assert pat_ports["o1"].width_mm == 1.6


def test_port_snapping_branchline_and_wilkinson_compile_zero_defects():
    bl = build_branchline_graph(
        w_series_mm=2.6,
        w_shunt_mm=1.6,
        l_series_mm=12.6,
        l_shunt_mm=12.2,
        feed_w_mm=1.6,
        feed_l_mm=6.0,
    )
    c_bl = compile_planar_graph(bl)
    assert c_bl.kind == "planar_graph"
    assert c_bl.drc_summary["passed"] is True
    assert c_bl.drc_summary["defects"] == []
    assert c_bl.drc_summary["metrics"]["copper_area_mm2"] == pytest.approx(c_bl.layer_areas_mm2["SignalCopper"], rel=1e-4)
    assert len(c_bl.legacy_layout["polygons"]) >= 2  # Ring cleanly split so center cutout stays hollow!
    assert len(c_bl.port_anchors) == 4
    # All external ports must sit cleanly on board perimeter
    bx0, by0, bx1, by1 = c_bl.board_mm
    for p in c_bl.port_anchors:
        assert math.isclose(p.x, bx0, abs_tol=1e-4) or math.isclose(p.x, bx1, abs_tol=1e-4)

    wk = build_wilkinson_graph(
        w50_mm=1.6,
        w_arm_mm=0.9,
        l_arm_mm=12.6,
        gap_mm=2.0,
        feed_l_mm=6.0,
        r_ohm=100.0,
    )
    c_wk = compile_planar_graph(wk)
    assert c_wk.drc_summary["passed"] is True
    assert c_wk.drc_summary["defects"] == []
    assert len(c_wk.port_anchors) == 3
    assert len(c_wk.resistors) == 1
    assert c_wk.resistors[0]["resistance_ohm"] == pytest.approx(100.0)


def test_single_source_of_truth_parity_and_design_assist_compile_topology(tmp_path):
    legacy = {
        "board_mm": [0.0, 0.0, 20.0, 14.0],
        "traces": [
            {"name": "h", "width_mm": 2.4, "points": [[0.0, 5.0], [10.0, 5.0]]},
            {"name": "v", "width_mm": 1.6, "points": [[10.0, 5.0], [10.0, 14.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 5.0, "width": 2.4},
            {"name": "P2", "axis": "Y", "x": 10.0, "y": 14.0, "width": 1.6},
        ],
    }
    polys = _extract_polygons(legacy, board=legacy["board_mm"])
    comp = compile_legacy_planar_layout(legacy)
    area_extract = unary_union([Polygon(p) for p in polys]).area
    assert comp.layer_areas_mm2["SignalCopper"] == pytest.approx(area_extract, rel=1e-6)
    assert _auto_fill_orthogonal_corners(legacy["traces"], board=legacy["board_mm"])

    # Test rf_design_assist action='compile_topology' and action='preflight' with PlanarGraphIR
    resp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "branchline",
                "w_series_mm": 2.6,
                "w_shunt_mm": 1.6,
                "l_series_mm": 12.6,
                "l_shunt_mm": 12.2,
                "render_3d": True,
                "output_dir": str(tmp_path / "bl_compile"),
            },
        },
    )
    assert resp["status"] == "COMPILED"
    assert resp["passed"] is True
    assert resp["port_count"] == 4
    assert resp["visual_self_check"]["overall_visual_passed"] is True
    assert Path(resp["visual_self_check"]["contact_sheet_png"]).is_file()

    # Test compile_topology self-discovery schema & actionable validation error hints
    schema_resp = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"describe_schema": True}},
    )
    assert schema_resp["status"] == "SCHEMA"
    assert {"wilkinson", "branchline"} <= set(schema_resp["schema"]["templates"])
    assert {"straight", "bend90", "tee", "open_stub", "patch"} <= set(schema_resp["schema"]["pcells"])

    with pytest.raises(ValueError, match="w_arm_mm") as exc_info:
        capabilities.invoke(
            "rf_design_assist",
            {"action": "compile_topology", "payload": {"template": "wilkinson", "w50_mm": 1.6}},
        )
    assert "PlanarGraphIR" in str(exc_info.value)


@pytest.mark.skipif(importlib.util.find_spec("pyedb") is None, reason="pyedb optional (Ansys EDB only)")
def test_phase2_pyedb_headless_stripline_export(tmp_path):
    from tests.test_p2_multilayer_siw_builder import _stripline_layout

    lay = _stripline_layout()
    compiled = compile_legacy_planar_layout(lay)
    edb_out = tmp_path / "stripline_test.aedb"
    res = export_compiled_to_edb(compiled, edb_out, edb_version="2026.1")
    assert Path(res["edb_path"]).is_dir()
    assert res["layers"] == ["Ground", "SignalCopper", "Ground_Top"]
    assert res["vias_created"] > 35
    assert res["ports_created"] == ["P1", "P2"]
    assert res["polygons_created"] >= 3


@pytest.mark.skipif(importlib.util.find_spec("build123d") is None, reason="build123d optional")
def test_phase3_build123d_wr34_filleted_and_horn_loft_step(tmp_path):
    # 1a. WR34 box-iris cavity + cylinder screw with CNC-milled 0.2 mm iris corner fillets
    iris_wg_spec = {
        "name": "WaveguideAir",
        "material": "vacuum",
        "er": 1.0,
        "cavities": [
            {"name": "Main", "shape": "box", "origin_mm": [0.0, -4.318, 0.0], "size_mm": [38.0, 8.636, 4.318]},
        ],
        "obstacles": [
            {"name": "Iris_1", "kind": "iris", "shape": "box", "origin_mm": [10.0, -4.318, 0.0], "size_mm": [1.0, 2.2, 4.318]},
            {"name": "Screw_1", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [15.0, 2.6, 0.0], "radius_mm": 0.6, "height_mm": 2.1},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [0.0, 0.0, 2.159], "modes": 3},
            {"name": "P2", "axis": "X", "coord_mm": 38.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [38.0, 0.0, 2.159], "modes": 3},
        ],
    }
    c_iris = compile_solid_3d(waveguide_spec_to_solid3d_ir(iris_wg_spec, fillet_edges_mm=0.2), tmp_path / "wr34_iris_fillet.step")
    assert c_iris.brep_audit["is_valid"] is True and c_iris.brep_audit["is_manifold"] is True
    assert c_iris.brep_audit["solids_count"] == 1
    assert c_iris.brep_audit["faces_count"] > 10

    # 1b. WR34 TMTT 2025 5-pole 4-TZ cavity + 6 cylinder posts/screws (safely skips cylinder seam edges)
    from rf_agent.devices_v4.batch4_tools_papers import YANG_WR34_PAPER_CAND

    wg_spec = build_wr34_fdc_filter_spec(YANG_WR34_PAPER_CAND, modes=2)
    info = validate_waveguide_3d_spec(wg_spec)
    s3d = waveguide_spec_to_solid3d_ir(wg_spec, fillet_edges_mm=0.2)
    step_wg = tmp_path / "wr34_fillet.step"
    c_wg = compile_solid_3d(s3d, step_wg)
    assert c_wg.brep_audit["is_valid"] is True
    assert c_wg.brep_audit["is_manifold"] is True
    assert c_wg.brep_audit["solids_count"] == 1
    assert step_wg.is_file() and step_wg.stat().st_size > 1000
    assert abs(c_wg.brep_audit["volume_mm3"] - info["expected_air_vol_mm3"]) / info["expected_air_vol_mm3"] < 0.005
    assert len(c_wg.brep_audit["grounded_ports"]) == 2
    assert c_wg.brep_audit["grounded_ports"][0]["occt_face_area_mm2"] == pytest.approx(8.636 * 4.318, rel=1e-4)

    # 2. Lofted pyramidal waveguide horn / transition
    horn_ir = Solid3DIR(
        name="WR34_Horn",
        material="vacuum",
        ops=[
            Solid3DOpIR(
                name="Flare",
                op="union",
                shape="loft_rect",
                origin_mm=[0.0, 0.0, 0.0],
                axis="Z",
                profile_start_mm=[8.636, 4.318],
                profile_end_mm=[24.0, 18.0],
                length_mm=30.0,
            )
        ],
        ports=[
            {"name": "P1", "axis": "Z", "coord_mm": 0.0, "center_mm": [0.0, 0.0, 0.0], "a_mm": 8.636, "b_mm": 4.318, "modes": 1},
            {"name": "P2", "axis": "Z", "coord_mm": 30.0, "center_mm": [0.0, 0.0, 30.0], "a_mm": 24.0, "b_mm": 18.0, "modes": 1},
        ],
    )
    step_horn = tmp_path / "horn_loft.step"
    c_horn = compile_solid_3d(horn_ir, step_horn)
    assert c_horn.brep_audit["is_valid"] is True and c_horn.brep_audit["is_manifold"] is True
    assert step_horn.is_file() and step_horn.stat().st_size > 1000
    assert c_horn.brep_audit["grounded_ports"][0]["occt_face_area_mm2"] == pytest.approx(8.636 * 4.318, rel=1e-4)
    assert c_horn.brep_audit["grounded_ports"][1]["occt_face_area_mm2"] == pytest.approx(24.0 * 18.0, rel=1e-4)


def test_non_adjacent_pcell_accidental_short_detected():
    """Catch accidental bridging between non-connected PCells (e.g. open_stub touching a return feed)."""
    shorted_payload = {
        "board_margin_mm": 6.0,
        "grid_mm": 0.1,
        "components": [
            {"id": "f1", "pcell": "straight", "params": {"length_mm": 5.0, "width_mm": 1.6}, "anchor": {"x": 0.0, "y": 0.0, "angle_deg": 0.0}},
            {"id": "t1", "pcell": "tee", "params": {"w_in_mm": 1.6, "w_left_mm": 1.6, "w_right_mm": 1.6, "style": "shunt", "direction": "left", "stem_mm": 0.0}},
            {"id": "stub1", "pcell": "open_stub", "params": {"length_mm": 6.0, "width_mm": 1.6}},
            {"id": "mid", "pcell": "straight", "params": {"length_mm": 6.0, "width_mm": 1.6}},
            {"id": "b1", "pcell": "bend90", "params": {"width_mm": 1.6, "direction": "left"}},
            {"id": "riser", "pcell": "straight", "params": {"length_mm": 3.4, "width_mm": 1.6}},
            {"id": "b2", "pcell": "bend90", "params": {"width_mm": 1.6, "direction": "left"}},
            {"id": "ret", "pcell": "straight", "params": {"length_mm": 8.0, "width_mm": 1.6}},
        ],
        "connections": [
            {"src": "f1.o2", "dst": "t1.o1"},
            {"src": "t1.o2", "dst": "stub1.o1"},
            {"src": "t1.o3", "dst": "mid.o1"},
            {"src": "mid.o2", "dst": "b1.o1"},
            {"src": "b1.o2", "dst": "riser.o1"},
            {"src": "riser.o2", "dst": "b2.o1"},
            {"src": "b2.o2", "dst": "ret.o1"},
        ],
        "ports": [
            {"name": "P1", "target": "f1.o1", "port_type": "lumped", "extend_to_board_edge": True},
            {"name": "P2", "target": "ret.o2", "port_type": "lumped", "extend_to_board_edge": True},
        ],
    }
    compiled = compile_planar_graph(shorted_payload)
    assert compiled.drc_summary["passed"] is False
    assert any(d.startswith("unintended_pcell_short:") for d in compiled.drc_summary["defects"])
    assert any("stub1" in d and "ret" in d for d in compiled.drc_summary["defects"])

    resp = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": shorted_payload})
    assert resp["status"] == "COMPILED"
    assert resp["passed"] is False
    assert any(d.startswith("unintended_pcell_short:") for d in resp["drc"]["defects"])


def test_smd_footprint_and_port_launch_dfm_guard():
    """Catch unmanufacturable 5.0x0.6 mm Wilkinson resistors & mismatched 71-ohm output ports, while passing 0402..1206 PCells."""
    from rf_agent.visual_self_check import audit_planar_polygon_defects

    # Exact Arm A B2_wilkinson_2p45g__A__dsf_r1 raw layout that fooled v0.10.1
    fake_wilk = {
        "board_mm": [0.0, 0.0, 30.0, 20.0],
        "grid_mm": 0.1,
        "auto_fill_corners": True,
        "substrate": {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035},
        "traces": [
            {"name": "t1_in_50ohm", "width_mm": 1.7, "points": [[0.0, 10.0], [14.0, 10.0]]},
            {"name": "t2_arm_upper_70p7ohm", "width_mm": 0.9, "points": [[14.0, 10.0], [14.0, 12.5], [30.0, 12.5]]},
            {"name": "t3_arm_lower_70p7ohm", "width_mm": 0.9, "points": [[14.0, 10.0], [14.0, 7.5], [30.0, 7.5]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.7, "impedance": 50.0, "type": "lumped"},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 12.5, "width": 0.9, "impedance": 50.0, "type": "lumped"},
            {"name": "P3", "axis": "X", "x": 30.0, "y": 7.5, "width": 0.9, "impedance": 50.0, "type": "lumped"},
        ],
        "resistors": [
            {"name": "R1", "axis": "Y", "x0": 28.7, "y0": 7.5, "x1": 29.3, "y1": 12.5, "resistance_ohm": 100.0},
        ],
    }
    pf_bad = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": fake_wilk})
    assert pf_bad["passed"] is False
    bad_codes = {h["code"] for h in pf_bad["fix_hints"]}
    assert "LUMPED_UNREALISTIC_FOOTPRINT" in bad_codes
    assert "PORT_IMPEDANCE_WIDTH_MISMATCH" in bad_codes

    vis_bad = audit_planar_polygon_defects(fake_wilk)
    assert vis_bad["passed"] is False
    assert any(d == "resistor_unrealistic_size:R1" for d in vis_bad["defects"])

    sub = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
    for pkg in ("0402", "0603", "0805", "1206"):
        resp = capabilities.invoke(
            "rf_design_assist",
            {
                "action": "compile_topology",
                "payload": {
                    "template": "wilkinson",
                    "w50_mm": 1.6,
                    "w_arm_mm": 0.9,
                    "l_arm_mm": 18.5,
                    "smd_package": pkg,
                    "substrate": sub,
                },
            },
        )
        assert resp["status"] == "COMPILED"
        assert resp["passed"] is True, f"Package {pkg} failed: {resp}"
        assert resp["drc"]["passed"] is True
        pf_ok = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": resp["legacy_layout"]})
        assert pf_ok["passed"] is True, f"Preflight failed for {pkg}: {pf_ok}"


def test_compile_topology_25d_siw_and_3d_solid_step(tmp_path):
    """Verify siw_bpf, wr34_hplane_tee, waveguide_iris_filter, and raw Solid3DIR via rf_design_assist(compile_topology)."""
    from pathlib import Path as _P

    schema_resp = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": {"describe_schema": True}})
    sch = schema_resp["schema"]
    assert {"siw_bpf", "wr34_hplane_tee", "waveguide_iris_filter"} <= set(sch["templates"])
    assert "solid_3d_ir" in sch

    sub = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
    siw_ok = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.7,
                "L_mid_mm": 10.4,
                "y_io_mm": 3.1,
                "y_mid_mm": 2.1,
                "w_taper_end_mm": 3.8,
                "n_cavities": 3,
                "substrate": sub,
                "output_dir": str(tmp_path / "siw_ok"),
            },
        },
    )
    assert siw_ok["status"] == "COMPILED"
    assert siw_ok["passed"] is True
    assert siw_ok["vias_total"] >= 50
    assert all(a["siw_leakage_ok"] is True for a in siw_ok["via_fence_audits"])

    siw_bad = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.7,
                "y_io_mm": 3.1,
                "y_mid_mm": 2.1,
                "w_taper_end_mm": 3.8,
                "wall_pitch_mm": 1.8,
                "wall_drill_mm": 0.5,
                "substrate": sub,
                "output_dir": str(tmp_path / "siw_bad"),
            },
        },
    )
    assert siw_bad["passed"] is False
    assert any(d.startswith("siw_leakage_violation:") for d in siw_bad["drc"]["defects"])

    tee_ok = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wr34_hplane_tee",
                "d_sep_mm": 4.2,
                "x_iris_mm": 8.0,
                "p_iris_mm": 1.2,
                "fillet_mm": 0.35,
                "output_dir": str(tmp_path / "tee_ok"),
            },
        },
    )
    assert tee_ok["status"] == "COMPILED" and tee_ok["kind"] == "solid_3d" and tee_ok["passed"] is True
    assert _P(tee_ok["step_path"]).is_file() and _P(tee_ok["compiled_layout_path"]).is_file()
    assert tee_ok["brep_audit"]["is_manifold"] is True and tee_ok["port_count"] == 3

    iris_ok = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "waveguide_iris_filter",
                "cav_lengths_mm": [8.1, 8.3],
                "iris_widths_mm": [4.6, 2.8, 4.6],
                "output_dir": str(tmp_path / "iris_ok"),
            },
        },
    )
    assert iris_ok["status"] == "COMPILED" and iris_ok["kind"] == "solid_3d" and iris_ok["passed"] is True
    assert _P(iris_ok["step_path"]).is_file() and iris_ok["port_count"] == 2

    raw_3d = {
        "name": "raw_wg_box",
        "ops": [{"name": "Main", "op": "union", "shape": "box", "origin_mm": [0.0, -4.318, 0.0], "size_mm": [20.0, 8.636, 4.318]}],
        "ports": [
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, 2.159], "a_mm": 8.636, "b_mm": 4.318, "modes": 1},
            {"name": "P2", "axis": "X", "coord_mm": 20.0, "center_mm": [20.0, 0.0, 2.159], "a_mm": 8.636, "b_mm": 4.318, "modes": 1},
        ],
        "output_dir": str(tmp_path / "raw_ok"),
    }
    raw_ok = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": raw_3d})
    assert raw_ok["passed"] is True and raw_ok["brep_audit"]["is_manifold"] is True

    bad_3d = {
        **raw_3d,
        "ports": [{"name": "P1", "axis": "X", "coord_mm": 99.0, "center_mm": [99.0, 0.0, 2.159], "a_mm": 8.636, "b_mm": 4.318}],
        "output_dir": str(tmp_path / "raw_bad"),
    }
    raw_bad = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": bad_3d})
    assert raw_bad["status"] == "FAILED" and raw_bad["passed"] is False and "P1" in raw_bad["error"]


def test_phase_b_sma_spec_and_four_new_pcell_templates(tmp_path):
    """Verify v0.11.1 SMA geometry math, 4 new planar PCell templates, and via/SIW DFM guards."""
    import json
    from pathlib import Path as _P
    from rf_agent.modeling.sma_launch import SMA_EDGE_LAUNCH_SPEC, coax_z0_ohm, sma_airbox_expansion

    z_coax = coax_z0_ohm()
    assert 49.0 <= z_coax <= 51.0
    exp_pad = sma_airbox_expansion(
        [{"name": "P1", "axis": "X", "x": 0.0, "y": 5.0, "width": 1.6, "type": "sma"}],
        [0.0, 0.0, 24.0, 10.0],
        h_mm=0.762,
        t_cu=0.035,
    )
    assert exp_pad[0] < -SMA_EDGE_LAUNCH_SPEC["barrel_l_mm"]

    # 1. wilkinson_1to4 + attach_sma_connectors + render_3d
    w14 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wilkinson_1to4",
                "attach_sma_connectors": True,
                "render_3d": True,
                "output_dir": str(tmp_path / "w14"),
            },
        },
    )
    assert w14["status"] == "COMPILED" and w14["passed"] is True
    assert w14["port_count"] == 5 and w14["resistor_count"] == 3
    w14_layout = json.loads(_P(w14["compiled_layout_path"]).read_text(encoding="utf-8")) if "compiled_layout_path" in w14 else w14["legacy_layout"]
    assert w14_layout.get("attach_sma_connectors") is True
    assert _P(w14["visual_self_check"]["contact_sheet_png"]).is_file()

    # 2. wilkinson_unequal
    w_uneq = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wilkinson_unequal",
                "render_3d": True,
                "output_dir": str(tmp_path / "w_uneq"),
            },
        },
    )
    assert w_uneq["status"] == "COMPILED" and w_uneq["passed"] is True
    assert w_uneq["port_count"] == 3 and w_uneq["resistor_count"] == 1

    # 3. coupled_line_bpf (EM gap coupled)
    cl_bpf = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "coupled_line_bpf",
                "section_widths_mm": [0.9, 1.3, 1.3, 0.9],
                "section_gaps_mm": [0.3, 0.7, 0.7, 0.3],
                "section_lengths_mm": [6.5, 6.7, 6.7, 6.5],
                "attach_sma_connectors": True,
                "render_3d": True,
                "output_dir": str(tmp_path / "cl_bpf"),
            },
        },
    )
    assert cl_bpf["status"] == "COMPILED" and cl_bpf["passed"] is True
    assert cl_bpf["port_count"] == 2

    # 4. hairpin_bpf (EM gap coupled tapped resonators)
    hp_bpf = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "hairpin_bpf",
                "n_resonators": 3,
                "render_3d": True,
                "output_dir": str(tmp_path / "hp_bpf"),
            },
        },
    )
    assert hp_bpf["status"] == "COMPILED" and hp_bpf["passed"] is True
    assert hp_bpf["port_count"] == 2

    # 5. Via annular ring, GND via clearance & SIW leakage DFM guards in layout_preflight
    via_bad = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "preflight",
            "payload": {
                "board_mm": [0.0, 0.0, 24.0, 16.0],
                "traces": [{"name": "thru", "width_mm": 1.6, "points": [[0.0, 8.0], [24.0, 8.0]]}],
                "ports": [
                    {"name": "P1", "axis": "X", "x": 0.0, "y": 8.0, "width": 1.6, "type": "sma", "impedance": 50.0},
                    {"name": "P2", "axis": "X", "x": 24.0, "y": 8.0, "width": 1.6, "type": "sma", "impedance": 50.0},
                ],
                "vias": [
                    {"name": "v_small_ring", "x": 12.0, "y": 8.0, "drill_mm": 0.5, "pad_mm": 0.6},
                    {"name": "v_gnd_close", "x": 12.0, "y": 7.0, "drill_mm": 0.4, "pad_mm": 0.7, "role": "gnd_stitch"},
                ],
                "via_fences": [
                    {"name": "siw_bad", "role": "siw_wall", "points": [[2.0, 13.0], [22.0, 13.0]], "pitch_mm": 2.4, "drill_mm": 0.5, "siw_max_freq_ghz": 12.0, "er": 3.66},
                ],
            },
        },
    )
    assert via_bad["passed"] is False
    codes = {h["code"] for h in via_bad["fix_hints"]}
    assert "VIA_ANNULAR_RING_VIOLATION" in codes
    assert "GND_VIA_SIGNAL_CLEARANCE" in codes
    assert "SIW_LEAKAGE_VIOLATION" in codes
