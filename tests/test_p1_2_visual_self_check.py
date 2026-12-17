"""Tests for P1-2 (v0.9.4): 3D rendering, contact sheet stitching, integrity defect detection, and MCP multimodal hooks."""
import asyncio
import json
from pathlib import Path
import tempfile

from PIL import Image
import pytest

from rf_agent import capabilities, m1_m4_tools, mcp_server, visual_self_check


def _base_solids_and_sheets():
    solids = {
        "Ground": {"material": "copper", "bounding_box": [0.0, 0.0, -0.543, 20.0, 10.0, -0.508]},
        "Substrate": {"material": "ro4350b", "bounding_box": [0.0, 0.0, -0.508, 20.0, 10.0, 0.0]},
        "SignalCopper": {"material": "copper", "bounding_box": [0.0, 4.45, 0.0, 20.0, 5.55, 0.035]},
        "AirBox": {"material": "vacuum", "bounding_box": [-20.0, -20.0, -20.0, 40.0, 30.0, 20.0]},
    }
    sheets = {
        "P1_sheet": {"material": "lumped_port", "bounding_box": [0.0, 4.45, -0.508, 0.0, 5.55, 0.035]},
        "P2_sheet": {"material": "lumped_port", "bounding_box": [20.0, 4.45, -0.508, 20.0, 5.55, 0.035]},
    }
    return solids, sheets


def test_evaluate_3d_solid_integrity_catches_floating_short_and_port_defects():
    solids, sheets = _base_solids_and_sheets()
    clean = visual_self_check.evaluate_3d_solid_integrity(solids, sheets)
    assert clean["passed"] is True and clean["total_defects"] == 0

    # 1. Floating SignalCopper (+0.5 mm above substrate top 0.0)
    s_float, sh_float = _base_solids_and_sheets()
    s_float["SignalCopper"]["bounding_box"] = [0.0, 4.45, 0.5, 20.0, 5.55, 0.535]
    res_float = visual_self_check.evaluate_3d_solid_integrity(s_float, sh_float)
    assert res_float["passed"] is False
    assert any("floating_solid:SignalCopper" in d for d in res_float["floating_defects"])

    # 2. SignalCopper shorted into Ground
    s_short, sh_short = _base_solids_and_sheets()
    s_short["SignalCopper"]["bounding_box"] = [0.0, 4.45, -0.52, 20.0, 5.55, 0.035]
    res_short = visual_self_check.evaluate_3d_solid_integrity(s_short, sh_short)
    assert res_short["passed"] is False
    assert any("short_to_ground:SignalCopper" in d for d in res_short["short_circuit_defects"])

    # 3. Floating resistor sheet disconnected in XY
    s_res, sh_res = _base_solids_and_sheets()
    sh_res["R1_0805_sheet"] = {"material": "resistor", "bounding_box": [9.5, 8.0, 0.0, 10.5, 9.0, 0.035]}
    res_lump = visual_self_check.evaluate_3d_solid_integrity(s_res, sh_res)
    assert res_lump["passed"] is False
    assert any("floating_component:R1_0805_sheet" in d for d in res_lump["floating_defects"])

    # 4. Misaligned and undersized port sheet
    s_port, sh_port = _base_solids_and_sheets()
    sh_port["P2_sheet"]["bounding_box"] = [20.0, 1.0, -0.2, 20.0, 2.0, 0.0]
    res_port = visual_self_check.evaluate_3d_solid_integrity(s_port, sh_port)
    assert res_port["passed"] is False
    assert any("port_disconnected_from_trace:P2_sheet" in d for d in res_port["port_alignment_defects"])
    assert any("port_z_gap_above_ground:P2_sheet" in d for d in res_port["port_alignment_defects"])


def test_stitch_multiview_contact_sheet_and_vlm_veto(tmp_path):
    view_paths = {}
    for k, rgb in (("iso", (220, 150, 90)), ("top", (150, 210, 170)), ("side", (160, 180, 220)), ("front", (200, 170, 210))):
        p = tmp_path / f"{k}.png"
        Image.new("RGB", (320, 240), rgb).save(p)
        view_paths[k] = p
    grid = visual_self_check.stitch_multiview_contact_sheet(view_paths, tmp_path / "multiview_grid.png", title="Test Grid", max_dim=900)
    assert grid.is_file()
    with Image.open(grid) as im:
        assert im.width <= 900 and im.height > 200

    det_ok = {"passed": True, "floating_defects": [], "short_circuit_defects": [], "port_alignment_defects": []}
    pass_vsc = visual_self_check.run_vision_self_check(
        grid,
        deterministic_checks=det_ok,
        vlm_callable=lambda **_kw: {"visual_verdict": "PASS", "floating_detected": False, "short_detected": False, "port_misaligned": False, "findings": []},
    )
    assert pass_vsc["vision_mode"] == "vlm_callback_checked" and pass_vsc["overall_visual_passed"] is True

    veto_vsc = visual_self_check.run_vision_self_check(
        grid,
        deterministic_checks=det_ok,
        vlm_callable=lambda **_kw: {"visual_verdict": "FAIL", "floating_detected": True, "short_detected": False, "port_misaligned": False, "findings": ["Gap below copper"]},
    )
    assert veto_vsc["overall_visual_passed"] is False
    assert "vlm:floating_detected" in veto_vsc["defects"]


def test_preflight_render_3d_and_mcp_inline_image(monkeypatch):
    # Render into temp directory so both preflight and mcp_server path whitelist accept it
    tmp_dir = Path(tempfile.gettempdir()) / "pytest_p1_2_vsc"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ok_res = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "preflight",
            "payload": {
                "board_mm": [0, 0, 20, 10],
                "traces": [{"name": "thru", "width_mm": 1.1, "points": [[0, 5], [20, 5]]}],
                "ports": [
                    {"name": "P1", "axis": "X", "x": 0, "y": 5, "width": 1.1},
                    {"name": "P2", "axis": "X", "x": 20, "y": 5, "width": 1.1},
                ],
                "render_3d": True,
                "output_dir": str(tmp_dir / "ok"),
            },
        },
    )
    assert len(json.dumps(ok_res, ensure_ascii=False)) <= 4000
    assert ok_res["visual_self_check"]["deterministic_passed"] is True
    assert Path(ok_res["visual_self_check"]["contact_sheet_png"]).is_file()

    # Check mcp_server attaches ImageContent when contact_sheet_png is present
    monkeypatch.setattr(mcp_server, "tool_response", lambda name, args, policy=None: {"ok": True, "result": ok_res})
    res_msg = asyncio.run(
        mcp_server.call_tool(
            None,
            type("Params", (), {"name": "rf_design_assist", "arguments": {}})(),
            policy=capabilities.ToolPolicy(),
        )
    )
    assert len(res_msg.content) == 3
    assert res_msg.content[0].type == "text"
    assert res_msg.content[1].type == "image" and res_msg.content[1].mime_type == "image/png"
    assert res_msg.content[2].type == "image" and res_msg.content[2].mime_type == "image/png"

    # Opt-out env disables inline images cleanly
    monkeypatch.setenv("RF_MCP_DISABLE_INLINE_IMAGES", "1")
    res_no_img = asyncio.run(
        mcp_server.call_tool(
            None,
            type("Params", (), {"name": "rf_design_assist", "arguments": {}})(),
            policy=capabilities.ToolPolicy(),
        )
    )
    assert len(res_no_img.content) == 1

    # Outside runs/ and temp path must be rejected by _extract_inline_images
    monkeypatch.delenv("RF_MCP_DISABLE_INLINE_IMAGES", raising=False)
    imgs_bad = mcp_server._extract_inline_images({"visual_self_check": {"contact_sheet_png": "C:/Windows/System32/cmd.exe"}})
    assert imgs_bad == []


def test_generic_archive_submit_audit_3d_and_real_verify_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(m1_m4_tools, "ROOT", tmp_path)
    arch = tmp_path / "runs" / "rf_agent" / "custom_r4"
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "custom_r4.aedt").write_text("dummy", encoding="utf-8")

    calls = []

    def _fake_submit(kind, payload, **kw):
        calls.append((kind, payload, kw))
        return {"id": "j_" + "b" * 18, "kind": kind, "state": "queued"}

    monkeypatch.setattr(capabilities.jobs, "submit_job", _fake_submit)
    monkeypatch.setattr(capabilities, "_job_output", lambda job, **kw: job)

    res = capabilities.invoke(
        "rf_m4_submit_audit_3d",
        {"archive_dir": str(arch), "request_id": "req_3d_01"},
        policy=capabilities.ToolPolicy(scope="fix", solve_budget=0),
    )
    assert res["kind"] == "m4_audit_3d"
    assert calls[0][1]["archive_dir"] == str(arch.resolve())
    assert "device_id" not in calls[0][1]

    with pytest.raises(capabilities.ToolError):
        capabilities.invoke(
            "rf_m4_submit_audit_3d",
            {},
            policy=capabilities.ToolPolicy(scope="fix", solve_budget=0),
        )

    # Real HFSS 2026.1 audit artifact verification when present
    repo_root = Path(__file__).resolve().parent.parent
    r4_json = repo_root / "runs" / "rf_agent" / "p1_2_visual_verify" / "t5_r4_audit3d" / "audit_3d.json"
    if r4_json.is_file():
        data = json.loads(r4_json.read_text(encoding="utf-8"))
        assert data["checks_passed"] is True
        assert [v["view"] for v in data["views"]] == ["iso", "top", "side", "front"]
        assert Path(data["multiview_grid_png"]).is_file()
        assert data["integrity_checks"]["passed"] is True
        assert data["visual_self_check"]["overall_visual_passed"] is True


def test_polygon_audit_six_defects_som_roi_zoom_and_no_external_api(tmp_path):
    # 1. Clean L-bend with auto_fill_corners=True must pass with 0 defects
    clean_layout = {
        "board_mm": [20.0, 20.0],
        "traces": [
            {"name": "h", "width_mm": 2.4, "points": [[0.0, 10.0], [10.0, 10.0]]},
            {"name": "v", "width_mm": 1.6, "points": [[10.0, 10.0], [10.0, 20.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 2.4},
            {"name": "P2", "axis": "Y", "x": 10.0, "y": 20.0, "width": 1.6},
        ],
    }
    clean_res = visual_self_check.audit_planar_polygon_defects(clean_layout)
    assert clean_res["passed"] is True and clean_res["defects"] == []

    # 2. D1 corner_notch (auto_fill_corners=False)
    d1_layout = {**clean_layout, "auto_fill_corners": False}
    d1_res = visual_self_check.audit_planar_polygon_defects(d1_layout)
    assert d1_res["passed"] is False
    assert any(d.startswith("corner_notch:") for d in d1_res["defects"])

    # 3. D2 trace_disconnection (0.3 mm micro-gap)
    d2_layout = {
        "board_mm": [20.0, 12.0],
        "traces": [
            {"name": "left", "width_mm": 1.6, "points": [[0.0, 6.0], [9.8, 6.0]]},
            {"name": "right", "width_mm": 1.6, "points": [[10.1, 6.0], [20.0, 6.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 6.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 6.0, "width": 1.6},
        ],
    }
    d2_res = visual_self_check.audit_planar_polygon_defects(d2_layout)
    assert d2_res["passed"] is False
    assert any(d.startswith("trace_disconnection:") for d in d2_res["defects"])

    # 4. D3 clearance_violation (0.1 mm gap < 0.2 mm)
    d3_layout = {
        "board_mm": [20.0, 16.0],
        "traces": [
            {"name": "main", "width_mm": 1.6, "points": [[0.0, 8.0], [20.0, 8.0]]},
            {"name": "island_close", "width_mm": 1.6, "points": [[5.0, 6.3], [15.0, 6.3]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 8.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 8.0, "width": 1.6},
        ],
    }
    d3_res = visual_self_check.audit_planar_polygon_defects(d3_layout)
    assert d3_res["passed"] is False
    assert any(d.startswith("clearance_violation:") for d in d3_res["defects"])

    # 5. D4 port_misaligned_or_undersized
    d4_layout = {
        "board_mm": [20.0, 12.0],
        "traces": [{"name": "thru", "width_mm": 1.6, "points": [[0.0, 6.0], [20.0, 6.0]]}],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 6.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 6.7, "width": 1.6},
        ],
    }
    d4_res = visual_self_check.audit_planar_polygon_defects(d4_layout)
    assert d4_res["passed"] is False
    assert any(d.startswith("port_misaligned_or_undersized:") for d in d4_res["defects"])

    # 6. D5 resistor_disconnected & D6 resistor_over_buried
    d5_layout = {
        "board_mm": [20.0, 20.0],
        "traces": [
            {"name": "arm_a", "width_mm": 1.6, "points": [[0.0, 8.0], [20.0, 8.0]]},
            {"name": "arm_b", "width_mm": 1.6, "points": [[0.0, 12.0], [20.0, 12.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 8.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 12.0, "width": 1.6},
        ],
        "resistors": [{"name": "R_gap", "x0": 9.6, "y0": 9.0, "x1": 10.4, "y1": 12.0}],
    }
    d5_res = visual_self_check.audit_planar_polygon_defects(d5_layout)
    assert d5_res["passed"] is False
    assert any(d.startswith("resistor_disconnected:") for d in d5_res["defects"])

    d6_layout = {
        "board_mm": [20.0, 20.0],
        "traces": [{"name": "wide_pad", "width_mm": 6.0, "points": [[0.0, 10.0], [20.0, 10.0]]}],
        "ports": [{"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 6.0}],
        "resistors": [{"name": "R_buried", "x0": 9.6, "y0": 9.0, "x1": 10.4, "y1": 11.0}],
    }
    d6_res = visual_self_check.audit_planar_polygon_defects(d6_layout)
    assert d6_res["passed"] is False
    assert any(d.startswith("resistor_over_buried:") for d in d6_res["defects"])

    # 7. SoM blind_mode rendering + per_mark VLM FAIL veto + zero external API key forwarding
    pre_blind = visual_self_check.render_preflight_multiview(d1_layout, tmp_path / "blind_d1", blind_mode=True)
    assert Path(pre_blind["contact_sheet_png"]).is_file()
    assert Path(pre_blind["roi_zoom_png"]).is_file()
    vsc_pm = visual_self_check.run_vision_self_check(
        pre_blind["contact_sheet_png"],
        deterministic_checks=clean_res,
        roi_zoom_png=pre_blind["roi_zoom_png"],
        polygon_audit=clean_res,
        vlm_callable=lambda **kw: {
            "visual_verdict": "PASS",
            "per_mark": [{"mark_id": "M1", "status": "FAIL", "defect_type": "corner_notch"}],
            "findings": ["M1 shows outer step notch"],
        },
    )
    assert vsc_pm["overall_visual_passed"] is False
    assert "vlm:M1:corner_notch" in vsc_pm["defects"]

    vsc_src = Path(visual_self_check.__file__).read_text(encoding="utf-8")
    for forbidden in ("RF_VLM_API_KEY", "RF_ENABLE_EXTERNAL_VLM", "_call_configured_external_vlm", "urllib.request"):
        assert forbidden not in vsc_src

    # 8. rf_design_assist(preflight, render_3d=True) must propagate visual_self_check FAIL to top-level passed
    bad_pf = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "preflight",
            "payload": {
                **d2_layout,
                "render_3d": True,
                "output_dir": str(tmp_path / "pf_d2"),
            },
        },
    )
    assert bad_pf["passed"] is False
    assert bad_pf["visual_self_check"]["overall_visual_passed"] is False
    assert any(iss.startswith("visual_self_check:trace_disconnection:") for iss in bad_pf["issues"])

    # 9. Realistic 0603 resistor passes DFM audit whereas giant 5.0x0.6 mm resistor fails resistor_unrealistic_size
    good_0603 = {
        "board_mm": [24.0, 20.0],
        "traces": [
            {"name": "feed", "width_mm": 1.6, "points": [[0.0, 10.0], [5.0, 10.0]]},
            {"name": "arm_a", "width_mm": 1.6, "points": [[5.0, 10.0], [5.0, 8.6], [24.0, 8.6]]},
            {"name": "arm_b", "width_mm": 1.6, "points": [[5.0, 10.0], [5.0, 11.4], [24.0, 11.4]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 24.0, "y": 8.6, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 24.0, "y": 11.4, "width": 1.6},
        ],
        "resistors": [{"name": "R_0603", "axis": "Y", "x0": 14.6, "y0": 9.15, "x1": 15.4, "y1": 10.85}],
    }
    assert visual_self_check.audit_planar_polygon_defects(good_0603)["passed"] is True

    giant_res = {
        "board_mm": [20.0, 20.0],
        "traces": [
            {"name": "pad_a", "width_mm": 1.0, "points": [[0.0, 7.5], [15.0, 7.5]]},
            {"name": "pad_b", "width_mm": 1.0, "points": [[0.0, 12.5], [15.0, 12.5]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 7.5, "width": 1.0},
            {"name": "P2", "axis": "X", "x": 0.0, "y": 12.5, "width": 1.0},
        ],
        "resistors": [{"name": "R_giant", "axis": "Y", "x0": 9.7, "y0": 7.5, "x1": 10.3, "y1": 12.5}],
    }
    g_res = visual_self_check.audit_planar_polygon_defects(giant_res)
    assert g_res["passed"] is False
    assert "resistor_unrealistic_size:R_giant" in g_res["defects"]
