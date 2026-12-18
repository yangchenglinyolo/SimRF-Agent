"""Unit tests for v0.12.2 rat_race, patch_array_2x2, siw_coupler templates and f0_ghz auto-synthesis."""
from __future__ import annotations

import csv
import ezdxf
from pathlib import Path

from rf_agent import capabilities


def test_rat_race_template_f0_scaling_and_fab_export(tmp_path):
    """rat_race compiles with 4 ports across 3.5 GHz and 5.8 GHz with clean DRC, SMA clearance, and fab export."""
    r35 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "rat_race",
                "f0_ghz": 3.5,
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "rat_race_3p5g",
                "output_dir": str(tmp_path / "rr35"),
            },
        },
    )
    assert r35["passed"] is True, r35
    assert r35["port_count"] == 4
    if r35["fab_package"].get("step_status") == "exported":
        step_txt = Path(r35["fab_package"]["step_path"]).read_text(encoding="utf-8", errors="ignore")
        assert step_txt.count("MANIFOLD_SOLID_BREP") >= 3  # substrate + bottom GND + hollow ring copper
    doc = ezdxf.readfile(r35["fab_package"]["dxf_path"])
    assert {"BOARD_OUTLINE", "TOP_COPPER", "PORTS_SILKSCREEN"}.issubset({l.dxf.name for l in doc.layers})
    with Path(r35["fab_package"]["bom_csv_path"]).open("r", encoding="utf-8") as f:
        cats = {row["category"] for row in csv.DictReader(f)}
    assert {"PCB_LAMINATE", "RF_CONNECTOR"}.issubset(cats)

    r58 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "rat_race",
                "f0_ghz": 5.8,
                "attach_sma_connectors": True,
                "output_dir": str(tmp_path / "rr58"),
            },
        },
    )
    assert r58["passed"] is True, r58
    assert r58["board_mm"][2] < r35["board_mm"][2]


def test_patch_array_2x2_template_f0_scaling_and_fab_export(tmp_path):
    """patch_array_2x2 compiles 1-port in-phase H-tree broadside array at 5.8 GHz & 10.0 GHz cleanly."""
    a58 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "patch_array_2x2",
                "f0_ghz": 5.8,
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "patch2x2_5p8g",
                "output_dir": str(tmp_path / "pa58"),
            },
        },
    )
    assert a58["passed"] is True, a58
    assert a58["port_count"] == 1
    doc = ezdxf.readfile(a58["fab_package"]["dxf_path"])
    assert "TOP_COPPER" in {l.dxf.name for l in doc.layers}

    a10 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "patch_array_2x2",
                "f0_ghz": 10.0,
                "attach_sma_connectors": True,
                "output_dir": str(tmp_path / "pa10"),
            },
        },
    )
    assert a10["passed"] is True, a10
    assert a10["board_mm"][2] < a58["board_mm"][2]


def test_siw_coupler_template_10g_and_24g_siw_audits(tmp_path):
    """siw_coupler compiles 4-port Riblet short-slot SIW coupler with 0 leakage defects across bands."""
    c10 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_coupler",
                "f0_ghz": 10.0,
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "siw_coupler_10g",
                "output_dir": str(tmp_path / "sc10"),
            },
        },
    )
    assert c10["passed"] is True, c10
    assert c10["port_count"] == 4
    assert len(c10["via_fence_audits"]) == 4
    assert all(a["siw_leakage_ok"] for a in c10["via_fence_audits"])
    assert c10["fab_package"]["via_drills"] >= 30

    c24 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_coupler",
                "f0_ghz": 24.0,
                "attach_sma_connectors": True,
                "substrate": {"name": "RT5880", "er": 2.2, "tand": 0.0009, "height_mm": 0.508, "copper_thickness_mm": 0.035},
                "output_dir": str(tmp_path / "sc24"),
            },
        },
    )
    assert c24["passed"] is True, c24
    assert all(a["siw_leakage_ok"] for a in c24["via_fence_audits"])


def test_f0_ghz_autosynthesis_on_existing_templates(tmp_path):
    """wilkinson_1to4, hairpin_bpf, and coupled_line_bpf auto-scale cleanly from f0_ghz alone."""
    w3 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "wilkinson_1to4", "f0_ghz": 3.0, "output_dir": str(tmp_path / "w3")}},
    )
    w58 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "wilkinson_1to4", "f0_ghz": 5.8, "output_dir": str(tmp_path / "w58")}},
    )
    assert w3["passed"] is True and w58["passed"] is True
    assert w58["board_mm"][2] < w3["board_mm"][2]

    h24 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "hairpin_bpf", "f0_ghz": 2.4, "output_dir": str(tmp_path / "h24")}},
    )
    h58 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "hairpin_bpf", "f0_ghz": 5.8, "output_dir": str(tmp_path / "h58")}},
    )
    assert h24["passed"] is True and h58["passed"] is True
    assert h58["board_mm"][3] < h24["board_mm"][3]

    cl58 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "coupled_line_bpf", "f0_ghz": 5.8, "output_dir": str(tmp_path / "cl58")}},
    )
    cl10 = capabilities.invoke(
        "rf_design_assist",
        {"action": "compile_topology", "payload": {"template": "coupled_line_bpf", "f0_ghz": 10.0, "output_dir": str(tmp_path / "cl10")}},
    )
    assert cl58["passed"] is True and cl10["passed"] is True
    assert cl10["board_mm"][2] < cl58["board_mm"][2]
