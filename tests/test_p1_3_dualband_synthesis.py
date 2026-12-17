"""Tests for P1-3 dual-band unequal-split Wilkinson synthesis & rf_design_assist integration."""
from __future__ import annotations

import json
import math

import pytest

from rf_agent import capabilities
from rf_agent.dual_band_divider_synthesis import (
    exact_two_section_isolation_resistors,
    monzon_two_section_transformer,
    stub_loaded_t_section,
    synthesize_dual_band_divider,
    synthesize_dual_band_stub_unequal_wilkinson,
    synthesize_dual_band_two_section_unequal_wilkinson,
)
from rf_agent.general_rf_tools import layout_preflight

T5_SUB = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
T5_BANDS = [
    {
        "name": "low",
        "band_ghz": [2.40, 2.50],
        "rl_all_ports_max_db": -15.0,
        "s32_max_db": -18.0,
        "excess_loss_max_db": 0.8,
        "ratio_target_db": -3.0103,
        "ratio_tol_db": 0.5,
    },
    {
        "name": "high",
        "band_ghz": [5.15, 5.35],
        "rl_all_ports_max_db": -15.0,
        "s32_max_db": -18.0,
        "excess_loss_max_db": 0.8,
        "ratio_target_db": -3.0103,
        "ratio_tol_db": 0.5,
    },
]


def _on_grid(val: float, step: float = 0.1) -> bool:
    return abs(float(val) - round(float(val) / step) * step) < 1e-5


def test_monzon_transformer_satisfies_product_and_symmetry():
    m = monzon_two_section_transformer(75.0, 25.0, 2.45, 5.25)
    assert math.isclose(m["z1_ohm"] * m["z2_ohm"], 75.0 * 25.0, rel_tol=1e-4)
    assert m["z1_ohm"] > m["z2_ohm"]
    m_rev = monzon_two_section_transformer(25.0, 75.0, 2.45, 5.25)
    assert math.isclose(m_rev["z1_ohm"], m["z2_ohm"], rel_tol=1e-3)
    assert math.isclose(m_rev["z2_ohm"], m["z1_ohm"], rel_tol=1e-3)


@pytest.mark.parametrize(
    "f1,f2,k2,variant",
    [
        (2.45, 5.25, 2.0, "no_out2_scaled"),
        (2.45, 5.25, 2.0, "direct"),
        (2.45, 5.25, 2.0, "scaled_junction"),
        (2.40, 5.80, 3.0, "no_out2_scaled"),
        (1.80, 3.60, 1.5, "direct"),
    ],
)
def test_two_section_unequal_wilkinson_exact_1d_at_both_bands(f1: float, f2: float, k2: float, variant: str):
    res = synthesize_dual_band_two_section_unequal_wilkinson({
        "f1_ghz": f1,
        "f2_ghz": f2,
        "power_ratio_p3_over_p2": k2,
        "variant": variant,
        "substrate": T5_SUB,
        "generate_layout": False,
    })
    assert res["status"] == "CANDIDATE"
    assert res["circuit_level_prediction_unverified_by_hfss"] is True
    assert "未经 HFSS 验证" in res["disclaimer"]
    expected_ratio_db = -10.0 * math.log10(k2)
    assert len(res["circuit_1d_check"]) == 2
    for pt in res["circuit_1d_check"]:
        assert pt["s11_db"] <= -80.0
        assert pt["s22_db"] <= -80.0
        assert pt["s33_db"] <= -80.0
        assert pt["s32_db"] <= -80.0
        assert abs(pt["p2_over_p3_db"] - expected_ratio_db) < 0.02


def test_exact_isolation_resistors_known_t5_case():
    m3 = monzon_two_section_transformer(75.0, 25.0, 2.45, 5.25)
    r = exact_two_section_isolation_resistors(m3["z1_ohm"], m3["z2_ohm"], 25.0, 2.0, 2.45, 5.25)
    assert r["exact_solution"] is True
    assert 95.0 < r["r1_mid_ohm"] < 110.0
    assert 125.0 < r["r2_end_ohm"] < 140.0


@pytest.mark.parametrize("variant", ["no_out2_scaled", "direct", "scaled_junction"])
def test_two_section_layouts_pass_preflight_on_0p1mm_grid(variant: str):
    res = synthesize_dual_band_two_section_unequal_wilkinson({
        "f1_ghz": 2.45,
        "f2_ghz": 5.25,
        "power_ratio_p3_over_p2": 2.0,
        "variant": variant,
        "substrate": T5_SUB,
        "bands": T5_BANDS,
        "prescreen_25d": variant != "direct",
    })
    geom = res["geometry"]
    pf = layout_preflight(geom)
    assert pf["passed"] is True, f"{variant} preflight issues: {pf['issues']}"
    assert pf["issues"] == []

    for tr in geom["traces"]:
        assert _on_grid(tr["width_mm"])
        for x, y in tr["points"]:
            assert _on_grid(x) and _on_grid(y)
    for r in geom["resistors"]:
        for key in ("x0", "y0", "x1", "y1"):
            assert _on_grid(r[key])
    for comp in res["resistor_compensation"]:
        assert comp["exposed_frac_est"] >= 0.65

    if variant in ("no_out2_scaled", "scaled_junction"):
        p25 = res["prescreen_25d"]
        assert p25["circuit_passed"] is True
        assert p25["gates_passed"] == 8
        assert p25["total_gates"] == 8


def test_stub_loaded_unequal_wilkinson_synthesis():
    st = stub_loaded_t_section(75.0, 25.0, 2.45, 5.25)
    assert st["stub_type"] == "open_stub"
    assert st["za_series_ohm"] > 0.0 and st["zs_stub_ohm"] > 0.0

    for variant in ("no_out2_scaled", "direct"):
        res = synthesize_dual_band_stub_unequal_wilkinson({
            "f1_ghz": 2.45,
            "f2_ghz": 5.25,
            "power_ratio_p3_over_p2": 2.0,
            "variant": variant,
            "substrate": T5_SUB,
            "bands": T5_BANDS,
        })
        assert res["status"] == "CANDIDATE"
        assert res["circuit_level_prediction_unverified_by_hfss"] is True
        for pt in res["circuit_1d_check"]:
            assert pt["s11_db"] <= -80.0
            assert pt["s22_db"] <= -80.0
            assert pt["s33_db"] <= -80.0
            assert pt["s32_db"] <= -80.0
        open_stubs = [s for s in res["sections"] if "open_stub" in s["name"]]
        assert open_stubs
        for s in open_stubs:
            assert 0.0 < s["open_end_dl_mm"] < 1.0
            assert _on_grid(s["width_mm"]) and _on_grid(s["length_mm"])
        assert res["band_eval_1d"]["all_passed"] is True


def test_rf_design_assist_prescreen_synthesis_contract_and_size():
    specs = capabilities.tool_specs(catalog=True)
    assert len(specs) == 46
    assist_spec = next(s for s in specs if s["name"] == "rf_design_assist")
    assert assist_spec["inputSchema"]["properties"]["action"]["enum"] == [
        "microstrip",
        "preflight",
        "compile_topology",
        "prescreen",
        "diagnose",
        "calibrate",
    ]

    out1 = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "synthesize": "dual_band_unequal_wilkinson",
            "f1_ghz": 2.45,
            "f2_ghz": 5.25,
            "power_ratio_p3_over_p2": 2.0,
            "substrate": T5_SUB,
            "bands": T5_BANDS,
            "include_geometry": True,
            "prescreen_25d": True,
        },
    })
    assert out1["action"] == "prescreen"
    assert out1["status"] == "CANDIDATE"
    assert out1["circuit_level_prediction_unverified_by_hfss"] is True
    assert "未经 HFSS 验证" in out1["disclaimer"]
    assert len(json.dumps(out1, ensure_ascii=False)) <= 4000

    out2 = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "synthesize": "dual_band_stub_unequal",
            "f1_ghz": 2.45,
            "f2_ghz": 5.25,
            "power_ratio_p3_over_p2": 2.0,
            "substrate": T5_SUB,
            "bands": T5_BANDS,
        },
    })
    assert out2["status"] == "CANDIDATE"
    assert out2["circuit_level_prediction_unverified_by_hfss"] is True
    assert len(json.dumps(out2, ensure_ascii=False)) <= 4000

    with pytest.raises(ValueError, match="Unsupported synthesize"):
        synthesize_dual_band_divider({"synthesize": "unknown_topo"})
