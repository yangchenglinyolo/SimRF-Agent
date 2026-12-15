"""Unit tests for the fused optional rf_design_assist tool and capability registration."""
import json
import math
import numpy as np
import pytest
from rf_agent import capabilities, layout_circuit_25d
from rf_agent.general_rf_tools import GENERAL_RF_TOOL_SET


def test_microstrip_calc_modes():
    r1 = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {
            "mode": "z0_to_w", "er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035,
            "freq_ghz": 3.5, "z0_ohm": 50.0,
        },
    })
    assert r1["action"] == "microstrip"
    assert r1["status"] == "CANDIDATE"
    assert r1["disclaimer"] == "电路级预测，未经 HFSS 验证"
    assert 1.5 <= r1["continuous"]["width_mm"] <= 1.8
    assert r1["snapped"]["width_mm"] in (1.6, 1.7)

    r2 = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "freq_ghz": 3.5, "width_mm": 1.65},
    })
    assert 48.0 <= r2["continuous"]["z0_ohm"] <= 52.0

    r3 = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {
            "mode": "coupled_ze_zo", "er": 3.66, "h_mm": 0.762, "freq_ghz": 3.5,
            "z0e_ohm": 70.0, "z0o_ohm": 35.0,
        },
    })
    assert r3["snapped"]["width_mm"] >= 0.1
    assert r3["snapped"]["gap_mm"] >= 0.1
    assert r3["snapped"]["z0e_ohm"] > r3["snapped"]["z0o_ohm"]

    # Batch mode + t_mm alias + inferred mode (exact pattern model guessed in H06 r2)
    r4 = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {
            "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "tand": 0.0037, "freq_ghz": 3.5,
            "z0_ohm": [50.0, 35.4], "widths_mm": [1.7, 2.8],
        },
    })
    assert r4["mode"] == "batch"
    assert len(r4["items"]) == 4


def test_design_assist_clear_error_hints():
    # Wrong keys in prescreen must map via tool_response to RF_INPUT_OR_EVIDENCE_REJECTED, never RF_INTERNAL_ERROR
    resp = capabilities.tool_response("rf_design_assist", {
        "action": "prescreen",
        "payload": {"geometry": {"board_mm": [0, 0, 60, 50]}},
    }, policy=capabilities.ToolPolicy())
    assert resp["ok"] is False
    assert resp["error"]["code"] == "RF_INPUT_OR_EVIDENCE_REJECTED"
    assert "n_ports" in resp["error"]["message"]


def test_layout_preflight_pass_and_failures():
    valid = {
        "board_mm": [0.0, 0.0, 20.0, 20.0],
        "traces": [
            {"name": "t1", "width_mm": 1.6, "points": [[0.0, 10.0], [8.0, 10.0]]},
            {"name": "t2", "width_mm": 1.6, "points": [[9.0, 10.0], [20.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 10.0, "width": 1.6},
        ],
        "resistors": [
            {"name": "R1", "axis": "X", "x0": 7.9, "y0": 9.8, "x1": 9.1, "y1": 10.2},
        ],
    }
    res = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": valid})
    assert res["action"] == "preflight"
    assert res["status"] == "PASSED"
    assert res["passed"] is True
    assert res["metrics"]["connected_islands"] == 2
    assert math.isclose(res["metrics"]["min_gap_mm"], 1.0, abs_tol=1e-4)

    bad = {
        "board_mm": [0.0, 0.0, 20.0, 20.0],
        "traces": [
            {"name": "t_off", "width_mm": 1.6, "points": [[0.0, 10.0], [8.05, 10.0]]},
            {"name": "t_close", "width_mm": 1.6, "points": [[8.15, 10.0], [20.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 1.0, "y": 10.0, "width": 1.6},
        ],
        "resistors": [
            {"name": "R_short", "axis": "X", "x0": 1.0, "y0": 9.8, "x1": 2.0, "y1": 10.2},
        ],
    }
    res_bad = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": bad})
    assert res_bad["status"] == "FAILED"
    assert res_bad["passed"] is False
    joined = " | ".join(res_bad["issues"])
    assert "off-grid" in joined
    assert "Minimum gap" in joined
    assert "not flush" in joined
    assert "possible short" in joined


def test_layout_preflight_shorthand_formats():
    res = capabilities.invoke("rf_design_assist", {
        "action": "preflight",
        "payload": {
            "board_mm": [40.0, 30.0],
            "traces": [
                {"name": "left", "width_mm": 1.6, "points": [[0.0, 15.0], [18.0, 15.0]]},
                {"name": "right", "width_mm": 1.6, "points": [[20.0, 15.0], [40.0, 15.0]]},
            ],
            "ports": [
                {"name": "P1", "axis": "X", "x": 0.0, "y": 15.0, "width": 1.6},
                {"name": "P2", "axis": "X", "x": 40.0, "y": 15.0, "width": 1.6},
            ],
            "resistors": [
                {"name": "R_xy", "y": 15.0, "x0": 17.9, "x1": 20.1, "width_mm": 0.4},
                {"name": "R_p1p2", "p1": [17.9, 15.0], "p2": [20.1, 15.0], "width_mm": 0.4},
            ],
        },
    })
    assert res["passed"] is True
    assert res["metrics"]["lumped_checked"] == 2
    assert GENERAL_RF_TOOL_SET == ("rf_design_assist",)


def test_circuit_prescreen_wilkinson():
    res = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "n_ports": 3,
            "z_ref_ohm": 50.0,
            "start_ghz": 3.4,
            "stop_ghz": 3.6,
            "points": 21,
            "elements": [
                {"type": "tline", "n1": "1", "n2": "2", "z0_ohm": 70.7107, "elec_deg": 90.0, "f0_ghz": 3.5},
                {"type": "tline", "n1": "1", "n2": "3", "z0_ohm": 70.7107, "elec_deg": 90.0, "f0_ghz": 3.5},
                {"type": "resistor", "n1": "2", "n2": "3", "ohm": 100.0},
            ],
            "bands": [{
                "band_ghz": [3.45, 3.55],
                "s11_max_db": -25.0,
                "s32_max_db": -25.0,
                "ratio_target_db": 0.0,
                "ratio_tol_db": 0.1,
                "phase_target_deg": 0.0,
                "phase_tol_deg": 1.0,
            }],
        },
    })
    assert res["action"] == "prescreen"
    assert res["status"] == "CANDIDATE"
    assert res["disclaimer"] == "电路级预测，未经 HFSS 验证"
    assert res["circuit_passed"] is True
    assert res["bands"][0]["s11_max_db"] < -25.0
    assert res["bands"][0]["s32_max_db"] < -25.0


def test_microstrip_v080_dispersion_open_end_and_stubs():
    # Kirschning-Jansen limit checks: f->0 matches static, f increases monotonically, and open-end extension > 0
    low = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "freq_ghz": 1e-9, "width_mm": 1.6},
    })
    mid = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "freq_ghz": 5.25, "width_mm": 1.6},
    })
    mid35 = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "freq_ghz": 3.5, "width_mm": 1.6},
    })
    assert math.isclose(low["continuous"]["eps_eff"], low["continuous"]["eps_eff_static"], abs_tol=1e-4)
    assert mid["continuous"]["eps_eff"] > low["continuous"]["eps_eff"]
    assert 2.85 < mid35["continuous"]["eps_eff"] < 2.95
    assert 2.86 < mid["continuous"]["eps_eff"] < 2.98
    assert 0.2 < mid["continuous"]["open_end_dl_mm"] < 0.45

    # Round-trip consistency with finite copper thickness between z0_to_w and w_to_z0
    inv = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "z0_to_w", "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "freq_ghz": 3.5, "z0_ohm": 103.0},
    })
    assert inv["snapped"]["width_mm"] in (0.3, 0.4)
    fwd = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "t_mm": 0.035, "freq_ghz": 3.5, "width_mm": inv["continuous"]["width_mm"]},
    })
    assert math.isclose(fwd["continuous"]["z0_ohm"], 103.0, abs_tol=0.1)

    # Multi-freq stub evaluation + singularity guard (no NaN/Inf)
    q_mm = mid["snapped"]["quarter_wave_mm"]
    stubs = capabilities.invoke("rf_design_assist", {
        "action": "microstrip",
        "payload": {"width_mm": 1.6, "length_mm": q_mm, "freqs_ghz": [2.45, 5.25], "er": 3.66, "h_mm": 0.762, "t_mm": 0.035},
    })
    assert stubs["mode"] == "stub_multifreq"
    assert len(stubs["table"]) == 2
    assert all(row["open_stub"]["status"] in ("OK", "OPEN_LIMIT", "SHORT_LIMIT") for row in stubs["table"])

    # Out-of-range W/h rejection
    bad_w = capabilities.tool_response("rf_design_assist", {
        "action": "microstrip",
        "payload": {"mode": "w_to_z0", "er": 3.66, "h_mm": 0.762, "freq_ghz": 3.5, "width_mm": 0.02},
    }, policy=capabilities.ToolPolicy())
    assert bad_w["ok"] is False
    assert bad_w["error"]["code"] == "RF_INPUT_OR_EVIDENCE_REJECTED"


def test_preflight_fix_hints_and_ordering():
    bad = {
        "board_mm": [0.0, 0.0, 20.0, 20.0],
        "traces": [
            {"name": "t1", "width_mm": 1.6, "points": [[0.0, 10.0], [8.05, 10.0]]},
            {"name": "t2", "width_mm": 0.1, "points": [[8.15, 10.0], [20.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X+", "x": 1.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 18.0, "y": 10.0, "width": 1.6},
        ],
        "resistors": [
            {"name": "R_short", "axis": "X", "x0": 1.0, "y0": 9.8, "x1": 2.0, "y1": 10.2},
        ],
    }
    res = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": bad})
    assert res["passed"] is False
    codes = {h["code"] for h in res["fix_hints"]}
    assert {"OFF_GRID_COORD", "MIN_WIDTH_VIOLATION", "MIN_GAP_VIOLATION", "UNSUPPORTED_PORT_AXIS", "PORT_NOT_FLUSH", "LUMPED_SINGLE_PAD_SHORT"} <= codes
    assert len(res["fix_hints"]) <= 20
    assert res["fix_hints"] == sorted(res["fix_hints"], key=lambda h: (h["code"], h["target"]))


def test_preflight_wilkinson_single_island_resistor():
    # Single DC copper island (Wilkinson arms join at P1), bridged cleanly across output gap by R_iso
    wilk = {
        "board_mm": [0.0, 0.0, 50.0, 40.0],
        "traces": [
            {"name": "feed", "width_mm": 1.6, "points": [[0.0, 20.0], [10.0, 20.0]]},
            {"name": "arm_up", "width_mm": 0.9, "points": [[10.0, 20.0], [10.0, 23.0], [20.0, 23.0], [20.0, 21.5]]},
            {"name": "arm_dn", "width_mm": 0.9, "points": [[10.0, 20.0], [10.0, 17.0], [20.0, 17.0], [20.0, 18.5]]},
            {"name": "out2", "width_mm": 1.6, "points": [[20.0, 21.5], [50.0, 21.5]]},
            {"name": "out3", "width_mm": 1.6, "points": [[20.0, 18.5], [50.0, 18.5]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 20.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 50.0, "y": 21.5, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 50.0, "y": 18.5, "width": 1.6},
        ],
        "resistors": [
            {"name": "R_iso", "axis": "Y", "x0": 19.8, "y0": 19.0, "x1": 20.2, "y1": 21.0},
        ],
    }
    res_ok = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": wilk})
    assert res_ok["passed"] is True
    assert res_ok["metrics"]["connected_islands"] == 1

    # Resistor sitting purely on top of one continuous trace must still fail as a short
    wilk_short = {
        **wilk,
        "resistors": [{"name": "R_bad", "axis": "X", "x0": 12.0, "y0": 22.8, "x1": 14.0, "y1": 23.2}],
    }
    res_bad = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": wilk_short})
    assert res_bad["passed"] is False
    assert "possible short" in " | ".join(res_bad["issues"])


def test_prescreen_sweep_and_diagnose_parity_and_isolation(tmp_path, monkeypatch):
    import json
    from rf_agent import general_rf_tools
    from rf_agent.rf_metrics import evaluate_s_bands

    # 1. Shared-metric parity between prescreen, evaluate_s_bands, and touchstone_diagnose
    freqs = np.linspace(3.0, 4.0, 101)
    elements = [
        {"type": "tline", "n1": "1", "n2": "2", "z0_ohm": 70.7107, "elec_deg": 90.0, "f0_ghz": 3.5},
        {"type": "tline", "n1": "1", "n2": "3", "z0_ohm": 70.7107, "elec_deg": 90.0, "f0_ghz": 3.5},
        {"type": "resistor", "n1": "2", "n2": "3", "ohm": 100.0},
    ]
    bands = [{
        "name": "pass",
        "band_ghz": [3.3, 3.7],
        "rl_all_ports_max_db": -16.0,
        "s32_max_db": -25.0,
        "ratio_target_db": 0.0,
        "ratio_tol_db": 0.3,
        "phase_target_deg": 0.0,
        "phase_tol_deg": 3.0,
        "excess_loss_max_db": 2.0,
    }]
    pre = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "n_ports": 3, "z_ref_ohm": 50.0, "freqs_ghz": freqs.tolist(), "elements": elements, "bands": bands,
            "sweep": {"element_index": 2, "field": "ohm", "values": [40.0, 100.0, 200.0]},
        },
    })
    assert pre["best_sweep_value"] == 100.0
    assert len(pre["sweep_results"]) == 3
    assert pre["unmodeled_warnings"]

    # Export identical S-matrix to Touchstone with permuted ! Port comments to verify reordering + parity
    s_mats = np.stack([general_rf_tools._solve_s_at_freq(3, elements, float(fg), 50.0) for fg in freqs], axis=0)
    ev_direct = evaluate_s_bands(freqs, s_mats, bands)
    assert math.isclose(pre["worst_norm_margin"], ev_direct["worst_norm_margin"], abs_tol=1e-4)

    ts_file = tmp_path / "wilk.s3p"
    perm = [1, 0, 2]  # P2, P1, P3 in file
    lines = ["! Port[1] = P2", "! Port[2] = P1", "! Port[3] = P3", "# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        s_p = s_mats[fi][np.ix_(perm, perm)]
        vals = [f"{fg:.6f}"]
        for r in range(3):
            for c in range(3):
                vals.append(f"{s_p[r, c].real:.8e}")
                vals.append(f"{s_p[r, c].imag:.8e}")
        lines.append(" ".join(vals))
    ts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Fail-closed when RF_DIAGNOSE_ALLOWED_DIR is unset
    monkeypatch.delenv("RF_DIAGNOSE_ALLOWED_DIR", raising=False)
    monkeypatch.delenv("RF_DIAGNOSE_MANIFEST_JSON", raising=False)
    denied = capabilities.tool_response("rf_design_assist", {
        "action": "diagnose", "payload": {"touchstone_path": str(ts_file), "bands": bands},
    }, policy=capabilities.ToolPolicy())
    assert denied["ok"] is False

    # Allowlisted active-trial run
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    diag = capabilities.invoke("rf_design_assist", {
        "action": "diagnose", "payload": {"touchstone_path": "wilk.s3p", "bands": bands},
    })
    assert diag["status"] == "HFSS_DIAGNOSTIC"
    assert diag["port_order"] == ["P1", "P2", "P3"]
    assert math.isclose(diag["hfss_measured"]["worst_norm_margin"], ev_direct["worst_norm_margin"], abs_tol=1e-4)
    assert diag["extrapolated_candidate"]["status"] == "CANDIDATE"
    assert diag["extrapolated_candidate"]["disclaimer"] == "外推预测，未经 HFSS 验证"
    assert len(json.dumps(diag, ensure_ascii=False)) <= 4000

    # Reject traversal, ADS, UNC, and non-R50 files without echoing host path
    for bad_path in ("../secret.s3p", "wilk.s3p:ads", r"\\server\share\x.s3p", "C:/PROGRA~1/x.s3p"):
        r_bad = capabilities.tool_response("rf_design_assist", {
            "action": "diagnose", "payload": {"touchstone_path": bad_path, "bands": bands},
        }, policy=capabilities.ToolPolicy())
        assert r_bad["ok"] is False
        assert str(tmp_path) not in r_bad["error"]["message"]

    bad_r_file = tmp_path / "bad_r.s3p"
    bad_r_file.write_text(ts_file.read_text(encoding="utf-8").replace("R 50", "R 75"), encoding="utf-8")
    r_bad_z = capabilities.tool_response("rf_design_assist", {
        "action": "diagnose", "payload": {"touchstone_path": "bad_r.s3p", "bands": bands},
    }, policy=capabilities.ToolPolicy())
    assert r_bad_z["ok"] is False
    assert "50" in r_bad_z["error"]["message"]


def test_preflight_v082_float_tol_and_connectivity():
    # 1. Float boundary: 0.05 mm overlap with binary half-width trace (width=0.9 mm -> 0.45 offset) must pass without 0.04999999 false reject
    edge_ov = {
        "board_mm": [0.0, 0.0, 30.0, 20.0],
        "traces": [
            {"name": "left", "width_mm": 0.9, "points": [[0.0, 10.0], [10.0, 10.0]]},
            {"name": "right", "width_mm": 0.9, "points": [[11.0, 10.0], [30.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 0.9},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 10.0, "width": 0.9},
        ],
        "resistors": [
            # Ends stop at 9.95 and 11.05? No: 0.45 + 0.45 = 0.9 -> x=[9.95, 11.05] has exact 0.05 mm overlap on each trace
            {"name": "R_edge", "axis": "X", "x0": 9.95, "y0": 9.55, "x1": 11.05, "y1": 10.45},
        ],
    }
    r_edge = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": edge_ov})
    assert r_edge["passed"] is True
    assert r_edge["metrics"]["dc_connected_ports"] is True

    # Overlap < 0.049 mm must still fail with suggested_box on grid
    tiny_ov = {
        **edge_ov,
        "resistors": [{"name": "R_tiny", "axis": "X", "x0": 9.98, "y0": 9.8, "x1": 11.02, "y1": 10.2}],
    }
    r_tiny = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": tiny_ov})
    assert r_tiny["passed"] is False
    min_ov_hints = [h for h in r_tiny["fix_hints"] if h["code"] == "LUMPED_MIN_OVERLAP"]
    assert min_ov_hints and len(min_ov_hints[0]["suggested_fix"]["suggested_box"]) == 4

    # 2. Disconnected open-circuit port (>1.5 mm gap, no bridge) must fail with PORT_DISCONNECTED
    disc = {
        "board_mm": [0.0, 0.0, 30.0, 20.0],
        "traces": [
            {"name": "t1", "width_mm": 1.6, "points": [[0.0, 10.0], [8.0, 10.0]]},
            {"name": "t2", "width_mm": 1.6, "points": [[12.0, 10.0], [30.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 10.0, "width": 1.6},
        ],
    }
    r_disc = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": disc})
    assert r_disc["passed"] is False
    assert any(h["code"] == "PORT_DISCONNECTED" for h in r_disc["fix_hints"])

    # 3. Close EM-coupled gap (0.4 mm <= 1.5 mm) must remain valid with advisory warning
    em_cpl = {
        "board_mm": [0.0, 0.0, 30.0, 20.0],
        "traces": [
            {"name": "t1", "width_mm": 1.6, "points": [[0.0, 10.0], [10.0, 10.0]]},
            {"name": "t2", "width_mm": 1.6, "points": [[10.4, 10.0], [30.0, 10.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 10.0, "width": 1.6},
        ],
    }
    r_em = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": em_cpl})
    assert r_em["passed"] is True
    assert r_em["metrics"]["em_connected_ports"] is True
    assert r_em["metrics"]["dc_connected_ports"] is False
    assert any("DC-isolated" in w for w in r_em["warnings"])


def test_prescreen_v082_optimize_mode():
    elements = [
        {"type": "tline", "n1": "1", "n2": "2", "z0_ohm": 58.0, "elec_deg": 90.0, "f0_ghz": 3.5},
        {"type": "tline", "n1": "1", "n2": "3", "z0_ohm": 70.7, "elec_deg": 90.0, "f0_ghz": 3.5},
        {"type": "resistor", "n1": "2", "n2": "3", "ohm": 180.0},
    ]
    bands = [{
        "name": "pass",
        "band_ghz": [3.2, 3.8],
        "rl_all_ports_max_db": -16.0,
        "s32_max_db": -20.0,
        "ratio_target_db": 0.0,
        "ratio_tol_db": 0.3,
        "phase_target_deg": 0.0,
        "phase_tol_deg": 3.0,
    }]
    res = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "n_ports": 3,
            "start_ghz": 2.0,
            "stop_ghz": 5.5,
            "points": 351,
            "elements": elements,
            "bands": bands,
            "optimize": {
                "vars": [
                    {"element_index": 0, "field": "z0_ohm", "min": 55.0, "max": 85.0, "step": 1.0},
                    {"element_index": 2, "field": "ohm", "min": 60.0, "max": 200.0, "step": 5.0},
                ],
                "max_evals": 40,
            },
        },
    })
    assert res["status"] == "CANDIDATE"
    assert res["disclaimer"] == "电路级预测，未经 HFSS 验证"
    opt = res["optimize_result"]
    assert opt["status"] == "CANDIDATE"
    assert opt["disclaimer"] == "电路级预测，未经 HFSS 验证"
    assert 1 <= opt["evals_used"] <= 40
    assert opt["optimized_worst_norm_margin"] > res["worst_norm_margin"]
    assert opt["optimized_worst_norm_margin"] > 0.0


def test_diagnose_v082_isolation_dips_and_alerts(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))

    # 1. Synthetic 4-port 90-deg branchline with P2<->P3 port swap (arg(S31/S21) = -90 deg instead of +90 deg)
    freqs = np.linspace(2.5, 4.5, 101)
    s4 = np.zeros((len(freqs), 4, 4), dtype=np.complex128)
    s21 = -1j * 0.7071  # -90 deg
    s31 = -0.7071       # 180 deg -> arg(S31/S21) = -90 deg (swapped!)
    iso = 0.03 * (1.0 + 3.0 * np.abs(freqs - 3.5))  # dip at 3.5 GHz
    s4[:, 1, 0] = s4[:, 0, 1] = s21
    s4[:, 2, 0] = s4[:, 0, 2] = s31
    s4[:, 3, 1] = s4[:, 1, 3] = s31
    s4[:, 3, 2] = s4[:, 2, 3] = s21
    s4[:, 3, 0] = s4[:, 0, 3] = iso
    s4[:, 2, 1] = s4[:, 1, 2] = iso

    p_swapped = tmp_path / "swap4.s4p"
    lines = ["# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        vals = [f"{fg:.6f}"]
        for r in range(4):
            for c in range(4):
                vals.extend([f"{s4[fi, r, c].real:.6e}", f"{s4[fi, r, c].imag:.6e}"])
        lines.append(" ".join(vals))
    p_swapped.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bands4 = [{
        "name": "pass", "band_ghz": [3.3, 3.7], "rl_all_ports_max_db": -16.0, "s41_max_db": -18.0,
        "ratio_target_db": 0.0, "ratio_tol_db": 0.5, "phase_target_deg": 90.0, "phase_tol_deg": 5.0,
    }]
    d4 = capabilities.invoke("rf_design_assist", {
        "action": "diagnose", "payload": {"touchstone_path": "swap4.s4p", "bands": bands4},
    })
    assert len(json.dumps(d4, ensure_ascii=False)) <= 4000
    assert d4["hfss_measured"]["observed_dips_s41"]
    assert abs(d4["hfss_measured"]["observed_dips_s41"][0]["freq_ghz"] - 3.5) < 0.05
    assert "arg_s31_over_s21_deg_range" in d4["hfss_measured"]["bands"][0]
    assert any(a["code"] == "PHASE_SIGN_OR_PORT_SWAP" for a in d4["hfss_measured"]["physical_alerts"])

    # 2. Synthetic 3-port unequal divider with inverted split ratio (+3.0 dB vs -3.01 dB) and >10 dB loss alert
    s3 = np.zeros((len(freqs), 3, 3), dtype=np.complex128)
    s3[:, 1, 0] = s3[:, 0, 1] = 0.08
    s3[:, 2, 0] = s3[:, 0, 2] = 0.0566  # +3.005 dB P2:P3 and high loss
    s3[:, 2, 1] = s3[:, 1, 2] = 0.02 * (1.0 + 4.0 * np.abs(freqs - 3.6))
    p_inv3 = tmp_path / "inv3.s3p"
    lines3 = ["# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        vals = [f"{fg:.6f}"]
        for r in range(3):
            for c in range(3):
                vals.extend([f"{s3[fi, r, c].real:.6e}", f"{s3[fi, r, c].imag:.6e}"])
        lines3.append(" ".join(vals))
    p_inv3.write_text("\n".join(lines3) + "\n", encoding="utf-8")

    bands3 = [{
        "name": "pass", "band_ghz": [3.2, 3.8], "rl_all_ports_max_db": -15.0, "s32_max_db": -18.0,
        "ratio_target_db": -3.01, "ratio_tol_db": 0.5, "excess_loss_max_db": 0.6,
    }]
    d3 = capabilities.invoke("rf_design_assist", {
        "action": "diagnose", "payload": {"touchstone_path": "inv3.s3p", "bands": bands3},
    })
    assert d3["hfss_measured"]["observed_dips_s32"]
    alert_codes = {a["code"] for a in d3["hfss_measured"]["physical_alerts"]}
    assert "SPLIT_RATIO_SIGN_INVERTED" in alert_codes
    assert "EXTREME_INSERTION_LOSS" in alert_codes


def _sample_wilkinson_geom() -> dict:
    return {
        "board_mm": [-20.0, -15.0, 20.0, 15.0],
        "traces": [
            {"name": "p1_feed", "width_mm": 1.6, "points": [[-20.0, 0.0], [-6.0, 0.0]]},
            {"name": "arm_top", "width_mm": 0.9, "points": [[-6.0, 0.0], [-6.0, 4.0], [6.0, 4.0], [6.0, 2.5]]},
            {"name": "arm_bot", "width_mm": 0.9, "points": [[-6.0, 0.0], [-6.0, -4.0], [6.0, -4.0], [6.0, -2.5]]},
            {"name": "p2_out", "width_mm": 1.6, "points": [[6.0, 2.5], [20.0, 2.5]]},
            {"name": "p3_out", "width_mm": 1.6, "points": [[6.0, -2.5], [20.0, -2.5]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": -20.0, "y": 0.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 2.5, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 20.0, "y": -2.5, "width": 1.6},
        ],
        "resistors": [
            {"name": "R_iso", "center": [6.0, 0.0], "length_mm": 5.0, "width_mm": 0.8, "resistance_ohm": 100.0, "axis": "Y"},
        ],
    }


def test_prescreen_25d_layout_extraction():
    geom = _sample_wilkinson_geom()
    bands = [{
        "name": "pass", "band_ghz": [3.2, 3.8], "rl_all_ports_max_db": -14.0, "s32_max_db": -15.0,
        "ratio_target_db": -3.01, "ratio_tol_db": 0.6, "excess_loss_max_db": 0.8,
    }]
    out = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {"geometry": geom, "start_ghz": 2.5, "stop_ghz": 4.5, "points": 21, "bands": bands},
    })
    assert out["status"] == "CANDIDATE"
    assert out["mode"] == "layout_25d"
    assert out["disclaimer"] == "电路级预测，未经 HFSS 验证"
    assert out["discontinuity_summary"]["n_tjunctions"] >= 1
    assert out["discontinuity_summary"]["n_bends"] >= 2
    assert out["passivity"]["passive"] is True
    assert out["reciprocity"]["reciprocal"] is True
    assert out["worst_norm_margin"] is not None


def test_calibrate_v090_space_mapping_and_isolation(tmp_path, monkeypatch):
    import json
    import pytest
    import numpy as np
    from rf_agent import layout_circuit_25d

    geom = _sample_wilkinson_geom()
    bands = [{
        "name": "pass", "band_ghz": [3.2, 3.8], "rl_all_ports_max_db": -14.0, "s32_max_db": -15.0,
        "ratio_target_db": -3.01, "ratio_tol_db": 0.6, "excess_loss_max_db": 0.8,
    }]
    sub = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
    net = layout_circuit_25d.extract_layout_network(geom, sub, freq_ref_ghz=3.5)
    freqs = np.linspace(2.5, 4.5, 41)
    s_meas = layout_circuit_25d.solve_25d_s_matrix(
        net, freqs, calib={"length_scale": 1.04, "junction_dl_mm": 0.15, "z0_scale": 1.01, "r_scale": 1.0}
    )

    s3p_path = tmp_path / "cal3.s3p"
    lines = ["# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        vals = [f"{s_meas[fi, r, c].real:.7f} {s_meas[fi, r, c].imag:.7f}" for r in range(3) for c in range(3)]
        lines.append(f"{fg:.6f} " + " ".join(vals))
    s3p_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    outside = tmp_path.parent / "outside_cal.s3p"
    outside.write_text(s3p_path.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    monkeypatch.delenv("RF_DIAGNOSE_MANIFEST_JSON", raising=False)

    with pytest.raises(ValueError):
        capabilities.invoke("rf_design_assist", {
            "action": "calibrate",
            "payload": {"touchstone_path": str(outside), "geometry": geom, "bands": bands},
        })

    cal = capabilities.invoke("rf_design_assist", {
        "action": "calibrate",
        "payload": {"touchstone_path": "cal3.s3p", "geometry": geom, "bands": bands, "substrate": sub},
    })
    assert cal["status"] == "CANDIDATE"
    assert cal["disclaimer"] == "外推预测，未经 HFSS 验证"
    assert cal["surrogate_fit_quality"] in {"GOOD", "MODERATE"}
    assert cal["calibrated_margin_current"] is not None
    assert isinstance(cal["recommended_adjustments"], list)
    assert len(json.dumps(cal, ensure_ascii=False)) <= 4000


def test_v091_kj_accuracy_multiresistor_and_overlap_warning(tmp_path, monkeypatch):
    import numpy as np
    from rf_agent import layout_circuit_25d

    # Two-resistor divider geometry where R1 is intentionally heavily copper-overlapped (exposed_frac < 0.65)
    # and R2 has a wide clear gap and distinct nominal resistance (260 ohm vs 100 ohm).
    geom = {
        "board_mm": [0.0, 0.0, 50.0, 40.0],
        "traces": [
            {"name": "in50", "width_mm": 1.6, "points": [[0.0, 20.0], [10.0, 20.0]]},
            {"name": "a1_u", "width_mm": 1.6, "points": [[10.0, 20.0], [10.0, 21.2], [20.0, 21.2]]},
            {"name": "a1_l", "width_mm": 1.6, "points": [[10.0, 20.0], [10.0, 18.8], [20.0, 18.8]]},
            {"name": "a2_u", "width_mm": 1.6, "points": [[20.0, 21.2], [32.0, 21.2]]},
            {"name": "a2_l", "width_mm": 1.6, "points": [[20.0, 18.8], [32.0, 18.8]]},
            {"name": "out2", "width_mm": 1.6, "points": [[32.0, 21.2], [48.0, 25.0], [50.0, 25.0]]},
            {"name": "out3", "width_mm": 1.6, "points": [[32.0, 18.8], [48.0, 15.0], [50.0, 15.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 20.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 50.0, "y": 25.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 50.0, "y": 15.0, "width": 1.6},
        ],
        "resistors": [
            # Pads occupy [20.4..22.0] and [18.0..19.6], leaving 0.8 mm gap inside 3.6 mm span -> exposed_frac ~ 0.222
            {"name": "R1", "axis": "Y", "x0": 20.2, "y0": 18.2, "x1": 20.6, "y1": 21.8, "ohm": 100.0},
            {"name": "R2", "axis": "Y", "x0": 31.4, "y0": 19.4, "x1": 31.8, "y1": 20.6, "ohm": 260.0},
        ],
    }
    pre = capabilities.invoke("rf_design_assist", {
        "action": "preflight",
        "payload": {
            "board_mm": geom["board_mm"],
            "traces": geom["traces"],
            "ports": geom["ports"],
            "resistors": geom["resistors"],
        },
    })
    assert pre["passed"] is True  # non-blocking warning must not fail preflight
    warn_codes = [w.get("code") for w in pre["warnings"] if isinstance(w, dict)]
    assert "RESISTOR_COPPER_OVERLAP" in warn_codes

    sub = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
    bands = [{"name": "pass", "band_ghz": [3.2, 3.8], "rl_all_ports_max_db": -14.0, "s32_max_db": -16.0}]
    pre25 = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {"geometry": geom, "start_ghz": 2.5, "stop_ghz": 4.5, "points": 11, "bands": bands},
    })
    assert pre25["resistor_overlap_warnings"]
    assert any(w["target"] == "R1" for w in pre25["resistor_overlap_warnings"])

    net = layout_circuit_25d.extract_layout_network(geom, sub, freq_ref_ghz=3.5)
    freqs = np.linspace(2.5, 4.5, 41)
    # Multi-resistor override must not overwrite R2 with R1 when resistor_overrides is provided
    s_distinct = layout_circuit_25d.solve_25d_s_matrix(net, freqs, resistor_overrides={"R1": 100.0, "R2": 260.0})
    s_clobbered = layout_circuit_25d.solve_25d_s_matrix(net, freqs, resistor_overrides={"R1": 100.0, "R2": 100.0})
    assert float(np.max(np.abs(s_distinct - s_clobbered))) > 1e-3

    # Verify calibrate_from_hfss keeps both resistors independent and emits geometry_warnings
    s3p = tmp_path / "dual_res.s3p"
    lines = ["# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        vals = [f"{s_distinct[fi, r, c].real:.7f} {s_distinct[fi, r, c].imag:.7f}" for r in range(3) for c in range(3)]
        lines.append(f"{fg:.6f} " + " ".join(vals))
    s3p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    monkeypatch.delenv("RF_DIAGNOSE_MANIFEST_JSON", raising=False)
    cal = capabilities.invoke("rf_design_assist", {
        "action": "calibrate",
        "payload": {"touchstone_path": "dual_res.s3p", "geometry": geom, "bands": bands, "substrate": sub},
    })
    assert cal["geometry_warnings"]
    for adj in cal.get("recommended_adjustments") or []:
        if adj.get("resistor") == "R2":
            assert adj["current_ohm"] == 260.0


def test_v092_prescreen_25d_builtin_optimize():
    # Detuned 3.5 GHz Wilkinson geometry (branches intentionally lengthened + off-impedance)
    sub = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
    geom = {
        "board_mm": [0.0, 0.0, 46.0, 30.0],
        "traces": [
            {"name": "p1_lead", "width_mm": 1.6, "points": [[0.0, 15.0], [10.0, 15.0]]},
            {"name": "arm_up", "width_mm": 0.5, "points": [[10.0, 15.0], [10.0, 22.0], [28.0, 22.0], [28.0, 18.0]]},
            {"name": "arm_dn", "width_mm": 0.5, "points": [[10.0, 15.0], [10.0, 8.0], [28.0, 8.0], [28.0, 12.0]]},
            {"name": "p2_lead", "width_mm": 1.6, "points": [[28.0, 18.0], [46.0, 18.0]]},
            {"name": "p3_lead", "width_mm": 1.6, "points": [[28.0, 12.0], [46.0, 12.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 15.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 46.0, "y": 18.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 46.0, "y": 12.0, "width": 1.6},
        ],
        "resistors": [
            {"name": "Riso", "axis": "Y", "x0": 27.7, "y0": 11.7, "x1": 28.3, "y1": 18.3, "ohm": 70.0},
        ],
    }
    bands = [{
        "name": "pass",
        "band_ghz": [3.2, 3.8],
        "rl_all_ports_max_db": -16.0,
        "s32_max_db": -20.0,
        "ratio_target_db": 0.0,
        "ratio_tol_db": 0.3,
    }]
    res = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "geometry": geom,
            "substrate": sub,
            "start_ghz": 2.8,
            "stop_ghz": 4.2,
            "points": 41,
            "bands": bands,
            "optimize": {"max_evals": 35},
        },
    })
    assert res["status"] == "CANDIDATE"
    assert "电路级预测，未经 HFSS 验证" in res["disclaimer"]
    assert len(json.dumps(res, ensure_ascii=False)) <= 4000
    opt = res["optimize_result"]
    assert opt["status"] == "CANDIDATE"
    assert "电路级预测，未经 HFSS 验证" in opt["disclaimer"]
    assert opt["evals_used"] <= 35
    assert opt["optimized_worst_norm_margin"] > res["worst_norm_margin"]
    for adj in opt["recommended_adjustments"]:
        if "suggested_width_mm" in adj:
            assert round(adj["suggested_width_mm"] * 10.0) == pytest.approx(adj["suggested_width_mm"] * 10.0, abs=1e-6)


def test_v092_multibranch_and_dualband_optimize_and_calibrate(tmp_path, monkeypatch):
    # Asymmetric unequal/dual-band 3-port layout with 4 distinct core traces + 2 resistors
    sub = {"er": 3.66, "tand": 0.0037, "h_mm": 0.762, "copper_mm": 0.035}
    geom = {
        "board_mm": [0.0, 0.0, 60.0, 45.0],
        "traces": [
            {"name": "feed", "width_mm": 1.6, "points": [[0.0, 22.0], [10.0, 22.0]]},
            {"name": "arm_p2_a", "width_mm": 0.6, "points": [[10.0, 22.0], [10.0, 32.0], [26.0, 32.0]]},
            {"name": "arm_p2_b", "width_mm": 0.9, "points": [[26.0, 32.0], [42.0, 32.0], [42.0, 25.0]]},
            {"name": "arm_p3_a", "width_mm": 1.2, "points": [[10.0, 22.0], [10.0, 12.0], [26.0, 12.0]]},
            {"name": "arm_p3_b", "width_mm": 1.4, "points": [[26.0, 12.0], [42.0, 12.0], [42.0, 19.0]]},
            {"name": "p2_lead", "width_mm": 1.6, "points": [[42.0, 25.0], [60.0, 25.0]]},
            {"name": "p3_lead", "width_mm": 1.6, "points": [[42.0, 19.0], [60.0, 19.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 22.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 60.0, "y": 25.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": 60.0, "y": 19.0, "width": 1.6},
        ],
        "resistors": [
            {"name": "R1", "axis": "Y", "x0": 25.7, "y0": 11.7, "x1": 26.3, "y1": 32.3, "ohm": 110.0},
            {"name": "R2", "axis": "Y", "x0": 41.7, "y0": 18.7, "x1": 42.3, "y1": 25.3, "ohm": 240.0},
        ],
    }
    bands = [
        {"name": "low", "band_ghz": [2.4, 2.5], "rl_all_ports_max_db": -15.0, "s32_max_db": -18.0, "ratio_target_db": -3.01, "ratio_tol_db": 0.5},
        {"name": "high", "band_ghz": [5.15, 5.35], "rl_all_ports_max_db": -15.0, "s32_max_db": -18.0, "ratio_target_db": -3.01, "ratio_tol_db": 0.5},
    ]
    res = capabilities.invoke("rf_design_assist", {
        "action": "prescreen",
        "payload": {
            "geometry": geom,
            "substrate": sub,
            "start_ghz": 2.0,
            "stop_ghz": 6.0,
            "points": 41,
            "bands": bands,
            "optimize": True,
        },
    })
    assert res["optimize_result"]["tuned_groups_count"] >= 4
    assert set(res["optimize_result"]["optimized_band_margins"]) == {"low", "high"}

    # Verify calibrate returns per-band calibrated margins
    freqs = np.linspace(2.0, 6.0, 41)
    net = layout_circuit_25d.extract_layout_network(geom, sub)
    s_ref = layout_circuit_25d.solve_25d_s_matrix(net, freqs)
    s3p = tmp_path / "dual_band.s3p"
    lines = ["# GHz S RI R 50"]
    for fi, fg in enumerate(freqs):
        vals = [f"{s_ref[fi, r, c].real:.7f} {s_ref[fi, r, c].imag:.7f}" for r in range(3) for c in range(3)]
        lines.append(f"{fg:.6f} " + " ".join(vals))
    s3p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    monkeypatch.delenv("RF_DIAGNOSE_MANIFEST_JSON", raising=False)
    cal = capabilities.invoke("rf_design_assist", {
        "action": "calibrate",
        "payload": {"touchstone_path": "dual_band.s3p", "geometry": geom, "bands": bands, "substrate": sub},
    })
    assert "外推预测，未经 HFSS 验证" in cal["disclaimer"]
    assert set(cal["calibrated_band_margins"]) == {"low", "high"}
    assert len(json.dumps(cal, ensure_ascii=False)) <= 4000
