"""Tests for P1-1 (v0.9.3): Tool 1-22 compression, archive-mode field export, and stagnation auto-linkage."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from rf_agent import capabilities, field_job, general_rf_tools, m1_m4_tools, m3_coopt_and_routing
from rf_agent.physics_reduction import (
    _COLD_OR_VERBOSE_TOOL_KEYS,
    compile_first_principle_symptom_vector,
    compress_physics_reduction,
)


def _check_no_neg_zero(obj):
    if isinstance(obj, float) and obj == 0.0:
        assert math.copysign(1.0, obj) > 0.0
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_no_neg_zero(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_no_neg_zero(v)


def _make_detuned_2port_ts():
    freqs = np.linspace(3.0, 4.0, 101)
    # Center resonance shifted down to 3.30 GHz instead of 3.50 GHz
    s21 = 0.85 / (1.0 + 1j * 18.0 * (freqs - 3.30))
    s11 = np.sqrt(np.clip(0.95 - np.abs(s21) ** 2, 0.01, 0.98)) * np.exp(-1j * 1.4 * freqs)
    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 1] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    return {"n_ports": 2, "freqs_ghz": freqs, "S": s_mat, "z0_ohm": 50.0}


def test_tool1_22_symptom_to_action_and_compression():
    ts = _make_detuned_2port_ts()
    raw = compile_first_principle_symptom_vector(ts, target_band_ghz=(3.4, 3.6), f0_ghz=3.5, s11_limit_db=-10.0)
    assert raw["symptom_to_action"]
    assert all({"id", "tools", "sev", "dir", "symptom", "action"} <= set(row.keys()) for row in raw["symptom_to_action"])

    comp = compress_physics_reduction(raw, keep_raw=False)
    for k in _COLD_OR_VERBOSE_TOOL_KEYS:
        assert k not in comp
    assert comp["circuit_level_prediction_unverified_by_hfss"] is True
    assert comp["compressed_summary"]
    assert comp["compression_stats"]["compressed_bytes"] < comp["compression_stats"]["orig_raw_bytes"]
    assert comp["compression_stats"]["reduction_ratio"] > 0.25
    assert comp["compression_stats"]["collapsed_count"] == len(_COLD_OR_VERBOSE_TOOL_KEYS)
    _check_no_neg_zero(comp)

    raw_kept = compress_physics_reduction(raw, keep_raw=True)
    assert "cma" in raw_kept and "vector_fitting" in raw_kept and "rollett_stability" in raw_kept
    assert raw_kept["compression_stats"]["raw_tools_retained"] is True


def test_blind_cases_compression_ratios_and_raw_toggle():
    for cid, dev in (
        ("case_g", "wilkinson_1to4_wideband_v4"),
        ("case_a", "mmw_28g_siw_bpf_v4"),
        ("case_e", "paper_alazemi_jmw2025_triband_blc_v4"),
    ):
        arch = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / cid
        if not (arch / "evidence.json").is_file():
            continue
        pr_comp = capabilities.invoke("rf_m1_physics_reduce", {"device_id": dev, "archive_dir": str(arch)})
        stats = pr_comp["compression_stats"]
        assert stats["compressed_bytes"] < stats["orig_raw_bytes"]
        assert stats["reduction_ratio"] >= 0.35
        assert len(pr_comp["symptom_to_action"]) <= 4
        assert "vector_fitting" not in pr_comp and "rollett_stability" not in pr_comp

        pr_raw = capabilities.invoke(
            "rf_m1_physics_reduce",
            {"device_id": dev, "archive_dir": str(arch), "include_raw_tools": True},
        )
        assert "vector_fitting" in pr_raw and "cma" in pr_raw


def test_field_export_archive_mode_and_current_path_diagnosis(tmp_path, monkeypatch):
    monkeypatch.setattr(m1_m4_tools, "ROOT", tmp_path)
    monkeypatch.setattr(field_job, "ROOT", tmp_path)
    arch = tmp_path / "runs" / "rf_agent" / "trial_x"
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "preflight.json").write_text(
        json.dumps(
            {
                "board_mm": [0.0, 0.0, 20.0, 10.0],
                "ports": {"P1": {"x_mm": 0.0, "y_mm": 5.0, "axis": "X", "sheet_bounds_mm": [0, 4, -0.5, 0, 6, 0.035]}},
            }
        ),
        encoding="utf-8",
    )
    pts = field_job.auto_generate_probe_points(arch, max_points=10)
    assert len(pts) >= 5 and all(len(p) == 3 for p in pts)

    # Read-only policy must reject rf_field_export
    base_args = {
        "archive_dir": str(arch),
        "request_id": "req_arch_01",
        "quantity": "Jsurf",
        "solution": "Setup1 : LastAdaptive",
        "frequency_ghz": 3.8,
        "excitation": "P1:1",
        "component": "x",
    }
    with pytest.raises(capabilities.ToolError):
        capabilities.invoke("rf_field_export", base_args, policy=capabilities.ToolPolicy())

    # Providing both run_id and archive_dir must be rejected
    with pytest.raises((ValueError, capabilities.ToolError)):
        capabilities.invoke(
            "rf_field_export",
            {**base_args, "run_id": "j_" + "0" * 18},
            policy=capabilities.ToolPolicy(scope="fix", solve_budget=0),
        )

    calls = []

    def _fake_submit(kind, payload, **kw):
        calls.append((kind, payload, kw))
        return {"id": "j_" + "a" * 18, "kind": kind, "state": "queued"}

    monkeypatch.setattr(capabilities.jobs, "submit_job", _fake_submit)
    monkeypatch.setattr(capabilities, "_job_output", lambda job, **kw: job)
    res = capabilities.invoke(
        "rf_field_export",
        base_args,
        policy=capabilities.ToolPolicy(scope="fix", solve_budget=0),
    )
    assert res["kind"] == "field_export"
    assert calls[0][1]["archive_dir"] == str(arch.resolve())
    assert calls[0][2]["tool_budget"][-1] == 0


def test_real_hfss_jsurf_pair_current_path_diagnosis_if_present():
    repo_root = Path(__file__).resolve().parent.parent
    d3 = repo_root / "runs" / "rf_agent" / "p1_1_field_verify" / "t5_r3_jsurf"
    d4 = repo_root / "runs" / "rf_agent" / "p1_1_field_verify" / "t5_r4_jsurf"
    if not ((d3 / "field_samples.json").is_file() and (d4 / "field_samples.json").is_file()):
        pytest.skip("Real HFSS Jsurf verify archives not present")
    cmp_out = capabilities.invoke(
        "rf_field_compare",
        {"archive_dir": str(d3), "compare_dir": str(d4), "limit": 8},
        policy=capabilities.ToolPolicy(),
    )
    assert cmp_out["status"] == "DIAGNOSTIC_ONLY"
    assert cmp_out["count"] == 25
    diag = cmp_out["current_path_diagnosis"]
    assert diag["diagnostic_only"] is True
    assert diag["nonzero_samples"] == 25
    assert diag["peak_magnitude"] > 0.0
    assert diag["shift_pattern"] in {
        "current_redistribution_increased",
        "current_redistribution_reduced",
        "phase_shift_dominant",
        "minimal_change",
    }


def _make_dummy_saved_field_dir(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.aedt").write_text("dummy", encoding="utf-8")
    (d / f"{name}.aedtresults").mkdir(exist_ok=True)
    (d / "spec.json").write_text(json.dumps({"meta": {"center_ghz": 3.8}}), encoding="utf-8")
    (d / "preflight.json").write_text(
        json.dumps({"board_mm": [0, 0, 20, 10], "ports": {"P1": {"x_mm": 0.0, "y_mm": 5.0, "axis": "X"}}}),
        encoding="utf-8",
    )
    return d


def test_stagnation_linkage_transitions_and_touchstone_diagnose_trigger(tmp_path, monkeypatch):
    # Case A/B/C in build_stagnation_field_linkage
    d1 = _make_dummy_saved_field_dir(tmp_path, "r1")
    d2 = _make_dummy_saved_field_dir(tmp_path, "r2")

    link_export = m3_coopt_and_routing.build_stagnation_field_linkage(d1, d2)
    assert link_export["field_status"] == "NEEDS_EXPORT_WITH_SAVED_FIELDS"
    assert link_export["recommended_field_tool"] == "rf_field_export"
    assert link_export["cost_solves"] == 0
    assert len(link_export["export_requests"]) == 2

    (d1 / "field_samples.json").write_text("{}", encoding="utf-8")
    (d2 / "field_samples.json").write_text("{}", encoding="utf-8")
    link_cmp = m3_coopt_and_routing.build_stagnation_field_linkage(d1, d2)
    assert link_cmp["field_status"] == "READY_TO_COMPARE"
    assert link_cmp["recommended_field_tool"] == "rf_field_compare"

    link_missing = m3_coopt_and_routing.build_stagnation_field_linkage(tmp_path / "no1", tmp_path / "no2")
    assert link_missing["field_status"] == "SAVED_FIELDS_UNAVAILABLE"
    assert link_missing["recommended_field_tool"] == "rf_m1_physics_reduce"

    # build_rf_task_plan_loop escalation with real .aedtresults dirs (prior to field_samples.json)
    d3 = _make_dummy_saved_field_dir(tmp_path, "r3")
    d4 = _make_dummy_saved_field_dir(tmp_path, "r4")
    stag = m3_coopt_and_routing.build_rf_task_plan_loop(
        m1_result={
            "device_id": "wilkinson_1to4_wideband_v4",
            "archive_dir": str(d3),
            "model_validity": {"status": "PASS"},
            "physical_consistency": {"status": "PASS"},
            "spec_compliance": {"status": "FAIL", "pvs": 0.4, "failing_metrics": ["wideband_min_iso_db"]},
        },
        physics_reduction={"dissipation_svd": {"lossiest_mode": "odd"}, "warm_start_length_scale_hint": 1.0},
        m2_diagnosis={
            "hypotheses": [{"hypothesis_id": "H1", "mechanism": "m", "suspected_parameters": ["r1_ohm"], "summary": "s"}],
            "deterministic_verification": [],
            "archive_comparisons": [
                {"comparison_id": "C1", "trial_name": "r3", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.40, "delta_pvs": 0.01, "is_single_variable": True, "trial_archive_dir": str(d3)},
                {"comparison_id": "C2", "trial_name": "r4", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.405, "delta_pvs": 0.005, "is_single_variable": True, "trial_archive_dir": str(d4)},
            ],
            "m4_routing": {},
        },
        solve_budget=5,
        solves_used=2,
    )
    assert stag["loop"]["stagnation_detected"] is True
    assert stag["loop"]["recommended_tool"] == "rf_field_export"
    assert stag["loop"]["stagnation_field_linkage"]["field_status"] == "NEEDS_EXPORT_WITH_SAVED_FIELDS"
    assert any(s.get("step_id") == "S2_FIELD_CURRENT_DIAGNOSIS" and s.get("cost_solves") == 0 for s in stag["plan"]["steps"])

    # general_rf_tools.touchstone_diagnose 2-round stagnation trigger <= 4000 chars
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    monkeypatch.delenv("RF_DIAGNOSE_MANIFEST_JSON", raising=False)
    ts_path = d4 / "native.s2p"
    lines = ["# GHZ S MA R 50"]
    for f in np.linspace(3.0, 4.0, 21):
        lines.append(f"{f:.4f} 0.5 0.0 0.7 0.0 0.7 0.0 0.5 0.0")
    ts_path.write_text("\n".join(lines), encoding="utf-8")

    diag = general_rf_tools.touchstone_diagnose(
        {
            "touchstone_path": str(ts_path),
            "archive_dir": str(d4),
            "baseline_archive_dir": str(d3),
            "recent_margins": [-2.0, -1.995, -1.99],
            "bands": [{"name": "B1", "band_ghz": [3.4, 3.6], "max_rl_db": -15.0}],
        }
    )
    trig = diag.get("stagnation_field_trigger")
    assert trig is not None and trig["stagnation_detected"] is True
    assert trig["recommended_tool"] == "rf_field_export"
    assert len(json.dumps(diag, ensure_ascii=False)) <= 4000
