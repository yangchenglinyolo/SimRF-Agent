"""Unit and archive tests for physical evidence reliability verification."""

from pathlib import Path
import numpy as np
import pytest

from rf_agent.evidence_reliability import (
    ROOT,
    audit_six_device_baselines,
    check_physical_validity,
    compare_sparam_reliability,
    parse_touchstone,
)


def _require_paths(*rels: str) -> None:
    missing = [r for r in rels if not (ROOT / r).exists()]
    if missing:
        pytest.skip(f"Local HFSS archive absent in lightweight checkout: {missing[0]}")


def test_parse_touchstone_s2p_s3p_s4p():
    _require_paths(
        "runs/rf_agent/passive-designs-20261126/open_match/native.s2p",
        "runs/rf_agent/wilkinson/wk_3p5_native_02/divider_acceptance.s3p",
        "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p",
    )
    s2 = parse_touchstone(ROOT / "runs/rf_agent/passive-designs-20261126/open_match/native.s2p")
    s3 = parse_touchstone(ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_02/divider_acceptance.s3p")
    s4 = parse_touchstone(ROOT / "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p")
    assert s2["n_ports"] == 2 and s2["S"].shape == (301, 2, 2)
    assert s3["n_ports"] == 3 and s3["S"].shape == (51, 3, 3)
    assert s4["n_ports"] == 4 and s4["S"].shape == (161, 4, 4)
    assert s4["port_names"] == ["P1", "P2", "P3", "P4"]


def test_physical_validity_pass_and_fail():
    _require_paths("runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p")
    s4 = parse_touchstone(ROOT / "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p")
    ok = check_physical_validity(s4)
    assert ok["valid"] is True
    assert ok["passivity_passed"] is True
    assert ok["reciprocity_passed"] is True

    bad_ts = dict(s4, S=s4["S"].copy())
    bad_ts["S"][0, 0, 0] = 1.5 + 0j
    bad = check_physical_validity(bad_ts)
    assert bad["valid"] is False
    assert bad["passivity_passed"] is False


def test_deep_null_separation_and_grid_alignment():
    # Construct two synthetic 2-port sweeps with a deep null around -35 dB and slightly shifted grid
    f_ref = np.linspace(3.1, 3.9, 161)
    f_cand = np.linspace(3.1, 3.9, 41)  # subset every 4th point

    def make_s(freqs, f_null):
        s = np.zeros((len(freqs), 2, 2), dtype=np.complex128)
        # Linear magnitude has tiny slope near zero crossing -> deep dB null
        s[:, 0, 0] = 0.01 * np.exp(1j * 0.1) + 0.3 * (freqs - f_null)
        s[:, 1, 0] = 0.9 * np.exp(-1j * freqs)
        s[:, 0, 1] = s[:, 1, 0]
        s[:, 1, 1] = s[:, 0, 0]
        return s

    ref_ts = {"n_ports": 2, "freqs_ghz": f_ref, "S": make_s(f_ref, 3.50), "path": "ref.s2p"}
    cand_ts = {"n_ports": 2, "freqs_ghz": f_cand, "S": make_s(f_cand, 3.52), "path": "cand.s2p"}

    comp = compare_sparam_reliability(ref_ts, cand_ts, band_ghz=(3.1, 3.9), null_threshold_db=-20.0)
    assert comp["common_points"] == 41
    s11 = comp["channels"]["S11"]
    assert s11["has_deep_null"] is True
    # Linear magnitude shift is 0.3 * 0.02 = 0.006, whereas raw dB diff inside null is much larger
    assert s11["max_linear_mag_diff"] < 0.01
    assert s11["max_db_diff_all"] > 5.0
    assert abs(s11["deep_null"]["delta_f_null_ghz"] - 0.02) < 1e-6


def test_branchline_archived_replay_determinism():
    _require_paths(
        "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p",
        "runs/rf_agent/j_06ed91e6eb4a4673b9_r1/coupler.s4p",
    )
    ref = parse_touchstone(ROOT / "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p")
    rep = parse_touchstone(ROOT / "runs/rf_agent/j_06ed91e6eb4a4673b9_r1/coupler.s4p")
    comp = compare_sparam_reliability(ref, rep, band_ghz=(3.1, 3.9))
    assert comp["common_points"] == 161
    assert comp["max_complex_diff"] == pytest.approx(0.0, abs=1e-12)


def test_six_device_baseline_audit_passes():
    _require_paths(
        "runs/rf_agent/j_e03ff90e88c047d89f_r1/coupler.s4p",
        "runs/rf_agent/wilkinson/wk_3p5_native_02/divider_acceptance.s3p",
        "runs/rf_agent/passive-designs-20261126/open_match/native.s2p",
    )
    report = audit_six_device_baselines(output_dir=None)
    assert report["all_archived_solves_converged_and_valid"] is True
    assert len(report["devices"]) == 7  # 6 families including both open & short stubs


def test_six_family_tolerance_report_and_s1_archive():
    import json

    _require_paths(
        "runs/rf_agent/reliability_20261130/six_family_tolerance_report.json",
        "audit/s1_preliminary_audit_20261124/ARCHIVE_MANIFEST.json",
    )
    tol_path = ROOT / "runs/rf_agent/reliability_20261130/six_family_tolerance_report.json"
    data = json.loads(tol_path.read_text(encoding="utf-8-sig"))
    assert set(data["families"]) == {
        "branchline",
        "wilkinson",
        "stub_matching",
        "two_section_transformer",
        "stepped_impedance_lpf",
        "parallel_coupled_bpf",
    }
    for fam in data["families"].values():
        tc = fam["tight_convergence"]
        assert tc["converged"] is True
        assert 0 <= tc["delta_s"] <= tc["target"] <= 0.005
        assert tc["consecutive"] >= 2
        assert Path(fam["tight_model"]).is_file()
        assert Path(fam["tight_touchstone"]).is_file()

    # Verify S1 preliminary archive integrity manifest
    s1_manifest = json.loads(
        (ROOT / "audit/s1_preliminary_audit_20261124/ARCHIVE_MANIFEST.json").read_text(encoding="utf-8-sig")
    )
    assert s1_manifest["counts"] == {"prompts": 45, "responses": 45, "rubrics": 9}
    assert (ROOT / "audit/s1_preliminary_audit_20261124/s1_audit/S1_PRELIMINARY_EXPERIMENT_AUDIT.md").is_file()
