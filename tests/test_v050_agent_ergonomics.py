"""Unit & integration tests for RF-Agent v0.5.0 agent-ergonomics and safety upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from rf_agent import capabilities, jobs, m1_m4_tools, stage_gates, staged_build
from rf_agent.tool_policy import ToolPolicy
from scripts import agent_version


CONVERGED_PROP = """Setup : Setup1
Number of Passes
Completed : 8
Maximum   : 20
Criterion : Max Mag. Delta S
Target    : 0.02
Current   : 0.0085
Target Consecutive Passes  : 2
Current Consecutive Passes : 2
Converged : Yes
"""


def _write_s2p_line(path: Path, freqs_ghz: np.ndarray, *, zc: float = 50.0, er_eff: float = 3.0, length_mm: float = 20.0) -> Path:
    z0 = 50.0
    lines = ["# GHz S RI R 50", "! Port[1] = P1", "! Port[2] = P2"]
    for f in freqs_ghz:
        beta = 2.0 * math.pi * float(f) * math.sqrt(er_eff) / stage_gates.C0_MM_GHZ
        bl = beta * length_mm
        c = math.cos(bl)
        s = math.sin(bl)
        a = complex(c, 0.0)
        b = complex(0.0, zc * s)
        c_mat = complex(0.0, s / zc)
        d = complex(c, 0.0)
        denom = a + b / z0 + c_mat * z0 + d
        s11 = (a + b / z0 - c_mat * z0 - d) / denom
        s21 = 2.0 / denom
        lines.append(
            f"{float(f):.6g} {s11.real:.12g} {s11.imag:.12g} "
            f"{s21.real:.12g} {s21.imag:.12g} "
            f"{s21.real:.12g} {s21.imag:.12g} "
            f"{s11.real:.12g} {s11.imag:.12g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _write_array_s2p(path: Path, freqs_ghz: np.ndarray, *, s11_mag: float, s21_phase_rad: float, s21_mag: float) -> Path:
    lines = ["# GHz S RI R 50", "! Port[1] = P1", "! Port[2] = P2"]
    s11 = complex(s11_mag, 0.0)
    s21 = complex(s21_mag * math.cos(s21_phase_rad), s21_mag * math.sin(s21_phase_rad))
    for f in freqs_ghz:
        lines.append(
            f"{float(f):.6g} {s11.real:.12g} {s11.imag:.12g} "
            f"{s21.real:.12g} {s21.imag:.12g} "
            f"{s21.real:.12g} {s21.imag:.12g} "
            f"{s11.real:.12g} {s11.imag:.12g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_generic_m1_validity_gate_custom_spec_pass_fail_and_abstention(tmp_path: Path) -> None:
    from rf_agent.evidence_reliability import sha256_file

    arch = tmp_path / "line_50"
    arch.mkdir(parents=True, exist_ok=True)
    aedt = arch / "line50.aedt"
    ts = arch / "line50.s2p"
    aedt.write_text("$begin 'AnsoftProject'\n", encoding="ascii")
    (arch / "convergence.prop").write_text(CONVERGED_PROP, encoding="ascii")
    freqs = np.round(np.arange(2.0, 4.001, 0.2), 4)
    _write_s2p_line(ts, freqs, zc=50.5, er_eff=3.0, length_mm=18.0)

    # Without evidence.json: sha256_integrity is UNKNOWN, spec_compliance is UNKNOWN (never PASS)
    bare_res = m1_m4_tools.m1_validity_gate(archive_dir=arch, require_3d_audit=False)
    assert bare_res["model_validity"]["checks"]["convergence_gate"] == "PASS"
    assert bare_res["model_validity"]["checks"]["sha256_integrity"] == "UNKNOWN"
    assert bare_res["spec_compliance"]["status"] == "UNKNOWN"
    assert bare_res["gate_verdict"] == "INVALID_UNKNOWN"

    # With evidence.json SHA-256 recorded: model_validity PASS + physical_consistency PASS
    (arch / "evidence.json").write_text(
        json.dumps({
            "model_path": str(aedt),
            "touchstone_path": str(ts),
            "model_sha256": sha256_file(aedt),
            "touchstone_sha256": sha256_file(ts),
        }),
        encoding="utf-8",
    )

    # 1. Omitted device_id and custom_spec -> strict abstention UNKNOWN (never PASS)
    unknown_res = m1_m4_tools.m1_validity_gate(archive_dir=arch, require_3d_audit=False)
    assert unknown_res["device_id"] is None
    assert unknown_res["model_validity"]["status"] == "PASS"
    assert unknown_res["physical_consistency"]["status"] == "PASS"
    assert unknown_res["spec_compliance"]["status"] == "UNKNOWN"
    assert unknown_res["gate_verdict"] == "VALID_SPEC_UNKNOWN"
    assert unknown_res["ready_for_acceptance"] is False

    # 2. Passing custom_spec -> VALID_PASS_UNAUDITED + derived
    pass_spec = staged_build.line_gate([3.0, 3.8], 3.5, 18.0, 4.5, target_ohm=50.0, return_loss_db=20.0, z0_tolerance_pct=5.0)
    pass_res = m1_m4_tools.m1_validity_gate(archive_dir=arch, custom_spec=pass_spec, require_3d_audit=False)
    assert pass_res["spec_compliance"]["status"] == "PASS"
    assert pass_res["spec_compliance"]["pvs"] == 1.0
    assert pass_res["gate_verdict"] == "VALID_PASS_UNAUDITED"
    assert abs(pass_res["spec_compliance"]["derived"]["z0_ohm_median"] - 50.5) < 0.1
    assert any(f["fact_id"] and f["layer"] == "spec_compliance" for f in pass_res["evidence_facts"])

    # 3. Tight failing custom_spec -> VALID_FAIL_UNAUDITED
    fail_spec = staged_build.line_gate([3.0, 3.8], 3.5, 18.0, 4.5, target_ohm=70.0, return_loss_db=20.0, z0_tolerance_pct=2.0)
    fail_res = m1_m4_tools.m1_validity_gate(archive_dir=arch, custom_spec=fail_spec, require_3d_audit=False)
    assert fail_res["spec_compliance"]["status"] == "FAIL"
    assert "line_z0_ohm" in fail_res["spec_compliance"]["failing_metrics"]
    assert fail_res["gate_verdict"] == "VALID_FAIL_UNAUDITED"


def test_array_stage_gates_mutual_coupling_and_active_reflection(tmp_path: Path) -> None:
    freqs = np.array([2.4, 2.45, 2.5])
    # S11 = 0.05 (-26 dB), S21 = 0.14 in-phase (-17.08 dB) -> broadside active_gamma = 0.05 + 0.14 = 0.19 (-14.42 dB)
    ts_pass_path = _write_array_s2p(tmp_path / "arr_pass.s2p", freqs, s11_mag=0.05, s21_phase_rad=0.0, s21_mag=0.14)
    from rf_agent.evidence_reliability import parse_touchstone

    ts_pass = parse_touchstone(ts_pass_path)
    gate = staged_build.antenna_array_gate([2.4, 2.5], [1, 2], return_loss_db=10.0, mutual_coupling_db=15.0, active_reflection_db=10.0)
    res_ok = stage_gates.evaluate_gate(ts_pass, gate)
    assert res_ok["passed"] is True

    # Constructive active reflection failure: S11 = 0.1 (-20 dB), S21 = 0.30 (-10.46 dB) -> |S11+S21| = 0.40 (-7.96 dB > -10 dB)
    ts_bad_path = _write_array_s2p(tmp_path / "arr_bad.s2p", freqs, s11_mag=0.10, s21_phase_rad=0.0, s21_mag=0.30)
    ts_bad = parse_touchstone(ts_bad_path)
    res_bad = stage_gates.evaluate_gate(ts_bad, gate)
    assert res_bad["passed"] is False
    by_metric = {c["metric"]: c for c in res_bad["checks"]}
    assert by_metric["reflection_db"]["passed"] is True
    assert by_metric["mutual_coupling_db"]["passed"] is False
    assert by_metric["active_reflection_db"]["passed"] is False

    # Out-of-phase scan (180 deg) cancels mutual coupling at active_gamma = 0.10 - 0.30 = -0.20 (-13.98 dB <= -10 dB)
    steered_gate = {
        "band_ghz": [2.4, 2.5],
        "checks": [{"metric": "active_reflection_db", "ports": [1, 2], "phases_deg": [0.0, 180.0], "max": -10.0}],
    }
    assert stage_gates.evaluate_gate(ts_bad, steered_gate)["passed"] is True


def test_staged_derived_from_handoff_provenance_and_agent_version(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base = repo / "plans"
    line_dir = repo / "ext_line"
    line_dir.mkdir(parents=True, exist_ok=True)
    (line_dir / "line50.aedt").write_text("$begin 'AnsoftProject'\n", encoding="ascii")
    (line_dir / "convergence.prop").write_text(CONVERGED_PROP, encoding="ascii")
    freqs = np.round(np.arange(2.0, 4.001, 0.2), 4)
    ts_line = _write_s2p_line(line_dir / "line50.s2p", freqs, zc=50.0, er_eff=3.24, length_mm=18.0)

    unit_dir = repo / "ext_unit"
    unit_dir.mkdir(parents=True, exist_ok=True)
    (unit_dir / "unit.aedt").write_text("$begin 'AnsoftProject'\n", encoding="ascii")
    (unit_dir / "convergence.prop").write_text(CONVERGED_PROP, encoding="ascii")
    ts_unit = _write_s2p_line(unit_dir / "unit.s2p", freqs, zc=50.0, er_eff=3.24, length_mm=18.0)

    line_gate = staged_build.line_gate([3.0, 3.8], 3.5, 18.0, 4.5, target_ohm=50.0)
    unit_gate = staged_build.through_gate([3.0, 3.8], return_loss_db=15.0, insertion_loss_db=1.0)
    spec = {
        "title": "Handoff provenance demo",
        "solve_budget": 4,
        "stages": [
            {"id": "line50", "kind": "line", "gate": line_gate},
            {"id": "unit", "kind": "unit", "requires": ["line50"], "gate": unit_gate},
        ],
    }
    staged_build.create_plan("prov_demo", spec, base=base)
    rep1 = staged_build.register_external(
        "prov_demo", "line50",
        str(line_dir / "line50.aedt"), str(ts_line), str(line_dir / "convergence.prop"),
        base=base, root=repo,
    )
    assert rep1["state"] == "passed"
    ho = staged_build.handoff("prov_demo", "line50", base=base)
    lam_g = ho["derived"]["guided_wavelength_mm"]

    # Wrong derived_from value rejected before gating
    with pytest.raises(ValueError, match="derived_from mismatch"):
        staged_build.register_external(
            "prov_demo", "unit",
            str(unit_dir / "unit.aedt"), str(ts_unit), str(unit_dir / "convergence.prop"),
            structural_change=["Quarter-wave section"],
            change_rationale="Consume measured guided wavelength",
            derived_from=[{"stage": "line50", "key": "guided_wavelength_mm", "value_used": lam_g * 1.5, "tol_pct": 2.0}],
            base=base, root=repo,
        )

    # Matching derived_from passes and gets written to JSONL + DESIGN_CHANGELOG.md with agent_version
    rep2 = staged_build.register_external(
        "prov_demo", "unit",
        str(unit_dir / "unit.aedt"), str(ts_unit), str(unit_dir / "convergence.prop"),
        structural_change=["Quarter-wave unit"],
        change_rationale="Derived directly from passed line50 guided_wavelength_mm",
        derived_from=[{"stage": "line50", "key": "guided_wavelength_mm", "value_used": round(lam_g, 2), "tol_pct": 1.0}],
        base=base, root=repo,
    )
    assert rep2["state"] == "passed"
    cl = staged_build.design_changelog("prov_demo", base=base)
    assert cl[-1]["agent_version"] != ""
    assert cl[-1]["derived_from"][0]["key"] == "guided_wavelength_mm"
    md_text = (base / "prov_demo" / "DESIGN_CHANGELOG.md").read_text(encoding="utf-8")
    assert "guided_wavelength_mm" in md_text


def test_capabilities_stage_gate_template_and_trial_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rf_agent.evidence_reliability import sha256_file

    policy = ToolPolicy()
    for tpl in ("line", "through", "divider", "antenna_unit", "antenna_array"):
        args: dict = {"template": tpl, "band_ghz": [2.4, 2.5]}
        if tpl == "line":
            args.update({"center_ghz": 2.45, "length_mm": 18.0, "er": 3.5})
        elif tpl == "antenna_array":
            args["ports"] = [1, 2, 3, 4]
        out = capabilities.invoke("rf_stage_gate_template", args, policy=policy)
        assert out["template"] == tpl
        assert out["gate"]["checks"]

    # Test rf_trial_digest on synthetic completed archives under runs/rf_agent and runs/archives/staged_demo
    monkeypatch.setattr(m1_m4_tools, "ROOT", tmp_path)
    for rel in (Path("runs") / "rf_agent" / "trial_digest_demo", Path("runs") / "archives" / "staged_demo"):
        arch = tmp_path / rel
        arch.mkdir(parents=True, exist_ok=True)
        aedt = arch / "demo.aedt"
        ts = arch / "demo.s2p"
        aedt.write_text("$begin 'AnsoftProject'\n", encoding="ascii")
        (arch / "convergence.prop").write_text(CONVERGED_PROP, encoding="ascii")
        freqs = np.round(np.arange(2.0, 4.001, 0.2), 4)
        _write_s2p_line(ts, freqs, zc=50.2, er_eff=3.0, length_mm=18.0)
        (arch / "evidence.json").write_text(
            json.dumps({
                "model_path": str(aedt),
                "touchstone_path": str(ts),
                "model_sha256": sha256_file(aedt),
                "touchstone_sha256": sha256_file(ts),
            }),
            encoding="utf-8",
        )

        cspec = staged_build.line_gate([3.0, 3.8], 3.5, 18.0, 4.5)
        digest = capabilities.invoke(
            "rf_trial_digest",
            {"archive_dir": str(arch), "custom_spec": cspec, "require_3d_audit": False},
            policy=policy,
        )
        assert digest["gate_verdict"] == "VALID_PASS_UNAUDITED"
        assert digest["pvs"] == 1.0
        assert digest["artifacts"]["touchstone_sha256"]

    # Paths outside runs/ are still rejected
    outside = tmp_path / "elsewhere"
    outside.mkdir(parents=True, exist_ok=True)
    with pytest.raises(Exception, match="runs/"):
        capabilities.invoke("rf_trial_digest", {"archive_dir": str(outside)}, policy=policy)


def test_jobs_agent_version_stamping_migration_and_m4_changelog(tmp_path: Path) -> None:
    db_base = tmp_path / "rf_jobs"
    db_base.mkdir(parents=True, exist_ok=True)
    # Create legacy jobs table WITHOUT agent_version column and verify automatic migration
    legacy_conn = sqlite3.connect(db_base / "jobs.sqlite3")
    legacy_conn.execute(
        """CREATE TABLE jobs (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL, timeout_s INTEGER NOT NULL,
            state TEXT NOT NULL, submitted TEXT NOT NULL, started TEXT, finished TEXT,
            previous_job TEXT, exit_code INTEGER, message TEXT, result_sha256 TEXT)"""
    )
    legacy_conn.commit()
    legacy_conn.close()

    job = jobs.submit_job("a_short_match", {"stub_length_mm": 10.0}, autostart=False, base=db_base,
                          request_id="v050_legacy_mig", tool_budget=("test_scope", 5, 1))
    assert job["agent_version"]
    assert job["payload"] == {"stub_length_mm": 10.0}

    # Verify _record_m4_trial_changelog writes design_changelog.jsonl + DESIGN_CHANGELOG.md
    trial_arch = tmp_path / "trials" / "t1"
    trial_arch.mkdir(parents=True, exist_ok=True)
    jobs._record_m4_trial_changelog(
        "j_1234567890abcdef12",
        {
            "device_id": "muntoni_2024_cp",
            "trial_name": "t1",
            "base_archive_dir": "runs/ref",
            "parameter_overrides": {"hb_mm": 14.5},
            "structural_change": ["Adjusted cavity height hb_mm to 14.5 mm"],
            "change_rationale": "Raise broadside CP inter-valley coupling",
        },
        {"archive_dir": str(trial_arch), "status": "PASS", "model_path": "t1.aedt", "touchstone_path": "t1.s1p"},
    )
    entries = [json.loads(l) for l in (trial_arch.parent / "design_changelog.jsonl").read_text(encoding="utf-8").splitlines()]
    assert entries[0]["version"] == "v1"
    assert entries[0]["structural_changes"] == ["Adjusted cavity height hb_mm to 14.5 mm"]
    assert (trial_arch.parent / "DESIGN_CHANGELOG.md").is_file()


def test_hardened_agent_version_cli_safety(tmp_path: Path) -> None:
    f1 = tmp_path / "rf_agent" / "a.py"
    f1.parent.mkdir(parents=True, exist_ok=True)
    f1.write_text("A = 1\n", encoding="utf-8")

    # 1. Invalid semver rejected
    with pytest.raises(ValueError, match="vX.Y.Z"):
        agent_version.record_version(version="badver", title="x", summary="y", files=["rf_agent/a.py"], evidence="ok", root=tmp_path)

    # 2. Missing evidence rejected unless allow_pending=True
    with pytest.raises(ValueError, match="evidence"):
        agent_version.record_version(version="v0.5.0", title="x", summary="y", files=["rf_agent/a.py"], evidence="", root=tmp_path)

    agent_version.record_version(version="v0.5.0", title="Init", summary="S1", files=["rf_agent/a.py"], evidence="pytest 1 passed", root=tmp_path)

    # 3. Duplicate version rejected unless force=True
    with pytest.raises(FileExistsError, match="already exists"):
        agent_version.record_version(version="v0.5.0", title="Dup", summary="S2", files=["rf_agent/a.py"], evidence="ok", root=tmp_path)

    f2 = tmp_path / "rf_agent" / "b.py"
    f1.write_text("A = 2\n", encoding="utf-8")
    f2.write_text("B = 9\n", encoding="utf-8")
    agent_version.record_version(
        version="v0.5.1", title="Add b", summary="S3",
        files=["rf_agent/a.py", "rf_agent/b.py"], evidence="pytest 2 passed", root=tmp_path,
    )

    rb = agent_version.rollback_version(version="v0.5.0", dry_run=False, root=tmp_path)
    assert rb["backup_dir"] is not None
    assert (Path(rb["backup_dir"]) / "backup_manifest.json").is_file()
    assert "rf_agent/b.py" in rb["newer_files_not_in_target"]
    assert f1.read_text(encoding="utf-8") == "A = 1\n"
    assert "Rollback -> v0.5.0" in (tmp_path / "AGENT_CHANGELOG.md").read_text(encoding="utf-8")
    assert [v["version"] for v in agent_version.list_versions(root=tmp_path)] == ["v0.5.0", "v0.5.1"]
