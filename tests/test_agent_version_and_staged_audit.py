"""Tests for agent version/rollback CLI and bottom-up staged design workflow audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rf_agent import capabilities, staged_build
from scripts import agent_version

CONVERGED = """Setup : Setup1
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


def _write_s1p(path: Path, freqs: np.ndarray, s11_db: float = -18.0) -> Path:
    mag = 10.0 ** (s11_db / 20.0)
    lines = ["# GHz S RI R 50", "! Port[1] = P1"]
    for i, f in enumerate(freqs):
        ang = -0.2 * i
        lines.append(f"{f:.6g} {mag * math.cos(ang):.12g} {mag * math.sin(ang):.12g}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _make_antenna_evidence(folder: Path, name: str, s11_db: float = -18.0) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    aedt = folder / f"{name}.aedt"
    aedt.write_text("$begin 'AnsoftProject'\n", encoding="ascii")
    conv = folder / "convergence.prop"
    conv.write_text(CONVERGED, encoding="ascii")
    freqs = np.round(np.arange(2.4, 2.801, 0.05), 4)
    ts = _write_s1p(folder / f"{name}.s1p", freqs, s11_db=s11_db)
    return {"model": str(aedt), "touchstone": str(ts), "convergence_file": str(conv)}


def test_agent_version_record_list_and_rollback(tmp_path: Path) -> None:
    target_py = tmp_path / "rf_agent" / "demo_tool.py"
    target_py.parent.mkdir(parents=True, exist_ok=True)
    target_py.write_text("VALUE = 1\n", encoding="utf-8")

    m1 = agent_version.record_version(
        version="v0.4.0",
        title="Baseline",
        summary="Initial demo value",
        files=["rf_agent/demo_tool.py"],
        evidence="unit check",
        root=tmp_path,
    )
    assert (tmp_path / "rf_agent" / "VERSION").read_text(encoding="utf-8").strip() == "0.4.0"
    assert (tmp_path / "AGENT_CHANGELOG.md").is_file()
    assert len(m1["files"]) == 1

    target_py.write_text("VALUE = 2\n", encoding="utf-8")
    agent_version.record_version(
        version="v0.4.1",
        title="Upgrade",
        summary="Bump VALUE to 2",
        files=["rf_agent/demo_tool.py"],
        evidence="pytest pass",
        root=tmp_path,
    )
    versions = agent_version.list_versions(root=tmp_path)
    assert [v["version"] for v in versions] == ["v0.4.0", "v0.4.1"]

    dry = agent_version.rollback_version(version="v0.4.0", dry_run=True, root=tmp_path)
    assert dry["files"][0]["changed"] is True
    assert target_py.read_text(encoding="utf-8") == "VALUE = 2\n"

    restored = agent_version.rollback_version(version="v0.4.0", dry_run=False, root=tmp_path)
    assert restored["files"][0]["changed"] is True
    assert target_py.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (tmp_path / "rf_agent" / "VERSION").read_text(encoding="utf-8").strip() == "0.4.0"


def test_antenna_bottom_up_prerequisites_rejected() -> None:
    band = [2.45, 2.75]
    gate = staged_build.antenna_unit_gate(band)

    bad_mod = {"solve_budget": 4, "stages": [{"id": "mod1", "kind": "antenna_unit_mod", "gate": gate}]}
    with pytest.raises(ValueError, match="antenna_unit"):
        staged_build.create_plan("bad_mod", bad_mod)

    bad_arr = {"solve_budget": 4, "stages": [{"id": "arr1", "kind": "antenna_array", "gate": gate}]}
    with pytest.raises(ValueError, match="antenna_unit"):
        staged_build.create_plan("bad_arr", bad_arr)


def test_staged_design_changelog_and_workflow_audit_pass_and_fail(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base = repo / "plans"
    band = [2.45, 2.75]
    gate = staged_build.antenna_unit_gate(band, return_loss_db=12.0)

    spec = {
        "title": "Muntoni bottom-up antenna",
        "solve_budget": 6,
        "stages": [
            {"id": "elem_base", "kind": "antenna_unit", "gate": gate, "note": "Single patch baseline"},
            {"id": "elem_cp", "kind": "antenna_unit_mod", "requires": ["elem_base"], "gate": gate},
            {"id": "arr_2x2", "kind": "antenna_array", "requires": ["elem_cp"], "gate": gate},
        ],
    }
    staged_build.create_plan("ant_demo", spec, base=base)

    # Cannot jump directly to antenna_unit_mod before antenna_unit passes
    ev_mod = _make_antenna_evidence(repo / "ext_mod", "elem_cp")
    with pytest.raises(staged_build.StageLocked, match="elem_base is pending"):
        staged_build.register_external("ant_demo", "elem_cp", **ev_mod, base=base, root=repo)

    # Pass stage 1: antenna_unit
    ev_u = _make_antenna_evidence(repo / "ext_u", "elem_base")
    rep_u = staged_build.register_external(
        "ant_demo",
        "elem_base",
        **ev_u,
        structural_change=["Single microstrip patch on grounded dielectric"],
        change_rationale="Verify fundamental element match before adding CP corner truncations",
        base=base,
        root=repo,
    )
    assert rep_u["state"] == "passed"

    # Pass stage 2: antenna_unit_mod with structural log
    rep_m = staged_build.register_external(
        "ant_demo",
        "elem_cp",
        **ev_mod,
        structural_change=["Added opposite corner truncations lc1/lc2", "Raised hb_mm from 13.5 to 14.5 mm"],
        change_rationale="Split orthogonal modes for circular polarization",
        parameter_diff={"hb_mm": {"from": 13.5, "to": 14.5}},
        base=base,
        root=repo,
    )
    assert rep_m["state"] == "passed"

    # Audit without structural log on arr_2x2 stage first: record an undocumented revision
    ev_arr = _make_antenna_evidence(repo / "ext_arr", "arr_2x2")
    staged_build.register_external("ant_demo", "arr_2x2", **ev_arr, base=base, root=repo)
    fail_audit = staged_build.audit_workflow("ant_demo", base=base, require_structural_log=True)
    assert fail_audit["passed"] is False
    assert "structural_changes_documented" in fail_audit["failed_checks"]

    # Plan 2: fully documented from unit -> mod -> array passes workflow audit
    staged_build.create_plan("ant_clean", spec, base=base)
    staged_build.register_external(
        "ant_clean",
        "elem_base",
        **ev_u,
        structural_change=["Baseline single stacked patch"],
        change_rationale="Establish unit resonance near 2.6 GHz",
        base=base,
        root=repo,
    )
    staged_build.register_external(
        "ant_clean",
        "elem_cp",
        **ev_mod,
        structural_change=["Add corner truncations lc1/lc2"],
        change_rationale="Enable dual orthogonal CP modes",
        base=base,
        root=repo,
    )
    staged_build.register_external(
        "ant_clean",
        "arr_2x2",
        **ev_arr,
        structural_change=["Arrange 2x2 sequentially rotated subarray with 0.65 lambda spacing"],
        change_rationale="Expand verified CP element into 2x2 array",
        base=base,
        root=repo,
    )
    ok_audit = staged_build.audit_workflow("ant_clean", base=base, require_structural_log=True)
    assert ok_audit["passed"] is True
    assert ok_audit["changelog_count"] == 3
    md_text = Path(ok_audit["changelog_md"]).read_text(encoding="utf-8")
    assert "Arrange 2x2 sequentially rotated subarray" in md_text
    assert "rf_stage_workflow_audit" in capabilities._TOOLS
