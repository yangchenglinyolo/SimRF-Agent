"""Regression tests verifying the complete 11-device v4 portfolio (HFSS 2026.1 + SHA256 + 3D audit)."""

from __future__ import annotations

import json
from pathlib import Path

from rf_agent.devices_v4.audit_3d_aedt_v4 import ALL_11_V4_IDS
from rf_agent.devices_v4.parametric_hfss_v4 import ARCHIVE_V4, validate_grid_params
from rf_agent.evidence_reliability import ROOT, parse_touchstone


def test_v4_catalog_all_11_passed_and_verified() -> None:
    cat_path = ARCHIVE_V4 / "catalog_v4.json"
    assert cat_path.is_file(), f"Missing {cat_path}"
    cat = json.loads(cat_path.read_text(encoding="utf-8-sig"))
    assert cat["total"] == 11
    assert cat["all_passed"] is True
    assert [d["case_id"] for d in cat["devices"]] == ALL_11_V4_IDS

    for item in cat["devices"]:
        cid = item["case_id"]
        d = ARCHIVE_V4 / cid
        assert item["passed"] is True, f"{cid} did not pass"
        assert item["convergence"]["gate_passed"] is True
        assert item["convergence"]["converged"] is True
        assert item["convergence"]["consecutive"] >= 2

        model_p = Path(item["model_path"])
        ts_p = Path(item["touchstone_path"])
        fig2d = Path(item["fig_2d_path"])
        fig3d = Path(item["fig_3d_path"])
        assert model_p.is_file() and ts_p.is_file()
        assert fig2d.is_file() and fig2d.stat().st_size > 2048
        assert fig3d.is_file() and fig3d.stat().st_size > 2048

        ev = json.loads((d / "evidence.json").read_text(encoding="utf-8-sig"))
        sp = json.loads((d / "spec.json").read_text(encoding="utf-8-sig"))
        dv = json.loads((d / "design_variables.json").read_text(encoding="utf-8-sig"))
        assert ev["status"] == "SOLVED"
        assert ev["physical_validity"]["valid"] is True
        assert sp["grid_mm"] in (0.1, 0.05, None)
        validate_grid_params(sp["params"], grid_mm=sp["grid_mm"])
        # No $ project vars (PyAEDT 1.9.0 Touchstone bug guard)
        assert all(v["scope"] == "design" and not v["name"].startswith("$") for v in dv["variables"])

        ts = parse_touchstone(ts_p, n_ports=int(item["n_ports"]))
        assert len(ts["freqs_ghz"]) >= 100


def test_v4_3d_aedt_audit_passed() -> None:
    r3d_path = ARCHIVE_V4 / "review_3d_audit.json"
    assert r3d_path.is_file()
    r3d = json.loads(r3d_path.read_text(encoding="utf-8-sig"))
    assert r3d["total"] == 11
    assert r3d["all_checks_passed"] is True
    for rec in r3d["records"]:
        assert rec["checks_passed"] is True
        assert rec["copper_solve_inside_false"] is True
        assert rec["missing_vars"] == []


def test_v4_report_and_html_exist() -> None:
    md = ARCHIVE_V4 / "FULL_11_DEVICE_V4_AUDIT_REPORT.md"
    html = ARCHIVE_V4 / "MANUAL_LAYOUT_REVIEW_V4.html"
    assert md.is_file() and html.is_file()
    md_txt = md.read_text(encoding="utf-8")
    for cid in ALL_11_V4_IDS:
        assert cid in md_txt
