"""Tests for the redesigned v2 catalog covering all 15 engineering-grade HFSS passive RF devices."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

from rf_agent.devices_v2.audit_all import ALL_15_IDS, ARCHIVE_V2
from rf_agent.devices_v2.hfss_planar_v2 import validate_grid_ir
from rf_agent.evidence_reliability import check_physical_validity, parse_touchstone, sha256_file


def test_all_15_devices_archived_converged_valid_and_passing():
    catalog_path = ARCHIVE_V2 / "catalog.json"
    assert catalog_path.is_file(), f"Missing unified v2 catalog: {catalog_path}"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    assert catalog["total_devices"] == 15
    assert catalog["all_passed"] is True
    assert catalog["port_convention"] == "flush_board_edge_Z_-0.797_to_+0.035_intline_-0.762_to_0"

    entries = {d["case_id"]: d for d in catalog["devices"]}
    assert set(entries.keys()) == set(ALL_15_IDS)

    for cid in ALL_15_IDS:
        cdir = ARCHIVE_V2 / cid
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        ir = ev["geometry_ir"]
        validate_grid_ir(ir)
        for name, val in ir["parameters"].items():
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                if not (name.endswith("_ohm") or name.endswith("_ratio")):
                    assert Decimal(str(round(val, 6))) % Decimal("0.1") == 0

        assert ev["preflight"]["port_convention"] == catalog["port_convention"]
        assert ev["preflight"]["aedt_validation"] is True
        assert ev["convergence"]["converged"] is True
        assert ev["convergence"]["gate_passed"] is True
        assert ev["convergence"]["delta_s"] <= 0.02

        model_p = Path(ev["model_path"])
        ts_p = Path(ev["touchstone_path"])
        assert model_p.is_file() and ts_p.is_file()
        assert sha256_file(model_p) == ev["model_sha256"]
        assert sha256_file(ts_p) == ev["touchstone_sha256"]

        n_ports = len(ev["preflight"]["ports"])
        ts = parse_touchstone(ts_p, n_ports=n_ports)
        phys = check_physical_validity(ts, reciprocal=(n_ports >= 2))
        assert phys["valid"] is True

        assert entries[cid]["passed"] is True


def test_0805_smd_and_locked_50ohm_feeds():
    for cid in ("wilkinson_0805_v2", "wilkinson_unequal_2to1_0805", "gysel_divider_0805_v2"):
        ev = json.loads((ARCHIVE_V2 / cid / "evidence.json").read_text(encoding="utf-8-sig"))
        res_list = ev["preflight"]["resistors"]
        assert res_list, f"{cid} missing 0805 resistors"
        for res in res_list:
            assert res["package"] == "0805"
            x0, y0, x1, y1 = res["bounds_mm"]
            dims = sorted([round(x1 - x0, 2), round(y1 - y0, 2)])
            assert math.isclose(dims[0], 1.2, abs_tol=1e-4)
            assert math.isclose(dims[1], 2.0, abs_tol=1e-4)

    for cid in ("branchline_single_v2", "branchline_two_section_v2"):
        ev = json.loads((ARCHIVE_V2 / cid / "evidence.json").read_text(encoding="utf-8-sig"))
        p = ev["geometry_ir"]["parameters"]
        assert math.isclose(p["feed_width_mm"], 1.6, abs_tol=1e-6)
        assert math.isclose(p["feed_length_mm"], 5.0, abs_tol=1e-6)


def test_v2_tight_delta_s_005_calibration_present():
    tol_path = ARCHIVE_V2 / "v2_tolerance_report.json"
    assert tol_path.is_file(), f"Missing v2 ΔS=0.005 calibration report: {tol_path}"
    data = json.loads(tol_path.read_text(encoding="utf-8-sig"))
    assert len(data["calibrations"]) >= 7
    for row in data["calibrations"]:
        tc = row["tight_conv"]
        assert tc["converged"] is True
        assert tc["delta_s"] <= 0.005
