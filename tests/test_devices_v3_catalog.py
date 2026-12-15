"""Tests for the 13-device v3 native-parametric HFSS passive RF catalog."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

from rf_agent.devices_v3.audit_and_review_v3 import ALL_13_V3_IDS, ARCHIVE_V3
from rf_agent.devices_v3.parametric_hfss import APPEARANCE, validate_grid_params
from rf_agent.evidence_reliability import check_physical_validity, parse_touchstone, sha256_file


def test_all_13_v3_devices_parametric_converged_valid_and_passing():
    catalog_path = ARCHIVE_V3 / "catalog_v3.json"
    assert catalog_path.is_file(), f"Missing unified v3 catalog: {catalog_path}"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    assert catalog["total_devices"] == 13
    assert catalog["all_passed"] is True
    assert catalog["parametric_modeling"] is True

    entries = {d["case_id"]: d for d in catalog["devices"]}
    assert set(entries.keys()) == set(ALL_13_V3_IDS)

    for cid in ALL_13_V3_IDS:
        cdir = ARCHIVE_V3 / cid
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        dv = json.loads((cdir / "design_variables.json").read_text(encoding="utf-8-sig"))
        ir = ev["geometry_ir"]
        validate_grid_params(ir["parameters"])
        for name, val in ir["parameters"].items():
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                if not name.endswith(("_ohm", "_ratio", "_count", "_ghz")):
                    assert Decimal(str(round(val, 6))) % Decimal("0.1") == 0

        # Native AEDT parametric & solid copper volume audit
        pre = ev["preflight"]
        assert pre["parametric_modeling"] is True
        assert pre["aedt_validation"] is True
        assert pre["port_convention"] == catalog["port_convention"]
        vol = pre["copper_volume_check"]
        assert vol["passed"] is True
        assert vol["relative_error"] <= 0.01
        assert len(pre["variables_verified_mm"]) >= 4

        # Section 10.2 appearance compliance
        assert dv["appearance"] == APPEARANCE
        assert len(dv["variables"]) >= 8

        assert ev["convergence"]["converged"] is True
        assert ev["convergence"]["gate_passed"] is True
        assert ev["convergence"]["delta_s"] <= 0.02

        model_p = Path(ev["model_path"])
        ts_p = Path(ev["touchstone_path"])
        assert model_p.is_file() and ts_p.is_file()
        assert sha256_file(model_p) == ev["model_sha256"]
        assert sha256_file(ts_p) == ev["touchstone_sha256"]

        n_ports = len(pre["ports"])
        ts = parse_touchstone(ts_p, n_ports=n_ports)
        phys = check_physical_validity(ts, reciprocal=(n_ports >= 2))
        assert phys["valid"] is True
        assert entries[cid]["passed"] is True


def test_v3_0805_rlc_sma_pitches_and_1to4_wilkinson():
    for cid, exp_res in (
        ("wilkinson_0805_v3", 1),
        ("gysel_divider_0805_v3", 2),
        ("wilkinson_unequal_2to1_0805_v3", 1),
        ("wilkinson_1to4_0805_v3", 3),
    ):
        ev = json.loads((ARCHIVE_V3 / cid / "evidence.json").read_text(encoding="utf-8-sig"))
        res_list = ev["preflight"]["resistors"]
        assert len(res_list) == exp_res
        for r in res_list:
            assert r["package"] == "0805"
            assert str(r["resistance_var"]).startswith("g_")
            x0, y0, x1, y1 = r["bounds_mm"]
            dims = sorted([round(x1 - x0, 2), round(y1 - y0, 2)])
            assert math.isclose(dims[0], 1.2, abs_tol=1e-4)
            assert math.isclose(dims[1], 1.2, abs_tol=1e-4)

    # Check 12 mm SMA-friendly port pitch on dividers & balun
    w14_ev = json.loads((ARCHIVE_V3 / "wilkinson_1to4_0805_v3" / "evidence.json").read_text(encoding="utf-8-sig"))
    ys = sorted([w14_ev["preflight"]["ports"][f"P{k}"]["y_mm"] for k in range(2, 6)], reverse=True)
    assert ys == [18.0, 6.0, -6.0, -18.0]

    mb_ev = json.loads((ARCHIVE_V3 / "marchand_balun_v3" / "evidence.json").read_text(encoding="utf-8-sig"))
    p2x = mb_ev["preflight"]["ports"]["P2"]["x_mm"]
    p3x = mb_ev["preflight"]["ports"]["P3"]["x_mm"]
    assert math.isclose(abs(p3x - p2x), 12.0, abs_tol=1e-4)

    # Anti-split check on coupled_bpf_v3 & diplexer_2p4_3p5_v3 (no overcoupled double-hump valley)
    cbpf_m = {m["metric"]: m["worst_value"] for m in json.loads((ARCHIVE_V3 / "coupled_bpf_v3" / "metrics.json").read_text(encoding="utf-8-sig"))["metrics"]}
    assert cbpf_m["passband_dip_db"] <= 0.50
    dpx_m = {m["metric"]: m["worst_value"] for m in json.loads((ARCHIVE_V3 / "diplexer_2p4_3p5_v3" / "metrics.json").read_text(encoding="utf-8-sig"))["metrics"]}
    assert dpx_m["ch24_passband_dip_db"] <= 0.60
    assert dpx_m["ch35_passband_dip_db"] <= 0.60
