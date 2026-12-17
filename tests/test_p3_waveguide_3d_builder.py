"""Unit tests for P3 3D waveguide/screw-cavity Boolean builder & higher-order mode ID."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from rf_agent.devices_v4.batch4_tools_papers import YANG_WR34_PAPER_CAND
from rf_agent.devices_v4.waveguide_3d_builder import (
    _marcuvitz_end_cavity_dlc_mm,
    build_wr34_fdc_filter_spec,
    compute_waveguide_mode_cutoffs,
    diagnose_and_propose_wr34_tuning,
    identify_waveguide_modes,
    make_waveguide_3d_builder,
    validate_waveguide_3d_spec,
)
from rf_agent.evidence_reliability import parse_touchstone


def _sample_cavity_spec():
    return {
        "name": "WaveguideAir",
        "material": "vacuum",
        "er": 1.0,
        "cavities": [
            {"name": "MainA", "shape": "box", "origin_mm": [0.0, -4.318, 0.0], "size_mm": [20.0, 8.636, 4.318]},
            {"name": "MainB", "shape": "box", "origin_mm": [18.0, -4.318, 0.0], "size_mm": [20.0, 8.636, 4.318]},
        ],
        "obstacles": [
            {"name": "Iris_1", "kind": "iris", "shape": "box", "origin_mm": [10.0, -4.318, 0.0], "size_mm": [1.0, 2.2, 4.318]},
            {"name": "Screw_1", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [15.0, 2.6, 0.0], "radius_mm": 0.6, "height_mm": 2.1, "mesh_box": {"max_length_mm": 0.65}},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [0.0, 0.0, 2.159], "modes": 3},
            {"name": "P2", "axis": "X", "coord_mm": 38.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [38.0, 0.0, 2.159], "modes": 3},
        ],
    }


def test_waveguide_mode_cutoffs_wr34_and_circular():
    modes = compute_waveguide_mode_cutoffs(8.636, 4.318, er=1.0, max_modes=6)
    assert modes[0]["mode_label"] == "TE10"
    assert modes[0]["fc_ghz"] == pytest.approx(17.3571, rel=1e-3)
    assert {modes[1]["mode_label"], modes[2]["mode_label"]} == {"TE20", "TE01"}
    assert modes[1]["fc_ghz"] == pytest.approx(34.7143, rel=1e-3)
    assert {modes[3]["mode_label"], modes[4]["mode_label"]} == {"TE11", "TM11"}
    assert modes[3]["fc_ghz"] == pytest.approx(38.8117, rel=1e-3)

    circ = compute_waveguide_mode_cutoffs(radius_mm=5.0, er=1.0, max_modes=3)
    assert [c["mode_label"] for c in circ] == ["TE11", "TM01", "TE21"]
    assert circ[0]["fc_ghz"] == pytest.approx(17.570, rel=1e-2)


def test_identify_waveguide_modes_empirical_gamma():
    a, b = 8.636, 4.318
    c = 299_792_458.0
    freqs = [22.0, 25.0, 28.0]
    fc1, fc2, fc3 = 17.3571, 34.7143, 34.7143

    def gam(fc_ghz: float, f_ghz: float) -> tuple[float, float]:
        if f_ghz > fc_ghz:
            beta = (2.0 * math.pi * 1e9 / c) * math.sqrt(f_ghz**2 - fc_ghz**2)
            return 0.05, beta
        alpha = (2.0 * math.pi * 1e9 / c) * math.sqrt(fc_ghz**2 - f_ghz**2)
        return alpha, 0.0

    exprs: dict[str, list[float]] = {}
    for pname in ("P1", "P2"):
        for mi, fc_m in ((1, fc1), (2, fc2), (3, fc3)):
            vals = [gam(fc_m, fg) for fg in freqs]
            exprs[f"re(Gamma({pname}:{mi}))"] = [v[0] for v in vals]
            exprs[f"im(Gamma({pname}:{mi}))"] = [v[1] for v in vals]
            exprs[f"re(Zo({pname}:{mi}))"] = [520.0 if mi == 1 else 0.0 for _ in freqs]

    res = identify_waveguide_modes({"port_names": ["P1", "P2"], "n_modes": 3, "freqs_ghz": freqs, "expressions": exprs}, a_mm=a, b_mm=b, band_ghz=(22.0, 28.0))
    assert res["passed"] is True
    assert res["ports"]["P1"]["mode_1"]["identified_label"] == "TE10"
    assert res["ports"]["P1"]["mode_1"]["propagating"] is True
    assert res["ports"]["P1"]["mode_2"]["evanescent"] is True
    assert {res["ports"]["P1"]["mode_2"]["identified_label"], res["ports"]["P1"]["mode_3"]["identified_label"]} == {"TE20", "TE01"}
    assert res["ports"]["P1"]["mode_2"]["fc_err_pct"] < 1.0

    # Inject higher-order propagation above 25 GHz -> must fail with onset_ghz=25.0
    bad_exprs = dict(exprs)
    bad_exprs["re(Gamma(P1:2))"] = [400.0, 0.1, 0.1]
    bad_exprs["im(Gamma(P1:2))"] = [0.0, 50.0, 120.0]
    bad = identify_waveguide_modes({"port_names": ["P1", "P2"], "n_modes": 3, "freqs_ghz": freqs, "expressions": bad_exprs}, a_mm=a, b_mm=b, band_ghz=(22.0, 28.0))
    assert bad["passed"] is False
    assert bad["ports"]["P1"]["mode_2"]["higher_order_propagating"] is True
    assert bad["ports"]["P1"]["mode_2"]["onset_ghz"] == 25.0


def test_waveguide_3d_spec_validation_and_volume_conservation():
    spec = _sample_cavity_spec()
    info = validate_waveguide_3d_spec(spec)
    raw_expected = 38.0 * 8.636 * 4.318
    iris_expected = 1.0 * 2.2 * 4.318
    screw_expected = math.pi * (0.6**2) * 2.1
    assert info["expected_air_vol_mm3"] == pytest.approx(raw_expected - iris_expected - screw_expected, rel=1e-6)

    # Disconnected cavities must fail
    bad_disc = _sample_cavity_spec()
    bad_disc["cavities"][1]["origin_mm"][0] = 25.0
    with pytest.raises(ValueError, match="disconnected"):
        validate_waveguide_3d_spec(bad_disc)

    # Obstacle breaching port plane must fail
    bad_port = _sample_cavity_spec()
    bad_port["obstacles"][1]["origin_mm"][0] = 0.2
    with pytest.raises(ValueError, match="breaches port"):
        validate_waveguide_3d_spec(bad_port)

    # Mock AEDT builder check: exact volume PASS vs perturbed FAIL
    builder = make_waveguide_3d_builder(spec)

    class _Face:
        def __init__(self, c):
            self.center = c

    class _Obj:
        def __init__(self, name, vol=0.0):
            self.name = name
            self.volume = vol
            self.material_name = "vacuum"
            self.color = None
            self.transparency = 0.0
            self.faces = [_Face([0.0, 0.0, 2.159]), _Face([38.0, 0.0, 2.159])]

    class _Modeler:
        def __init__(self, err_vol: float = 0.0):
            self.objs = {}
            self.err_vol = err_vol

        def __getitem__(self, k):
            return self.objs[k]

        def create_box(self, origin, dims, name="", material=None):
            dx, dy, dz = (float(str(v).replace("mm", "")) for v in dims)
            self.objs[name] = _Obj(name, abs(dx * dy * dz))
            return self.objs[name]

        def create_cylinder(self, ax, origin, rad, h, name="", material=None):
            r = float(str(rad).replace("mm", ""))
            hh = float(str(h).replace("mm", ""))
            self.objs[name] = _Obj(name, math.pi * r * r * hh)
            return self.objs[name]

        def unite(self, names):
            # Subtract overlapped region [18..20] between MainA [0..20] and MainB [18..38]
            ov = 2.0 * 8.636 * 4.318
            self.objs[names[0]].volume = sum(self.objs[n].volume for n in names) - ov
            return True

        def subtract(self, target, tools, keep_originals=False):
            self.objs[target].volume -= sum(self.objs[t].volume for t in tools) + self.err_vol
            return True

    class _Bnd:
        def __init__(self, n):
            self.name = n

    class _App:
        def __init__(self, err_vol: float = 0.0):
            self.modeler = _Modeler(err_vol=err_vol)

        def wave_port(self, *a, **kw):
            return _Bnd(kw["name"])

    out = builder(_App(0.0), {}, {}, SimpleNamespace(), {})
    assert out["waveguide_cavity"] is True
    assert out["n_modal_terminals"] == 6
    assert out["copper_volume_check"]["passed"] is True

    with pytest.raises(RuntimeError, match="WaveguideAir volume mismatch"):
        builder(_App(err_vol=45.0), {}, {}, SimpleNamespace(), {})


def test_wr34_case_d_adapter_and_diagnosis():
    spec = build_wr34_fdc_filter_spec(YANG_WR34_PAPER_CAND, modes=2)
    info = validate_waveguide_3d_spec(spec)
    assert len(info["obstacles"]) == 6
    assert info["ports"][0]["modes"] == 2

    # Marcuvitz end-cavity phase compensation check
    dlc_est = _marcuvitz_end_cavity_dlc_mm(8.636, 0.985, 1.37, 1.45, 25.0)
    assert -0.045 < dlc_est < -0.038

    cd_spec_path = Path("runs/rf_agent/blind_cases/case_d/spec.json")
    cd_s2p_path = Path("runs/rf_agent/blind_cases/case_d/native.s2p")
    if cd_spec_path.exists() and cd_s2p_path.exists():
        cd_spec = json.loads(cd_spec_path.read_text(encoding="utf-8"))
        ts = parse_touchstone(cd_s2p_path, n_ports=2)
        diag = diagnose_and_propose_wr34_tuning(ts, cd_spec["params"])
        assert diag["status"] == "CANDIDATE"
        assert diag["circuit_level_prediction_unverified_by_hfss"] is True
        assert "未经 HFSS 验证" in diag["disclaimer"]
        assert diag["observed_eval"]["all_passed"] is False
        assert diag["proposed_params"]["lc1_mm"] < cd_spec["params"]["lc1_mm"] - 0.1
        assert diag["proposed_params"]["off_01_mm"] > cd_spec["params"]["off_01_mm"]

        # Round-2 secant check: if an intermediate screw creates in-band TZs, secant moves screws out of deadzone without kicking lc
        r1_s4p = Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/native.s4p")
        if r1_s4p.exists():
            r1_sum = json.loads(Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/p3_cased_summary.json").read_text(encoding="utf-8"))
            ts1 = parse_touchstone(r1_s4p, n_ports=4)
            diag2 = diagnose_and_propose_wr34_tuning(
                ts1,
                r1_sum["params"],
                mode1_indices=(0, 2),
                prev_ts=ts,
                prev_params=cd_spec["params"],
                prev_mode1_indices=(0, 1),
            )
            assert diag2["observed_eval"]["inband_tzs_ghz"]
            assert abs(diag2["proposed_params"]["lc1_mm"] - r1_sum["params"]["lc1_mm"]) < 1e-6
            assert diag2["proposed_params"]["h_12_mm"] > r1_sum["params"]["h_12_mm"] + 0.04
            assert diag2["proposed_params"]["h_45_mm"] < r1_sum["params"]["h_45_mm"] - 0.05
            assert diag2["proposed_params"]["off_01_mm"] == r1_sum["params"]["off_01_mm"]

    r1_s4p = Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/native.s4p")
    r2_s4p = Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/native.s4p")
    if r1_s4p.exists() and r2_s4p.exists():
        r1_sum = json.loads(Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/p3_cased_summary.json").read_text(encoding="utf-8"))
        r2_sum = json.loads(Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/p3_cased_summary.json").read_text(encoding="utf-8"))
        ts1 = parse_touchstone(r1_s4p, n_ports=4)
        ts2 = parse_touchstone(r2_s4p, n_ports=4)
        diag3 = diagnose_and_propose_wr34_tuning(
            ts2,
            r2_sum["params"],
            mode1_indices=(0, 2),
            prev_ts=ts1,
            prev_params=r1_sum["params"],
            prev_mode1_indices=(0, 2),
        )
        assert 2.312 <= diag3["proposed_params"]["h_45_mm"] <= 2.324
        assert abs(diag3["proposed_params"]["h_12_mm"] - r2_sum["params"]["h_12_mm"]) < 1e-6
        assert diag3["proposed_params"]["lc1_mm"] < r2_sum["params"]["lc1_mm"] - 0.03
        assert diag3["proposed_params"]["lc5_mm"] < r2_sum["params"]["lc5_mm"] - 0.03
        for mid_k in ("lc2_mm", "lc3_mm", "lc4_mm"):
            assert abs(diag3["proposed_params"][mid_k] - r2_sum["params"][mid_k]) < 1e-6
        assert diag3["proposed_params"]["off_01_mm"] == 1.45
        assert diag3["proposed_params"]["off_5l_mm"] == 1.45


def test_no_repeat_end_cavity_overcompensation_on_r3():
    r2_s4p = Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/native.s4p")
    r3_s4p = Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r3/native.s4p")
    if r2_s4p.exists() and r3_s4p.exists():
        r2_sum = json.loads(Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/p3_cased_summary.json").read_text(encoding="utf-8"))
        r3_sum = json.loads(Path("runs/rf_agent/p3_waveguide_verify/p3_case_d_r3/p3_cased_summary.json").read_text(encoding="utf-8"))
        ts2 = parse_touchstone(r2_s4p, n_ports=4)
        ts3 = parse_touchstone(r3_s4p, n_ports=4)
        diag4 = diagnose_and_propose_wr34_tuning(
            ts3,
            r3_sum["params"],
            mode1_indices=(0, 2),
            prev_ts=ts2,
            prev_params=r2_sum["params"],
            prev_mode1_indices=(0, 2),
        )
        assert not any("Marcuvitz end-cavity post phase compensation" in a for a in diag4["physical_diagnosis"])
        assert abs(diag4["proposed_params"]["lc1_mm"] - r3_sum["params"]["lc1_mm"]) < 0.035
