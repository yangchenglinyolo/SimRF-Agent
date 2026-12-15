"""Gates and operators from the 2026-12-06 field feedback. No HFSS solve."""
import math

import numpy as np
import pytest

from rf_agent import frequency_scaling
from rf_agent.physics_reduction import jacobian_sensitivity_svd, tdr_impulse_response


def _reflection(freqs, dips):
    """|S11| = 0.5 everywhere except deep notches given as (start, stop) GHz."""
    s = np.full(len(freqs), 0.5 + 0j)
    for lo, hi in dips:
        s[(freqs >= lo - 1e-9) & (freqs <= hi + 1e-9)] = 0.05
    return s


def test_isolated_dip_does_not_set_the_band_centre():
    freqs = np.round(np.arange(4.0, 7.0001, 0.02), 4)
    # The Vivaldi case: a lone dip at 4.46 GHz, then the real band 5.06-6.80 GHz.
    s11 = _reflection(freqs, [(4.46, 4.46), (5.06, 6.80)])
    obs = frequency_scaling.observed_center_ghz(freqs, s11, -15.0)
    assert obs["run_ghz"] == [5.06, 6.80] and math.isclose(obs["center_ghz"], 5.93)


def test_scaling_keeps_locked_dimensions_and_snaps_to_grid():
    freqs = np.round(np.arange(4.0, 7.0001, 0.02), 4)
    ts = {"freqs_ghz": freqs, "S": _reflection(freqs, [(5.60, 6.20)]).reshape(-1, 1, 1)}
    params = {"h_mm": 0.813, "w50_mm": 1.82, "slot_mm": 15.0, "taper_mm": 40.0}
    out = frequency_scaling.propose_frequency_scaling(ts, params, target_center_ghz=5.5,
                                                      locked=["h_mm", "w50_mm"], limit_db=-15)
    assert out["status"] == "CANDIDATE" and out["notice"] == frequency_scaling.NOTICE
    assert math.isclose(out["scale_factor"], 5.9 / 5.5, abs_tol=1e-5)
    p = out["parameters"]
    assert p["h_mm"] == 0.813 and p["w50_mm"] == 1.82
    assert p["slot_mm"] == 16.1 and p["taper_mm"] == 42.9
    centred = {"freqs_ghz": freqs, "S": _reflection(freqs, [(5.2, 5.8)]).reshape(-1, 1, 1)}
    assert frequency_scaling.propose_frequency_scaling(
        centred, params, target_center_ghz=5.5, locked=["h_mm"], limit_db=-15)["status"] == "NO_CHANGE"
    with pytest.raises(ValueError, match="Locked names"):
        frequency_scaling.scale_parameters(params, 1.05, ["missing"])
    with pytest.raises(ValueError, match="outside"):
        frequency_scaling.scale_parameters(params, 3.0, [])


def test_tdr_withholds_peaks_when_resolution_is_coarser_than_the_device():
    freqs = np.round(np.linspace(4.9, 6.1, 121), 4)          # 1.2 GHz sweep, the stacked patch case
    ts = {"freqs_ghz": freqs, "S": (0.3 * np.exp(-1j * 2 * np.pi * freqs * 0.2)).reshape(-1, 1, 1)}
    narrow = tdr_impulse_response(ts, eps_eff=2.2, device_length_mm=24.5)
    assert narrow["spatial_resolution_mm"] > 60 and narrow["resolution_gate"]["localizable"] is False
    assert narrow["top_peaks"] == []
    unknown = tdr_impulse_response(ts, eps_eff=2.2)
    assert unknown["resolution_gate"]["localizable"] is None and unknown["top_peaks"] == []
    wide_f = np.round(np.linspace(0.5, 20.5, 401), 4)
    wide = tdr_impulse_response({"freqs_ghz": wide_f, "S": (0.3 * np.exp(-1j * 2 * np.pi * wide_f * 0.2)).reshape(-1, 1, 1)},
                                eps_eff=2.2, device_length_mm=60.0)
    assert wide["resolution_gate"]["localizable"] is True and wide["top_peaks"]
    assert frequency_scaling.tdr_applicable(freqs, 2.2, 24.5)["applicable"] is False


def test_jacobian_needs_p_plus_two_samples():
    names, metric = ["a", "b"], ["m"]
    three = jacobian_sensitivity_svd([[0, 0], [1, 0], [0, 1]], [[0], [1], [2]], names, metric)
    assert three["available"] is False and "p+2=4" in three["reason"]
    four = jacobian_sensitivity_svd([[0, 0], [1, 0], [0, 1], [1, 1]], [[0], [1], [2], [3]], names, metric)
    assert four["available"] is True and four["effective_rank"] == 1


def test_boundary_truncated_band_flags_and_withholds_biased_scaling():
    freqs = np.round(np.arange(2.5, 4.5001, 0.01), 4)
    # Match begins at 3.65 GHz and hits the upper sweep edge 4.50 GHz with min |S11| at 4.50 GHz
    s11 = _reflection(freqs, [(3.65, 4.50)])
    s11[freqs == 4.50] = 0.01
    obs = frequency_scaling.observed_center_ghz(freqs, s11, -15.0, 3.5)
    assert obs["truncated"] is True and obs["truncated_high"] is True and obs["truncated_low"] is False
    assert obs["center_bound"] == "lower_bound" and math.isclose(obs["min_s11_ghz"], 4.50)

    ts = {"freqs_ghz": freqs, "S": s11.reshape(-1, 1, 1)}
    out = frequency_scaling.propose_frequency_scaling(
        ts, {"arm_end_x_mm": 16.0, "w70_mm": 0.9}, target_center_ghz=3.5, locked=["w70_mm"], limit_db=-15.0
    )
    assert out["status"] == "TRUNCATED_BAND"
    assert "parameters" not in out
    assert out["min_s11_scale_factor"] > out["midpoint_scale_factor"]

    # Low-edge clipped band
    s_low = _reflection(freqs, [(2.50, 3.12)])
    s_low[freqs == 2.50] = 0.01
    obs_low = frequency_scaling.observed_center_ghz(freqs, s_low, -15.0, 3.5)
    assert obs_low["truncated_low"] is True and obs_low["center_bound"] == "upper_bound"

    # Full-sweep coverage
    s_all = np.full(len(freqs), 0.05 + 0j)
    obs_all = frequency_scaling.observed_center_ghz(freqs, s_all, -15.0, 3.5)
    assert obs_all["truncated_low"] is True and obs_all["truncated_high"] is True
    assert obs_all["center_bound"] == "covers_entire_sweep"


def test_scale_parameters_with_origins_and_width_coord_warnings():
    # Scaling arm_end_x_mm=16.0 with origin x0=10.0 by 1.25 yields 10 + 6*1.25 = 17.5 (not 20.0).
    res = frequency_scaling.scale_parameters(
        {"arm_end_x_mm": 16.0, "w70_mm": 0.9}, 1.25, locked=["w70_mm"], origins={"arm_end_x_mm": 10.0}
    )
    assert res["parameters"]["arm_end_x_mm"] == 17.5
    assert res["parameters"]["w70_mm"] == 0.9

    # Total Wilkinson arm length (ysep + arm_end_x - 10 = 10 mm) uses origin = 10 - ysep = 6.0 -> 6 + 10*1.257 = 18.6
    res_total = frequency_scaling.scale_parameters(
        {"arm_end_x_mm": 16.0, "ysep_mm": 4.0}, 1.257, locked=["ysep_mm"],
        origins={"arm_end_x_mm": 6.0}, bounds={"arm_end_x_mm": (14.0, 26.5)}
    )
    assert res_total["parameters"]["arm_end_x_mm"] == 18.6

    # Clamping against bounds
    res_clamp = frequency_scaling.scale_parameters(
        {"arm_end_x_mm": 22.0}, 1.5, locked=[], origins={"arm_end_x_mm": 6.0}, bounds={"arm_end_x_mm": (14.0, 26.5)}
    )
    assert res_clamp["parameters"]["arm_end_x_mm"] == 26.5
    assert res_clamp["changes"][0]["clamped"] is True

    with pytest.raises(ValueError, match="Origin names"):
        frequency_scaling.scale_parameters({"arm_end_x_mm": 16.0}, 1.1, [], origins={"missing_mm": 10.0})
    with pytest.raises(ValueError, match="Bound names"):
        frequency_scaling.scale_parameters({"arm_end_x_mm": 16.0}, 1.1, [], bounds={"missing_mm": (1.0, 2.0)})

    freqs = np.round(np.arange(2.5, 4.5001, 0.01), 4)
    s11 = _reflection(freqs, [(3.80, 4.20)])
    ts = {"freqs_ghz": freqs, "S": s11.reshape(-1, 1, 1)}
    warned = frequency_scaling.propose_frequency_scaling(
        ts, {"arm_end_x_mm": 16.0, "w70_mm": 0.9, "ysep_mm": 4.0}, target_center_ghz=3.5, locked=[], limit_db=-15.0
    )
    assert warned["status"] == "CANDIDATE"
    assert len(warned.get("warnings", [])) >= 2
