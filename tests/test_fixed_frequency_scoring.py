"""Scoring regressions: fixed frequencies and contiguous bandwidth. No HFSS solve."""
import math

import numpy as np
import pytest

from rf_agent.devices_v4.batch3_ieee_papers import _ar_span_pct, _span_pct, evaluate_p02_zhang_2007
from rf_agent.devices_v4.common_v4 import fixed_point_index, longest_contiguous_span
from rf_agent.evidence_reliability import ROOT, parse_touchstone


def test_contiguous_span_does_not_merge_separate_intervals():
    freqs = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
    ok = [True, True, False, True, True, True, False]
    width, lo, hi = longest_contiguous_span(freqs, ok)
    assert (lo, hi) == (1.3, 1.5) and math.isclose(width, 0.2)
    # max-minus-min over passing samples would report 0.5.
    assert math.isclose(longest_contiguous_span(freqs, ok, containing_ghz=1.05)[0], 0.1)
    assert longest_contiguous_span(freqs, ok, containing_ghz=1.2)[0] == 0.0
    assert longest_contiguous_span(freqs, [False] * 7)[0] == 0.0
    with pytest.raises(ValueError):
        longest_contiguous_span([1.0, 1.0], [True, True])


def test_fixed_point_requires_one_exported_sample():
    assert fixed_point_index([0.9, 0.92, 0.94], 0.92) == 1
    for freqs in ([0.9, 0.925, 0.94], [0.92, 0.92]):
        with pytest.raises(ValueError):
            fixed_point_index(freqs, 0.92)


def test_axial_ratio_gap_breaks_the_run():
    rows = [{"freq_ghz": f, "axial_ratio_db": ar} for f, ar in
            ((2.4, 2.0), (2.5, 2.0), (2.6, None), (2.7, 2.0), (2.8, 2.0), (2.9, 2.0))]
    assert math.isclose(_ar_span_pct(rows, 2.6), 100 * 0.2 / 2.6)
    assert _span_pct([1.0], [True], 1.0) == 0.0


def _coupler(freqs, good, paper_phase=True):
    """Ideal quadrature split where `good` is true, a mismatched one elsewhere."""
    s = np.zeros((len(freqs), 4, 4), dtype=complex)
    for i, ok in enumerate(good):
        # angle(S31) - angle(S21) is -90 deg below 1.5 GHz and +90 deg above, as in the paper.
        s31 = (-1 if freqs[i] < 1.5 or not paper_phase else 1) / math.sqrt(2)
        s21, s31 = (-1j / math.sqrt(2), s31) if ok else (-0.9j, -0.2)
        s[i, 0, 0] = 0.01 if ok else 0.4
        s[i, 3, 0] = 0.01
        s[i, 1, 0], s[i, 2, 0] = s21, s31
    return {"freqs_ghz": np.asarray(freqs), "S": s}


def test_p02_scores_the_fixed_frequency_not_the_window_best():
    freqs = np.round(np.arange(0.78, 2.2001, 0.01), 4)
    # Good response only away from 0.92 GHz in band 1; good at 2.03 GHz in band 2.
    good = [(0.95 <= f <= 1.0) or (2.0 <= f <= 2.1) for f in freqs]
    result = evaluate_p02_zhang_2007(_coupler(freqs, good))
    rows = {r["metric"]: r for r in result["metrics"]}
    b1 = result["extra"]["band1"]
    assert b1["f_eval_ghz"] == 0.92 and rows["band1_rl_db"]["worst_frequency_ghz"] == 0.92
    assert not rows["band1_rl_db"]["passed"] and not rows["band1_amp_imb_db"]["passed"]
    assert 0.95 <= b1["descriptive_window_best_ghz"] <= 1.0
    assert rows["band1_bw_mhz"]["worst_value"] == 0.0
    assert rows["band2_rl_db"]["passed"] and rows["band2_bw_mhz"]["passed"]
    assert math.isclose(rows["band2_bw_mhz"]["worst_value"], 100.0, abs_tol=1e-6)
    assert not result["all_constraints_passed"]
    with pytest.raises(ValueError):
        evaluate_p02_zhang_2007(_coupler(freqs + 0.003, good))


def test_p02_phase_follows_the_paper_definition():
    freqs = np.round(np.arange(0.78, 2.2001, 0.01), 4)
    ts = _coupler(freqs, [True] * len(freqs), paper_phase=False)
    # Here angle(S31) - angle(S21) = -90 deg everywhere: right for band 1 only.
    result = evaluate_p02_zhang_2007(ts)
    assert math.isclose(result["extra"]["band1"]["signed_dphi_deg"], -90.0, abs_tol=1e-9)
    rows = {r["metric"]: r for r in result["metrics"]}
    assert rows["band1_phase_err_deg"]["passed"] and not rows["band2_phase_err_deg"]["passed"]


def test_p02_reference_archive_fixed_frequency_values():
    path = ROOT / "runs/rf_agent/dsh_m4_repro/paper_p02_zhang_mwcl2007_dualband_blc_v4/native.s4p"
    if not path.is_file():
        pytest.skip("reference HFSS archive unavailable")
    result = evaluate_p02_zhang_2007(parse_touchstone(path, n_ports=4))
    b1, b2 = result["extra"]["band1"], result["extra"]["band2"]
    assert (b1["f_eval_ghz"], b2["f_eval_ghz"]) == (0.92, 2.03)
    # Independently recomputed from the archived S4P during the 2026-12-06 audit.
    assert math.isclose(b1["rl_db"], 25.52, abs_tol=0.01) and math.isclose(b1["imb_db"], 0.38, abs_tol=0.01)
    assert math.isclose(b2["rl_db"], 21.11, abs_tol=0.01) and math.isclose(b2["iso_db"], 27.84, abs_tol=0.01)
    assert math.isclose(b1["nominal"]["rl_db"], 15.06, abs_tol=0.01)
    assert math.isclose(b2["nominal"]["imb_db"], 0.935, abs_tol=0.01)
