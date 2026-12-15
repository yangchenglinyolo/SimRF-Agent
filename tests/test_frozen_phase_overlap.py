import numpy as np

from rf_agent.frozen_phase_overlap import measure, repeat_overlap


def waves(codes, start, power):
    return {c:np.array([np.sqrt(power)*np.exp(1j*np.deg2rad(start+3*c))]) for c in codes}


def test_both_spans_are_sufficient_but_their_shared_span_is_short():
    low,high = waves(range(128),0,.2),waves(range(128),20,.95)
    row = measure(low,high,[3500],7,380,[.3,.9])["rows"][0]
    assert row["phase_status"] == "shared_goal_incompatible"
    assert row["power_status"] == "measured_rows_reach_power_targets"
    np.testing.assert_allclose(row["maximum_overlap_deg"],361)
    np.testing.assert_allclose([s["switch_deg"] for s in row["fixed_code_switches"]],20)


def test_whole_turn_alignment_and_sparse_ambiguity():
    low,high = waves([0,127],179,.2),waves([0,127],-181,.7)
    row = measure(low,high,[3500],7,380,[.3,.9])["rows"][0]
    assert row["phase_status"] == "depends_on_unmeasured_turns"
    assert row["power_status"] == "observed_endpoint_miss"
    np.testing.assert_allclose([row["minimum_overlap_deg"],row["maximum_overlap_deg"]],[21,741])
    missing = measure({8:np.array([.1j]),9:np.array([.1j*np.exp(.04j)])},{},[3500],7,380,[.3,.9])
    assert missing["rows"][0]["phase_status"]=="missing_endpoint"
    assert not missing["rows"][0]["fixed_code_switches"]


def test_two_mesh_sensitivity_keeps_a_threshold_crossing_unresolved():
    codes = [0, 32, 64, 96, 127]
    def row(offset):
        return measure(waves(codes,0,.2),waves(codes,offset,.95),[3500],7,380,[.3,.9])["rows"][0]
    observed = repeat_overlap(row(2),row(.75),380)
    assert observed["status"] == "unresolved"
    np.testing.assert_allclose(observed["empirical_deg"],[379.,381.5])
    unknown=measure(waves([0,127],0,.2),waves([0,127],0,.95),[3500],7,380,[.3,.9])["rows"][0]
    assert repeat_overlap(unknown,unknown,380)["status"] == "no_unique_shared_path"
