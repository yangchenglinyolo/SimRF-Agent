import pytest

from rf_agent.ordered_phase_gaps import phase_travel, winding_controls


def test_sparse_negative_principal_requires_a_positive_turn():
    blocked = phase_travel([(33, 40, -4.)], 7, 380)
    assert blocked["status"] == "incompatible_measured_gap"
    assert blocked["gaps"][0]["minimum_positive_deg"] == 356
    possible = phase_travel([(33, 84, -4.)], 7, 380)
    assert possible["gaps"][0]["possible_deg"] == [356]
    assert possible["total_span_intervals_deg"] == [[356, 888]]
    assert possible["lower_end_open"] and possible["status"] == "compatible_with_missing_codes"


def test_exactly_coincident_phases_and_multiple_turn_choices():
    assert phase_travel([(0, 1, 0.)], 7, 380)["incompatible_gaps"] == [[0, 1]]
    same = phase_travel([(0, 127, 0.)], 7, 380)
    assert same["total_span_intervals_deg"] == [[360, 360], [720, 720]]
    assert not same["lower_end_open"]
    # The two positive increments are both determined, without a complete measured code table.
    short = phase_travel([(0, 64, 175.), (64, 127, -178.)], 7, 380)
    assert short["total_span_intervals_deg"] == [[357, 357]]
    assert short["status"] == "insufficient_possible_span"


def test_complete_row_and_undefined_measurements():
    data = [(i, i + 1, 3.) for i in range(127)]
    result = phase_travel(data, 3, 380)
    assert result["status"] == "measured_row_meets_phase_targets"
    assert result["total_span_intervals_deg"] == [[381, 381]]
    assert phase_travel(data[:1] + data[3:], 7, 380, undefined=[[1, 2], [2, 3]])["status"] == "undefined_phase"
    with pytest.raises(ValueError):
        phase_travel(data[:1] + data[3:], 7, 380)


def test_unseen_anchor_selection_reuses_frozen_controls():
    low = winding_controls([8,9,63,64,91,92],7)
    high = winding_controls([11,12,63,64,98,99],7)
    assert low["boundary_codes_to_source"] == high["boundary_codes_to_source"] == [0,127]
    assert low["interior_codes_to_source"] == [36]
    assert high["interior_codes_to_source"] == []
    assert winding_controls([],360/127)["interior_codes_to_source"] == []
