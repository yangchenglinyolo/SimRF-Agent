import numpy as np
import pytest

from rf_agent.circular_power_gaps import circular_gap


def test_empty_power_class_single_angle_duplicates_and_threshold_equality():
    empty=circular_gap([0,90],[.2,.4],.55)
    assert (empty['status'],empty['max_gap_deg'],empty['arc'])==('no_eligible_state',360.,None)
    one=circular_gap([0,360,90],[.55,.8,.2],.55)
    assert (one['status'],one['hits'],one['distinct_angles'],one['max_gap_deg'])==('one_eligible_angle',2,1,360.)
    assert one['arc']['start_flat_index']==one['arc']['end_flat_index']==0


def test_wraparound_endpoints_and_rotations():
    phase=np.array([65.,80.,120.,280.])
    power=[.55,.25,.7,.8]
    result=circular_gap(phase,power,.55)
    assert result['arc']['start_deg']==120 and result['arc']['end_deg']==280 and result['max_gap_deg']==160
    shifted=circular_gap(phase+150,power,.55)
    assert shifted['arc']['wraps_zero'] and shifted['max_gap_deg']==result['max_gap_deg']
    assert (shifted['arc']['start_flat_index'],shifted['arc']['end_flat_index'])==(2,3)
    equally_spaced=circular_gap([45,135,225,315],[1]*4,.9)
    assert equally_spaced['max_gap_deg']==90


@pytest.mark.parametrize('phase,power,threshold',[
    ([np.nan,30],[0,1],.5),([0,30],[np.inf,1],.5),([0,30],[-1,1],.5),([],[],.3),
    ([0,30],[1],.3),([0],[1],np.nan),([0],[1],0),([1j],[1],.3),
])
def test_invalid_evidence_is_rejected(phase,power,threshold):
    with pytest.raises(ValueError):
        circular_gap(phase,power,threshold)
