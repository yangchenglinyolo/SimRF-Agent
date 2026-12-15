import numpy as np
import pytest
from rf_agent.fixed_command_conflicts import compare, retained_commands


def phasor(degrees, power=1.):
    return np.sqrt(power)*np.exp(1j*np.deg2rad(degrees))


def test_same_code_set_throughout_band():
    book={0:phasor([0,0]),1:phasor([3,9]),2:phasor([11,12])}
    assert retained_commands(book,7)["minimum_changed"]==1
    assert retained_commands(book,7)["example_retained"]==[[0,0],[2,0]]
    for j in range(2):
        row=retained_commands({k:v[j] for k,v in book.items()},7)
        assert row["minimum_changed"]==1


def test_one_mesh_realization_of_middle_command_for_both_edges():
    result=retained_commands({0:phasor([0]),1:phasor([[5],[25]]),2:phasor([30])},7)
    assert result["minimum_changed"]==1
    assert result["optimal_state_paths"]=="2"
    assert result["in_every_optimal_path"]==[1]
    assert result["absent_from_all_optimal_paths"]==[]


def test_strictly_positive_wrap_and_missing_endpoints():
    assert retained_commands({1:[1],52:[1]},7)["minimum_changed"]==1
    assert retained_commands({1:[1],53:[1]},7)["minimum_changed"]==0
    with pytest.raises(ValueError,match="Undefined"):
        retained_commands({4:[0]},7)


def test_power_targets_and_historical_middle_tier():
    b={5:phasor([0,0],.5),6:phasor([1,1],.95)}
    hi=compare(b,7,"high",[.3,.9])["with_power_endpoint"]
    assert hi["power_incompatible_codes"]==[5]
    assert hi["minimum_changed"]==1
    assert compare(b,7,"middle",[.3,.9])["with_power_endpoint"] is None
