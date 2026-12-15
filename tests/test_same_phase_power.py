import numpy as np
import pytest

from rf_agent.same_phase_power import nearest_power_difference


def test_narrow_negative_cell_omitted_by_401():
    phase=np.array([[0,10,10.01,1000],[0,10.01,10.02,1000]])
    power=np.array([[0,0,1,0],[2,.1,2,2]])
    calculated=nearest_power_difference(phase,power,[0,1000])
    r=calculated["worst"]
    assert (r["low_code"],r["high_code"])==(2,1)
    assert r["difference"]==pytest.approx(-.9)
    assert calculated["negative_width_deg"]==pytest.approx(.01)
    grid=np.linspace(0,1000,401)
    low,high=np.abs(phase[:,:,None]-grid).argmin(axis=1)
    assert min(power[1,high]-power[0,low])>0


def test_isolated_tie_lowest_original_code():
    r=nearest_power_difference([[0,2],[2,0]],[[.9,.1],[.2,.95]],[0,2])
    assert r["worst"]["low_code"]==r["worst"]["high_code"]==0
    assert r["worst"]["interval_type"]=="single_target"
    assert r["worst"]["target_deg"]==1
    assert r["worst"]["difference"]==pytest.approx(-.7)
    assert r["negative_width_deg"]==0


def test_duplicates_nonmonotonic_and_discrete_unreachable():
    p=[[1,2,1,0],[1.5,2,0]]
    a=[[.3,.2,.98,.1],[.5,.51,.48]]
    r=nearest_power_difference(p,a,[1,1],.5)
    assert r["status"]=="covered" and r["worst"]["low_code"]==0
    assert r["worst"]["high_code"]==0
    with_holes=nearest_power_difference([[0,2,4],[2,4,6]],[[1]*3,[1]*3],[-1,7],.125)
    assert with_holes["status"]=="partially_covered"
    assert with_holes["eligible_width_deg"]==.25
    assert with_holes["unreachable_width_deg"]==7.75
    assert any(g["interval_deg"]==[2.125,3.875] and g["closed"]==[False,False]
               for g in with_holes["unreachable_ranges"])
    assert nearest_power_difference([[0,1],[2,3]],[[1,2],[3,4]],[0,1])["worst"] is None
    assert nearest_power_difference(p,a,[1,1],0)["status"]=="no_eligible_target"


def test_rotation_keeps_power_and_original_code_pair():
    phase=np.array([[0,3,2,9],[-1,4,8,11]],dtype=float)
    power=[[.1,.4,.8,.7],[.2,.3,.9,.2]]
    a=nearest_power_difference(phase,power,[0,9])
    b=nearest_power_difference(phase+400,power,[400,409])
    for k in ("difference","low_code","high_code","power_ratio"):
        assert a["worst"][k]==b["worst"][k]
    assert a["negative_width_deg"]==b["negative_width_deg"]


@pytest.mark.parametrize("target,tolerance", [([1,0],None),([0,np.nan],None),([0,1],-.01)])
def test_invalid_matching_domain(target,tolerance):
    with pytest.raises(ValueError):nearest_power_difference([[0,1]]*2,[[.5,.6]]*2,target,tolerance)
