from itertools import combinations
import numpy as np
import pytest
from rf_agent.voltage_step_margin import VoltageStepSearch
from rf_agent.robust_voltage_steps import interval_evidence


def test_quantized_margin_and_edits_match_exhaustive_fixed_table_search():
    g=np.arange(10,22)
    b=g[[0,2,5,6,11]]
    angles=np.array([np.arange(len(g))*1.10,np.arange(len(g))**1.2*.84])
    z=.4*np.exp(1j*np.deg2rad(angles[:, :, None]))
    search=VoltageStepSearch(g,b,z,'lo',[0,2,4])
    paths=[]
    for mid in combinations(range(1,len(g)-1),3):
        ids=np.array([0,*mid,11])
        if ids[2]!=5:continue
        peak=np.diff(angles[:,ids],axis=1).max()
        paths.append((peak,np.count_nonzero(g[ids]!=b),sum((g[ids]-b)**2)))
    threshold=search.minimum_limit()
    assert threshold==np.ceil(min(p[0] for p in paths)*100)/100
    assert not search.feasible(threshold-.01)
    chosen=search.select(threshold)
    assert (len(chosen['edits']),chosen['squared_centivolts'])==min(p[1:] for p in paths if p[0]<=threshold)


def test_voltage_search_rejects_invalid_phase_order_and_preserves_power_ceiling():
    g=np.arange(7)
    z=np.exp(1j*np.deg2rad(g*.9))[None,:,None]*.4
    z[:,3]*=2
    q=VoltageStepSearch(g,g[[0,2,4,6]],z,'lo',[0,3])
    assert not q.valid[3]
    with pytest.raises(ValueError,match='increasing phase'):
        VoltageStepSearch(g,g[[0,2,4,6]],z[:,::-1], 'lo',[0,3])


def test_endpoint_phase_budget_identifies_boundary_that_cannot_stay_frozen():
    g=np.arange(4)
    z=np.exp(1j*np.deg2rad([0.,7.6,15.4,19.]))[None,:,None]
    hit,=interval_evidence(g,g,z)
    assert (hit['start'],hit['end'],hit['requires_moving_a_boundary'])==(0,2,True)
    assert hit['endpoint_mean_deg']==pytest.approx(7.7)
