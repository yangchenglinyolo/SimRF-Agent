"""Phase-first acceptance may only credit ordered common coverage on a single frozen codebook."""
import json
import numpy as np
import pytest
from rf_agent.dual_hybrid_power_correction import phase_priority, window_summary
from rf_agent.dual_hybrid_winding import interval_probes
from rf_agent.dual_hybrid_phase_power_search import power_pair_metrics
from rf_agent.dual_hybrid_topology_result import endpoint_common_limit
from rf_agent.dual_hybrid_stub_load import tee_fixture
from rf_agent.mxd_loads import impedances,fixture_response
from rf_agent.dual_hybrid_steps import phase_steps,joint_limits
from rf_agent.dual_hybrid_code_allocation import anchor_budget,voltage_table,band_step_budget


def test_a_hidden_turn_with_equal_endpoint_phasors_requires_native_interior_probes():
    codes=[0,32,59,90,127]
    phase=np.interp(np.arange(128),[0,32,59,127],[0,12,372,395])
    dense=np.exp(1j*np.deg2rad(phase))
    risks=interval_probes(codes,dense[codes],{"fixture":dense})
    gap,=[r for r in risks if r["interval"]==[32,59]]
    assert gap["predicted_travel_deg"]["fixture"]==pytest.approx(360)
    assert abs(gap["native_step_deg"])<1e-8
    assert "fixture" in gap["reasons"]
    assert len(gap["additional"])>=4
    assert all(32<c<59 for c in gap["additional"])


def test_an_adjacent_reverse_command_and_a_zero_phasor_are_not_smoothed():
    codes=[0,40,41,60,127]
    measured=np.exp(1j*np.deg2rad([0,30,25,70,85]))
    measured[-1]=0
    rows=interval_probes(codes,measured,{})
    assert rows[0]["interval"]==[40,41] and not rows[0]["additional"]
    assert rows[0]["native_step_deg"]==pytest.approx(-5)
    assert rows[1]["native_step_deg"] is None and rows[1]["reasons"]==["undefined_phase"]


def test_power_pairs_require_common_ordered_phase_and_a_global_gap():
    angles=np.linspace(0,390,128)
    p0=np.linspace(.22,.32,128)
    p1=np.linspace(.68,.9,128)
    z=np.sqrt([p0,p1,p1,p1])*np.exp(1j*np.deg2rad([angles,angles+5,angles+60,angles[::-1]]))
    good,overlap,gap,valid=power_pair_metrics(z,380)
    assert good[0,1] and overlap[0,1]==pytest.approx(385)
    assert gap[0,1]==pytest.approx(.68-.32)
    assert not good[0,2] and overlap[0,2]==pytest.approx(330)
    assert not valid[3] and not good[0,3]


def test_endpoint_bound_uses_common_reference_and_retains_unseen_turn_ambiguity():
    assert endpoint_common_limit([[170,-160],[-175,-145]])==pytest.approx(375)
    assert endpoint_common_limit([[0,3],[0,25]])==pytest.approx(363)
    assert endpoint_common_limit([[12,-18],[12,-18]],sign=-1)==pytest.approx(390)
    assert endpoint_common_limit([[0,-50],[0,-50]])==pytest.approx(310)


def test_absorber_stub_spans_both_co_directed_sheets():
    rng=np.random.default_rng(57)
    s=(rng.normal(size=(10,10))+1j*rng.normal(size=(10,10)))*.04
    s=(s+s.T)/2
    f=3.5
    ga=.72j;gb=-.54j
    a1,a2,b=impedances(f,ga,gb,phase_l1_nh=2.,phase_l2_nh=.82)
    np.testing.assert_allclose(tee_fixture(s,f,ga,gb,0,2.),fixture_response(s,f,ga,gb,phase_l1_nh=2.,phase_l2_nh=.82),atol=1e-14)
    y=np.diag([1/a1,1/a2,1/50,1/b]*2)
    # In each absorber Vstub=Vr+Vb, with the same shunt current in the two sheet ports.
    for i in (2,6):y[i:i+2,i:i+2]+=.009j
    gamma=np.linalg.solve(np.eye(8)+50*y,np.eye(8)-50*y)
    expected=s[:2,:2]+s[:2,2:]@np.linalg.solve(np.eye(8)-gamma@s[2:,2:],gamma@s[2:,:2])
    np.testing.assert_allclose(tee_fixture(s,f,ga,gb,.009j,2.),expected,atol=1e-14)


def test_step_checker_separates_missing_codes_from_proven_large_steps():
    z=np.exp(1j*np.deg2rad([170,-170,-172,-105]))
    r=phase_steps([0,10,11,127],z,4)
    assert r['observed_adjacent']==1 and r['measured_reverse_count']==1
    assert r['worst_observed']['signed_principal_deg']==pytest.approx(-2)
    assert r['sparse'][0]['single_step_lower_bound_deg']==pytest.approx(2)
    assert r['full_rms_step_error_deg'] is None
    assert phase_steps([0,127],z[[0,-1]],4)['ordered_criterion_status']=='unresolved'
    curve=np.exp(1j*np.deg2rad(np.linspace(0,380,128)))
    assert phase_steps(list(range(128)),curve,3)['full_rms_step_error_deg']==pytest.approx(0,abs=1e-12)


def test_anchor_budget_preserves_limiting_frequencies_when_reallocating():
    from itertools import product
    codes=[0,68,69,127]
    obs={'rows':[dict(mhz=f,variant='baseline',level=lv,**phase_steps(codes,np.exp(1j*np.deg2rad(angles)),4))
                 for lv,(f,angles) in product(['low','high'],[(3400,[0,60,90,160]),(3600,[0,90,100,150])])]}
    joint=anchor_budget(obs)[-1]
    assert joint['required_at_4_deg']==23+8+18
    assert sum(r['allocated'] for r in joint['retained_intervals'])==127
    # A fine grid is needed for this synthetic allocation inside the narrow measured interval.
    volts=np.linspace(.1,12.8,12701)
    z=np.exp(1j*np.deg2rad(np.linspace(0,390,len(volts))))[None,:]
    idx=voltage_table(joint['retained_intervals'],volts,z)
    assert len(np.unique(idx))==128 and np.all(np.diff(idx)>0)
    assert {0,6800,6900,12700}<=set(idx)


@pytest.mark.parametrize('first_deg,frequencies,step_status,joint_pass', [
    (7, list(range(3400,3601,4)), 'passes', True),
    (-7, list(range(3400,3601,4)), 'passes', False),
    (0, list(range(3400,3601,4)), 'passes', False),
    (7.01, list(range(3400,3601,4)), 'exceeds', False),
    (7, [3400,3500,3600], 'unresolved', False),
])
def test_joint_acceptance_checks_inclusive_step_direction_and_band(first_deg,frequencies,step_status,joint_pass):
    # Both levels span 380 degrees on the same reference. Only the first transition varies.
    phases=np.r_[0,np.linspace(first_deg,380,127)]
    levels=['middle','high']
    signals={}
    rows={}
    for level,power in zip(levels,[.3,.9]):
        trace=np.sqrt(power)*np.exp(1j*np.deg2rad(phases))
        signals['reference',level]={c:np.full(len(frequencies),z) for c,z in enumerate(trace)}
        observed=phase_steps(list(range(128)),trace,7)
        for f in frequencies:
            rows['reference',level,f]=observed
    budget=[dict(variant='reference',levels=levels,retained_intervals=[
        dict(max_observed_separation_deg=abs(v)) for v in np.diff(phases)])]
    result,=joint_limits(signals,frequencies,rows,budget,7,380)['variants']
    assert result['joint_accepted'] is joint_pass
    assert result['magnitude_limit_status']==step_status
    assert result['actual_reversals_over_sampled_frequencies']==(2*len(frequencies) if first_deg<0 else 0)
    if joint_pass:
        assert result['power_at_verified_points'][0]['minimum_power_separation']==pytest.approx(.6)
        accepted,=joint_limits(signals,frequencies,rows,budget,7,380,[.3,.9])['variants']
        assert accepted['joint_accepted'] and accepted['phase_and_step_accepted']
        # A single paired power miss leaves the phase and step verdict unchanged.
        signals['reference','high'][37][-1] *= .8
        failed,=joint_limits(signals,frequencies,rows,budget,7,380,[.3,.9])['variants']
        assert failed['phase_and_step_accepted'] and not failed['joint_accepted']
        assert failed['power_bracket']['frequencies'][-1]['upper_target_missed_codes']==[37]


def test_sparse_power_bracket_retains_code_identity_and_missing_tiers():
    from rf_agent.command_power_bracket import assess
    f=[3500]
    a={8:np.sqrt([.05]),9:np.sqrt([.4])}
    b={9:np.sqrt([.98]),10:np.sqrt([.99])}
    q=assess(a,b,f,[.3,.9])
    assert q['paired_codes']==[9] and q['endpoint_status']=='observed_miss'
    assert q['frequencies'][0]['paired_codes_in_bracket']==[]
    assert q['frequencies'][0]['smallest_same_code_span']['span']==pytest.approx(.58)
    partial=assess({8:a[8]}, {}, f, [.3,.9])
    assert partial['endpoint_status']=='incomplete' and partial['paired_codes']==[]
    assert partial['frequencies'][0]['weakest_upper'] is None
    with pytest.raises(ValueError):
        assess(a,b,f,[.9,.3])


def test_same_code_review_uses_verified_native_repeat_at_its_overlapping_frequencies():
    from hub.rag import corpus,rag
    from rf_agent.capabilities import invoke
    if not rag.DATABASE.exists() or not (corpus.ROOT/'runs/rf_agent/dual-hybrid-35/order_cross_v2/mp5_c119/points.s2p').is_file():
        pytest.skip("The chapter's archived HFSS runs are unavailable")
    args=dict(case_id="dual35-phase-first-l1-screen", phase_step_deg=7, phase_goal_deg=380, preferred_power=[.3,.9])
    review=invoke("rf_dual_hybrid_coverage",args)
    repeat,=review['direct_repeats']
    pair,=repeat['pairs']
    assert pair['code']==119 and repeat['direct_mhz']==list(range(3400,3501,4))
    assert pair['original'][0]['margin']<0<pair['direct'][0]['margin']
    bracket=review['joint_acceptance']['variants'][0]['power_bracket']['frequencies']
    assert 119 not in bracket[0]['same_code_order_reversed']
    assert all(s['project']!=s['parent_project'] and s['export']!=s['parent_export'] for s in repeat['sources'])
    # A different physical design reuses code numbers and has no such repeat.
    other=invoke("rf_dual_hybrid_coverage",dict(args,case_id="dual35-phase-first-interior"))
    assert not other.get('direct_repeats')


def test_common_voltage_grid_budget_enforces_the_same_ordered_edges_at_each_frequency():
    z=np.exp(1j*np.deg2rad([[0,7,7,14],[0,0,7,14]]))
    assert band_step_budget(z,7,3)==dict(exact_command_count_feasible=True,minimum_intervals=2,maximum_intervals=3)
    # Each trace separately has a two-step route, but they require different middle voltages.
    z=np.exp(1j*np.deg2rad([[0,7,13,14],[0,1,7,14]]))
    assert band_step_budget(z,7,3)==dict(exact_command_count_feasible=False,minimum_intervals=3,maximum_intervals=3)
    crossing=np.exp(1j*np.deg2rad([[175,179,183,187],[175,176,178,188]]))
    assert band_step_budget(crossing,7,3)['minimum_intervals'] is None

def test_phase_overlap_gates_power_and_sparse_commands_cannot_certify():
    grid=[3400,3500,3600]
    for codes in (list(range(128)), [0,32,64,96,127]):
        phases=np.deg2rad(np.asarray(codes)*395/127)[:,None]
        response=np.broadcast_to(np.exp(1j*phases),(len(codes),len(grid)))
        lo,mid,hi=(response*np.sqrt(power) for power in (.1,.29,.91))
        # In the middle column, a power change also rotates the high state by 75 degrees.
        hi[:,1]*=np.exp(1j*np.deg2rad(75))
        data=[dict(mhz=f,ordered=len(codes),common_phase_deg=np.float64(310)) for f in grid]
        names=[[label+str(c) for c in codes] for label in ('low','mid','high')]
        win=window_summary(data,codes,[lo,mid,hi],names,[3400,3600],1)
        result=phase_priority(win,data,[lo,mid,hi],1,380,[.3,.9])
        json.dumps(result,allow_nan=False)
        assert result['center']['common_deg']==pytest.approx(320)
        assert result['phase_passing_points']==2
        assert result['phase_passing_power']['points_bracketing_preference']==2
        assert result['all_codes_verified']==(len(codes)==128)
        assert not result['band_phase_verified']
        with pytest.raises(ValueError,match="Endpoints"):
            window_summary(data,codes,[lo,mid,hi],names,[3410,3600],1)
