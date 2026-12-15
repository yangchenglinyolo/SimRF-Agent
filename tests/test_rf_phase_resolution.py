from pathlib import Path
import numpy as np
import pytest

from rf_agent.phase_metrology import compare_paired_steps
from rf_agent.phase_model_gate import design_gate
from rf_agent.paired_phase_evidence import assess_pair
from rf_agent.phase_codebook_sampling import screen
from rf_agent.volume_mesh_identity import fingerprint, material_change
from rf_agent.phase_transfer import DIRECT_MHZ, evaluate, fit_gain
from rf_agent.ordered_phase_diagnosis import diagnose
from rf_agent.phase_repeatability import check_limits, compare_disks, disk, score_repeat


def test_paired_repeatability_requires_positive_lower_and_safe_upper_margin():
    f=np.arange(3400,3601,4);a=.13*np.ones(51,complex);phi=np.full(51,2.)
    gamma=lambda x:a*np.exp(1j*np.deg2rad(x))
    coarse=np.stack([a,gamma(phi)])
    phi[[2,5]]=[.03,6.98];fine=np.stack([a,gamma(phi)])
    sampled=[0,25,50];s0=coarse[:,sampled].copy();s1=fine[:,sampled].copy()
    s1[1,1]*=np.exp(1j*np.deg2rad(.08))
    result=compare_paired_steps(f,coarse,fine,s0,s1)
    assert result['maximum_direct_sweep_gap_deg']==pytest.approx(.08)
    assert set(result['positive_below_7_mhz'])==set(f)-{f[2],f[5]}
    assert result['lower_margin_deg']<0<result['upper_step_deg']-7


def test_design_screen_needs_both_differential_model_and_numerical_calibration():
    assert not design_gate([.1], [.01], None)['ready']
    assert not design_gate([.1,2], [.06,.01], [.01,.01])['ready']
    assert design_gate([-.3,.5], [.02,.04], [.01,.03])['ready']


def test_discrete_anchor_can_reverse_an_interpolated_pass():
    baseline = np.full(51, .14, complex)
    band = np.stack([baseline, baseline * np.exp(1j * np.deg2rad(2))])
    coarse = band[:, [0, 25, 50]].copy()
    fine = coarse.copy()
    coarse[1, 1] *= np.exp(1j * np.deg2rad(1.4))
    fine[1, 1] *= np.exp(-1j * np.deg2rad(1.4))
    result = assess_pair(band, band, coarse, fine)
    assert 3500 in result["sweep_screen_mhz"]
    assert 3500 not in result["positive_below_7_mhz"]
    assert result["direct_checks"][1]["lower_deg"] == pytest.approx(-2.2)
    assert not result["allow_intermediate"]


def test_mesh_fingerprint_preserves_connectivity_under_renumbering(tmp_path:Path):
    points=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
    cells=[[0,1,2,3],[1,2,3,4]]
    def write(file,pts,c):
        rows=[[4,2,2,2,4,*[v+1 for v in tet]] for tet in c]
        flat=', '.join(map(str,np.r_[5,2,np.ravel(rows)]))
        nodes=', '.join(map(str,pts.ravel()))
        file.write_text(f'Number of drawing: 1\nHasCurvElem=false\nElements({flat})\nNodes({nodes})\n',encoding='ascii')
        return fingerprint(file)
    a=write(tmp_path/'a',points,cells);order=np.array([3,2,1,4,0]);rev=np.argsort(order)
    b=write(tmp_path/'b',points[order],[rev[c[::-1]] for c in cells[::-1]])
    assert a==b
    different=write(tmp_path/'c',points,[[0,1,2,3],[0,2,3,4]])
    assert a['vertices_sha256']==different['vertices_sha256'] and a['tetrahedra_sha256']!=different['tetrahedra_sha256']
    assert material_change(tmp_path/'a',tmp_path/'b')['equal']
    assert not material_change(tmp_path/'a',tmp_path/'c')['equal']
    near_boundary=points.astype(float)
    near_boundary[0,0]=4.99999999e-9
    write(tmp_path/'left',near_boundary,cells)
    near_boundary[0,0]=5.00000001e-9
    write(tmp_path/'right',near_boundary,cells)
    assert material_change(tmp_path/'left',tmp_path/'right')['equal']


def test_interior_direct_spot_exposes_a_missed_sign_change():
    a=np.full(51,.13,complex)
    trace=np.stack([a,a*np.exp(1j*np.deg2rad(2))])
    direct=trace[:,[0,25,50]]
    control=trace[:,::10].copy()
    measured=control.copy()
    measured[1,2]=measured[0,2]*np.exp(-1j*np.deg2rad(.2))
    result=assess_pair(trace,trace,direct,direct,interior=(control,measured))
    assert len(result['direct_checks'])==7
    assert result['maximum_direct_sweep_gap_deg']==pytest.approx(2.2)
    assert 3480 not in result['positive_below_7_mhz']
    assert not result['allow_intermediate']


def test_each_power_table_keeps_its_own_commands_and_midpoint_control():
    f=np.arange(3400,3601,4)
    inc=np.full((2,127,51),3.)
    inc[0,10,3]=-1
    inc[1,72,4]=9
    phase=np.concatenate([np.zeros((2,1,51)),np.cumsum(inc,axis=1)],axis=1)
    a=np.stack([np.linspace(1,8,128),np.linspace(2,10,128)])
    result=screen(f,.2*np.exp(1j*np.deg2rad(phase)),a,[1.1,4.7])
    rows={(r['tier'],r['codes'][0]):r for r in result['selected']}
    assert rows[0,10]['minimum_mhz']==3412
    assert rows[1,72]['maximum_mhz']==3416
    for tier,b in enumerate([1.1,4.7]):
        assert rows[tier,63]['b_v']==b and rows[tier,63]['a_v']==a[tier,63:65].tolist()


def test_holdout_reports_unresolved_negative_and_limit_separately():
    f = np.full(11,2.)
    c = f.copy()
    f[:4], c[:4] = [-1,.1,7.3,6.9],[-1.2,-.1,7.2,6.4]
    score = evaluate(DIRECT_MHZ,c,f,f+2,f)
    assert score['unresolved_mhz'] == [3420]
    assert score['reversed_mhz'] == [3400]
    assert score['above_step_mhz'] == [3440]
    assert score['positive_within_step_mhz'] == DIRECT_MHZ[4:].tolist()
    assert score['scaled']['all']['points'] == 11 and score['scaled']['resolved']['points'] == 10
    assert score['verdict'] == 'scaled_lower_error'
    assert fit_gain([2,4,6],[1,2,3]) == .5


def test_holdout_preserves_model_tie_and_all_unresolved_samples():
    f, c = np.zeros(11), np.ones(11)
    result = evaluate(DIRECT_MHZ,c,f,np.ones(11),-np.ones(11))
    assert result['verdict'] == 'unresolved' and result['scaled']['resolved'] is None
    assert result['mean_mae_advantage_interval_deg'] == [-2.,2.]
    with pytest.raises(ValueError):
        evaluate(DIRECT_MHZ[::-1],c,f,c,c)


def test_ordered_diagnosis_uses_the_difference_on_each_mesh():
    def chain(first,second):
        return .14*np.exp(1j*np.deg2rad(np.stack([np.zeros(51),first,first+second])))
    c=chain(np.full(51,1.),np.full(51,1.2))
    f=chain(np.full(51,.2),np.full(51,.4))
    cd,fd=c[:,[0,25,50]].copy(),f[:,[0,25,50]].copy()
    # At the center the second change reverses on both meshes.
    for points in (cd,fd):
        points[2,1]=points[1,1]*np.exp(-1j*np.deg2rad(.7))
    claims=diagnose(c,f,cd,fd)
    assert claims['A0_signed_positive']['direct']['unresolved_mhz']==[3400,3500,3600]
    assert claims['A1_after_A0_signed_positive']['direct']['contradicted_mhz']==[3500]
    assert claims['A1_after_A0_larger_than_A0']['direct']['supported_mhz']==[3400,3600]
    assert claims['A1_after_A0_larger_than_A0']['direct']['contradicted_mhz']==[3500]


def test_empirical_s21_disk_uses_complex_change_and_recovers_a_wrapped_positive_step():
    v = lambda degree: np.exp(1j*np.deg2rad(degree))
    a, b = (disk([(.999*z),z,z]) for z in (v(179),v(-179)))
    result = compare_disks(a,b,7.)
    half = np.rad2deg(np.arcsin(.001))
    assert result['phase_deg'] == pytest.approx([2-2*half, 2+2*half])
    assert result['step_limit'] == 'within'
    inside = score_repeat([a,b],v(179),v(-179))
    assert all(row['inside'] for row in inside['commands']) and inside['within_phase_interval']
    outside = score_repeat([a,b],v(179),v(-168))
    assert not outside['commands'][1]['inside'] and not outside['within_phase_interval']
    assert outside['within_power_interval']


def test_phase_at_zero_and_straddling_upper_limit_are_indeterminate():
    near_null = disk([0, .01, .01])
    control = disk([1,1,1])
    result = compare_disks(near_null,control,7.)
    assert near_null['half_phase_deg'] is None
    assert result['phase_status'] == 'disk_contains_zero' and result['phase_deg'] is None
    assert result['change_power_interval'] == pytest.approx([1-.02**2,1])
    assert score_repeat([near_null,control],0,1)['within_phase_interval'] is None
    assert check_limits(.1,7,7) == 'within'
    assert check_limits(6.9,7.1,7) == 'unresolved'
    assert check_limits(-.1,.1,7) == 'unresolved'
    assert check_limits(0,0,7) == 'outside'
    assert check_limits(7.01,7.1,7) == 'outside'
    crossed = compare_disks(control,disk([-1.001,-1,-1]),7.)
    assert crossed['phase_status'] == 'crosses_phase_cut' and crossed['step_limit'] == 'outside'


def test_fixed_table_coverage_allows_unequal_steps_and_preserves_unknown_turns():
    from rf_agent.fixed_table_phase_span import coverage_from_codes

    # One large and one small step, with the same unwrapped endpoint span.
    delta = np.full(127, (380. - 12. - .5) / 125)
    delta[18], delta[33] = 12., .5
    phi = np.r_[0., np.cumsum(delta)]
    waves = np.exp(1j * np.deg2rad(phi))
    result = coverage_from_codes(dict(enumerate(waves)))
    assert result["full_table"] and result["span_status"] == "supported_by_consecutive_codes"
    assert result["segments"][0]["above_reference"] == 1
    assert result["measured_span_lower_bound_deg"] == pytest.approx(380.)
    endpoints = coverage_from_codes({0: waves[0], 127: waves[-1]})
    assert endpoints["span_status"] == "insufficient_coverage_evidence"
    assert endpoints["measured_span_lower_bound_deg"] == 0.
    reversing = coverage_from_codes(dict(enumerate(np.exp(1j*np.deg2rad([5.,38.,11.,38.])))))
    assert reversing["measured_span_lower_bound_deg"] == pytest.approx(33.)
    assert reversing["segments"][0]["negative_steps"] == 1
