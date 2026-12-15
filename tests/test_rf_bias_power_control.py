import numpy as np
import pytest
from rf_agent.two_port_matching import matching_limits
from rf_agent.b_bias_diagnosis import select
from rf_agent.b_bias_evidence import assess
from rf_agent.midpoint_power_span import compare
from rf_agent.resistor_site_contrast import compare_sites
from rf_agent.resistor_terminal_voltage import compare_power,relative_phase
from rf_agent.b_bias_replay import compare_forecast
from rf_agent.bias_field_sensitivity import slope


def test_bilateral_limit_has_an_independently_maximized_witness():
    s=np.array([[.7+.2j,.13-.09j],[.13-.09j,-.15+.4j]])
    a,b,c,d=s.ravel()
    limit=matching_limits(s)
    # Search four real coordinates without using the analytic reflection coefficients.
    center=np.zeros(4);width=1.
    for _ in range(12):
        offsets=np.linspace(-width,width,9)
        x=np.meshgrid(*(value+offsets for value in center),indexing='ij')
        gs=x[0]+1j*x[1];gl=x[2]+1j*x[3]
        gain=abs(c)**2*(1-abs(gs)**2)*(1-abs(gl)**2)/abs((1-a*gs)*(1-d*gl)-b*c*gs*gl)**2
        gain[(abs(gs)>=1)|(abs(gl)>=1)]=-np.inf
        best=np.unravel_index(np.argmax(gain),gain.shape);center=[v[best] for v in x]
        width*=.3
    assert limit['bilateral']==pytest.approx(gain[best],abs=1e-9)
    assert limit['bilateral']>max(limit['output_only'],limit['input_only'])


def test_unilateral_and_isolated_passive_ports():
    s=np.array([[.4j,0],[.15,-.3]])
    assert matching_limits(s)['bilateral']==pytest.approx(.15**2/(1-.4**2)/(1-.3**2))
    s[1,0]=0
    assert matching_limits(s)['bilateral']==0
    with pytest.raises(ValueError,match='strictly dissipative'):
        matching_limits([[0,1.2],[1.2,0]])


def test_bias_screen_requires_two_predicted_directions_before_ranking():
    assert select([1,2,3,4],2,[.2,.1,.25,.01],[.15,.2,.13,.01])==2
    assert select([1,2,3],2,[.2,.1,.09],[.3,.2,.05])==2


def test_failed_field_validation_retains_independent_output_claim():
    p=np.array([[[.1,.1,.1],[.2,.16,.17]],[[.1,.1,.1],[.21,.17,.18]]])
    boxes=np.broadcast_to(np.array([[.2,.12],[.201,.121]])[:,:,None],(2,2,6)).copy()
    controls=np.ones((2,2),bool);errs=np.full((2,2),.015)
    record=assess(p,boxes,errs,controls)
    assert record['joint_outcome']=='supported'
    assert record['neighborhood_at_3600mhz']['upper']<0
    controls[1,1]=False
    record=assess(p,boxes,errs,controls)
    assert record['joint_outcome']=='unresolved' and record['output_difference'][-1]['sign']=='increase'
    p[:,:,2]=[[.2,.1],[.2,.11]]
    assert assess(p,boxes,errs,controls)['joint_outcome']=='contradicted'


def test_midpoint_power_bracket_keeps_phase_wrap_and_unresolved_endpoints():
    power=np.full((2,2,2,11),.2)
    power[:,1]=.95
    power[0,1,0,1]=.87
    power[:,1,0,2]=.4
    power[:,1,0,3]=.1
    phase=np.zeros_like(power);phase[0,1]=179.;phase[1,1]=-179.
    result=compare(np.sqrt(power)*np.exp(1j*np.deg2rad(phase)))[0]
    assert result['endpoint_bracket_unresolved_mhz']==[3420]
    assert result['endpoint_bracket_missed_mhz']==[3440,3460]
    assert result['reversed_order_mhz']==[3460]
    assert result['switch_mesh_change_deg'][0]==pytest.approx(2.)
    assert len(result['near_phase_wrap_mhz'])==11


def test_separate_resistors_can_move_opposite_ways_when_their_sum_is_constant():
    values=np.broadcast_to(np.array([[[.03,.06],[.05,.04]],[[.03,.06],[.052,.038]]])[...,None],(2,2,2,6))
    controls=np.ones((2,2),dtype=bool)
    scales=np.full((2,2),.002)
    result=compare_sites(values,scales,controls)
    assert result['direction']=='opposite'
    assert result['interval_w']['BLoad0R']['sign']=='increase'
    assert result['change_1_minus_change_0_w']['upper']<0
    table=np.full((2,2,3),.1)
    for i,key in enumerate(result['sites']):
        expected=assess(table,values[:,:,i],scales,controls)['neighborhood_at_3600mhz']
        for limit in ('upper','lower'):
            assert result['interval_w'][key][limit]==pytest.approx(expected[limit])
    controls[0,0]=False
    assert compare_sites(values,scales,controls)['change_1_minus_change_0_w']==dict(sign='unresolved')


def test_mesh_count_and_port_scale_limit_claim_about_the_larger_change():
    flux=np.full((1,2,2,6),.05)
    flux[:,1,0]+=.02;flux[:,1,1]+=.02001
    one=compare_sites(flux,[[.005,.005]],[[True,True]])
    assert one['mesh_count']==1 and one['direction']=='both_increase'
    assert one['change_1_minus_change_0_w']['sign']=='unresolved'
    other=flux.copy();other[:,1,1]=.04
    two=compare_sites(np.concatenate([flux,other]),[[0,0],[0,0]],[[True,True]]*2)
    assert two['interval_w']['BLoad1R']['sign']=='unresolved'
    with pytest.raises(ValueError):
        compare_sites(flux[...,0:5],[[0,0]],[[True,True]])


def test_peak_terminal_voltage_uses_half_power_factor_and_keeps_box_separate():
    row=compare_power(np.full(9,10j),np.zeros(9),0,np.ones(6),0)
    assert row['terminal_w']==[1.,1.]
    assert row['neighborhood_minus_terminal_w']['sign']=='unresolved'
    row=compare_power(np.full(9,2j),np.zeros(9),.01,np.full(6,.06),.03)
    assert row['terminal_w'][0]<.04<row['terminal_w'][1]
    assert row['neighborhood_minus_terminal_w']['lower']>0


def test_terminal_phase_tracks_crossing_of_principal_angle_and_small_signals():
    v=np.exp(1j*np.deg2rad([-179,179,178]*3))
    r=relative_phase(v,np.ones(9),np.zeros(9),np.zeros(9))
    assert r['resolved'] and r['interval_deg']==pytest.approx([178,181])
    assert not relative_phase(v*0,np.ones(9),np.zeros(9),np.zeros(9))['resolved']


def test_reciprocal_product_uses_both_peak_voltages_without_conjugation():
    volts = np.zeros((2, 2, 3), dtype=complex)
    volts[:, 0] = 10
    result = slope(1, .001, volts, np.zeros_like(volts.real))
    assert result['ds21']['real'] == pytest.approx(-.025)
    assert result['power_slope'] == pytest.approx(-.05)
    assert result['path_envelope']['sign'] == 'decrease'
    volts[:, 0] = 10j
    rotated = slope(1, .001, volts, np.zeros_like(volts.real))
    assert rotated['power_slope'] == pytest.approx(.05)
    volts[1, 0, 0] *= -1
    assert slope(1, .001, volts, np.zeros_like(volts.real))['path_envelope']['sign'] == 'unresolved'


def test_forecast_scores_endpoint_separately_from_local_tangent():
    observed = dict(direct_mhz=[3400, 3500], output_difference=[
        dict(lower=-.11, upper=-.08, sign='decrease'),
        dict(lower=-.01, upper=.01, sign='unresolved')])
    prediction = dict(rows=[dict(mhz=mhz, ads_endpoint_power_change=-.1, path_envelope=dict(sign='increase'))
                            for mhz in observed['direct_mhz']])
    first, second = compare_forecast(observed, prediction)
    assert first['ads_endpoint_sign'] == 'agrees'
    assert first['local_tangent_vs_endpoint'] == 'opposite'
    assert first['native_minus_ads_endpoint'] == pytest.approx([-.01, .02])
    assert second['ads_endpoint_sign'] == second['local_tangent_vs_endpoint'] == 'unresolved'
