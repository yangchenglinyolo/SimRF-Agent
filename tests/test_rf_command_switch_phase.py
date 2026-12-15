import numpy as np
import pytest

from rf_agent.command_switch_phase import circular,common_rotation,measure,repeat


def test_minimum_covering_arc_handles_angle_wrap_and_more_than_a_semicircle():
    matrix=np.array([[179.,0.],[-179.,120.],[178.,-120.]])
    radius,offset,indices=common_rotation(matrix)
    np.testing.assert_allclose(radius,[1.5,120.])
    np.testing.assert_allclose(np.max(abs(circular(matrix+offset)),axis=0),radius)
    assert set(indices[:,0])=={1,2}
    np.testing.assert_allclose(common_rotation(matrix[:1])[0],0,atol=1e-12)


def test_switch_angle_closure_survives_a_reference_delay_and_detects_code_dependence():
    f=np.arange(3400,3601,20)
    phase=np.stack([178.+.1*(f-3500),-176.+.2*(f-3500)])
    z=np.empty((2,2,len(f)),complex)
    z[:,0]=.4*np.exp(1j*np.deg2rad(.73*(f-3500)))
    z[:,1]=2*z[:,0]*np.exp(1j*np.deg2rad(phase))
    m=measure(f,[63,64],['low','high'],z)
    np.testing.assert_allclose(m['interaction_deg'],circular(phase[1]-phase[0]),rtol=0,atol=1e-12)
    assert m['rows'][1]['center_delay_ns']==pytest.approx(-.2/.36)
    assert m['rows'][0]['delay_max_error_deg']<1e-10
    assert m['rows'][0]['endpoint_bracket_mhz']==[]
    np.testing.assert_allclose(m['common_correction_floor_deg'],common_rotation(phase)[0],rtol=0,atol=1e-12)
    controls=repeat(m,m,m['interaction_deg'])
    assert controls['circuit_resolved_better_mhz']==[int(freq) for freq,v in zip(f,m['interaction_deg']) if abs(v)>1e-11]


def test_mesh_interval_uses_circular_difference_at_branch_cut():
    coarse=dict(codes=[0,127],levels=[4,0],mhz=[3400,3500],interaction_deg=[179.,0.])
    fine=dict(coarse,interaction_deg=[-179.,1.])
    result=repeat(coarse,fine,[178.,1.])
    assert result['mesh_change_deg']==[2.,1.]
    assert result['common_floor_interval_deg']==[[88.5,0.],[90.,1.]]
    assert result['unresolved_mhz']==[3500]
