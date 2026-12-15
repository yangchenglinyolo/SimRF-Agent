from copy import deepcopy
from pathlib import Path
from itertools import combinations

import numpy as np
import pytest

from rf_agent.dual_hybrid_tandem import audit_rectangles, layout_from_ads
from rf_agent.dual_hybrid_code_allocation import fit_ordered_center_indices
from rf_agent.tandem_coupon_evidence import printed_link_plan, check_launches
from rf_agent.tandem_board_evidence import transfer_contributions
from rf_agent.dual_hybrid_states import loaded
from rf_agent.printed_line_readback import require_saved_line
from rf_agent.tandem_loaded_step import landing_plan, step_metrics
from rf_agent.tandem_phase_budget import calibrate_row
from rf_agent.tandem_power_ledger import incident_ledger
from rf_agent.tandem_terminal_audit import finite_change,load_response
from rf_agent.tandem_branch_result import path_metrics,phase_insertion
from rf_agent.rlc_overlap_screen import exposed_lengths


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/rf_agent/dual-hybrid-35/coupler_s4p_ads/coupled_hybrid_wrk/data/portable_tandem_w21/generated.net'


def test_native_ads_pin_order_and_independent_copper_nets():
    text = SOURCE.read_text(encoding='utf-8')
    out = layout_from_ads(text)
    assert [p['net'] for p in out['terminals']] == ['Through','Coupled','Through','Coupled']
    assert out['audit']['minimum_gap_mm'] == pytest.approx(.1)
    for line in out['centerlines'].values():
        assert sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip(line,line[1:])) == pytest.approx(8.)
    with pytest.raises(ValueError,match='backwards'):
        layout_from_ads(text.replace('AU1 AOB AV1 AOT','AU1 AV1 AOB AOT'))
    with pytest.raises(ValueError,match='clearance'):
        layout_from_ads(text,7.8)


def test_fold_connectivity_does_not_accept_corner_contact_or_a_short():
    parts = layout_from_ads(SOURCE.read_text(encoding='utf-8'))['rectangles']
    broken = deepcopy(parts)
    leg = next(p for p in broken if p['name']=='UFold')
    leg['bounds'][1] += .1
    with pytest.raises(ValueError,match='Disconnected'):
        audit_rectangles(broken,.1)
    short = deepcopy(parts)
    next(p for p in short if p['name']=='Core1Upper')['bounds'][1] -= .2
    with pytest.raises(ValueError,match='short'):
        audit_rectangles(short,.1)


def test_physical_launches_expose_two_shorts_and_bound_a_printed_repair():
    text=SOURCE.read_text(encoding='utf-8')
    plan=printed_link_plan(layout_from_ads(text))
    assert [(v['port'],v['copper']) for v in plan['as_drawn']['conflicts']]==[('P1','VFold'),('P4','UFold')]
    assert plan['trial_link_lengths_mm'][::12]==[15.4,17.8]
    layout=layout_from_ads(text.replace('L=8 mm','L=15.4 mm'))
    assert check_launches(layout,plan['terminal_envelopes_mm'])['all_clear']


def test_center_target_fit_enforces_distinct_voltage_codes_and_minimizes_error():
    phase=np.array([0.,3.,3.5,9.,10.,22.,30.])
    target=np.array([0.,8.9,9.1,30.])
    choice=fit_ordered_center_indices(phase,target)
    options=[[0,*pair,len(phase)-1] for pair in combinations(range(1,len(phase)-1),2)]
    cost=lambda indices:np.sum((phase[indices]-target)**2)
    assert list(choice)==min(options,key=cost)


def test_six_port_residual_keeps_reflections_and_reverses_sign_when_models_swap():
    rng = np.random.default_rng(27)
    raw = rng.normal(size=(2, 6, 6)) + 1j * rng.normal(size=(2, 6, 6))
    old, new = (raw + raw.transpose(0, 2, 1)) / 18
    a, b = .7j, -.55 + .1j
    loads = [a, a, b, b]
    forward = transfer_contributions(old, new, loads)
    reverse = transfer_contributions(new, old, loads)
    delta = loaded(new, a, b)[1, 0] - loaded(old, a, b)[1, 0]
    assert len(forward['pairs']) == 21
    assert complex(*forward['delta_ri']) == pytest.approx(delta)
    for first, second in zip(forward['pairs'], reverse['pairs']):
        assert first['ports'] == second['ports']
        np.testing.assert_allclose(first['ri'], -np.array(second['ri']), atol=1e-14, rtol=0)


def test_saved_endpoints_reject_reattached_positions_with_thousandfold_scale():
    def point(z):
        return ("$begin 'GeometryPosition'\nPositionType='OnFace'\nXPosition='-4mm'\n"
                "YPosition='1100um'\nZPosition='"+z+"'\n$end 'GeometryPosition'\n")
    text="$begin 'P1'\n$begin 'IntLine'\n"+point('-.7445mm')+point('.0175mm')+"$end 'IntLine'\n$end 'P1'"
    expected=[[-4,1.1,-.7445],[-4,1.1,.0175]]
    assert require_saved_line(text,'P1','IntLine',expected)==expected
    with pytest.raises(ValueError,match='P1 IntLine'):
        require_saved_line(text.replace('-4mm','-4000mm'),'P1','IntLine',expected)


def test_two_sided_load_lands_and_local_phase_wrap():
    import json
    board=json.loads((ROOT/'runs/rf_agent/dual-hybrid-35/tandem_em/board01/board.json').read_bytes())
    layout=landing_plan(board)
    assert len(layout['sites'])==8 and len(layout['vias'])==4
    assert layout['minimum_copper_gap_mm']==pytest.approx(.1)
    assert layout['sites'][0]['current_line'][1][0] < layout['sites'][0]['current_line'][0][0]
    assert layout['sites'][2]['current_line'][1][0] > layout['sites'][2]['current_line'][0][0]
    a=np.zeros((1,2,2),complex)
    a[:,1,0]=.1*np.exp(1j*np.deg2rad(175))
    b=a*np.exp(1j*np.deg2rad(13))
    assert step_metrics([3.4],a,b)['signed_step_deg']==pytest.approx([13])


def test_fixed_center_table_reduces_edge_step_without_moving_endpoints():
    center=np.linspace(0,390,4097)
    prior=np.rint(np.linspace(1,4095,128)).astype(int)
    p=center[prior]
    angles=np.stack([p+18*np.sin(np.deg2rad(p)),p,p-6*np.sin(np.deg2rad(p))],axis=1)
    z=np.exp(1j*np.deg2rad(angles))
    fixed=calibrate_row(center,prior,z,smoothing=3,damping=.8)
    assert np.all(np.diff(fixed)>0)
    np.testing.assert_array_equal(fixed[[0,-1]],prior[[0,-1]])
    corrected=np.stack([np.interp(center[fixed],p,col) for col in angles.T],axis=1)
    assert np.diff(corrected,axis=0).max()<np.diff(angles,axis=0).max()
    center[8]=np.nan
    with pytest.raises(ValueError):calibrate_row(center,prior,z,smoothing=3,damping=.8)


def test_passive_six_port_assigns_reflections_to_their_own_power_accounts():
    split=np.zeros((6,6),complex)
    # A lossless three-way junction connects P1, P2 and A's first load.
    split[:3,:3]=2/3-np.eye(3)
    g=np.array([[0,0,0,0],[.3+.4j,0,0,0]])
    result=incident_ledger(split,g)
    outgoing=(2/3)/(1+g[:,0]/3)
    np.testing.assert_allclose(result['load'][:,0],abs(outgoing)**2*(1-abs(g[:,0])**2))
    np.testing.assert_allclose(result['output'],abs(2/3+(2/3)*g[:,0]*outgoing)**2)
    np.testing.assert_allclose(result['reflection']+result['output']+result['load'].sum(axis=-1),1)
    np.testing.assert_allclose(result['printed'],0,atol=1e-14)
    with pytest.raises(ValueError):incident_ledger(split,np.full(4,np.nan))


def test_two_reciprocal_drives_recover_a_finite_complex_branch_change():
    rng=np.random.default_rng(4350)
    raw=rng.normal(size=(3,6,6))+1j*rng.normal(size=(3,6,6))
    six=(raw+raw.transpose(0,2,1))/20
    def run(y):
        g=(1-50*y)/(1+50*y)
        return load_response(six,np.broadcast_to(g,(3,4)))
    old=np.array([.01+.013j,.016-.02j,.005,.009])
    new=old+np.array([.006+.003j,.003-.007j,0,0])
    p,v=run(old);q,w=run(new);dy=np.broadcast_to(new-old,(3,4))
    terms=finite_change(v[:,:,0],w[:,:,1],dy)
    np.testing.assert_allclose(terms.sum(axis=1),q[:,1,0]-p[:,1,0],rtol=0,atol=1e-14)
    np.testing.assert_allclose(terms.sum(axis=1),finite_change(v[:,:,1],w[:,:,0],dy).sum(axis=1),rtol=0,atol=1e-14)
    assert (terms[:,2:]==0).all()


def test_ordered_branch_share_handles_cancellation_and_phase_wrap():
    z=np.array([.7*np.exp(1j*np.deg2rad(175)),.4*np.exp(1j*np.deg2rad(-178)),.66*np.exp(1j*np.deg2rad(178))])
    m=path_metrics([3.4],z[:,None])
    assert m['A0_first_step_deg']==pytest.approx([7])
    assert m['A1_after_A0_step_deg']==pytest.approx([-4])
    assert m['total_step_deg']==pytest.approx([3])
    assert m['A0_first_share']==pytest.approx([abs(z[1]-z[0])/(abs(z[1]-z[0])+abs(z[2]-z[1]))])
    inserted=phase_insertion(m)
    assert inserted['qualifying_mhz']==[] and inserted['reversed_mhz']==[3400]
    assert inserted['original_max_step_deg']==pytest.approx(3)


def test_sheet_overlap_uses_exposed_gap_and_respects_reversed_current_line():
    site=dict(bounds=[1.,2.,1.8,3.],current_line=[[1.7,2.5,.035],[1.1,2.5,.035]],ends=['hot','ground'])
    copper=[dict(bounds=[.5,2.,1.2,3.],net='ground'),dict(bounds=[1.6,2.,2.,3.],net='hot')]
    assert exposed_lengths(site,copper)==pytest.approx([.4,.6,.8])
    with pytest.raises(ValueError,match='nets'):exposed_lengths(dict(site,ends=['ground','hot']),copper)

