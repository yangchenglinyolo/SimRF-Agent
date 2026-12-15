import numpy as np
import pytest

from rf_agent.input_matching import common_source_bound, delivered
from rf_agent.pillbox_power import nodes, power_inwards
from rf_agent.tandem_inset_match import chain, cascade_input
from rf_agent.tandem_high_result import summarize_probe


def test_common_input_distinguishes_individual_matching_from_a_shared_match():
    r=np.array([.5j,-.5j]); t=np.array([.3,.3])
    result=common_source_bound(r,t)
    assert result['lower']==pytest.approx(.3)
    assert result['upper']-.3<=1e-6
    assert set(result['upper_codes'])=={0,1}
    for z in [r[:1],np.array([.56+.32j])]:
        row=common_source_bound(z,t[:1]);w=complex(*row['source'])
        assert row['upper']==pytest.approx(t[0]/(1-abs(z[0])**2))
        assert abs(w-z[0].conjugate())<.002
        assert delivered(z,t[:1],w).item()==pytest.approx(row['lower'])


def test_three_disk_certificate_against_an_independent_angular_search():
    r=.5*np.exp(2j*np.pi*np.arange(3)/3);t=np.full(3,.30)
    q=common_source_bound(r,t,tolerance=1e-7)
    w=np.linspace(0,.99,100)[:,None]*np.exp(1j*np.linspace(0,2*np.pi,541))
    assert delivered(r,t,w[...,None]).min(axis=-1).max()==pytest.approx(q['lower'])
    assert len(q['upper_codes'])==3
    assert q['upper']-q['lower']<=1e-7
    assert common_source_bound([1],[0.])['upper']==0.
    with pytest.raises(ValueError):common_source_bound([.9],[.6])


def test_flux_coordinates_use_si_area_and_outward_normals():
    bounds=[-.5,-.25,-.1,.5,.25,.1]
    p,a=nodes(bounds,np.empty((0,6)),4)
    # F=(x,y,z) in metres has divergence 3; inward flux is -3 times the box volume.
    assert power_inwards(p*.001,a)==pytest.approx(-3e-10,abs=1e-18)
    assert np.allclose(a.sum(axis=0),0,atol=1e-16)


def test_field_power_gates_use_the_selected_adaptive_frequency():
    spots=np.array([[[.2,.1],[.1,.2]],[[.85,.1],[.1,.85]]],complex)
    passes=np.stack([spots[0],spots[1],spots[1]])
    assert summarize_probe(spots,passes,1,.5)['decision']=='unresolved'
    with pytest.raises(AssertionError):summarize_probe(spots,passes,0,.5)


def test_input_deembedding_preserves_the_original_complex_wave():
    a=np.array([[.1j,.85+.1j],[.85+.1j,-.03j]])
    b=np.array([[-.2+.1j,.5j],[.5j,.12]])
    through=chain(a)@np.linalg.inv(chain(a))
    s21,s11=cascade_input(b,through)
    assert s21==pytest.approx(b[1,0]) and s11==pytest.approx(b[0,0])
    s21,s11=cascade_input(b,chain(a))
    assert s21==pytest.approx(a[1,0]*b[1,0]/(1-a[1,1]*b[0,0]))
    assert s11==pytest.approx(a[0,0]+a[0,1]*b[0,0]*a[1,0]/(1-a[1,1]*b[0,0]))
