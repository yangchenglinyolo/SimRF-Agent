"""Locate input reflection across a cut between two RF stages, keeping the complex interference term."""
import numpy as np
from .dual_hybrid_input_match import cascade
from .passive_load_power import close_ports


def split_stages(cut):
    s=np.asarray(cut)
    if s.shape[-2:]!=(8,8) or not np.isfinite(s).all():raise ValueError('Expected the registered cut eight-port')
    # P7 is the A output. P8 is the B input including the physical connecting line.
    a=[0,6,2,3];b=[7,1,4,5]
    if max(np.max(abs(s[...,a,:][...,:,b])),np.max(abs(s[...,b,:][...,:,a])))>1e-9:
        raise ValueError('The two open circuit stages remain connected')
    return s[...,a,:][...,:,a],s[...,b,:][...,:,b]


def cascade_loaded(cut,ga,gb):
    a,b=split_stages(cut)
    a=close_ports(a[:,None],[2,3],np.stack([ga,ga],axis=-1))
    b=close_ports(b,[2,3],np.stack([gb,gb],axis=-1))[:,None]
    return cascade(a,b),a,b


def reflection_terms(a,b,combined):
    direct=a[...,0,0]
    returned=a[...,0,1]*b[...,0,0]*a[...,1,0]/(1-a[...,1,1]*b[...,0,0])
    np.testing.assert_allclose(direct+returned,combined[...,0,0],atol=2e-9,rtol=0)
    return dict(a_when_b_matched=float(abs(direct)**2),b_return_squared=float(abs(returned)**2),
                interference=float(2*(direct.conjugate()*returned).real),total=float(abs(combined[...,0,0])**2),
                a_matched_transmission=float(abs(a[...,1,0])**2),b_matched_transmission=float(abs(b[...,1,0])**2))


def command_metrics(z):
    # z is ordered as coupling assumption, power tier, frozen code, frequency.
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=2));step=np.diff(phase,axis=2)
    offset=360*np.rint((phase[:,0,0]+phase[:,0,-1]-phase[:,1,0]-phase[:,1,-1])/720)
    span=np.minimum(phase[:,0,-1],phase[:,1,-1]+offset)-np.maximum(phase[:,0,0],phase[:,1,0]+offset)
    power=abs(z)**2;gap=power[:,1]-power[:,0]
    good=(span>=380)&(step.min(axis=(1,2))>0)&(step.max(axis=(1,2))<=7)&(gap.min(axis=1)>0)&(power[:,0].max(axis=1)<=.30)
    return dict(eligible=bool(good.all()),passed=int(good.sum(axis=1).min()),points=z.shape[-1],span=float(span.min()),
        max_step=float(step.max()),min_step=float(step.min()),low_peak=float(power[:,0].max()),high_floor=float(power[:,1].min()),
        high_peak=float(power[:,1].max()),min_gap=float(gap.min()),max_switch=float(abs(np.angle(z[:,1]*z[:,0].conj(),deg=True)).max()))
