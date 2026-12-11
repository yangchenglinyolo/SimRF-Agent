"""Bound matched-output power under passive terminations at internal S-parameter ports."""
import numpy as np


def close_ports(matrix, ports, gamma):
    """Eliminate fixed loads, keeping the original order of all other ports."""
    a=np.asarray(matrix);g=np.asarray(gamma);ports=list(ports)
    n=a.shape[-1]
    if (a.shape[-2:]!=(n,n) or not ports or len(set(ports))!=len(ports)
            or not set(ports)<=set(range(2,n)) or g.shape[-1]!=len(ports)
            or not np.isfinite(a).all() or not np.isfinite(g).all() or np.any(abs(g)>1+1e-9)):
        raise ValueError('Invalid fixed passive ports')
    keep=[i for i in range(n) if i not in ports]
    b=a[...,ports,:][...,:,ports]
    drive=g[..., :,None]*a[...,ports,:][...,:,keep]
    return a[...,keep,:][...,:,keep]+a[...,keep,:][...,:,ports]@np.linalg.solve(np.eye(len(ports))-g[..., :,None]*b,drive)


def series_resistors(matrix, ohms):
    """Move the internal reference planes beyond independent series resistors at 50 ohms."""
    s=np.asarray(matrix);ohms=np.asarray(ohms)
    if ohms.ndim!=1 or s.shape[-2:]!=(len(ohms)+2,)*2 or np.any(ohms<0) or not np.isfinite(ohms).all():
        raise ValueError('One positive or zero series resistance per internal port is required')
    r=np.diag(ohms/(100+ohms));eye=np.eye(len(ohms));t=eye-r
    d=s[...,2:,2:];u=s[...,:2,2:];v=s[...,2:,:2]
    inv=np.linalg.inv(eye-r@d)
    left=inv@r@v;right=inv@t
    top=np.concatenate((s[...,:2,:2]+u@left,u@right),axis=-1)
    bottom=np.concatenate((t@(v+d@left),r+t@d@right),axis=-1)
    return np.concatenate((top,bottom),axis=-2)


def passive_bound(matrix, weights):
    """Each passive group obeys ||a||² <= ||b||². Positive group weights give an ellipsoid."""
    s=np.asarray(matrix);w=np.asarray(weights)
    if (w.ndim!=1 or s.shape[-2:]!=(len(w)+2,)*2 or not np.isfinite(s).all()
            or not np.isfinite(w).all() or min(w)<=0):
        raise ValueError('Expected finite matrices with a positive weight for each load port')
    d=s[...,2:,2:];u=s[...,1:2,2:];v=s[...,2:,0:1];adj=d.conj().swapaxes(-1,-2)
    h=np.diag(w)-adj@(w[:,None]*d)
    eligible=np.linalg.eigvalsh(h)[...,0]>1e-10*max(w)
    # A non-positive or near-singular quadratic form provides no finite ellipsoidal certificate.
    safe=np.where(eligible[...,None,None],h,np.eye(len(w)))
    m=np.linalg.solve(safe,adj@(w[:,None]*v))
    r2=np.sum(w[:,None]*abs(v)**2,axis=(-1,-2))+(m.conj().swapaxes(-1,-2)@safe@m)[...,0,0].real
    q=(u@np.linalg.solve(safe,u.conj().swapaxes(-1,-2)))[...,0,0].real
    center=s[...,1,0]+(u@m)[...,0,0]
    power=(abs(center)+np.sqrt(np.maximum(0,r2*q)))**2
    return np.where(eligible,power,np.inf)


def local_bounds(six, a_load, b_load):
    """Relax either fixed command side or both sides; preserve the two external matched ports."""
    s=np.asarray(six)
    if s.shape[-2:]!=(6,6) or np.linalg.svd(s,compute_uv=False)[...,0].max()>1+1e-8:
        raise ValueError('The printed six-port must be passive in the measured reference system')
    both=lambda z:np.stack([z,z],axis=-1)
    b_free=close_ports(s,[2,3],both(a_load))
    a_free=close_ports(s,[4,5],both(b_load))
    f50=series_resistors(b_free,[50,50])
    result={'B_with_fixed_R':passive_bound(f50,[1,1]),'B_unrestricted':passive_bound(b_free,[1,1]),
            'A_unrestricted':passive_bound(a_free,[1,1])}
    for key,ohms in [('both_with_fixed_R',[0,0,50,50]),('both_unrestricted',[0,0,0,0])]:
        network=series_resistors(s,ohms)
        weights=np.unique(np.r_[1.,np.geomspace(.6,1.6,161)])
        trials=np.stack([passive_bound(network,[1,1,w,w]) for w in weights])
        best=np.argmin(trials,axis=0);vals=np.take_along_axis(trials,best[None],axis=0)[0]
        result[key]=vals;result[key+'_weights']=weights[best]
    if (not all(np.isfinite(r).all() for r in result.values()) or np.any(result['B_with_fixed_R']>result['B_unrestricted']+1e-8)):
        raise ValueError('Could not verify nested passive load constraints')
    return result
