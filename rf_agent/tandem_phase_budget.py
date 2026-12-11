"""Fit one ordered center-frequency table to a fixed phase-spacing target from an earlier sweep."""
import numpy as np
from .dual_hybrid_code_allocation import fit_ordered_center_indices


def calibrate_row(center_phase, prior_codes, anchor_response, *, smoothing, damping):
    """Keep endpoints fixed. Return one voltage table used at all frequencies."""
    p=np.asarray(center_phase,dtype=float)
    codes=np.asarray(prior_codes)
    z=np.asarray(anchor_response)
    if (p.ndim!=1 or len(p)<128 or not np.isfinite(p).all() or np.any(np.diff(p)<=0)
            or codes.shape!=(128,) or not np.issubdtype(codes.dtype,np.integer)
            or np.any(np.diff(codes)<=0) or codes[0]<0 or codes[-1]>=len(p)
            or z.shape!=(128,3) or not np.isfinite(z).all() or np.min(abs(z))<1e-12
            or smoothing not in (1,3,5,9) or not 0<damping<=1):
        raise ValueError('Expected an ordered center curve and three fixed-frequency control traces')
    at=p[codes]
    steps=np.angle(z[1:]*z[:-1].conj(),deg=True)
    if np.any(steps<=0) or np.any(steps>=150):
        raise ValueError('Current table contains a reversal or unresolved phase winding')
    density=steps.max(axis=1)/np.diff(at)
    if smoothing>1:
        width=smoothing//2
        density=np.convolve(np.pad(density,(width,width),mode='edge'),np.ones(smoothing)/smoothing,mode='valid')
    cumulative=np.r_[0,np.cumsum(density*np.diff(at))]
    desired=np.interp(np.linspace(0,cumulative[-1],128),cumulative,at)
    target=at+damping*(desired-at)
    start,end=codes[[0,-1]]
    return start+fit_ordered_center_indices(p[start:end+1],target)

