"""Evaluate the direction of changes in delivered power and resistor-neighborhood flux."""
import numpy as np


def sign_interval(lo,hi):
    if not np.isfinite([lo,hi]).all() or lo>hi:
        raise ValueError("Invalid empirical difference interval")
    return dict(lower=float(lo),upper=float(hi),sign="increase" if lo>0 else "decrease" if hi<0 else "unresolved")


def assess(t,flux,port_error,controls):
    """Rows are mesh resolution, columns are the two fixed commands; keep port and field claims separate."""
    t,flux,err,controls=map(np.asarray,(t,flux,port_error,controls))
    if (t.shape!=(2,2,3) or flux.shape!=(2,2,6) or err.shape!=(2,2) or controls.shape!=(2,2)
            or not np.isfinite(t).all() or not np.isfinite(flux).all() or not np.isfinite(err).all()
            or np.any(t<0) or np.any(t>1) or np.any(err<0)):
        raise ValueError("Missing matched-mesh native powers or paired field samples")
    delta=t[:,1]-t[:,0]
    radius=abs(delta[1]-delta[0])
    output=[sign_interval(f-r,f+r) for f,r in zip(delta[1],radius,strict=True)]
    box=dict(sign="unresolved",reason="Field or port-flux checks failed",raw_delta_w=(flux[:,1]-flux[:,0]).tolist())
    if controls.all() and np.max(err)<1 and np.all(flux>0):
        # Preserve the like-for-like box pairing; permit independent port normalization errors in each state.
        diff=flux[:,1]-flux[:,0]
        variation=abs(diff[1]-diff[0])
        low=flux[:,1]/(1+err[:,1,None])-flux[:,0]/(1-err[:,0,None])
        high=flux[:,1]/(1-err[:,1,None])-flux[:,0]/(1+err[:,0,None])
        box=dict(**sign_interval(min(low[0].min(),(low[1]-variation).min()),max(high[0].max(),(high[1]+variation).max())),
                 paired_w=diff.tolist())
    return dict(direct_mhz=[3400,3500,3600],coarse_change=delta[0].tolist(),fine_change=delta[1].tolist(),
                output_difference=output,neighborhood_at_3600mhz=box,
                joint_outcome=("supported" if output[-1]["sign"]=="increase" and box["sign"]=="decrease"
                               else "contradicted" if output[-1]["sign"]=="decrease" or box["sign"]=="increase" else "unresolved"),
                scope="Two mesh resolutions and six like-for-like box settings. Empirical sensitivity only. The neighborhoods include adjacent dielectric and copper.")
