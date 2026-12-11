"""Candidate synthesis with the ten-port electromagnetic fixture of the resonant dual hybrid."""
from pathlib import Path

import numpy as np

from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal
from .dual_hybrid_states import LA1_NH, LA2_NH, LB_NH


def read_fixture(path):
    freq,s,labels=read_snp(Path(path),10)
    order=[f"P{i}" for i in range(1,11)]
    if sorted(labels.values())!=sorted(order):
        raise ValueError("Unexpected ten-port fixture labels")
    index=[next(j-1 for j,port in labels.items() if port==p) for p in order]
    matrix=np.asarray(s)[:,index,:][:,:,index]
    require_linear_grid(freq,3.1,3.9,201)
    require_passive_reciprocal(matrix)
    return np.asarray(freq),matrix


def response(s, freq, ca, cb):
    """P5/P9 terminate in real 50 ohms. Each other sheet keeps its full frequency-dependent load."""
    w=2*np.pi*np.asarray(freq)
    def series(l):
        x=w*l-1000/(w*ca)
        return (1j*x-50)/(1j*x+50)
    a1,a2=series(LA1_NH),series(LA2_NH)
    b=1-w*w*LB_NH*cb/1000
    gb=(1j*w*LB_NH-50*b)/(1j*w*LB_NH+50*b)
    return sheet_response(s,a1,a2,gb)


def sheet_response(s,a1,a2,gb):
    """Eliminate the six reactive sheet ports; the two absorber ports are matched."""
    gamma=np.stack(np.broadcast_arrays(a1,a2,gb,a1,a2,gb),axis=-1)[..., :,None]
    ix=[2,3,5,6,7,9]
    sl=s[...,ix,:][...,ix]
    internal=np.linalg.solve(np.eye(6)-gamma*sl,gamma*s[...,ix,:2])
    return s[...,:2,:2]+s[...,:2,ix]@internal


def select_states(ca,cb,surface,span=380.,levels=(1.,.75,.5,.25,.1),count=128):
    """Track each command on a continuous absorber branch, then select a common absolute phase arc."""
    from scipy.interpolate import PchipInterpolator
    ca=np.asarray(ca);cb=np.asarray(cb)
    p=abs(surface)**2
    if surface.shape!=(len(ca),len(cb)) or len(ca)<count:
        raise ValueError("Insufficient capacitance resolution")
    rows=[]
    for tar in levels:
        bvals=[];zs=[]
        for k,power in enumerate(p):
            top=int(np.argmax(power))
            desired=tar if tar==1 else tar-.012*np.logaddexp(0,(tar-power[top]+.018)/.012)
            # On the higher-capacitance side power falls away from the first absorber peak.
            # Use the first crossing, avoiding a jump to the opposite-slope solution.
            crossings=np.flatnonzero((power[top:-1]>=desired)&(power[top+1:]<desired))+top
            if len(crossings):
                j=crossings[0]
                t=(power[j]-desired)/(power[j]-power[j+1])
                bvals.append(float(cb[j]+t*(cb[j+1]-cb[j])))
                zs.append(surface[k,j]*(1-t)+surface[k,j+1]*t)
            else:
                j=top if tar>=power[top] else top+int(np.argmin(abs(power[top:]-tar)))
                peak=cb[j]
                if j==top and 0<j<len(cb)-1:
                    scale=cb[j+1]-cb[j]
                    coeff=np.polyfit((cb[j-1:j+2]-cb[j])/scale,power[j-1:j+2],2)
                    if coeff[0]<0:
                        peak+=float(np.clip(-coeff[1]/(2*coeff[0]),-.5,.5))*scale
                bvals.append(float(peak));zs.append(np.interp(peak,cb,surface[k]))
        phi=np.rad2deg(np.unwrap(np.angle(zs)))
        # Retain contiguous decreasing intervals, rejecting spurious pole or branch switching.
        cuts=np.flatnonzero((np.diff(phi)>=0)|(abs(np.diff(phi))>25)|(abs(np.diff(bvals))>.18))+1
        branches=[v for v in np.split(np.arange(len(ca)),cuts) if len(v)>=2 and phi[v[0]]-phi[v[-1]]>=span]
        if not branches:
            median=np.median(p,axis=0)
            first=int(np.argmax(median))
            j=first+int(np.argmin(abs(median[first:]-tar)))
            bvals=np.full(len(ca),cb[j]);zs=surface[:,j]
            phi=np.rad2deg(np.unwrap(np.angle(zs)))
            cuts=np.flatnonzero((np.diff(phi)>=0)|(abs(np.diff(phi))>25))+1
            branches=[v for v in np.split(np.arange(len(ca)),cuts) if len(v)>=2 and phi[v[0]]-phi[v[-1]]>=span]
            if not branches:
                raise ValueError(f"No continuous {span:g}-degree branch at power {tar:g}")
        rows.append((tar,np.array(bvals),np.array(zs),phi,branches))
    best=None
    for start in np.arange(-180.,180.,1.):
        result=[];cost=0
        for tar,bvals,zs,phi,branches in rows:
            options=[]
            for ix in branches:
                anchor=start+360*np.floor((phi[ix[0]]-start)/360)
                while anchor-span>=phi[ix[-1]]:
                    target=np.linspace(anchor,anchor-span,count)
                    a=PchipInterpolator(phi[ix][::-1],ca[ix][::-1])(target)
                    b=np.interp(a,ca,bvals)
                    pr=np.interp(a,ca,abs(zs)**2)
                    score=max(abs(pr-tar))+.15*abs(b[-1]-b[0])+.005*(a.max()-a.min())
                    options.append((score,a,b))
                    anchor-=360
            if not options:break
            score,a,b=min(options,key=lambda x:x[0]);cost+=score
            result.append(dict(target_power=tar,ca_pf=np.round(a,6).tolist(),cb_pf=np.round(b,6).tolist(),
                phase_start_deg=float(start),requested_relative_phase_deg=np.linspace(0,-span,count).tolist()))
        if len(result)==len(rows) and (best is None or cost<best[0]):best=(cost,result)
    if best is None:raise ValueError("No common absolute arc spans the target at all five powers")
    return best[1]
