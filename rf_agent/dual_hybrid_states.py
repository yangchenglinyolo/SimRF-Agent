"""Center-selected operating states for paired resonant loads on a dual hybrid."""
import numpy as np

CENTER_GHZ = 3.5
POWER_LEVELS = (1., .75, .5, .25, .1)
LA1_NH, LA2_NH, LB_NH = 2.2, 4.7, 1.2


def gammas(freq_ghz, ca_pf, cb_pf):
    """A is two series-LC branches in parallel. B is 50 ohms in series with a parallel LC."""
    w = 2*np.pi*freq_ghz
    x1 = w*LA1_NH - 1000/(w*ca_pf)
    x2 = w*LA2_NH - 1000/(w*ca_pf)
    # Use rational forms valid at both the series and parallel resonances.
    ga = (1j*x1*x2-50*(x1+x2))/(1j*x1*x2+50*(x1+x2))
    hb = 1-w*w*LB_NH*cb_pf/1000
    gb = (1j*w*LB_NH)/(100*hb+1j*w*LB_NH)
    return ga,gb


def loaded(core, ga, gb):
    gamma = np.stack(np.broadcast_arrays(ga,ga,gb,gb),axis=-1)[..., :,None]
    return core[..., :2,:2]+core[..., :2,2:]@np.linalg.solve(np.eye(4)-gamma*core[...,2:,2:],gamma*core[...,2:,:2])


def sweep_metrics(transmission):
    """A trajectory in control order. Sorting the measured phases would lose winding information."""
    if np.any(abs(transmission)<1e-12):
        raise ValueError("Phase is undefined at a transmission null")
    angles = np.rad2deg(np.unwrap(np.angle(transmission),axis=0))
    steps = np.diff(angles,axis=0)
    power = np.abs(transmission)**2
    return dict(signed_span_deg=float(angles[-1]-angles[0]),peak_to_peak_deg=float(np.ptp(angles)),
                largest_step_deg=float(np.max(abs(steps))),backward_steps=int(np.sum(steps>0)),
                max_backward_deg=float(max(0.,steps.max())),min_power=float(power.min()),max_power=float(power.max()))


def select_at_center(core, span=380., levels=POWER_LEVELS, count=128):
    """Find a common absolute phase arc for all selected powers, then freeze component values."""
    ca = np.linspace(.2,2.,1801)
    cb = np.linspace(.2,2.,451)
    ga,_ = gammas(CENTER_GHZ,ca,.5)
    _,gb = gammas(CENTER_GHZ,.5,cb)
    # Select one absorber setting per power. Evaluate native phase paths at the chosen settings.
    sampled = loaded(core,ga[::12,None],gb[None,:])[...,1,0]
    med = np.median(abs(sampled)**2,axis=0)
    resonance = 1000/((2*np.pi*CENTER_GHZ)**2*LB_NH)
    rows=[]
    high_limit = np.flatnonzero(cb<=resonance)
    for level in levels:
        j=high_limit[np.argmin(abs(med[high_limit]-level))]
        z=loaded(core,ga,gb[j])[...,1,0]
        phi=np.rad2deg(np.unwrap(np.angle(z)))
        if np.any(np.diff(phi)>=0):
            raise ValueError("The tested tuning branch is not monotonically decreasing")
        rows.append((level,float(cb[j]),phi))
    best=None
    # A physical start phase is common modulo 360; choose the longest shared usable arc.
    for start in np.arange(-180.,180.,.5):
        relative=[]
        for _,_,phi in rows:
            k=np.floor((phi[0]-start)/360.)
            anchor=start+360*k
            relative.append((anchor,anchor-phi[-1]))
        coverage=min(r[1] for r in relative)
        if best is None or coverage>best[0]:
            best=(coverage,float(start),relative)
    attainable,origin,anchors=best
    if attainable<span: raise ValueError(f"Requested {span:g} degrees; shared sampled arc {attainable:g}")
    result=[]
    for (power,b,phi),(anchor,_) in zip(rows,anchors):
        requested=np.linspace(anchor,anchor-span,count)
        selected=np.interp(requested,phi[::-1],ca[::-1]).round(5)
        if len(np.unique(selected))!=count:raise ValueError("Repeated tuning state")
        result.append(dict(target_power=power,ca_pf=selected.tolist(),cb_pf=b,phase_start_deg=origin,
                           requested_relative_phase_deg=np.linspace(0,-span,count).tolist()))
    return result
