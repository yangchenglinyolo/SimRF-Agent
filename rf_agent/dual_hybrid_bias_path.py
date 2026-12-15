"""Freeze a B control per A command at center with directed steps and shared phase endpoints."""
import numpy as np


def center_path(transmission, b_controls, reference, arc_start, goal=380., limit=7., power_target=.9,
                upper=True, phase_window=45., endpoint_slack=10., eligible=None):
    """Minimize the worst command's power shortfall or low-level error under center-only phase constraints."""
    z=np.asarray(transmission,dtype=complex)
    b=np.asarray(b_controls,dtype=float)
    ref=np.asarray(reference,dtype=float)
    if (z.ndim!=2 or min(z.shape)<2 or z.shape!=(len(ref),len(b)) or not np.isfinite(z).all()
            or not np.isfinite(b).all() or not np.isfinite(ref).all() or np.any(np.diff(b)<=0)
            or not np.isfinite([goal,limit,power_target,phase_window,endpoint_slack,arc_start]).all()
            or not 0<limit<180 or not 0<phase_window<180 or not 0<=power_target<=1 or goal<=0 or endpoint_slack<0):
        raise ValueError("Invalid center-frequency control bank or phase limits")
    lifted=ref[:,None]+(np.angle(z,deg=True)-ref[:,None]+180)%360-180
    allowed=(abs(lifted-ref[:,None])<=phase_window+1e-9)&(abs(z)>1e-12)
    if eligible is not None:
        mask=np.asarray(eligible)
        if mask.shape!=z.shape or mask.dtype!=np.bool_:
            raise ValueError("The admissible control mask must be boolean and match the state grid")
        allowed &= mask
    allowed[0]&=(lifted[0]>=arc_start-endpoint_slack-1e-9)&(lifted[0]<=arc_start+1e-9)
    allowed[-1]&=(lifted[-1]>=arc_start+goal-1e-9)&(lifted[-1]<=arc_start+goal+endpoint_slack+1e-9)
    if not np.all(allowed.any(axis=1)):
        return None
    p=abs(z)**2
    cost=np.maximum(0.,power_target-p) if upper else abs(p-power_target)
    order=np.argsort(lifted,axis=1,kind="stable")
    ranges=[]
    for i in range(1,len(z)):
        sorted_prev=lifted[i-1,order[i-1]]
        ranges.append((np.searchsorted(sorted_prev,lifted[i]-limit-1e-9),np.searchsorted(sorted_prev,lifted[i]+1e-9,side="right")))

    def reachable(threshold, keep=False):
        states=allowed & (cost<=threshold)
        for i,(lo,hi) in enumerate(ranges,1):
            prefix=np.r_[0,np.cumsum(states[i-1,order[i-1]])]
            states[i]&=prefix[hi]>prefix[lo]
            if not states[i].any():
                return None if keep else False
        return states if keep else True

    # Search on actual distinct node costs so equality at an attainable limit survives replay.
    levels=np.unique(cost[allowed])
    if not reachable(levels[-1]):
        return None
    lo,hi=0,len(levels)-1
    while lo<hi:
        mid=(lo+hi)//2
        if reachable(levels[mid]):
            hi=mid
        else:
            lo=mid+1
    budget=levels[lo]
    feasible=reachable(budget,True)
    tail=np.flatnonzero(feasible[-1])
    selected=[int(tail[np.argmin(cost[-1,tail])])]
    for i in range(len(z)-1,0,-1):
        j=selected[-1];lo,hi=ranges[i-1]
        prev=order[i-1,lo[j]:hi[j]]
        choices=prev[feasible[i-1,prev]]
        # Minimize the next control movement among predecessors preserving the proven minimax value.
        k=np.lexsort((choices,abs(lifted[i-1,choices]-ref[i-1]),abs(b[choices]-b[j])))[0]
        selected.append(int(choices[k]))
    ids=np.array(selected[::-1]);idx=np.arange(len(z))
    phases=lifted[idx,ids];steps=np.diff(phases)
    if (np.min(steps)<-1.01e-9 or np.max(steps)>limit+1.01e-9
            or phases[-1]-phases[0]<goal-2.01e-9 or np.max(cost[idx,ids])>budget):
        raise ValueError("Cannot reproduce selected center code path")
    return dict(indices=ids.tolist(),control=b[ids].tolist(),worst_power_error=float(budget),
                min_power=float(p[idx,ids].min()),max_power=float(p[idx,ids].max()),
                start_deg=float(phases[0]),end_deg=float(phases[-1]),smallest_step_deg=float(steps.min()),
                largest_step_deg=float(steps.max()))
