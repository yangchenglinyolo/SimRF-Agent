"""Repair a fixed RF command table against complex responses at several crossing capacitances."""
import numpy as np


def interval_evidence(grid, base, response, step_limit=7.):
    """Find contiguous failing edges and their endpoint-imposed mean steps in each condition."""
    idx=np.searchsorted(grid,base)
    phi=np.rad2deg(np.unwrap(np.angle(response),axis=1))[:,idx]
    step=np.diff(phi,axis=1)
    bad=np.flatnonzero((step.min(axis=(0,2))<=0)|(step.max(axis=(0,2))>step_limit))
    groups=np.split(bad,np.flatnonzero(np.diff(bad)>1)+1) if len(bad) else []
    rows=[]
    for group in groups:
        a,b=int(group[0]),int(group[-1]+1)
        mean=(phi[:,b]-phi[:,a])/(b-a)
        condition,frequency=np.unravel_index(mean.argmax(),mean.shape)
        rows.append(dict(start=a,end=b,largest_step_deg=float(step[:,a:b].max()),
                         endpoint_mean_deg=float(mean[condition,frequency]),
                         condition=int(condition),frequency_index=int(frequency),
                         requires_moving_a_boundary=bool(mean[condition,frequency]>step_limit)))
    return rows


def repair_tier(grid, base, response, tier, fixed=(0,18,127), step_limit=7.):
    """Minimize changed codes and squared voltage adjustments on the native voltage grid."""
    g=np.asarray(grid);base=np.asarray(base);z=np.asarray(response)
    if (g.ndim!=1 or not np.issubdtype(g.dtype,np.integer) or np.any(np.diff(g)!=1)
            or base.ndim!=1 or not np.isin(base,g).all() or np.any(np.diff(base)<=0)
            or z.ndim!=3 or z.shape[1]!=len(g) or not np.isfinite(z).all() or np.min(abs(z))<=1e-10
            or tier not in ('lo','hi') or not 0<step_limit<180
            or any(not 0<=int(i)<len(base) for i in fixed) or 0 not in fixed or len(base)-1 not in fixed):
        raise ValueError('Expected consecutive physical voltages, complete responses, and both fixed endpoints')
    p=abs(z)**2
    original=np.searchsorted(g,base)
    # Retain the high-tier floor or low-tier ceiling at each frequency and coupling assumption.
    if tier=='hi':
        valid=(p>=p[:,original].min(axis=1)[:,None,:]-1e-12).all(axis=(0,2))
    else:
        valid=(p<=p[:,original].max(axis=1)[:,None,:]+1e-12).all(axis=(0,2))
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=1)).transpose(1,0,2).reshape(len(g),-1)
    mid=phase[:,phase.shape[1]//2]
    # Determine all usable ordered transitions once. The midpoint is only a fast filter.
    predecessors=[]
    for j in range(len(g)):
        d=mid[j]-mid[:j]
        i=np.flatnonzero(valid[:j] & (d>0) & (d<=step_limit))
        if len(i):
            increments=phase[j]-phase[i]
            i=i[(increments.min(axis=1)>0)&(increments.max(axis=1)<=step_limit)]
        predecessors.append(i)
    parent=np.full((len(base),len(g)),-1,dtype=int)
    # An exact integer cost keeps number of edits strictly ahead of total squared displacement.
    penalty=len(base)*int(g[-1]-g[0])**2+1
    inf=np.iinfo(np.int64).max
    prior=np.full(len(g),inf,dtype=np.int64)
    prior[original[0]]=0
    fixed=sorted(set(fixed))
    for cmd in range(1,len(base)):
        before=max(c for c in fixed if c<=cmd)
        after=min(c for c in fixed if c>=cmd)
        lo=original[before]+cmd-before
        hi=original[after]-(after-cmd)
        cost=np.full_like(prior,inf)
        for j in np.flatnonzero(valid[lo:hi+1])+lo:
            src=predecessors[j]
            if len(src):
                i=src[np.argmin(prior[src])]
                if prior[i]!=inf:
                    change=int(g[j]-base[cmd])
                    cost[j]=prior[i]+(penalty if change else 0)+change**2
                    parent[cmd,j]=i
        if np.all(cost==inf):
            return dict(feasible=False,first_unreachable_code=cmd)
        prior=cost
    j=int(original[-1]);ids=[j]
    for cmd in range(len(base)-1,0,-1):
        j=int(parent[cmd,j])
        ids.append(j)
    ids=np.asarray(ids[::-1])
    chosen=g[ids]
    return dict(feasible=True,centivolts=chosen.tolist(),edits=np.flatnonzero(chosen!=base).tolist(),
                squared_centivolts=int(np.sum((chosen-base)**2)),
                largest_step_deg=float(np.diff(phase[ids],axis=0).max()),
                smallest_step_deg=float(np.diff(phase[ids],axis=0).min()))
