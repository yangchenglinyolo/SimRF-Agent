"""Calibrate one ordered high-tier A table against measured or modeled phase at the center."""
import numpy as np


def select_voltages(candidate_phase,desired_phase,first):
    """Least total squared phase error with a fixed initial voltage and strictly rising commands."""
    phases=np.asarray(candidate_phase)
    target=np.asarray(desired_phase)
    if phases.ndim!=2 or phases.shape[0]!=len(target) or not len(target) or not np.isfinite(phases).all() or not np.isfinite(target).all():
        raise ValueError('Expected finite unwrapped phase for each code and voltage')
    rows,n=phases.shape
    if not 0<=first<=n-rows:raise ValueError('Insufficient distinct voltage commands')
    cost=(phases-target[:,None])**2
    total=np.full(n,np.inf)
    total[first]=cost[0,first]
    predecessor=np.full((rows,n),-1,dtype=np.int32)
    for i in range(1,rows):
        best=np.minimum.accumulate(total)
        previous=np.r_[np.inf,best[:-1]]
        improvements=total<previous
        indices=np.maximum.accumulate(np.where(improvements,np.arange(n),-1))
        predecessor[i,1:]=indices[:-1]
        total=cost[i]+previous
    path=np.empty(rows,dtype=int);path[-1]=int(np.argmin(total))
    for i in range(rows-1,0,-1):path[i-1]=predecessor[i,path[i]]
    if path[0]!=first or np.any(np.diff(path)<=0):raise ValueError('Failed to select an ordered voltage table')
    return path
