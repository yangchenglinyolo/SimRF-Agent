"""Repair ordered physical voltage commands with the smallest number of changed entries."""
import numpy as np


def repair(base_cv, alternatives_cv, high, low, baseline_floor, step_limit=7.):
    """Find one frequency-invariant command path with both endpoints held fixed."""
    base,grid,z,lo=map(np.asarray,(base_cv,alternatives_cv,high,low))
    if (base.ndim!=1 or grid.ndim!=2 or grid.shape[0]!=len(base) or z.ndim!=3 or z.shape[:2]!=grid.shape
            or lo.shape!=(len(base),z.shape[2]) or len(base)<2 or np.any(np.diff(grid,axis=1)<=0)
            or np.any(np.diff(base)<=0) or not np.isfinite(z).all() or not np.isfinite(lo).all()
            or not 0<=baseline_floor<=1 or not 0<step_limit<180 or min(abs(z).min(),abs(lo).min())<1e-10):
        raise ValueError('Invalid command grid, transmission, or power reference')
    power=abs(z)**2
    valid=np.all((power>=baseline_floor-1e-12)&(power>abs(lo[:,None])**2),axis=2)
    valid[[0,-1]]&=grid[[0,-1]]==base[[0,-1],None]
    initial=np.flatnonzero(valid[0])
    if len(initial)!=1:return None
    scores={int(initial[0]):(0,0,0.)}
    back=np.full(grid.shape,-1,int)
    for code in range(1,len(base)):
        angle=np.angle(z[code,None]*z[code-1,:,None].conj(),deg=True)
        peak=angle.max(axis=2)
        edge=(grid[code,None]>grid[code-1,:,None])&(angle.min(axis=2)>0)&(peak<=step_limit)
        new={}
        for j in np.flatnonzero(valid[code]):
            diff=int(grid[code,j]-base[code])
            options=[((count+int(diff!=0),cost+diff**2,max(previous,float(peak[i,j]))),i)
                for i,(count,cost,previous) in scores.items() if edge[i,j]]
            if options:
                new[j],back[code,j]=min(options)
        if not new:return None
        scores=new
    tail=min(scores,key=scores.get);rank=scores[tail];index=np.empty(len(base),int);index[-1]=tail
    for code in range(len(base)-1,0,-1):index[code-1]=back[code,index[code]]
    voltage=grid[np.arange(len(base)),index]
    return dict(indices=index.tolist(),centivolts=voltage.tolist(),changed_codes=np.flatnonzero(voltage!=base).tolist(),
        squared_cv_change=int(rank[1]),worst_high_step_deg=float(rank[2]))
