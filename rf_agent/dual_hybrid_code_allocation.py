"""Allocate a fixed number of phase commands across measured voltage anchors."""
import numpy as np

def required_intervals(angles,limit):
    if limit<=0 or not np.isfinite(limit):raise ValueError("Invalid step criterion")
    return np.maximum(1,np.ceil(np.maximum(np.asarray(angles)-1e-10,0)/limit)).astype(int)


def band_step_budget(signals,limit_deg,command_count=128):
    """Count feasible ordered steps on one shared voltage grid for already computed circuit traces."""
    z=np.asarray(signals)
    if z.ndim!=2 or z.shape[1]<2 or not np.isfinite(z).all() or np.min(abs(z))<1e-12:
        raise ValueError('Expected finite nonzero complex traces sharing one voltage axis')
    if not 0<limit_deg<180 or not 2<=command_count<=z.shape[1]:
        raise ValueError('Invalid command budget or step limit')
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
    # A bit at position n means a path of exactly n steps reaches this voltage.
    reachable=[1]
    for end in range(1,z.shape[1]):
        change=phase[:,end,None]-phase[:,:end]
        valid=np.all((change>=-1e-9)&(change<=limit_deg+1e-9),axis=0)
        counts=0
        for previous in np.flatnonzero(valid):
            counts |= reachable[previous]
        reachable.append(counts<<1)
    paths=reachable[-1]
    return dict(exact_command_count_feasible=bool(paths & (1<<(command_count-1))),
                minimum_intervals=(paths&-paths).bit_length()-1 if paths else None,
                maximum_intervals=paths.bit_length()-1 if paths else None)

def anchor_budget(review,max_intervals=127):
    by={}
    for r in review['rows']:
        group=by.setdefault((r['variant'],r['level']),{})
        for e in r['adjacent']+r['sparse']:
            k=tuple(e['codes']);angle=abs(e['signed_principal_deg'])
            if k not in group or angle>group[k]['deg']:
                group[k]=dict(deg=angle,mhz=r['mhz'],level=r['level'])
    out=[]
    def allocate(label,group):
        pairs=sorted(group)
        if not pairs or pairs[0][0]!=0 or pairs[-1][1]!=127 or any(a[1]!=b[0] for a,b in zip(pairs,pairs[1:])):
            raise ValueError("A complete ordered chain of retained anchors is required")
        costs=np.array([group[k]['deg'] for k in pairs]);n=np.ones(len(pairs),int)
        if n.sum()>max_intervals:raise ValueError("Insufficient code budget")
        for _ in range(max_intervals-len(n)):n[np.argmax(costs/n)]+=1
        rows=[dict(codes=list(k),max_observed_separation_deg=group[k]['deg'],limiting_mhz=group[k]['mhz'],
                   limiting_level=group[k]['level'],allocated=int(q)) for k,q in zip(pairs,n)]
        return dict(variant=label[0],levels=label[1],interval_budget=max_intervals,retained_intervals=rows,
                    required_at_3_deg=int(sum(required_intervals(costs,3))),required_at_4_deg=int(sum(required_intervals(costs,4))),
                    best_possible_maximum_lower_bound_deg=float(max(costs/n)))
    for (variant,level),group in by.items():out.append(allocate((variant,[level]),group))
    for variant in dict.fromkeys(k[0] for k in by):
        levels=[k[1] for k in by if k[0]==variant]
        if len(levels)<2:continue
        shared={}
        for lv in levels:
            g=by[variant,lv]
            if shared and set(shared)!=set(g):raise ValueError("Power rows do not share the same anchors")
            for k,e in g.items():
                if k not in shared or e['deg']>shared[k]['deg']:shared[k]=e
        out.append(allocate((variant,levels),shared))
    return out

def voltage_table(rows,voltage_axis,center_signals):
    """Choose one candidate table at the center; allocate by native bounds, then split voltage by phase travel."""
    volts=np.asarray(voltage_axis);z=np.asarray(center_signals)
    if (volts.ndim!=1 or z.ndim!=2 or z.shape[-1]!=len(volts) or not np.isfinite(z).all() or
            not np.isfinite(volts).all() or np.any(np.diff(volts)<=0) or np.min(abs(z))<1e-12):
        raise ValueError("Invalid center-frequency candidate grid")
    travel=np.cumsum(np.abs(np.angle(z[...,1:]*z[...,:-1].conj(),deg=True)),axis=-1)
    total=np.column_stack([np.zeros(len(z)),travel])
    chosen=[0]
    for interval in rows:
        a,b=interval['codes'];lo,hi=[int(np.argmin(abs(volts-(c+1)/10))) for c in (a,b)]
        if abs(volts[lo]-(a+1)/10)>1e-9 or abs(volts[hi]-(b+1)/10)>1e-9:raise ValueError("Missing physical voltage anchor")
        n=interval['allocated']
        if hi-lo<n:raise ValueError("Voltage resolution cannot represent the allocated commands")
        # Minimize the largest cumulative travel in any one center-frequency model over this interval.
        def partition(bound):
            seq=[lo]
            while seq[-1]<hi:
                i=seq[-1]
                end=min(int(np.searchsorted(t,t[i]+bound+1e-12,side='right')-1) for t in total)
                if end<=i:return None
                seq.append(min(hi,end))
                if len(seq)>n+1:return None
            return seq
        left=0.;right=float(max(total[:,hi]-total[:,lo]))
        for _ in range(38):
            mid=(left+right)/2
            if partition(mid) is None:left=mid
            else:right=mid
        seq=partition(right+1e-10)
        if seq is None:raise ValueError("Unable to allocate fixed voltage anchors")
        while len(seq)<n+1:
            spans=[max(total[:,e]-total[:,s]) if e-s>1 else -1 for s,e in zip(seq,seq[1:])]
            j=int(np.argmax(spans));s,e=seq[j:j+2]
            if e-s<=1:raise ValueError("No distinct command left")
            idx=np.arange(s+1,e)
            err=np.maximum((total[:,idx]-total[:,s,None]).max(axis=0),(total[:,e,None]-total[:,idx]).max(axis=0))
            seq.insert(j+1,int(idx[np.argmin(err)]))
        chosen.extend(seq[1:])
    return np.array(chosen)


def center_minimax_table(rows,volts,signals,count=128):
    """Minimize worst center-model phase travel, with an empirical slope proxy between native anchors."""
    v=np.asarray(volts);z=np.asarray(signals)
    if (v.ndim!=1 or np.any(np.diff(v)<=0) or z.ndim!=2 or z.shape[1]!=len(v) or not np.isfinite(z).all()
            or np.min(abs(z))<1e-12 or count>len(v)):raise ValueError("Invalid fine control grid")
    travel=np.column_stack([np.zeros(len(z)),np.cumsum(abs(np.angle(z[:,1:]*z[:,:-1].conjugate(),deg=True)),axis=1)])
    anchors=[rows[0]['codes'][0]]+[r['codes'][1] for r in rows]
    anchor_v=(np.array(anchors)+1)/10
    loc=np.array([np.argmin(abs(v-w)) for w in anchor_v])
    if np.max(abs(v[loc]-anchor_v))>1e-9 or loc[0]!=0 or loc[-1]!=len(v)-1 or len(loc)>count:
        raise ValueError("Required native anchors do not fit the grid")
    native=np.r_[0,np.cumsum([r['max_observed_separation_deg'] for r in rows])]
    travel=np.vstack((travel,np.interp(v,anchor_v,native)))
    def cost(a,b):return float(np.max(travel[:,b]-travel[:,a]))
    def cover(bound):
        path=[0]
        for stop in loc[1:]:
            while path[-1]<stop:
                i=path[-1]
                j=min(stop,min(np.searchsorted(t,t[i]+bound+1e-11,side='right')-1 for t in travel))
                if j<=i:return None
                path.append(int(j))
                if len(path)>count:return None
        return path
    lower=0.;upper=float(travel[:,-1].max())
    for _ in range(40):
        mid=(lower+upper)/2
        if cover(mid) is None:lower=mid
        else:upper=mid
    path=cover(upper+1e-9)
    while len(path)<count:
        j=int(np.argmax([cost(a,b) if b>a+1 else -1 for a,b in zip(path,path[1:])]))
        a,b=path[j:j+2];k=min(range(a+1,b),key=lambda i:max(cost(a,i),cost(i,b)))
        path.insert(j+1,k)
    return np.array(path)
def fit_ordered_center_indices(phase_deg, targets_deg):
    """Fit the ordered voltage grid to center-phase targets without duplicate commands.

    Minimize the sum of the squared residuals with both voltage endpoints fixed.
    Prefix minima implement the strictly increasing-index recurrence in O(codes * voltages).
    """
    phase=np.asarray(phase_deg,dtype=float)
    targets=np.asarray(targets_deg,dtype=float)
    if (phase.ndim!=1 or targets.ndim!=1 or len(phase)<len(targets) or len(targets)<2
            or not np.isfinite(phase).all() or not np.isfinite(targets).all() or np.any(np.diff(targets)<=0)):
        raise ValueError("Invalid center phase or command sequence")
    previous=np.full(len(phase),np.inf)
    previous[0]=(phase[0]-targets[0])**2
    predecessors=np.zeros((len(targets),len(phase)),dtype=np.int32)
    axis=np.arange(len(phase))
    for code,target in enumerate(targets[1:],1):
        best=np.minimum.accumulate(previous)
        improved=np.r_[True,previous[1:]<best[:-1]]
        at=np.maximum.accumulate(np.where(improved,axis,0))
        current=np.full_like(previous,np.inf)
        current[1:]=best[:-1]+(phase[1:]-target)**2
        predecessors[code,1:]=at[:-1]
        previous=current
    result=np.empty(len(targets),dtype=int)
    result[-1]=len(phase)-1
    for i in range(len(result)-1,0,-1):
        result[i-1]=predecessors[i,result[i]]
    if result[0]!=0 or np.any(np.diff(result)<=0):
        raise ValueError("No fixed-endpoint strictly increasing fit")
    return result
