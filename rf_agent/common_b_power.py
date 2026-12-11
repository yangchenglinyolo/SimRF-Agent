"""Screen a single B control against every code, frequency and crossing-capacitance assumption."""
import numpy as np
from .passive_load_power import close_ports,passive_bound,series_resistors


def transmission_coefficients(four):
    """Coefficients of the exact two-load reduction with identical reflection coefficients."""
    s=np.asarray(four)
    if s.shape[-2:]!=(4,4) or not np.isfinite(s).all():
        raise ValueError('Expected a finite four-port with external P1 and P2')
    d=s[...,2:,2:];u=s[...,1,2:];v=s[...,2:,0]
    return (s[...,1,0],np.sum(u*v,axis=-1),
            u[...,0]*(d[...,0,1]*v[...,1]-d[...,1,1]*v[...,0])+u[...,1]*(d[...,1,0]*v[...,0]-d[...,0,0]*v[...,1]),
            -d[...,0,0]-d[...,1,1],d[...,0,0]*d[...,1,1]-d[...,0,1]*d[...,1,0])


def equal_load_transmission(coeff,gamma):
    a,n1,n2,d1,d2=coeff
    return a+gamma*(n1+gamma*n2)/(1+gamma*(d1+gamma*d2))


def screen(six,a_gamma,b_gamma,low,cv,baseline_cv):
    """Evaluate a fixed high B and a power-only per-code bound on the same sampled voltage domain."""
    six,ga,gb,lo,volts=map(np.asarray,(six,a_gamma,b_gamma,low,cv))
    if (six.ndim!=4 or six.shape[-2:]!=(6,6) or ga.ndim!=2 or gb.shape!=(len(volts),ga.shape[1])
            or lo.shape!=(len(six),*ga.shape) or six.shape[1]!=ga.shape[1] or len(ga)<2 or len(volts)==0
            or baseline_cv not in volts or np.any(np.diff(volts)!=1) or not np.isfinite(lo).all()
            or np.max(abs(gb))>1+1e-10 or not np.isfinite(gb).all()):
        raise ValueError('Incomplete fixed-A command sweep or passive B voltage range')
    four=close_ports(six[:,None],[2,3],np.stack([ga,ga],axis=-1))
    coeff=transmission_coefficients(four)
    lo_phase=np.rad2deg(np.unwrap(np.angle(lo),axis=1))
    lo_steps=np.diff(lo_phase,axis=1)
    lo_p=abs(lo)**2
    stats=[];per_code=[]
    for start in range(0,len(volts),12):
        g=gb[start:start+12,None,None,:]
        z=equal_load_transmission(coeff,g)
        if not np.isfinite(z).all() or abs(z).max()>1.00001:raise ValueError('Invalid terminated transfer')
        power=abs(z)**2
        phase=np.rad2deg(np.unwrap(np.angle(z),axis=2))
        steps=np.diff(phase,axis=2)
        shift=360*np.rint((lo_phase[:,0]+lo_phase[:,-1]-phase[:,:,0]-phase[:,:,-1])/720)
        span=np.minimum(lo_phase[:,-1],phase[:,:,-1]+shift)-np.maximum(lo_phase[:,0],phase[:,:,0]+shift)
        mini=np.minimum(lo_steps.min(axis=1),steps.min(axis=2))
        peak=np.maximum(lo_steps.max(axis=1),steps.max(axis=2))
        gap=power-lo_p
        good=(span>=380)&(mini>0)&(peak<=7)&(gap.min(axis=2)>0)
        pull=abs(np.angle(z*lo.conj(),deg=True))
        pc=power.min(axis=(1,3));per_code.extend(pc)
        for j,voltage in enumerate(volts[start:start+len(z)]):
            stats.append(dict(cv=int(voltage),eligible=bool(good[j].all()),worst_pass_count=int(good[j].sum(axis=1).min()),
                high_floor=float(pc[j].min()),high_peak=float(power[j].max()),min_gap=float(gap[j].min()),
                span=float(span[j].min()),min_step=float(mini[j].min()),max_step=float(peak[j].max()),max_switch=float(pull[j].max())))
    eligible=[r for r in stats if r['eligible']]
    if not eligible:raise ValueError('No eligible baseline or constant-B candidate')
    choice=max(eligible,key=lambda r:(r['high_floor'],r['min_gap'],-r['max_switch'],-abs(r['cv']-baseline_cv)))
    table=np.asarray(per_code);best=table.argmax(axis=0);codes=np.arange(len(ga))
    max_by_code=table[best,codes]
    limiting=int(max_by_code.argmin());v=int(best[limiting])
    probe=equal_load_transmission(tuple(c[:,limiting] for c in coeff),gb[v])
    cap,fi=map(int,np.unravel_index(np.argmin(abs(probe)**2),probe.shape))
    def bound(matrix):
        value=np.minimum(1.,passive_bound(matrix,[1,1]))
        k,code,f=map(int,np.unravel_index(np.argmin(value),value.shape))
        return dict(upper=float(value[k,code,f]),cap=k,code=code,frequency_index=f)
    return dict(selected=choice,rows=stats,eligible_count=len(eligible),
        voltage_limits=dict(common_power_only=float(table.min(axis=1).max()),per_code_power_only=float(max_by_code[limiting]),
            limiting_code=limiting,best_cv=int(volts[v]),limiting_cap=cap,limiting_frequency=fi),
        passive_limits=dict(with_series_50=bound(series_resistors(four,[50,50])),without_series_50=bound(four)))
