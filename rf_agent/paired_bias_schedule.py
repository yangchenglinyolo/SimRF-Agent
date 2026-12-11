"""Select paired fixed voltage schedules on three RF calibration anchors."""
import numpy as np


def pair_endpoints(low_bank, high_bank, low_ends, high_starts, control):
    """Trade the low row's final phase for power at the beginning of the high row."""
    low,high=map(np.asarray,(low_bank,high_bank))
    if (low.shape!=(len(low_ends),128,3) or high.shape!=(len(high_starts),128,3)
            or not np.isfinite(low).all() or not np.isfinite(high).all()
            or min(abs(low).min(),abs(high).min())<1e-10):
        raise ValueError('Expected complete, nonzero frozen command rows at three anchors')
    il=list(low_ends).index(control[0]);ih=list(high_starts).index(control[1])
    ref_switch=float(abs(np.angle(high[ih]*low[il].conj(),deg=True)).max())
    lowph,highph=(np.rad2deg(np.unwrap(np.angle(x),axis=1)) for x in (low,high))
    lowstep,highstep=np.diff(lowph,axis=1),np.diff(highph,axis=1)
    lowpower,highpower=abs(low)**2,abs(high)**2
    lowok=(lowstep.min(axis=(1,2))>0)&(lowstep.max(axis=(1,2))<=7)&(lowpower.max(axis=(1,2))<=.30)
    highok=(highstep.min(axis=(1,2))>0)&(highstep.max(axis=(1,2))<=7)
    counts={'power':0,'switch':0};best={}
    for i in np.flatnonzero(lowok):
        shift=360*np.rint((lowph[i,0]+lowph[i,-1]-highph[:,0]-highph[:,-1])/720)
        overlap=np.minimum(lowph[i,-1],highph[:,-1]+shift)-np.maximum(lowph[i,0],highph[:,0]+shift)
        ok=highok&(overlap.min(axis=1)>=380)&((highpower-lowpower[i]).min(axis=(1,2))>0)
        for j in np.flatnonzero(ok):
            swing=float(abs(np.angle(high[j]*low[i].conj(),deg=True)).max())
            floor=float(highpower[j].min())
            row=dict(low_end_cv=int(low_ends[i]),high_start_cv=int(high_starts[j]),min_high_power=floor,
                     max_low_power=float(lowpower[i].max()),min_span_deg=float(overlap[j].min()),max_switch_deg=swing)
            for key in counts:
                if key=='switch' and swing>ref_switch+1e-9:
                    continue
                counts[key]+=1
                rank=(floor,-swing,-abs(row['low_end_cv']-control[0]),-abs(row['high_start_cv']-control[1]))
                if key not in best or rank>best[key][0]:
                    best[key]=(rank,row)
    if set(best)!=set(counts):
        raise ValueError('Joint search lost the anchor-qualified control')
    return dict(scanned=len(low)*len(high),eligible_counts=counts,control_switch_deg=ref_switch,
                choices={k:v[1] for k,v in best.items()})
