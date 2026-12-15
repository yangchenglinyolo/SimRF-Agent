"""Power coverage on the common, unwrapped phase interval of two fixed 128-code tables."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dual_spdt_feedback import phase_tracks


def _frequency_row(phase, power, mhz):
    lower = phase.min(axis=1).max()
    upper = phase.max(axis=1).min()
    steps = np.diff(phase, axis=1)
    row = dict(mhz=int(mhz), span=float(max(0., upper-lower)), ordered=bool(steps.min()>0),
               peak_step=float(abs(steps).max()), high_ge_040_target_fraction=None,
               joint_target_fraction=None, joint_target_degrees=0., low_target_abs_error_mean_given_high=None)
    if upper <= lower:
        return row
    cuts=[lower,upper]; lookups=[]
    for track in phase:
        angles,codes=np.unique(track,return_index=True)
        cuts.extend(np.clip((angles[:-1]+angles[1:])/2,lower,upper))
        lookups.append((angles,codes))
    cuts=np.unique(cuts); widths=np.diff(cuts); mid=(cuts[:-1]+cuts[1:])/2
    selected=[]
    for tier,(angles,codes) in enumerate(lookups):
        index=np.searchsorted(angles,mid)
        left=np.maximum(index-1,0); right=np.minimum(index,len(angles)-1)
        dl=abs(angles[left]-mid); dr=abs(angles[right]-mid)
        code=np.where((dl<dr)|((dl==dr)&(codes[left]<codes[right])),codes[left],codes[right])
        selected.append(power[tier,code])
    low,high=selected; hit=high>=.40; both=hit&(low>=.25)&(low<=.35)
    hi_width=widths[hit].sum(); joint_width=widths[both].sum()
    row.update(high_ge_040_target_fraction=float(hi_width/(upper-lower)),joint_target_fraction=float(joint_width/(upper-lower)),joint_target_degrees=float(joint_width))
    if hi_width>0:
        row['low_target_abs_error_mean_given_high']=float((abs(low[hit]-.30)*widths[hit]).sum()/hi_width)
    return row


def summarize(matrices, frequency_ghz):
    """Give zero angular share for unmet thresholds and None for undefined conditional statistics."""
    s=np.asarray(matrices); freq=np.asarray(frequency_ghz)
    if freq.ndim!=1 or s.shape!=(2,128,len(freq),2,2) or not np.isfinite(freq).all() or not np.isfinite(s).all():
        raise ValueError('Expected finite low/high 128-code two-port matrices on the recorded frequency axis')
    mhz=np.rint(freq*1000).astype(int)
    if not np.allclose(freq*1000,mhz,atol=1e-8,rtol=0) or len(mhz)==0 or np.any(np.diff(mhz)<=0) or 3500 not in mhz:
        raise ValueError('Expected increasing integer-MHz samples including the 3500-MHz phase reference')
    wave=s[...,1,0]; ph=phase_tracks(wave,mhz.tolist()); power=abs(wave)**2
    rows=[_frequency_row(ph[:,:,j],power[:,:,j],f) for j,f in enumerate(mhz)]
    def finite(key):return [r[key] for r in rows if r[key] is not None]
    shared=finite('joint_target_fraction'); steps=np.diff(ph,axis=1)
    return dict(common_min=min(r['span'] for r in rows),phase_pass=sum(r['span']>=380 and r['ordered'] and r['peak_step']<=8 for r in rows),
        max_step=float(abs(steps).max()),min_signed_step=float(steps.min()),power=[[float(p.min()),float(p.max())] for p in power],
        high_threshold_angular_fraction_min=min(finite('high_ge_040_target_fraction'),default=None),joint_fraction_min=min(shared,default=None),
        joint_fraction_mean=float(np.mean(shared)) if shared else None,max_low_mean_error_given_high=max(finite('low_target_abs_error_mean_given_high'),default=None),rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path,help='Exported native_101.npz containing matrices and frequency_ghz')
    parser.add_argument('--rows',action='store_true',help='Include metrics for each recorded frequency')
    args=parser.parse_args()
    with np.load(args.bank,allow_pickle=False) as data:
        result=summarize(data['matrices'],data['frequency_ghz'])
    if not args.rows:result.pop('rows')
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=='__main__':main()
