"""Audit the input-plane matching options for four frozen, portable ADS two-port banks."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .input_matching import band_bound
from .dual_hybrid_coupled_screen import summarize


def straight_escape(board, width, length):
    """Check a straight extension in the outward direction of the external P1 plane."""
    p=board['terminals'][0]
    if p['port']!='P1' or p['axis']!='X' or not width>0 or not length>0:raise ValueError('Unexpected matching line or launch')
    x,y=p['xy'];end=x-p['inward']*length
    rect=[min(x,end),y-width/2,max(x,end),y+width/2]
    conflicts=[]
    for part in board['coupon']['rectangles']+board['additions']:
        if part['net']==p['net']:continue
        a,b,c,d=part['bounds']
        dx=min(rect[2],c)-max(rect[0],a);dy=min(rect[3],d)-max(rect[1],b)
        if dx>=-1e-9 and dy>=-1e-9:
            conflicts.append(dict(copper=part['name'],overlap_mm2=max(0.,dx)*max(0.,dy)))
    box=board['substrate_bounds']
    return dict(bounds_mm=rect,conflicts=conflicts,within_board=box[0]<=rect[0] and box[1]<=rect[1] and box[2]>=rect[2] and box[3]>=rect[3])


def audit(card):
    d=card['details']; study=d['common_input_matching']
    with np.load(path_for(study['line_bank']),allow_pickle=False) as b:
        f=b['f'];lines=b['s'];dimensions=b['dimensions']
    fmhz=np.rint(f*1000).astype(int)
    if not np.array_equal(fmhz,np.arange(3400,3601,4)) or dimensions.shape!=(len(lines),2) or lines.shape[1:]!=(51,2,2):
        raise ValueError('Changed input-line grid')
    rows=[];evidence=[study['line_bank']]
    for source,record in zip(study['cases'],d['coupled_comparison'],strict=True):
        with np.load(path_for(source['original_matrix']),allow_pickle=False) as b:
            bank=b['s'];np.testing.assert_array_equal(b['f'],f)
        if bank.shape!=(2,128,51,2,2):raise ValueError('Frozen original two-port table required')
        screen=json.loads(path_for(source['screen']).read_bytes())
        states=np.asarray(record['a_v']);bv=record['b_v'];idx=screen['chosen']
        best=screen['rows'][idx];dims=[best['w_mm'],best['l_mm']]
        np.testing.assert_array_equal(dimensions[idx-1],dims)
        if idx<=0:raise ValueError('Reference bypass was selected')
        line=lines[idx-1];z=line[:,1,0]*bank[...,1,0]/(1-line[:,1,1]*bank[...,0,0])
        with np.load(path_for(record['curves']),allow_pickle=False) as final:
            np.testing.assert_allclose(z,final[record['signal']],rtol=0,atol=2e-7)
        before=summarize(fmhz,bank[...,1,0],states,bv);after=summarize(fmhz,z,states,bv)
        bounds=band_bound(bank[1])
        np.testing.assert_allclose([[v['lower'],v['upper']] for v in bounds],[[v['lower'],v['upper']] for v in screen['bound']],rtol=0,atol=2e-8)
        upper=np.array([v['upper'] for v in bounds])
        if np.any((abs(z[1])**2).min(axis=0)>upper+2e-7):raise ValueError('Physical line exceeds the lossless matching limit')
        j=int(upper.argmin())
        rows.append(dict(name=source['parent'],w_mm=dims[0],l_mm=dims[1],before=before,after=after,bound=bounds,
                         limiting_mhz=int(fmhz[j]),limit= bounds[j],
                         source_gain=float(after['high_band_range'][0]-before['high_band_range'][0])))
        evidence.extend([source['original_matrix'],record['curves'],*record['power_states']])
    board=json.loads(path_for(study['board']).read_bytes());r=rows[study['board_index']]
    return dict(case_id=card['id'],observed=dict(geometries=len(rows),input_lines=len(lines),fixed_codes=128,
                    printed_launch=straight_escape(board,r['w_mm'],r['l_mm'])),evidence=[*evidence,study['board']],
                prediction=dict(notice='电路级预测，未经 HFSS 验证',rows=rows))
