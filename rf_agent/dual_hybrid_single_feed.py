"""Validate one moved complete load branch against its original solid and sheet histories."""
import numpy as np
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_interstage import read_lines
from .dual_hybrid_loadfeed import sheet_rectangles

def verify_feed(before, after, side, delta):
    if side not in ('upper','lower') or not np.isfinite(delta) or 2+delta<=0 or abs(10*delta-round(10*delta))>1e-8:
        raise ValueError('Expected a positive length on the 0.1 mm grid')
    index='0' if side=='upper' else '1'
    trace='LoadFeedB'+('T' if side=='upper' else 'B')
    moved={v+index for v in ('Island','PadB','ViaB')}
    sheets={'LoadB'+index,'LoadR'+index}
    base,port=native_board(before);actual,other=native_board(after)
    if set(base)!=set(actual) or not moved|{trace} <= base.keys() or port!=other:raise ValueError('Native solids or ports differ')
    for name,row in base.items():
        expected=dict(row)
        if name==trace:
            if abs(expected['XSize']-2)>1e-7:raise ValueError('Incorrect original load feed length')
            expected['XSize']+=delta
        if name in moved:expected['XPosition']+=delta
        if expected.keys()!=actual[name].keys() or any(abs(v-actual[name][k])>1e-7 for k,v in expected.items()):raise ValueError('Unplanned primitive change on '+name)
    sa,sb=sheet_rectangles(before),sheet_rectangles(after)
    if len(sa)!=10 or set(sa)!=set(sb) or not sheets<=set(sa):raise ValueError('Missing load or port sheets')
    for name,(axis,coords) in sa.items():
        expected=np.array(coords)
        if name in sheets:expected[0]+=delta
        if sb[name][0]!=axis or not np.allclose(sb[name][1],expected,atol=1e-7,rtol=0):raise ValueError('Unexpected sheet change on '+name)
    for name in (f'Load{part}' for part in ('R0','R1','B0','B1','A00','A01','A10','A11')):
        check=("BoundType='Lumped RLC'",)
        x=np.array(read_lines(before,name,check))
        if name in sheets:x[[0,3]]+=delta
        np.testing.assert_allclose(read_lines(after,name,check),x,rtol=0,atol=1e-7)
    return dict(side=side,delta_mm=delta,feed_mm=2+delta,trace=trace,moved_solids=sorted(moved),moved_sheets=sorted(sheets))
