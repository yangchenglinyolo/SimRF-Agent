"""Reconstruct closed-surface power at the eight load sites of the folded dual hybrid."""
from itertools import combinations
import numpy as np
from .pillbox_power import copper, nodes, power_inwards


def sampling(config, protocol):
    """Use matched box margins and quadrature orders for every site and both ports."""
    rectangles = {s['name']:(s['kind'],s['bounds']) for s in config['lands']['sites']}
    if (len(rectangles)!=8 or sorted(k for k,b in rectangles.values())!=['A0','A0','A1','A1','B','B','R','R']):
        raise ValueError('Expected the eight registered load sheets')
    for p in config['board']['terminals'][:2]:
        x,y=p['xy'];w=p['width']/2
        rect=[x,y-w,x,y+w] if p['axis']=='X' else [x-w,y,x+w,y]
        rectangles[p['port']]=('port',rect)
    if set(k for k,v in rectangles.items() if v[0]=='port')!={'P1','P2'}:
        raise ValueError('Missing the matched external ports')
    largest=max(protocol['margins_mm'])
    for (_,a),(_,b) in combinations(rectangles.values(),2):
        gap=max(b[0]-a[2],a[0]-b[2],b[1]-a[3],a[1]-b[3])
        if gap<=2*largest:
            raise ValueError('Two measurement boxes overlap')
    metals=copper(config);points=[];areas=[];rows=[]
    for s,(kind,(x,y,u,v)) in rectangles.items():
        for h in protocol['margins_mm']:
            for order in protocol['orders']:
                low=-.797-h if kind=='port' else -h
                p,a=nodes([x-h,y-h,low,u+h,v+h,.035+h],metals,order)
                rows.append((s,kind,h,order))
                points.append(p);areas.append(a)
    unique,indices=np.unique(np.round(np.concatenate(points),10),axis=0,return_inverse=True)
    return unique, np.split(indices,np.cumsum([len(a) for a in areas])[:-1]),areas,rows


def evaluate(geometry, vector, matrix, protocol):
    points,indices,areas,rows=geometry
    if np.shape(vector)!=points.shape:
        raise ValueError('Native field and quadrature positions differ')
    sites={};kinds={}
    for (name,kind,_,_),idx,area in zip(rows,indices,areas,strict=True):
        sites.setdefault(name,[]).append(power_inwards(vector[idx],area))
        kinds[name]=kind
    r,t=abs(matrix[0,0])**2,abs(matrix[1,0])**2
    remaining=float(1-r-t)
    expected={'P1':float(r-1),'P2':float(t)}
    if min(abs(e) for e in expected.values())<1e-10 or remaining<=0:
        raise ValueError('Port calibration or two-port residual is undefined')
    err=max(float(np.max(abs(np.array(sites[k])/p-1))) for k,p in expected.items())
    groups={kind:np.sum([values for n,values in sites.items() if kinds[n]==kind],axis=0) for kind in ('A0','A1','B','R')}
    total=sum(groups.values())
    # The six integrations reuse matched margins/orders on disjoint volumes.
    # Any per-group sensitivity outside the registered limit remains visible.
    closure=bool(np.all(total>=0) and np.all(total<=remaining+1e-10))
    group_readouts={}
    for name,values in groups.items():
        spread=float(np.ptp(values)/max(abs(values.mean()),1e-12))
        group_readouts[name]=dict(min_w=float(values.min()),max_w=float(values.max()),spread_fraction=spread,
                                  usable=bool(closure and err<=protocol['port_tolerance_relative']
                                              and values.min()>0 and spread<=protocol['group_spread_fraction']))
    return dict(reflected_w=float(r),transmitted_w=float(t),port_residual_w=remaining,expected_port_inward_w=expected,
                port_relative_error=err,box_total_within_residual=closure,groups=group_readouts,site_inward_w=sites,
                outside_load_boxes_w=[float(remaining-total.max()),float(remaining-total.min())])
