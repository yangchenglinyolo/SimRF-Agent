"""Check single-layer exits and build two insulated copper crossings on the 8 mm folded bridge."""
from copy import deepcopy
from itertools import combinations
from math import dist
import numpy as np

from .tandem_loaded_step import landing_plan


def clearance(a,b):
    n=len(a)//2
    return dist([0.]*n,[max(0.,a[i]-b[n+i],b[i]-a[n+i]) for i in range(n)])


def trace_segment(p,q,width):
    x,y=p;xx,yy=q;h=width/2
    if x==xx and y!=yy:return [x-h,min(y,yy),x+h,max(y,yy)]
    if y==yy and x!=xx:return [min(x,xx),y-h,max(x,xx),y+h]
    raise ValueError('Expected one nonzero Manhattan segment')


def one_bend_exits(coupon):
    """Outward lead followed, optionally, by a square 90-degree bend. Ignore other board copper."""
    result={}
    for source,length in [('P1',4.),('P4',2.2)]:
        term=next(t for t in coupon['terminals'] if t['port']==source)
        x,y=term['xy'];sgn=-term['inward'];w=1.7;h=w/2
        other=[r['bounds'] for r in coupon['rectangles'] if r['net']!=term['net']]
        trials=[]
        for k in range(1,round(10*length)+1):
            a=k/10;corner=(x+sgn*a,y)
            for turn in ([0] if a==length else [-1,1]):
                route=[trace_segment((x,y),corner,w)]
                if turn:
                    route.extend([trace_segment(corner,(corner[0],y+turn*(length-a)),w),
                                  [corner[0]-h,y-h,corner[0]+h,y+h]])
                gap=min(clearance(p,r) for p in route for r in other)
                trials.append(dict(first_mm=a,turn=turn,minimum_gap_mm=gap,clear=gap>=.1-1e-9))
        result[source]=trials
    return result


def plan(compact,printed,height):
    if height<=0 or abs(height*10-round(height*10))>1e-8:raise ValueError('Use positive 0.1 mm height grid')
    reference=printed['coupon'];old=reference['dimensions_mm'];dims=compact['dimensions_mm']
    if (compact['terminals']!=reference['terminals'] or dims['link_length']!=8 or
            {k for k in dims if abs(dims[k]-old[k])>1e-9}!={'link_length','throw'}):
        raise ValueError('The short and long coupon must share cores and terminal planes')
    traces=deepcopy(compact['rectangles'])
    base=[r for r in traces if r['name'] not in ('UFold','VFold')]
    changes=[];raised=[];cuts=[]
    for fold,feed in [('VFold','AExt'),('UFold','ALoad1')]:
        plate=next(r for r in traces if r['name']==fold)
        lead=next(r for r in printed['additions'] if r['name']==feed)
        x,y,xx,yy=plate['bounds'];l,b,r,t=lead['bounds']
        if (min(xx,r)-max(x,l)<dims['link_width']-1e-8 or min(yy,t)-max(y,b)<1.7-1e-8
                or plate['net']==lead['net']):raise ValueError('Crossing position changed')
        opening=[b-.3,t+.3]
        if not y<opening[0]<opening[1]<yy:raise ValueError('Crossing extends past fold end')
        for suffix,lo,hi in [('Near',y,opening[0]),('Far',opening[1],yy)]:
            base.append(dict(name=fold+suffix,net=plate['net'],bounds=[x,lo,xx,hi]))
        posts=[]
        for suffix,lo,hi in [('Post0',opening[0]-.3,opening[0]),('Post1',opening[1],opening[1]+.3)]:
            post=dict(name=fold+suffix,net=plate['net'],bounds=[x,lo,.035,xx,hi,.035+height])
            posts.append(post)
        roof=dict(name=fold+'Roof',net=plate['net'],bounds=[x,posts[0]['bounds'][1],.035+height,xx,posts[1]['bounds'][4],.07+height])
        raised.extend([*posts,roof])
        cuts.append(dict(name=fold+'Cut',net=plate['net'],bounds=[x-.01,opening[0],-.01,xx+.01,opening[1],.045]))
        changes.append(dict(fold=fold,feed=feed,xy=[(x+xx)/2,(b+t)/2],net=plate['net'],under_net=lead['net'],
                            area_mm2=(xx-x)*(t-b),gap_mm=height,post_pitch_mm=opening[1]-opening[0]+.3,
                            copper_overlap_xy=[max(l,x),max(b,y),min(r,xx),min(t,yy)]))
    board={**deepcopy(printed),'coupon':{**deepcopy(compact),'rectangles':base}}
    board.pop('parent_model',None);board.pop('parent_sha256',None);board.pop('audit',None)
    lands=landing_plan(board)
    def planar(r):
        x,y,xx,yy=r['bounds']
        return {**r,'bounds':[x,y,0.,xx,yy,.035]}
    parts=[planar(r) for r in base+board['additions']]+raised
    distances=[];edges={r['name']:set() for r in parts}
    for a,b in combinations(parts,2):
        u,v=a['bounds'],b['bounds']
        if a['net']!=b['net']:
            distances.append(clearance(u,v));continue
        overlap=[min(u[i+3],v[i+3])-max(u[i],v[i]) for i in range(3)]
        if min(overlap)>=-1e-8 and sum(h>1e-8 for h in overlap)>=2:
            edges[a['name']].add(b['name']);edges[b['name']].add(a['name'])
    for net in ('Through','Coupled'):
        names={r['name'] for r in parts if r['net']==net}
        found=set();pending=[next(iter(names))]
        while pending:
            tag=pending.pop()
            if tag not in found:found.add(tag);pending.extend(edges[tag]-found)
        if found!=names:raise ValueError(('Disconnected copper',net,names-found))
    for a in raised:
        for b in lands['pads']:distances.append(clearance(a['bounds'],planar(b)['bounds']))
    if min(distances)<.1-1e-8:raise ValueError('Three-dimensional clearance is below the registered gap')
    board['crossovers']=dict(height_mm=height,crossings=changes,raised=raised,cuts=cuts,minimum_gap_mm=min(distances),
        trace_width_mm=1.7,post_foot_mm=.3,landing_margin_mm=.3,contact_rule='positive face area on both ends of each riser')
    return board
