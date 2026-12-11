"""Realize an ADS backwards-coupled tandem as two folded copper nets with four fixed reference planes."""
from math import hypot, isclose
import re


def layout_from_ads(netlist, pitch_mm=5.4):
    ports = re.findall(r'^Port:(P\d+)\s+(\w+) 0 Num=(\d+) Z=50 Ohm', netlist, re.M)
    if ports != [('P1','AIT','1'), ('P2','AIB','2'), ('P3','AOT','3'), ('P4','AOB','4')]:
        raise ValueError('Unknown external port order or impedance')
    cores = re.findall(r'^MCLIN:\w+\s+(\w+ \w+ \w+ \w+) Subst="Sub1" W=([.\d]+) mm S=([.\d]+) mm L=([.\d]+) mm', netlist, re.M)
    links = re.findall(r'^MLIN2:\w+\s+(\w+ \w+) Subst="Sub1" W=([.\d]+) mm L=([.\d]+) mm', netlist, re.M)
    if ([r[0] for r in cores] != ['AIT AV0 AIB AU0', 'AU1 AOB AV1 AOT']
            or [r[0] for r in links] != ['AU0 AU1','AV0 AV1']
            or cores[0][1:] != cores[1][1:] or links[0][1:] != links[1][1:]):
        raise ValueError('Expected two identical backwards couplers and through-to-input, coupled-to-isolated links')
    if not re.search(r'MSUB H=0\.762 mm Er=3\.66 .*?Cond=5\.8e7 .*?T=0\.035 mm TanD=0\.0037',netlist):
        raise ValueError('ADS reference stack differs')
    w,gap,length = map(float, cores[0][1:])
    wl,link_length = map(float,links[0][1:])
    if not all(v>0 and isclose(v*10,round(v*10),abs_tol=1e-8) for v in (w,gap,length,wl,link_length,pitch_mm)):
        raise ValueError('Dimensions must be positive and on the 0.1 mm grid')
    offset = (link_length-pitch_mm)/2
    if offset-wl/2 < gap-1e-9 or pitch_mm-2*w-gap < gap-1e-9 or wl>w:
        raise ValueError('Fold does not leave clearance for the intervening traces and terminals')
    upper=(w+gap)/2
    rects=[]
    def add(name,net,x0,y0,x1,y1):
        rects.append(dict(name=name,net=net,bounds=[x0,y0,x1,y1]))
    for name,cy,net in [('Core1Upper',upper,'Through'),('Core1Lower',-upper,'Coupled'),
                        ('Core2Upper',pitch_mm+upper,'Through'),('Core2Lower',pitch_mm-upper,'Coupled')]:
        add(name,net,0,cy-w/2,length,cy+w/2)
    centerlines={}
    for name,net,x,sign,y in [('U','Through',length,1,upper),('V','Coupled',0,-1,-upper)]:
        bend=x+sign*offset
        far=bend+sign*wl/2
        for suffix,cy in [('Entry',y),('Exit',y+pitch_mm)]:
            add(name+suffix,net,min(x,far),cy-wl/2,max(x,far),cy+wl/2)
        add(name+'Fold',net,bend-wl/2,y+wl/2,bend+wl/2,y+pitch_mm-wl/2)
        centerlines[name]=[[x,y],[bend,y],[bend,y+pitch_mm],[x,y+pitch_mm]]
    terminals=[dict(port=port,role=role,node=node,net=net,xy=[x,y],inward=direction)
               for port,role,node,net,x,y,direction in [
                   ('P1','Input','AIT','Through',0,upper,1),('P2','Isolated','AIB','Coupled',length,-upper,-1),
                   ('P3','Through','AOT','Through',0,pitch_mm+upper,1),('P4','Coupled','AOB','Coupled',length,pitch_mm-upper,-1)]]
    audit = audit_rectangles(rects,gap)
    return dict(dimensions_mm=dict(width=w,gap=gap,length=length,link_width=wl,link_length=link_length,pitch=pitch_mm,throw=offset),
                rectangles=rects,terminals=terminals,centerlines=centerlines,audit=audit,
                stack_mm=dict(substrate=.762,copper=.035),substrate_er=3.66,substrate_tand=.0037,
                assumptions='Equal rectangular folded links, no external leads, ground landing 0.3 mm long and 0.035 mm high at each internal port.')


def audit_rectangles(parts,gap):
    """Check positive-area or shared-edge contact; point-only contact cannot carry a rail."""
    neighbors={p['name']:set() for p in parts}
    minimum=float('inf')
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            ax,ay,ar,at=a['bounds'];bx,by,br,bt=b['bounds']
            dx=min(ar,br)-max(ax,bx);dy=min(at,bt)-max(ay,by)
            if a['net']!=b['net']:
                minimum=min(minimum,hypot(max(0,-dx),max(0,-dy)))
            elif min(dx,dy)>=-1e-9 and max(dx,dy)>1e-8:
                neighbors[a['name']].add(b['name']);neighbors[b['name']].add(a['name'])
    if minimum < gap-1e-8:
        raise ValueError('Copper nets short or violate the coupled gap')
    for net in ('Through','Coupled'):
        names={p['name'] for p in parts if p['net']==net}
        reached=set();pending=[next(iter(names))]
        while pending:
            name=pending.pop()
            if name not in reached:
                reached.add(name);pending.extend(neighbors[name]-reached)
        if reached!=names:
            raise ValueError('Disconnected copper net '+net)
    return dict(minimum_gap_mm=minimum,nets={k:[p['name'] for p in parts if p['net']==k] for k in ('Through','Coupled')})

