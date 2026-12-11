"""Map the printed six-port ADS board to copper and verify its nominal measurement planes."""
import re
from .dual_hybrid_tandem import audit_rectangles
from .tandem_coupon_evidence import check_launches


def from_netlist(coupon, netlist):
    traces={name:(u,v,float(w),float(l)) for name,u,v,w,l in re.findall(
        r'^MLIN2:(\w+)\s+(\w+) (\w+) Subst="Sub1" W=([.\d]+) mm L=([.\d]+) mm',netlist,re.M)}
    port_nodes={int(i):node for name,node,i in re.findall(r'^Port:(P\d+)\s+(\w+) 0 Num=(\d+) Z=50 Ohm',netlist,re.M)}
    if port_nodes!={1:'AEXT',2:'BEXT',3:'ALoad0',4:'ALoad1',5:'BLoad0',6:'BLoad1'}:raise ValueError('Six-port node roles')
    dim=coupon['dimensions_mm']
    connections={'AUpperLink':('AU0','AU1'),'ALowerLink':('AV0','AV1'),'AExt':('AIT','AEXT'),'BExt':('BIT','BEXT'),
                 'ALoad0':('AOT','ALoad0'),'ALoad1':('AOB','ALoad1'),'BLoad0':('BOT','BLoad0'),'BLoad1':('BOB','BLoad1'),
                 'Interstage':('AIB','BIB'),'BRail0':('BIT','BOT'),'BRail1':('BIB','BOB'),'BRung0':('BIT','BIB'),'BRung2':('BOT','BOB')}
    if set(connections)!=set(traces) or any(traces[n][:2]!=ends for n,ends in connections.items()):
        raise ValueError('Unexpected circuit wire or element')
    core_lines=re.findall(r'^MCLIN:\w+\s+(\w+ \w+ \w+ \w+) Subst="Sub1" W=([.\d]+) mm S=([.\d]+) mm L=([.\d]+) mm',netlist,re.M)
    if ([row[0] for row in core_lines]!=['AIT AV0 AIB AU0','AU1 AOB AV1 AOT'] or
        any(tuple(map(float,row[1:]))!=(dim['width'],dim['gap'],dim['length']) for row in core_lines)):
        raise ValueError('Six-port ADS coupled sections differ from coupon')
    for a,b in [('AUpperLink','ALowerLink'),('BRail0','BRail1'),('BRung0','BRung2'),('AExt','BExt'),
                ('ALoad0','ALoad1'),('BLoad0','BLoad1'),('ALoad0','BLoad0')]:
        if traces[a][2:]!=traces[b][2:]:raise ValueError('Expected symmetric line pair')
    if traces['AUpperLink'][2:]!=(dim['link_width'],dim['link_length']):raise ValueError('Link differs from physical coupon')
    through='Through';other='Coupled';rects=[];terminals=[]
    def rect(n,net,x0,y0,x1,y1):rects.append(dict(name=n,net=net,bounds=[x0,y0,x1,y1]))
    def end(port,name,net,xy,axis,inward,w):
        terminals.append(dict(port='P'+str(port),node=name,net=net,xy=xy,axis=axis,inward=inward,width=w))
    nodes={a['node']:a['xy'] for a in coupon['terminals']}
    x0,y0=nodes['AIB'];wi,li=traces['Interstage'][2:];left=x0+li
    wr,lr=traces['BRung0'][2:];wb,lb=traces['BRail0'][2:];right=left+lb;yt=y0+lr
    if left-wr/2-max(v['bounds'][2] for v in coupon['rectangles'])<dim['gap']-1e-8:
        raise ValueError('B bridge projects into the folded copper')
    rect('Interstage',other,x0,y0-wi/2,left,y0+wi/2)
    for key,y in [('BRail0',yt),('BRail1',y0)]:rect(key,other,left-wr/2,y-wb/2,right+wr/2,y+wb/2)
    for key,x in [('BRung0',left),('BRung2',right)]:rect(key,other,x-wr/2,y0,x+wr/2,yt)
    wx,lx=traces['AExt'][2:];x,y=nodes['AIT']
    rect('AExt',through,x-lx,y-wx/2,x,y+wx/2);end(1,'AEXT',through,[x-lx,y],'X',1,wx)
    rect('BExt',other,left-wx/2,yt,left+wx/2,yt+lx);end(2,'BEXT',other,[left,yt+lx],'Y',-1,wx)
    wl,ll=traces['ALoad0'][2:]
    escape=check_launches(coupon,(lx,li,ll,ll),wi)
    if not escape['all_clear']:raise ValueError('Physical leads cross a folded trace')
    for i,(name,net,(x,y),sign) in enumerate([('ALoad0',through,nodes['AOT'],-1),('ALoad1',other,nodes['AOB'],1),
                                      ('BLoad0',other,(right,yt),1),('BLoad1',other,(right,y0),1)],3):
        xend=x+sign*ll;rect(name,net,min(x,xend),y-wl/2,max(x,xend),y+wl/2);end(i,name,net,[xend,y],'X',-sign,wl)
    all_parts=coupon['rectangles']+rects
    return dict(additions=rects,terminals=terminals,coupon=coupon,audit=audit_rectangles(all_parts,dim['gap']),
                substrate_bounds=[-12.,-8.,right+10.,yt+10.],port_roles=[port_nodes[i] for i in range(1,7)])

