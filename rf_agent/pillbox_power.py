"""Integrate real Poynting flux over a small closed box, excluding solver-excluded conductor interiors."""
import numpy as np


def copper(cfg):
    b=cfg['board'];lands=cfg['lands']
    def block(rect,z0,z1):
        x,y,u,v=rect
        return [x,y,z0,u,v,z1]
    boxes=[block(r['bounds'],0,.035) for r in b['coupon']['rectangles']+b['additions']+lands['pads']]
    boxes += [block(p['bounds'],-.762,0) for p in lands['vias']]
    boxes.append(block(b['substrate_bounds'],-.797,-.762))
    for p in b['terminals'][:2]:
        x,y=p['xy'];w=p['width']/2;l=.3*p['inward']
        rect=[min(x,x+l),y-w,max(x,x+l),y+w] if p['axis']=='X' else [x-w,min(y,y+l),x+w,max(y,y+l)]
        boxes.append(block(rect,-.762,-.727))
    return np.array(boxes)


def nodes(bounds, metals, order):
    """Outward unit-normal area vectors in m² and ordinates in mm; integrate each material region separately."""
    low,high=np.array(bounds).reshape(2,3)
    if order<2 or np.min(high-low)<=0:raise ValueError('Invalid box or quadrature order')
    knots,weights=np.polynomial.legendre.leggauss(order)
    pts=[];areas=[]
    for k in range(3):
        i,j=[v for v in range(3) if v!=k]
        for location,sign in [(low[k],-1),(high[k],1)]:
            cut=metals[(metals[:,k]<location)&(metals[:,k+3]>location)]
            cut=cut[(cut[:,i]<high[i])&(cut[:,i+3]>low[i])&(cut[:,j]<high[j])&(cut[:,j+3]>low[j])]
            def intervals(a):
                vals=[low[a],high[a],*cut[:,a],*cut[:,a+3]]
                if a==2:vals+=[-.797,-.762,-.727,0,.035]
                v=np.unique(np.clip(np.round(vals,10),low[a],high[a]))
                return zip(v[:-1],v[1:])
            for a,b in intervals(i):
                for c,d in intervals(j):
                    mid=np.zeros(3);mid[k]=location;mid[i]=(a+b)/2;mid[j]=(c+d)/2
                    if np.any(np.all((cut[:,:3]<mid)&(cut[:,3:]>mid),axis=1)):continue
                    p=np.tile(mid,(order,order,1))
                    p[...,i]+=knots[:,None]*(b-a)/2
                    p[...,j]+=knots[None,:]*(d-c)/2
                    normal=np.zeros_like(p)
                    normal[...,k]=sign*np.outer(weights,weights)*(b-a)*(d-c)*.25e-6
                    pts.append(p.reshape(-1,3));areas.append(normal.reshape(-1,3))
    return np.concatenate(pts),np.concatenate(areas)


def power_inwards(poynting, normal_area):
    flux,area=map(np.asarray,(poynting,normal_area))
    if flux.ndim!=2 or flux.shape!=area.shape or flux.shape[1]!=3 or not np.isfinite(flux).all():
        raise ValueError('Missing external field samples')
    return float(-np.einsum('ij,ij->',flux,area))
