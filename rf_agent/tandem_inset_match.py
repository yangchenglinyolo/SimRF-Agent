"""Screen a feed-width perturbation inside the already routable printed P1 launch."""
import numpy as np
from .dual_hybrid_tandem import audit_rectangles


def inset_geometry(board, width, lead=.3):
    ext, = (p for p in board['additions'] if p['name']=='AExt')
    x,b,r,t=ext['bounds'];y=(b+t)/2
    if (not np.isclose((r-x),4) or not np.isclose(t-b,1.7) or width<=0 or lead<=0 or 2*lead>=r-x
            or any(abs(v*10-round(v*10))>1e-8 for v in (width,lead))):
        raise ValueError('Unsupported input launch or dimensions')
    bounds=[x+lead,y-width/2,r-lead,y+width/2]
    parts=[dict(ext,name='PortLead',bounds=[x,b,x+lead,t]),dict(ext,name='MatchInsert',bounds=bounds),
           dict(ext,name='CoreLead',bounds=[r-lead,b,r,t])]
    other=[p for p in board['additions'] if p!=ext]
    audit=audit_rectangles(board['coupon']['rectangles']+other+parts,.1)
    return dict(original=ext['bounds'],insert=bounds,width_mm=width,length_mm=r-x-2*lead,lead_mm=lead,
                minimum_gap_mm=audit['minimum_gap_mm'])


def chain(matrix):
    """Normalized ABCD for a reciprocal or nonreciprocal through path."""
    s=np.asarray(matrix);a,b=s[...,0,0],s[...,0,1];c,d=s[...,1,0],s[...,1,1]
    if s.shape[-2:]!=(2,2) or np.min(abs(c))<1e-9:raise ValueError('Singular through path')
    return np.stack([(1+a)*(1-d)+b*c,(1+a)*(1+d)-b*c,(1-a)*(1-d)-b*c,(1-a)*(1+d)+b*c],axis=-1).reshape(s.shape)/(2*c[...,None,None])


def cascade_input(control, change):
    """Evaluate a transfer-matrix input correction followed by the unchanged loaded two-port."""
    a,b=change[...,0,0],change[...,0,1];c,d=change[...,1,0],change[...,1,1]
    total=a+b+c+d
    s22=(-a+b-c+d)/total;s21=2/total;s11=(a+b-c-d)/total;s12=2*(a*d-b*c)/total
    denom=1-s22*control[...,0,0]
    return s21*control[...,1,0]/denom, s11+s12*s21*control[...,0,0]/denom
