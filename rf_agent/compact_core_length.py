"""Change both A coupled lengths while retaining launch geometry measured from each core end."""
from copy import deepcopy
from .compact_crossing_assembly import check_crossing
from .tandem_crossover import plan
from .dual_hybrid_tandem import audit_rectangles


def resize(short,printed,length_mm,height_mm=.2,width_mm=.8):
    if length_mm<=0 or abs(length_mm*10-round(length_mm*10))>1e-8:
        raise ValueError('Invalid grid length')
    old=short['dimensions_mm']['length']
    dx=round(length_mm-old,9)
    def x(v):
        # Negative x belongs to left-hand launches. The right-hand launches start at the core end.
        if 1e-8<v<old-1e-8:raise ValueError('An intermediate feature needs an explicit deformation rule')
        return round(v+dx,12) if v>=old-1e-8 else v
    def rect(r):
        b=r['bounds'];b[0]=x(b[0]);b[2]=x(b[2])
    def coupon(original):
        c=deepcopy(original)
        if c['dimensions_mm']['length']!=old:raise ValueError('Coupons have different starting lengths')
        c['dimensions_mm']['length']=length_mm
        for r in c['rectangles']:rect(r)
        for v in c['terminals']:v['xy'][0]=x(v['xy'][0])
        for line in c['centerlines'].values():
            for v in line:v[0]=x(v[0])
        c['audit']=audit_rectangles(c['rectangles'],c['dimensions_mm']['gap'])
        return c
    extended=deepcopy(printed);extended['coupon']=coupon(printed['coupon'])
    for part in extended['additions']:rect(part)
    for t in extended['terminals']:t['xy'][0]=x(t['xy'][0])
    extended['substrate_bounds'][2]=x(extended['substrate_bounds'][2])
    bare=coupon(short)
    cfg=check_crossing(plan(bare,extended,height_mm),width_mm)
    return cfg,bare
