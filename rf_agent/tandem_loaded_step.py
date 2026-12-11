"""Map a printed six-port to component lands and evaluate a pair of directly solved commands."""
from itertools import combinations
from pathlib import Path

import numpy as np
from tools.hfss.hfss_evidence import read_snp, require_convergence, require_linear_grid, require_passive_reciprocal
from tools.hfss.hfss_common import sha256_file


def landing_plan(board):
    """Retain PCB artwork, add the board-family's ground lands, four vias and eight component sheets."""
    copper = board['coupon']['rectangles'] + board['additions']
    pads, vias, sites = [], [], []
    for terminal in board['terminals'][2:]:
        x, y = terminal['xy']
        side = -terminal['inward']
        tag = terminal['node']
        phase = tag.startswith('A')
        if terminal['axis'] != 'X' or terminal['width'] != 1.7:
            raise ValueError('Unsupported load reference plane')
        def interval(a, b):
            return sorted((x + side*a, x + side*b))
        def rect(name, net, a, b, w):
            l, r = interval(a, b)
            return dict(name=name, net=net, bounds=[l,y-w/2,r,y+w/2])
        if not phase:
            pads.append(rect('Island'+tag, 'Island'+tag, .4, 1., 1.7))
        start = .4 if phase else 1.4
        pads.append(rect('Pad'+tag, 'Ground', start, start+1.2, 1.7))
        vias.append(rect('Via'+tag, 'Ground', start+.3, start+.9, .6))
        branches = [('A0', -.45, .6, 0, terminal['net'], 'Ground'),
                    ('A1', .45, .6, 0, terminal['net'], 'Ground')] if phase else [
                    ('R', 0, 1., 0, terminal['net'], 'Island'+tag),
                    ('B', 0, 1., 1., 'Island'+tag, 'Ground')]
        for kind, dy, w, offset, net0, net1 in branches:
            xl, xr = interval(offset-.2,offset+.6)
            sites.append(dict(name=tag+kind, kind=kind, ends=[net0,net1], width=w,
                              bounds=[xl,y+dy-w/2,xr,y+dy+w/2],
                              current_line=[[x+side*(offset-.1),y+dy,.035],[x+side*(offset+.5),y+dy,.035]]))
    gaps = []
    for a,b in combinations(copper+pads,2):
        if a['net']==b['net']:
            continue
        x,y,r,t=a['bounds']; xx,yy,rr,tt=b['bounds']
        gaps.append(np.hypot(max(0,x-rr,xx-r),max(0,y-tt,yy-t)))
    if min(gaps)<.1-1e-7:
        raise ValueError('Component copper clearance')
    return dict(pads=pads,vias=vias,sites=sites,minimum_copper_gap_mm=float(min(gaps)))


def step_metrics(f, before, after):
    f=np.asarray(f)
    a,b=map(np.asarray,(before,after))
    if a.shape!=b.shape or a.shape!=(len(f),2,2) or min(abs(a[:,1,0]).min(),abs(b[:,1,0]).min())<1e-12:
        raise ValueError('Expected nonzero loaded two-port transmission')
    step=np.angle(b[:,1,0]*a[:,1,0].conj(),deg=True)
    return dict(frequency_mhz=np.rint(f*1000).astype(int).tolist(),signed_step_deg=step.tolist(),
                before_power=(abs(a[:,1,0])**2).tolist(),after_power=(abs(b[:,1,0])**2).tolist(),
                max_abs_step_deg=float(abs(step).max()),max_mhz=round(f[abs(step).argmax()]*1000))


def replay(case):
    import json
    from hub.rag.corpus import path_for
    d=case['details']; entry=d['loaded_tandem_step']; sources=[]; full=[]; spot=[]
    for run, direct in zip(d['native_runs'],entry['direct'],strict=True):
        session=json.loads(path_for(run['log']).read_bytes())
        if sha256_file(path_for(run['project']))!=session['final_sha256'] or session['errors']:
            raise ValueError('Solved two-port or session differs')
        require_convergence(path_for(run['convergence']),target=.01,require_current=True)
        for key,grid,arrays in [(run['export'],51,full),(direct,3,spot)]:
            f,s,ports=read_snp(path_for(key),2)
            require_linear_grid(f,3.4,3.6,grid);require_passive_reciprocal(s)
            if ports!={1:'P1',2:'P2'}:
                raise ValueError('Loaded board reference planes differ')
            arrays.append(s)
        sources.extend([run['project'],run['export'],direct])
    band=step_metrics(np.linspace(3.4,3.6,51),*full)
    direct=step_metrics([3.4,3.5,3.6],*spot)
    return dict(case_id=case['id'],observed=dict(band=band,direct=direct),evidence=sources,
                scope='Two adjacent low-power commands with eight explicit RLC sheets, four ground vias and two physical 50-ohm ports.')

