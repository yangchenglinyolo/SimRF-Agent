"""Check raised copper against maximum SC-79 outlines at the registered A diode sites."""
from copy import deepcopy
from itertools import combinations
import numpy as np

from .tandem_crossover import clearance
from .tandem_loaded_step import landing_plan
from .fixed_step_feedback import metrics


def check_crossing(board, width_mm):
    """Keep the inner edge of each strap and both posts while preserving the underlying leads."""
    result = deepcopy(board)
    geometry = result['crossovers']
    base_width = geometry['trace_width_mm']
    if not 0 < width_mm <= base_width or abs(width_mm * 10 - round(width_mm * 10)) > 1e-8:
        raise ValueError('Use a positive strap width on the fabrication grid')
    raised = geometry['raised']
    geometry['trace_width_mm'] = width_mm
    for crossing in geometry['crossings']:
        fold = crossing['fold']
        members = [r for r in raised if r['name'].startswith(fold)]
        if len(members) != 3:
            raise ValueError('Each crossing must have two posts and one roof')
        for part in members:
            box = part['bounds']
            if fold == 'VFold':
                box[0] = box[3] - width_mm
            elif fold == 'UFold':
                box[3] = box[0] + width_mm
            else:
                raise ValueError(fold)
        first, last, roof = [next(r['bounds'] for r in members if r['name'] == fold + suffix)
                             for suffix in ('Post0', 'Post1', 'Roof')]
        footprints = [r['bounds'] for r in result['coupon']['rectangles'] if r['net'] == crossing['net']]
        for post in (first, last):
            # A post at a bend can straddle the fold and the adjacent horizontal trace.
            cuts = [sorted({post[i], post[i+3], *(p[j] for p in footprints for j in (i, i+2)
                            if post[i] < p[j] < post[i+3])}) for i in (0, 1)]
            supported = all(any(p[0]-1e-8 <= (a+b)/2 <= p[2]+1e-8 and p[1]-1e-8 <= (c+d)/2 <= p[3]+1e-8
                                for p in footprints)
                            for a, b in zip(cuts[0], cuts[0][1:]) for c, d in zip(cuts[1], cuts[1][1:]))
            if (abs(post[2] - .035) > 1e-8 or abs(post[5] - roof[2]) > 1e-8
                    or not supported or any(post[i] < roof[i] - 1e-8 or post[i+3] > roof[i+3] + 1e-8 for i in (0, 1))):
                raise ValueError('Incomplete face contact ' + fold)
        crossing['xy'][0] = (roof[0] + roof[3]) / 2
        crossing['area_mm2'] *= width_mm / base_width
        crossing['copper_overlap_xy'][0] = roof[0]
        crossing['copper_overlap_xy'][2] = roof[3]
        crossing['post_contact_mm2'] = width_mm * (first[4] - first[1])

    sites = landing_plan(result)['sites']
    outlines = []
    for site in sites:
        if site['kind'] not in ('A0', 'A1'):
            continue
        a, b = site['current_line']
        x, y, z = [(i + j) / 2 for i, j in zip(a, b)]
        # Datasheet SC-79, max lead-to-lead length 1.70, width 0.90, total height 0.70 mm.
        outlines.append(dict(site=site['name'], bounds=[x-.85, y-.45, z, x+.85, y+.45, z+.70]))
    distances = [(clearance(r['bounds'], s['bounds']), r['name'], s['site']) for r in raised for s in outlines]
    gap, metal, site = min(distances)
    neighbor = min(clearance(a['bounds'], b['bounds']) for a, b in combinations(outlines, 2))
    result['assembly'] = dict(outlines=outlines, min_package_to_crossover_mm=round(gap, 9),
                              limiting_pair=[metal, site], no_package_intersection=gap > 1e-8,
                              min_package_to_package_mm=round(neighbor, 9),
                              scope='Maximum SC-79 package envelopes at nominal diode centers. Solder, placement tolerances and separate matching-component footprints are outside this test.')
    return result


def select_crossing(banks, geometries):
    """Compare fixed code tables across three possible coupling strengths before an EM experiment."""
    ranking = []
    for name, board in geometries.items():
        if not board['assembly']['no_package_intersection']:
            continue
        z = np.asarray([banks[name + '_k' + scale] for scale in ('05', '10', '20')])
        if z.shape != (3, 2, 128, 51) or not np.isfinite(z).all():
            raise ValueError('Expected complete data for both fixed tiers at all three coupling strengths')
        power = abs(z)**2
        gap = power[:, 1] - power[:, 0]
        scores = [metrics(row) for row in z]
        phase = np.rad2deg(np.unwrap(np.angle(z), axis=2))
        steps = np.diff(phase, axis=2)
        shift = 360*np.rint((phase[:,0,0]+phase[:,0,-1]-phase[:,1,0]-phase[:,1,-1])/720)
        span = np.minimum(phase[:,0,-1], phase[:,1,-1]+shift) - np.maximum(phase[:,0,0], phase[:,1,0]+shift)
        ok = (span >= 380) & (steps.min(axis=(1,2)) > 0) & (steps.max(axis=(1,2)) <= 7)
        rank = [min(r['passed'] for r in scores), int((ok & (gap.min(axis=1) >= .60)).sum(axis=1).min()),
                float(gap.min()), float(span.min()), -float(steps.max()), -board['crossovers']['height_mm']]
        margin = np.minimum(.30-power[:,0], power[:,1]-.90).min(axis=(0,2))
        switch = abs(np.angle(z[:,1]*z[:,0].conj(), deg=True)).max(axis=(0,2))
        code = max(range(128), key=lambda c: (margin[c], -switch[c], -c))
        ranking.append(dict(name=name, rank=rank, by_strength=scores, code=code,
                            code_worst_power_margin=float(margin[code]), code_worst_switch_deg=float(switch[code])))
    if not ranking:
        raise ValueError('No geometry cleared the registered package outlines')
    return sorted(ranking, key=lambda r: r['rank'], reverse=True)
