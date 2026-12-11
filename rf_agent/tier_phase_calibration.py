"""Measure the phase and power consequences of a center-only, fixed high-tier lookup."""
import json
from pathlib import Path

import numpy as np

from hub.rag.corpus import digest, path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_coverage import from_case
from .hfss_basis_matrices import audit_sweep_export


METHOD_ID = 'dual35-method-center-tier-switch'


def center_lookup(lower, upper):
    """Only center-frequency phasors enter the choice. Preserve the original code on ties."""
    result = {}
    for code, low in lower.items():
        if abs(low) < 1e-10:
            continue
        distances = {key:abs(np.angle(high*low.conjugate(), deg=True)) for key,high in upper.items()
                     if abs(high) >= 1e-10}
        if distances:
            tied = [key for key,v in distances.items() if v <= min(distances.values()) + 1e-12]
            result[code] = min(tied, key=lambda key:(abs(key-code),key))
    return result


def measure(mhz, lower, upper, lookup, preferred, center=3500):
    f = np.asarray(mhz)
    if (f.ndim!=1 or len(f)<2 or not np.all(np.diff(f)>0) or np.count_nonzero(f==center)!=1
            or not lower or not upper or not 0<=preferred[0]<preferred[1]<=1):
        raise ValueError('Expected fixed low/high states on a band containing the calibration frequency')
    for trace in (*lower.values(),*upper.values()):
        if np.shape(trace)!=f.shape or not np.isfinite(trace).all() or np.any(np.abs(trace)>1.00001):
            raise ValueError('Invalid native transmission')
    if set(lookup)-lower.keys() or set(lookup.values())-upper.keys():
        raise ValueError('The frozen lookup includes an unobserved code')
    ic = int(np.flatnonzero(f==center)[0])

    def contrast(low, code):
        high = upper[code]
        valid = (np.abs(low)>=1e-10) & (np.abs(high)>=1e-10)
        angle = np.angle(high*low.conj(), deg=True)
        power_low, power_high = np.abs(low)**2, np.abs(high)**2
        held = (f!=center) & valid
        j = np.flatnonzero(held)[np.argmax(abs(angle[held]))] if held.any() else None
        bracket = (power_low <= preferred[0]+1e-12) & (power_high >= preferred[1]-1e-12)
        return dict(high_code=code, center_deg=float(angle[ic]) if valid[ic] else None,
                    center_low=float(power_low[ic]), center_high=float(power_high[ic]),
                    band_max_low=float(max(power_low)), band_min_high=float(min(power_high)),
                    endpoint_bracket_mhz=f[bracket].tolist(), undefined_phase_mhz=f[~valid].tolist(),
                    worst_off_center_abs_deg=float(abs(angle[j])) if j is not None else None,
                    worst_off_center_mhz=int(f[j]) if j is not None else None,
                    switch_deg=[float(v) if ok else None for v,ok in zip(angle,valid,strict=True)])

    rows = []
    for code, low in sorted(lower.items()):
        rows.append(dict(low_code=code, original=contrast(low,code) if code in upper else None,
                         calibrated=contrast(low,lookup[code]) if code in lookup else None))
    ordered = [lookup[k] for k in sorted(lookup)]
    return dict(mhz=f.tolist(), center_mhz=center, preferred_power=list(preferred), rows=rows,
                observed_low_codes=sorted(lower), observed_high_codes=sorted(upper),
                repeated_high_codes=sorted({k for k in ordered if ordered.count(k)>1}),
                high_indices_strictly_increasing=bool(ordered) and all(b>a for a,b in zip(ordered,ordered[1:])))


def archived(case, method, band, preferred):
    """Verify each parent project and mark exact 50-ohm matrix knots in its exported sweep."""
    details=case['details']
    specs=method['details']['cases'].get(case['id'])
    if not specs or band[0]>=3500 or band[1]<=3500:
        raise ValueError('A registered codebook and a band spanning 3500 MHz are required')
    book=json.loads(path_for(details['codebook']).read_bytes())
    verified=from_case(case)
    tier_order=sorted(range(len(book['rows'])), key=lambda i:book['rows'][i]['target_power'])
    ends=[tier_order[0],tier_order[-1]]
    by_arm={r['arm']:r for r in details['native_runs']}
    waves=[{},{}]
    evidence=[]
    contacts=None
    for source in verified['evidence']:
        arm=source['arm']
        state=book['states'][arm]
        if state['power_row'] not in ends:
            continue
        run=by_arm[arm]
        spec=specs[arm]
        project=path_for(run['project'])
        session=json.loads(path_for(run['log']).read_bytes())
        rb=json.loads(path_for(run['readback']).read_bytes())
        if (session['errors'] or digest(project)!=session['final_sha256'] or not rb['pass']
                or session['presolve_sha256']!=rb['presolve_sha256'] or rb['checked_at']>session['solve_start']
                or not rb['load_overlap_in_last_column_mm2']):
            raise ValueError('Invalid native solve, contacts or presolve readback')
        geo=[rb[k] for k in ('contact_faces','port_contact_area_mm2','exterior_faces','ports')]
        if contacts is None:
            contacts=geo
        if geo!=contacts:
            raise ValueError('Changed ports or contact geometry within this design')
        require_convergence(path_for(run['convergence']),require_current=True)
        audit=audit_sweep_export(project,path_for(spec['index']),path_for(run['profile']),spec['sweep'],
                                 path_for(run['export']),original_project=run['original_project'])
        if Path(audit['stored_file']).resolve()!=path_for(spec['matrix']).resolve():
            raise ValueError('Archived sweep matrix differs from the solution index')
        if audit['sweep_type']!='interpolating' or 3500000000 not in audit['sampled_matrix_hz']:
            raise ValueError('No native center-frequency matrix for lookup calibration')
        ghz,z=network(path_for(run['export']),2)
        mhz=np.rint(ghz*1000).astype(int)
        if not np.isin(band,mhz).all():
            raise ValueError('The selected band endpoints must exist in the exported sweep')
        keep=(mhz>=band[0]) & (mhz<=band[1])
        bucket=waves[ends.index(state['power_row'])]
        if state['code'] in bucket:
            raise ValueError('Duplicate command in a power row')
        bucket[state['code']]=z[keep,1,0]
        evidence.append(dict(**source, code=state['code'], tier=state['power_row'], index=spec['index'],
                             matrix=spec['matrix'], profile=run['profile'], convergence=run['convergence'],
                             exact_sample_hz=audit['sampled_matrix_hz'],max_matrix_error=audit['max_matrix_error']))
    if set(specs)!={r['arm'] for r in evidence}:
        raise ValueError('Incomplete endpoint matrix archive')
    f=mhz[keep]
    ic=int(np.flatnonzero(f==3500)[0])
    lookup=center_lookup(*[{k:z[ic] for k,z in group.items()} for group in waves])
    return dict(case_id=case['id'], method=method['id'], power_tiers=ends, **measure(f,*waves,lookup,preferred),
                evidence=evidence,scope='Each low physical state selects one measured high-tier state at 3500 MHz. '
                'Off-center checks keep that choice and both native reference planes. Wrapped switch phase is distinct '
                'from phase winding or adjacent steps. This diagnostic may reuse high states and cannot certify an ordered codebook.')


def midpoint(lower_case, upper_case, band, preferred):
    """Use the coarse midpoint center for selection, then apply that lookup on both mesh densities."""
    from .midpoint_power_span import replay
    from .paired_phase_evidence import transmission
    from .phase_transfer import DIRECT_MHZ
    checked=replay(lower_case,upper_case)
    if list(band)!=[int(DIRECT_MHZ[0]),int(DIRECT_MHZ[-1])]:
        raise ValueError('Use the full registered direct midpoint band')
    waves=[[],[]]
    for card in (lower_case,upper_case):
        runs={r['arm']:r for r in card['details']['native_runs']}
        spec=card['details']['heldout_phase_transfer']
        for k,arms in enumerate(spec['endpoints']):
            waves[k].append({code:transmission(path_for(runs[a]['direct']),len(DIRECT_MHZ))
                             for code,a in zip(spec['codes'],arms,strict=True)})
    center=int(np.flatnonzero(DIRECT_MHZ==3500)[0])
    lookup=center_lookup(*[{k:v[center] for k,v in group.items()} for group in waves[0]])
    return dict(case_id=upper_case['id'], calibration='coarse mesh; 3500 MHz only',
                rows=[dict(mesh=label,**measure(DIRECT_MHZ,*group,lookup,preferred))
                      for label,group in zip(('coarse','fine'),waves,strict=True)],evidence=checked['evidence'],
                scope='Same frozen selection applied to both meshes, codes 63 and 64, eleven directly solved frequencies.')
