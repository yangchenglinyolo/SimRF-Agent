"""Reconstruct adjacent-code contrasts only where both HFSS receivers have stored a solved matrix."""
import json

import numpy as np

from hub.rag.corpus import digest, path_for
from .hfss_basis_matrices import verify_export
from .phase_metrology import signed_step
from .volume_mesh_identity import BOARD_SOLIDS


def _json(name):
    return json.loads(path_for(name).read_bytes())


def replay(case):
    spec = case['details']['paired_basis']
    states, checks = {}, {}
    for arm, row in spec['states'].items():
        request = _json(row['request'])
        session = _json(row['log'])
        status = _json(row['export_log'])
        project_hash = digest(path_for(row['project']))
        if (session['errors'] or status['errors'] or session['final_sha256'] != project_hash
                or request['project_sha256'] != project_hash
                or digest(path_for(row['index'])) != request['matrix_index_sha256']
                or digest(path_for(row['profile'])) != request['profile_sha256']
                or status['frequencies_hz'] != request['hz']):
            raise ValueError("Native export provenance changed")
        basis = path_for(row['basis'])
        header = basis.read_text('utf-8-sig').splitlines()[:25]
        if (not any(line.startswith('!') and line[1:].lstrip().startswith('File:')
                    and line.split(':',1)[1].strip().replace(chr(92),'/')==request['copy'] for line in header)
                or not any(line.split()==['#','GHz','S','RI','R','50.000000'] for line in header)):
            raise ValueError("Unexpected basis export reference plane, project or format")
        states[arm], checks[arm] = verify_export(path_for(row['profile']), path_for(row['index']),
                                                 path_for(row['stored_matrix']), basis, path_for(row['direct']))
        if sorted(states[arm]) != request['hz']:
            raise ValueError("Requested basis grid differs from the verified export")
    a, b = spec['pair']
    before, after = [_json(spec['commands'][code]) for code in ('8','9')]
    if (before['code'],after['code'])!=(8,9) or any(before[k]!=after[k] for k in ('b_v','board','lands','parent_sha256')):
        raise ValueError("Control or board changed in the endpoint comparison")
    for arm, code in zip((a,b),('8','9'),strict=True):
        rel=_json(spec['states'][arm]['release'])
        if rel['pins'][rel['state_config']]!=digest(path_for(spec['commands'][code])):
            raise ValueError("Receiver bias changed")
    ids = [_json(spec['states'][arm]['identity']) for arm in (a,b)]
    if (ids[0]['objects'] != ids[1]['objects'] or set(ids[0]['objects']) != set(BOARD_SOLIDS)
            or any(identity['project_sha256'] != digest(path_for(spec['states'][arm]['project']))
                   or identity['direct_sha256'] != digest(path_for(spec['states'][arm]['direct']))
                   for arm,identity in zip((a,b),ids,strict=True))):
        raise ValueError("Endpoint meshes differ or are not tied to their solved project")
    def step(first,last,freq):
        return float(signed_step(states[first][freq][1,0],states[last][freq][1,0]))

    rows = [dict(mhz=f/1e6,step_deg=step(a,b,f)) for f in sorted(states[a].keys() & states[b].keys())]
    if not rows or any(abs(row['step_deg'])>=90 for row in rows):
        raise ValueError("No unambiguous shared-knot phase contrast")
    controls=[]
    if 'splitA0' in states:
        mid=_json(spec['commands']['middle'])
        if (mid['bias_A0_V'],mid['bias_A1_V'])!=(after['a_v'],before['a_v']) or mid['board']!=before['board'] or mid['b_v']!=before['b_v']:
            raise ValueError("Intermediate state has different bias or geometry")
        for f in sorted(set.intersection(*(set(s) for s in states.values()))):
            t0,t1=step('load08b','splitA0',f),step('splitA0','load09b',f)
            d8,d9=step('load08b',a,f),step('load09b',b,f)
            common=step(a,b,f)
            if not np.isclose(t0+t1+d9-d8,common,atol=1e-8,rtol=0):
                raise ValueError("Signed three-state and endpoint contrasts do not close")
            controls.append(dict(mhz=f/1e6,A0_original_deg=t0,A1_original_deg=t1,code8_repeat_deg=d8,code9_repeat_deg=d9))
    return dict(case_id=case['id'],observed=dict(pair=spec['pair'],verified=checks,shared_rows=rows,
                minimum=min(rows,key=lambda r:r['step_deg']),maximum=max(rows,key=lambda r:r['step_deg']),
                original_mesh_controls=controls, code9_repeat_at_least_A0_mhz=[
                    r['mhz'] for r in controls if abs(r['code9_repeat_deg'])>=abs(r['A0_original_deg'])]),
                scope='Only common solved knots on this paired mesh. The original three-state contrasts use separate adaptive meshes. '
                      'The knots are used for interpolation and do not validate the curve between them.',
                evidence=[dict(arm=arm,**row) for arm,row in spec['states'].items()])
