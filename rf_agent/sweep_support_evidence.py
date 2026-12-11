"""Replay measured sweep reuse and same-bias comparisons without treating interpolation knots as holdouts."""
import json

import numpy as np

from hub.rag.corpus import digest, path_for
from .hfss_sweep_support import compare_exports
from .paired_phase_evidence import transmission
from .phase_metrology import signed_step


def replay(case):
    spec=case['details']['sweep_support']
    checks={}
    states={r['arm']:r for r in spec['states']}
    for name,row in states.items():
        session=json.loads(path_for(row['log']).read_bytes())
        gate=json.loads(path_for(row['readback']).read_bytes())
        if (session['errors'] or digest(path_for(row['project']))!=session['final_sha256']
                or not gate['passed'] or gate['source_sha256']!=session['source_sha256']
                or not gate['checked_at']<=session['solve_start']<session['solve_end']):
            raise ValueError("Changed native project or same-session verification")
        signals={k:path_for(v) for k,v in row['signals'].items()}
        checks[name]=compare_exports(path_for(row['profile']),path_for(row['index']),'Band',signals,row['original_project'])
    reference='F8R'
    target=states[reference]
    hz=np.array(checks[reference]['sweeps']['Interior']['new_solves_hz'])
    if hz.tolist()!=[3440000000,3480000000,3520000000,3560000000]:
        raise ValueError("Unexpected independent matrix-solve inventory in the fine receiver")
    z=transmission(path_for(target['signals']['Interior']),6)[1:-1]
    donor_compare={}
    for a in ('C8','F8','F8R'):
        support=checks[a]['sweeps']['Band']
        i=[support['output_hz'].index(f) for f in hz]
        fitted=transmission(path_for(states[a]['signals']['Band']),51)[i]
        donor_compare[a]=dict(phase_direct_minus_fit_deg=signed_step(fitted,z).tolist(),
                              magnitude_of_complex_difference=abs(z-fitted).tolist(),
                              in_basis=[int(f) in support['basis_hz'] for f in hz],
                              same_native_project=a==reference)
    for a in ('C8','F8','F8R'):
        release=json.loads(path_for(states[a]['release']).read_bytes())
        if release['pins'][release['state_config']]!=digest(path_for(spec['command8'])):
            raise ValueError("Bias is not identical for the donor comparison")
    known={r['arm']:dict(basis_mhz=[float(f/1e6) for f in checks[r['arm']]['sweeps']['Band']['basis_hz']],
                          direct_mhz=[f/1e6 for f in checks[r['arm']]['direct_hz']],
                          independently_checked_mhz=[f/1e6 for f in checks[r['arm']]['independent_interpolation_checks_hz']])
           for r in spec['states']}
    source_diff=json.loads(path_for(spec['fine_import']).read_bytes())['objects']
    if [name for name,v in source_diff.items() if not v['equal']]!=['Air']:
        raise ValueError("Different physical mesh comparison")
    return dict(case_id=case['id'],observed=dict(arms=known,fine_receiver_direct=checks[reference]['comparisons'],
                fine_receiver_sweeps=checks[reference]['sweeps'],interior_mhz=(hz/1e6).tolist(),
                same_code8_comparisons=donor_compare, fine_import_air_delta=source_diff['Air']['added_tetrahedra']-source_diff['Air']['removed_tetrahedra']),
                scope='Four interior matrix solves on the code-8 fine receiver. The donor comparison also changes the air mesh. '
                      'Coincidence at support frequencies cannot establish the error away from the fit. No second code is inferred.',
                evidence=[dict(arm=r['arm'],project=r['project'],sweep=r['signals']['Band'],direct=r['signals']['Direct'],
                               profile=r['profile'],index=r['index'],**({'interior':r['signals']['Interior']} if 'Interior' in r['signals'] else {}))
                          for r in spec['states']])
