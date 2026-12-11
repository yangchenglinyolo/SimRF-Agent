"""Compare a finer adaptive donor with a previously solved identical physical command."""
import json
import re
import numpy as np
from hub.rag.corpus import path_for, digest, check_native_runs
from tools.hfss.hfss_evidence import read_snp, require_convergence, require_passive_reciprocal
from .phase_metrology import signed_step
from .phase_repeatability import disk
from .native_adaptive_history import read_solver_matrices
from .dual_hybrid_interstage import same_observations


def compare(baseline, refined, convergence, matrices, original_disk):
    count = int(re.search(r'(?m)^Completed\s*:\s*(\d+)\s*$', convergence.read_text())[1])
    if len(matrices) != count or count < 3:
        raise ValueError("Incomplete finer adaptive history")
    signals=[]
    for path in (baseline, refined):
        freq, s, ports = read_snp(path, 2)
        if freq != [3.4,3.5,3.6] or ports != {1:'P1',2:'P2'}:
            raise ValueError("Different direct grids or port references")
        require_passive_reciprocal(s)
        signals.append(np.asarray(s))
    history=read_solver_matrices(matrices, 3.4)
    np.testing.assert_allclose(history[-1],signals[1][0],rtol=0,atol=1e-9)
    a,b=[s[:,1,0] for s in signals]
    np.testing.assert_allclose(a[0],complex(*original_disk['center']),rtol=0,atol=1e-10)
    distance=float(abs(b[0]-a[0]))
    return dict(mhz=[3400,3500,3600], phase_change_deg=signed_step(a,b).tolist(),
                power_change=(abs(b)**2-abs(a)**2).tolist(), adaptive_mhz=3400,
                complex_distance=distance, within_original_disk=distance<=original_disk['radius'],
                original_disk_radius=original_disk['radius'], fine_disk=disk(history[-3:,1,0]))


def replay(card):
    d=card['details']
    spec=d['adaptive_donor_repeat']
    check_native_runs(d,2)
    first,second=d['native_runs']
    read=lambda name:json.loads(path_for(name).read_bytes())
    plan=read(spec['disk_registration'])
    release=read(second['release'])
    gate=read(second['readback'])
    session=read(second['log'])
    baseline_config=digest(path_for(first['configuration']))
    if (release['name']!='F8' or release['refine'] is not True or release['state']!=gate['state']
            or set(gate['physics_blocks'])!=set(release['blocks'])
            or release['pins'][release['state_config']]!=baseline_config or plan['command_sha256']['F8R']!=baseline_config
            or release['pins'][release['presolve']]!=digest(path_for(first['presolve']))
            or release['pins'][first['original_project'].replace('/','\\')]!=digest(path_for(first['project']))
            or digest(path_for(second['presolve']))!=session['source_sha256'] or gate['source_sha256']!=session['source_sha256']
            or not release['released_at']<=gate['checked_at']<=session['solve_start']<session['solve_end']):
        raise ValueError("The finer donor lacks the frozen physical command or its native readback")
    require_convergence(path_for(first['convergence']), target=.01, require_current=True)
    require_convergence(path_for(second['convergence']), target=.001, require_current=True)
    observed=compare(path_for(first['export']),path_for(second['export']),path_for(second['convergence']),
                     [path_for(p) for p in spec['matrices']],plan['endpoint_disks'][0])
    archived=read(card['source'])
    if not same_observations(observed,{k:archived[k] for k in observed}):
        raise ValueError("Same-bias numerical change differs from the raw archive")
    return dict(case_id=card['id'],observed=observed,evidence=[
        {k:r[k] for k in ('project','export','convergence','readback')} for r in (first,second)
    ]+[spec['disk_registration'],*spec['matrices']],
        scope="A same-bias code 8 repeat. The fine mesh starts from the original mesh. Only 3.4 GHz has a pass history.")
