"""Identify a full HFSS tetrahedral mesh by material, vertex coordinates and element incidence."""
from hashlib import sha256
from pathlib import Path
import re
import numpy as np

BOARD_SOLIDS = ('Air','Substrate','Ground','Core1Upper','Core1Lower','IslandBLoad0','IslandBLoad1')


def _native_mesh(path):
    with Path(path).open(encoding='ascii') as file:
        text=file.read()
    if (not re.search(r'(?m)^Number of drawing:\s*1\s*$',text) or
            not re.search(r'(?m)^\s*HasCurvElem=false\s*$',text)):
        raise ValueError('Expected one straight-sided native volume mesh')
    def values(name,dtype):
        m=re.search(r'(?m)^\s*'+name+r'\(([^)]+)\)\s*$',text)
        if not m:raise ValueError('Missing '+name)
        return np.fromstring(m[1],dtype=dtype,sep=',')
    el=values('Elements',np.int64);xyz=values('Nodes',np.float64).reshape(-1,3)
    nn,nt=el[:2];records=el[2:].reshape(-1,9)
    if nn!=len(xyz) or nt!=len(records) or not np.all(records[:,:5]==[4,2,2,2,4]) or not np.isfinite(xyz).all():
        raise ValueError('Unsupported tetrahedral export')
    ids=records[:,5:]-1
    if ids.min()<0 or ids.max()>=nn or len(np.unique(ids))!=nn or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0):
        raise ValueError('Invalid vertex indexing')
    return xyz, ids


def fingerprint(path, coordinate_quantum_mm=1e-8):
    xyz,ids=_native_mesh(path)
    nn,nt=len(xyz),len(ids)
    positions=np.rint(xyz/coordinate_quantum_mm).astype('<i8')
    unique,inverse=np.unique(positions,axis=0,return_inverse=True)
    if len(unique)!=nn:raise ValueError('Mesh vertices collide at the coordinate tolerance')
    tets=np.sort(inverse[ids],axis=1)
    order=np.lexsort(tets[:,::-1].T);tets=tets[order].astype('<i8',copy=False)
    if np.any(np.all(tets[1:]==tets[:-1],axis=1)):raise ValueError('Duplicate tetrahedra')
    return dict(nodes=int(nn),tetrahedra=int(nt),coordinate_quantum_mm=coordinate_quantum_mm,
                vertices_sha256=sha256(unique.astype('<i8').tobytes()).hexdigest(),
                tetrahedra_sha256=sha256(tets.tobytes()).hexdigest())


def board_fingerprint(directory):
    return {n:fingerprint(Path(directory)/(n+'.aedtplt')) for n in BOARD_SOLIDS}


def material_change(reference, candidate, tolerance_mm=1e-8):
    """Match actual coordinates across exports, including values on opposite rounding-bin edges."""
    origin, ref_cells = _native_mesh(reference)
    target, target_cells = _native_mesh(candidate)
    order = np.argsort(origin[:, 0], kind='stable')
    sorted_x = origin[order, 0]
    lo = np.searchsorted(sorted_x, target[:, 0] - tolerance_mm)
    hi = np.searchsorted(sorted_x, target[:, 0] + tolerance_mm, side='right')
    mapping = np.full(len(target), -1, dtype=np.int64)
    largest = 0.
    for j, (start, stop) in enumerate(zip(lo, hi)):
        nearby = order[start:stop]
        distances = np.linalg.norm(origin[nearby] - target[j], axis=1)
        within = np.flatnonzero(distances <= tolerance_mm)
        if len(within) > 1:
            raise ValueError('Multiple reference vertices within the prescribed coordinate tolerance')
        if len(within):
            index = within[0]
            mapping[j] = nearby[index]
            largest = max(largest, float(distances[index]))
    valid = mapping[mapping >= 0]
    if len(np.unique(valid)) != len(valid):
        raise ValueError('Candidate vertices do not map one-to-one to the reference')
    removed = np.setdiff1d(np.arange(len(origin)), valid)
    added = np.flatnonzero(mapping < 0)
    mapping[added] = len(origin) + np.arange(len(added))
    def cell_keys(cells):
        ids = np.ascontiguousarray(np.sort(cells, axis=1), dtype='<i8')
        return ids.view(np.dtype((np.void, ids.itemsize*4))).ravel()
    before, after = cell_keys(ref_cells), cell_keys(mapping[target_cells])
    gone = int(len(np.setdiff1d(before, after)))
    new = int(len(np.setdiff1d(after, before)))
    return dict(equal=not (len(removed) or len(added) or gone or new), tolerance_mm=tolerance_mm,
                maximum_matched_displacement_mm=largest, removed_vertices=len(removed), added_vertices=len(added),
                removed_tetrahedra=gone, added_tetrahedra=new, added_vertex_examples_mm=target[added[:8]].tolist())


def compare_exports(reference, candidate):
    return {n:material_change(Path(reference)/(n+'.aedtplt'), Path(candidate)/(n+'.aedtplt')) for n in BOARD_SOLIDS}


def replay_import(case):
    import json
    from hub.rag.corpus import path_for, digest
    from tools.hfss.hfss_evidence import require_convergence
    spec=case['details']['mesh_import_control']
    before,after=spec['states']
    source=path_for(before['project'])
    release=json.loads(path_for(after['release']).read_bytes())
    if (digest(source)!=release['pins'][release['seed_project']] or
            digest(path_for(before['solved_mesh']))!=release['pins'][release['seed_mesh']] or
            digest(path_for(after['linked_mesh']))!=digest(path_for(before['solved_mesh']))):
        raise ValueError('Different source project or linked mesh')
    require_convergence(path_for(before['convergence']),target=.01,require_current=True)
    folders=[]
    for row in (before,after):
        session=json.loads(path_for(row['log']).read_bytes())
        identity=json.loads(path_for(row['mesh_identity']).read_bytes())
        if (session['errors'] or session['final_sha256']!=digest(path_for(row['project'])) or
                identity['project_sha256']!=session['final_sha256'] or identity['direct_sha256']!=digest(path_for(row['direct']))):
            raise ValueError('Geometry export or original network source changed')
        raw=[path_for(p) for p in row['mesh_files']]
        if {p.name for p in raw}!={n+'.aedtplt' for n in BOARD_SOLIDS} or len({p.parent for p in raw})!=1:
            raise ValueError('Incomplete per-body mesh export')
        if board_fingerprint(raw[0].parent)!=identity['objects']:
            raise ValueError('Stored per-body mesh differs')
        folders.append(raw[0].parent)
    change=compare_exports(*folders)
    saved=json.loads(path_for(spec['comparison']).read_bytes())
    if set(change)!=set(saved['objects']):
        raise ValueError('The recorded solids differ')
    for name,row in change.items():
        archived=saved['objects'][name]
        for key in ('equal','tolerance_mm','removed_vertices','added_vertices','removed_tetrahedra','added_tetrahedra'):
            if row[key]!=archived[key]:
                raise ValueError('Imported-mesh topology no longer reproduces')
        for key in ('maximum_matched_displacement_mm','added_vertex_examples_mm'):
            np.testing.assert_allclose(row[key],archived[key],rtol=0,atol=1e-12)
    different=[n for n,v in change.items() if not v['equal']]
    return dict(case_id=case['id'],observed=dict(linked_seed_equal=True,different_solids=different,by_solid=change),
                proposal=dict(action='compare_two_imported_endpoints' if different else 'check_paired_step_on_a_finer_mesh',
                              fixed='Use identical geometry, port reference planes and absolute integration lines; check actual solved connectivity for each loaded state.'),
                evidence=[{k:s[k] for k in ('project','direct','export','mesh_identity')} for s in (before,after)]+[spec['comparison']])


def verify_frozen_pair(first, second, source, files, path_for, digest):
    """Verify both one-pass imports against their donor and against each other's actual solved mesh."""
    import json
    from tools.hfss.hfss_evidence import read_snp, require_convergence, require_linear_grid

    if (len({r['project'] for r in (first,second,source)}) != 3 or source.get('mesh_source_arm')
            or not 0 < source['mesh_target'] <= .01
            or any(r['design'] != source['design'] or r['mesh_source_arm'] != source['arm'] for r in (first,second))
            or first['mesh_partner_arm'] != second['arm'] or second['mesh_partner_arm'] != first['arm']):
        raise ValueError('A paired measurement needs two distinct imported states and one converged donor')
    required = {source['solved_mesh']}
    for state in (first, second):
        required.update([state['release'], state['presolve'], state['linked_mesh']])
        required.update(state['mesh_files'])
        required.update([state['mesh_identity'], state['mesh_spot_export'], state['direct']])
    if set(first['mesh_files']) & set(second['mesh_files']):
        raise ValueError('Each state requires its own native mesh export')
    if not required <= set(files):
        raise ValueError('Raw fixed-mesh evidence is missing from the catalog pins')
    require_convergence(path_for(source['convergence']), target=source['mesh_target'], require_current=True)
    folders=[]
    elements=[]
    donor_project=digest(path_for(source['project']))
    donor_mesh=digest(path_for(source['solved_mesh']))
    for state in (first, second):
        release=json.loads(path_for(state['release']).read_bytes())
        session=json.loads(path_for(state['log']).read_bytes())
        readback=json.loads(path_for(state['readback']).read_bytes())
        if (release['refine'] or release['pins'][release['seed_project']] != donor_project
                or release['pins'][release['seed_mesh']] != donor_mesh or digest(path_for(state['linked_mesh'])) != donor_mesh
                or session['errors'] or digest(path_for(state['project'])) != session['final_sha256']
                or session['source_sha256'] != readback['source_sha256'] or readback['passed'] is not True
                or digest(path_for(state['presolve'])) != session['source_sha256']
                or not release['released_at'] <= readback['checked_at'] <= session['solve_start'] <= session['solve_end']):
            raise ValueError('Fixed-mesh source, imported mesh or native readback differs')
        setup=path_for(state['presolve']).read_text('latin1')
        for token in ("MaximumPasses=1", "ImportMesh=true", "ForceSourceToSolve=false", "AdaptPort=false", "ApplyMeshOp=false",
                      "Soln='"+release['seed_setup']+" : LastAdaptive'"):
            if not re.search(r"(?m)^\s*" + re.escape(token) + r"\s*$", setup):
                raise ValueError('Saved mesh setting differs: ' + token)
        history=path_for(state['convergence']).read_text()
        if any(not re.search(r'(?m)^' + label + r'\s*:\s*1\s*$', history) for label in ('Completed','Maximum')):
            raise ValueError('The linked solve did not use exactly one pass')
        paths = [path_for(name) for name in state['mesh_files']]
        if (len(paths) != len(BOARD_SOLIDS) or len({path.parent for path in paths}) != 1 or
                {path.name for path in paths} != {name + '.aedtplt' for name in BOARD_SOLIDS}):
            raise ValueError('Incomplete native volume mesh exports')
        geometry = board_fingerprint(paths[0].parent)
        identity = json.loads(path_for(state['mesh_identity']).read_bytes())
        if (identity['project_sha256'] != digest(path_for(state['project'])) or
                identity['direct_sha256'] != digest(path_for(state['direct'])) or identity['objects'] != geometry):
            raise ValueError('Mesh export does not match its solved project and direct sweep')
        frequency, original, ports = read_snp(path_for(state['direct']), 2)
        spot_frequency, spot, spot_ports = read_snp(path_for(state['mesh_spot_export']), 2)
        points = state.get('direct_points',3)
        if points not in (3,6,11):
            raise ValueError('Unsupported discrete measurement grid')
        require_linear_grid(frequency, 3.4, 3.6, points)
        if frequency != spot_frequency or ports != {1:'P1',2:'P2'} or ports != spot_ports:
            raise ValueError('Reference planes or frequency grid differ on native mesh re-export')
        np.testing.assert_allclose(original, spot, rtol=0, atol=1e-10)
        folders.append(paths[0].parent)
        count=geometry['Air']['tetrahedra']+geometry['Substrate']['tetrahedra']
        elements.append(count)
        profile = path_for(state['profile']).read_text(errors='replace')
        if not re.search(r'Max solved tets:\s*' + str(count) + r'\b', profile):
            raise ValueError('Volume export and native solve profile disagree on element count')
    if elements[0] != elements[1] or not all(r['equal'] for r in compare_exports(*folders).values()):
        raise ValueError('The actual solved volume mesh differs between the paired states')
    return elements[0]
