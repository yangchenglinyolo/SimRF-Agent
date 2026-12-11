"""Separate repeatability of a fine-mesh import from sensitivity to changing the mesh density."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from .volume_mesh_identity import replay_import
from .paired_phase_evidence import transmission
from tools.hfss.hfss_evidence import require_convergence


def replay(card):
    mesh=replay_import(card)['observed']
    s=card['details']['same_bias_mesh_transfer']
    rows=s['states'];signals={}
    load=lambda p:json.loads(path_for(p).read_bytes())
    cfg=load(s['command'])
    if (cfg['code'],cfg['b_v'])!=(8,1.1):raise ValueError('Wrong physical bias')
    for r in rows:
        session=load(r['log']);release=load(r['release']);rb=load(r['readback'])
        if (session['errors'] or digest(path_for(r['project']))!=session['final_sha256'] or not rb['passed']
                or rb['source_sha256']!=session['source_sha256'] or not rb['checked_at']<=session['solve_start']<session['solve_end']
                or release['pins'][release['state_config']]!=digest(path_for(s['command']))):
            raise ValueError('Same-bias or native provenance failed')
        header=path_for(r['direct']).read_text('utf-8-sig').splitlines()[:40]
        if (not any(line.removeprefix('!').lstrip().startswith('File:') and line.split(':',1)[1].strip().replace(chr(92),'/')==r['original_project'] for line in header)
                or 'Normal Completion' not in path_for(r['profile']).read_text(errors='replace')):
            raise ValueError('Native direct export or solver profile mismatch')
        signals[r['arm']]=transmission(path_for(r['direct']),3)
    donor,receiver=card['details']['mesh_import_control']['states']
    require_convergence(path_for(donor['convergence']),target=.001,require_current=True)
    def compare(a,b):
        return dict(degrees=np.angle(signals[b]*signals[a].conj(),deg=True).tolist(),complex_distance=abs(signals[b]-signals[a]).tolist())
    return dict(case_id=card['id'],observed=dict(code=8,mhz=[3400,3500,3600],import_change=compare('F8','F8R'),
        resolution_change=compare('C8','F8R'),changed_solids=mesh['different_solids'],changes=mesh['by_solid'],
        donor_tets=load(donor['mesh_identity'])['tets_solved_inside'],receiver_tets=load(receiver['mesh_identity'])['tets_solved_inside']),
        scope='One fixed low-power bias. Both comparisons are direct-frequency S21 changes. Neither determines the adjacent-code step on the second mesh.',
        evidence=[r[k] for r in rows for k in ('project','direct')]+[card['details']['mesh_import_control']['comparison']])
