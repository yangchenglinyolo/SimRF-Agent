"""Bind loaded two-port measurements to the physical board and the fixed bias table separately."""
import csv
from hashlib import sha256
from io import StringIO
import json
from zipfile import ZipFile

import numpy as np

from hub.rag.corpus import check_native_runs, digest, path_for
from tools.hfss.hfss_evidence import require_convergence
from .paired_phase_evidence import transmission
from .native_adaptive_history import verified_history
from .sheet_fixture_feedback import gamma_z, local_loads, network
from .tandem_loaded_step import landing_plan


def read(name):
    return json.loads(path_for(name).read_bytes())


def centivolts(value):
    n=float(value)*100
    if not np.isfinite(n) or abs(n-round(n))>1e-8:
        raise ValueError("Command is outside the frozen voltage grid")
    return round(n)


def power_window(low, high):
    """Bounds on P_high - P_low for the same target code, frequency and matched ports."""
    if high is None and low is None:
        raise ValueError("At least one loaded measurement is required")
    reference=np.asarray(low if high is None else high,dtype=float)
    if reference.ndim!=1 or not reference.size:
        raise ValueError("Expected a power trace")
    for side in (low, high):
        if side is not None and (np.shape(side)!=reference.shape or not np.isfinite(side).all()
                or np.min(side)<0 or np.max(side)>1):
            raise ValueError("Invalid passive matched-load output power")
    low_min,low_max=(0.,1.) if low is None else (np.asarray(low),np.asarray(low))
    high_min,high_max=(0.,1.) if high is None else (np.asarray(high),np.asarray(high))
    return (high_min-low_max).tolist(), (high_max-low_min).tolist()


def codebook(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=(2,128) or b.shape not in ((2,),(2,128)):
        raise ValueError("Two 128-command tables are required")
    if b.ndim==1:b=np.repeat(b[:,None],128,axis=1)
    return {(tier,code):(centivolts(a[tier,code]),centivolts(b[tier,code]))
            for tier in range(2) for code in range(128)}


def matches(tables, board_key, a0, a1, b):
    if centivolts(a0)!=centivolts(a1):
        return []
    requested=(centivolts(a0),centivolts(b))
    return [dict(table=name,tier=t,code=k,board_matches=source==board_key)
            for name,(source,table) in tables.items() for (t,k),voltages in table.items()
            if voltages==requested]


def read_package(row):
    archive=path_for(row['archive'])
    if digest(archive)!=row['sha256']:
        raise ValueError("Different design archive")
    with ZipFile(archive) as z:
        obj=json.loads(z.read('candidate.json'))
        if obj['id']!=row['id']:raise ValueError("Changed candidate identity")
        rows=list(csv.DictReader(StringIO(z.read('codebook.csv').decode('utf-8-sig'))))
        if [(r['tier'],int(r['code'])) for r in rows]!=[(l,k) for l in ('lo','hi') for k in range(128)]:
            raise ValueError("Missing, reordered or repeated physical commands")
        a,b=[np.array([float(r[field]) for r in rows]).reshape(2,128) for field in ('A_V','B_V')]
        files=set(z.namelist())
        board=None
        if 'hfss/native.s6p' in files:
            if obj['file_components'].get('PrintedBoard')!='hfss/native.s6p':
                raise ValueError("The archived board must also be used by the schematic")
            project=sha256(z.read('hfss/board.aedt')).hexdigest()
            if json.loads(z.read('hfss/session.json'))['final_sha256']!=project:
                raise ValueError("Unbound archived board")
            board=(project,sha256(z.read('hfss/native.s6p')).hexdigest())
        models={sha256(z.read(n)).hexdigest() for n in ('device/original_device_models.py','device/Skyworks_SMV123x.pdf')}
    return board,codebook(a,b),models


def verify_loads(cfg, rb, model, model_hashes):
    a0=cfg.get('bias_A0_V',cfg.get('a_v'));a1=cfg.get('bias_A1_V',cfg.get('a_v'));b=cfg['b_v']
    f=np.arange(3400,3601,4)/1000
    w=2j*np.pi*f
    for curve in [cfg['curves']]+([cfg['curves_A0']] if 'curves_A0' in cfg else []):
        if curve['part']!=model['part'] or set(curve['source_sha256'].values())!=model_hashes:
            raise ValueError('Different varactor source or package')
    def z(v):
        cj=model['cj0']/(1+v/model['vj'])**model['m']
        return w*model['ls']+1/(1/(model['rs']+1000/(w*cj))+w*model['cp']/1000)
    wanted=[gamma_z(z(a0)+w*2.1),gamma_z(z(a1)+w*.82),np.zeros_like(f),gamma_z(1/(1/z(b)+1/(w*1.2)))]
    np.testing.assert_allclose(local_loads(f,cfg,rb['roles']),np.stack(wanted*2,axis=-1),rtol=0,atol=1e-8)
    return a0,a1,b


def replay(card):
    details=card['details'];spec=details['fixed_command_provenance']
    check_native_runs(details,4)
    board=read(spec['board']);parent_hash=digest(path_for(spec['presolve']))
    board_key=tuple(digest(path_for(spec[key])) for key in ('project','six'))
    tables={};shared=None
    for entry in spec['packages']:
        src,commands,model_hashes=read_package(entry)
        if shared is not None and shared!=model_hashes:raise ValueError("Different device definitions across packages")
        shared=model_hashes
        tables[entry['id']]=(src,commands)
    copied=read(spec['transfer'])
    transfer_name=spec['transfer_name']
    moved=codebook(copied['a_v'],copied['b_v'])
    if copied['imported_sha256']!=board_key[1] or tables['03_coupon_retimed'][1]!=moved or tables['04_printed_board'][0]!=board_key:
        raise ValueError('Transferred commands or extracted board changed')
    tables[transfer_name]=(board_key,moved)
    readings=[]
    def bind(label,cfg,rb):
        if cfg['board']!=board or cfg['parent_sha256']!=parent_hash or cfg['lands']!=landing_plan(board):
            raise ValueError("Different printed geometry, terminal references or load sites")
        a0,a1,b=verify_loads(cfg,rb,spec['device'],shared)
        return dict(state=label,a0_v=a0,a1_v=a1,b_v=b,matches=matches(tables,board_key,a0,a1,b))
    for native in details['native_runs']:
        cfg=read(native['configuration']);rb=read(native['readback']);session=read(native['log'])
        if (session['errors'] or session['final_sha256']!=digest(path_for(native['project']))
                or digest(path_for(native['presolve']))!=rb['source_sha256']
                or not rb['checked_at']<=session['solve_start']<=session['solve_end']):
            raise ValueError("Loaded project or its pre-solve audit changed")
        require_convergence(path_for(native['convergence']),target=.01,require_current=True)
        rec=bind(native['label'],cfg,rb)
        wave=transmission(path_for(native['direct']),3)
        rec.update(direct_power=(abs(wave)**2).tolist(),project=native['project'],s2p=native['direct'])
        readings.append(rec)
    repeats=[]
    for run in spec['repeats']:
        rel,rb,session=[read(run[k]) for k in ('release','readback','log')]
        original=next(n for n in details['native_runs'] if n['label']==rel['state'])
        if (rel['pins'][rel['presolve']]!=digest(path_for(original['presolve']))
                or rel['pins'][rel['state_config']]!=digest(path_for(original['configuration']))
                or not rb['passed'] or session['errors'] or digest(path_for(run['project']))!=session['final_sha256']
                or digest(path_for(run['presolve']))!=rb['source_sha256'] or session['source_sha256']!=rb['source_sha256']
                or not rel['released_at']<=rb['checked_at']<=session['solve_start']<=session['solve_end']):
            raise ValueError('Same-bias repeat is not linked to its original physical state')
        repeats.append(dict(arm=run['arm'],state=original['label'],project=run['project'],s2p=run['direct'],
                            direct_power=(abs(transmission(path_for(run['direct']),3))**2).tolist()))
    candidates=[]
    for entry in spec['prepared']:
        cfg=read(entry['configuration']);rb=read(entry['readback']);receipt=read(entry['preparation'])
        if receipt['errors'] or receipt['solved'] or receipt['prepared_sha256']!=rb['source_sha256'] or rb['source_sha256']!=digest(path_for(entry['presolve'])):
            raise ValueError("Prepared control lacks a matching pre-solve readback")
        rec=bind(entry['state'],cfg,rb)
        if not any(m['table']==transfer_name and m['board_matches'] and (m['tier'],m['code'])==(entry['tier'],entry['code']) for m in rec['matches']):
            raise ValueError('Held-out control belongs to a different frozen table')
        candidates.append(rec)
    summary={}
    for name,(source,_) in tables.items():
        rows={}
        for row in readings:
            for hit in row['matches']:
                if hit['table']==name and hit['board_matches']:
                    k=(hit['tier'],hit['code'])
                    if k in rows:raise ValueError('Repeated measures require an explicit mesh or source selection')
                    rows[k]=row['direct_power']
        codes=sorted({k for _,k in rows})
        bounds=[]
        for k in codes:
            low=rows.get((0,k)); high=rows.get((1,k))
            lower,upper=power_window(low,high)
            bounds.append(dict(code=k,low=low,high=high,lower=lower,upper=upper,
                               below_requested_gap=[v<.6-1e-12 for v in upper]))
        summary[name]=dict(low_codes=sorted(k for t,k in rows if t==0),high_codes=sorted(k for t,k in rows if t==1),
                           paired_codes=[k for k in codes if (0,k) in rows and (1,k) in rows],signed_power_gap=bounds)
    high=next(n for n in details['native_runs'] if n['label']=='high02')
    _,matrices=network(path_for(high['direct']),2,3.4,3.6,3)
    history=verified_history(path_for(spec['passes']),path_for(high['convergence']),matrices[-1],3.6)
    tail_power=(abs(history[-3:,1,0])**2).tolist()
    return dict(case_id=card['id'],observed=dict(direct_mhz=[3400,3500,3600],loaded=readings,same_bias_repeats=repeats,prepared_at_registration=candidates,
                  by_table=summary,high02_tail_power=tail_power),
                proposal=dict(action='verify_high_state_change',matched_table='04_printed_board',code=2,
                    necessary_high_for_gap=.60,target_high=.90,
                    existing_single_variable_control=spec['next_control'],
                    scope='Power ratios are for a 50-ohm matched output. The signed gap bound uses a nonnegative unknown low-tier power. It applies to the assigned code and tiers and does not require a matched low run. Independent verification of constant-phase tuning requires both tiers.'),
                evidence=sorted(set([spec['project'],spec['six'],spec['transfer'],spec['passes'],spec['next_control'],
                                      *[e['archive'] for e in spec['packages']],
                                      *[n[k] for n in details['native_runs'] for k in ('project','direct')],
                                      *[p['presolve'] for p in spec['prepared']],*[r[k] for r in spec['repeats'] for k in ('project','direct')]])))
