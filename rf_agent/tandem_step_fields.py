"""Compare matched-drive surface current and exact terminal phasors for the folded board."""
import json
import numpy as np
from .dual_hybrid_branch_fields import complex_mesh, integrate, relative, unpack
from .native_adaptive_history import last_pass_comparison, verified_history, check_solver_matrices
from tools.hfss.hfss_evidence import read_snp


def sample(paths, board, matrix):
    xy, ez = complex_mesh(paths, 'PortZ', 3400)
    errors = []
    for i, p in enumerate(board['terminals'][:2]):
        axis = 0 if p['axis']=='X' else 1
        u,v = p['xy'][axis],p['xy'][1-axis]
        mask = np.isclose(xy[:,:,axis],u,rtol=0,atol=1e-7).all(axis=1)
        line = integrate(xy[mask][:,:,[2,1-axis,axis]],ez[mask],v,-.7445,.0175)
        target = 10*(1+matrix[0,0] if i==0 else matrix[1,0])
        errors.append(float(abs(unpack(line['value'])-target)/abs(target)))
    parts = {p['name']:p['bounds'] for p in board['coupon']['rectangles']+board['additions']}
    currents = {}
    for direction in 'XY':
        xyz,j = complex_mesh(paths,'Copper'+direction,3400)
        axis = 'XY'.index(direction)
        cross = xyz[:,:,[1-axis,axis,2]]
        for name in ('AExt','Interstage','ALoad0','ALoad1','BLoad0','BLoad1','BExt','Core1Upper','Core1Lower','Core2Upper','Core2Lower'):
            if direction!=('Y' if name=='BExt' else 'X'): continue
            rect=parts[name];lo,hi=rect[1-axis],rect[3-axis]
            at=(rect[axis]+rect[axis+2])/2
            window=((cross[:,:,1].min(axis=1)<=at+1e-5)&(cross[:,:,1].max(axis=1)>=at-1e-5)&
                    (cross[:,:,0].max(axis=1)>=lo)&(cross[:,:,0].min(axis=1)<=hi))
            currents[name]={}
            for layer,z in [('signal',0.),('ground',-.762)]:
                chosen=window&np.isclose(xyz[:,:,2],z,rtol=0,atol=1e-7).all(axis=1)
                currents[name][layer]=integrate(cross[chosen],j[chosen],at,lo,hi)
    return dict(port_complex_voltage_relative_error=errors,currents=currents)


def replay(case):
    from hub.rag.corpus import path_for
    from .tandem_loaded_step import replay as networks
    result=networks(case)
    observed=result['observed'];details=case['details']
    records=details['loaded_tandem_step']['fields']
    states=[];histories=[]
    for run,record in zip(details['native_runs'],records,strict=True):
        ex=json.loads(path_for(record['receipt']).read_bytes());conf=json.loads(path_for(run['configuration']).read_bytes())
        if (ex.get('error') or not ex['finished'] or ex['incident_w']!=[1,0] or ex['phase_deg']!=[0,0] or ex['source_ports']!=['P1','P2']
            or ex['solution']!='Setup1 : LastAdaptive' or ex['mhz']!=3400 or ex['ref_ohm']!=50 or record['model_sha256']!=case['file_sha256'][run['project']]):
            raise ValueError('Current fields do not match drive or solved board')
        f,s,_=read_snp(path_for(record['adaptive']),2)
        _,d,_=read_snp(path_for(record['direct']),2)
        np.testing.assert_allclose(f,[3.4],atol=1e-9,rtol=0)
        np.testing.assert_allclose(s[0],d[0],atol=1e-9,rtol=0)
        mat=np.array(s[0])
        H=verified_history(path_for(record['passes']),path_for(run['convergence']),mat,3.4)
        check_solver_matrices([path_for(p) for p in record['matrices']],H,3.4);histories.append(H)
        if set(ex['exports'])!=set(record['surfaces']):raise ValueError('Missing field export')
        paths={n.replace('.aedtplt','_3400.aedtplt'):path_for(p) for n,p in record['surfaces'].items()}
        states.append(dict(code=run['code'],**sample(paths,conf['board'],mat)))
    changes={}
    for name in states[0]['currents']:
        changes[name]={}
        for layer in ('signal','ground'):
            a,b=[v['currents'][name][layer] for v in states]
            changes[name][layer]=relative(unpack(b['value']),unpack(a['value']),(b['sided_difference'],a['sided_difference']))
    observed.update(fields=states,changes=changes,last_three_pairings_deg=last_pass_comparison(*histories).tolist())
    result['evidence']+=[r['receipt'] for r in records]
    return result

