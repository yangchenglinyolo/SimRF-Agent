"""Compute a matched six-port's incident-wave power balance under four passive terminations."""
import numpy as np


def incident_ledger(six, terminations):
    s,g=map(np.asarray,(six,terminations))
    if (s.shape[-2:]!=(6,6) or g.shape[-1:]!=(4,) or not s.size or not g.size
            or not np.isfinite(s).all() or not np.isfinite(g).all() or np.max(abs(g))>1+1e-9):
        raise ValueError('Expected a six-port and four passive reflection coefficients')
    al=np.linalg.solve(np.eye(4)-g[..., :,None]*s[...,2:,2:],g[..., :,None]*s[...,2:,:1])[...,0]
    a=np.concatenate([np.ones_like(al[...,:1]),np.zeros_like(al[...,:1]),al],axis=-1)
    b=(s@a[...,None])[...,0]
    load=abs(b[...,2:])**2-abs(al)**2
    printed=(abs(a)**2-abs(b)**2).sum(axis=-1)
    if np.min(load)<-1e-9 or np.min(printed)<-1.e-5:
        raise ValueError('Apparent active load or board in power balance')
    reflected=abs(b[...,0])**2;output=abs(b[...,1])**2
    np.testing.assert_allclose(reflected+output+load.sum(axis=-1)+printed,1,atol=1e-9,rtol=0)
    return dict(transmission=b[...,1],reflected_wave=b[...,0],reflection=reflected,output=output,load=load,printed=printed)


def power_record(case):
    from hub.rag.corpus import path_for
    from tools.hfss.hfss_evidence import read_snp
    d=case['details'];plan=d['tandem_power_ledger'];f,s,names=read_snp(path_for(plan['network']),6)
    if list(names.values())!=['P1','P2','P3','P4','P5','P6']:
        raise ValueError('Unknown port roles')
    candidate=next(r for r in d['coupled_comparison'] if r['name']=='bias_retimed')
    with np.load(path_for(candidate['curves']),allow_pickle=False) as states:
        y=states[candidate['signal']]
    with np.load(path_for(plan['terminations']),allow_pickle=False) as term:
        np.testing.assert_allclose(term['f'],f,atol=1e-9,rtol=0)
        g=term['g'];share=term['series_resistor_share']
    if g.shape!=(2,128,len(f),4) or share.shape!=(2,128,len(f)) or share.min()<0 or share.max()>1:
        raise ValueError('Invalid fixed-command termination bank')
    result=incident_ledger(s,g)
    np.testing.assert_allclose(result['transmission'],y,atol=2e-7,rtol=0)
    out=result['output'];sites=[]
    for k in (0,1):
        code,j=map(int,np.unravel_index(np.argmin(out[k]),out[k].shape))
        load=result['load'][k,code,j]
        sites.append(dict(level=k,code=code,mhz=round(f[j]*1000),a_v=candidate['a_v'][k][code],b_v=candidate['b_v'][k],
            reflection=float(result['reflection'][k,code,j]),output=float(out[k,code,j]),a_load=float(load[:2].sum()),
            b_load=float(load[2:].sum()),b_fixed_resistor=float(load[2:].sum()*share[k,code,j]),printed_residual=float(result['printed'][k,code,j])))
    return dict(case_id=case['id'],observed=dict(frequency_points=len(f),commands_per_row=128),
                prediction=dict(notice='电路级预测，未经 HFSS 验证',lowest_output=sites,
                                worst_conservation_residual=float(abs(result['reflection']+out+result['load'].sum(axis=-1)+result['printed']-1).max())),
                evidence=[plan['network'],plan['terminations'],candidate['curves']])

