"""Replay the three-frequency HFSS field extraction against its registered intact board."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from .native_discrete_sweep_fields import require_full_field_points
from .tandem_load_flux import sampling,evaluate
from .tandem_high_result import replay as verify_parent
from .dual_hybrid_interstage import same_observations
from .dual_hybrid_branch_power import power_balance
from tools.hfss.hfss_evidence import read_snp


def replay(card,parent,*,individual=False):
    verify_parent(parent)
    d=card['details'];spec=d['load_site_flux']
    if spec['parent_case']!=parent['id'] or d['project']!=parent['details']['project']:
        raise ValueError('Different intact board')
    run,=parent['details']['native_runs']; data=parent['details']['tandem_high_probe']
    reg,session,result=[json.loads(path_for(spec[n]).read_bytes()) for n in ('protocol','session','result')]
    f=reg['mhz']
    if (f!=[3400,3500,3600] or reg['orders']!=[24,32] or reg['margins_mm']!=[.04,.06,.08]
            or session['errors'] or session['completed_mhz']!=f or session['drive_w']!=[1,0]
            or session['reference_ohm']!=50 or session['solution']!=reg['solution'] or result['mhz']!=f
            or reg['pins'][reg['original_aedt']]!=digest(path_for(run['project']))
            or reg['pins'][reg['field_model']]!=digest(path_for(run['project']))):
        raise ValueError('Different source field, physical command or integration protocol')
    for key,hash_key in [('bank','bank_sha256'),('session','field_session_sha256'),('field_s2p','paired_s2p_sha256'),('protocol','protocol_sha256')]:
        if digest(path_for(spec[key]))!=result[hash_key]:
            raise ValueError('Field artifact changed: '+key)
    require_full_field_points(path_for(run['project']).read_text('latin1'),'Direct',f)
    direct=data['direct']
    if reg['pins'][reg['original_s2p']]!=digest(path_for(direct)):
        raise ValueError('Direct export differs from the parent case')
    freq,s,names=read_snp(path_for(direct),2);freq2,s2,n2=read_snp(path_for(spec['field_s2p']),2)
    if freq!=[v/1000 for v in f] or freq!=freq2 or names!=n2 or names!={1:'P1',2:'P2'}:
        raise ValueError('Different field ports or direct frequencies')
    np.testing.assert_allclose(s,s2,rtol=0,atol=1e-12)
    config=json.loads(path_for(run['configuration']).read_bytes())
    geom=sampling(config,reg)
    with np.load(path_for(spec['bank']),allow_pickle=False) as bank:
        np.testing.assert_allclose(bank['coordinates_m'],geom[0]*.001,rtol=0,atol=2e-11)
        rows=[evaluate(geom,bank[f'flux_{mhz}'],np.asarray(m),reg) for mhz,m in zip(f,s,strict=True)]
    if not same_observations(rows,result['rows']):
        raise ValueError('Native vector integration differs from its recorded values')
    previous=parent['details']['tandem_power_fields']['quadratures'][-1]
    control=json.loads(path_for(previous['receipt']).read_bytes())
    original_protocol=json.loads(path_for(previous['protocol']).read_bytes())
    if (reg['port_tolerance_relative']!=original_protocol['port_tolerance_relative'] or
            reg['group_spread_fraction']!=original_protocol['max_resistor_spread_fraction']):
        raise ValueError('Calibration limits no longer match the parent experiment')
    for n in ('P1','P2','BLoad0R','BLoad1R'):
        np.testing.assert_allclose(rows[-1]['site_inward_w'][n],
                    [r['inward_w'] for r in control['rows'] if r['name']==n],rtol=0,atol=1e-8)
    edge,=power_balance(np.asarray(s[:1]),np.asarray(s[-1:]))
    resistance_changes=np.subtract(rows[-1]['site_inward_w']['BLoad0R'],rows[0]['site_inward_w']['BLoad0R'])
    resistance_changes+=np.subtract(rows[-1]['site_inward_w']['BLoad1R'],rows[0]['site_inward_w']['BLoad1R'])
    fractions=[]
    for row in rows:
        p0,p1=[np.asarray(row['site_inward_w'][n]) for n in ('BLoad0R','BLoad1R')]
        if row['groups']['R']['usable'] and np.all(p0>0) and np.all(p1>0):
            share=p1/(p0+p1)
            fractions.append([float(share.min()),float(share.max())])
        else:
            fractions.append(None)
    contrast=dict(output_change_w=edge['margin'],reflected_change_w=-edge['reflection_term'],
                  residual_change_w=-edge['residual_term'],fixed_resistor_box_change_w=[
                      float(resistance_changes.min()),float(resistance_changes.max())],
                  BLoad1R_fraction_of_resistor_pair=fractions)
    result_record=dict(case_id=card['id'],observed=dict(direct_mhz=f,rows=rows,band_edge_change=contrast),
                evidence=[run['project'],direct,spec['field_s2p'],spec['bank'],spec['protocol'],spec['session'],previous['receipt']],
                scope='Retimed high command 2 at A=0.98 V and B=4.20 V on one saved adaptive mesh. Finite neighborhoods include nearby copper and dielectric. Group ranges reflect three surfaces and two quadrature orders at each direct frequency.')
    if individual:
        from .resistor_site_contrast import compare_edges
        result_record["edge_site_contrast"]=compare_edges(result_record["observed"],reg["group_spread_fraction"])
    return result_record
