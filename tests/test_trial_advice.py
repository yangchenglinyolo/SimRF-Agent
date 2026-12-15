from pathlib import Path
import pytest
from rf_agent import capabilities as c, trial_advice as ta


@pytest.fixture
def records(monkeypatch,tmp_path):
    monkeypatch.setattr(ta.m4,'ROOT',tmp_path)
    def read(path,device):
        name=path.name
        if name=='invalid':
            raise ValueError('No verified converged data')
        return dict(params=dict(w_mm=1.0 if name=='base' else 1.1,h_mm=2 if name=='both' else 1),
                    margins=dict(rl=1 if name=='base' else -1), verdict='VALID_FAIL', evidence={},
                    context=('new material' if name=='other' else 'same', {'rl': (10,'dB')}))
    monkeypatch.setattr(ta,'_read',read)
    root=tmp_path/'runs/rf_agent'
    return dict(device_id='mmw_28g_siw_bpf_v4',archive_dir=str(root/'base'),
                trial_archive_dirs=[str(root/n) for n in ['one','both','other','invalid']],
                candidates=[dict(name=str(v),parameter='w_mm',value_mm=v,predictions={'A':1,'B':-1})
                            for v in (1,1.1,1.2,1.25)])


def test_optional_ranking_and_evidence(records):
    r=c.invoke('rf_trial_advice',dict(records,remaining_solves=1))
    assert [x['index'] for x in r['skipped']]==[3,4]
    assert [x['value_mm'] for x in r['suggestions']]==[1.2]
    assert [pair['indices'] for pair in r['controlled_pairs']] == [[0,1],[1,2]]
    pair=r['controlled_pairs'][0]
    assert pair['margin_slope_per_mm']['rl']==pytest.approx(-20)
    assert pair['lost_constraints']==['rl']
    assert not r['automatic_submission']


def test_advice_no_budget_or_missing_base(records):
    for args in [records,dict(records,remaining_solves=0)]:
        result=c.invoke('rf_trial_advice',args)
        assert not result['suggestions'] and result['controlled_pairs']
    assert c.invoke('rf_trial_advice',dict(records,archive_dir=records['trial_archive_dirs'][-1]))['status']=='INSUFFICIENT_EVIDENCE'


def test_no_cross_task_memory(records,monkeypatch):
    monkeypatch.setenv('RF_BLIND_SANDBOX','1')
    assert 'rf_trial_advice' not in {x['name'] for x in c.tool_specs()}
    with pytest.raises(c.ToolError):
        c.invoke('rf_trial_advice',records)


def test_unconverged_rejected(tmp_path,monkeypatch):
    device='mmw_28g_siw_bpf_v4'
    geo=dict(topology=ta.m4.M4_NON_ARRAY_DEVICES[device]['topology'],units='mm',substrate={'er':2},parameters={'a_mm':1})
    ev=dict(geometry_ir=geo,model_path=tmp_path/'a.aedt',touchstone_path=tmp_path/'a.s2p')
    monkeypatch.setattr(ta,'load_json',lambda root,k: ev if k=='evidence.json' else geo)
    monkeypatch.setattr(ta.m4,'m1_validity_gate',lambda **kw:dict(gate_verdict='VALID_FAIL',model_validity=dict(checks=dict(convergence_gate='FAIL'))))
    with pytest.raises(ValueError,match='converged'):
        ta._read(tmp_path,device)
