import json
import pytest
from rf_agent import capabilities as c, m1_m4_tools as m


def run(**args):
    return c.invoke('rf_field_compare', args, policy=c.ToolPolicy())


def write(root, phase=179, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    data = dict(quantity='Jsurf', component='x', frequency_ghz=3.5, excitation='P1',
                solution='Setup : Sweep', termination='matched', normalization='1W',
                samples=[dict(xyz_mm=[0,0,0], magnitude=1, phase_deg=phase)])
    for k, name in [('model','a.aedt'), ('touchstone','a.s4p')]:
        (root/name).write_bytes(b'fixture')
        data[k] = name
        data[k+'_sha256'] = m.sha256_file(root/name)
    (root/'field_samples.json').write_text(json.dumps(dict(data, **overrides)))


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    a,b = [tmp_path/'runs/rf_agent'/k for k in ('a','b')]
    write(a); write(b,-179)
    return a,b


def test_field_read(pair):
    a,b=pair
    out=run(archive_dir=str(a),compare_dir=str(b))
    assert out['highlights'][0]['delta_phase_deg']==2 and out['status']=='DIAGNOSTIC_ONLY'
    assert 'delta_phase_deg' not in run(archive_dir=str(a))['highlights'][0]
    (b/'a.aedt').write_bytes(b'corrupt')
    assert run(archive_dir=str(b))['status']=='INVALID_EVIDENCE'
    (b/'field_samples.json').unlink()
    assert run(archive_dir=str(b))['status']=='NEEDS_EXPORT'


@pytest.mark.parametrize('key,value',[('component','y'),('frequency_ghz',3.6),('termination','open'),
                                      ('normalization','2W'),('excitation','P2'),('solution','other'),
                                      ('samples',[dict(xyz_mm=[1,0,0],magnitude=2,phase_deg=None)])])
def test_field_controls(pair,key,value):
    a,b=pair
    write(b,**{key:value})
    assert run(archive_dir=str(a),compare_dir=str(b))['status']=='NOT_COMPARABLE'


def test_access(pair,monkeypatch):
    a,b=pair
    with pytest.raises(ValueError): run(archive_dir=str(a.parent.parent))
    with pytest.raises(c.ToolError):
        c.invoke('rf_field_compare',dict(archive_dir=str(a)),policy=c.ToolPolicy(readable_runs=frozenset()))
    monkeypatch.setenv('RF_BLIND_SANDBOX','1')
    with pytest.raises(c.ToolError): run(archive_dir=str(a))


def test_common_scale(pair):
    from rf_agent.field_diagnostics import plot_fields
    fig = plot_fields(*pair)
    assert fig.axes[0].collections[0].get_clim() == fig.axes[2].collections[0].get_clim()
    assert fig.axes[1].collections[0].get_clim() == (-180,180)


def test_export_queue_is_explicit_and_zero_cost(monkeypatch):
    args = dict(run_id='j_'+'1'*18, request_id='test_field', quantity='E', solution='Setup1 : LastAdaptive',
                frequency_ghz=3.5, excitation='P1:1', component='x',points_mm=[[0,0,0]])
    with pytest.raises(c.ToolError):
        c.invoke('rf_field_export', args, policy=c.ToolPolicy())
    calls=[]
    def submission(kind,payload,**kw):
        calls.append((kind,payload,kw))
        return dict(id='j_'+'2'*18,kind=kind,state='queued')
    monkeypatch.setattr(c.jobs,'submit_job',submission)
    monkeypatch.setattr(c,'_job_output',lambda job,**kw:job)
    c.invoke('rf_field_export',args,policy=c.ToolPolicy(scope='fixture',solve_budget=0))
    assert calls[0][0]=='field_export' and calls[0][2]['tool_budget'][-1]==0
    assert 'request_id' not in calls[0][1]
