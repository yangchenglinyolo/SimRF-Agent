"""Compare a fixed-command reduced load model with terminal voltages on both native HFSS boards."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_branch_fields import integrate,unpack
from .native_surface import read_mesh
from .tandem_loaded_step import step_metrics
from tools.hfss.hfss_evidence import read_snp,require_convergence,require_linear_grid


def load_response(s, gamma):
    """Loaded external S and peak load voltage for each unit-power external incident wave (50 ohm)."""
    s=np.asarray(s);g=np.asarray(gamma)
    if s.shape[-2:]!=(6,6) or g.shape!=s.shape[:-2]+(4,) or not np.isfinite(s).all() or not np.isfinite(g).all():
        raise ValueError('Expected one passive four-load row per six-port matrix')
    if np.max(abs(g))>1+1e-9:raise ValueError('Active termination')
    outgoing=np.linalg.solve(np.eye(4)-s[...,2:,2:]*g[...,None,:],s[...,2:,:2])
    terminated=s[...,:2,:2]+(s[...,:2,2:]*g[...,None,:])@outgoing
    return terminated,10*(1+g[..., :,None])*outgoing


def _mesh(resources,label,axis,drive,mhz):
    stem=label+'_E'+axis
    a,b=[read_mesh(resources[f'{stem}{part}_D{drive}_F{mhz}.aedtplt']) for part in ('Real','Imag')]
    if not np.array_equal(a[0],b[0]):raise ValueError('Incompatible component meshes')
    return a[0],a[1]+1j*b[1]


def terminal_voltages(resources,cfg,drive,mhz,matrix):
    """Use source phases, physical current lines and two nearby parallel cuts for each sheet."""
    xyz,ez=_mesh(resources,'Ports','Z',drive,mhz);errors=[]
    for i,p in enumerate(cfg['board']['terminals'][:2]):
        axis='XY'.index(p['axis']);u,v=p['xy'][axis],p['xy'][1-axis]
        mask=np.isclose(xyz[:,:,axis],u,atol=1e-7,rtol=0).all(axis=1)
        measured=unpack(integrate(xyz[mask][:,:,[2,1-axis,axis]],ez[mask],v,-.7445,.0175)['value'])
        ref=10*((i==drive-1)+matrix[i,drive-1])
        if abs(ref)<1e-10:raise ValueError('Indeterminate port normalization')
        errors.append(float(abs(measured-ref)/abs(ref)))
    if max(errors)>1e-4:raise ValueError('Port fields differ from this drive of the paired direct S2P')
    xyz,ex=_mesh(resources,'Sheets','X',drive,mhz);result=[]
    sites=[k for k in cfg['lands']['sites'] if k['kind'] in ('A0','A1')]
    if [q['name'] for q in sites]!=['ALoad0A0','ALoad0A1','ALoad1A0','ALoad1A1']:raise ValueError('Branch roles')
    for k in sites:
        x,y,r,t=k['bounds'];start,end=np.array(k['current_line'])
        mask=((xyz[:,:,0].min(axis=1)>=x-1e-7)&(xyz[:,:,0].max(axis=1)<=r+1e-7)&
              (xyz[:,:,1].min(axis=1)>=y-1e-7)&(xyz[:,:,1].max(axis=1)<=t+1e-7))
        if not mask.any() or not np.allclose(xyz[mask,:,2],start[2],rtol=0,atol=1e-7):raise ValueError(k['name']+' surface')
        # E is integrated opposite the hot-to-ground sheet line, consistently with the ground-to-hot port calibration.
        result.append([unpack(integrate(xyz[mask],-ex[mask],start[1]+offset*(t-y),start[0],end[0])['value']) for offset in (-.25,0,.25)])
    return np.array(result),errors


def finite_change(old_forward,new_reverse,admittance_change):
    """Reciprocal lumped branch estimate for a finite change using 1 W peak phasors (no conjugation)."""
    a,b,dy=map(np.asarray,(old_forward,new_reverse,admittance_change))
    if a.shape!=b.shape or a.shape!=dy.shape or not all(np.isfinite(x).all() for x in (a,b,dy)):
        raise ValueError('Expected matching old-forward, new-reverse and branch admittance arrays')
    return -.25*a*b*dy


def a_admittances(cfg,f):
    spec=cfg['curves'];grid=spec['frequency_ghz'];w=2*np.pi*np.asarray(f)
    r=np.interp(f,grid,spec['DtcRA']);c=np.interp(f,grid,spec['DtcCA'])
    if np.min(f)<grid[0] or np.max(f)>grid[-1] or np.any(c<=0):raise ValueError('Missing device curve')
    return np.array([1/(r+1j*(w*(l+spec['additional_series_l_nh'])-1000/(w*c))) for l in [2.1,.82,2.1,.82]]).T


def _ranges(f,mask):
    indices=np.flatnonzero(mask)
    return [[int(f[r[0]]),int(f[r[-1]])] for r in np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1) if len(r)]


def replay(case):
    d=case['details'];r=d['tandem_terminal_audit'];runs=d['native_runs']
    configs=[json.loads(path_for(run['configuration']).read_bytes()) for run in runs]
    study=json.loads(path_for(r['study']).read_bytes())
    with np.load(path_for(r['bank']),allow_pickle=False) as bank:
        f=bank['f'];code=[c['code'] for c in configs];level=r['level']
        if len(code)!=2 or code[1]!=code[0]+1 or configs[0]['board']!=configs[1]['board'] or configs[0]['lands']!=configs[1]['lands']:
            raise ValueError('Need paired adjacent commands on identical copper and lands')
        low=study['b_v'][level]
        if any(c['a_v']!=study['a_v'][level][c['code']] or c['b_v']!=low for c in configs):raise ValueError('Bias controls differ')
        reduced=bank['board'][level,code];loads=bank['terminations'][level,code]
    f6,s6,names=read_snp(path_for(r['six']),6);np.testing.assert_allclose(f,f6,rtol=0,atol=1e-9)
    if names!={i:'P'+str(i) for i in range(1,7)}:raise ValueError('Six-port reference planes')
    model=[];volts=[];native=[];direct=[]
    for run,entry,g,y in zip(runs,r['records'],loads,reduced,strict=True):
        require_convergence(path_for(run['convergence']),target=.01,require_current=True)
        if entry['model_sha256']!=case['file_sha256'][run['project']]:raise ValueError('Different field source')
        calc,v=load_response(s6,g)
        np.testing.assert_allclose(calc[:,1,0],y,rtol=0,atol=2e-7)
        model.append(calc);volts.append(v)
        for p,count,arr in [(run['export'],51,native),(entry['direct'],3,direct)]:
            fr,sm,port=read_snp(path_for(p),2);require_linear_grid(fr,3.4,3.6,count)
            if port!={1:'P1',2:'P2'}:raise ValueError('Physical port order')
            arr.append(np.asarray(sm))
    mhz=np.rint(f*1000).astype(int);spot_mhz=[3400,3500,3600]
    sk=step_metrics(f,*model);nk=step_metrics(f,*native);sp=step_metrics(np.array(spot_mhz)/1000,*direct)
    truth=np.asarray(nk['signed_step_deg']);pred=np.asarray(sk['signed_step_deg'])
    error=np.angle(np.exp(1j*np.deg2rad(pred-truth)),deg=True)
    idx=int(np.argmax(abs(error)))
    delta_y=a_admittances(configs[1],f)-a_admittances(configs[0],f)
    for ci,(c,g) in enumerate(zip(configs,loads)):
        ya=a_admittances(c,f)
        gam=(1-50*(ya[:,0]+ya[:,1]))/(1+50*(ya[:,0]+ya[:,1]))
        np.testing.assert_allclose(g[:,:2],np.repeat(gam[:,None],2,axis=1),rtol=0,atol=1e-8)
    vv=[v[:,[0,0,1,1],:] for v in volts]
    modeled=finite_change(vv[0][:,:,0],vv[1][:,:,1],delta_y)
    np.testing.assert_allclose(modeled.sum(axis=1),model[1][:,1,0]-model[0][:,1,0],atol=2e-7,rtol=0)
    all_v=[];maxerr=0
    for c,entry,m in zip(configs,r['records'],direct,strict=True):
        rec=json.loads(path_for(entry['receipt']).read_bytes())
        if (not rec.get('finished') or rec.get('error') or rec['incident_w']!=1 or rec['ref_ohm']!=50 or rec['phase_deg']!=0 or rec['source_ports']!=['P1','P2']
            or rec['drive_ports']!=[1,2] or rec['mhz']!=spot_mhz or rec['solution']!='Setup1 : Direct' or set(rec['exports'])!=set(entry['fields'])):raise ValueError('Field drive or frequencies')
        ff,ss,_=read_snp(path_for(entry['paired']),2)
        np.testing.assert_allclose(ff,np.array(spot_mhz)/1000,rtol=0,atol=1e-9);np.testing.assert_allclose(ss,m,rtol=0,atol=1e-10)
        resources={key:path_for(path) for key,path in entry['fields'].items()}
        vals=[]
        for j,f0 in enumerate(spot_mhz):
            dv=[]
            for drive in (1,2):
                vt,errs=terminal_voltages(resources,c,drive,f0,m[j]);maxerr=max(maxerr,*errs);dv.append(vt)
            vals.append(dv)
        all_v.append(vals)
    field=np.array(all_v) # command, frequency, drive, sheet, transverse cut
    samples=[]
    for j,f0 in enumerate(spot_mhz):
        i=np.flatnonzero(mhz==f0).item();z=field[:,j];delta=direct[1][j,1,0]-direct[0][j,1,0]
        if abs(delta)<1e-8:raise ValueError('Indistinguishable physical transmission change')
        # Both reciprocal assignments and all three transverse cuts are kept; the central forward assignment is nominated in advance.
        est=[finite_change(z[0,drive].T,z[1,1-drive].T,np.broadcast_to(delta_y[i],(3,4))) for drive in (0,1)]
        est=np.array(est);res=abs(est.sum(axis=-1)-delta)/abs(delta)
        gap=[]
        for branch,(a,b) in enumerate([(0,1),(2,3)]):
            ratio=z[:,:,b]/z[:,:,a]
            gap.append(dict(terminal=branch+3,phase_offsets_deg=np.angle(ratio[:,:,:,],deg=True).tolist(),
                            ratios=abs(ratio).tolist()))
        rx=lambda x:[float(np.real(x)),float(np.imag(x))]
        samples.append(dict(mhz=f0,observed_change_ri=rx(delta),model_change_ri=rx(modeled[i].sum()),
                model_step_deg=pred[i],native_step_deg=sp['signed_step_deg'][j],shared_node_checks=gap,
                terminal_estimate_ri=rx(est[0,1].sum()),cut_and_drive_relative_residual=res.tolist(),
                contribution_ri=[rx(v) for v in est[0,1]],reference_residual=float(res[0,1]),
                native_model_magnitude_ratio=float(abs(modeled[i].sum())/abs(delta))))
    false_alarms=_ranges(mhz,(abs(pred)>7)&(abs(truth)<=7))
    misses=_ranges(mhz,(abs(pred)<=7)&(abs(truth)>7))
    return dict(case_id=case['id'],observed=dict(band=nk,direct=sp,max_port_voltage_relative_error=maxerr),
        prediction=dict(notice='电路级预测，未经 HFSS 验证',model_step_deg=pred.tolist(),signed_model_minus_native_deg=error.tolist(),
            largest_discrepancy_mhz=int(mhz[idx]),largest_abs_error_deg=float(abs(error[idx])),model_only_exceeds_7_mhz=false_alarms,native_only_exceeds_7_mhz=misses,
            direct_terminal_tests=samples),
        evidence=[dict(model=run['project'],export=run['export'],direct=rec['direct'],field_receipt=rec['receipt']) for run,rec in zip(runs,r['records'])],
        scope='Two frozen low-tier commands on one printed board. Frequency intervals denote contiguous sampled bins; terminal estimates require independent complex-change closure.')

