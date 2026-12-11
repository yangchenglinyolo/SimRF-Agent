"""Measure code-dependent phase shifts when switching power at fixed physical commands."""
import json
import numpy as np
from hub.rag.corpus import digest, path_for
from tools.hfss.hfss_evidence import read_snp, require_convergence
from .phase_metrology import signed_step


def circular(value):
    return (np.asarray(value) + 180) % 360 - 180


def common_rotation(switches):
    """Exact best-case residual when one tier gets one arbitrary rotation at each frequency."""
    angles=np.asarray(switches)
    if angles.ndim!=2 or min(angles.shape)<1 or not np.isfinite(angles).all():
        raise ValueError('Expected one phase-switch value per physical code and frequency')
    normalized=circular(angles)
    order=np.argsort(normalized,axis=0,kind='stable')
    ordered=np.take_along_axis(normalized,order,axis=0)
    gaps=np.diff(ordered,axis=0,append=ordered[:1]+360)
    end=np.argmax(gaps,axis=0)
    start=(end+1)%len(ordered)
    j=np.arange(angles.shape[1])
    radius=(360-gaps[end,j])/2
    correction=circular(-(ordered[start,j]+radius))
    np.testing.assert_allclose(np.max(abs(circular(normalized+correction)),axis=0),radius,rtol=0,atol=1e-10)
    return radius,correction,np.stack([order[start,j],order[end,j]])


def measure(frequencies, codes, levels, transmission):
    """Axes are command, nominal power (low to high), and frequency in MHz."""
    f=np.asarray(frequencies)
    z=np.asarray(transmission)
    anchors=[3480,3500,3520]
    if (f.ndim!=1 or len(f)<5 or not np.all(np.diff(f)>0) or not np.isin(anchors,f).all()
            or len(codes)!=2 or codes[0]>=codes[1] or len(levels)<2 or len(set(levels))!=len(levels)
            or z.shape!=(2,len(levels),len(f)) or not np.isfinite(z).all()
            or np.any(abs(z)<1e-10) or np.any(abs(z)>1.00001)):
        raise ValueError('Two ordered commands, fixed power tiers, and a common sampled band are required')
    ia,ic,ib=np.searchsorted(f,anchors)
    held=~np.isin(f,anchors)
    rows=[]
    # Use unit phasors to retain valid cross-products even at low transmission.
    unit=z/abs(z)
    switches=unit[:,-1]*unit[:,0].conj()
    for code,trace,wave in zip(codes,switches,z,strict=True):
        phase=np.angle(trace,deg=True)
        cal=phase[[ia,ic,ib]]
        changes=circular(np.diff(cal))
        if np.any(abs(changes)>=180-1e-9):
            raise ValueError('A calibration interval has ambiguous winding')
        slope=float(sum(changes)/(f[ib]-f[ia]))
        constant=circular(phase-phase[ic])
        residual=circular(phase-phase[ic]-slope*(f-f[ic]))
        p=abs(wave)**2
        ordered=np.all(np.diff(p,axis=0)>0,axis=0)
        bracket=(p[0]<=.30)&(p[-1]>=.90)
        rows.append(dict(code=int(code),switch_deg=phase.tolist(),power=p.tolist(),
            center_power=p[:,ic].tolist(),ordered_mhz=f[ordered].tolist(),endpoint_bracket_mhz=f[bracket].tolist(),
            center_delay_ns=-slope/.36,center_switch_deg=float(phase[ic]),
            const_max_error_deg=float(np.max(abs(constant[held]))),delay_max_error_deg=float(np.max(abs(residual[held]))),
            delay_worst_mhz=int(f[held][np.argmax(abs(residual[held]))])))
    # This double difference is also the change in the between-code phase shift when changing tier.
    interaction=signed_step(*switches)
    between=unit[1]*unit[0].conj()
    np.testing.assert_allclose(circular(interaction-signed_step(between[0],between[-1])),0,atol=1e-10,rtol=0)
    bound=abs(interaction)/2
    j=int(np.argmax(bound))
    return dict(mhz=f.tolist(),levels=list(levels),codes=list(codes),rows=rows,
        interaction_deg=interaction.tolist(),common_correction_floor_deg=bound.tolist(),
        worst_common_floor_deg=float(bound[j]),worst_common_floor_mhz=int(f[j]))


def archived(card):
    details=card['details']
    read=lambda name:json.loads(path_for(name).read_bytes())
    book=read(details['codebook'])
    runs={r['arm']:r for r in details['native_runs']}
    codes=[0,127]
    levels=np.argsort([row['target_power'] for row in book['rows']]).tolist()
    traces={}; sources=[]; reference=None
    for arm,r in runs.items():
        state=book['states'][arm]
        code=state['code'];level=state['power_row']
        if code not in codes:continue
        if (code,level) in traces:raise ValueError('Duplicate code and power entry')
        cfg=read(r['configuration']); native=path_for(r['project'])
        sess=read(r['log']);rb=read(r['readback'])
        alias=book['native_aliases'].get(arm)
        if alias and (alias['project_sha256']!=digest(native) or alias['export_sha256']!=digest(path_for(r['export']))
                      or alias['code']!=code or alias['power_row']!=level):
            raise ValueError('An aliased physical command changed')
        if (any(cfg[k]!=v for k,v in state.items() if k!='code' or not alias)
                or sess['errors'] or sess['final_sha256']!=digest(native)
                or sess['presolve_sha256']!=rb['presolve_sha256'] or not rb['pass']
                or not rb['load_overlap_in_last_column_mm2'] or rb['checked_at']>sess['solve_start']
                or set(rb['ports'])!={'P1','P2'}):
            raise ValueError('Unverified native command, contacts or model')
        text=native.read_bytes()
        if text.count(b"RenormImp='50ohm'")!=2 or b"Type='Interpolating'" not in text:
            raise ValueError('Unexpected port references or sweep type')
        require_convergence(path_for(r['convergence']),require_current=True)
        geometry=[rb[k] for k in ('contact_faces','port_contact_area_mm2','exterior_faces')]
        if reference is None:reference=geometry
        if geometry!=reference:raise ValueError('Port or contact geometry changed')
        freq,s,ports=read_snp(path_for(r['export']),2)
        if list(ports.values())!=['P1','P2']:raise ValueError('Changed port order')
        grid=np.arange(3100,3901,4)
        np.testing.assert_allclose(np.asarray(freq)*1000,grid,atol=1e-6,rtol=0)
        traces[code,level]=np.asarray(s)[(grid>=3400)&(grid<=3600),1,0]
        sources.append(dict(code=code,tier=level,**{k:r[k] for k in ('project','export','configuration','convergence','readback','log')}))
    observable=measure(np.arange(3400,3601,4),codes,levels,[[traces[c,t] for t in levels] for c in codes])
    return dict(observed=observable,evidence=sources,
        scope='Two historical five-tier endpoint codes from independent adaptive models, with 51 interpolated HFSS samples. The power levels are discrete. No shared-mesh uncertainty is available.')


def repeat(coarse,fine,forecast):
    """Compare the two-mesh double difference to zero and the fixed circuit prediction."""
    if coarse['codes']!=fine['codes'] or coarse['mhz']!=fine['mhz'] or coarse['levels']!=fine['levels']:
        raise ValueError('The two measurements must use identical commands and frequencies')
    f=np.asarray(fine['mhz']);value=np.asarray(fine['interaction_deg'])
    pred=np.asarray(forecast)
    if pred.shape!=f.shape or not np.isfinite(pred).all():raise ValueError('Wrong prediction grid')
    sensitivity=abs(circular(value-np.asarray(coarse['interaction_deg'])))
    lower=np.maximum(0,abs(value)-sensitivity);upper=np.minimum(180,abs(value)+sensitivity)
    err0=abs(value);err1=abs(circular(value-pred)); advantage=err0-err1
    arithmetic_tol=1e-12  # Degrees; numerical equality only, independent of mesh sensitivity.
    return dict(mhz=f.tolist(),fine_deg=value.tolist(),mesh_change_deg=sensitivity.tolist(),
                resolved_nonzero_mhz=f[lower>arithmetic_tol].tolist(),unresolved_mhz=f[lower<=arithmetic_tol].tolist(),
                common_floor_interval_deg=[(lower/2).tolist(),(upper/2).tolist()],
                model_minus_zero_advantage_deg=advantage.tolist(),
                circuit_resolved_better_mhz=f[advantage>2*sensitivity+arithmetic_tol].tolist(),
                zero_resolved_better_mhz=f[advantage< -2*sensitivity-arithmetic_tol].tolist())
