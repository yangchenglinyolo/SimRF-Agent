"""Select one phase-bias setting over a fixed band and compare its predicted gain with held-out errors."""
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import LIMITS, NOTICE, network
from .dual_hybrid_devices import _loaded
from .dual_hybrid_bias import verified_fixture
from .mxd_loads import fixture_response


def select_band(bias, predicted, measured, index, center, target, phase_deg):
    bias, predicted, measured = np.asarray(bias),np.asarray(predicted),np.asarray(measured)
    if (bias.ndim!=1 or measured.ndim!=1 or len(bias)<2 or np.any(np.diff(bias)<=0)
            or predicted.shape!=(len(bias),len(measured)) or not 0<=index<len(bias)
            or not 0<=center<len(measured) or not np.isfinite(target) or not 0<=target<=1
            or not all(np.isfinite(v).all() for v in (bias,predicted,measured))):
        raise ValueError("Invalid fixed-bias band or reference")
    z = predicted + (measured-predicted[index])
    power = abs(z)**2
    err = abs(power-target)
    reference_error = abs(abs(measured)**2-target)
    worst = err.max(axis=1)
    allowed = (power.max(axis=1)<=1) & (err[:,center]<reference_error[center]-1e-12) & (worst<reference_error.max()-1e-12)
    if phase_deg is not None:
        phase_error = np.angle(z[:,center]*np.exp(-1j*np.deg2rad(phase_deg)),deg=True)
        allowed &= (abs(phase_error)<=LIMITS["phase_error_deg"]) & (abs(z[:,center])>1e-12)
    valid = np.flatnonzero(allowed)
    if not len(valid):
        return None
    i=min(valid,key=lambda k:(worst[k],err[k,center],abs(bias[k]-bias[index])))
    return dict(index=int(i),old_bias_v=float(bias[index]),new_bias_v=float(bias[i]),target_power=target,
                predicted_power=float(power[i,center]),predicted_phase_deg=float(np.angle(z[i,center],deg=True)),
                baseline_abs_error=float(reference_error[center]),baseline_band_error=float(reference_error.max()),
                predicted_band_error=float(worst[i]),eligible_controls=int(len(valid)))


def verified_band(case, control_cases):
    grid,f,s,evidence=verified_fixture(case)
    if case["file_sha256"].get(grid["bank"])!=grid["grid_sha256"]:
        raise ValueError("Frequency-dependent device grid is missing from the source lock")
    with np.load(path_for(grid["bank"]),allow_pickle=False) as bank:
        ga,gb=bank["gamma_a"],bank["gamma_b"]
        ca,cb=bank["control_a"],bank["control_b"]
        bias=bank["bias_v"]
        if (not np.allclose(bank["frequency_ghz"],f,atol=1e-9,rtol=0) or list(bias)!=grid["bias"]
                or ga.shape!=(len(bias),len(f)) or gb.shape!=(len(f),)
                or ca.shape!=cb.shape or ca.shape!=(len(grid["controls"]),len(f))
                or any(not np.isfinite(x).all() or np.any(abs(x)>=1) for x in (ga,gb,ca,cb))):
            raise ValueError("Invalid phase-bias grid, control count or fixed absorber data")
    raw=fixture_response(s[None],f[None],ga,np.broadcast_to(gb,ga.shape))[...,1,0]
    ctrl_ref=fixture_response(s[None],f[None],ca,cb)[...,1,0]
    runs={r["arm"]:(c,r) for c in control_cases for r in c["details"]["native_runs"]}
    controls=[];anchor=None
    for j,item in enumerate(grid["controls"]):
        case_src,run=runs[item["arm"]]
        row=_loaded(case_src,run)
        if (row["control"]!=item["bias_v"] or row["part"]!=grid["part"] or row["fixed"]!=grid["fixed"]
                or row["geometry"]!=grid["geometry"] or row["sources"]!=sorted(grid["component_source_sha256"])):
            raise ValueError("Direct control differs from declared geometry or component model")
        z=network(path_for(run["export"]),2)[1][:,1,0]
        controls.append((row,z,ctrl_ref[j]))
        if row["arm"]==grid["anchor"]:
            i,=np.flatnonzero(bias==row["control"][0])
            if row["control"][1]!=grid["fixed_b_v"] or not np.array_equal(ga[i],ca[j]) or not np.array_equal(gb,cb[j]):
                raise ValueError("Direct anchor and frequency-dependent grid disagree")
            anchor=(row,z,i)
    if anchor is None or len({tuple(x[0]["control"]) for x in controls})<2:
        raise ValueError("A direct anchor and independent holdouts are required")
    return grid, f, bias, raw, controls, anchor, evidence


def from_case(case, control_cases, attenuation_db, phase_deg):
    grid, f, bias, raw, controls, anchor, evidence = verified_band(case, control_cases)
    row,z,i=anchor; center=int(np.argmin(abs(f-3.5)));target=10**(-attenuation_db/10)
    proposal=select_band(bias,raw,z,i,center,target,phase_deg)
    held=[]
    for other,actual,ref in controls:
        if other["arm"]==row["arm"]:continue
        errors=abs(abs(ref+(z-raw[i]))**2-abs(actual)**2)
        held.append(dict(arm=other["arm"],center_power_residual=float(errors[center]),band_max_power_residual=float(errors.max())))
    if proposal:
        empirical=max(h["band_max_power_residual"] for h in held)
        proposal.update(status="candidate",notice=NOTICE,parameter="state_a",fixed_b_v=grid["fixed_b_v"],
                        anchor=row["arm"],maximum_holdout_band_residual=empirical,
                        predicted_gain_exceeds_holdout_residual=proposal["baseline_band_error"]-proposal["predicted_band_error"]>empirical)
        if phase_deg is not None:proposal.update(phase_reference_deg=phase_deg,phase_limit_deg=LIMITS["phase_error_deg"])
    return dict(case_id=case["id"],observed=dict(anchor=row,control_count=len(controls)),proposal=proposal,
                calibration=dict(notice=NOTICE,held_out=held,frequency_ghz=[float(f[0]),float(f[-1])]),
                evidence=[evidence]+[x[0]["evidence"] for x in controls])
