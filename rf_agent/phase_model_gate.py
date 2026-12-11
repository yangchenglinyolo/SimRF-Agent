"""Gate phase adjustments on uncertainty in the change being proposed, in degrees."""
import numpy as np
from .tandem_intervention import propose as historical_plan


def design_gate(effect_deg, calibration_error_deg, paired_mesh_error_deg):
    effect,calibration=np.broadcast_arrays(np.asarray(effect_deg,float),np.asarray(calibration_error_deg,float))
    if not np.isfinite([effect,calibration]).all() or np.any(calibration<0):
        raise ValueError('Invalid differential model calibration')
    if paired_mesh_error_deg is None:
        return dict(ready=False,reason='missing_paired_mesh_resolution',minimum_signal_to_error=None)
    mesh=np.broadcast_to(np.asarray(paired_mesh_error_deg,float),effect.shape)
    if np.any(mesh<0) or not np.isfinite(mesh).all():raise ValueError('Invalid measured phase sensitivity')
    # A conservative engineering screen: reserve half of the proposed change as headroom.
    error=mesh+calibration
    clear=abs(effect)>2*error
    ratio=np.divide(abs(effect),error,out=np.full(effect.shape,np.inf),where=error>0)
    ratio=np.where((error==0)&(effect==0),0.,ratio)
    worst=float(np.min(ratio))
    return dict(ready=bool(clear.all()),reason='resolved_prediction' if clear.all() else 'signal_near_error',
                minimum_signal_to_error=worst if np.isfinite(worst) else None)


def propose(case):
    item=historical_plan(case);pred=item['prediction']
    native=item['observed']['band']
    from .tandem_terminal_audit import replay
    calibration=replay(case)['prediction']
    idx=[0,25,50]
    contextual=np.abs(np.asarray(calibration['signed_model_minus_native_deg'])[idx])
    gate=design_gate(pred['first_step_deg'],contextual,None)
    alternative=item['proposal']
    item['prediction']['endpoint_model_discrepancy_deg']=contextual.tolist()
    item['proposal']=dict(action='measure_common_mesh_phase',scope='resolution_measurement_only',
        reference_codes=alternative['reference_codes'],reference_projects=alternative['reference_projects'],
        reference_exports=alternative['reference_exports'],decision_mhz=alternative['decision_mhz'],
        blocked_design_action=alternative['action'],gate=gate,registered_band_points=len(native['frequency_mhz']),
        rationale='The endpoint-model discrepancies provide context, not a calibrated error for the smaller A0 perturbation. No matched-mesh resolution trace is registered for this historical case.')
    item['scope']='The ADS branch prediction is directional. Obtain a common-mesh measurement of the original adjacent phase step before ranking an intermediate command.'
    return item
