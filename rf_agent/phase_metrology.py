"""Separate measurable code-to-code phase from nominal values on independent adaptive meshes."""
import numpy as np
from .tandem_branch_resolution import replay


def signed_step(first, second):
    a,b=map(np.asarray,(first,second))
    if a.shape!=b.shape or not a.size or not np.isfinite([a,b]).all() or np.min(np.abs([a,b]))<1e-10:
        raise ValueError('Transmission phase is undefined')
    return np.angle(b*a.conj(),deg=True)


def compare_paired_steps(f_mhz, coarse, fine, direct_coarse, direct_fine):
    """Empirical sensitivity to mesh and sweep evaluation, independently of a global delta-S tolerance."""
    f=np.asarray(f_mhz);c,h=map(np.asarray,(coarse,fine))
    anchors=[0,25,50]
    if not np.array_equal(f,np.arange(3400,3601,4)) or c.shape!=h.shape or h.shape!=(2,51):
        raise ValueError('Expected two fixed commands over the registered 51 frequencies')
    cs,hs=signed_step(*c),signed_step(*h)
    ds,dh=(signed_step(*v) for v in (direct_coarse,direct_fine))
    if ds.shape!=(3,) or dh.shape!=(3,):raise ValueError('Three discrete anchor frequencies required')
    if np.max(abs(np.r_[cs,hs,ds,dh]))>=90:raise ValueError('Phase lift is ambiguous for an adjacent step')
    discrepancy=max(np.max(abs(cs[anchors]-ds)),np.max(abs(hs[anchors]-dh)))
    # This envelope is a repeatability screen, not a guaranteed bound on the continuum solution.
    sensitivity=abs(hs-cs)+discrepancy
    good=(hs-sensitivity>0)&(hs+sensitivity<=7)&(cs>0)&(cs<=7)
    return dict(mhz=f.tolist(),coarse_deg=cs.tolist(),fine_deg=hs.tolist(),mesh_change_deg=(hs-cs).tolist(),
                maximum_direct_sweep_gap_deg=float(discrepancy),empirical_margin_deg=sensitivity.tolist(),
                positive_below_7_mhz=f[good].tolist(),direct_coarse_deg=ds.tolist(),direct_fine_deg=dh.tolist(),
                lower_margin_deg=float(np.min(hs-sensitivity)),upper_step_deg=float(np.max(hs+sensitivity)),
                scope='One adjacent pair. No inference about the other 126 adjacent steps or exact continuous-band error.')


def propose(card):
    prev=replay(card);obs=prev['observed'];direct=obs['direct'];pred=prev['prediction']['ads']
    indices=[0,25,50]
    nominal=np.asarray(direct['total_step_deg'])
    predicted=np.asarray(pred['total_step_deg'])[indices]
    return dict(case_id=card['id'],observed=dict(decision_mhz=3400,checked_mhz=[3400],unresolved_A0_mhz=[3400,3500,3600],
          unchecked_A1_mhz=[3500,3600],sampled_pairs=1,independent_mesh_tail=obs['signed_mesh_steps']),
          prediction=dict(notice='电路级预测，未经 HFSS 验证',diagnostic_only=True,
                          predicted_total_step_deg=predicted.tolist(),model_minus_nominal_total_deg=(predicted-nominal).tolist()),
          evidence=prev['evidence'],proposal=dict(action='measure_common_mesh_phase',first_states=['load08b','load09b'],
             conditioned_state='splitA0',reference_state='load08b',adaptive_delta=.001,maximum_step_deg=7,source_frequency_ghz=3.4,
             first_observable='Signed S21 phase of original code 9 relative to 8, on two common meshes with discrete controls.',
             decisions=['Only after the original adjacent step survives mesh and sweep sensitivity, test the intermediate state.',
                        'Retain unresolved results and review phase allocation before assigning branch causation.'],
             design_gate='Model-directed optimization requires a comparable differential model error and paired-mesh sensitivity below the proposed effect. A metrology solve collects the missing resolution evidence.'))
