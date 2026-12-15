"""Read the direct, two-density endpoint contrast before all supplementary direct solves finish."""
import numpy as np
from .phase_metrology import signed_step
from .paired_phase_evidence import repeated_commands


def direct_checkpoint(direct_coarse, direct_fine, coarse_band, fine_band, basis_hz, reserved_mhz):
    """The direct table is usable immediately. All other values only select prospective checks."""
    crossed=repeated_commands(direct_coarse,direct_fine)
    ds=np.array(crossed['original_independent_step_deg'])
    hs=np.array(crossed['paired_step_deg'])
    if max(np.max(abs(ds)),np.max(abs(hs)))>=90:
        raise ValueError("Ambiguous direct phase increment")
    change=abs(hs-ds)
    low,high=hs-change,hs+change
    checks=[dict(mhz=f,coarse_deg=float(c),fine_deg=float(h),mesh_change_deg=float(w),
                 empirical_lower_deg=float(l),empirical_upper_deg=float(u),
                 inside_step_limits=bool(0<c<=7 and l>0 and u<=7)) for f,c,h,w,l,u in
            zip((3400,3500,3600),ds,hs,change,low,high,strict=True)]
    freq=np.arange(3400,3601,4)
    cs,fs=signed_step(*np.asarray(coarse_band)),signed_step(*np.asarray(fine_band))
    if cs.shape!=freq.shape or fs.shape!=freq.shape or np.max(np.abs([cs,fs]))>=90:
        raise ValueError("Invalid band samples")
    # Choose a difficult point near each limit, independently of future direct measurements.
    excluded=set(basis_hz)|{int(v)*10**6 for v in reserved_mhz}
    remaining=[i for i,f in enumerate(freq) if int(f)*10**6 not in excluded]
    if len(remaining)<2:
        raise ValueError("Two independent interpolation checks are unavailable")
    scored=[]
    for label,margins in [('positive',np.minimum(cs,fs)-abs(fs-cs)),
                          ('seven_degrees',7-np.maximum(cs,fs)-abs(fs-cs))]:
        which=min(remaining,key=lambda i:(margins[i],freq[i]))
        remaining.remove(which)
        scored.append(dict(limit=label,mhz=int(freq[which]),coarse_interpolated_deg=float(cs[which]),
                           fine_interpolated_deg=float(fs[which])))
    return dict(direct=checks, same_bias_fine_minus_coarse_deg=crossed['same_bias_phase_change_deg'],
                withheld_candidates=scored,
                scope='Three direct frequencies on two verified within-density mesh pairs. Envelope is empirical. '
                      'Candidate frequencies are absent from all four interpolation bases and all scheduled direct checks.')
