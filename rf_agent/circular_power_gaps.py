"""Phase gaps between eligible finite-domain states, including the wrap at 360 degrees."""
import numpy as np

THRESHOLDS = (.30, .55, .90)


def angular_intervals(ordered_angles):
    """Interval widths for sorted angles, ending with the interval across the phase seam."""
    return np.diff(np.r_[ordered_angles,ordered_angles[0]+360.])


def circular_gap(phase_deg, power_ratio, threshold):
    """Find the longest open arc between consecutive power-eligible angles on the circle."""
    if np.iscomplexobj(phase_deg) or np.iscomplexobj(power_ratio):
        raise ValueError("Pass real-valued phase and power arrays")
    phase, power = np.asarray(phase_deg,dtype=float), np.asarray(power_ratio,dtype=float)
    if (not phase.size or phase.shape != power.shape or not np.isfinite(phase).all() or not np.isfinite(power).all()
            or np.any(power<0) or not np.isfinite(threshold) or threshold<=0):
        raise ValueError("Expected matching finite angles and nonnegative powers with a positive finite threshold")
    eligible = np.flatnonzero(power.ravel()>=threshold)
    if not eligible.size:
        return dict(status="no_eligible_state",hits=0,distinct_angles=0,max_gap_deg=360.0,arc=None)
    # Canonicalize possible round-to-360 results for tiny negative angles before deduplicating.
    angles = np.mod(np.mod(phase.ravel()[eligible],360.),360.)
    distinct, first = np.unique(angles,return_index=True)
    gaps = angular_intervals(distinct)
    index = int(np.argmax(gaps))
    next_index = (index+1)%len(distinct)
    first_state = int(eligible[first[index]])
    last_state = int(eligible[first[next_index]])
    arc=dict(start_deg=float(distinct[index]),end_deg=float(distinct[next_index]),
             wraps_zero=next_index==0, start_flat_index=first_state, end_flat_index=last_state)
    return dict(status="one_eligible_angle" if len(distinct)==1 else "measured",
                hits=int(eligible.size),distinct_angles=len(distinct),max_gap_deg=float(gaps[index]),arc=arc)


def audit(wave, volts, native_s21, frequencies):
    wave=np.asarray(wave)
    power=abs(wave)**2
    phase=np.angle(wave,deg=True)
    if wave.shape!=(len(volts),len(volts)):
        raise ValueError("Voltage axes do not match the complex transmission grid")
    output={}
    # Keep the power membership fixed under a mathematical change of phase origin.
    offsets=(0.,2.5,17.,91.,237.5)
    for threshold in THRESHOLDS:
        result=circular_gap(phase,power,threshold)
        arc=result["arc"]
        if arc is not None:
            for side in ("start","end"):
                a,b=np.unravel_index(arc[side+"_flat_index"], wave.shape)
                arc[side+"_bias_v"]=[float(volts[a]),float(volts[b])]
                arc[side+"_power_ratio"]=float(power[a,b])
        rotations=[]
        selected=phase[power>=threshold]
        for rotation in offsets:
            if rotation:
                shifted=circular_gap(phase+rotation,power,threshold)
                if result["hits"]!=shifted["hits"] or abs(result["max_gap_deg"]-shifted["max_gap_deg"])>1e-10:
                    raise ValueError("Circular gap changed under a global phase rotation")
            else:
                shifted=result
            bins=np.unique(np.mod(np.mod(selected+rotation,360.),360.)//5)
            rotations.append(dict(phase_rotation_deg=rotation,occupied_five_degree_bins=int(bins.size),
                                  max_gap_deg=shifted["max_gap_deg"]))
        output[f'{threshold:.2f}']=dict(**result,rotation_control=rotations)
    z=np.asarray(native_s21)
    if z.ndim!=3 or z.shape[:2]!=(2,128) or z.shape[2]!=len(frequencies) or not np.isfinite(z).all() or np.min(abs(z))<1e-12:
        raise ValueError("Need two complete ordered native 128-command sweeps")
    mhz=np.rint(np.asarray(frequencies)*1000).astype(int)
    center,=np.flatnonzero(mhz==3500)
    steps=np.angle(z[:,1:]*np.conj(z[:,:-1]),deg=True)
    if np.any(np.isclose(abs(steps),180,atol=1e-9,rtol=0)):
        raise ValueError("Ambiguous half-turn between adjacent fixed commands")
    ordered={}
    for tier,level in enumerate(("low","high")):
        def point(code, column):
            return dict(from_code=int(code),to_code=int(code+1),frequency_mhz=int(mhz[column]),
                        signed_step_deg=float(steps[tier,code,column]),abs_step_deg=float(abs(steps[tier,code,column])))
        code,ci=np.unravel_index(np.argmax(abs(steps[tier])),steps[tier].shape)
        ordered[level]=dict(center=point(np.argmax(abs(steps[tier,:,center])),center),band=point(code,ci))
    return dict(threshold_comparison="Pout/Pin >= threshold; both endpoints are attainable, the arc interior contains no eligible angle.",
                thresholds=output,finite_states=int(power.size),frequency_mhz=3500,ordered_native_steps=ordered,
                interpretation="The circular gap is independent of phase origin and command order. Ordered steps come from the two recorded 128-command paths. Coverage over 380 degrees requires a separate winding check.")
