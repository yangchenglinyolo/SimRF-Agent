"""Measure phase travel on consecutive fixed commands without imposing a step-size gate."""
from itertools import groupby

import numpy as np


def coverage_from_codes(samples, goal=380.0, reference_step=8.0):
    if not np.isfinite([goal,reference_step]).all() or goal<=0 or reference_step<=0:
        raise ValueError("Phase targets must be positive")
    if any(type(k) is not int or not 0 <= k < 128 or not np.isfinite(v) for k,v in samples.items()):
        raise ValueError("Expected finite complex transmissions at fixed codes 0 through 127")
    valid=sorted(k for k,v in samples.items() if abs(v)>1e-12)
    segments=[]
    for _, adjacent in groupby(enumerate(valid), key=lambda item:item[1]-item[0]):
        codes=[code for _,code in adjacent]
        angles=np.angle([samples[code] for code in codes],deg=True)
        differences=(np.diff(angles)+180)%360-180
        # At a half-turn the two lifts are equally close. Keep both sides as separate observations.
        splits=np.flatnonzero(np.isclose(abs(differences),180,atol=1e-9,rtol=0))+1
        for block in np.split(np.arange(len(codes)),splits):
            phase=np.rad2deg(np.unwrap(np.deg2rad(angles[block])))
            steps=np.diff(phase)
            segments.append(dict(codes=[codes[int(block[0])],codes[int(block[-1])]],
                min_deg=float(min(phase)),max_deg=float(max(phase)),span_deg=float(np.ptp(phase)),
                net_deg=float(phase[-1]-phase[0]),max_abs_step_deg=float(max(abs(steps))) if len(steps) else None,
                negative_steps=int(sum(steps<0)),above_reference=int(sum(abs(steps)>reference_step))))
    full=any(r["codes"]==[0,127] for r in segments)
    measured=max((v["span_deg"] for v in segments),default=None)
    verdict=("supported_by_consecutive_codes" if measured is not None and measured>=goal-1e-9 else
             "below_target" if full else "insufficient_coverage_evidence")
    return dict(codes=sorted(samples),valid_codes=valid,segments=segments,full_table=full,
                measured_span_lower_bound_deg=measured,span_status=verdict,
                goal_deg=goal,step_reference_deg=reference_step)


def replay_case(card, goal, reference=8.):
    from hub.rag.corpus import path_for
    from .paired_phase_evidence import replay,transmission
    from .phase_transfer import DIRECT_MHZ,replay_holdout
    details=card["details"]
    if "heldout_phase_transfer" in details:
        verified=replay_holdout(card)
        spec=details["heldout_phase_transfer"]
        codes=spec["codes"]
        freqs=DIRECT_MHZ.tolist()
        tier=spec["tier"]
    else:
        verified=replay(card)
        spec=details["paired_phase_mesh"]
        codes=[8,9]
        freqs=[3400,3500,3600]
        tier=0
    runs={r["arm"]:r for r in details["native_runs"]}
    rows=[]
    for mesh,group in zip(("coarse","fine"),spec["endpoints"]):
        signals=[transmission(path_for(runs[a]["direct"]),len(freqs)) for a in group]
        for i,mhz in enumerate(freqs):
            samples={code:s[i] for code,s in zip(codes,signals,strict=True)}
            rows.append(dict(mesh=mesh,tier=tier,mhz=mhz,**coverage_from_codes(samples,goal,reference)))
    return dict(case_id=card["id"],rows=rows,evidence=verified["evidence"],
                scope="Matched P2; direct native samples only. Coverage uses consecutive commands on each mesh. "
                      "The step reference is descriptive. Missing codes do not supply phase travel.")

