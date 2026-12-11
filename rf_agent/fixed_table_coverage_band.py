"""Summarize a frozen phase table on common P1/P2 reference planes."""
import numpy as np

from .fixed_table_phase_span import coverage_from_codes

DIRECT_MHZ = tuple(range(3400, 3601, 20))
SWEEP_MHZ = tuple(range(3400, 3601, 4))
GOAL = 380.0
FREEZE_MHZ = 3500


def principal(angle):
    return (angle + 180.) % 360. - 180.


def reference_paths(data, grid, source):
    """Lift the code-zero relative and low absolute phases from f0 separately on each source and mesh."""
    grid = list(grid)
    center = grid.index(FREEZE_MHZ)
    references = {}
    for mesh in ("C","F"):
        measured = {}
        for f in grid:
            low = data.get((mesh,0,0,f),0j)
            high = data.get((mesh,1,0,f),0j)
            measured[f] = (float(np.angle(low,deg=True)) if abs(low)>1e-12 else None,
                           float(np.angle(high*np.conj(low),deg=True)) if min(abs(low),abs(high))>1e-12 else None)
        # An absolute low-port reference can continue through a missing high-tier measurement.
        for component, name in enumerate(("low","relative")):
            start = measured[FREEZE_MHZ][component]
            reason = ("missing_center_reference" if start is None else
                      "ambiguous_reference_half_turn" if component==1 and abs(abs(start)-180.)<1e-9 else None)
            initial = None if reason else start
            for step in (-1,1):
                last = initial
                blocked = reason
                for i in range(center,-1 if step<0 else len(grid),step):
                    f = grid[i]
                    value = measured[f][component]
                    point = references.setdefault((mesh,f),dict(source=source,freeze_mhz=FREEZE_MHZ))
                    if i != center:
                        if value is None:
                            last = None
                            blocked = blocked or "disconnected_reference_frequency"
                        elif last is not None:
                            jump = principal(value-last)
                            if abs(abs(jump)-180.)<1e-9:
                                last = None
                                blocked = "ambiguous_frequency_half_turn"
                            else:
                                last += jump
                    point[name+"_deg"] = last
                    point[name+"_status"] = ("missing_reference_code" if value is None else blocked or "connected")
    return references


def assess_frequency(books, reference=None):
    tiers = [coverage_from_codes(book) for book in books]
    starts = [book.get(0, 0j) for book in books]
    anchors = [next((s for s in tier["segments"] if s["codes"][0] == 0), None)
               for tier in tiers]
    raw_starts = np.angle(starts, deg=True)
    for i, tier in enumerate(tiers):
        segment = anchors[i]
        tier["anchored_interval_deg"] = [segment["min_deg"], segment["max_deg"]] if segment else None
    common = dict(active_reference_code=0, exact=False, status="missing_reference_code",
                  interval_deg=None, span_deg=None, high_lift_deg=None, code_zero_offset_deg=None)
    finite_tiers=[(t["measured_span_lower_bound_deg"],i) for i,t in enumerate(tiers) if t["full_table"]]
    cap,limiting=min(finite_tiers,default=(None,None))
    common.update(measured_upper_bound_deg=cap,upper_bound_tier=limiting,
                  upper_bound_status="below_target_by_complete_tier" if cap is not None and cap<GOAL-1e-9 else "open")
    if not all(anchors):
        return tiers, common
    relative = float(np.angle(starts[1] * np.conj(starts[0]), deg=True))
    common["code_zero_offset_deg"] = relative
    if reference is None:
        reference = dict(source="single_frequency",low_deg=float(raw_starts[0]),relative_deg=relative,
                         low_status="connected",relative_status="ambiguous_reference_half_turn"
                         if abs(abs(relative)-180)<=1e-9 else "connected")
    common["frequency_reference"] = reference
    if reference["relative_status"]!="connected":
        common["status"] = reference["relative_status"]
        return tiers, common
    delta_to_branch = principal(relative-reference["relative_deg"])
    if abs(abs(delta_to_branch)-180)<=1e-9:
        common["status"] = "ambiguous_reference_half_turn"
        return tiers, common
    relative = reference["relative_deg"] + delta_to_branch
    common["lifted_code_zero_offset_deg"] = relative
    low_lift = (360*int(round((reference["low_deg"]-raw_starts[0])/360)) if reference["low_deg"] is not None else 0)
    high_lift = 360 * int(round((raw_starts[0] + low_lift + relative - raw_starts[1]) / 360))
    high = [v + high_lift for v in tiers[1]["anchored_interval_deg"]]
    low = [v + low_lift for v in tiers[0]["anchored_interval_deg"]]
    tiers[0]["anchored_interval_deg"] = low
    tiers[1]["anchored_interval_deg"] = high
    lo, hi = max(low[0], high[0]), min(low[1], high[1])
    span = max(0., hi-lo)
    exact = all(t["full_table"] for t in tiers)
    common.update(high_lift_deg=high_lift, low_lift_deg=low_lift if reference["low_deg"] is not None else None,
                  interval_deg=[lo, hi] if hi >= lo and reference["low_deg"] is not None else None,
                  span_deg=span, exact=exact, status=("supported_by_consecutive_codes" if span >= GOAL-1e-9
                                                      else "below_target" if exact else "insufficient_coverage_evidence"))
    return tiers, common


def frequency_rows(data, grid, direct=None, references=None):
    """Map (mesh,tier,code,mhz) to S21, keeping direct and interpolated samples traceable."""
    grouped = {}
    for (mesh, tier, code, mhz), value in data.items():
        grouped.setdefault((mesh, mhz), [{}, {}])[tier][code] = value
    rows = []
    if references is None:
        references = reference_paths(data,grid,"direct")
    for mesh in ("C", "F"):
        for f in grid:
            books = grouped.get((mesh, f), [{}, {}])
            tiers, common = assess_frequency(books,references[mesh,f])
            common.setdefault("frequency_reference",references[mesh,f])
            counts = []
            for i, book in enumerate(books):
                n = len(book) if direct is None else sum((mesh, i, c, f) in direct for c in book)
                counts.append(dict(direct=n, interpolated=len(book)-n))
            rows.append(dict(mesh=mesh, mhz=f, tiers=tiers, common=common, evidence_counts=counts,
                             measured_common_lower_bound_deg=common["span_deg"], common_exact=common["exact"]))
    return rows


def frequency_summary(rows, field):
    if field == "common":
        pairs = [(r["mhz"], "below_target" if r["common"]["upper_bound_status"]=="below_target_by_complete_tier"
                  else r["common"]["status"], r["common"]["span_deg"]) for r in rows]
    else:
        pairs = [(r["mhz"], r["tiers"][field]["span_status"], r["tiers"][field]["measured_span_lower_bound_deg"]) for r in rows]
    observed = [(w, f) for f, _, w in pairs if w is not None]
    worst = min(observed, default=(None, None))
    return dict(supported_mhz=[f for f, s, _ in pairs if s == "supported_by_consecutive_codes"],
                below_mhz=[f for f, s, _ in pairs if s == "below_target"],
                pending_mhz=[f for f, s, _ in pairs if s not in ("supported_by_consecutive_codes", "below_target")],
                min_observed_lower_bound_deg=worst[0], min_at_mhz=worst[1])


def absolute_intersection(rows):
    """One physical absolute-phase interval common to both tiers and every sampled frequency."""
    out = dict(status="incomplete",interval_deg=None,span_deg=None,attaining_lower_mhz=None,attaining_upper_mhz=None)
    if not all(r["common_exact"] and r["common"]["frequency_reference"]["low_status"]=="connected" for r in rows):
        return out
    if any(r["common"]["interval_deg"] is None for r in rows):
        return dict(out,status="empty",span_deg=0.)
    lo,lower_f = max((r["common"]["interval_deg"][0],r["mhz"]) for r in rows)
    hi,upper_f = min((r["common"]["interval_deg"][1],r["mhz"]) for r in rows)
    return dict(status="measured" if hi>=lo else "empty",interval_deg=[lo,hi] if hi>=lo else None,
                span_deg=max(0.,hi-lo),attaining_lower_mhz=lower_f,attaining_upper_mhz=upper_f)


def evaluate(direct, interpolated):
    """Assess every target frequency independently before taking the worst across the band."""
    direct_ref = reference_paths(direct,DIRECT_MHZ,"direct")
    dense_direct_ref = reference_paths(direct,SWEEP_MHZ,"direct_51")
    native_ref = reference_paths(interpolated,SWEEP_MHZ,"native_interpolated")
    rows = frequency_rows(direct, DIRECT_MHZ, references=direct_ref)
    dense_direct_rows=frequency_rows(direct,SWEEP_MHZ,references=dense_direct_ref)
    native_rows = frequency_rows(interpolated, SWEEP_MHZ, direct={}, references=native_ref)
    # This display series prefers direct S21 at each command. Never derive a phase-reference
    # path by alternating sources between frequencies. The independent series decide the audit.
    mixed_ref = dict(native_ref)
    for key, value in direct_ref.items():
        if value["relative_status"] == "connected":
            mixed_ref[key] = value
    sweeps = frequency_rows({**interpolated, **direct}, SWEEP_MHZ, direct, mixed_ref)
    audit, band = {}, {}
    for mesh in ("C", "F"):
        dr = [r for r in rows if r["mesh"] == mesh]
        dense = [r for r in dense_direct_rows if r["mesh"]==mesh]
        pure = [r for r in native_rows if r["mesh"] == mesh]
        raw = [r for r in pure if r["mhz"] in DIRECT_MHZ]
        sr = [r for r in sweeps if r["mesh"] == mesh]
        overlaps = direct.keys() & interpolated.keys()
        match = [k for k in overlaps if k[0] == mesh and abs(direct[k]) > 1e-12 and abs(interpolated[k]) > 1e-12]
        def angle_error(key):
            return abs(float(np.angle(direct[key]*np.conj(interpolated[key]), deg=True)))
        worst = max(sorted(match), key=angle_error, default=None)
        common = [(x["mhz"], abs(x["common"]["span_deg"]-y["common"]["span_deg"])) for x,y in zip(dr,raw,strict=True)
                  if x["common_exact"] and y["common_exact"]]
        tier_errors = []
        for tier in (0, 1):
            diffs = [(a["mhz"], abs(a["tiers"][tier]["measured_span_lower_bound_deg"]
                                     -b["tiers"][tier]["measured_span_lower_bound_deg"]))
                     for a,b in zip(dr,raw,strict=True) if a["tiers"][tier]["full_table"] and b["tiers"][tier]["full_table"]]
            tier_errors.append(dict(full_table_overlap_mhz=[f for f,_ in diffs],
                                    max_complete_span_error_deg=max((e for _,e in diffs), default=None)))
        audit[mesh] = dict(raw_phase_overlap_count=len(match), max_code_phase_error_deg=angle_error(worst) if worst else None,
                           worst_code_phase=dict(tier=worst[1],code=worst[2],mhz=worst[3],error_deg=angle_error(worst)) if worst else None,
                           full_table_overlap_mhz=[f for f,_ in common],
                           max_complete_common_span_error_deg=max((e for _,e in common),default=None),
                           tiers=tier_errors)
        all_direct = all(r["common_exact"] for r in dr)
        all_sweep = all(r["common_exact"] for r in pure)
        min_d = min(r["common"]["span_deg"] for r in dr) if all_direct else None
        min_s = min(r["common"]["span_deg"] for r in pure) if all_sweep else None
        margin = audit[mesh]["max_complete_common_span_error_deg"]
        sufficient = all_direct and all_sweep and len(common) == len(DIRECT_MHZ)
        dense_complete = all(r["common_exact"] for r in dense)
        dense_min = min(r["common"]["span_deg"] for r in dense) if dense_complete else None
        if any(r["common"]["status"] == "below_target" or r["common"]["upper_bound_status"]=="below_target_by_complete_tier" for r in dr+dense):
            verdict = "below_target_on_direct_grid"
        elif dense_complete and dense_min>=GOAL-1e-9:
            verdict = "sampled_grid_supported_by_51_direct_points"
        elif not sufficient:
            verdict = "incomplete"
        elif min_s - margin >= GOAL-1e-9:
            verdict = "sampled_grid_supported_with_observed_sweep_difference"
        elif min_s + margin < GOAL-1e-9:
            verdict = "sampled_shortfall_with_observed_sweep_difference"
        else:
            verdict = "within_observed_sweep_difference"
        band[mesh] = dict(
            direct=dict(low=frequency_summary(dr,0), high=frequency_summary(dr,1), common=frequency_summary(dr,"common")),
            direct_51=dict(low=frequency_summary(dense,0),high=frequency_summary(dense,1),common=frequency_summary(dense,"common")),
            sampled=dict(low=frequency_summary(sr,0), high=frequency_summary(sr,1), common=frequency_summary(sr,"common")),
            native_interpolated=dict(low=frequency_summary(pure,0),high=frequency_summary(pure,1),common=frequency_summary(pure,"common")),
            common_absolute_across_frequency=dict(direct=absolute_intersection(dr),direct_51=absolute_intersection(dense),native_interpolated=absolute_intersection(pure)),
            band_review=dict(status=verdict,min_common_sampled_deg=min_s,min_common_direct_deg=min_d,
                             min_common_51_direct_deg=dense_min,max_complete_common_span_error_deg=margin))
    return dict(rows=rows, direct_51_rows=dense_direct_rows,sweep_rows=sweeps, native_sweep_rows=native_rows, interpolation_audit=audit, band_summary=band)

