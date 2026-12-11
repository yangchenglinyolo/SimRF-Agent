"""Compare fixed codes at the nearest available unwrapped phase in each power tier."""
from bisect import bisect_left
from itertools import chain

import numpy as np

from .fixed_table_coverage_band import assess_frequency, reference_paths


def nearest_power_difference(phase_deg, power_ratio, target_interval_deg, max_error_deg=None):
    """Enumerate endpoints and open intervals of both nearest-code maps; ties use the smallest code."""
    ph=[np.asarray(a,dtype=float) for a in phase_deg]
    pw=[np.asarray(a,dtype=float) for a in power_ratio]
    target=np.asarray(target_interval_deg,dtype=float)
    if (len(ph)!=2 or len(pw)!=2 or target.shape!=(2,) or not np.isfinite(target).all() or target[0]>target[1]
            or any(a.ndim!=1 or not a.size or a.shape!=p.shape or not np.isfinite(a).all()
                   or not np.isfinite(p).all() or (p<0).any() for a,p in zip(ph,pw))
            or (max_error_deg is not None and (not np.isfinite(max_error_deg) or max_error_deg<0))):
        raise ValueError("Invalid two-tier phase, power, target interval or matching tolerance")
    # Binary float phases are dyadic. Use quarter-grid integers so both a switching-angle
    # midpoint and the representative between consecutive switching angles are exact.
    vals=list(chain(*ph,target))
    if max_error_deg is not None:vals.append(float(max_error_deg))
    denominator=4*max(float(v).as_integer_ratio()[1] for v in vals)
    def coordinate(v):
        n,d=float(v).as_integer_ratio()
        return n*(denominator//d)
    def degrees(v):return v/denominator
    start,stop=map(coordinate,target)
    tol=coordinate(max_error_deg) if max_error_deg is not None else None
    lookup=[]
    events={start,stop}
    for tier in ph:
        code_for={}
        for code,angle in enumerate(tier):
            code_for.setdefault(coordinate(angle),code)
        angles=sorted(code_for)
        lookup.append((angles,code_for))
        events.update((angles[0],angles[-1]))
        events.update((a+b)//2 for a,b in zip(angles,angles[1:]))
        if tol is not None:
            events.update(y for a in angles for y in (a-tol,a+tol))
    edges=sorted(x for x in events if start<=x<=stop)
    def pick(table,x):
        angles,code_for=table
        if x<angles[0] or x>angles[-1]:
            return None
        idx=bisect_left(angles,x)
        candidates=angles[max(0,idx-1):min(len(angles),idx+1)]
        pos=min(candidates,key=lambda a:(abs(x-a),code_for[a]))
        return code_for[pos] if tol is None or abs(pos-x)<=tol else None
    def intervals():
        for j,l in enumerate(edges):
            yield l,l,l
            if j+1<len(edges):
                r=edges[j+1]
                yield l,r,(l+r)//2
    eligible=negative=0
    pairs=set()
    missed=[]
    worst_key=worst=None
    for l,r,x in intervals():
        c,d=(pick(t,x) for t in lookup)
        if c is None or d is None:
            missed_tiers=tuple(n for n,k in enumerate((c,d)) if k is None)
            point=l==r
            if (missed and missed[-1][1]==l and missed[-1][4]==missed_tiers
                    and (point or missed[-1][3])):
                missed[-1][1]=r
                missed[-1][3]=point
            else:
                missed.append([l,r,point,point,missed_tiers])
            continue
        pairs.add((c,d))
        gap=float(pw[1][d]-pw[0][c])
        eligible+=r-l
        if gap<0:negative+=r-l
        order=(gap,l==r,x,c,d)
        if worst_key is None or order<worst_key:
            worst_key=order
            worst=dict(difference=gap,target_deg=degrees(x),interval_deg=[degrees(l),degrees(r)],
                       interval_type="single_target" if l==r else "open_cell",low_code=c,high_code=d,
                       actual_phase_deg=[float(ph[0][c]),float(ph[1][d])],
                       error_to_target_deg=[degrees(abs(coordinate(ph[0][c])-x)),degrees(abs(coordinate(ph[1][d])-x))],
                       power_ratio=[float(pw[0][c]),float(pw[1][d])])
    return dict(status="no_eligible_target" if not pairs else "partially_covered" if missed else "covered",
                target_interval_deg=list(map(float,target)),max_error_deg=max_error_deg,worst=worst,
                distinct_code_pairs=len(pairs),eligible_width_deg=degrees(eligible),
                negative_width_deg=degrees(negative),unreachable_width_deg=degrees(stop-start-eligible),
                unreachable_ranges=[dict(interval_deg=[degrees(l),degrees(r)],closed=[lc,rc],tiers=list(ts))
                                    for l,r,lc,rc,ts in missed])


def assess_bank(waves,frequency_mhz,options=None):
    """Retain each registered code, using code zero at 3.5 GHz to lift both phase tracks."""
    z=np.asarray(waves,dtype=complex)
    freqs=list(frequency_mhz)
    if (z.shape!=(2,128,len(freqs)) or not np.isfinite(z).all() or 3500 not in freqs
            or freqs!=sorted(set(freqs))):
        raise ValueError("Expected finite fixed two-tier signals on an ordered registered frequency axis")
    opts=options or {}
    if set(opts)-{"target_interval_deg","max_error_deg"}:
        raise ValueError("Unknown same-phase comparison option")
    data={("C",t,c,f):z[t,c,i] for t in range(2) for c in range(128) for i,f in enumerate(freqs)}
    refs=reference_paths(data,freqs,"native_ads_fixed_code_zero")
    power=abs(z)**2
    rows=[]
    for i,f in enumerate(freqs):
        books=[dict(enumerate(z[t,:,i])) for t in range(2)]
        tiers,common=assess_frequency(books,refs["C",f])
        if (common["exact"] and common["interval_deg"] is None
                and all(t["anchored_interval_deg"] is not None for t in tiers)
                and common["frequency_reference"]["low_status"]=="connected"
                and common["frequency_reference"]["relative_status"]=="connected"):
            rows.append(dict(mhz=int(f),status="tier_phase_ranges_disjoint",
                             tier_ranges_deg=[t["anchored_interval_deg"] for t in tiers],
                             target_interval_deg=opts.get("target_interval_deg"),worst=None))
            continue
        if not common["exact"] or common["interval_deg"] is None:
            rows.append(dict(mhz=int(f),status="common_reference_unavailable",reason=common["status"],worst=None))
            continue
        phase=np.rad2deg(np.unwrap(np.deg2rad(np.angle(z[:,:,i],deg=True)),axis=1))
        phase+=np.array([common["low_lift_deg"],common["high_lift_deg"]])[:,None]
        interval=opts.get("target_interval_deg",common["interval_deg"])
        row=nearest_power_difference(phase,power[:,:,i],interval,opts.get("max_error_deg"))
        row.update(mhz=int(f),available_common_interval_deg=common["interval_deg"])
        # The historical 401-point result remains a separate comparator, on the same eligible targets.
        grid=np.linspace(*interval,401)
        error=abs(phase[:,:,None]-grid[None,None,:]);codes=error.argmin(axis=1)
        within=(grid>=phase.min(axis=1).max())&(grid<=phase.max(axis=1).min())
        if opts.get("max_error_deg") is not None:
            within&=(error.min(axis=1).max(axis=0)<=opts["max_error_deg"])
        gaps=power[1,codes[1],i]-power[0,codes[0],i]
        row["sampled_401_minimum"]=float(gaps[within].min()) if np.any(within) else None
        rows.append(row)
    usable=[r for r in rows if r["worst"] is not None]
    smallest=min(usable,key=lambda row:row["worst"]["difference"]) if usable else None
    sampled=[r["sampled_401_minimum"] for r in usable if r["sampled_401_minimum"] is not None]
    missed=sum(r["sampled_401_minimum"] is None or r["sampled_401_minimum"]>r["worst"]["difference"]+1e-12 for r in usable)
    omissions=[r for r in usable if r["sampled_401_minimum"] is not None]
    largest=max(omissions,key=lambda r:r["sampled_401_minimum"]-r["worst"]["difference"],default=None)
    return dict(method="Exact two-tier nearest-code breakpoints including endpoints and isolated ties; lowest original code at a tie",
                reference="Shared code-zero reference continued from 3500 MHz; 360-degree turns remain distinct. Voltage commands unchanged.",
                domain="Targets outside either observed unwrapped range are excluded. With max_error_deg, both actual codes must also satisfy its inclusive bound.",
                quantity="High minus low matched Pout/Pin from the nearest actual codes at the same requested phase",
                frequencies=len(rows),eligible_frequencies=len(usable),rows_401_missing_worst=missed,
                global_exact_minimum=smallest["worst"]["difference"] if smallest else None,
                global_sampled_401_minimum=min(sampled,default=None),
                largest_401_overestimate=(dict(mhz=largest["mhz"],sampled_401=largest["sampled_401_minimum"],
                                               exact=largest["worst"]) if largest else None),
                worst=dict(mhz=smallest["mhz"],**smallest["worst"]) if smallest else None,by_frequency=rows)


def replay_registered(table,options):
    """Run only after the source-bound fixed-table replay verifies the two original datasets."""
    from hub.rag.corpus import NOTICE,path_for
    bank=table.get("interleaved_sweep",{}).get("native_bank",table["bank"])
    with np.load(path_for(bank),allow_pickle=False) as data:
        measured=assess_bank(data["matrices"][...,1,0],np.rint(data["frequency_ghz"]*1000).astype(int).tolist(),options)
    measured.update(notice=NOTICE,native_bank=bank,native_readback=table["native"],
                    project=table["model"],board_s6p=table["board_s6p"])
    return measured
