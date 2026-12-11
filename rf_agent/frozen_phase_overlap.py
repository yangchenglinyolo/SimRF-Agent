"""Bound phase coverage shared by two physical power tiers using sparse native phase anchors."""
from itertools import product

import numpy as np

from .command_power_bracket import assess
from .dual_hybrid_three_levels import shared_phase_span
from .ordered_phase_gaps import phase_travel


def _travel(book, frequency_index, limit, goal):
    codes = sorted(book)
    gaps = []
    undefined = []
    for i,j in zip(codes,codes[1:]):
        first,last = book[i][frequency_index],book[j][frequency_index]
        if min(abs(first),abs(last)) < 1e-12:
            undefined.append([i,j])
        else:
            gaps.append((i,j,float(np.angle(last*first.conjugate(),deg=True))))
    return phase_travel(gaps,limit,goal,undefined=undefined)


def measure(low, high, mhz, limit, goal, preferred):
    """Keep the P1/P2 phase reference common while allowing only whole-turn alignment."""
    bracket = assess(low,high,mhz,preferred)
    rows = []
    for j,f in enumerate(mhz):
        tiers = [_travel(book,j,limit,goal) for book in (low,high)]
        row = dict(mhz=f, tiers=tiers, alternatives=[], minimum_overlap_deg=None, maximum_overlap_deg=None)
        if any(t["incompatible_gaps"] for t in tiers):
            verdict = "incompatible_measured_gap"
        elif any(not {0,127}.issubset(book) for book in (low,high)):
            verdict = "missing_endpoint"
        elif any(t["undefined_pairs"] for t in tiers):
            verdict = "undefined_phase"
        else:
            starts = [float(np.angle(book[0][j],deg=True)) for book in (low,high)]
            spans = [[s for s,end in t["total_span_intervals_deg"] if s==end] for t in tiers]
            for a,b in product(*spans):
                common = float(shared_phase_span([(starts[0],starts[0]+a),(starts[1],starts[1]+b)]))
                row["alternatives"].append(dict(low_span_deg=a,high_span_deg=b,shared_deg=common))
            values = [v["shared_deg"] for v in row["alternatives"]]
            row.update(minimum_overlap_deg=min(values),maximum_overlap_deg=max(values))
            if max(values)<goal-1e-9:
                verdict = "shared_goal_incompatible"
            elif min(values)<goal-1e-9:
                verdict = "depends_on_unmeasured_turns"
            elif len(low)==len(high)==128:
                verdict = "measured_rows_reach_shared_goal"
            else:
                verdict = "compatible_if_missing_steps_obey_limit"
        row["phase_status"] = verdict
        p = bracket["frequencies"][j]
        row["fixed_code_switches"] = []
        for code in sorted(low.keys() & high.keys()):
            a,b = low[code][j],high[code][j]
            row["fixed_code_switches"].append(dict(code=code, low_power=float(abs(a)**2),
                high_power=float(abs(b)**2), switch_deg=float(np.angle(b*a.conjugate(),deg=True))
                if min(abs(a),abs(b))>=1e-12 else None))
        row["power_status"] = ("observed_endpoint_miss" if p["lower_target_missed_codes"] or p["upper_target_missed_codes"]
                               else "measured_rows_reach_power_targets" if bracket["full_128_pairs"]
                               else "incomplete")
        rows.append(row)
    return dict(rows=rows, power_bracket=bracket, phase_step_deg=limit, phase_goal_deg=goal,
                scope="Shared range on each sampled frequency allowing integer turns only. Absolute phases use original port references. Separate same-code phase switches and powers describe discrete levels. Sparse compatibility does not validate missing local steps.")


def repeat_overlap(coarse,fine,goal):
    """Estimate resolution sensitivity only for the same uniquely lifted path on both meshes."""
    if coarse["mhz"]!=fine["mhz"]:
        raise ValueError("Expected matching direct frequencies")
    if len(coarse["alternatives"])!=1 or len(fine["alternatives"])!=1:
        return dict(mhz=fine["mhz"],status="no_unique_shared_path")
    for first,second in zip(coarse["tiers"],fine["tiers"],strict=True):
        if [g["codes"] for g in first["gaps"]]!=[g["codes"] for g in second["gaps"]]:
            return dict(mhz=fine["mhz"],status="different_measured_codes")
        for a,b in zip(first["gaps"],second["gaps"],strict=True):
            if len(a["possible_deg"])!=1 or len(b["possible_deg"])!=1 or abs(a["possible_deg"][0]-b["possible_deg"][0])>=180:
                return dict(mhz=fine["mhz"],status="different_or_ambiguous_lifts")
    a,b=[r["alternatives"][0]["shared_deg"] for r in (coarse,fine)]
    delta=abs(a-b)
    lo,hi=max(0.,b-delta),b+delta
    verdict="above_or_at_goal" if lo>=goal else "below_goal" if hi<goal else "unresolved"
    return dict(mhz=fine["mhz"],coarse_deg=a,fine_deg=b,empirical_deg=[lo,hi],status=verdict)


def archived(card, limit, goal, preferred, endpoints=None):
    from hub.rag.corpus import path_for
    from tools.hfss.hfss_evidence import read_snp
    from .dual_hybrid_point_audit import direct_matrix
    from .dual_hybrid_steps import review

    base = review(card,limit,endpoints)
    banks = {}
    for state in base["evidence"]:
        path = path_for(state["export"])
        freq,_,_ = read_snp(path,2)
        grid = np.rint(np.asarray(freq)*1000).astype(int).tolist()
        waves = direct_matrix(path,grid)[[grid.index(f) for f in base["mhz"]],1,0]
        banks.setdefault(state["variant"],{}).setdefault(state["level"],{})[state["code"]] = waves
    results = {}
    for variant, tiers in banks.items():
        names = ("middle","high") if "middle" in tiers else ("lower","upper")
        if set(names)!=set(tiers):
            raise ValueError("Two declared power tiers on one board are required for shared phase coverage")
        results[variant] = measure(*(tiers[n] for n in names),base["mhz"],limit,goal,preferred)
    return dict(case_id=card["id"],rows=[dict(variant=k,**v) for k,v in results.items()],evidence=base["evidence"])


def original(card, limit, goal, preferred):
    from hub.rag.corpus import path_for
    from .paired_phase_evidence import replay, transmission

    verified = replay(card)
    details = card["details"]
    spec = details["paired_phase_mesh"]
    runs = {r["arm"]:r for r in details["native_runs"]}
    variants = {}
    for index,pair in enumerate(spec["endpoints"]):
        states = [runs[arm] for arm in pair]
        data = {c:dict(zip((3400,3500,3600),transmission(path_for(r["direct"]),3),strict=True))
                for c,r in zip((8,9),states,strict=True)}
        if "interior" in spec:
            extra = ((r["direct"] for r in spec["interior"]["coarse_runs"]) if index==0
                     else (r["interior"] for r in states))
            for c,path in zip((8,9),extra,strict=True):
                for f,value in zip(range(3400,3601,40),transmission(path_for(path),6),strict=True):
                    if f not in data[c]:
                        data[c][f] = value
        mhz=sorted(data[8])
        waves={c:np.asarray([v[f] for f in mhz]) for c,v in data.items()}
        variants[("coarse","fine")[index]]=measure(waves,{},mhz,limit,goal,preferred)
    return dict(case_id=card["id"],rows=[dict(mesh=k,**v) for k,v in variants.items()],evidence=verified["evidence"])


def holdout(card, limit, goal, preferred):
    from hub.rag.corpus import path_for
    from .phase_transfer import replay_holdout, DIRECT_MHZ
    from .paired_phase_evidence import transmission

    verified = replay_holdout(card)
    spec = card["details"]["heldout_phase_transfer"]
    runs = {r["arm"]:r for r in card["details"]["native_runs"]}
    results = {}
    for mesh,arms in zip(("coarse","fine"),spec["endpoints"],strict=True):
        bank = {c:transmission(path_for(runs[a]["direct"]),len(DIRECT_MHZ)) for c,a in zip(spec["codes"],arms,strict=True)}
        low,high = (bank,{}) if spec["tier"]==0 else ({},bank)
        results[mesh]=measure(low,high,DIRECT_MHZ.tolist(),limit,goal,preferred)
    return dict(case_id=card["id"],rows=[dict(mesh=k,**v) for k,v in results.items()],evidence=verified["evidence"])
