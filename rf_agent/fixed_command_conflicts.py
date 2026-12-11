"""Lower bound on fixed command changes needed to remove measured step and power conflicts."""
import numpy as np


def retained_commands(book, step_limit, *, power_ceiling=None, power_floor=None):
    """Maximize retained physical codes, using one choice of sample per code for all its edges.

    Each row at a code is a sampled numerical realization at the same frequencies. Unmeasured
    commands can take arbitrary phases at each frequency. Only their code positions constrain
    the endpoint travel. This is a relaxation of recovering a physical 380-degree codebook.
    """
    if not np.isfinite(step_limit) or not 0 < step_limit <= 180:
        raise ValueError("Expected a positive finite phase-step limit at most 180 degrees")
    if power_ceiling is not None and power_floor is not None:
        raise ValueError("One physical tier at a time")
    for target in (power_ceiling,power_floor):
        if target is not None and not 0 <= target <= 1:
            raise ValueError("Invalid matched-load power ratio")
    codes = sorted(book)
    nodes, blocked = [], []
    count = None
    for code in codes:
        if type(code) is not int or not 0 <= code < 128:
            raise ValueError("Unexpected fixed code")
        values = np.atleast_2d(np.asarray(book[code],dtype=complex))
        if (values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all()
                or count is not None and values.shape[1] != count):
            raise ValueError("Inconsistent frequency samples")
        if np.any(abs(values) < 1e-12):
            raise ValueError("Undefined transfer phase requires separate resolution review")
        count = values.shape[1]
        power = abs(values)**2
        valid = np.ones(len(values), dtype=bool)
        if power_floor is not None:
            valid &= np.all(power >= power_floor-1e-12, axis=1)
        if power_ceiling is not None:
            valid &= np.all(power <= power_ceiling+1e-12, axis=1)
        if not np.any(valid):
            blocked.append(code)
        nodes.extend((code, int(k), values[k]) for k in np.flatnonzero(valid))

    predecessors = [[] for _ in nodes]
    successors = [[] for _ in nodes]
    for j,(last,_,right) in enumerate(nodes):
        for i,(first,_,left) in enumerate(nodes[:j]):
            if first == last:
                continue
            principal = np.angle(right*left.conj(),deg=True)
            travel = np.where(principal > 0, principal, principal+360.)
            if np.all(travel <= (last-first)*step_limit+1e-10):
                predecessors[j].append(i)
                successors[i].append(j)

    def longest(neighbors, order):
        length, ways, previous = [1]*len(nodes), [1]*len(nodes), [None]*len(nodes)
        for j in order:
            if neighbors[j]:
                longest_so_far = max(length[i] for i in neighbors[j])
                tied = [i for i in neighbors[j] if length[i] == longest_so_far]
                length[j] = longest_so_far+1
                ways[j] = sum(ways[i] for i in tied)
                previous[j] = tied[0]
        return length,ways,previous

    forward, fw_count, previous = longest(predecessors, range(len(nodes)))
    backward, bw_count, _ = longest(successors, reversed(range(len(nodes))))
    max_kept = max(forward, default=0)
    ends = [i for i,v in enumerate(forward) if v==max_kept]
    total = sum(fw_count[j] for j in ends) if ends else 1
    uses = dict.fromkeys(codes, 0)
    for j,(code,_,_) in enumerate(nodes):
        if forward[j]+backward[j]-1 == max_kept:
            uses[code] += fw_count[j]*bw_count[j]
    path = []
    j = ends[0] if ends else None
    while j is not None:
        path.append([nodes[j][0], nodes[j][1]])
        j = previous[j]
    return dict(measured_codes=codes, minimum_changed=len(codes)-max_kept,
        power_incompatible_codes=blocked, absent_from_all_optimal_paths=[c for c in codes if uses[c]==0],
        in_every_optimal_path=[c for c in codes if uses[c]==total], example_retained=path[::-1],
        optimal_state_paths=str(total))


def compare(book, limit, level, preferred):
    target = {"power_floor":preferred[1]} if level in ("high","upper") else {"power_ceiling":preferred[0]}
    # The historical intermediate tier had its own operating point; never assign it the low-tier goal.
    joint = None if level=="middle" else retained_commands(book, limit, **target)
    return dict(level=level, phase_only=retained_commands(book, limit), with_power_endpoint=joint)


def replay(case, step, preferred, endpoints=None):
    from hub.rag.corpus import path_for
    from tools.hfss.hfss_evidence import read_snp
    from .dual_hybrid_point_audit import direct_matrix
    from .dual_hybrid_steps import review
    from .phase_transfer import DIRECT_MHZ, replay_holdout
    from .paired_phase_evidence import replay as verify_pair, transmission

    details = case["details"]
    runs = {r["arm"]:r for r in details["native_runs"]}
    groups = {}
    evidence = []
    if "paired_phase_mesh" in details or "heldout_phase_transfer" in details:
        if "heldout_phase_transfer" in details:
            replay_holdout(case)
            spec=details["heldout_phase_transfer"]
            codes=spec["codes"]
            base_freq=list(map(int,DIRECT_MHZ))
            level=("low","high")[spec["tier"]]
        else:
            verify_pair(case)
            spec=details["paired_phase_mesh"]
            codes=[8,9]
            base_freq=[3400,3500,3600]
            level="low"
        for idx,arms in enumerate(spec["endpoints"]):
            mesh=("coarse","fine")[idx]
            signals={}
            for number,(code,arm) in enumerate(zip(codes,arms,strict=True)):
                run=runs[arm]
                values=dict(zip(base_freq, transmission(path_for(run["direct"]),len(base_freq)), strict=True))
                evidence.append(dict(level=level,code=code,mesh=mesh,project=run["project"],export=run["direct"]))
                if "interior" in spec:
                    extra=spec["interior"]["coarse_runs"][number] if idx==0 else run
                    path=extra["direct"] if idx==0 else extra["interior"]
                    for f,z in zip(range(3400,3601,40),transmission(path_for(path),6),strict=True):
                        values.setdefault(f,z)
                    evidence.append(dict(level=level,code=code,mesh=mesh,project=extra["project"],export=path))
                freq=sorted(values)
                signals[code]=np.asarray([values[f] for f in freq])
            groups[mesh,level]=freq,signals
    else:
        base=review(case,step,endpoints)
        freq=base["mhz"]
        evidence=base["evidence"]
        for r in evidence:
            path=path_for(r["export"])
            raw,_,_=read_snp(path,2)
            full=np.rint(np.array(raw)*1000).astype(int).tolist()
            _,signals=groups.setdefault((r["variant"],r["level"]),(freq,{}))
            signals[r["code"]]=direct_matrix(path,full)[[full.index(f) for f in freq],1,0]
    rows=[]
    for (variant,level),(freq,signals) in groups.items():
        for grid in dict.fromkeys([tuple(freq),tuple(f for f in (3400,3500,3600) if f in freq)]):
            if not grid:continue
            indices=[freq.index(f) for f in grid]
            selected={c:s[indices] for c,s in signals.items()}
            rows.append(dict(variant=variant,mhz=list(grid),**compare(selected,step,level,preferred)))
    return dict(case_id=case["id"],rows=rows,evidence=evidence,
        scope="A fixed set of commands may be retuned across all sampled frequencies. Hidden commands and their phases are unconstrained except for positive adjacent steps and the specified ceiling. This necessary lower bound does not establish feasible voltages, 380-degree coverage or shared range. The intermediate tier has no low-power target.")
