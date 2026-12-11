"""Compare matched-load output powers at the same frozen code and frequency."""
import numpy as np


def assess(lower, upper, mhz, preferred):
    low_target, high_target = preferred
    if not 0 < low_target < high_target <= 1:
        raise ValueError("Expected two increasing output-to-incident power ratios")
    f = list(mhz)
    if not f or sorted(set(f)) != f or not (lower or upper):
        raise ValueError("Expected measured command traces on one ordered frequency grid")
    for book in (lower, upper):
        for code, trace in book.items():
            if (code not in range(128) or np.shape(trace) != (len(f),)
                    or not np.isfinite(trace).all()):
                raise ValueError("Invalid frozen command number or transmission trace")
    paired = sorted(lower.keys() & upper.keys())
    rows = []
    # Absolute tolerance only absorbs arithmetic roundoff at an exactly met target.
    eps = 1e-12
    for i, frequency in enumerate(f):
        low = {c: float(abs(z[i])**2) for c, z in lower.items()}
        high = {c: float(abs(z[i])**2) for c, z in upper.items()}
        low_miss = sorted(c for c, p in low.items() if p > low_target + eps)
        high_miss = sorted(c for c, p in high.items() if p < high_target - eps)
        supported = [c for c in paired if c not in low_miss and c not in high_miss]
        row = dict(mhz=frequency, paired_codes_in_bracket=supported,
                   lower_target_missed_codes=low_miss, upper_target_missed_codes=high_miss,
                   same_code_order_reversed=[c for c in paired if high[c] < low[c] - eps])
        for key, powers, choose in (("strongest_lower", low, max), ("weakest_upper", high, min)):
            code = choose(sorted(powers), key=powers.get) if powers else None
            row[key] = dict(code=code, power=powers[code]) if code is not None else None
        if paired:
            c = min(paired, key=lambda code: high[code] - low[code])
            a, b = lower[c][i], upper[c][i]
            row["smallest_same_code_span"] = dict(code=c, lower=low[c], upper=high[c], span=high[c]-low[c],
                switch_deg=float(np.angle(b*a.conjugate(), deg=True)) if min(abs(a), abs(b)) >= 1e-10 else None)
        else:
            row["smallest_same_code_span"] = None
        rows.append(row)
    all_pairs = paired == list(range(128))
    full_band = f == list(range(3400, 3601, 4))
    missed = any(r["lower_target_missed_codes"] or r["upper_target_missed_codes"] for r in rows)
    status = "observed_miss" if missed else "met_on_full_sampled_grid" if all_pairs and full_band else "incomplete"
    return dict(preferred_power=[low_target,high_target], lower_codes=sorted(lower), upper_codes=sorted(upper),
                paired_codes=paired, full_128_pairs=all_pairs, full_51_frequency_grid=full_band,
                endpoint_status=status, frequencies=rows,
                scope="Native sample readings for two fixed command rows. Endpoint brackets alone do not establish intermediate powers or constant phase when switching tiers.")


def original_pair(card, step_limit, phase_goal, preferred):
    import json
    from hub.rag.corpus import path_for
    from .paired_phase_evidence import replay, transmission
    from .phase_metrology import signed_step

    checked = replay(card)
    spec = card["details"]["paired_phase_mesh"]
    if not spec.get("ads_forecast"):
        raise ValueError("Original commands require the registered frozen voltage table")
    runs = {r["arm"]:r for r in card["details"]["native_runs"]}
    pair = [runs[a] for a in spec["endpoints"][-1]]
    codes = [json.loads(path_for(r["configuration"]).read_bytes())["code"] for r in pair]
    if codes != [8,9]:
        raise ValueError("Unexpected original low-tier commands")
    sweeps = [("export", "band_sweep", list(range(3400,3601,4))), ("direct", "direct", [3400,3500,3600])]
    if "interior" in spec:
        sweeps.append(("interior", "additional_direct", list(range(3400,3601,40))))
    rows = []
    for key, label, grid in sweeps:
        low = {c: transmission(path_for(r[key]), len(grid)) for c,r in zip(codes,pair,strict=True)}
        rows.append(dict(sweep=label, phase_step_deg=signed_step(low[8],low[9]).tolist(),
                         power_bracket=assess(low, {}, grid, preferred),
                         evidence=[dict(project=r["project"], export=r[key]) for r in pair]))
    return dict(case_id=card["id"], phase_goal_deg=phase_goal, step_limit_deg=step_limit,
                mesh_resolutions=len(spec["endpoints"]), phase_and_step_accepted=False, joint_accepted=False,
                rows=rows, evidence=checked["evidence"],
                scope="Only the original low-tier 8-to-9 step is observed. The high tier, the other adjacent commands and full-table joint acceptance remain open.")
