"""Track actual transmitted power when a phase command advances on the same physical board."""
import numpy as np

from .paired_phase_evidence import transmission


def contrast(before,after):
    a,b=(np.asarray(z) for z in (before,after))
    if a.ndim!=1 or a.shape!=b.shape or not a.size or not np.isfinite([a,b]).all():
        raise ValueError("Expected two equal finite complex transmission traces")
    p,q=abs(a)**2,abs(b)**2
    return dict(first=p.tolist(),second=q.tolist(),difference=(q-p).tolist())


def replay(card, baseline):
    from hub.rag.corpus import path_for

    details=card["details"]
    plan=details["paired_phase_mesh"]
    runs={r["arm"]:r for r in details["native_runs"]}
    tiers=[]
    for before,after in plan["endpoints"]:
        a,b=runs[before],runs[after]
        tiers.append({k:contrast(transmission(path_for(a[file]),n),transmission(path_for(b[file]),n))
                      for k,file,n in (("band","export",51),("direct","direct",3))})
    original=contrast(*(transmission(path_for(r["direct"]),3) for r in plan["previous_states"]))
    paired=tiers[0]["direct"]
    drift={k:(np.array(paired[k])-original[k]).tolist() for k in ("first","second","difference")}
    obs=dict(code_pair=[8,9],original_tier="low",mhz=list(range(3400,3601,4)),direct_mhz=[3400,3500,3600],
             original=original,coarse=tiers[0],unchanged_command_drift=drift)
    if len(tiers)==2:
        obs["fine"]=tiers[1]
        obs["two_mesh_difference_change"]={k:(np.array(tiers[1][k]["difference"])-tiers[0][k]["difference"]).tolist()
                                            for k in ("band","direct")}
        extra=plan["interior"]
        fine=[runs[a] for a in plan["endpoints"][1]]
        obs["other_direct"]=dict(mhz=list(range(3400,3601,40)),
                 coarse=contrast(*(transmission(path_for(r["direct"]),6) for r in extra["coarse_runs"])),
                 fine=contrast(*(transmission(path_for(r["interior"]),6) for r in fine)))
    return dict(case_id=card["id"],observed=obs,evidence=baseline["evidence"],
                scope="P1 incident power normalized to one, P2 matched to 50 ohms. Original low-tier commands 8 and 9 only. No ripple threshold was specified.",
                decision="Report these two absolute powers and their signed change alongside the adjacent phase step. Only paired high/low commands from one frozen table can test the requested tuning span.")


def port_feedback(card):
    """Replay the native pair before comparing matched-input loading at center and high edge."""
    from hub.rag.corpus import path_for
    from .b_bias_evidence import sign_interval
    from .bypass_power_balance import fractions
    from .dual_hybrid_point_audit import direct_matrix

    details = card["details"]
    if "heldout_phase_transfer" in details:
        from .phase_transfer import DIRECT_MHZ, replay_holdout
        verified = replay_holdout(card)
        plan = details["heldout_phase_transfer"]
        grid = DIRECT_MHZ.tolist()
        codes = plan["codes"]
    else:
        from .paired_phase_evidence import replay as verify_pair
        plan = details["paired_phase_mesh"]
        if len(plan["endpoints"]) != 2:
            raise ValueError("Input-loading repeatability requires two shared meshes")
        verified = verify_pair(card)
        grid = [3400, 3500, 3600]
        codes = [8, 9]
    runs = {row["arm"]: row for row in details["native_runs"]}
    frequencies = [3500, 3600]
    indexes = [grid.index(f) for f in frequencies]
    samples = np.asarray([
        [direct_matrix(path_for(runs[arm]["direct"]), grid)[indexes] for arm in endpoints]
        for endpoints in plan["endpoints"]
    ])
    power = fractions(samples)
    gamma = samples[..., 0, 0]
    rows = []
    for idx, mhz in enumerate(frequencies):
        powers = power[:, :, idx, :]
        row = dict(mhz=mhz, power_by_mesh_and_code=powers.tolist())
        changes = powers[:, 1] - powers[:, 0]
        intervals = {}
        for name, (coarse, fine) in zip(("transmitted", "reflected", "unreturned"), changes.T, strict=True):
            radius = abs(fine - coarse)
            intervals[name] = dict(coarse=float(coarse), fine=float(fine),
                                   **sign_interval(fine-radius, fine+radius))
        row["power_change"] = intervals
        g = gamma[:, :, idx]
        if np.any(abs(1-g) <= 1e-12):
            row["input_impedance_change"] = dict(status="singular")
        else:
            zin = 50*(1+g)/(1-g)
            coarse, fine = zin[:, 1] - zin[:, 0]
            radius = float(abs(fine-coarse))
            row["input_impedance_change"] = dict(coarse_ohm=[float(coarse.real), float(coarse.imag)],
                fine_ohm=[float(fine.real), float(fine.imag)], mesh_change_ohm=radius,
                status="resolved_on_two_meshes" if abs(fine) > radius else "unresolved")
        rows.append(row)
    sources = [[{k: runs[a][k] for k in ("arm", "project", "direct", "mesh_identity")} for a in group]
               for group in plan["endpoints"]]
    return dict(case_id=verified["case_id"], evidence=sources[0]+sources[1],
                observed=dict(codes=codes, reference_ohm=50, meshes=["coarse", "fine"],
                              power_columns=["transmitted", "reflected", "unreturned"], rows=rows),
                scope="P1 incident power is one and P2 is matched. Changes are later minus earlier. "
                      "The coarse-to-fine change estimates mesh sensitivity. Unreturned power includes material loss and radiation.")
