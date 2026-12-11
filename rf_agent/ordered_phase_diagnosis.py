"""Test preregistered, order-specific signs using three native states on two shared meshes."""
import numpy as np

from .phase_metrology import signed_step


def historical(case):
    from .tandem_branch_resolution import replay as original_passes
    previous=original_passes(case)
    first, second=(np.asarray(r["pairing_deg"]) for r in previous["observed"]["signed_mesh_steps"])
    if first.shape!=(3,3) or second.shape!=(3,3):
        raise ValueError("Three verified terminal passes are required for all three states")
    # Rows index the later state, columns the earlier one; use the same intermediate pass twice.
    difference=second[:,:,None]-first[None,:,:]
    minimum=float(difference.min());maximum=float(difference.max())
    return dict(case_id=case["id"],evidence=previous["evidence"],
                observed=dict(mhz=3400,pass_indices="last three for each independent state; axes code9, intermediate, code8",
                              ordered_difference_deg=difference.tolist(),minimum_deg=minimum,maximum_deg=maximum,
                              final_deg=float(difference[-1,-1,-1]),positive_count=int((difference>0).sum()),
                              comparisons=difference.size,verdict="supported_on_sampled_passes" if minimum>0 else
                              "contradicted_on_sampled_passes" if maximum<0 else "unresolved"),
                scope="Second ordered signed step minus the first at the sole adaptive frequency. These 27 correlated comparisons reuse three solved models.",
                decision="Test the same ordered contrast and each substep on two shared meshes. Treat the other two directly solved frequencies as lacking adaptive histories.")


def register(case, prior):
    return dict(case_id=case["id"], observed=prior["observed"], evidence=prior["evidence"],
                proposal=dict(action="test_ordered_phase_claims", order=["code8","only_A0_changed","code9"],
                    hypotheses=["A0_signed_positive","A1_after_A0_signed_positive","A1_after_A0_larger_than_A0"],
                    outcome="Supported if the empirical interval is wholly positive, contradicted if wholly negative, unresolved otherwise.",
                    observables=["arg(S21_H / S21_8)", "arg(S21_9 / S21_H)", "second signed contrast minus the first"],
                    controls="Same original B bias, geometry and 50-ohm reference planes. Test each contrast on each shared mesh before differencing the meshes. Three direct anchors score the claims separately; keep the other 48 interpolated samples identifiable.",
                    scope="Ordered changes, conditional on which branch moved first. The sign of a contribution and the upper code-step limit are separate questions."))


def _contrasts(states, points):
    z = np.asarray(states)
    if z.shape != (3,points):
        raise ValueError("Expected code 8, the intermediate state and code 9")
    a = signed_step(z[0],z[1])
    b = signed_step(z[1],z[2])
    total = signed_step(z[0],z[2])
    if np.max(abs(np.stack([a,b,total]))) >= 90:
        raise ValueError("Ambiguous adjacent phase")
    np.testing.assert_allclose(a+b,total,atol=1e-10,rtol=0)
    return np.stack([a,b,b-a])


def diagnose(coarse, fine, coarse_direct, fine_direct):
    c, f = (_contrasts(z,51) for z in (coarse,fine))
    cd, fd = (_contrasts(z,3) for z in (coarse_direct,fine_direct))
    idx = [0,25,50]
    # Compute the dominance contrast on each mesh first, preserving correlated numerical changes.
    sweep_gap = np.maximum(abs(c[:,idx]-cd),abs(f[:,idx]-fd)).max(axis=1)
    def check(mhz, a, b, gap):
        radius = abs(a-b)+gap
        lower, upper = b-radius, b+radius
        return dict(mhz=mhz.tolist(),coarse_deg=a.tolist(),fine_deg=b.tolist(),
                    empirical_lower_deg=lower.tolist(),empirical_upper_deg=upper.tolist(),
                    supported_mhz=mhz[lower>0].tolist(),contradicted_mhz=mhz[upper<0].tolist(),
                    unresolved_mhz=mhz[(lower<=0)&(upper>=0)].tolist())
    mhz=np.arange(3400,3601,4)
    keys=("A0_signed_positive","A1_after_A0_signed_positive","A1_after_A0_larger_than_A0")
    return {key:dict(direct=check(mhz[idx],cd[i],fd[i],0.),
                     sampled=check(mhz,c[i],f[i],sweep_gap[i]),
                     maximum_direct_sweep_gap_deg=float(sweep_gap[i])) for i,key in enumerate(keys)}


def replay(card):
    import json
    from datetime import datetime
    from hub.rag.corpus import check_native_runs, path_for, digest
    from .paired_phase_evidence import transmission
    from .volume_mesh_identity import verify_frozen_pair

    details=card["details"]
    spec=details["ordered_mesh_phase"]
    check_native_runs(details,4)
    runs={r["arm"]:r for r in details["native_runs"]}
    offer=json.loads(path_for(spec["offer"]).read_bytes())
    registered=datetime.fromisoformat(offer["utc"]).timestamp()
    bands=[];spots=[];counts=[];evidence=[]
    for first,middle,last in spec["paths"]:
        a,b=runs[first],runs[last]
        donor=runs[a["mesh_source_arm"]]
        if a["mesh_partner_arm"]!=last or b["mesh_partner_arm"]!=first:
            raise ValueError("Wrong original endpoints")
        mid=middle
        # Reuse the verified first endpoint to compare the intermediate against the same solved mesh.
        counts.append(verify_frozen_pair(dict(a,mesh_partner_arm=mid["arm"]),mid,donor,details["files"],path_for,digest))
        rel=json.loads(path_for(mid["release"]).read_bytes())
        if (registered>=rel["released_at"] or rel["pins"][spec["original_offer"]]!=digest(path_for(spec["offer"]))
                or rel["pins"][spec["original_method"]]!=digest(path_for(spec["method"]))):
            raise ValueError("Ordered hypotheses must predate both intermediate measurements")
        chain=[a,mid,b]
        cfg=[]
        for run in chain:
            release=json.loads(path_for(run["release"]).read_bytes())
            if release["pins"][release["state_config"]]!=digest(path_for(run["configuration"])):
                raise ValueError("Command differs from released configuration")
            cfg.append(json.loads(path_for(run["configuration"]).read_bytes()))
            evidence.append({k:run[k] for k in ("project","export","direct","mesh_identity")})
        before,h,after=cfg
        if (before["code"]!=8 or after["code"]!=9 or h["bias_A0_V"]!=after["a_v"] or h["bias_A1_V"]!=before["a_v"]
                or h["curves"]!=before["curves"] or h["curves_A0"]!=after["curves"]
                or any(before[k]!=h[k] or before[k]!=after[k] for k in ("board","lands","b_v","parent_sha256"))):
            raise ValueError("The requested single-branch order or physical build differs")
        bands.append([transmission(path_for(r["export"]),51) for r in chain])
        spots.append([transmission(path_for(r["direct"]),3) for r in chain])
    if len(counts)!=2 or counts[0]>=counts[1]:
        raise ValueError("Expected two distinct common mesh resolutions")
    claims=diagnose(*bands,*spots)
    if list(claims)!=offer["proposal"]["hypotheses"]:
        raise ValueError("Different claims registered before solving")
    previous=json.loads(path_for(card["source"]).read_bytes())
    for key,old in zip(list(claims)[:2],("A0_first","A1_after_A0"),strict=True):
        for new,field in (("coarse_deg","direct_coarse_deg"),("fine_deg","direct_fine_deg")):
            np.testing.assert_allclose(claims[key]["direct"][new],previous[old][field],atol=1e-12,rtol=0)
    return dict(case_id=card["id"], observed=claims, evidence=evidence+[spec["offer"]],
                scope="Ordered A0 then A1, original low-tier codes 8 and 9. Three direct frequencies per mesh and 48 further interpolated samples.",
                decision="Preserve unresolved signs by frequency. The independent command-pair experiment tests transfer across the original code tables.")
