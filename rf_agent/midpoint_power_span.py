"""Joint two-tier comparison at the same two original commands and physical reference planes."""
import numpy as np
from .phase_transfer import DIRECT_MHZ
from .phase_metrology import signed_step


def compare(midpoint):
    """Index by mesh, original power tier, command 63/64, and registered direct frequency."""
    z=np.asarray(midpoint)
    if z.shape!=(2,2,2,11) or not np.isfinite(z).all() or np.any(abs(z)<1e-10) or np.any(abs(z)>1+1e-8):
        raise ValueError("Expected eight passive native traces with defined phases at eleven direct frequencies")
    power=abs(z)**2
    rows=[]
    for j,code in enumerate((63,64)):
        measured=power[:,:,j]
        coarse,fine=measured
        width=abs(fine-coarse)
        lo,hi=np.maximum(0,fine-width),np.minimum(1,fine+width)
        span=measured[:,1]-measured[:,0]
        delta=abs(span[1]-span[0])
        supports=(hi[0]<=.30)&(lo[1]>=.90)
        misses=(lo[0]>.30)|(hi[1]<.90)
        # Both ports retain the HFSS reference phase. A switch near ±180° can cross the branch cut.
        angles=signed_step(z[:,0,j],z[:,1,j])
        phase_change=np.angle(np.exp(1j*np.deg2rad(angles[1]-angles[0])),deg=True)
        rows.append(dict(code=code,direct_mhz=DIRECT_MHZ.tolist(),coarse_low=coarse[0].tolist(),coarse_high=coarse[1].tolist(),
            fine_low=fine[0].tolist(),fine_high=fine[1].tolist(),power_lower=lo.tolist(),power_upper=hi.tolist(),
            signed_power_span=span[1].tolist(),power_span_interval=[(span[1]-delta).tolist(),(span[1]+delta).tolist()],
            conventional_order_mhz=DIRECT_MHZ[span[1]-delta>0].tolist(),reversed_order_mhz=DIRECT_MHZ[span[1]+delta<0].tolist(),
            endpoint_bracket_supported_mhz=DIRECT_MHZ[supports].tolist(),endpoint_bracket_missed_mhz=DIRECT_MHZ[misses].tolist(),
            endpoint_bracket_unresolved_mhz=DIRECT_MHZ[~(supports|misses)].tolist(),switch_deg=angles[1].tolist(),
            switch_mesh_change_deg=phase_change.tolist(),near_phase_wrap_mhz=DIRECT_MHZ[abs(angles[1])+abs(phase_change)>=180].tolist()))
    return rows


def replay(first,second):
    import json
    from hub.rag.corpus import path_for,digest
    from .phase_transfer import replay_holdout
    from .volume_mesh_identity import compare_exports
    from .paired_phase_evidence import transmission
    spec0=first["details"]["heldout_phase_transfer"];spec1=second["details"]["heldout_phase_transfer"]
    if ([spec0["tier"],spec1["tier"]]!=[0,1] or spec0["codes"]!=[63,64] or spec1["codes"]!=[63,64]
            or digest(path_for(spec0["protocol"]))!=digest(path_for(spec1["protocol"]))):
        raise ValueError("Requires both tiers of the same preregistered original midpoint commands")
    by_tier=[];groups=[];sources=[]
    for card in (first,second):
        replay_holdout(card)
        d=card["details"];runs={r["arm"]:r for r in d["native_runs"]}
        pairs=[[runs[a] for a in pair] for pair in d["heldout_phase_transfer"]["endpoints"]]
        by_tier.append([[transmission(path_for(r["direct"]),11) for r in pair] for pair in pairs]);groups.append(pairs)
        sources.extend([{k:r[k] for k in ("project","direct","configuration","mesh_identity")} for pair in pairs for r in pair])
    for resolution in range(2):
        low,high=[group[resolution][0] for group in groups]
        a,b=[json.loads(path_for(r["configuration"]).read_bytes()) for r in (low,high)]
        if (low["mesh_source_arm"]!=high["mesh_source_arm"] or
                any(a[k]!=b[k] for k in ("parent_sha256","board","lands")) or
                not all(v["equal"] for v in compare_exports(*(path_for(r["mesh_files"][0]).parent for r in (low,high))).values())):
            raise ValueError("Tier switch changes source, geometry or actual solved mesh")
    rows=compare(np.swapaxes(by_tier,0,1))
    return dict(case_id=second["id"],observed=dict(commands=rows),evidence=sources,
                scope="Same command number on the original two fixed tables, two meshes and eleven direct frequencies. Raw phase switching is reported with no arbitrary tier offset or phase-switch tolerance. These two endpoint powers do not establish continuous coverage.",
                decision="Use the measured midpoint power ordering and actual phase change when choosing the next codebook or bridge experiment. Full-table claims still require the remaining commands.")
