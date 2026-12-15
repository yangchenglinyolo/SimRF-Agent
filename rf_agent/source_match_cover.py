"""Diagnose a common input-match conflict and bound the required matching states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from rf_agent.input_matching import common_source_bound, delivered


def disk_cover(reflection, power, threshold):
    """A disjoint-disk lower bound and a checked constructive upper bound at one frequency."""
    r, t = np.asarray(reflection,complex), np.asarray(power,float)
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Expected power threshold in (0,1]")
    # Reuse the standard common-source solver's input validation and single-network test.
    single = common_source_bound(r,t,tolerance=1e-8)
    individual = np.divide(t,1-abs(r)**2,out=np.zeros_like(t),where=abs(r)<1)
    impossible = np.flatnonzero(individual<threshold-1e-12)
    if len(impossible):
        return dict(status="some_codes_individually_unreachable",codes=impossible.tolist())
    # Use the actual (untightened) threshold for geometric impossibility certificates.
    denom = t + threshold * abs(r)**2
    center = threshold * r.conj() / denom
    radius = np.sqrt(np.maximum(0,t * (t-threshold*(1-abs(r)**2)))) / denom
    delta = center[:,None] - center[None,:]
    distance = abs(delta)
    disjoint = distance > radius[:,None] + radius[None,:] + 2e-11
    # Each clique needs a different setting for every member. Try several greedy
    # orders; the result is a valid lower bound even when no maximum clique is found.
    best_clique=[]
    for first in range(len(r)):
        clique=[first]
        remaining=np.flatnonzero(disjoint[first])
        while len(remaining):
            score=disjoint[np.ix_(remaining,remaining)].sum(axis=1)
            other=int(remaining[score.argmax()])
            clique.append(other)
            remaining=remaining[disjoint[other,remaining]]
        if len(clique)>len(best_clique):
            best_clique=clique
    i,j=np.triu_indices(len(r),1)
    dist=distance[i,j]
    take=(dist>1e-14)&(dist<=radius[i]+radius[j]+1e-12)&(dist>=abs(radius[i]-radius[j])-1e-12)
    i,j,dist=i[take],j[take],dist[take]
    along=(radius[i]**2-radius[j]**2+dist**2)/(2*dist)
    normal=(center[j]-center[i])/dist
    offset=np.sqrt(np.maximum(0,radius[i]**2-along**2))
    points=np.r_[center,center[i]+normal*(along+1j*offset),center[i]+normal*(along-1j*offset),
                 complex(*single["source"])]
    points=points[abs(points)<1]
    coverage=delivered(r[None,:],t[None,:],points[:,None])>=threshold-2e-12
    _, keep=np.unique(np.packbits(coverage,axis=1),axis=0,return_index=True)
    # Only maximal coverage sets are needed to minimize the number of settings.
    keys=[]
    ids=[]
    for idx in keep[np.argsort(-coverage[keep].sum(axis=1),kind="stable")]:
        key=int.from_bytes(np.packbits(coverage[idx]).tobytes(),"big")
        if key and not any(key & old == key for old in keys):
            ids.append(int(idx))
            keys.append(key)
    if not ids or not coverage[ids].any(axis=0).all():
        return dict(status="no_full_cover_certified",disjoint_code_certificate=best_clique)
    reduced=csc_matrix(coverage[ids].T.astype(float))
    sol=milp(np.ones(len(ids)),integrality=np.ones(len(ids)),bounds=Bounds(0,1),
             constraints=LinearConstraint(reduced,1,np.inf),options={"mip_rel_gap":0})
    if not sol.success:
        raise ValueError(f"Discrete cover solver did not finish: {sol.message}")
    sources=points[np.array(ids)[sol.x>.5]]
    achieved=delivered(r[None,:],t[None,:],sources[:,None])
    # Assign at center, then refine each setting against its assigned states only.
    assignment=achieved.argmax(axis=0)
    refined=[]
    for k,source in enumerate(sources):
        group=assignment==k
        if group.any():
            match=common_source_bound(r[group],t[group],tolerance=1e-8)
            refined.append(complex(*match["source"]))
    sources=np.array(refined)
    achieved=delivered(r[None,:],t[None,:],sources[:,None])
    assignment=achieved.argmax(axis=0)
    minimum=float(achieved.max(axis=0).min())
    if minimum<threshold-3e-10:
        raise ValueError("Constructive cover failed the direct power check")
    return dict(status="witness",target=threshold,settings_upper_bound=len(sources),
        settings_lower_bound=len(best_clique),minimum_proven_by_disjoint_codes=len(best_clique)==len(sources),
        disjoint_code_certificate=best_clique,source_reflections=[[float(z.real),float(z.imag)] for z in sources],
        code_to_setting=assignment.tolist(),transitions_in_code_order=int(np.count_nonzero(np.diff(assignment))),
        achieved_center_floor=minimum,smallest_individual_conjugate_bound=float(individual.min()))


def analyze(bank, tier, targets):
    with np.load(bank,allow_pickle=False) as src:
        matrices=src["matrices"]; freq=src["frequency_ghz"]
    if matrices.ndim!=5 or matrices.shape[-2:]!=(2,2) or matrices.shape[2]!=len(freq) or not 0<=tier<matrices.shape[0]:
        raise ValueError("Expected tier, code, frequency, output and input axes")
    if not np.all(np.isfinite(matrices)) or not np.all(np.isfinite(freq)) or np.any(np.diff(freq)<=0):
        raise ValueError("Invalid native network or frequency axis")
    center,=np.flatnonzero(np.isclose(freq,3.5,rtol=0,atol=1e-9))
    r,t=matrices[tier,:,:,0,0],abs(matrices[tier,:,:,1,0])**2
    rows=[]
    for k,f in enumerate(freq):
        b=common_source_bound(r[:,k],t[:,k],tolerance=1e-7)
        witness=complex(*b["source"])
        if abs(delivered(r[:,k],t[:,k],witness).min()-b["lower"])>1e-9:
            raise ValueError("Source reflection failed archived-code forward check")
        rows.append(dict(mhz=int(round(1000*f)),through_floor=float(t[:,k].min()),
                         individual_conjugate_floor=float(np.min(t[:,k]/(1-abs(r[:,k])**2))),**b))
    covers=[]
    for target in targets:
        cover=disk_cover(r[:,center],t[:,center],target)
        if cover["status"]=="witness":
            gs=np.array([complex(*z) for z in cover["source_reflections"]])
            assigned=gs[np.array(cover["code_to_setting"])]
            tested=delivered(r,t,assigned[:,None])
            cover.update(flat_source_model_band_floor=float(tested.min()),
                         flat_source_model_all_codes_pass_points=int(np.sum(tested.min(axis=0)>=target-1e-10)))
        covers.append(cover)
    return dict(notice="电路级预测，未经 HFSS 验证",source_npz=str(bank),sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
        tier=tier,center_mhz=3500,frequency_count=len(freq),center_single=rows[center],
        limiting_single=min(rows,key=lambda row:row["upper"]),min_individual_conjugate_floor=min(x["individual_conjugate_floor"] for x in rows),
        scope="Matched P2, one available input watt, unchanged board and loads. At each frequency a single ideal lossless source match is shared by all codes. The separate center-frequency cover may switch by code, and only bounds an ideal lossless matching-bank problem without phase, switching loss or implementation constraints. Its fixed-center assignment is additionally evaluated with those same complex source coefficients held constant across frequency.",
        center_covers=covers,frequency_rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("--tier",type=int,default=1)
    parser.add_argument("--targets",type=float,nargs="+",default=[.40,.55])
    args=parser.parse_args()
    print(json.dumps(analyze(args.bank,args.tier,args.targets),ensure_ascii=False,indent=2,allow_nan=False))
