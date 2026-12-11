"""Recompute signed adjacent-code steps from the registered native two-port sweeps."""
import numpy as np

from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal
from .phase_metrology import compare_paired_steps, signed_step


def transmission(path, points):
    frequencies, matrix, ports = read_snp(path, 2)
    require_linear_grid(frequencies, 3.4, 3.6, points)
    require_passive_reciprocal(matrix)
    if ports != {1: "P1", 2: "P2"}:
        raise ValueError("The native two-port reference planes changed")
    return np.asarray(matrix)[:, 1, 0]


def assess_pair(coarse, fine, direct_coarse, direct_fine, *, interior=None):
    """Screen each directly solved step using both meshes and any repeated discrete endpoints."""
    mhz = np.arange(3400, 3601, 4)
    result = compare_paired_steps(mhz, coarse, fine, direct_coarse, direct_fine)
    sources = [(np.array([0,25,50]), np.asarray(result["direct_coarse_deg"]), np.asarray(result["direct_fine_deg"]))]
    if interior is not None:
        if len(interior)!=2 or any(np.shape(x)!=(2,6) for x in interior):
            raise ValueError("Additional discrete sweep requires both commands on both meshes at six frequencies")
        sources.append((np.arange(0,51,10), signed_step(*interior[0]), signed_step(*interior[1])))
    cs,hs=(np.asarray(result[k]) for k in ("coarse_deg","fine_deg"))
    samples={}
    gap=0.
    for indices,first,second in sources:
        if np.max(np.abs([first,second]))>=90:
            raise ValueError("Ambiguous signed phase of a discrete adjacent-code step")
        gap=max(gap,float(np.max(abs(first-cs[indices]))),float(np.max(abs(second-hs[indices]))))
        for index,c,h in zip(indices,first,second,strict=True):
            samples.setdefault(int(index),[]).append((float(c),float(h)))
    width=abs(hs-cs)+gap
    result.update(maximum_direct_sweep_gap_deg=gap,empirical_margin_deg=width.tolist(),
                  lower_margin_deg=float(np.min(hs-width)),upper_step_deg=float(np.max(hs+width)))
    sweep_good=set(mhz[(hs-width>0)&(hs+width<=7)&(cs>0)&(cs<=7)].tolist())
    result["sweep_screen_mhz"]=sorted(sweep_good)
    checks=[]
    for index,replicas in sorted(samples.items()):
        c,h=np.array(replicas).T
        variation=float(np.max(abs(h[:,None]-c[None,:])))
        lower=float(h.min()-variation)
        upper=float(h.max()+variation)
        passed=bool(lower>0 and upper<=7 and np.all((c>0)&(c<=7)))
        checks.append(dict(mhz=int(mhz[index]),coarse_deg=float(c[0]),fine_deg=float(h[0]),sensitivity_deg=variation,
                           lower_deg=lower,upper_deg=upper,passed=passed,replicate_pairs=replicas))
    result["direct_checks"]=checks
    result["positive_below_7_mhz"]=sorted(sweep_good-{v["mhz"] for v in checks if not v["passed"]})
    result["allow_intermediate"] = len(result["positive_below_7_mhz"]) == len(mhz)
    result["scope"] = (f"One signed adjacent-code step, 51 sampled frequencies including {len(checks)} direct frequencies. "
                       "Coarse-to-fine changes describe empirical repeatability on two meshes.")
    return result


def read_pair(runs):
    if len(runs) != 2:
        raise ValueError("Both consecutive commands are required on the same mesh")
    return (np.stack([transmission(row[key], count) for row in runs])
            for key, count in (("band", 51), ("direct", 3)))


def coarse_observations(runs):
    band, direct = read_pair(runs)
    return dict(mhz=list(range(3400, 3601, 4)), band_step_deg=signed_step(*band).tolist(),
                direct_mhz=[3400, 3500, 3600], direct_step_deg=signed_step(*direct).tolist())


def repeated_commands(original, shared):
    """Separate the two same-bias phase shifts when changing numerical treatment."""
    a,b=np.asarray(original),np.asarray(shared)
    if a.shape!=(2,3) or b.shape!=a.shape:
        raise ValueError("Expected the two unchanged commands at three directly solved frequencies")
    drifts=signed_step(a,b)
    old,new=signed_step(*a),signed_step(*b)
    closure=np.angle(np.exp(1j*np.deg2rad(new-old-(drifts[1]-drifts[0]))),deg=True)
    np.testing.assert_allclose(closure,0.,atol=1e-10,rtol=0)
    return dict(direct_mhz=[3400,3500,3600],same_bias_phase_change_deg=drifts.tolist(),
                original_independent_step_deg=old.tolist(),paired_step_deg=new.tolist(),
                difference_in_step_deg=np.angle(np.exp(1j*np.deg2rad(new-old)),deg=True).tolist(),
                scope="Sensitivity of repeated physical commands to the full numerical procedure. It does not isolate a single mesh change.")


def replay(card):
    from hub.rag.corpus import path_for, digest
    from .volume_mesh_identity import verify_frozen_pair,compare_exports

    details = card["details"]
    runs = {run["arm"]: run for run in details["native_runs"]}
    measurements = []
    cited = []
    for before, after in details["paired_phase_mesh"]["endpoints"]:
        reference, changed = runs[before], runs[after]
        if reference["mesh_source_arm"] != changed["mesh_source_arm"]:
            raise ValueError("Incorrect mesh reference for this command pair")
        donor = runs[reference["mesh_source_arm"]]
        count = verify_frozen_pair(reference, changed, donor, details["files"], path_for, digest)
        pair = [dict(band=path_for(r["export"]), direct=path_for(r["direct"])) for r in (reference, changed)]
        measurements.append((count, pair))
        for r in (reference, changed):
            cited.append({k: r[k] for k in ("project", "export", "direct", "convergence", "mesh_identity")})
    if len(measurements) == 1:
        count, pair = measurements[0]
        observed = dict(**coarse_observations(pair), tetrahedra=count, resolution="one_mesh_only")
        decision = "Repeat the original endpoints on a finer shared mesh."
    elif len(measurements) == 2:
        (c, coarse), (h, fine) = measurements
        if h <= c:
            raise ValueError("Second mesh is not finer")
        cb, cd = read_pair(coarse)
        fb, fd = read_pair(fine)
        extra=details["paired_phase_mesh"]["interior"]
        import json
        protocol=json.loads(path_for(extra["protocol"]).read_bytes())
        if protocol["discrete_mhz"]!=[3400,3440,3480,3520,3560,3600]:
            raise ValueError("Different independent sweep frequencies")
        c0,c1=extra["coarse_runs"]
        verify_frozen_pair(c0,c1,runs[c0["mesh_source_arm"]],details["files"],path_for,digest)
        for state,endpoint in zip((c0,c1),details["paired_phase_mesh"]["endpoints"][0],strict=True):
            original=runs[endpoint]
            if digest(path_for(state["configuration"]))!=digest(path_for(original["configuration"])):
                raise ValueError("Interior sweep uses another physical command")
            folders=[path_for(r["mesh_files"][0]).parent for r in (state,original)]
            if not all(q["equal"] for q in compare_exports(*folders).values()):
                raise ValueError("Independent discrete sweep uses a different volume mesh")
        hs=[runs[name] for name in details["paired_phase_mesh"]["endpoints"][1]]
        direct_control=(np.stack([transmission(path_for(r["direct"]),6) for r in (c0,c1)]),
                        np.stack([transmission(path_for(r["interior"]),6) for r in hs]))
        observed = dict(**assess_pair(cb, fb, cd, fd,interior=direct_control), coarse_tets=c, fine_tets=h)
        cited.extend([{k:r[k] for k in ("project","direct","mesh_identity")} for r in (c0,c1)])
        cited.extend([dict(project=r["project"],interior=r["interior"]) for r in hs])
        decision = ("Measure the prespecified intermediate on both meshes." if observed["allow_intermediate"]
                    else "Keep the unresolved or out-of-range frequencies and review the original step.")
    else:
        raise ValueError("Expected one or two matched-mesh endpoint pairs")
    previous=details["paired_phase_mesh"]["previous_states"]
    import json
    for index,(item,arm) in enumerate(zip(previous,details["paired_phase_mesh"]["endpoints"][0],strict=True)):
        sess=json.loads(path_for(item["log"]).read_bytes())
        if sess["errors"] or sess["final_sha256"]!=digest(path_for(item["project"])):
            raise ValueError("Earlier native endpoint changed")
        if digest(path_for(item["configuration"]))!=digest(path_for(runs[arm]["configuration"])):
            raise ValueError("Same-bias check must use the identical physical command")
    original_spots=np.stack([transmission(path_for(s["direct"]),3) for s in previous])
    _,coarse_spots=read_pair(measurements[0][1])
    observed["repeated_commands"]=repeated_commands(original_spots,coarse_spots)
    cited.extend(previous)
    result = dict(case_id=card["id"], observed=observed, evidence=cited, decision=decision,
                  scope="One low-power adjacent-code pair on the original fixed table, 50-ohm ports.")
    forecast = details["paired_phase_mesh"].get("ads_forecast")
    if forecast:
        import json
        metadata = json.loads(path_for(forecast["record"]).read_bytes())
        if (metadata["signals_sha256"] != digest(path_for(forecast["bank"])) or
                metadata["plan_sha256"] != digest(path_for(forecast["proposal"]))):
            raise ValueError("Original circuit forecast or registered command pairs changed")
        pair, = (row for row in metadata["rows"] if row["tier"] == 0 and row["codes"] == [8,9])
        for endpoints in details["paired_phase_mesh"]["endpoints"]:
            for arm, code, volts in zip(endpoints, pair["codes"], pair["a_v"], strict=True):
                cfg = json.loads(path_for(runs[arm]["configuration"]).read_bytes())
                if cfg["code"] != code or cfg["a_v"] != volts or cfg["b_v"] != pair["b_v"]:
                    raise ValueError("Differential model error requires the same physical commands")
        with np.load(path_for(forecast["bank"]), allow_pickle=False) as bank:
            if not np.array_equal(bank["a_v"][0,8:10],pair["a_v"]) or bank["b_v"][0] != pair["b_v"]:
                raise ValueError("Stored ADS voltage table differs")
            np.testing.assert_allclose(bank["frequency_ghz"], np.linspace(3.4,3.6,51), rtol=0, atol=1e-9)
            prediction = signed_step(*bank["matrices"][0,8:10,:,1,0])
        np.testing.assert_allclose(prediction, pair["signed_deg"], rtol=0, atol=1e-10)
        band, spots = read_pair(measurements[-1][1])
        residual = prediction - signed_step(*band)
        result["prediction"] = dict(notice="电路级预测，未经 HFSS 验证", codes=[8,9],
            signed_deg=prediction.tolist(), model_minus_native_step_deg=residual.tolist(),
            direct_model_minus_native_deg=(prediction[[0,25,50]]-signed_step(*spots)).tolist(),
            rms_step_discrepancy_deg=float(np.sqrt(np.mean(residual**2))),
            scope="Same original pair only. Independent voltage intervals are needed to evaluate transfer of the model error.")
        result["evidence"].append(forecast)
    return result
