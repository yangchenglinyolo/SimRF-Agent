"""Power-only checks for a finite two-control design grid before phase-ordered synthesis."""
import numpy as np
import json
from hub.rag.corpus import path_for
from .mxd_loads import bridge_response


def power_limits(power, bias_b, frequencies_mhz, center_mhz, low_target=.3, high_target=.9):
    """Use the same A commands for all rows. Center-selected B never changes with frequency."""
    p = np.asarray(power, dtype=float)
    b = np.asarray(bias_b, dtype=float)
    f = np.asarray(frequencies_mhz, dtype=float)
    if (p.ndim != 3 or min(p.shape)<1 or p.shape[1:] != (len(b), len(f)) or not np.isfinite(p).all()
            or not np.isfinite(b).all() or not np.isfinite(f).all() or np.any(np.diff(b)<=0) or np.any(np.diff(f)<=0)
            or p.min()<-1e-12 or p.max()>1+1e-7 or not 0<=low_target<high_target<=1):
        raise ValueError("Expected passive powers by A command, increasing B bias and measured frequency")
    hits = np.flatnonzero(np.isclose(f,center_mhz,atol=1e-6,rtol=0))
    if len(hits)!=1:
        raise ValueError("The selection frequency must occur once")
    center = p[:,:,hits[0]]
    codes = np.arange(len(p))
    high_idx = np.argmax(center,axis=1)
    low_idx = np.argmin(abs(center-low_target),axis=1)
    chosen_high = p[codes,high_idx]
    chosen_low = p[codes,low_idx]
    # Even a band-informed, fixed B choice cannot raise its guaranteed power above max_B min_f P.
    guarantee = np.max(np.min(p,axis=2),axis=1)
    ceiling = np.max(center,axis=1)
    limit = int(guarantee.argmin())
    return dict(center_high_ceiling_by_code=ceiling.tolist(), fixed_high_ceiling_by_code=guarantee.tolist(),
                center_above_high_target_codes=int(np.count_nonzero(ceiling>=high_target)),
                band_above_high_target_codes=int(np.count_nonzero(guarantee>=high_target)),
                high_center_selected_b=b[high_idx].tolist(),low_center_selected_b=b[low_idx].tolist(),
                center_high_floor=float(ceiling.min()),band_fixed_high_ceiling=float(guarantee[limit]),
                limiting_code=limit,limiting_best_band_b=float(b[int(np.argmax(np.min(p[limit],axis=1)))]),
                center_selected_high_band_floor=float(chosen_high.min()),
                center_selected_low_worst_abs_error=float(abs(chosen_low-low_target).max()),
                center_selected_same_code_min_power_gap=float((chosen_high-chosen_low).min()),
                phase_constrained=False,low_target=float(low_target),high_target=float(high_target))


def replay_device_screen(case):
    """Re-evaluate the circuit matrix and all input reflection states from the case's pinned files."""
    d=case["details"]
    meta=json.loads(path_for(d["bank_manifest"]).read_bytes())
    raw=json.loads(path_for(d["discrete_predictions"]).read_bytes())
    dense=json.loads(path_for(d["dense_predictions"]).read_bytes())
    pins=case["file_sha256"]
    if meta["bank_sha256"]!=pins[d["power_input_bank"]] or meta["dataset_sha256"]!=pins[d["dataset"]]:
        raise ValueError("The ADS export and component bank have different fingerprints")
    results=[]
    with np.load(path_for(d["power_input_bank"]),allow_pickle=False) as z:
        f,va,core,ga=[z[k] for k in ("f","va","core","ga")]
        np.testing.assert_array_equal(np.rint(f*1000),raw["frequency_mhz"])
        np.testing.assert_array_equal(va,dense["fixed_a_v"])
        if len(va)!=128 or ga.shape!=(128,len(f)) or core.shape!=(len(f),6,6):
            raise ValueError("Incomplete fixed A commands or six-port dataset")
        for i,model in enumerate([*meta["index"], None]):
            if model is None:
                gb,labels=z["dense_gb"],z["dense_b"]
                part,source=meta["dense_model"],"manufacturer_equivalent_dense_grid"
                compared={r["l1_nh"]:r for r in dense["rows"]}
                expected_states=dense["tested_b_v"]
            else:
                gb,labels=z[f"gb{i}"],z[f"b{i}"]
                part,source=model["part"],model["source"]
                compared={r["l1_nh"]:r["limits"] for r in raw["rows"] if r["part"]==part}
                expected_states=model["labels"]
                if not all(h in pins.values() for h in model["files"].values()):
                    raise ValueError("Missing source S1P for a component state")
            np.testing.assert_array_equal(labels,expected_states)
            if gb.shape!=(len(labels),len(f)) or set(compared)!={2.,2.1}:
                raise ValueError("Unknown operating state bank or physical inductance")
            for ind,prior in sorted(compared.items()):
                power=np.empty((len(va),len(labels),len(f)))
                for j,ghz in enumerate(f):
                    for start in range(0,len(labels),96):
                        sl=slice(start,start+96)
                        s=bridge_response(core[j],ghz,ga[:,j,None],gb[None,sl,j],phase_l1_nh=ind,phase_l2_nh=.82)
                        power[:,sl,j]=abs(s[...,1,0])**2
                limit=power_limits(power,labels,raw["frequency_mhz"],3500)
                for k in ("center_high_ceiling_by_code","fixed_high_ceiling_by_code","high_center_selected_b","low_center_selected_b"):
                    np.testing.assert_allclose(limit[k],prior[k],rtol=0,atol=1e-10)
                results.append(dict(part=part,source=source,l1_nh=ind,state_count=len(labels),
                    center_high_floor=limit["center_high_floor"],fixed_high_ceiling=limit["band_fixed_high_ceiling"],
                    limiting_code=limit["limiting_code"],codes_meeting_high=limit["band_above_high_target_codes"]))
    return dict(case_id=case["id"],observed=dict(physical_controls=len(d["native_runs"]),center_selected_a_codes=len(va),
                frequency_samples=len(f),component_banks=len(meta["index"])),
                prediction=dict(notice=meta["notice"],rows=results,phase_constrained=False),
                evidence=[dict(ads_dataset=d["dataset"],input_bank=d["power_input_bank"],manifest=d["bank_manifest"]),
                          *[{k:r[k] for k in ("code","project","export")} for r in d["native_runs"]]])
