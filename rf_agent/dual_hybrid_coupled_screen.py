"""Replay fixed-command two-level phase and power from native ADS circuit exports."""
import json

import numpy as np
from hub.rag.corpus import path_for


def summarize(f_mhz, signals, a_v, b_v):
    f,z,a,b=map(np.asarray,(f_mhz,signals,a_v,b_v))
    if (not np.array_equal(f,np.arange(3400,3601,4)) or a.shape not in ((128,),(2,128)) or b.shape not in ((2,),(2,128)) or
            z.shape!=(2,128,len(f)) or np.any(np.diff(a,axis=-1)<=0) or np.array_equal(b[0],b[1]) or
            not all(np.isfinite(t).all() for t in (z,a,b)) or np.min(abs(z))<1e-12):
        raise ValueError("Expected two nonzero, fixed 128-command rows on the 51-frequency band")
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
    step=np.diff(phase,axis=1)
    first,last=phase[:,0],phase[:,-1]
    centers=(first+last)/2
    shift=360*np.rint((centers[0]-centers[1])/360)
    common=np.maximum(0,np.minimum(last[0],last[1]+shift)-np.maximum(first[0],first[1]+shift))
    peak=abs(step).max(axis=(0,1))
    ordered=step.min(axis=(0,1))>=-1e-9
    good=(common>=380-1e-9)&(peak<=7+1e-9)&ordered
    p=abs(z)**2
    bracket=(p[0].max(axis=0)<=.3+1e-12)&(p[1].min(axis=0)>=.9-1e-12)
    level,code,idx=np.unravel_index(np.argmax(abs(step)),step.shape)
    return dict(phase_qualifying_mhz=f[good].tolist(),power_and_phase_qualifying_mhz=f[bracket&good].tolist(),
                minimum_shared_deg=float(common.min()),peak_step_deg=float(peak.max()),
                center_step_deg=float(peak[np.flatnonzero(f==3500).item()]),reversals=int(np.sum(step < -1e-9)),
                bottleneck=dict(level=int(level),codes=[int(code),int(code)+1],mhz=int(f[idx])),
                low_band_range=[float(p[0].min()),float(p[0].max())],
                high_band_range=[float(p[1].min()),float(p[1].max())],
                least_paired_power_difference=float((p[1]-p[0]).min()))


def replay(case):
    d=case["details"];pins=case["file_sha256"]
    result=[]
    for record in d["coupled_comparison"]:
        meta=json.loads(path_for(record["metadata"]).read_bytes())
        if meta["waveforms_sha256"]!=pins[record["curves"]]:
            raise ValueError("Changed portable ADS curve file")
        source=record["power_states"]
        if len(source)!=2 or any(v["dataset_sha256"]!=pins[v["dataset"]] or v["netlist_sha256"]!=pins[v["netlist"]] for v in source):
            raise ValueError("Changed native loaded ADS solution")
        with np.load(path_for(record["curves"]),allow_pickle=False) as bank:
            f=np.rint(bank["f"]*1000).astype(int)
            z=bank[record["signal"]]
            a=np.array(record["a_v"])
            if record.get("voltage_key") and not np.array_equal(a,bank[record["voltage_key"]]):
                raise ValueError("Mismatch with stored fixed table")
            metrics=summarize(f,z,a,record["b_v"])
        want=record["expected"]
        for computed, archived in (
            ("peak_step_deg", "peak_step_deg"), ("center_step_deg", "center_peak_step_deg"),
            ("minimum_shared_deg", "minimum_common_deg"),
            ("least_paired_power_difference", "min_same_code_high_minus_low"),
            ("low_band_range", "low_band_range"), ("high_band_range", "high_band_range"),
        ):
            np.testing.assert_allclose(metrics[computed], want[archived], rtol=0, atol=1e-8, err_msg=archived)
        if metrics["phase_qualifying_mhz"]!=want["phase_and_step_mhz"]:
            raise ValueError("Failed to replay joint frequency count")
        if record.get("include_switch_phase"):
            phase=np.angle(z[1]*z[0].conj(),deg=True)
            pulling=dict(center_max_abs_deg=float(abs(phase[:,25]).max()),band_max_abs_deg=float(abs(phase).max()),
                         band_signed_range_deg=[float(phase.min()),float(phase.max())])
            for key,value in pulling.items():
                np.testing.assert_allclose(value,record["switch_phase"][key],rtol=0,atol=1e-8)
            metrics["switch_phase"]=pulling
        result.append(dict(name=record["name"],metrics=metrics,a_endpoints_v=a[..., [0,-1]].tolist(),b_v=record["b_v"],sources=source))
    return dict(case_id=case["id"],prediction=dict(notice="电路级预测，未经 HFSS 验证",rows=result),
                observed=dict(native_ads_geometries=len(result),frequency_points=51,frozen_commands=128),
                evidence=[source for row in result for source in row["sources"]],
                scope="ADS linear small-signal circuit candidates on fixed commands at 51 sampled frequencies")
