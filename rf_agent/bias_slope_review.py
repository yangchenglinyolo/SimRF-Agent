"""Reproduce reciprocal-field and circuit forecasts and retain the fixed-table phase constraints."""
import json
from pathlib import PureWindowsPath
import numpy as np
from hub.rag.corpus import path_for,digest
from .bias_field_sensitivity import NOTICE,admittance,measure,slope
from .tandem_terminal_audit import load_response
from .dual_hybrid_coupled_screen import summarize
from .dual_hybrid_interstage import same_observations
from .tandem_power_ledger import incident_ledger
from tools.hfss.hfss_evidence import read_snp


def local_circuit(six, gamma, y0, y1, s0, s1):
    def at(t):
        y=y0+t*(y1-y0)
        g=np.array(gamma,copy=True)
        z=50+1/y;g[-2:]=(z-50)/(z+50)
        s,v=load_response(six,g)
        return s[1,0],v[-2:]/(1+50*y)
    z0,volts=at(0);z1,_=at(1)
    np.testing.assert_allclose([z0,z1],[s0,s1],rtol=0,atol=2e-7)
    v=np.repeat(volts.T[:,:,None],2,axis=2)
    value=slope(z0,y1-y0,v,np.zeros(v.shape))["power_slope"]
    checks=[float((abs(at(h)[0])**2-abs(at(-h)[0])**2)/(2*h)) for h in (1e-3,1e-4)]
    np.testing.assert_allclose(checks[-1],value,rtol=2e-6,atol=1e-9)
    return dict(local_power_slope=value,difference_quotients=checks,finite_power_change=float(abs(z1)**2-abs(z0)**2))


def replay(card,anchor):
    s=card["details"]["bias_slope_screen"];read=lambda k:json.loads(path_for(k).read_bytes())
    run,=anchor["details"]["native_runs"];direct=anchor["details"]["tandem_high_probe"]["direct"]
    if anchor["id"]!=s["parent"]:raise ValueError("Different field source")
    reg=read(s["protocol"])["spec"];ex=read(s["extraction"]);nat=read(s["session"])
    original={PureWindowsPath(k).name:v for k,v in reg["pins"].items()}
    models=[h for k,h in reg["pins"].items() if PureWindowsPath(k).name=="loaded.aedt"]
    if (models!=[digest(path_for(run["project"]))]*2 or ex["model"]!=models[0] or ex["direct"]!=digest(path_for(direct))
            or ex["paired"]!=digest(path_for(s["paired"])) or ex["protocol"]!=digest(path_for(s["protocol"]))
            or ex["session"]!=digest(path_for(s["session"])) or original["bias_field_sensitivity.py"]!=digest(path_for(s["method"]))
            or original["export_terminal.py"]!=digest(path_for(s["driver"])) or reg["points_mhz"]!=[3400,3500,3600]
            or reg["sites"]!=["BLoad0B","BLoad1B"] or reg["drives"]!=[1,2] or reg["offsets"]!=[-.25,0,.25]
            or reg["spans"]!=["readback_line","exposed_gap","full_sheet"] or reg["port_voltage_tolerance"]!=.0001
            or nat.get("error") or not nat.get("finished") or nat["sheets"]!=reg["sites"] or nat["drive_ports"]!=[1,2]
            or nat["phase_deg"]!=0 or nat["incident_w"]!=1 or nat["ref_ohm"]!=50 or nat["source_ports"]!=["P1","P2"]
            or nat["solution"]!="Setup1 : Direct" or nat["mhz"]!=reg["points_mhz"]):
        raise ValueError("Different field acquisition or physical direction")
    resources={n:path_for(k) for n,k in s["fields"].items()}
    if ({n:digest(p) for n,p in resources.items()}!=ex["exports"] or set(nat["exports"])!=resources.keys() or len(resources)!=24):
        raise ValueError("Missing reciprocal sheet fields")
    _,z0,p0=read_snp(path_for(direct),2);f1,z1,p1=read_snp(path_for(s["paired"]),2)
    if f1!=[3.4,3.5,3.6] or p0!=p1:raise ValueError("Reopened direct network differs")
    np.testing.assert_allclose(z0,z1,rtol=0,atol=1e-12)
    base=read(run["configuration"]);trial=read(s["candidate"]);old=read(s["ads_offer"])
    result=measure(resources,path_for(direct),base,trial,read(run["readback"]),read(s["candidate_readback"]),old)
    f,raw,ports=read_snp(path_for(s["core"]),6);core=np.array(raw);mhz=np.rint(1000*np.asarray(f)).astype(int)
    if list(ports.values())!=[f"P{i}" for i in range(1,7)]:raise ValueError("Wrong printed six-port")
    with np.load(path_for(s["broad_bank"])) as bank:
        ref=list(bank["b_v"]).index(4.2);cand=list(bank["b_v"]).index(6.)
        for row in result["prediction"]["rows"]:
            m=row["mhz"];i=list(mhz).index(m)
            row["circuit_check"]=local_circuit(core[i],bank["terminations"][ref,i],admittance(base,m),admittance(trial,m),
                                               bank["matrices"][ref,i,1,0],bank["matrices"][cand,i,1,0])
            np.testing.assert_allclose(row["ads_endpoint_power_change"],row["circuit_check"]["finite_power_change"],atol=2e-7,rtol=0)
    single=read(s["single_result"]);tier=read(s["tier_result"]);fixed=read(s["fixed_meta"])
    for which,record in (("single",single),("tier",tier)):
        for n in ("netlist","dataset"):
            if record["source"][n+"_sha256"]!=digest(path_for(s[which+"_"+n])):raise ValueError("ADS source changed")
        if record["bank_sha256"]!=digest(path_for(s[which+"_bank"])):raise ValueError("Different ADS export")
    with np.load(path_for(s["fixed_bank"])) as b:
        z=b["candidate"];a=b["candidate_a"]
    with np.load(path_for(s["single_bank"])) as b:
        inner=b["s"][:,:,1,0];volts=b["bias_v"].tolist()
    np.testing.assert_allclose(inner[0],z[1,2],rtol=0,atol=2e-7)
    delta=abs(inner)**2-abs(inner[0])**2
    eligible=[i for i in range(1,len(volts)) if delta[i].min()>0]
    j=max(eligible,key=lambda i:(delta[i].min(),-volts[i]))
    if volts[j]!=single["selected_v"]:raise ValueError("Different single-code screening candidate")
    steps=np.angle(np.stack([inner[j]*z[1,1].conj(),z[1,3]*inner[j].conj()]),deg=True)
    one=dict(candidate_b_v=volts[j],minimum_power_gain=float(delta[j].min()),
             signed_incoming_deg=[float(steps[0].min()),float(steps[0].max())],signed_outgoing_deg=[float(steps[1].min()),float(steps[1].max())],
             valid_neighbor_frequencies=int(np.all((steps>0)&(steps<=7),axis=0).sum()))
    with np.load(path_for(s["tier_bank"])) as b:
        np.testing.assert_allclose(b["low"],z[0],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(b["a_v"],a)
        metrics=summarize(mhz,np.stack([z[0],b["high"]]),a,b["b_v"])
        if not same_observations(metrics,tier["selected_metrics"]):raise ValueError("Whole-table ADS metrics changed")
    with np.load(path_for(s["fixed_loads"])) as b:g=b["g"][1].copy()
    with np.load(path_for(s["tier_loads"])) as b:
        vb=b["bias_v"];gamma=b["b_gamma"]
    if list(vb)!=[v/100 for v in range(420,471)] or len(tier["rows"])!=len(vb):raise ValueError("Whole-table grid changed")
    allowed=[]
    for ix,(v,gamma_b,row) in enumerate(zip(vb,gamma,tier["rows"],strict=True)):
        g[:,:,2:]=gamma_b[None,:,None]
        hi=incident_ledger(core,g)["transmission"];arr=np.stack([z[0],hi]);q=summarize(mhz,arr,a,[fixed["b_v"][0],v])
        step=float(np.angle(arr[:,1:]*arr[:,:-1].conj(),deg=True).min())
        if not same_observations(dict(b_v=float(v),minimum_step=step,**q),row):raise ValueError("Tier sweep replay differs")
        if step>0 and len(q["phase_qualifying_mhz"])==51:allowed.append(ix)
    pick=max(allowed,key=lambda ix:(tier["rows"][ix]["high_band_range"][0],-abs(vb[ix]-4.2)))
    if vb[pick]!=tier["selected_v"] or [float(vb[ix]) for ix in allowed]!=tier["eligible_v"]:
        raise ValueError("Selected common B is not the fixed-table result")
    result["prediction"].update(single_code_screen=one,tier_screen=dict(eligible_v=tier["eligible_v"],selected=metrics,
               baseline=summarize(mhz,z,a,fixed["b_v"]),tested=len(vb),bias_v=tier["selected_v"]))
    result.update(case_id=card["id"],proposal=dict(action="prepare_shared_B_voltage_reference",code=2,a_v=.98,
                  reference_b_v=4.2,candidate_b_v=float(vb[pick]),curve=s["curve"],status="candidate"),
                  evidence=[run["project"],direct,s["protocol"],s["paired"],s["single_dataset"],s["tier_dataset"],s["fixed_bank"]])
    return result
