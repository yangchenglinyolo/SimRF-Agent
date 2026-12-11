"""Select a single B-bias perturbation to test power diversion into two fixed resistors."""
import json
import numpy as np

from .tandem_power_ledger import incident_ledger


def select(biases, reference, output, resistor):
    v, t, r = [np.asarray(x,dtype=float) for x in (biases,output,resistor)]
    if (v.ndim!=1 or v.size<2 or t.shape!=v.shape or r.shape!=v.shape or not np.isfinite([v,t,r]).all()
            or np.any(np.diff(v)<=0) or np.any(t<0) or np.any(r<0) or np.any(t+r>1+1e-8)):
        raise ValueError("Invalid single-variable passive power screen")
    j, = np.flatnonzero(v==reference)
    gain=t-t[j];saved=r[j]-r
    eligible=np.flatnonzero((gain>0)&(saved>0))
    if len(eligible):
        return int(max(eligible,key=lambda i:(saved[i],-abs(v[i]-reference),-v[i])))
    return int(max((i for i in range(v.size) if i!=j),key=lambda i:(abs(saved[i]),-abs(v[i]-reference),-v[i])))


def propose(card,anchor):
    from hub.rag.corpus import path_for,digest
    from tools.hfss.hfss_evidence import read_snp
    from .two_port_matching import replay as matched
    from .tandem_power_distribution import replay as field_replay
    d=card["details"]["bias_discrimination"]
    spec=json.loads(path_for(d["registration"]).read_bytes())
    result=json.loads(path_for(card["source"]).read_bytes())
    cfg=json.loads(path_for(anchor["details"]["native_runs"][0]["configuration"]).read_bytes())
    reference=spec["screen"]["reference_b_v"]
    if (anchor["id"]!=d["reference_case"] or spec["screen"]["a_v"]!=cfg["a_v"] or reference!=cfg["b_v"]
            or result["protocol_sha256"]!=digest(path_for(d["registration"])) or result["signals_sha256"]!=digest(path_for(d["signals"]))
            or result["source"]["dataset_sha256"]!=digest(path_for(d["dataset"])) or
            result["source"]["netlist_sha256"]!=digest(path_for(d["netlist"])) or result["curve_sha256"]!=digest(path_for(d["curve"]))):
        raise ValueError("Different native high command or ADS registration")
    f,core,ports=read_snp(path_for(d["core"]),6)
    if list(ports.values())!=["P1","P2","P3","P4","P5","P6"]:raise ValueError("Six-port reference planes changed")
    bound=matched(anchor);fields=field_replay(anchor)
    with np.load(path_for(d["signals"]),allow_pickle=False) as prediction:
        v=prediction["b_v"];s=prediction["matrices"];mhz=prediction["mhz"];g=prediction["terminations"]
        if v.tolist()!=spec["screen"]["b_v"] or not np.array_equal(mhz,np.rint(np.asarray(f)*1000)):
            raise ValueError("Different registered B commands or frequency grid")
        ref,=np.flatnonzero(v==reference)
        with np.load(path_for(anchor["details"]["tandem_high_probe"]["ads_bank"]),allow_pickle=False) as original:
            np.testing.assert_allclose(original["s"],s[ref],rtol=0,atol=2e-9)
        ledger=incident_ledger(np.asarray(core),g)
        np.testing.assert_allclose(ledger["transmission"],s[...,1,0],rtol=0,atol=2e-7)
        np.testing.assert_allclose(g[:,:,2],g[:,:,3],rtol=0,atol=1e-12)
        np.testing.assert_allclose(g[:,:,:2],np.broadcast_to(g[ref,:,:2],g[:,:,:2].shape),rtol=0,atol=1e-12)
        zb=50*(1+g[:,:,2])/(1-g[:,:,2])
        res=ledger["load"][...,2:].sum(axis=-1)*50/zb.real
        np.testing.assert_allclose(res,prediction["resistor"],rtol=0,atol=2e-9)
        j,=np.flatnonzero(mhz==spec["screen"]["selection_mhz"])
        k=select(v,reference,ledger["output"][:,j],res[:,j])
        if k!=result["selected_index"] or v[k]!=result["selected_b_v"]:raise ValueError("Candidate selection cannot be reproduced")
        ds=ledger["output"][k]-ledger["output"][ref]
        dr=res[k]-res[ref]
        change=dict(mhz=mhz.tolist(),output_change=ds.tolist(),fixed_resistor_change=dr.tolist(),
                    baseline_output=ledger["output"][ref].tolist(),candidate_output=ledger["output"][k].tolist())
    return dict(case_id=card["id"],observed=dict(**bound["observed"],resistor_neighborhood_share_range=fields["observed"]["share_with_port_scale_sensitivity"]),
                bound=bound["bound"],prediction=dict(notice="电路级预测，未经 HFSS 验证",**change),
                evidence=[*bound["evidence"],*fields["evidence"],card["source"],d["netlist"],d["dataset"],d["signals"],d["registration"]],
                proposal=dict(action="compare_single_B_voltage",reference_b_v=reference,candidate_b_v=float(v[k]),a_v=cfg["a_v"],code=cfg["code"],
                    frequency_mhz=int(mhz[j]),fixed_resistance_ohm=50,curve=d["curve"],
                    outcomes=["P2 output increases","Net power entering the same two fixed-resistor neighborhoods decreases"],
                    design="Two voltages on each of two shared meshes, directly solved at 3.4, 3.5 and 3.6 GHz. At 3.6 GHz keep the same field boxes, orders, excitation, ports and copper, and check port flux. An unresolved or contradicted sign remains explicit.",
                    scope="One retimed high-tier state only. Neighborhood flux includes adjacent copper and dielectric loss."))
