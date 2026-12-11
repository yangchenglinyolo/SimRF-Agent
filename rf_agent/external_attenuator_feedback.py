"""Replay a measured two-port digital attenuator cascaded after a frozen native ADS phase trajectory."""
import json
from pathlib import Path
import zipfile

import numpy as np

from hub.rag.corpus import NOTICE,digest,path_for
from tools.hfss.hfss_evidence import read_snp
from .ads_board_replay import read_native
from .fixed_table_coverage_band import reference_paths,assess_frequency
from .same_phase_power import assess_bank

CASE_ID="dual35-method-qpc6614-external-attenuation"


def two_port_product(left,right):
    """Solve the two joined-port wave equations for separate P1 and P2 excitations."""
    shape=left.shape
    inner=np.zeros(shape,dtype=complex)
    inner[...,0,0]=1
    inner[...,1,1]=1
    inner[...,0,1]=-right[...,0,0]
    inner[...,1,0]=-left[...,1,1]
    drive=np.zeros_like(inner)
    drive[...,0,1]=right[...,0,1]
    drive[...,1,0]=left[...,1,0]
    waves=np.linalg.solve(inner,drive)
    result=np.zeros_like(inner)
    result[...,0,:]=left[...,0,1,None]*waves[...,0,:]
    result[...,1,:]=right[...,1,0,None]*waves[...,1,:]
    result[...,0,0]+=left[...,0,0]
    result[...,1,1]+=right[...,1,1]
    return result


def replay(card,opts=None):
    conf=card["details"]["external_attenuator"]
    def load(ref):return json.loads(path_for(ref).read_bytes())
    def check(ref,sha):
        if digest(path_for(ref))!=sha:raise ValueError("Changed attenuator experiment source "+ref)
    manifest=load(conf["manifest"]);frozen=load(conf["freeze"]);release=load(conf["release"])
    check(conf["freeze"],manifest["frozen"]["sha256"]);check(conf["release"],manifest["release"]["sha256"])
    if (manifest["notice"]!=NOTICE or manifest["native_ads_sweeps"]!=3 or manifest["hfss_runs"]!=0
            or frozen["control_selection_mhz"]!=[3500] or release["decision"]["hfss_budget"]!=0
            or release["decision"]["status"]!="validated" or release["cases"]!=frozen["cases"]):
        raise ValueError("Incorrect native digital attenuation protocol")
    parent=conf["parent"]
    for name,field in (("bank","ps_bank"),("high_ds","ps_high_ds"),("high_net","ps_high_net"),
                       ("board","board"),("s6p","s6p"),("frozen","frozen")):
        check(parent[name],manifest["original"][field]["sha256"])
    bank=path_for(parent["bank"])
    old=read_native(bank,[path_for(parent["low_ds"]),path_for(parent["high_ds"])])
    with np.load(bank,allow_pickle=False) as raw,np.load(path_for(parent["frozen"]),allow_pickle=False) as commands:
        a,b=raw["a_v"][1],raw["b_v"][1]
        np.testing.assert_array_equal(a,commands["a_v"][1]);np.testing.assert_array_equal(b,commands["b_v"][1])
        board=raw["matrices"][1];freq=raw["frequency_ghz"]
    mhz=np.rint(freq*1000).astype(int).tolist()
    if mhz!=list(range(3400,3601,2)):raise ValueError("Wrong native frequency grid")
    parent_net=path_for(parent["high_net"]).read_text(encoding="utf8")
    raw_states={};matrices={}
    check(conf["vendor_zip"],frozen["archive"]["sha256"])
    with zipfile.ZipFile(path_for(conf["vendor_zip"])) as archive:
        for key,v in conf["states"].items():
            row=manifest["states"][key];choice=frozen["states"][key]
            for prop,field in (("ds","dataset"),("net","netlist"),("bank","bank"),("part","part"),("log","log")):
                check(v[prop],row[field]["sha256"])
            check(v["frozen_net"],choice["netlist"]["sha256"])
            part=path_for(v["part"])
            if part.read_bytes()!=archive.read(choice["archive_member"]):raise ValueError("Manufacturer S2P differs")
            # The only netlist change is moving external P2 after this exact measured two-port.
            s=path_for(v["net"]).read_text(encoding="utf8")
            parts=[l for l in s.splitlines() if l.startswith("S2P:OutputDSA ")]
            if (s!=path_for(v["frozen_net"]).read_text(encoding="utf8") or len(parts)!=1
                    or not parts[0].startswith("S2P:OutputDSA  BEXT DSARFOUT 0 File=")
                    or ('File="'+choice["data_file"]["path"]+'"') not in parts[0]):
                raise ValueError("Different external reference plane or package state")
            restored=s.replace(parts[0]+"\n","").replace("Port:P2  DSARFOUT 0","Port:P2  BEXT 0")
            if restored!=parent_net:raise ValueError("Original frozen phase net changed")
            with np.load(path_for(v["bank"]),allow_pickle=False) as raw:
                np.testing.assert_array_equal(a,raw["a_v"]);np.testing.assert_array_equal(b,raw["b_v"])
                np.testing.assert_array_equal(freq,raw["frequency_ghz"]);matrix=raw["matrices"]
            grid,device,_=read_snp(part,2);device=np.array(device)
            if grid[0]>freq[0] or grid[-1]<freq[-1]:raise ValueError("Vendor model does not cover band")
            right=np.stack([np.interp(freq,grid,col) for col in device.reshape(-1,4).T],axis=-1).reshape(-1,2,2)
            error=float(abs(two_port_product(board,right)-matrix).max())
            if error>2e-7:raise ValueError("Native ADS differs from the two-port wave solution")
            db=choice["setting_db"]
            raw_states[key]=dict(programmed_db=db,serial_D5_to_D0=format(63-round(2*db),"06b"),
                    evb_center_s21_db=float(20*np.log10(abs(right[50,1,0]))),max_complex_difference=error,
                    power_ratio_min=float((abs(matrix[...,1,0])**2).min()),power_ratio_max=float((abs(matrix[...,1,0])**2).max()),
                    dataset=v["ds"],netlist=v["net"],vendor_s2p=v["part"])
            matrices[key]=matrix
    results={}
    high=manifest["reference_high"]
    for low,cfg in conf["pairs"].items():
        ref=manifest["pairs"][low];check(cfg["report"],ref["report"]["sha256"])
        pbank=path_for(cfg["pair_bank"])
        with np.load(pbank,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["matrices"],np.stack([matrices[low],matrices[high]]))
            np.testing.assert_array_equal(data["frequency_ghz"],freq)
        n=read_native(pbank,[path_for(conf["states"][k]["ds"]) for k in (low,high)])
        full=load(cfg["report"])
        z=np.stack([matrices[low][...,1,0],matrices[high][...,1,0]])
        refdata={("C",t,c,f):z[t,c,j] for t in (0,1) for c in range(128) for j,f in enumerate(mhz)}
        references=reference_paths(refdata,mhz,"published_QPC_native_state")
        exact=assess_bank(z,mhz)
        step=np.angle(z[:,1:]*z[:,:-1].conj(),deg=True)
        power=abs(z)**2
        passed=0
        for j,r in enumerate(full["rows"]):
            f=mhz[j];_,common=assess_frequency([dict(enumerate(z[t,:,j])) for t in (0,1)],references["C",f])
            if f!=r["mhz"] or not common["exact"]:raise ValueError("Incomplete shared phase reference")
            peak=abs(step[:,:,j]).max(axis=1);small=step[:,:,j].min(axis=1);p=power[:,:,j]
            np.testing.assert_allclose([common["span_deg"],*peak,*small,*p.min(axis=1),*p.max(axis=1),exact["by_frequency"][j]["worst"]["difference"]],
                         [r["common_deg"],*r["peak_steps_deg"],*r["min_steps_deg"],*r["power_min"],*r["power_max"],r["exact_same_phase"]["difference"]],atol=2e-9,rtol=0)
            passed+=int(common["span_deg"]>=380 and peak.max()<=8 and small.min()>0)
        if passed!=ref["phase_380_ordered_step8"] or abs(exact["global_exact_minimum"]-ref["same_phase_min"]["difference"])>1e-12:
            raise ValueError("Fixed QPC pair result differs")
        results[low]=dict(native=n,exact_worst=exact["worst"],all_phases_distinguishable_count=sum(r["worst"]["difference"]>0 for r in exact["by_frequency"]),
                         ordered_380_step8_count=passed,min_common_deg=ref["min_common_deg"],power_min=ref["min_power"],power_max=ref["max_power"],
                         reference_high=high,all_rows=cfg["report"])
        if opts is not None:
            results[low]["same_phase_power"]=exact if not opts else assess_bank(z,mhz,opts)
    return dict(case_id=card["id"],observed=dict(notice=NOTICE,reference=manifest["hardware_scope"],original_native_parent=old,
               model=parent["board"],s6p=parent["s6p"],states=raw_states,pairs=results),evidence=card["details"]["files"])
