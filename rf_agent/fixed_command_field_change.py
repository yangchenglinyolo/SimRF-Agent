"""Replay the high-tier 68-to-69 rotation at the output and along the interstage connection."""
import json
import re
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import complex_mesh, external_port_errors, integrate, unpack
from .hfss_basis_matrices import basis_matrices


def replay(case):
    spec=case["details"]["fixed_command_field_change"]
    runs={r["arm"]:r for r in case["details"]["native_runs"]}
    observed={};history={};evidence=[]
    base_geometry=None
    for key,r in spec["cases"].items():
        board,code=key.split("/")
        run=runs[r["arm"]]
        project=path_for(run["project"])
        raw=project.read_text("latin1")
        ref=native_board(raw)
        if base_geometry is not None and ref!=base_geometry:raise ValueError("Copper geometry or ports changed")
        base_geometry=ref
        boxes,ports=ref
        config=json.loads(path_for(r["configuration"]).read_bytes())
        if (config["state_a"]!={"68":6.9,"69":7.0}[code] or config["state_b"]!=6.
                or config["la1_nh"]!={"reference":2.2,"trial":1.5}[board] or config["code"]!=int(code)):
            raise ValueError("Unexpected historical physical command")
        for load in ("LoadA00","LoadA10"):
            block,=re.findall(r"\$begin '"+load+r"'(.*?)\$end '"+load+"'",raw,re.S)
            value,=re.findall(r"(?m)^\s*Inductance='([\d.]+)nH'\s*$",block)
            if abs(float(value)-config["la1_nh"]-.7)>1e-9:
                raise ValueError("Actual sheet inductance and package contribution disagree")
        f,s,names=read_snp(path_for(run["export"]),2)
        if f!=[3.5] or names!={1:"P1",2:"P2"}:raise ValueError("Unexpected adaptive terminal export")
        m=np.asarray(s)[0]
        f0,mat,roles=read_snp(path_for(r["solved_export"]),2)
        if roles!=names:raise ValueError("Port names changed")
        np.testing.assert_allclose(mat[f0.index(3.5)],m,rtol=0,atol=1e-9)
        ex=json.loads(path_for(r["receipt"]).read_bytes())
        if (not ex.get("finished") or ex.get("error") or ex["source_ports"]!=["P1","P2"] or
                ex["incident_w"]!=[1,0] or ex["phase_deg"]!=[0,0] or ex["ref_ohm"]!=50 or ex["mhz"]!=3500):
            raise ValueError("Different field excitation")
        files={k:path_for(v) for k,v in r["surfaces"].items()}
        errors=external_port_errors(files,ports,3500,m)
        xyz,j=complex_mesh(files,"CopperX",3500)
        track=xyz[:,:,[1,0,2]]
        inter=boxes["Interstage"];y=inter["YPosition"];width=inter["YSize"]
        cuts={}
        for frac in (.25,.5,.75):
            at=inter["XPosition"]+frac*inter["XSize"]
            for name,z in (("strip",boxes["AB"]["ZPosition"]),("ground",boxes["Substrate"]["ZPosition"])):
                mask=np.isclose(xyz[:,:,2],z,rtol=0,atol=1e-7).all(axis=1)
                mask&=(track[:,:,1].min(axis=1)<=at+1e-5)&(track[:,:,1].max(axis=1)>=at-1e-5)
                section=integrate(track[mask],j[mask],at,y,y+width)
                if abs(unpack(section["value"]))<=max(section["sided_difference"],1e-12):
                    raise ValueError("Unresolved phase on an interstage cut")
                cuts[f"{name}_{int(100*frac)}"]=dict(x_mm=at,**section)
        h=np.array([basis_matrices(path_for(p),"Adaptive_1 ",[3500000000],("P1","P2"),"None")[3500000000] for p in r["passes"]])
        if h.shape!=(3,2,2):raise ValueError("Missing native adaptive passes")
        np.testing.assert_allclose(h[-1],m,rtol=0,atol=1e-9)
        history[key]=h[:,1,0]
        observed[key]=dict(output=[m[1,0].real,m[1,0].imag],cuts=cuts,port_relative_errors=errors)
        evidence.append(dict(key=key,project=run["project"],export=run["export"],original=r["solved_project"],
                             original_export=r["solved_export"],fields=r["surfaces"],passes=r["passes"]))
    steps={};pass_steps={}
    for label in ("output",*observed["trial/68"]["cuts"]):
        steps[label]={}
        for board in ("reference","trial"):
            pair=[observed[board+"/"+c] for c in ("68","69")]
            a,b=[complex(*v["output"]) if label=="output" else unpack(v["cuts"][label]["value"]) for v in pair]
            steps[label][board]=float(np.angle(b*a.conjugate(),deg=True))
        steps[label]["change"]=(steps[label]["trial"]-steps[label]["reference"]+180)%360-180
    for board in ("reference","trial"):
        a,b=[history[board+"/"+c] for c in ("68","69")]
        pass_steps[board]=np.angle(b[:,None]*a.conj(),deg=True)
    intervals={b:[float(v.min()),float(v.max())] for b,v in pass_steps.items()}
    outer=steps["output"]["change"];mid=steps["strip_50"]["change"]
    remaining=(outer-mid+180)%360-180
    matched=bool(mid*outer>0 and abs(mid)>abs(remaining))
    return dict(case_id=case["id"],observed=dict(states=observed,steps=steps,output_pass_intervals_deg=intervals,
        port_minus_midpoint_deg=remaining,prediction_matches=matched),
        evidence=evidence,proposal=dict(action="review_A_side_load_and_coupler_before_changing_B" if matched else "check_the_B_side_and_interface_reference",
        scope="On these historical boards at 3.5 GHz the output reversal is tested at a fixed interstage current cut. A single-surface current is not a separated forward mode. The field phase has no independent mesh error bar."))
