"""Compare a one- and two-section absorber on a common board at fixed external planes."""
import json

import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_loadfeed import sheet_rectangles
from .dual_hybrid_stage_power import read_lines
from .dual_hybrid_topology_steps import replay


def verify_geometry(reference, candidate, variant, width):
    single = variant == "wide_b_single"
    if not single and variant != "both_double":
        raise ValueError("Unknown B bridge comparison")
    if width not in (.8,1.4,2.0):
        raise ValueError("Unknown ADS middle-rung width")
    old, ports = native_board(reference)
    new, found = native_board(candidate)
    if ports != found or "AMiddle" not in old or "BMiddle" in old:
        raise ValueError("Wrong reference bridge or external port planes")
    expected = {key: dict(v) for key,v in old.items()}
    for name in ("Substrate","Air","Ground"):
        expected[name]["XSize"] += 12.5
    if not single:
        for name in ("BB","BT"):
            rail = expected[name]
            center = rail["YPosition"]+rail["YSize"]/2
            rail.update(XSize=rail["XSize"]+12.5,YPosition=center-1.35,YSize=2.7)
        for name in ("BInner","BOuter"):
            rung = expected[name]
            x = rung["XPosition"]+rung["XSize"]/2+(12.5 if name=="BOuter" else 0)
            rung.update(XSize=.4,XPosition=x-.2)
        orig = old["BOuter"]
        expected["BMiddle"] = dict(orig,XPosition=orig["XPosition"]+(orig["XSize"]-width)/2,XSize=width)
        for name in ("Island0","Island1","PadB0","PadB1","ViaB0","ViaB1","LoadFeedBT","LoadFeedBB"):
            expected[name]["XPosition"] += 12.5
    if set(new) != set(expected):
        raise ValueError("B comparison primitive inventory")
    for key, want in expected.items():
        if new[key].keys()!=want.keys() or any(abs(new[key][p]-v)>1e-7 for p,v in want.items()):
            raise ValueError("B comparison geometry: "+key)
    old_sheets, new_sheets = sheet_rectangles(reference),sheet_rectangles(candidate)
    if len(old_sheets)!=10 or old_sheets.keys()!=new_sheets.keys():
        raise ValueError("Released component or port sheet missing")
    for name,(axis,coords) in old_sheets.items():
        shift = 12.5 if not single and name.startswith(("LoadR","LoadB")) else 0.
        rect=np.array(coords)
        rect[0]+=shift
        if axis!=new_sheets[name][0] or not np.allclose(rect,new_sheets[name][1],rtol=0,atol=1e-7):
            raise ValueError("B comparison sheet: "+name)
        if name.startswith("Load"):
            required=("BoundType='Lumped RLC'",)
            p=np.array(read_lines(reference,name,required))
            p[[0,3]]+=shift
            if not np.allclose(p,read_lines(candidate,name,required),rtol=0,atol=1e-7):
                raise ValueError("B comparison current line: "+name)
    box=new["Substrate"]
    return dict(variant=variant,phase_rungs=3,absorber_rungs=2 if single else 3,center_width_mm=1.4,
                b_middle_width_mm=None if single else width,verified_primitives=len(new),fixed_external_ports=2,
                load_and_port_sheets=10,board_x_mm=[box["XPosition"],box["XPosition"]+box["XSize"]])


def propose(case):
    d=case["details"]
    study=json.loads(path_for(d["b_section_screen"]).read_bytes())
    original=json.loads(path_for(d["bias_plan"]).read_bytes())["proposal"]
    rows=study["rows"]
    if (original["codes"]!=[22,23] or original["l1_nh"]!=study["l1_nh"] or
            study["frequency_mhz"]!=list(range(3400,3601,4)) or
            study["frozen_codebank_sha256"] not in case["file_sha256"].values() or
            any(r[k] not in case["file_sha256"].values() for r in rows for k in ("dataset_sha256","netlist_sha256"))):
        raise ValueError("B bridge ADS sources or frozen controls differ")
    base,=(r for r in rows if r["b_middle_width_mm"] is None)
    count=base["original_frozen_rows"]["joint_points"]
    choices=[r for r in rows if r["b_middle_width_mm"] is not None and r["original_frozen_rows"]["joint_points"]>=count]
    best=max(choices,key=lambda r:r["power_bound"]["band_fixed_high_ceiling"])
    return dict(case_id=case["id"],observed=dict(editable_ads_cells=len(rows),frequency_points=len(study["frequency_mhz"])),
                evidence=[dict(dataset=d["ads_files"][r["cell"]]["dataset"],netlist=d["ads_files"][r["cell"]]["netlist"]) for r in rows],
                prediction=dict(notice=study["notice"],rows=[dict(cell=r["cell"],
                power_only_upper=r["power_bound"]["band_fixed_high_ceiling"],joint_points=r["original_frozen_rows"]["joint_points"]) for r in rows]),
                proposal={**original,"test":"both_double_matching_outline","control_cell":base["cell"],"candidate_cell":best["cell"],
                          "b_middle_width_mm":best["b_middle_width_mm"],"extra_board_length_mm":12.5,
                          "variants":["wide_b_single","both_double"]})


def assess(case):
    d=case["details"]
    q=json.loads(path_for(d["b_section_result"]).read_bytes())["proposal"]
    states={}
    sources=[]
    for variant,cell in zip(q["variants"],[q["control_cell"],q["candidate_cell"]],strict=True):
        runs=[r for r in d["native_runs"] if r["variant"]==variant]
        subset={**case,"details":{**d,"native_runs":runs}}
        states[variant]=replay(subset,proposal={**q,"cell":cell})
        for run in runs:
            gate=json.loads(path_for(run["readback"]).read_bytes())
            cfg=json.loads(path_for(run["configuration"]).read_bytes())
            test=verify_geometry(path_for(d["base_snapshots"][str(run["code"])]).read_text("latin1"),
                                 path_for(run["presolve"]).read_text("latin1"),variant,q["b_middle_width_mm"])
            if gate["topology"]!=test or cfg["variant"]!=variant or gate["job_ram_percent"]!=cfg["job_ram_percent"]:
                raise ValueError("B bridge same-session geometric or memory readback")
        sources+=states[variant]["evidence"]
    rows=[]
    for a,b in zip(*(states[v]["observed"]["rows"] for v in q["variants"]),strict=True):
        if a["mhz"]!=b["mhz"]:raise ValueError("Different direct frequencies")
        rows.append(dict(mhz=a["mhz"],control=a,double=b,power_change=[y-x for x,y in zip(a["power"],b["power"],strict=True)],
                         abs_step_reduction_deg=abs(a["signed_step_deg"])-abs(b["signed_step_deg"])))
    return dict(case_id=case["id"],proposal=q,evidence=sources,observed=dict(rows=rows,full_codebook_verified=False))
