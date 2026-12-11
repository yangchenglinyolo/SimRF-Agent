"""Compare actual copper dimensions and matched six-port data for both hybrids."""
import re
from pathlib import Path
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _read, fixture_metrics


def boxes(text):
    """Read the native primitive parameters that remain in AEDT's Boolean history."""
    objects={}
    for part in text.split("$begin 'GeometryPart'")[1:]:
        part=part.split("$end 'GeometryPart'",1)[0]
        name=re.search(r"^\s*Name='([^']+)'",part,re.M)
        params=re.search(r"\$begin 'BoxParameters'(.*?)\$end 'BoxParameters'",part,re.S)
        if name and params:
            values=re.findall(r"([XYZ](?:Position|Size))='([-+.\deE]+)mm'",params[1])
            if len(values)==6:objects[name[1]]={k:float(v) for k,v in values}
    return objects


def stage_copper(path):
    """Read all four widths from primitive history, keeping the centerlines in the geometry comparison."""
    geometry=boxes(path_for(path).read_text(encoding="ascii",errors="replace"))
    if len(geometry)<20:
        raise ValueError("Incomplete copper and dielectric primitive history")
    widths=[]
    for name in ("AInner","AOuter","BInner","BOuter"):
        block=geometry[name]
        width=block.pop("XSize"); widths.append(width)
        block["center_x"]=round(block.pop("XPosition")+width/2,8)
    if widths[0]!=widths[1] or widths[2]!=widths[3]:
        raise ValueError("Inner and outer linewidths must agree within each bridge")
    return [widths[0],widths[2]],geometry


def vertical_copper(path):
    widths, geometry = stage_copper(path)
    if len(set(widths))!=1:
        raise ValueError("Expected four identical vertical widths")
    return widths[0],geometry


def stage_width_feedback(case):
    """Separate the two stage-width effects in a measured two-by-two comparison."""
    import json
    from .dual_hybrid import NOTICE
    details=case["details"]
    manifest=details["stage_width_study"]
    if manifest not in case["file_sha256"]:
        raise ValueError("Missing the two ADS intervention definitions")
    plan=json.loads(path_for(manifest).read_bytes())
    wanted={(1.5,1.7),(1.7,1.5)}
    if {tuple(row["widths"]) for row in plan["mixed"]}!=wanted or any(
        case["file_sha256"].get(row["dataset"])!=row["sha256"] for row in plan["mixed"]
    ):
        raise ValueError("Both single-stage widths must have an independently run ADS dataset")
    measured={}; solids=None; evidence=[]
    for run in details["native_runs"]:
        state, gate, freq, s, ev=_read(case,run,6)
        widths, geometry=stage_copper(Path(run["project"]).with_name("presolve.aedt").as_posix())
        expected=state.get("stage_width_mm",[state.get("vertical_width_mm",1.7)]*2)
        if widths!=expected or (solids is not None and geometry!=solids) or tuple(widths) in measured:
            raise ValueError("Repeated stage pair or another copper dimension changed")
        solids=geometry
        observed=gate.get("vertical_width_readback_mm")
        if (widths[0]!=widths[1] and observed is None) or (observed is not None and
                not np.allclose(observed,np.repeat(widths,2),rtol=0,atol=1e-7)):
            raise ValueError("Stage-specific width readback differs")
        if widths[0]!=widths[1]:
            release=details.get("stage_width_release")
            if release not in case["file_sha256"]:
                raise ValueError("Split-stage native run is missing its M3 proposal")
            proposal=json.loads(path_for(release).read_bytes())["proposal"]
            if proposal["test"]!="split_vertical_width_by_bridge" or proposal["mixed"]!=plan["mixed"]:
                raise ValueError("Different mixed-stage experiment")
            declared,=[r for r in plan["mixed"] if r["key"]==run["arm"]]
            token=Path(run["project"]).with_name("release.json").as_posix()
            inputs=json.loads(path_for(token).read_bytes())["inputs"]
            if (state["parent"]!=proposal["control"] or declared["widths"]!=widths or
                {case["file_sha256"][release],declared["sha256"]}-set(inputs.values())):
                raise ValueError("M4 did not release this specific stage width and dataset")
        stages=[]
        for excitation,ports in ((0,(2,3)),(1,(4,5))):
            u,v=s[:,ports[0],excitation],s[:,ports[1],excitation]
            balance=abs(20*np.log10(abs(u/v)))
            quad=abs(np.angle(-1j*u/v,deg=True))
            power=abs((u+1j*v)/np.sqrt(2))**2
            stages.append(dict(max_imbalance_db=float(balance.max()),max_phase_error_deg=float(quad.max()),
                               minimum_wanted_power=float(power.min()),phase_error_peak_ghz=float(freq[quad.argmax()])))
        measured[tuple(widths)]=dict(arm=run["arm"],widths=widths,stage=stages,**fixture_metrics(s))
        evidence.append(ev)
    base={(1.7,1.7),(1.5,1.5)}
    if set(measured) not in (base,base|wanted):
        raise ValueError("The reference pair or a single-stage intervention is missing")
    result=dict(case_id=case["id"],observed=dict(fixtures=list(measured.values())),evidence=evidence)
    if set(measured)==base:
        result["proposal"]=dict(status="candidate",notice=NOTICE,test="split_vertical_width_by_bridge",
                                control=measured[(1.7,1.7)]["arm"],both=measured[(1.5,1.5)]["arm"],mixed=plan["mixed"],
                                criterion="Improve full-band worst quadrature while preserving worst balance and wanted power relative to the original width. Report each stage independently.")
    else:
        control=measured[(1.7,1.7)]
        result["observed"]["improved_all"]=[measured[w]["arm"] for w in sorted(wanted) if
            measured[w]["worst_quad_error_deg"]<control["worst_quad_error_deg"] and
            measured[w]["worst_balance_db"]<=control["worst_balance_db"] and
            measured[w]["worst_wanted_power"]>=control["worst_wanted_power"]]
    return result


def stage_loaded_feedback(case):
    """Attribute external transfer to the bridge intervention with the diode loads held fixed."""
    import json
    from .dual_hybrid_devices import _loaded
    from .dual_hybrid import NOTICE
    details=case["details"]; pins=case["file_sha256"]
    plan=json.loads(path_for(details["stage_loaded_study"]).read_bytes())
    if (pins.get(plan["fixture"])!=plan["fixture_sha256"] or any(
            pins.get(r["dataset"])!=r["sha256"] for r in plan["variants"])):
        raise ValueError("Missing actual four-fixture outcome or a fixed-load ADS model")
    fixture=json.loads(path_for(plan["fixture"]).read_bytes())
    fixtures={r["arm"]:r["widths"] for r in fixture["observed"]["fixtures"]}
    if fixture["case_id"]!="dual35-stage-width-direct" or len(fixtures)!=4:
        raise ValueError("First verify the four independent matched fixtures")
    native={}; by_bias={}; boards=[]; evidence=[]
    for run in details["native_runs"]:
        state,gate,f,s,ev=_read(case,run,2)
        row=_loaded(case,run)
        widths,board=stage_copper(Path(run["project"]).with_name("presolve.aedt").as_posix())
        configured=state.get("stage_width_mm",[state.get("vertical_width_mm",1.7)]*2)
        if widths!=configured or (boards and boards[0]!=board):
            raise ValueError("Another board dimension or the configured stage width differs")
        boards.append(board)
        a,b=row["control"]
        if a!=12 or b not in (0.5,6.) or row["fixed"]!=[50,2.2,4.7,1.2]:
            raise ValueError("Incorrect fixed high or low bias control")
        control=[row[k] for k in ("part","sources","source_kind","curve_sha256","boundary_loads")]
        if by_bias.setdefault(b,control)!=control:
            raise ValueError("The fixed-load model changed across width interventions")
        if widths[0]!=widths[1]:
            chosen,=[z for z in plan["variants"] if z["key"]==run["arm"]]
            if fixtures[state["fixture_parent"]]!=widths or chosen["widths"]!=widths:
                raise ValueError("Loaded geometry and bare matched fixture differ")
            token=Path(run["project"]).with_name("release.json").as_posix()
            inputs=json.loads(path_for(token).read_bytes())["inputs"]
            if {pins[details["stage_loaded_release"]],chosen["sha256"]}-set(inputs.values()):
                raise ValueError("Different fixed-bias M4 release")
        key=(b,*widths)
        if key in native:raise ValueError("Duplicate physical control")
        native[key]=(run["arm"],abs(s[:,1,0])**2,np.angle(s[:,1,0],deg=True),abs(s[:,0,0])**2)
        evidence.append(ev)
    diagonal={(b,w,w) for b in by_bias for w in (1.5,1.7)}
    all_states={(b,a,c) for b in by_bias for a in (1.5,1.7) for c in (1.5,1.7)}
    if set(by_bias)!={.5,6.} or set(native) not in (diagonal,all_states):
        raise ValueError("Missing a registered native control")
    arr=[]
    for (b,a,c),(arm,power,phase,reflection) in native.items():
        residual=1-power-reflection
        if residual.min() < -1e-6:
            raise ValueError("Matched two-port power budget is non-passive")
        arr.append(dict(arm=arm,bias_b_v=b,widths=[a,c],center_power=float(power[100]),
                        center_phase_deg=float(phase[100]),edge_power=[float(power[0]),float(power[-1])],
                        minimum_power=float(power.min()),minimum_ghz=float(f[power.argmin()]),
                        max_low_target_error=float(abs(power-.1).max()) if b==.5 else None))
        if set(native)==all_states:
            arr[-1]["upper_edge_budget"]=dict(transmitted=float(power[-1]),reflected=float(reflection[-1]),
                dissipated_or_radiated=float(residual[-1]),output_per_accepted=float(power[-1]/(1-reflection[-1])))
    result=dict(case_id=case["id"],evidence=evidence,observed=dict(states=arr))
    if set(native)==diagonal:
        result["proposal"]=dict(status="candidate",notice=NOTICE,test="load_one_bridge_width",variants=plan["variants"],
            criterion="Use the fixed 12 V phase bias and both original absorber biases. Compare the full-band minimum at high and worst 0.1 target error at low. Resolve changes at the upper edge by a four-corner contrast.")
    else:
        contrast=[]; budgets=[]
        for b in sorted(by_bias):
            base=native[(b,1.7,1.7)][1];only_a=native[(b,1.5,1.7)][1];only_b=native[(b,1.7,1.5)][1]
            both=native[(b,1.5,1.5)][1]
            for i in (0,100,200):
                contrast.append(dict(bias_b_v=b,ghz=float(f[i]),a_only=float(only_a[i]-base[i]),
                    b_only=float(only_b[i]-base[i]),both=float(both[i]-base[i]),
                    interaction=float(both[i]-only_a[i]-only_b[i]+base[i])))
            four=[native[(b,*widths)] for widths in ((1.7,1.7),(1.5,1.7),(1.7,1.5),(1.5,1.5))]
            tx=np.array([v[1][-1] for v in four])
            refl=np.array([v[3][-1] for v in four])
            parts=np.stack((tx,refl,1-tx-refl),axis=1)
            effect=parts[3]-parts[1]-parts[2]+parts[0]
            if abs(effect.sum())>1e-10:raise ValueError("Four-geometry power balance failed")
            budgets.append(dict(bias_b_v=b,ghz=float(f[-1]),transmitted=float(effect[0]),
                                reflected=float(effect[1]),dissipated_or_radiated=float(effect[2])))
        result["observed"]["contrasts"]=contrast
        result["observed"]["upper_edge_budget_interaction"]=budgets
    return result


def from_case(case):
    meta=case["details"]["vertical_linewidth"]
    states=[]; evidence=[]; solids=[]
    for run in case["details"]["native_runs"]:
        state, gate, f, matrix, ev = _read(case,run,6)
        path=Path(run["project"]).with_name("presolve.aedt").as_posix()
        width,copper=vertical_copper(path)
        widths=gate.get("vertical_width_readback_mm",[width]*4)
        if len(widths)!=4 or not np.allclose(widths,width,rtol=0,atol=1e-7) or not np.isclose(width,state.get("vertical_width_mm",1.7)):
            raise ValueError("As-built and configured vertical arm widths disagree")
        solids.append(copper)
        pairs=np.stack([matrix[:,2:4,0],matrix[:,4:6,1]],axis=1)
        ratio=pairs[:,:,0]/pairs[:,:,1]
        err=abs(np.angle(-1j*ratio,deg=True));i,j=np.unravel_index(np.argmax(err),err.shape)
        states.append(dict(arm=run["arm"],width_mm=width,**fixture_metrics(matrix),
                           worst_quad_ghz=float(f[i]),limiting_bridge=["A","B"][j]))
        evidence.append(ev)
    if (len(states)!=2 or solids[0]!=solids[1] or states[0]["arm"]!=meta["parent"]
            or states[1]["arm"]!=meta["candidate"] or states[0]["width_mm"]==states[1]["width_mm"]):
        raise ValueError("Expected an otherwise identical two-bridge geometry pair")
    old,new=states
    promote=(new["worst_quad_error_deg"]<old["worst_quad_error_deg"] and new["worst_balance_db"]<=old["worst_balance_db"]
             and new["worst_wanted_power"]>=old["worst_wanted_power"])
    return dict(case_id=case["id"],observed=dict(fixtures=states,promote=promote),evidence=evidence,
                definition="Worst values over both matched bridges on the common 201-point grid. Quadrature target +90 degrees.")
