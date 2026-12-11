"""Compare two reduced circuit models and test sheet-based reconstructions on loaded HFSS runs."""
import json
import numpy as np
from hub.rag.corpus import check_native_runs, digest, path_for
from tools.hfss.hfss_evidence import read_snp, require_convergence
from .dual_hybrid_fixture import read_fixture
from .mxd_loads import fixture_response
from .sheet_reaction import field_state, score
from .surface_reaction import tangential_fields, surface_score


def read(name):
    return json.loads(path_for(name).read_bytes())


def replay(card):
    d = card["details"]
    spec = d["loaded_sheet_reaction"]
    protocol = read(spec["protocol"])
    surface_spec = read(spec["surface_protocol"])
    if digest(path_for(spec["protocol"])) != surface_spec["line_protocol_sha256"]:
        raise ValueError("Surface and line studies refer to different experiments")
    offsets = protocol["offset_y_mm"]
    ads = read(spec["ads_traces"])
    mhz = ads["mhz"]
    if mhz != [3400,3500,3600] or ads["codes"] != list(range(128)):
        raise ValueError("Different command or frequency table")
    idx = read(spec["bank_index"])
    if digest(path_for(idx["bank"])) != idx["grid_sha256"]:
        raise ValueError("Different device termination data")
    freq, fixture = read_fixture(path_for(spec["fixture"]))
    points = [list(np.rint(freq*1000).astype(int)).index(f) for f in mhz]
    control = spec["reference_runs"]
    check_native_runs(dict(native_runs=control, exports=[r["export"] for r in control],
                           project=control[0]["project"], log=control[0]["log"], files=d["files"]), 4)
    runs = {r["arm"]:r for r in [*control,*d["native_runs"]]}
    traces, models, fields, surfaces, evidence = {}, {}, {}, {}, []
    with np.load(path_for(idx["bank"]),allow_pickle=False) as bank:
        np.testing.assert_allclose(bank["frequency_ghz"],freq,atol=1e-9,rtol=0)
        volts = bank["bias_v"].tolist()
        for row in ads["rows"]:
            board, level = row["board"],row["level"]
            src = path_for(row["source"])
            if digest(src)!=row["ds_sha256"] or digest(src.parent/"generated.net")!=row["netlist_sha256"]:
                raise ValueError("Original ADS dataset or netlist changed")
            z = np.array(row["s21_ri"])
            if z.shape!=(128,3,2):
                raise ValueError("Incomplete exported ADS command bank")
            signals, codes = {}, (68,69)
            for code in codes:
                key = f"{board}/{level}/{code}"
                entry = spec["observations"][key]
                run = runs[entry["arm"]]
                cfg = read(run["configuration"])
                gate = read(run["readback"])
                if (cfg["code"] != code or cfg["state_a"] != volts[code] or cfg["la1_nh"] != row["l1_nh"]
                        or gate["control_pair"] != [volts[code], cfg["state_b"]] or not gate["pass"]
                        or cfg["state_b"] != (6.0 if level == "high" else 4.2)):
                    raise ValueError("Matched control differs from ADS and native readback")
                session = read(run["log"])
                if session["errors"] or session["final_sha256"] != digest(path_for(run["project"])):
                    raise ValueError("Native model differs from solved project")
                require_convergence(path_for(run["convergence"]),require_current=True)
                f, sm, ports = read_snp(path_for(run["export"]),2)
                if ports!={1:"P1",2:"P2"}:
                    raise ValueError("Unmatched port order")
                select = [list(np.rint(np.asarray(f)*1000).astype(int)).index(v) for v in mhz]
                signals[code]=np.asarray(sm)[select,1,0]
                evidence.append(dict(key=key,project=run["project"],export=run["export"]))
                if level == "high":
                    key2 = f"{board}/{code}"
                    x,y = [path_for(entry[k]) for k in ("receipt","transverse_receipt")]
                    p = protocol["sources"][key2]
                    if protocol["pins"][p["project"]] != digest(path_for(run["project"])):
                        raise ValueError("Saved field study uses another model")
                    state = field_state(path_for(run["project"]),x.parent/"adaptive.s2p",path_for(run["export"]),
                                        x,[path_for(k) for k in entry["passes"]],offsets)
                    fields[key2]=state
                    surfaces[key2]=tangential_fields(x,y,state)
            which_b = volts.index(cfg["state_b"])
            ga = bank["gamma_a"][list(codes)][:,points]
            gb = bank["gamma_a"][which_b,points]
            ten = fixture_response(fixture[points],freq[points],ga,gb,phase_l1_nh=row["l1_nh"],phase_l2_nh=.82)
            def step(a,b):
                return np.angle(b*a.conj(),deg=True).tolist()
            key=board+"/"+level
            traces[key]=step(signals[68],signals[69])
            sa=z[:,:,0]+1j*z[:,:,1]
            models[key]=dict(ads_deg=step(sa[68],sa[69]),fixture_deg=step(ten[0,:,1,0],ten[1,:,1,0]))
    if len(traces)!=4 or len(evidence)!=8 or len(fields)!=4:
        raise ValueError("Missing physical control")
    interventions = {}
    for a,b in protocol["code_pairs"]+protocol["inductance_pairs"]:
        line=score(fields[a],fields[b],offsets)
        face=surface_score(fields[a],fields[b],surfaces[a],surfaces[b],line)
        interventions[a+" -> "+b] = dict(line=line,surface=face)
    scores = {}
    for name in ("ads_deg","fixture_deg"):
        truth=np.array(list(traces.values()))
        predicted=np.array([models[k][name] for k in traces])
        reverse=truth<0
        scores[name] = dict(native_reverse_points=int(reverse.sum()),identified_reverse_points=int((reverse&(predicted<0)).sum()),
                            signed_matches=int((np.sign(truth)==np.sign(predicted)).sum()),cases=int(truth.size))
    qualified = {key:[name for name,data in result["surface"].items() if name != "terms"
                      and data["within_mesh_spread"][0][1] and data["within_mesh_spread"][1][0]]
                 for key,result in interventions.items()}
    return dict(case_id=card["id"],observed=dict(mhz=mhz,native_steps_deg=traces,
                calibration={k:s["calibration"] for k,s in fields.items()},model_checks=scores),
                prediction=dict(notice="电路级预测，未经 HFSS 验证",steps=models),
                diagnostic=dict(interventions=interventions,geometric_conventions_within_both_transmission_spreads=qualified),
                proposal=dict(action="require_per_intervention_complex_port_closure",
                    scope="Only the two-port Touchstone from solved boards establishes electrical performance. A sheet attribution is eligible for review only if it reproduces both complex transmissions within the observed pass spread on that same change. Reuses fields from both endpoints; this is a retrospective test, not a forecast of an unsolved design."),
                evidence=evidence)
