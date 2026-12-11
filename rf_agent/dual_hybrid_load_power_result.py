"""Compare intact resistor-voltage estimates with independently solved, same-terminal power ports."""
import json

import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp, require_convergence, require_passive_reciprocal
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import branch_voltages, external_port_errors
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_stage_power import power_channels
from .native_field_storage import require_full_field_points


def read(path):
    return json.loads(path_for(path).read_bytes())


def terminal_contrast(middle, high):
    """Positive values denote higher dissipated or unobserved power in the high state."""
    keys = ("pair", "upper", "lower", "other", "direct_residual", "shift")
    diff = {key: high[key] - middle[key] for key in keys}
    separation = high["voltage_pair"] - middle["voltage_pair"]
    interval = [high["voltage_min"] - middle["voltage_max"], high["voltage_max"] - middle["voltage_min"]]
    np.testing.assert_allclose(diff["direct_residual"], diff["pair"] + diff["other"] - diff["shift"], rtol=0, atol=2e-12)
    sign_agrees = ((interval[0] > 0 and diff["pair"] > 0) or (interval[1] < 0 and diff["pair"] < 0))
    return dict(**diff, voltage_pair=separation, voltage_interval=interval, sign_agrees=bool(sign_agrees),
                substitution_sensitivity=abs(high["shift"]) + abs(middle["shift"]))


def verified_run(run, pins, plan_pin):
    gate, session, release = [read(run[key]) for key in ("readback", "log", "release")]
    if (not gate["pass"] or session["errors"] or not release["decision"].get("token")
        or release["decision"]["selected_action"] != "measure_" + run["kind"] + "_power"
        or plan_pin not in release["inputs"].values() or not release["released_at"] <= gate["checked_at"] <= session["solve_start"] <= session["solve_end"]
        or session["final_sha256"] != pins[run["project"]] or gate["presolve_sha256"] != pins[run["presolve"]]):
        raise ValueError("M4, disk readback and solve evidence disagree")
    require_convergence(path_for(run["convergence"]),target=.01,require_current=True)
    profile=path_for(run["profile"]).read_text(errors="replace")
    if "Discrete HFSS Frequency Sweep" not in profile or "Normal Completion" not in profile:
        raise ValueError("Missing completed frequency sweep")
    return gate, session, release


def field_losses(run, fields, grid, index, residual):
    freq = grid[index]
    raw = {}
    for key, by_freq in fields["integrals"].items():
        if str(freq) not in by_freq:
            continue
        filename = run["scalars"][f"{key}_{freq}.fld"]
        value = float(path_for(filename).read_text("ascii").splitlines()[-1])
        if not np.isfinite(value) or value != by_freq[str(freq)]:
            raise ValueError("Native scalar integral and recorded value differ")
        raw[key] = value
    rad = fields.get("radiation", {})
    radiation = None
    if rad and rad["values"].get("RadiatedPower"):
        multiplier = {"GHz":1000, "MHz":1, "Hz":1e-6}[rad["unit"]]
        native_freqs = np.asarray(rad["frequency"])*multiplier
        hits = np.flatnonzero(abs(native_freqs-freq)<1e-5)
        if len(hits)!=1:raise ValueError("Missing unique far-field frequency")
        j=int(hits[0]);v=rad["values"]
        if abs(v["IncidentPower"][j]-1)>1e-6 or abs(v["AcceptedPower"][j]-residual)>.002:
            raise ValueError("Radiation and port excitation differ")
        radiation = float(v["RadiatedPower"][j])
    metal=("AB","Ground","Island0","Island1")
    copper=sum(raw[k] for k in metal) if all(k in raw for k in metal) else None
    sheet=sum(raw[k] for k in ("LoadR0","LoadR1")) if all(k in raw for k in ("LoadR0","LoadR1")) else None
    return dict(integrals=raw,dielectric=raw.get("Substrate"),copper=copper,radiation=radiation,surface_pair=sheet,
                surface_pair_above_residual=sheet is not None and sheet>residual+1e-9)


def assess(case,parent):
    conf=case["details"];pins=case["file_sha256"];plan=read(conf["resistor_power_study"])
    q=plan["proposal"];grid=q["frequency_mhz"]
    if plan["case_id"]!=parent["id"] or q["test"]!="compare_intact_and_matched_resistor_readouts":
        raise ValueError("Different pre-registered diagnostic")
    runs={(r["arm"],r["kind"]):r for r in conf["native_runs"]}
    if len(conf["native_runs"])!=8 or len(runs)!=8 or len(q["states"])!=4:raise ValueError("Incomplete two-board comparison")
    control={r["arm"]:r for r in parent["details"]["native_runs"]}
    states=[];evidence=[]
    for item in q["states"]:
        name=item["arm"];a,b=(runs[name,k] for k in ("intact","probe"));source=control[name]
        if any(r["mode"]!=item["mode"] or r["level"]!=item["level"] for r in (a,b)):raise ValueError("State label differs")
        ag,alog,ar=verified_run(a,pins,pins[conf["resistor_power_study"]]);bg,_,br=verified_run(b,pins,pins[conf["resistor_power_study"]])
        snap=[path_for(r["presolve"]).read_bytes().decode("latin1") for r in (a,b)]
        require_full_field_points(snap[0],"LoadFields",grid)
        original,ports=native_board(path_for(a["full_snapshot"]).read_bytes().decode("latin1"))
        if any(native_board(raw)!=(original,ports) for raw in snap):raise ValueError("Copper or reference planes moved")
        g=read(a["control_gate"]);full=read(a["full_gate"]);cfg=read(a["configuration"])
        if (cfg["code"]!=q["code"] or cfg["r_ohm"]!=q["match_ohm"] or cfg["state_a"]!=12 or cfg["state_b"]!=(4.2 if item["level"]=="middle" else 6)
            or not g["pass"] or not full["pass"] or full["presolve_sha256"]!=pins[a["full_snapshot"]]
            or any(min(full["contact_faces"][k])<=0 for k in ("LoadR0","LoadR1","P1","P2"))
            or ar["mesh_sha256"]!=alog["mesh"] or ag["mesh"]!=alog["mesh"] or ar["mhz"]!=grid or bg["frequency_mhz"]!=grid
            or bg["adapt_mhz"]!=q["adapt_mhz"] or b["full_gate"]!=a["full_gate"] or bg["resolved_load_lines"]!=g["resolved_load_lines"]
            or sorted(bg["ports"])!=["P1","P2","P3","P4"]):
            raise ValueError("External contacts, branch lines, stored fields or mesh differ")
        if parent["file_sha256"][source["export"]]!=item["reference_sha256"] or item["reference_sha256"] not in ar["inputs"].values():
            raise ValueError("Wrong exact prior reference")
        m=direct_matrix(path_for(a["export"]),grid);ref=direct_matrix(path_for(source["export"]),grid)
        np.testing.assert_allclose(m,ref,rtol=0,atol=1e-6)
        old_grid=read(a["source_release"])["frequency_mhz"]
        old=direct_matrix(path_for(a["source_export"]),old_grid)
        for key in ("before","after"):np.testing.assert_allclose(direct_matrix(path_for(a[key]),old_grid),old,rtol=0,atol=1e-12)
        f,probe,plabel=read_snp(path_for(b["export"]),4);probe=np.asarray(probe)
        np.testing.assert_allclose(np.asarray(f)*1000,grid,rtol=0,atol=1e-6)
        require_passive_reciprocal(probe)
        if plabel!={i:"P"+str(i) for i in range(1,5)}:raise ValueError("Diagnostic port order mismatch")
        powers=power_channels(probe,m)
        ex=read(a["field_record"]);paths={k:path_for(v) for k,v in a["surfaces"].items()}
        if (not ex["finished"] or ex["errors"] or ex["arm"]!=name or ex["lines"]!=g["resolved_load_lines"] or ex["point_mhz"]!=grid
            or ex["sources"]!=[1,0] or ex["ref_ohm"]!=50 or set(ex["exports"])!=set(paths)):raise ValueError("Wrong intact excitation or field surfaces")
        for i,mhz in enumerate(grid):
            vals=[]
            for offset in (-.2,0,.2):
                up,lo,_=branch_voltages(paths,g,mhz,offset)
                vals.append([v["resistor"]["magnitude"]**2/(2*q["match_ohm"]) for v in (up,lo)])
            estimates=np.array(vals); totals=estimates.sum(axis=1)
            sample={k:float(v[i]) for k,v in powers.items()}
            loss=field_losses(a,ex,grid,i,sample["direct_residual"])
            states.append(dict(arm=name,mode=item["mode"],level=item["level"],mhz=mhz,**sample,
                voltage_upper=vals[1][0],voltage_lower=vals[1][1],voltage_pair=float(totals[1]),voltage_min=float(totals.min()),voltage_max=float(totals.max()),
                voltage_paths_w=vals,terminal_errors=external_port_errors(paths,ports,mhz,m[i]),
                max_external_complex_delta=float(abs(probe[i,:2,:2]-m[i]).max()),**loss))
        evidence.append(dict(arm=name,mode=item["mode"],level=item["level"],project=a["project"],s2p=a["export"],probe=b["project"],s4p=b["export"],fields=a["field_record"]))
    lookup={(r["mode"],r["level"],r["mhz"]):r for r in states}
    contrasts=[dict(mode=mode,mhz=f,**terminal_contrast(lookup[mode,"middle",f],lookup[mode,"high",f])) for mode in ("original","trial") for f in grid]
    return dict(case_id=case["id"],evidence=evidence,observed=dict(states=states,contrasts=contrasts,focus_mhz=q["focus_mhz"],frequency_mhz=grid))
