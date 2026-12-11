"""Compare two adjacent commands on fixed CAD sections of solved dual hybrids."""
import json
import numpy as np

from hub.rag.corpus import path_for
from . import dual_hybrid_topology_steps
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import complex_mesh, external_port_errors, integrate, relative, unpack
from .dual_hybrid_point_audit import direct_matrix
from .native_adaptive_history import verified_history, last_pass_comparison, check_solver_matrices
from tools.hfss.job_memory import solved_resources


def sections(boxes):
    """Line-normal axes and cut windows in millimetres, read from saved primitive history."""
    items = []
    for name in ("AOuter", "AMiddle", "AInner", "BInner", "BOuter", "InputFeedA", "InputFeedB", "Interstage"):
        items.append((name, name, "X" if name == "Interstage" else "Y", 0.5))
    for rail in ("AT", "AB", "BT", "BB"):
        for fraction in ((0.25, 0.75) if rail.startswith("A") else (0.5,)):
            items.append((f"{rail}_{int(fraction * 100)}", rail, "X", fraction))
    result = {}
    for label, body, axis, fraction in items:
        box = boxes[body]
        span_axis = "Y" if axis == "X" else "X"
        start = box[span_axis+"Position"]
        result[label] = dict(axis=axis, at=box[axis+"Position"] + fraction*box[axis+"Size"],
                             start=start, end=start+box[span_axis+"Size"])
    return result


def surface_state(paths, native, matrix, mhz):
    boxes, ports = native_board(native)
    errors = external_port_errors(paths, ports, mhz, matrix)
    cuts = sections(boxes)
    currents = {label: {} for label in cuts}
    coords = None
    for axis in ("X", "Y"):
        xyz, data = complex_mesh(paths, "Copper"+axis, mhz)
        if coords is not None and not np.array_equal(xyz, coords):
            raise ValueError("Components occupy different surface meshes")
        coords = xyz
        select = {layer: np.isclose(xyz[:, :, 2], z, atol=1e-7, rtol=0).all(axis=1)
                  for layer, z in (("signal", boxes["AB"]["ZPosition"]), ("ground", boxes["Substrate"]["ZPosition"]))}
        if not np.all(select["signal"] ^ select["ground"]) or not all(m.any() for m in select.values()):
            raise ValueError("Expected strip underside and ground upper surface")
        for label, segment in cuts.items():
            if segment["axis"] != axis:
                continue
            track = xyz[:, :, [1, 0, 2]] if axis == "X" else xyz
            at, lo, hi = (segment[k] for k in ("at", "start", "end"))
            # Restrict to intersecting triangles before evaluating both sides of the cut.
            mask = ((track[:, :, 1].min(axis=1) <= at+1e-5) & (track[:, :, 1].max(axis=1) >= at-1e-5)
                    & (track[:, :, 0].min(axis=1) <= hi) & (track[:, :, 0].max(axis=1) >= lo))
            for layer, plane in select.items():
                sel = plane & mask
                currents[label][layer] = integrate(track[sel], data[sel], at, lo, hi)
    return dict(port_relative_complex_errors=errors, cuts=cuts, currents=currents)


def replay(case, parent):
    plan_key = "field_l1_trial" if "field_l1_trial" in parent["details"] else "seven_topology_probe"
    prior = dual_hybrid_topology_steps.replay(parent, plan_key)
    plan = prior["proposal"]
    mhz = plan["adapt_mhz"]
    entries = case["details"]["adjacent_field_exports"]
    codes = plan["codes"]
    if set(entries) != {str(c) for c in codes}:
        raise ValueError("Missing native field sources")
    states = []
    refs = []
    histories = []
    for code in codes:
        run, = (v for v in parent["details"]["native_runs"] if v["code"] == code)
        fields = entries[str(code)]
        meta = json.loads(path_for(fields["receipt"]).read_bytes())
        if (meta.get("error") or not meta.get("finished") or meta["key"] != run["arm"]
                or meta["mhz"] != mhz or meta["solution"] != "Setup1 : LastAdaptive"
                or meta["ref_ohm"] != 50 or meta["incident_w"] != [1,0] or meta["phase_deg"] != [0,0]
                or meta["ports"] != ["P1","P2"] or meta["source_ports"] != meta["ports"]
                or fields["project_sha256"] != parent["file_sha256"][run["project"]]
                or set(meta["exports"]) != set(fields["surfaces"])):
            raise ValueError("Field source or drive differs from released adjacent pair")
        adaptive = direct_matrix(path_for(fields["adaptive"]), [mhz])[0]
        sweep = direct_matrix(path_for(run["export"]), plan["direct_mhz"])[plan["direct_mhz"].index(mhz)]
        disagreement = float(np.max(abs(adaptive-sweep)))
        if disagreement > 1e-9:
            raise ValueError("Adaptive fields correspond to a different network response")
        paths = {name.replace(".aedtplt", f"_{mhz}.aedtplt"): path_for(path)
                 for name, path in fields["surfaces"].items()}
        state = surface_state(paths, path_for(run["presolve"]).read_text("latin1"), adaptive, mhz)
        zin = 50*(1+adaptive[0,0])/(1-adaptive[0,0])
        state.update(code=code, adaptive_sweep_max_delta=disagreement, zin_ohm=[float(zin.real),float(zin.imag)])
        states.append(state)
        refs.append(dict(code=code, project=run["project"], export=run["export"], adaptive=fields["adaptive"],
                         field_receipt=fields["receipt"], surfaces=fields["surfaces"]))
        if "passes" in fields:
            histories.append(verified_history(path_for(fields["passes"]),path_for(run["convergence"]),adaptive,mhz/1000))
            refs[-1]["native_pass_report"]=fields["passes"]
            if "solver_matrices" in fields:
                paths=[path_for(p) for p in fields["solver_matrices"]]
                states[-1]["max_solver_report_delta"]=check_solver_matrices(paths,histories[-1],mhz/1000)
                refs[-1]["solver_matrices"]=fields["solver_matrices"]
    if states[0]["cuts"] != states[1]["cuts"]:
        raise ValueError("The compared cuts differ")
    changes = {}
    for name in states[0]["cuts"]:
        changes[name] = {}
        for layer in ("signal", "ground"):
            samples = [s["currents"][name][layer] for s in states]
            a, b = [unpack(r["value"]) for r in samples]
            comparison = relative(b, a, tuple(r["sided_difference"] for r in samples[::-1]))
            changes[name][layer] = dict(**comparison, complex_delta_A=float(abs(b-a)))
    observed=dict(mhz=mhz, states=states, changes=changes,
                  signed_output_step_deg=next(r["signed_step_deg"] for r in prior["observed"]["rows"] if r["mhz"]==mhz))
    if histories:
        if len(histories)!=len(codes):
            raise ValueError("Both adjacent codes need a pass-indexed complex report")
        observed["last_three_pairings_deg"]=last_pass_comparison(*histories).tolist()
    return dict(case_id=case["id"], observed=observed,
                evidence=refs, hypothesis_scope="Matched P1-driven fields on the facing copper surfaces, independently adapted meshes.")


def compare_fields(before, after):
    """Keep cut orientation fixed between designs, including phase differences across the wrap."""
    a,b = before["observed"],after["observed"]
    if (a["mhz"]!=b["mhz"] or [s["code"] for s in a["states"]]!=[s["code"] for s in b["states"]]
            or a["states"][0]["cuts"]!=b["states"][0]["cuts"]):
        raise ValueError("Changed frequency, voltage command labels or physical projection windows")
    regions={}
    for name in a["changes"]:
        regions[name]={}
        for layer in ("signal","ground"):
            left=a["changes"][name][layer]["phase_deg"]
            right=b["changes"][name][layer]["phase_deg"]
            delta=None if left is None or right is None else (right-left+180)%360-180
            regions[name][layer]=dict(before_deg=left,after_deg=right,change_deg=delta)
    return dict(mhz=a["mhz"],regions=regions,before_output_step_deg=a["signed_output_step_deg"],
                after_output_step_deg=b["signed_output_step_deg"],reference_evidence=before["evidence"])


def propose_inductance(case, field_case, parent):
    """Select the local A-side trial while preserving the previous whole-table screen count."""
    fields = replay(field_case, parent)
    d = case["details"]
    screen = json.loads(path_for(d["field_l1_screen"]).read_bytes())
    plan = dual_hybrid_topology_steps.replay(parent)["proposal"]
    if (plan["codes"] != [22,23] or len(screen["fixed_a_v"]) != 128 or screen["fixed_a_v"][22:24] != plan["a_v"]
            or screen["b_v"][1] != plan["b_v"] or screen["band_mhz"] != list(range(3400,3601,4))
            or any(screen[k] not in case["file_sha256"].values() for k in ("dataset_sha256","netlist_sha256","parent_table_sha256"))):
        raise ValueError("The circuit screen differs from the measured command table")
    base, = (r for r in screen["rows"] if r["l1_nh"] == plan["l1_nh"])
    changes = fields["observed"]["changes"]
    inter = changes["Interstage"]["signal"]["phase_deg"]
    in_feed = changes["InputFeedA"]["signal"]["phase_deg"]
    out_feed = changes["InputFeedB"]["signal"]["phase_deg"]
    def distance(a, b):
        return abs((a-b+180) % 360-180)
    if distance(inter, out_feed) >= distance(inter, in_feed):
        raise ValueError("Interstage rotation does not localize this experiment upstream")
    options = [r for r in screen["rows"] if r["l1_nh"] != plan["l1_nh"]
               and r["full_table"]["joint_points"] >= base["full_table"]["joint_points"]
               and r["full_table"]["minimum_common_deg"] >= 380
               and abs(r["focus_steps_deg"][0]) < abs(base["focus_steps_deg"][0])]
    if not options:
        raise ValueError("No A-side inductance candidate satisfies the registered screening conditions")
    best = min(options, key=lambda r: (abs(r["focus_steps_deg"][0]), r["full_table"]["peak_step_deg"]))
    return dict(case_id=case["id"], evidence=fields["evidence"],
                observed=dict(edge_step_deg=fields["observed"]["signed_output_step_deg"], input_current_step_deg=in_feed,
                              interstage_current_step_deg=inter, output_current_step_deg=out_feed),
                prediction=dict(notice=screen["notice"],signed_edge_deg=best["focus_steps_deg"][0],
                                passing_frequency_count=best["full_table"]["joint_points"]),
                proposal={**plan,"test":"change_first_A_series_inductance","baseline_nh":plan["l1_nh"],
                          "l1_nh":best["l1_nh"],"parent_arms":[r["arm"] for r in sorted(parent["details"]["native_runs"],key=lambda r:r["code"])]})


def assess_inductance(case, parent):
    before = dual_hybrid_topology_steps.replay(parent, include_balance=True)
    after = dual_hybrid_topology_steps.replay(case, "field_l1_trial", include_balance=True)
    plan = after["proposal"]
    base_plan = before["proposal"]
    delta = plan["l1_nh"]-base_plan["l1_nh"]
    if (plan["test"] != "change_first_A_series_inductance" or plan["baseline_nh"] != base_plan["l1_nh"] or not delta
            or any(plan[k] != base_plan[k] for k in ("codes","a_v","b_v","cell","adapt_mhz","max_delta_s","direct_mhz","limit_deg"))):
        raise ValueError("Changed controls or sweep for the inductance intervention")
    parents = {r["code"]:r for r in parent["details"]["native_runs"]}
    runtime = []
    for run in case["details"]["native_runs"]:
        ref = parents[run["code"]]
        a, b = [json.loads(path_for(r["configuration"]).read_bytes()) for r in (ref,run)]
        if (b["parent"] != ref["arm"] or b["la1_nh"] != plan["l1_nh"]
                or {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)} - {"la1_nh","parent","proposal_file","design"}):
            raise ValueError("Changed a second physical parameter")
        if native_board(path_for(ref["presolve"]).read_text("latin1")) != native_board(path_for(run["presolve"]).read_text("latin1")):
            raise ValueError("Copper or external reference planes changed")
        left,right = [json.loads(path_for(r["readback"]).read_bytes()) for r in (ref,run)]
        expected = [list(i) for i in left["loads"]]
        for row in expected:
            if row[0] in ("LoadA00","LoadA10"):
                row[3] += delta
        if len(expected)!=8 or len(right["loads"])!=8:
            raise ValueError("Missing component sheets")
        for a,b in zip(expected,right["loads"],strict=True):
            if a[:3]!=b[:3] or a[4:]!=b[4:] or not np.isclose(a[3],b[3],atol=1e-10,rtol=0):
                raise ValueError("Load sheet differs from the single registered value")
        for k in ("source_sha256","topology","dataset_points","units","control_pair","contact_faces","exterior_faces","job_ram_percent"):
            if left[k]!=right[k]:
                raise ValueError(f"Readback differs in {k}")
        for r,g in ((ref,left),(run,right)):
            measured=solved_resources(path_for(r["profile"]))
            if measured["ram_percent"]!=g["job_ram_percent"]:
                raise ValueError("Solver profile and native presolve memory readback differ")
            runtime.append(dict(arm=r["arm"],profile=r["profile"],**measured))
    rows = []
    for a,b in zip(before["observed"]["rows"],after["observed"]["rows"],strict=True):
        rows.append(dict(mhz=b["mhz"],before_step_deg=a["signed_step_deg"],after_step_deg=b["signed_step_deg"],
                         abs_step_reduction_deg=abs(a["signed_step_deg"])-abs(b["signed_step_deg"]),
                         passes_magnitude=b["passes_magnitude"],reverse=b["reverse"],
                         before_power=a["power"],after_power=b["power"],
                         before_reflected=a["reflected_power"],after_reflected=b["reflected_power"],
                         before_unaccounted=a["unaccounted_power"],after_unaccounted=b["unaccounted_power"]))
    return dict(case_id=case["id"],observed=dict(rows=rows,all_three_step_magnitudes_pass=all(r["passes_magnitude"] for r in rows),
                all_three_ordered_steps_pass=all(r["passes_magnitude"] and not r["reverse"] for r in rows),
                full_codebook_verified=False,solver_profiles=runtime),evidence=before["evidence"]+after["evidence"],proposal=plan)
