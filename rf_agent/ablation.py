"""Single-repair ablation with blinded observations, real DSH sessions and a separate HFSS judge."""
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from . import builder, feedback_loop as fb
from .records import register_run
from .session import PHASE, ROOT, runtime

CONFIG = ROOT / "benchmarks/pvda"


def _options(snapshot, directed):
    if directed:
        return {f"A{i:02}": dict(parameter=o["parameter"], new_mm=o["new_mm"],
                                 hypothesis=o["hypothesis"], expected_response=o["expected_response"])
                for i,o in enumerate(fb.repair_options(snapshot), 1)}
    params = snapshot["geometry_ir"]["parameters"]
    moves = [("arm_length_mm", i) for i in range(-13,14) if i] + [
        ("series_width_mm", i) for i in (-2,-1,1,2)]
    return {f"A{i:02}": {"parameter":key,"new_mm":round(params[key]+step/10, 1)}
            for i,(key,step) in enumerate(moves,1)}


def _observation(method, before):
    if not method["rf_tool"]:
        return {}
    result = dict(metrics=before["metrics"], model_path=before["evidence"]["model_path"],
                  touchstone_path=before["evidence"]["touchstone_path"])
    if method["pvs"]:
        result["pvs"] = before["pvs"]
    if method["diagnosis"] != "none":
        f = before["features"]
        result["feature_center_ghz"] = f["feature_center_ghz"]
        result["rule_diagnosis"] = ("feature_center_above_target" if f["feature_center_ghz"] > 3.5
                                    else "feature_center_at_or_below_target")
    if method["directed"]:
        result["features"] = before["features"]
        result["competing_hypotheses"] = [o["hypothesis"] for o in fb.repair_options(before)]
    return result


def _select(method, before, folder, env):
    sys.path.insert(0,str(PHASE))
    from dsh_local_session import run_session
    folder.mkdir()
    choices = _options(before, method["directed"])
    observation = _observation(method, before)
    public_task = dict(task="Repair target-band matching, equal split, isolation and +90-degree quadrature.",
                       reference_ghz=3.5, band_ghz=[3.1,3.9], geometry=before["geometry_ir"]["parameters"],
                       requirements=json.loads((ROOT / "phase0/evaluation_protocol.json").read_text("utf-8"))["metrics"],
                       choices=choices)
    fb.save(folder/"experiment_input.json", dict(method=method, public=public_task, permitted_observation=observation))
    if method["directed"]:
        from .controller import run_repair_roles
        handoffs = run_repair_roles(before, fb.repair_options(before), output_dir=folder/"roles",
                                    priority="balance", runtime_options=env)
        selected = handoffs[-1]
        code = next(k for k,o in choices.items() if o["parameter"]==selected["choice"])
        return dict(choice=code,intervention=choices[code],session=selected["session_path"],
                    session_sha256=selected["session_sha256"],role_handoffs=handoffs,
                    attempts=sum(len(list((Path(h["handoff_path"]).parent).glob("attempt_*"))) for h in handoffs),
                    tool_calls=len(handoffs))
    prompt = ("Select one candidate from this JSON for the four-port branchline coupler. "
              "End with a single line CHOICE=Axx, replacing Axx with one listed ID. " + json.dumps(public_task))
    patches = [PHASE/"local_read.patch.yml", CONFIG/"blind.patch.yml"]
    if method["rf_tool"]:
        patches.append(CONFIG/"observe.patch.yml")
        prompt = "First call rf_observe_baseline once with {} to get your observations. " + prompt
    tools_expected = ["rf_observe_baseline"] if method["rf_tool"] else []
    for attempt in (1,2,3):
        stream, native, file = run_session(**env,task=prompt,files={},output=folder/f"attempt_{attempt}",
            profiles=patches, environment={"RF_DSH_ROOT":str(env["dsh"]),
                                           "RF_BLINDED_OBSERVATION":json.dumps(observation)})
        headers = [e["data"]["header"] for e in native if e["type"]=="request/header"]
        if not headers or any(sorted(t["name"] for t in h.get("tools",[])) != tools_expected
                              or h["config"]["model"] != env["model"] for h in headers):
            raise ValueError("Benchmark method capability mask differs from the frozen configuration")
        results = [e["data"] for e in native if e["type"]=="tool/result"]
        calls = [e["data"] for e in native if e["type"]=="tool/call"]
        observed = (not calls and not results) if not tools_expected else (
            bool(calls) and len(calls)==len(results) and all(c["name"]=="rf_observe_baseline" for c in calls)
            and all(not r["message"]["isError"] and r.get("meta")==observation for r in results))
        final = stream[-1]
        ids = re.findall(r"\bCHOICE\s*=\s*(A\d\d)\b", final.get("text",""), re.I)
        ids = {s.upper() for s in ids}
        if observed and final.get("reason",{}).get("kind")=="completed" and len(ids)==1 and ids <= choices.keys():
            code = ids.pop()
            return dict(choice=code, intervention=choices[code], session=str(file), session_sha256=fb.digest(file),
                        attempts=attempt, tool_calls=len(calls))
        prompt += "\nReturn exactly one of the listed identifiers on the last line as CHOICE=Axx."
    raise RuntimeError(f"No valid, evidence-grounded choice for {method['label']}; inspect {folder}")


def run_benchmark(baseline_dir, experiment_id=None):
    before = fb.inspect_run(baseline_dir)
    register_run(baseline_dir)
    if before["passed"]:
        raise ValueError("A failing HFSS starting design is required for this repair benchmark")
    experiment_id = experiment_id or "ab_"+uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}",experiment_id):
        raise ValueError("Invalid experiment ID")
    folder = builder.ARCHIVE/"benchmarks"/experiment_id
    protocol_file = CONFIG/"frozen_protocol.json"
    protocol = json.loads(protocol_file.read_text("utf-8"))
    folder.mkdir(exist_ok=False,parents=True)
    evidence = dict(protocol=protocol, protocol_sha256=fb.digest(protocol_file),
                    score_protocol_sha256=before["protocol_sha256"], starting_run=before,
                    same_proposal_pairs=[["pvda_open","full"]], physical_solves=0, methods={})
    out = folder/"results.json"
    def persist():
        fb.save(out,evidence)
    persist()
    env = runtime()
    try:
        for method in protocol["methods"]:
            key=method["id"]
            selection = (evidence["methods"]["pvda_open"]["proposal"] if key=="full" else
                         _select(method,before,folder/key,env))
            evidence["methods"][key]=dict(label=method["label"],proposal=selection,
                pre_solve_commit="recheck_then_accept_or_rollback" if key=="full" else "deliver_proposed_revision")
            persist()
        # The model selections for all arms are on disk before any candidate is revealed.
        for method in protocol["methods"]:
            key=method["id"]
            row=evidence["methods"][key]
            run_id=experiment_id+"_"+("pvda_open" if key=="full" else key)
            if key!="full":
                selected=row["proposal"]["intervention"]
                ir=fb.changed_ir(before["geometry_ir"],selected["parameter"],selected["new_mm"],
                                 before["geometry_ir"]["revision"]+1)
                row["candidate_run"]=run_id
                evidence["physical_solves"]+=1
                persist()
                builder.build_and_solve(ir,run_id)
                register_run(builder.ARCHIVE/run_id)
            candidate=fb.inspect_run(builder.ARCHIVE/run_id)
            change=fb.compare(before,candidate)
            keep = key!="full" or change["decision"]=="accept"
            delivered = candidate if keep else before
            row.update(candidate_run=run_id,budget_spent=1, shared_physical_run=key=="full",
                       candidate_evidence=candidate["evidence"],candidate_pvs=candidate["pvs"],
                       candidate_delta_pvs=change["delta_pvs"],newly_failed_metrics=change["newly_failed_metrics"],
                       decision=("accept" if keep else "rollback") if key=="full" else "precommitted",
                       delivered_run=delivered["run_id"],delivered_evidence=delivered["evidence"],
                       delivered_pvs=delivered["pvs"],delta_pvs=delivered["pvs"]-before["pvs"],
                       all_constraints_passed=delivered["passed"])
            persist()
        evidence["status"]="completed"
    except Exception as exc:
        evidence.update(status="error",error=str(exc))
        raise
    finally:
        persist()
    return dict(result_path=str(out), **evidence)
