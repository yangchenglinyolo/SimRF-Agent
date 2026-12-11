"""Unified registered-family modeling / solve / bounded physical-repair entry point."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.agent.device_registry import FAMILIES,capabilities
from tools.agent.native_worker import write
from tools.runtime_paths import work_root


def evaluation_score(report):
    if report.get("solve_validity")!="SOLVE_VERIFIED":
        return None
    evaluation=report.get("evaluation",{})
    checks=evaluation.get("checks",{})
    if not checks:
        return None
    failures=[]
    for value in checks.values():
        if type(value) is bool:
            failures.append(not value)
        elif isinstance(value,dict) and type(value.get("pass",value.get("passed"))) is bool:
            failures.append(not value.get("pass",value.get("passed")))
        else:
            return None
    return sum(failures)


def native_run(family, parameters, output, mode, max_rounds=3, max_wall_s=7200, auto_approve=False):
    """Finite coordinate interventions, with fresh modeling checks for every trial.

    Score counts frozen failed checks; no improvement is claimed on tied scores.
    Physical hypotheses are explicitly unconfirmed perturbation hypotheses.
    """
    if mode not in FAMILIES[family]["modes"]:
        raise ValueError("unsupported family/mode")
    if max_rounds<1 or not 0<max_wall_s<float("inf"):
        raise ValueError("positive finite budget required")
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    rows=[]
    best=None
    current=copy.deepcopy(parameters)
    probes=[]
    pending=None
    worker_mode="solve" if mode=="optimize" else mode
    for index in range(max_rounds if mode=="optimize" else 1):
        remaining=max_wall_s-(time.monotonic()-start)
        if remaining<=0:
            break
        candidate=output/f"candidate_{index:03d}"
        work=Path(os.environ.get("RFDESIGNBENCH_NATIVE_WORK_ROOT",str(work_root()/"native")))/uuid.uuid4().hex
        spec={"family":family,"parameters":current,"output":str(candidate),"work":str(work),
              "mode":worker_mode,"auto_approve":auto_approve}
        path=output/f"candidate_{index:03d}_request.json"
        write(path,spec)
        with (output/f"candidate_{index:03d}.log").open("w",encoding="utf-8") as log:
            try:
                proc=subprocess.run([sys.executable,"-m","tools.agent.native_worker",str(path)],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=False,
                    env={**os.environ,"PYTHONIOENCODING":"utf-8","PYTHONUNBUFFERED":"1"})
            except subprocess.TimeoutExpired:
                rows.append({"status":"TIMEOUT","reason":"candidate wall budget exceeded",
                             "native_work_dir":str(work),"solve_validity":"UNKNOWN"})
                # An external AEDT process may still be unwinding. Do not launch another.
                break
        report_path=candidate/"candidate.json"
        error=candidate/"worker_error.json"
        report=json.loads((error if error.is_file() else report_path).read_text(encoding="utf-8")) if error.is_file() or report_path.is_file() else {"status":"ERROR","returncode":proc.returncode}
        report["report_path"]=str(report_path)
        rank=evaluation_score(report)
        if pending:
            report["intervention"]={**pending,"after_failed_checks":rank,
                    "outcome":"IMPROVED" if rank is not None and rank<pending["before_failed_checks"] else "NOT_IMPROVED" if rank is not None else "INCONCLUSIVE",
                    "root_cause_status":"UNCONFIRMED"}
        rows.append(report)
        write(output/"trajectory.json",rows)
        if rank is not None and (best is None or rank<evaluation_score(best)):
            best=copy.deepcopy(report)
        if report.get("performance_status")=="PASS" or mode!="optimize":
            break
        if rank is None:
            break
        if not probes:
            # Competing physical explanations, not independent free-code agents.
            keys=list(FAMILIES[family]["parameters"])
            proposals=[]
            for key in keys:
                for sign in (1,-1):
                    proposals.append((key,sign))
            probes=proposals
        chosen=None
        tested=[r.get("parameters") for r in rows]
        while probes:
            key,sign=probes.pop(0)
            baseline=best["parameters"]
            value=round(baseline[key]+sign*.1,1)
            lo,hi=FAMILIES[family]["parameters"][key]
            trial={**baseline,key:value}
            if lo<=value<=hi and trial not in tested:
                chosen=(key,trial)
                break
        if chosen is None:
            break
        key,current=chosen
        pending={"parent_candidate_id":best["candidate_hash"],"hypothesis_ids":[f"sensitivity_to_{key}"],
                 "competing_hypotheses":[f"sensitivity_to_{k}" for k in FAMILIES[family]["parameters"]],
                 "target_region":key,"allowed_changes":{key:current[key]},"step_mm":.1,
                 "expected_response":"frozen check response changes under one-parameter perturbation",
                 "before_failed_checks":evaluation_score(best),"rollback_candidate_id":best["candidate_hash"],
                 "cost_limit":{"solver_calls":1},"next_loop":"MODELING"}
    verdict={"schema":"dual_loop.family_runtime.v1","family":family,"mode":mode,
        "status":rows[-1]["status"] if rows else "STOP_BUDGET", "best_valid_candidate":best,
        "accepted_candidate":None,"acceptance_status":"UNKNOWN", "candidates":rows,
        "rounds_used":len(rows),"max_rounds":max_rounds,"elapsed_s":time.monotonic()-start,
        "stop_reason":"mode complete, performance passed, no valid new probe, invalid evidence or budget exhausted",
        "scope":FAMILIES[family]["metrics"]}
    if best and best.get("performance_status")=="PASS":
        write(output/"frozen_candidate.json",best)
    write(output/"verdict.json",verdict)
    return verdict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list",action="store_true")
    p.add_argument("--family",choices=tuple(FAMILIES))
    p.add_argument("--mode",choices=("preview","build","solve","optimize","evaluate"),default="preview")
    p.add_argument("--parameters-json",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--max-rounds",type=int,default=3)
    p.add_argument("--max-wall-s",type=float,default=7200)
    p.add_argument("--auto-approve",action="store_true")
    p.add_argument("--acknowledge-dfm",action="store_true")
    p.add_argument("--with-hfss",action="store_true")
    args=p.parse_args()
    if args.list:
        print(json.dumps(capabilities(),ensure_ascii=False,indent=2))
        return 0
    if not args.family or not args.output_dir:
        p.error("--family and --output-dir are required")
    spec=FAMILIES[args.family]
    if args.mode not in spec["modes"]:
        p.error(spec.get("reason",f"supported modes: {spec['modes']}"))
    if args.max_rounds<1 or not 0<args.max_wall_s<float("inf"):
        p.error("positive finite budgets required")
    parameters=json.loads(args.parameters_json.read_text(encoding="utf-8")) if args.parameters_json else {}
    if spec["adapter"]=="native":
        report=native_run(args.family,parameters,args.output_dir,args.mode,args.max_rounds,args.max_wall_s,args.auto_approve)
    elif spec["adapter"]=="wilkinson":
        from tools.agent.dual_loop import run_dual_loop
        report=run_dual_loop(args.output_dir,with_hfss=args.with_hfss,max_ads_rounds=max(2,args.max_rounds),
            max_hfss_rounds=args.max_rounds,mode="auto",auto_approve=args.auto_approve,skip_vcc=False,
            acknowledge_dfm=args.acknowledge_dfm,seed=0,initial_params=parameters or None,
            policy_name="deterministic",max_wall_s=args.max_wall_s)
    elif spec["adapter"]=="pggs":
        if not args.parameters_json:
            p.error("microstrip requires a complete PGGS recipe in --parameters-json")
        command=[sys.executable,str(ROOT/spec["source"] if args.mode=="build" else ROOT/"tools/pggs_preview.py"),str(args.parameters_json)]
        command += ["--output-dir",str(args.output_dir)] if args.mode=="build" else ["--output",str(args.output_dir/"preview.json")]
        return subprocess.call(command,cwd=ROOT)
    elif spec["adapter"]=="filter":
        if parameters:
            p.error("filter baseline has no editable parameter adapter")
        command=[sys.executable,str(ROOT/spec["source"]),"--run-dir",str(args.output_dir),
            "--work-dir",str(work_root()/"native"/uuid.uuid4().hex)]
        if args.mode=="preview": command.append("--prepare-only")
        if args.auto_approve: command.append("--auto-approve")
        if args.acknowledge_dfm: command.append("--acknowledge-dfm")
        return subprocess.call(command,cwd=ROOT)
    elif spec["adapter"]=="phase_states":
        from tools.agent.system_runtime import evaluate_phase_states
        report=evaluate_phase_states(parameters,args.output_dir)
    elif spec["adapter"]=="system":
        from tools.agent.system_runtime import run_system
        report=run_system(parameters,args.output_dir,args.mode,args.max_wall_s,args.auto_approve)
    else:
        p.error("no executable adapter")
    print(json.dumps({k:report.get(k) for k in ("family","mode","status","acceptance_status","rounds_used")},ensure_ascii=False,indent=2))
    return 0 if report["status"] in {"PREVIEW","BUILD_VERIFIED","VALID_PASS","ADS_ONLY_PASS","PASS","DATA_EVALUATED","MODULES_EXECUTED"} else 2


if __name__=="__main__":
    raise SystemExit(main())
