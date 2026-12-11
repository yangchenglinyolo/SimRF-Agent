"""Shared system DAG scheduling and state-aware phase evaluation.

Module success never certifies an assembled array or a scan state.
"""
import hashlib
import json
from pathlib import Path
import time

from tools.agent.device_registry import ROOT,FAMILIES
from tools.agent.native_worker import write


def system_order(manifest):
    nodes=manifest.get("modules")
    if not isinstance(nodes,list) or not nodes:
        raise ValueError("nonempty modules manifest required")
    ids=[n["id"] for n in nodes]
    if any(not isinstance(i,str) or not i or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in i) for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("unique safe module IDs required")
    mapping=dict(zip(ids,nodes))
    for node in nodes:
        family=node.get("family")
        if family not in FAMILIES or FAMILIES[family]["adapter"]!="native":
            raise ValueError("system module must use a registered native adapter")
        deps=node.get("depends_on",[])
        if not isinstance(deps,list) or any(d not in mapping for d in deps):
            raise ValueError("unknown module dependency")
    order=[]
    remaining=dict(mapping)
    while remaining:
        ready=[key for key,node in remaining.items() if set(node.get("depends_on",[]))<=set(order)]
        if not ready:
            raise ValueError("cyclic module dependency")
        for key in ready:
            order.append(key)
            del remaining[key]
    return [mapping[key] for key in order]


def run_system(manifest, output, mode, max_wall_s, auto_approve):
    from tools.agent.run_design import native_run
    ordered=system_order(manifest)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    contract=json.dumps(manifest,sort_keys=True,allow_nan=False)
    write(output/"system_contract.json",manifest)
    start=time.monotonic()
    reports={}
    for node in ordered:
        remaining=max_wall_s-(time.monotonic()-start)
        if remaining<=0 or any(reports[d]["status"] not in {"PREVIEW","BUILD_VERIFIED","VALID_PASS"} for d in node.get("depends_on",[])):
            reports[node["id"]]={"status":"BLOCKED_DEPENDENCY_OR_BUDGET"}
        else:
            reports[node["id"]]=native_run(node["family"],node.get("parameters",{}),output/node["id"],mode,
                max_rounds=1,max_wall_s=remaining,auto_approve=auto_approve)
        write(output/"module_results.json",reports)
    successful=all(r["status"] in {"PREVIEW","BUILD_VERIFIED","VALID_PASS"} for r in reports.values())
    result={"family":"phased_array_system","mode":mode,"status":"MODULES_EXECUTED" if successful else "MODULES_FAILED",
            "manifest_sha256":hashlib.sha256(contract.encode()).hexdigest(),"modules":reports,
            "assembly_status":"UNKNOWN","acceptance_status":"UNKNOWN","accepted_candidate":None,
            "reason":"module execution does not establish connected assembly, excitation scan states, or independent system acceptance"}
    write(output/"verdict.json",result)
    return result


def evaluate_phase_states(manifest,output):
    import sys
    sys.path.insert(0,str(ROOT/"src"))
    from emdesignarena.touchstone import read_touchstone
    from emdesignarena.metrics import evaluate_phase_shifter
    task_path=Path(manifest.get("task",ROOT/"benchmarks/tasks/phase_shifter_3p5_7bit.json"))
    task=json.loads(task_path.read_text(encoding="utf-8"))
    states=manifest.get("states")
    if not isinstance(states,dict) or not states:
        raise ValueError("explicit state->Touchstone path mapping required")
    # Exact declared states are mandatory: no interpolation of missing switch states.
    if set(states)!=set(task["target_metrics"]["states"]):
        raise ValueError("state set differs from frozen task")
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    datasets={key:read_touchstone(str(Path(path).resolve()),ports=2) for key,path in states.items()}
    evaluation=evaluate_phase_shifter(task,datasets).to_dict()
    report={"family":"phase_shifter","mode":"evaluate","status":"DATA_EVALUATED",
        "performance_status":evaluation["status"],"solve_validity":"UNKNOWN","build_status":"UNKNOWN",
        "acceptance_status":"UNKNOWN","evaluation":evaluation,
        "evidence_hashes":{key:hashlib.sha256(Path(path).read_bytes()).hexdigest() for key,path in states.items()},
        "reason":"Touchstone performance evaluation alone does not validate solver convergence or physical switch state implementation"}
    write(output/"verdict.json",report)
    return report
