"""One isolated candidate of a registered native template, with no historical writes."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.agent.device_registry import FAMILIES


def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf-8")


def load_template(family):
    source=ROOT/FAMILIES[family]["source"]
    for path in [ROOT/"tools/hfss",ROOT/"closure_20261027/srf16",ROOT/"closure_20261027/antenna"]:
        sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location("rfdb_candidate_"+family,source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_candidate(family, parameters, output, work, mode, auto_approve=False):
    spec=FAMILIES[family]
    if spec["adapter"]!="native" or mode not in {"preview","build","solve"}:
        raise ValueError("unsupported native operation")
    if not isinstance(parameters,dict) or set(parameters)-set(spec["parameters"]):
        raise ValueError("unknown/noneditable native parameters")
    for key,value in parameters.items():
        lo,hi=spec["parameters"][key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f"invalid {key}")
        if abs(value*10-round(value*10))>1e-8:
            raise ValueError(f"{key} must be on 0.1 mm geometry grid")
    output,work=Path(output).resolve(),Path(work).resolve()
    if output.exists() or work.exists():
        raise FileExistsError("candidate output and native work directories must be new")
    output.mkdir(parents=True)
    m=load_template(family)
    m.DELIV_ROOT=output/"template_contract"
    m.NATIVE_ROOT=work.parent
    m.NATIVE_RUN=work
    revision=getattr(m,"REVISION","r7")
    contract_dir=m.DELIV_ROOT/revision
    contract_dir.mkdir(parents=True)
    # Only redirect output globals; keep source-relative dependencies unchanged.
    card=getattr(m,"TASK_CARD",None)
    if isinstance(card,dict):
        for name in ["a1_element_task_card.json","a2_subarray_task_card.json","a4_array_task_card.json","t1_transition_task_card.json"]:
            write(contract_dir/name,card)
    if family in {"subarray_2x2","array_4x4"}:
        cell=m.a1e
        chosen={"patch_mm":parameters.get("patch_mm",cell.PATCH_MM),
                "para_mm":parameters.get("para_mm",cell.PARA_MM),
                "probe_off_mm":parameters.get("probe_off_mm",cell.PROBE_OFF_MM)}
        cell.PATCH_MM=chosen["patch_mm"]
        cell.PARA_MM=chosen["para_mm"]
        cell.PROBE_OFF_MM=chosen["probe_off_mm"]
        m._BASE_CELL=cell.layout(**chosen)
        lay=m.layout()
        effective=chosen
    else:
        lay=m.layout(**parameters)
        effective={key:parameters.get(key,inspect.signature(m.layout).parameters[key].default) for key in spec["parameters"]}
    dfm=m.dfm_check(lay)
    from importlib.metadata import version,PackageNotFoundError
    try:
        pyaedt_version=version("pyaedt")
    except PackageNotFoundError:
        pyaedt_version=None
    identity_payload={"family":family,"parameters":effective,"geometry":lay,"task_card":card,
        "runtime":{"pyaedt":pyaedt_version,"requested_aedt":os.environ.get("A1_AEDT_VERSION","2026.1")},
        "source_hashes":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for folder in [ROOT/"closure_20261027/antenna",ROOT/"closure_20261027/srf16",ROOT/"tools/hfss"]
                         for p in sorted(folder.glob("*.py"))},"worker_revision":"native-worker-v1"}
    identity=hashlib.sha256(json.dumps(identity_payload,sort_keys=True,default=str).encode()).hexdigest()
    write(output/"geometry.json",lay)
    write(output/"dfm.json",dfm)
    write(output/"identity.json",identity_payload)
    report={"schema":"dual_loop.native.v1","family":family,"candidate_hash":identity,
            "parameters":effective,"build_status":"UNKNOWN","solve_validity":"UNKNOWN",
            "performance_status":"UNKNOWN","acceptance_status":"UNKNOWN",
            "status":"PREVIEW","native_work_dir":str(work),"dfm_status":dfm.get("status")}
    write(output/"candidate.json",report)
    # Native templates use their own deterministic DFM with bool checks.
    status=str(dfm.get("status","UNKNOWN"))
    checks=dfm.get("checks",{})
    failed=isinstance(checks,dict) and any(v is False or isinstance(v,dict) and (v.get("pass") is False or v.get("passed") is False) for v in checks.values())
    if failed or "FAIL" in status or status=="UNKNOWN":
        report.update(status="MODELING_INVALID",failed_gate="G2",reason="template DFM failed or incomplete")
        write(output/"candidate.json",report)
        return report
    preview=output/"preview.png"
    m.render_preview(lay,dfm,preview)
    if mode=="preview":
        return report
    if not auto_approve:
        report.update(status="BLOCKED",reason="native build requires explicit --auto-approve or a future review adapter")
        write(output/"candidate.json",report)
        return report
    # New automated evidence, never copy historic user-approval quotations.
    geometry_hash=hashlib.sha256(json.dumps(lay,sort_keys=True).encode()).hexdigest()
    card_hash=m._task_card_sha256() if hasattr(m,"_task_card_sha256") else None
    vcc={"decision":"approve","decision_source":"auto","geometry_hash":geometry_hash,
         "preview_sha256":hashlib.sha256(preview.read_bytes()).hexdigest(),"task_card_sha256":card_hash,
         "authorization_quote":"automated simulation review within current requested runtime task",
         "notes":"not human review or fabrication approval","dfm_status":status}
    vcc_path=contract_dir/"vcc_decision.json"
    write(vcc_path,vcc)
    m.verify_vcc(lay,preview,vcc_path)
    build_args={"lay":lay,"run_dir":work,"solve":mode=="solve"}
    signature=inspect.signature(m.build_hfss)
    for key,value in {"dfm":dfm,"vcc":vcc,"hpc_tasks":1,"hpc_cores":8}.items():
        if key in signature.parameters:
            build_args[key]=value
    result=m.build_hfss(**build_args)
    report["build_result"]=result
    if result.get("valid") is True:
        report["build_status"]="BUILD_VERIFIED"
    # Some older adapters write validation to a separate file, not result.valid.
    validation=work/"validate_simple.txt"
    if validation.is_file() and validation.read_text(encoding="utf-8").strip()=="valid=True":
        report["build_status"]="BUILD_VERIFIED"
    if mode=="solve":
        if report["build_status"]!="BUILD_VERIFIED":
            report.update(status="INVALID",reason="native build validation evidence missing")
            write(output/"candidate.json",report)
            return report
        evaluation=m.evaluate(work)
        write(output/"evaluation.json",evaluation)
        report["evaluation"]=evaluation
        if evaluation.get("status") in {"VALID_PASS","VALID_FAIL"}:
            report.update(solve_validity="SOLVE_VERIFIED",performance_status="PASS" if evaluation["status"]=="VALID_PASS" else "FAIL",status=evaluation["status"])
        else:
            report.update(status="INVALID",reason=evaluation.get("reason","untrusted solve"))
    else:
        report["status"]=report["build_status"]
    write(output/"candidate.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec",type=Path)
    args=parser.parse_args()
    spec=json.loads(args.spec.read_text(encoding="utf-8"))
    try:
        report=native_candidate(**spec)
    except Exception as exc:
        modeling=isinstance(exc,(ValueError,KeyError))
        report={"status":"MODELING_INVALID" if modeling else "ERROR","error":f"{type(exc).__name__}: {exc}","build_status":"UNKNOWN",
                "solve_validity":"UNKNOWN","performance_status":"UNKNOWN","acceptance_status":"UNKNOWN",
                "failed_gate":"G1_OR_G2" if modeling else "EXECUTION", "simulation_allowed":False,
                "next_action":"REGENERATE_GEOMETRY" if modeling else "INSPECT_EXECUTION_LOG",
                "repairable_parameters":list(spec.get("parameters",{})) if modeling else []}
        write(Path(spec["output"])/"worker_error.json",report)
    print(json.dumps(report,ensure_ascii=False,default=str))
    return 0 if report["status"] in {"PREVIEW","BUILD_VERIFIED","VALID_PASS","VALID_FAIL"} else 2


if __name__=="__main__":
    raise SystemExit(main())
