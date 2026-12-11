"""Quantized, one-coordinate CMA-ES with the same HFSS evaluator and budget as the paired PSO study."""
from importlib.metadata import version
from pathlib import Path
import re
from time import monotonic

from . import builder, feedback_loop as fb
from .records import register_run

SPEC=builder.ROOT/"benchmarks/cmaes_protocol.json"


def run_cma(baseline_dir, experiment_id):
    import numpy as np
    from cmaes import CMA
    spec=fb.read_json(SPEC)
    shared_file=builder.ROOT/spec["shared_protocol"]
    shared=fb.read_json(shared_file)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}",experiment_id):
        raise ValueError("Invalid experiment ID")
    if version("cmaes") != spec["library"].split("==")[1]:
        raise ValueError("Install the cmaes version in benchmarks/cmaes_protocol.json")
    start=fb.inspect_run(baseline_dir)
    register_run(baseline_dir)
    if start["run_id"]!=spec["reference_case"] or start["passed"] or start["protocol"]!=shared["score_protocol"]:
        raise ValueError("The frozen numerical study requires the same failing HFSS starting revision")
    folder=builder.ARCHIVE/"benchmarks"/experiment_id
    folder.mkdir(parents=True,exist_ok=False)
    frozen_source=folder/"source"/"cma_baseline.py"
    frozen_source.parent.mkdir()
    frozen_source.write_bytes(Path(__file__).read_bytes())
    record=folder/"results.json"
    keys=list(shared["bounds_relative_to_start_mm"])
    radius=np.array([shared["bounds_relative_to_start_mm"][k] for k in keys])
    origin=np.array([start["geometry_ir"]["parameters"][k] for k in keys])
    limits={k:[round(float(o-r),1),round(float(o+r),1)] for k,o,r in zip(keys,origin,radius)}
    bounds=np.array([[-1.0,1.0]]*len(keys))
    # With population 2 the rank-mu learning rate is zero. The upstream bound
    # c1/cmu evaluates to infinity and its finite companion sets the minimum.
    with np.errstate(divide="ignore"):
        optimizer=CMA(mean=np.zeros(len(keys)),sigma=spec["normalized_sigma"],bounds=bounds,
                      population_size=spec["population"],seed=spec["seed"])
    state=dict(status="running",experiment_id=experiment_id,start=start,bounds_mm=limits,calls=[],
               protocol=spec,protocol_sha256=fb.digest(SPEC),shared_protocol_sha256=fb.digest(shared_file),
               evaluator_sha256=fb.digest(builder.ROOT/"phase0/scripts/compute_s4p_metrics.py"),
               method_sha256=fb.digest(Path(__file__)),generations=[],budget=spec["budget"])
    current=start
    began=monotonic()
    try:
        for generation in range(spec["generations"]):
            parent=current
            params=parent["geometry_ir"]["parameters"]
            coords=np.array([params[k] for k in keys])
            center=(coords-origin)/radius
            population=[]
            for _ in range(spec["population"]):
                sample=optimizer.ask()
                if not np.isfinite(sample).all():
                    raise ValueError("CMA proposed nonfinite coordinates")
                j=int(np.argmax(np.abs(sample-center)))
                key=keys[j]
                lower,upper=limits[key]
                proposed=round(float(origin[j]+radius[j]*sample[j]),1)
                new=min(upper,max(lower,proposed))
                if new==params[key]:
                    direction=1 if sample[j]>=center[j] else -1
                    new=round(params[key]+.1*direction,1)
                    if not lower<=new<=upper:
                        new=round(params[key]-.1*direction,1)
                idx=len(state["calls"])+1
                run_id=f"{experiment_id}_c{idx}"
                if (builder.ARCHIVE/run_id).exists() or (builder.WORK/run_id).exists():
                    raise FileExistsError(run_id)
                ir=fb.changed_ir(parent["geometry_ir"],key,new,start["geometry_ir"]["revision"]+idx)
                move=dict(parameter=key,old_mm=params[key],new_mm=new)
                log=dict(generation=generation+1,call=idx,parent_run=parent["run_id"],run_id=run_id,
                         suggestion=sample.tolist(),proposal=move,status="solving")
                state["calls"].append(log)
                fb.save(record,state)
                builder.build_and_solve(ir,run_id)
                result=fb.inspect_run(builder.ARCHIVE/run_id)
                register_run(result["run_dir"])
                fb.verify_intervention(parent,result,move)
                rule=fb.compare(current,result)
                actual=coords.copy()
                actual[j]=new
                normalized=(actual-origin)/radius
                population.append((normalized,-result["pvs"]))
                log.update(status="scored",pvs=result["pvs"],passed=result["passed"],evidence=result["evidence"],
                           evaluated_normalized=normalized.tolist(),comparison=rule)
                if rule["decision"]=="accept":
                    current=result
                fb.save(record,state)
                if current["passed"]:
                    break
            if len(population)==spec["population"]:
                optimizer.tell(population)
                state["generations"].append(dict(generation=optimizer.generation,mean=optimizer.mean.tolist()))
            if current["passed"]:
                break
        state.update(status="completed",delivered=current)
        return state
    except Exception as exc:
        state.update(status="error",error=str(exc))
        raise
    finally:
        state.update(charged_solves=len(state["calls"]),elapsed_wall_s=monotonic()-began)
        fb.save(record,state)


def verify_cma(record, paired_result):
    """Reconstruct all samples and fitnesses and compare the registered conditions across methods."""
    import numpy as np
    from cmaes import CMA
    from .records import read_feedback
    state, paired = fb.read_json(Path(record)), fb.read_json(Path(paired_result))
    spec=fb.read_json(SPEC)
    def check(test, message):
        if not test:
            raise ValueError(message)
    check(state["method_sha256"]==fb.digest(Path(record).parent/"source/cma_baseline.py"),
          "Frozen CMA-ES source differs from the recorded execution")
    check(state["status"]==paired["status"]=="completed" and state["protocol_sha256"]==fb.digest(SPEC)
          and state["shared_protocol_sha256"]==paired["protocol_sha256"]
          and state["bounds_mm"]==paired["bounds_mm"]
          and state["evaluator_sha256"]==paired["evaluator_sha256"],"Comparison settings differ")
    start=fb.inspect_run(builder.ARCHIVE/state["start"]["run_id"])
    check(start["evidence"]==paired["start"]["evidence"]==state["start"]["evidence"],"Initial HFSS design differs")
    keys=list(state["bounds_mm"])
    origin=np.array([start["geometry_ir"]["parameters"][k] for k in keys])
    radii=np.array([paired["protocol"]["bounds_relative_to_start_mm"][k] for k in keys])
    with np.errstate(divide="ignore"):
        cma=CMA(mean=np.zeros(2),sigma=spec["normalized_sigma"],bounds=np.array([[-1.,1.],[-1.,1.]]),
                population_size=spec["population"],seed=spec["seed"])
    current=start
    calls=state["calls"]
    check(len({row["run_id"] for row in calls})==len(calls)==state["charged_solves"]<=spec["budget"],
          "Nonunique or miscounted HFSS calls")
    for i in range(0,len(calls),spec["population"]):
        parent=current
        x=np.array([parent["geometry_ir"]["parameters"][k] for k in keys])
        solutions=[]
        for row in calls[i:i+spec["population"]]:
            sample=cma.ask()
            j=int(np.argmax(np.abs(sample-(x-origin)/radii)))
            check(np.allclose(sample,row["suggestion"]) and row["proposal"]["parameter"]==keys[j]
                  and row["parent_run"]==parent["run_id"],"Unreproducible numerical proposal")
            result=fb.inspect_run(builder.ARCHIVE/row["run_id"])
            actual=np.array([result["geometry_ir"]["parameters"][k] for k in keys])
            lo,hi=state["bounds_mm"][keys[j]]
            target=min(hi,max(lo,round(float(origin[j]+sample[j]*radii[j]),1)))
            if target==x[j]:
                sign=1 if sample[j]>=(x[j]-origin[j])/radii[j] else -1
                target=round(float(x[j]+.1*sign),1)
                if not lo<=target<=hi:
                    target=round(float(x[j]-.1*sign),1)
            check(abs(target-actual[j])<1e-8,"Projection differs from frozen grid move")
            fb.verify_intervention(parent,result,row["proposal"])
            physical=read_feedback("rf:"+result["run_id"],result["geometry_ir"]["design_id"])
            check(physical["pvs"]==result["pvs"]==row["pvs"] and row["evidence"]==result["evidence"]
                  and row["comparison"]==fb.compare(current,result),"HFSS evidence or decision differs")
            vec=(actual-origin)/radii
            check(np.allclose(vec,row["evaluated_normalized"]),"CMA trained on another vector")
            solutions.append((vec,-result["pvs"]))
            if row["comparison"]["decision"]=="accept":
                current=result
        if len(solutions)==spec["population"]:
            cma.tell(solutions)
            check(np.allclose(cma.mean,state["generations"][i//spec["population"]]["mean"]),"Distribution update differs")
    check(current["evidence"]==state["delivered"]["evidence"] and (len(calls)==spec["budget"] or current["passed"]),
          "Delivered revision or early stopping differs")
    verification=dict(verified=True,charged_solves=len(calls),matched_start_and_budget=True,compared_to=paired["experiment_id"],
                      final_pvs=current["pvs"],final_evidence=current["evidence"],all_constraints_passed=current["passed"],
                      results_sha256=fb.digest(Path(record)))
    # Compare identical numbers of actually consumed solves when a controller
    # stops before using its ceiling. Retain the original complete runs too.
    methods={"CMA-ES":calls,"PSO":fb.read_json(Path(paired["arms"]["PSO"]["ledger"]))["calls"],
             "Full PVDA":fb.read_json(Path(paired["arms"]["Full_PVDA"]["ledger"]))["events"]}
    count=min(len(rows) for rows in methods.values())
    table={}
    for name,rows in methods.items():
        retained=start
        prefix=[]
        for row in rows[:count]:
            proposed=fb.inspect_run(builder.ARCHIVE/row["run_id"])
            if fb.compare(retained,proposed)["decision"]=="accept":
                retained=proposed
            prefix.append(dict(call=len(prefix)+1,run_id=retained["run_id"],pvs=retained["pvs"],
                               all_constraints_passed=retained["passed"],evidence=retained["evidence"]))
        table[name]=prefix
    comparison=dict(common_hfss_calls=count,selection="all shared actual call counts through the shortest run",
                    scope="descriptive replay of registered physical evaluations",shared_start=start["evidence"],arms=table)
    fb.save(Path(record).with_name("equal_call_comparison.json"),comparison)
    fb.save(Path(record).with_name("verification.json"),verification)
    return verification
