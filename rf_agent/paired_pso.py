"""Equal-budget paired HFSS runs for the live PVDA controller and grid-constrained PSO."""
import argparse
import json
import random
import re
import shutil
from pathlib import Path
from time import monotonic
from uuid import uuid4

from . import builder
from . import feedback_loop as fb
from .records import register_run

SPEC = builder.ROOT / "benchmarks/pvda_pso_protocol.json"


def _ticks(snapshot, keys):
    return [round(10 * snapshot["geometry_ir"]["parameters"][key]) for key in keys]


def _advance(x, v, lo, hi):
    step = round(v) or (1 if v >= 0 else -1)
    proposed = max(lo, min(hi, x + step))
    return proposed if proposed != x else x + (1 if x == lo else -1)


def _pso(start, limits, spec, directory, ident):
    cfg = spec["pso"]
    rng = random.Random(cfg["seed"])
    keys = list(limits)
    grid = [tuple(round(10 * value) for value in limits[k]) for k in keys]
    initial = _ticks(start, keys)
    particles, incumbent = [], start
    ledger = {"method": "PSO", "status": "running", "calls": [],
              "budget": spec["budget_per_method"], "starting_run": start["run_id"]}
    record = directory / "pso.json"
    began = monotonic()
    try:
        for generation in range(cfg["generations"]):
            # Every particle in the generation sees the same global-best position.
            global_pos = _ticks(incumbent, keys)
            for particle_index in range(cfg["particles"]):
                if len(ledger["calls"]) >= spec["budget_per_method"] or incumbent["passed"]:
                    break
                if generation == 0:
                    k = particle_index
                    lo, hi = grid[k]
                    pos = initial.copy()
                    pos[k] = rng.choice([i for i in range(lo, hi + 1) if i != initial[k]])
                    vel = [0.0] * len(keys)
                    vel[k] = (pos[k] - initial[k]) * .5
                    particle = {"best": start, "current": start}
                    particles.append(particle)
                else:
                    particle = particles[particle_index]
                    x = _ticks(particle["current"], keys)
                    best = _ticks(particle["best"], keys)
                    vel = [cfg["inertia"] * v + cfg["cognitive"] * rng.random() * (b - xi)
                           + cfg["social"] * rng.random() * (g - xi) for xi, v, b, g in
                           zip(x, particle["velocity"], best, global_pos, strict=True)]
                    k = max(range(len(keys)), key=lambda d: abs(vel[d])/(grid[d][1]-grid[d][0]))
                    pos = x.copy()
                    pos[k] = _advance(x[k], vel[k], *grid[k])
                parent = particle["current"]
                param, new_value = keys[k], pos[k] / 10
                run_id = f"{ident}_p{generation+1}{particle_index+1}"
                if (builder.ARCHIVE/run_id).exists() or (builder.WORK/run_id).exists():
                    raise FileExistsError(f"Refusing to reuse solver run {run_id}")
                idx = len(ledger["calls"])+1
                ir = fb.changed_ir(parent["geometry_ir"], param, new_value,
                                   start["geometry_ir"]["revision"] + idx)
                patch = {"parameter": param, "old_mm":parent["geometry_ir"]["parameters"][param],
                         "new_mm":new_value}
                item = {"call":idx,"generation":generation+1,"particle":particle_index+1,
                        "parent_run":parent["run_id"],"incumbent_before":incumbent["run_id"],
                        "position_ticks":pos,"velocity_ticks":vel,"proposal":patch,
                        "status":"solving","run_id":run_id}
                ledger["calls"].append(item)
                fb.save(record,ledger)
                t = monotonic()
                ev = builder.build_and_solve(ir,run_id)
                item["builder_wall_s"] = monotonic() - t
                result = fb.inspect_run(ev["archive_dir"])
                register_run(result["run_dir"])
                fb.verify_intervention(parent, result, patch)
                choice = fb.compare(incumbent, result)
                item.update(status="scored", comparison=choice, fitness=result["pvs"],
                            passed=result["passed"], evidence=result["evidence"])
                if fb.compare(particle["best"],result)["decision"] == "accept":
                    particle["best"] = result
                if choice["decision"] == "accept":
                    incumbent = result
                particle.update(current=result, velocity=vel)
                item["incumbent_after"] = incumbent["run_id"]
                fb.save(record,ledger)
            if incumbent["passed"]:
                break
        ledger["status"] = "completed"
        return incumbent, ledger
    except Exception as error:
        ledger.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        ledger.update(elapsed_wall_s=monotonic()-began, charged_solves=len(ledger["calls"]))
        fb.save(record,ledger)


def run_pair(baseline_dir, experiment_id=None):
    from .controller import run_agent
    spec = fb.read_json(SPEC)
    ident = experiment_id or "pair_" + uuid4().hex[:9]
    if not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,23}",ident):
        raise ValueError("Invalid independent experiment id")
    start = fb.inspect_run(baseline_dir)
    if start["run_id"] != spec["case"] or start["passed"] or start["protocol"] != spec["score_protocol"]:
        raise ValueError("Preregistered paired benchmark requires the specified failing HFSS start")
    register_run(baseline_dir)
    folder = builder.ARCHIVE / "benchmarks" / ident
    folder.mkdir(parents=True,exist_ok=False)
    source = folder / "source"
    source.mkdir()
    for name in ("paired_pso.py", "feedback_loop.py", "controller.py"):
        shutil.copyfile(Path(__file__).with_name(name), source / name)
    limits = {k:[round(start["geometry_ir"]["parameters"][k]-radius,1),
                 round(start["geometry_ir"]["parameters"][k]+radius,1)]
              for k,radius in spec["bounds_relative_to_start_mm"].items()}
    model_profile = builder.ROOT / "phase1/local_model_runtime.json"
    profile = fb.read_json(model_profile)
    inference = {key: profile[key] for key in ("model", "model_revision", "model_sha256", "runtime_version",
                                               "runtime_asset_sha256", "temperature", "reasoning", "context")}
    inference.update(profile_sha256=fb.digest(model_profile),
                     dsh_commit=fb.read_json(builder.ROOT / "phase1/dsh_commit.json")["commit"])
    state = {"experiment_id":ident,"protocol":spec,"protocol_sha256":fb.digest(SPEC),
             "score_protocol_sha256":start["protocol_sha256"],
             "full_pvda_inference": inference,
             "evaluator_sha256":fb.digest(builder.ROOT/"phase0/scripts/compute_s4p_metrics.py"),
             "method_files_sha256":{path.name:fb.digest(path) for path in source.iterdir()},
             "start":start,"bounds_mm":limits,
             "status":"running","arms":{}}
    result_file = folder/"results.json"
    fb.save(result_file,state)
    try:
        numerical, pso = _pso(start,limits,spec,folder,ident)
        state["arms"]["PSO"] = {"charged_solves":pso["charged_solves"],"elapsed_wall_s":pso["elapsed_wall_s"],
              "delivered":numerical,"ledger":str(folder/"pso.json")}
        fb.save(result_file,state)
        began = monotonic()
        full = run_agent("Use verified HFSS observations of the four-port branch-line coupler to improve full-band "
                         "performance under the frozen objectives and common intervention bounds.",
                         baseline_dir=baseline_dir,max_repairs=spec["budget_per_method"],bounds_mm=limits)
        replay = fb.verify_trajectory(full["trajectory_path"])
        trajectory = fb.read_json(Path(full["trajectory_path"]))
        if trajectory["bounds_mm"] != limits or replay["fault_solves"] or full["status"]!="completed":
            raise ValueError("Live controller violates the paired benchmark conditions")
        for event in trajectory["events"]:
            p = event["proposal"]
            if p["parameter"] not in limits or not limits[p["parameter"]][0] <= p["new_mm"] <= limits[p["parameter"]][1]:
                raise ValueError("Live controller exceeded the shared search space")
        delivered = fb.inspect_run(builder.ARCHIVE/full["current_run"])
        state["arms"]["Full_PVDA"] = {"charged_solves":replay["repair_solves"], "elapsed_wall_s":monotonic()-began,
              "delivered":delivered,"ledger":full["trajectory_path"], "controller":full["workflow_path"]}
        state["status"] = "completed"
        return state
    except Exception as error:
        state.update(status="failed",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        fb.save(result_file,state)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",type=Path,default=builder.ARCHIVE/"pvda_gate6_fault")
    parser.add_argument("--experiment-id")
    args=parser.parse_args()
    result=run_pair(args.baseline,args.experiment_id)
    print(json.dumps({"status":result["status"],"experiment_id":result["experiment_id"]}))
