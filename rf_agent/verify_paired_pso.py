"""Replay both arms of the preregistered RF/HFSS paired experiment from disk."""
import argparse
import json
from pathlib import Path
import random

from . import feedback_loop as fb
from . import paired_pso
from .records import read_feedback
from .verify_controller import replay as replay_roles, require


def _observe(run_id):
    item = fb.inspect_run(fb.ARCHIVE / run_id)
    report = read_feedback("rf:" + run_id, item["geometry_ir"]["design_id"])
    require(report["metrics"] == item["metrics"] and report["pvs"] == item["pvs"],
            "S4P replay disagrees with the registered design objects")
    return item


def _check_box(parent, child, proposal, bounds):
    key = proposal["parameter"]
    require(key in bounds and proposal["old_mm"] == parent["geometry_ir"]["parameters"][key]
            and proposal["new_mm"] != proposal["old_mm"], "Invalid single-coordinate proposal")
    for key, (low, high) in bounds.items():
        value = child["geometry_ir"]["parameters"][key]
        require(low <= value <= high and round(value, 1) == value, "Candidate left the grid or box")
    fb.verify_intervention(parent, child, proposal)
    before = fb.read_json(Path(parent["run_dir"]) / "evidence.json")
    after = fb.read_json(Path(child["run_dir"]) / "evidence.json")
    require(all(before[k] == after[k] for k in ("solver", "pyaedt_version"))
            and all(before["preflight"][k] == after["preflight"][k] for k in
                    ("port_roles", "adaptive", "sweep", "units", "grid_mm", "copper_thickness_mm", "material")),
            "Solver build, material, port roles, adaptive settings or sweep changed")


def _cost_summary(arm, start, delivered, calls, stop, controller=None):
    return {"charged_solves": len(calls), "elapsed_wall_s": arm["elapsed_wall_s"],
            "stop_reason": stop, "delivered_run": delivered["run_id"], "pvs": delivered["pvs"],
            "delta_pvs": delivered["pvs"] - start["pvs"],
            "constraints_satisfied": sum(m["passed"] for m in delivered["metrics"]),
            "all_constraints_passed": delivered["passed"], "evidence": delivered["evidence"],
            "replayed_runs": calls, "controller": controller}


def verify(result_file):
    result_file = Path(result_file).resolve(strict=True)
    saved = fb.read_json(result_file)
    spec = fb.read_json(paired_pso.SPEC)
    for name in ("paired_pso.py", "feedback_loop.py", "controller.py"):
        require(fb.digest(result_file.parent / "source" / name) == saved["method_files_sha256"][name],
                f"Archived implementation changed: {name}")
    require(saved["status"] == "completed" and saved["protocol"] == spec
            and saved["protocol_sha256"] == fb.digest(paired_pso.SPEC), "Protocol or experiment status differs")
    start = _observe(spec["case"])
    require(saved["start"] == start and not start["passed"] and saved["score_protocol_sha256"] == start["protocol_sha256"]
            and saved["evaluator_sha256"] == fb.digest(fb.ROOT / "phase0/scripts/compute_s4p_metrics.py"),
            "Invalid shared starting point or scoring implementation")
    bounds = {key: [round(start["geometry_ir"]["parameters"][key] + sign * delta, 1)
                    for sign in (-1, 1)] for key, delta in spec["bounds_relative_to_start_mm"].items()}
    require(bounds == saved["bounds_mm"], "Arm search spaces differ")
    budget = spec["budget_per_method"]
    arms = saved["arms"]
    pso = fb.read_json(Path(arms["PSO"]["ledger"]))
    require(pso["status"] == "completed" and pso["budget"] == budget
            and pso["starting_run"] == start["run_id"], "Invalid swarm ledger")
    tracker, swarm = {}, start
    personal, velocities = {}, {}
    cfg = spec["pso"]
    rng = random.Random(cfg["seed"])
    grid = [(round(a * 10), round(b * 10)) for a, b in bounds.values()]
    pso_runs = []
    for number, move in enumerate(pso["calls"]):
        count = number + 1
        gen, particle = divmod(number, spec["pso"]["particles"])
        require(gen < spec["pso"]["generations"] and (move["call"], move["generation"], move["particle"])
                == (count, gen + 1, particle + 1), "Swarm sequence differs from protocol")
        source = tracker.get(particle, start)
        require(move["status"] == "scored" and move["run_id"] not in pso_runs
                and move["parent_run"] == source["run_id"] and move["incumbent_before"] == swarm["run_id"],
                "Swarm parent, incumbent or call charge is inconsistent")
        x = paired_pso._ticks(source, bounds)
        target = x.copy()
        if particle == 0:
            global_position = paired_pso._ticks(swarm, bounds)
        if gen == 0:
            dim = particle
            low, high = grid[dim]
            target[dim] = rng.choice([n for n in range(low, high + 1) if n != x[dim]])
            velocity = [0.] * len(x)
            velocity[dim] = (target[dim] - x[dim]) / 2
        else:
            best = paired_pso._ticks(personal[particle], bounds)
            velocity = [cfg["inertia"] * old + cfg["cognitive"] * rng.random() * (p - here)
                        + cfg["social"] * rng.random() * (g - here)
                        for old, here, p, g in zip(velocities[particle], x, best, global_position, strict=True)]
            dim = max(range(len(x)), key=lambda k: abs(velocity[k]) / (grid[k][1] - grid[k][0]))
            low, high = grid[dim]
            step = round(velocity[dim]) or (1 if velocity[dim] >= 0 else -1)
            target[dim] = min(high, max(low, x[dim] + step))
            if target[dim] == x[dim]:
                target[dim] += 1 if x[dim] == low else -1
        require(target == move["position_ticks"] and velocity == move["velocity_ticks"],
                "Particle velocity or position disagrees with the seeded update equation")
        child = _observe(move["run_id"])
        _check_box(source, child, move["proposal"], bounds)
        decision = fb.compare(swarm, child)
        require(move["fitness"] == child["pvs"] and move["passed"] == child["passed"]
                and move["position_ticks"] == paired_pso._ticks(child, bounds)
                and move["comparison"] == decision and move["evidence"] == child["evidence"],
                "Swarm evaluation differs from the solved model")
        if decision["decision"] == "accept":
            swarm = child
        require(move["incumbent_after"] == swarm["run_id"], "Swarm replacement rule violated")
        if particle not in personal:
            personal[particle] = start
        if fb.compare(personal[particle], child)["decision"] == "accept":
            personal[particle] = child
        velocities[particle] = velocity
        tracker[particle] = child
        pso_runs.append(child["run_id"])
    require(len(pso_runs) == pso["charged_solves"] == arms["PSO"]["charged_solves"] <= budget
            and arms["PSO"]["delivered"] == swarm and (swarm["passed"] or len(pso_runs) == budget),
            "Incorrect numerical result or uncharged solve")

    arm = arms["Full_PVDA"]
    role = replay_roles(arm["controller"])
    flow = fb.read_json(Path(arm["controller"]))
    model = saved["full_pvda_inference"]
    require(all(r["model"] == model["model"] for r in flow["roles"]) and
            fb.digest(fb.ROOT / "phase1/local_model_runtime.json") == model["profile_sha256"] and
            fb.read_json(fb.ROOT / "phase1/dsh_commit.json")["commit"] == model["dsh_commit"],
            "Controller role model, declared weight profile or pinned DSH revision differs")
    replay = fb.verify_trajectory(arm["ledger"])
    trace = fb.read_json(Path(arm["ledger"]))
    require(trace["baseline"] == start and trace["max_repair_solves"] == budget
            and trace["bounds_mm"] == bounds and replay["fault_solves"] == 0,
            "Live controller used a different budget, search space or input")
    current, excluded = start, set()
    live_runs = []
    for event in trace["events"]:
        proposal = event["proposal"]
        child = _observe(event["run_id"])
        options = fb.repair_options(current, excluded, bounds)
        require(proposal in options, "Live model selected an unlisted proposal")
        _check_box(current, child, proposal, bounds)
        if fb.compare(current, child)["decision"] == "accept":
            current = child
            excluded.clear()
        else:
            excluded.add(proposal["parameter"])
        live_runs.append(child["run_id"])
    require(len(set(live_runs + pso_runs)) == len(live_runs + pso_runs)
            and len(live_runs) == replay["repair_solves"] == arm["charged_solves"] <= budget
            and current == arm["delivered"] and role["final_run"] == current["run_id"],
            "Incorrect controller result, duplicate or uncharged solve")
    no_more = not fb.repair_options(current, excluded, bounds)
    require(len(live_runs) == budget or current["passed"] or no_more, "Unexplained early stop")
    live_stop = "all_constraints_passed" if current["passed"] else (
        "budget_spent" if len(live_runs) == budget else "remaining_budget_without_admissible_proposal")
    return {"verified": True, "result_sha256": fb.digest(result_file), "starting_run": start["run_id"],
            "start_pvs": start["pvs"], "start_evidence": start["evidence"], "bounds_mm": bounds,
            "budget_per_method": budget, "arms": {
                "PSO": _cost_summary(arms["PSO"], start, swarm, pso_runs,
                                     "all_constraints_passed" if swarm["passed"] else "budget_spent"),
                "Full_PVDA": _cost_summary(arm, start, current, live_runs, live_stop, role)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verification = verify(args.result)
    if args.output:
        fb.save(args.output, verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))
