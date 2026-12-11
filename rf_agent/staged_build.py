"""Staged RF builds: each physical step is solved and gated before the next one opens.

A plan is a small dependency graph of stages, for example

    50 ohm line -> arm line -> divider unit -> device
    50 ohm line -> SMA launch ----------------^ (device_with_sma)
    line -> layer transition -> stacked device

A stage opens only when every stage it requires has passed its gate on HFSS
evidence. Solves go through the job queue under the plan's own scope and budget;
stages without a registered builder (SMA launches, layer transitions) accept an
externally solved project, which is hashed and gated the same way. Re-solving a
stage marks everything downstream stale so it has to be verified again.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import builder, jobs, stage_gates
from .evidence_reliability import check_physical_validity, parse_touchstone, sha256_file

BASE = builder.ARCHIVE / "staged"
# Kinds a stage must have behind it (directly or transitively) before it can be planned.
PREREQUISITE_KINDS = {
    "line": set(),
    "unit": {"line"},
    "sma_launch": {"line"},
    "transition": {"line"},
    "device": {"unit"},
    "device_with_sma": {"device", "sma_launch"},
    "stacked_device": {"unit", "transition"},
}
QUEUE_KINDS = ("planar_candidate", *jobs.NATIVE_DEVICE_JOBS)
PLAN_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")


class StageLocked(ValueError):
    """The stage cannot be worked on yet; the message says what has to pass first."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(plan_id: str, base: Path) -> Path:
    if not isinstance(plan_id, str) or not PLAN_ID.fullmatch(plan_id):
        raise ValueError("plan_id must be a short ASCII identifier starting with a letter")
    return Path(base) / plan_id / "plan.json"


def _save(plan: dict[str, Any], base: Path, event: dict[str, Any]) -> None:
    path = _path(plan["plan_id"], base)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    with (path.parent / "journal.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"time": _now(), **event}, ensure_ascii=False) + "\n")


def load_plan(plan_id: str, *, base: Path = BASE) -> dict[str, Any]:
    path = _path(plan_id, base)
    if not path.is_file():
        raise ValueError(f"No staged plan named {plan_id}")
    return json.loads(path.read_bytes())


def _ancestors(stages: dict[str, Any], stage_id: str) -> set[str]:
    seen: set[str] = set()
    todo = list(stages[stage_id]["requires"])
    while todo:
        cur = todo.pop()
        if cur not in seen:
            seen.add(cur)
            todo.extend(stages[cur]["requires"])
    return seen


def create_plan(plan_id: str, spec: dict[str, Any], *, base: Path = BASE) -> dict[str, Any]:
    """Freeze a staged plan. spec = {title, solve_budget, stages: [{id, kind, requires, gate, note}]}."""
    if _path(plan_id, base).exists():
        raise ValueError(f"Plan {plan_id} already exists; plans are frozen once created")
    budget = spec.get("solve_budget")
    if type(budget) is not int or not 1 <= budget <= 50:
        raise ValueError("solve_budget must be a whole number of HFSS solves between 1 and 50")
    stages: dict[str, Any] = {}
    for item in spec.get("stages", []):
        sid, kind = item.get("id"), item.get("kind")
        if not isinstance(sid, str) or not PLAN_ID.fullmatch(sid) or sid in stages:
            raise ValueError(f"Stage id {sid!r} must be a unique short ASCII identifier")
        if kind not in PREREQUISITE_KINDS:
            raise ValueError(f"Stage {sid}: kind must be one of {sorted(PREREQUISITE_KINDS)}")
        requires = list(item.get("requires", []))
        if any(r not in stages for r in requires):
            raise ValueError(f"Stage {sid} requires a stage that is not defined before it: {requires}")
        gate = item.get("gate")
        if not isinstance(gate, dict) or len(gate.get("band_ghz", [])) != 2 or not gate.get("checks"):
            raise ValueError(f"Stage {sid} needs a gate with band_ghz and at least one check")
        unknown = [c.get("metric") for c in gate["checks"] if c.get("metric") not in stage_gates.CHECKS]
        if unknown:
            raise ValueError(f"Stage {sid}: unknown gate metrics {unknown}")
        stages[sid] = {"kind": kind, "requires": requires, "gate": gate, "note": item.get("note", ""),
                       "state": "pending", "attempts": []}
    if not stages:
        raise ValueError("A plan needs at least one stage")
    for sid, stage in stages.items():
        behind = {stages[a]["kind"] for a in _ancestors(stages, sid)}
        missing = PREREQUISITE_KINDS[stage["kind"]] - behind
        if missing:
            raise ValueError(
                f"Stage {sid} ({stage['kind']}) must be preceded by a verified {' and '.join(sorted(missing))} stage; "
                "add it to the plan and list it under requires")
    plan = {"schema": "rfdesignbench.staged_plan.v1", "plan_id": plan_id, "title": spec.get("title", plan_id),
            "created": _now(), "solve_budget": budget, "scope": f"staged:{plan_id}", "stages": stages}
    _save(plan, base, {"event": "created"})
    return status(plan_id, base=base)


def _blockers(plan: dict[str, Any], stage_id: str) -> list[str]:
    return [f"{r} is {plan['stages'][r]['state']}" for r in plan["stages"][stage_id]["requires"]
            if plan["stages"][r]["state"] != "passed"]


def status(plan_id: str, *, base: Path = BASE) -> dict[str, Any]:
    """Per-stage state, what blocks it, and the single next action for the plan."""
    plan = load_plan(plan_id, base=base)
    rows, next_action = [], None
    used = sum(1 for s in plan["stages"].values() for a in s["attempts"] if a["source"] == "queue")
    for sid, stage in plan["stages"].items():
        blockers = _blockers(plan, sid)
        last = stage["attempts"][-1] if stage["attempts"] else None
        row = {"id": sid, "kind": stage["kind"], "state": stage["state"], "open": not blockers,
               "blocked_by": blockers, "attempts": len(stage["attempts"]),
               "failed_checks": [c["metric"] for c in (last or {}).get("gate_result", {}).get("checks", [])
                                 if not c["passed"]]}
        rows.append(row)
        if next_action is None and stage["state"] != "passed" and not blockers:
            if stage["state"] == "submitted":
                next_action = f"settle_stage('{plan_id}', '{sid}') once job {last['job_id']} has finished"
            elif stage["state"] == "failed" and (last or {}).get("error"):
                next_action = (f"{sid} has no usable evidence ({last['error']}); fix the cause and "
                               "submit_stage again with a new request_id (stages after it stay closed)")
            elif stage["state"] == "failed":
                next_action = (f"{sid} failed {row['failed_checks']}; change its geometry and submit_stage again "
                               "(stages after it stay closed)")
            else:
                next_action = f"submit_stage or register_external for '{sid}' ({stage['kind']})"
    done = all(s["state"] == "passed" for s in plan["stages"].values())
    return {"plan_id": plan_id, "title": plan["title"], "complete": done, "stages": rows,
            "solves_used": used, "solve_budget": plan["solve_budget"],
            "next_action": "All stages passed their gates." if done else next_action}


def _open_stage(plan: dict[str, Any], stage_id: str) -> dict[str, Any]:
    if stage_id not in plan["stages"]:
        raise ValueError(f"Plan {plan['plan_id']} has no stage {stage_id}; stages: {list(plan['stages'])}")
    blockers = _blockers(plan, stage_id)
    if blockers:
        raise StageLocked(f"Stage {stage_id} is closed: {'; '.join(blockers)}. Pass those stages first.")
    stage = plan["stages"][stage_id]
    if stage["state"] == "submitted":
        raise StageLocked(f"Stage {stage_id} has a job in flight; settle it before submitting again.")
    return stage


def _invalidate_downstream(plan: dict[str, Any], stage_id: str) -> list[str]:
    stale = [sid for sid in plan["stages"]
             if stage_id in _ancestors(plan["stages"], sid) and plan["stages"][sid]["state"] != "pending"]
    for sid in stale:
        plan["stages"][sid]["state"] = "stale"
    return stale


def submit_stage(plan_id: str, stage_id: str, job_kind: str, payload: dict[str, Any], request_id: str, *,
                 base: Path = BASE, jobs_base: Path = jobs.BASE, autostart: bool = True,
                 queue_budget: tuple[str, int] | None = None) -> dict[str, Any]:
    """Queue one HFSS solve for an open stage.

    The plan's own solve_budget always applies. `queue_budget` = (scope, limit) puts the
    job under a host session's queue scope instead of the plan's, so that session can
    follow it with its usual job tools.
    """
    plan = load_plan(plan_id, base=base)
    scope, limit = queue_budget or (plan["scope"], plan["solve_budget"])
    pending = plan["stages"].get(stage_id, {}).get("attempts", [])
    if pending and pending[-1].get("request_id") == request_id and plan["stages"][stage_id]["state"] == "submitted":
        # A repeated submission with the same request ID returns the job already in flight.
        return {"job_id": pending[-1]["job_id"], "stage": stage_id, "stale_downstream": []}
    stage = _open_stage(plan, stage_id)
    if job_kind not in QUEUE_KINDS:
        raise ValueError(f"Stages solve through {QUEUE_KINDS}; use register_external for other builders")
    used = sum(1 for s in plan["stages"].values() for a in s["attempts"] if a["source"] == "queue")
    if used >= plan["solve_budget"]:
        raise jobs.BudgetExceeded(f"Plan {plan_id} has used its {plan['solve_budget']} HFSS solves")
    job = jobs.submit_job(job_kind, payload, request_id=request_id, base=jobs_base, autostart=autostart,
                          tool_budget=(scope, limit, 1))
    if any(a.get("job_id") == job["id"] for s in plan["stages"].values() for a in s["attempts"]):
        raise ValueError(f"Request {request_id} already belongs to job {job['id']} in this plan")
    stage["attempts"].append({"source": "queue", "job_kind": job_kind, "job_id": job["id"], "scope": scope,
                              "request_id": request_id, "submitted": _now()})
    stage["state"] = "submitted"
    stale = _invalidate_downstream(plan, stage_id)
    _save(plan, base, {"event": "submitted", "stage": stage_id, "job_id": job["id"], "stale": stale})
    return {"job_id": job["id"], "stage": stage_id, "stale_downstream": stale}


def _queue_evidence(plan: dict[str, Any], attempt: dict[str, Any], jobs_base: Path) -> dict[str, Any] | None:
    job = jobs.get_job(attempt["job_id"], base=jobs_base, tool_scope=attempt.get("scope", plan["scope"]))
    if job is None:
        raise ValueError("Job is outside this plan's scope")
    if job["state"] in ("queued", "running"):
        return None
    if job["state"] != "completed":
        return {"error": f"job {job['state']}: {job.get('message')}"}
    receipt_path = Path(job["result_path"])
    if sha256_file(receipt_path) != job["result_sha256"]:
        raise ValueError("Job receipt fingerprint mismatch")
    receipt = json.loads(receipt_path.read_bytes())
    if attempt["job_kind"] == "planar_candidate":
        files = {k: (receipt[k], receipt[k + "_sha256"]) for k in ("model", "touchstone")}
    else:
        artifacts = receipt["attempts"][-1]["artifacts"]
        files = {k: (artifacts[k]["path"], artifacts[k]["sha256"]) for k in ("model", "touchstone")}
    return {"model": files["model"][0], "model_sha256": files["model"][1],
            "touchstone": files["touchstone"][0], "touchstone_sha256": files["touchstone"][1],
            "convergence_file": str(Path(files["model"][0]).parent / "convergence.prop")}


def _gate(plan: dict[str, Any], stage_id: str, attempt: dict[str, Any], evidence: dict[str, Any]) -> None:
    stage = plan["stages"][stage_id]
    for kind in ("model", "touchstone"):
        if sha256_file(Path(evidence[kind])) != evidence[kind + "_sha256"]:
            raise ValueError(f"Archived {kind} differs from its recorded hash")
    attempt.update(evidence)
    try:
        attempt["convergence"] = builder._convergence(Path(evidence["convergence_file"]))
        ts = parse_touchstone(Path(evidence["touchstone"]))
        physical = check_physical_validity(ts)
        if not physical["valid"]:
            raise ValueError(f"S parameters fail passivity or reciprocity: {physical}")
        references = {}
        for check in stage["gate"]["checks"]:
            ref_id = check.get("reference_stage")
            if ref_id is None:
                continue
            if ref_id not in stage["requires"]:
                raise ValueError(f"reference_stage {ref_id} must be listed under requires")
            ref = plan["stages"][ref_id]["attempts"][-1]
            if sha256_file(Path(ref["touchstone"])) != ref["touchstone_sha256"]:
                raise ValueError(f"Touchstone of reference stage {ref_id} changed after it passed")
            references[ref_id] = parse_touchstone(Path(ref["touchstone"]))
        attempt["gate_result"] = stage_gates.evaluate_gate(ts, stage["gate"], references)
        stage["state"] = "passed" if attempt["gate_result"]["passed"] else "failed"
    except (ValueError, RuntimeError, OSError) as exc:
        # Unusable evidence is a failed attempt, never a pass and never silently dropped.
        attempt["error"] = f"{type(exc).__name__}: {exc}"
        stage["state"] = "failed"
    attempt["settled"] = _now()


def settle_stage(plan_id: str, stage_id: str, *, base: Path = BASE, jobs_base: Path = jobs.BASE) -> dict[str, Any]:
    """Read the finished job of a submitted stage, verify its files and apply the gate."""
    plan = load_plan(plan_id, base=base)
    stage = plan["stages"].get(stage_id)
    if stage is None or stage["state"] != "submitted":
        raise ValueError(f"Stage {stage_id} has no job waiting to be settled")
    attempt = stage["attempts"][-1]
    evidence = _queue_evidence(plan, attempt, jobs_base)
    if evidence is None:
        return {"stage": stage_id, "state": "submitted", "note": "job still queued or running"}
    if "error" in evidence:
        attempt.update(error=evidence["error"], settled=_now())
        stage["state"] = "failed"
    else:
        _gate(plan, stage_id, attempt, evidence)
    _save(plan, base, {"event": "settled", "stage": stage_id, "state": stage["state"]})
    return stage_report(plan_id, stage_id, base=base)


def register_external(plan_id: str, stage_id: str, model: str, touchstone: str, convergence_file: str, *,
                      base: Path = BASE, root: Path = builder.ROOT) -> dict[str, Any]:
    """Gate an open stage on a project solved outside the queue (SMA launch, layer transition, ...).

    The three files must sit inside the repository; they are hashed now and re-read by the gate.
    """
    plan = load_plan(plan_id, base=base)
    stage = _open_stage(plan, stage_id)
    paths = {}
    for label, raw in (("model", model), ("touchstone", touchstone), ("convergence_file", convergence_file)):
        path = (Path(root) / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        if Path(root).resolve() not in path.parents or not path.is_file():
            raise ValueError(f"{label} must be an existing file inside the repository: {raw}")
        paths[label] = path
    if paths["model"].suffix.lower() != ".aedt" or not re.fullmatch(r"\.s\d+p", paths["touchstone"].suffix.lower()):
        raise ValueError("Expected an .aedt project and an .sNp Touchstone file")
    attempt = {"source": "external", "submitted": _now()}
    stage["attempts"].append(attempt)
    stale = _invalidate_downstream(plan, stage_id)
    _gate(plan, stage_id, attempt, {
        "model": str(paths["model"]), "model_sha256": sha256_file(paths["model"]),
        "touchstone": str(paths["touchstone"]), "touchstone_sha256": sha256_file(paths["touchstone"]),
        "convergence_file": str(paths["convergence_file"])})
    _save(plan, base, {"event": "external", "stage": stage_id, "state": stage["state"], "stale": stale})
    return stage_report(plan_id, stage_id, base=base)


def stage_report(plan_id: str, stage_id: str, *, base: Path = BASE) -> dict[str, Any]:
    """Latest attempt of a stage: evidence paths, gate rows, derived quantities, and what opens next."""
    plan = load_plan(plan_id, base=base)
    stage = plan["stages"][stage_id]
    last = stage["attempts"][-1] if stage["attempts"] else {}
    opened = [sid for sid, s in plan["stages"].items()
              if stage_id in s["requires"] and not _blockers(plan, sid)]
    return {"stage": stage_id, "kind": stage["kind"], "state": stage["state"],
            "model": last.get("model"), "touchstone": last.get("touchstone"),
            "model_sha256": last.get("model_sha256"), "touchstone_sha256": last.get("touchstone_sha256"),
            "convergence": last.get("convergence"), "error": last.get("error"),
            "gate": last.get("gate_result"), "opens": opened if stage["state"] == "passed" else [],
            "next_action": status(plan_id, base=base)["next_action"]}


def handoff(plan_id: str, stage_id: str, *, base: Path = BASE) -> dict[str, Any]:
    """Quantities a passed stage hands to later stages, e.g. measured Z0 and guided wavelength of a line."""
    plan = load_plan(plan_id, base=base)
    stage = plan["stages"][stage_id]
    if stage["state"] != "passed":
        raise StageLocked(f"Stage {stage_id} is {stage['state']}; only a passed stage hands values on")
    last = stage["attempts"][-1]
    return {"stage": stage_id, "derived": last["gate_result"]["derived"],
            "model": last["model"], "touchstone": last["touchstone"],
            "basis": "HFSS solve gated on exported samples; reference planes at the ports"}


def line_gate(band_ghz: list[float], center_ghz: float, length_mm: float, er: float, *, target_ohm: float = 50.0,
              return_loss_db: float = 20.0, z0_tolerance_pct: float = 5.0) -> dict[str, Any]:
    """Default gate of a straight two-port line: match, extracted Z0 and effective permittivity."""
    return {"band_ghz": band_ghz, "center_ghz": center_ghz, "checks": [
        {"metric": "reflection_db", "ports": [1, 2], "max": -abs(return_loss_db)},
        {"metric": "line_z0_ohm", "target": target_ohm, "max_deviation_pct": z0_tolerance_pct,
         "length_mm": length_mm, "er_max": er},
        {"metric": "line_eps_eff", "min": 1.0, "length_mm": length_mm, "er_max": er},
    ]}


def through_gate(band_ghz: list[float], *, return_loss_db: float, insertion_loss_db: float) -> dict[str, Any]:
    """Default gate of a two-port launch or transition measured on its own: match and through loss."""
    return {"band_ghz": band_ghz, "checks": [
        {"metric": "reflection_db", "ports": [1, 2], "max": -abs(return_loss_db)},
        {"metric": "transmission_db", "to": 2, "from": 1, "min": -abs(insertion_loss_db)},
    ]}


def divider_gate(band_ghz: list[float], *, return_loss_db: float = 15.0, isolation_db: float = 15.0,
                 imbalance_db: float = 0.3, phase_deg: float = 5.0, excess_loss_db: float = 0.5) -> dict[str, Any]:
    """Default gate of a three-port equal in-phase divider (P1 input, P2/P3 outputs)."""
    return {"band_ghz": band_ghz, "checks": [
        {"metric": "reflection_db", "ports": [1, 2, 3], "max": -abs(return_loss_db)},
        {"metric": "isolation_db", "ports": [2, 3], "max": -abs(isolation_db)},
        {"metric": "imbalance_db", "outputs": [2, 3], "from": 1, "max": imbalance_db},
        {"metric": "phase_difference_deg", "outputs": [2, 3], "from": 1, "target": 0.0, "max": phase_deg},
        {"metric": "excess_loss_db", "outputs": [2, 3], "from": 1, "max": excess_loss_db},
    ]}
