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
    "antenna_unit": set(),
    "antenna_unit_mod": {"antenna_unit"},
    "antenna_array": {"antenna_unit"},
}
INCREMENTAL_STAGE_KINDS = {
    "unit",
    "device",
    "sma_launch",
    "transition",
    "device_with_sma",
    "stacked_device",
    "antenna_unit_mod",
    "antenna_array",
}
QUEUE_KINDS = ("planar_candidate", *jobs.NATIVE_DEVICE_JOBS)
PLAN_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")


class StageLocked(ValueError):
    """The stage cannot be worked on yet; the message says what has to pass first."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _current_agent_version() -> str:
    ver_file = builder.ROOT / "rf_agent" / "VERSION"
    if ver_file.is_file():
        txt = ver_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return "unknown"


def _validate_derived_from(
    plan: dict[str, Any],
    stage_id: str,
    derived_from: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Verify claimed upstream handoff values against passed ancestor stage derived outputs."""
    if not derived_from:
        return []
    if not isinstance(derived_from, list):
        raise ValueError("derived_from must be a list of {stage, key, value_used} objects")
    ancestors = _ancestors(plan["stages"], stage_id)
    verified: list[dict[str, Any]] = []
    for item in derived_from:
        if not isinstance(item, dict):
            raise ValueError("Each derived_from entry must be a dict")
        up_stage = item.get("stage")
        key = item.get("key")
        val_used = item.get("value_used")
        tol_pct = float(item.get("tol_pct", 5.0))
        if not isinstance(up_stage, str) or up_stage not in ancestors:
            raise ValueError(f"derived_from stage {up_stage!r} is not an upstream ancestor of {stage_id}")
        up_obj = plan["stages"][up_stage]
        if up_obj.get("state") != "passed" or not up_obj.get("attempts"):
            raise StageLocked(f"derived_from upstream stage {up_stage!r} has not passed its gate")
        derived = ((up_obj["attempts"][-1].get("gate_result") or {}).get("derived") or {})
        if not isinstance(key, str) or key not in derived:
            raise ValueError(f"derived_from key {key!r} missing from {up_stage} handoff ({sorted(derived)})")
        actual = derived[key]
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            raise ValueError(f"derived_from key {up_stage}.{key} is not a scalar handoff value")
        if not isinstance(val_used, (int, float)) or isinstance(val_used, bool):
            raise ValueError(f"derived_from value_used for {up_stage}.{key} must be numeric")
        if tol_pct < 0:
            raise ValueError("derived_from tol_pct must be non-negative")
        rel_err_pct = abs(float(val_used) - float(actual)) / max(abs(float(actual)), 1e-9) * 100.0
        if rel_err_pct > tol_pct:
            raise ValueError(
                f"derived_from mismatch for {up_stage}.{key}: used={val_used}, handoff={actual:.6g} "
                f"(rel_err={rel_err_pct:.2f}% > {tol_pct:.2f}%)"
            )
        verified.append({
            "stage": up_stage,
            "key": key,
            "value_used": float(val_used),
            "handoff_value": float(actual),
            "tol_pct": tol_pct,
            "rel_err_pct": round(rel_err_pct, 4),
        })
    return verified


def _path(plan_id: str, base: Path) -> Path:
    if not isinstance(plan_id, str) or not PLAN_ID.fullmatch(plan_id):
        raise ValueError("plan_id must be a short ASCII identifier starting with a letter")
    return Path(base) / plan_id / "plan.json"


def _changelog_path(plan_id: str, base: Path) -> Path:
    return _path(plan_id, base).parent / "design_changelog.jsonl"


def _changelog_md_path(plan_id: str, base: Path) -> Path:
    return _path(plan_id, base).parent / "DESIGN_CHANGELOG.md"


def _normalize_structural_changes(structural_change: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if structural_change is None:
        return []
    raw_items = [structural_change] if isinstance(structural_change, str) else list(structural_change)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        txt = str(item or "").strip()
        if txt and txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out


def design_changelog(plan_id: str, *, base: Path = BASE) -> list[dict[str, Any]]:
    """Read per-design version and structural change log entries."""
    load_plan(plan_id, base=base)
    cpath = _changelog_path(plan_id, base)
    if not cpath.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in cpath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def _render_design_changelog_md(plan: dict[str, Any], entries: list[dict[str, Any]], base: Path) -> Path:
    md_path = _changelog_md_path(plan["plan_id"], base)
    lines = [
        f"# 设计版本与结构更改记录：{plan.get('title') or plan['plan_id']} (`{plan['plan_id']}`)",
        "",
        f"- **创建时间**：`{plan.get('created', '')}`",
        f"- **求解预算**：`{plan.get('solve_budget', '')}` 次",
        "",
        "| 版本 | Agent | 阶段 (`kind`) | 变更类型 | 结构修改说明 | 修改依据 / 原因 | 上游交接引用 | 参数差异 | 状态与 HFSS 证据 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        sc_txt = "; ".join(e.get("structural_changes") or []) or "—"
        rat_txt = str(e.get("rationale") or "—").replace("|", "/").replace("\n", " ")
        df_items = e.get("derived_from") or []
        df_txt = (
            "; ".join(f"{d.get('stage')}.{d.get('key')}={d.get('value_used')}" for d in df_items if isinstance(d, dict))
            or "—"
        ).replace("|", "/")
        pdiff = e.get("parameter_diff")
        pdiff_txt = json.dumps(pdiff, ensure_ascii=False).replace("|", "/") if pdiff else "—"
        ev = e.get("evidence") or {}
        st = str(ev.get("state") or "recorded")
        gp = ev.get("gate_passed")
        gate_str = "PASS" if gp is True else ("FAIL" if gp is False else st)
        arts = []
        if ev.get("model"):
            arts.append(Path(str(ev["model"])).name)
        if ev.get("touchstone"):
            arts.append(Path(str(ev["touchstone"])).name)
        ev_txt = f"{gate_str}" + (f" ({', '.join(arts)})" if arts else "")
        lines.append(
            f"| {e.get('version')} | `{e.get('agent_version', '—')}` | `{e.get('stage_id')}` (`{e.get('stage_kind')}`) | `{e.get('change_type')}` | "
            f"{sc_txt.replace('|', '/')} | {rat_txt} | `{df_txt}` | `{pdiff_txt}` | {ev_txt} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _write_changelog_entries(plan: dict[str, Any], entries: list[dict[str, Any]], base: Path) -> None:
    cpath = _changelog_path(plan["plan_id"], base)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n" for e in entries)
    cpath.write_text(text, encoding="utf-8")
    _render_design_changelog_md(plan, entries, base)


def record_design_change(
    plan_id: str,
    stage_id: str,
    *,
    change_type: str,
    structural_changes: str | list[str] | tuple[str, ...] | None,
    rationale: str = "",
    parameter_diff: dict[str, Any] | None = None,
    derived_from: list[dict[str, Any]] | None = None,
    parent_version: str | None = None,
    attempt_index: int | None = None,
    evidence: dict[str, Any] | None = None,
    base: Path = BASE,
) -> dict[str, Any]:
    """Append a versioned structural/design changelog entry and update DESIGN_CHANGELOG.md."""
    plan = load_plan(plan_id, base=base)
    if stage_id not in plan["stages"]:
        raise ValueError(f"Plan {plan_id} has no stage {stage_id}")
    stage = plan["stages"][stage_id]
    entries = design_changelog(plan_id, base=base)
    ver = f"v{len(entries) + 1}"
    inferred_parent = parent_version
    if inferred_parent is None:
        same_stage = [e["version"] for e in entries if e.get("stage_id") == stage_id]
        if same_stage:
            inferred_parent = same_stage[-1]
        else:
            req_ids = list(stage.get("requires") or [])
            req_entries = [e["version"] for e in entries if e.get("stage_id") in req_ids]
            if req_entries:
                inferred_parent = req_entries[-1]
    entry: dict[str, Any] = {
        "schema": "rfdesignbench.design_change.v1",
        "version": ver,
        "agent_version": _current_agent_version(),
        "time": _now(),
        "plan_id": plan_id,
        "stage_id": stage_id,
        "stage_kind": stage["kind"],
        "change_type": str(change_type),
        "structural_changes": _normalize_structural_changes(structural_changes),
        "rationale": str(rationale or "").strip(),
        "derived_from": list(derived_from) if derived_from else [],
        "parameter_diff": dict(parameter_diff) if isinstance(parameter_diff, dict) else None,
        "parent_version": inferred_parent,
        "attempt_index": attempt_index,
        "evidence": dict(evidence) if isinstance(evidence, dict) else {},
    }
    entries.append(entry)
    _write_changelog_entries(plan, entries, base)
    return entry


def _update_attempt_changelog_evidence(
    plan: dict[str, Any],
    stage_id: str,
    attempt_index: int,
    evidence: dict[str, Any],
    base: Path,
) -> None:
    entries = design_changelog(plan["plan_id"], base=base)
    updated = False
    for entry in reversed(entries):
        if entry.get("stage_id") == stage_id and entry.get("attempt_index") == attempt_index:
            ev = dict(entry.get("evidence") or {})
            ev.update(evidence)
            entry["evidence"] = ev
            entry["settled_at"] = _now()
            updated = True
            break
    if updated:
        _write_changelog_entries(plan, entries, base)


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
                 queue_budget: tuple[str, int] | None = None,
                 structural_change: str | list[str] | tuple[str, ...] | None = None,
                 change_type: str | None = None,
                 change_rationale: str | None = None,
                 parameter_diff: dict[str, Any] | None = None,
                 derived_from: list[dict[str, Any]] | None = None) -> dict[str, Any]:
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
    verified_derived = _validate_derived_from(plan, stage_id, derived_from)
    if job_kind not in QUEUE_KINDS:
        raise ValueError(f"Stages solve through {QUEUE_KINDS}; use register_external for other builders")
    used = sum(1 for s in plan["stages"].values() for a in s["attempts"] if a["source"] == "queue")
    if used >= plan["solve_budget"]:
        raise jobs.BudgetExceeded(f"Plan {plan_id} has used its {plan['solve_budget']} HFSS solves")
    job = jobs.submit_job(job_kind, payload, request_id=request_id, base=jobs_base, autostart=autostart,
                          tool_budget=(scope, limit, 1))
    if any(a.get("job_id") == job["id"] for s in plan["stages"].values() for a in s["attempts"]):
        raise ValueError(f"Request {request_id} already belongs to job {job['id']} in this plan")
    sc_list = _normalize_structural_changes(structural_change)
    attempt_idx = len(stage["attempts"]) + 1
    stage["attempts"].append({"source": "queue", "job_kind": job_kind, "job_id": job["id"], "scope": scope,
                              "request_id": request_id, "submitted": _now(),
                              "structural_changes": sc_list,
                              "change_rationale": str(change_rationale or "").strip(),
                              "derived_from": verified_derived})
    stage["state"] = "submitted"
    stale = _invalidate_downstream(plan, stage_id)
    _save(plan, base, {"event": "submitted", "stage": stage_id, "job_id": job["id"], "stale": stale})
    inferred_type = change_type or (
        "baseline_unit" if stage["kind"] in ("line", "antenna_unit") else "structural_revision"
    )
    changelog_entry = record_design_change(
        plan_id,
        stage_id,
        change_type=inferred_type,
        structural_changes=sc_list,
        rationale=change_rationale or stage.get("note", ""),
        parameter_diff=parameter_diff,
        derived_from=verified_derived,
        attempt_index=attempt_idx,
        evidence={"state": "submitted", "job_id": job["id"]},
        base=base,
    )
    return {"job_id": job["id"], "stage": stage_id, "stale_downstream": stale, "version": changelog_entry["version"]}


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
    attempt_idx = len(stage["attempts"])
    evidence = _queue_evidence(plan, attempt, jobs_base)
    if evidence is None:
        return {"stage": stage_id, "state": "submitted", "note": "job still queued or running"}
    if "error" in evidence:
        attempt.update(error=evidence["error"], settled=_now())
        stage["state"] = "failed"
    else:
        _gate(plan, stage_id, attempt, evidence)
    _save(plan, base, {"event": "settled", "stage": stage_id, "state": stage["state"]})
    _update_attempt_changelog_evidence(
        plan,
        stage_id,
        attempt_idx,
        {
            "state": stage["state"],
            "gate_passed": (attempt.get("gate_result") or {}).get("passed"),
            "model": attempt.get("model"),
            "touchstone": attempt.get("touchstone"),
            "error": attempt.get("error"),
        },
        base,
    )
    return stage_report(plan_id, stage_id, base=base)


def register_external(plan_id: str, stage_id: str, model: str, touchstone: str, convergence_file: str, *,
                      base: Path = BASE, root: Path = builder.ROOT,
                      structural_change: str | list[str] | tuple[str, ...] | None = None,
                      change_type: str | None = None,
                      change_rationale: str | None = None,
                      parameter_diff: dict[str, Any] | None = None,
                      derived_from: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Gate an open stage on a project solved outside the queue (SMA launch, layer transition, ...).

    The three files must sit inside the repository; they are hashed now and re-read by the gate.
    """
    plan = load_plan(plan_id, base=base)
    stage = _open_stage(plan, stage_id)
    verified_derived = _validate_derived_from(plan, stage_id, derived_from)
    paths = {}
    for label, raw in (("model", model), ("touchstone", touchstone), ("convergence_file", convergence_file)):
        path = (Path(root) / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        if Path(root).resolve() not in path.parents or not path.is_file():
            raise ValueError(f"{label} must be an existing file inside the repository: {raw}")
        paths[label] = path
    if paths["model"].suffix.lower() != ".aedt" or not re.fullmatch(r"\.s\d+p", paths["touchstone"].suffix.lower()):
        raise ValueError("Expected an .aedt project and an .sNp Touchstone file")
    sc_list = _normalize_structural_changes(structural_change)
    attempt = {
        "source": "external",
        "submitted": _now(),
        "structural_changes": sc_list,
        "change_rationale": str(change_rationale or "").strip(),
        "derived_from": verified_derived,
    }
    stage["attempts"].append(attempt)
    attempt_idx = len(stage["attempts"])
    stale = _invalidate_downstream(plan, stage_id)
    _gate(plan, stage_id, attempt, {
        "model": str(paths["model"]), "model_sha256": sha256_file(paths["model"]),
        "touchstone": str(paths["touchstone"]), "touchstone_sha256": sha256_file(paths["touchstone"]),
        "convergence_file": str(paths["convergence_file"])})
    _save(plan, base, {"event": "external", "stage": stage_id, "state": stage["state"], "stale": stale})
    inferred_type = change_type or (
        "baseline_unit" if stage["kind"] in ("line", "antenna_unit") else "structural_revision"
    )
    record_design_change(
        plan_id,
        stage_id,
        change_type=inferred_type,
        structural_changes=sc_list,
        rationale=change_rationale or stage.get("note", ""),
        parameter_diff=parameter_diff,
        derived_from=verified_derived,
        attempt_index=attempt_idx,
        evidence={
            "state": stage["state"],
            "gate_passed": (attempt.get("gate_result") or {}).get("passed"),
            "model": attempt.get("model"),
            "touchstone": attempt.get("touchstone"),
            "error": attempt.get("error"),
        },
        base=base,
    )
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


def audit_workflow(plan_id: str, *, base: Path = BASE, require_structural_log: bool = True) -> dict[str, Any]:
    """Audit bottom-up staged build ordering, versioned changelogs, structural docs, and HFSS evidence."""
    plan = load_plan(plan_id, base=base)
    stages = plan["stages"]
    entries = design_changelog(plan_id, base=base)

    # 1. Bottom-up prerequisite graph check
    prereq_failures: list[str] = []
    for sid, stage in stages.items():
        behind = {stages[a]["kind"] for a in _ancestors(stages, sid)}
        missing = PREREQUISITE_KINDS[stage["kind"]] - behind
        if missing:
            prereq_failures.append(f"{sid} ({stage['kind']}) missing {sorted(missing)}")

    # 2. Replay journal.jsonl to verify no downstream stage was submitted/external while requires != passed
    jpath = _path(plan_id, base).parent / "journal.jsonl"
    premature_failures: list[str] = []
    sim_states = {sid: "pending" for sid in stages}
    if jpath.is_file():
        for raw in jpath.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            ev = json.loads(raw)
            etype = ev.get("event")
            sid = ev.get("stage")
            if etype in ("submitted", "external") and sid in stages:
                for req in stages[sid].get("requires") or []:
                    if sim_states.get(req) != "passed":
                        premature_failures.append(f"{sid} {etype} while {req}={sim_states.get(req)}")
                sim_states[sid] = "submitted" if etype == "submitted" else str(ev.get("state") or "failed")
                for st_sid in ev.get("stale") or []:
                    if st_sid in sim_states:
                        sim_states[st_sid] = "stale"
            elif etype == "settled" and sid in stages:
                sim_states[sid] = str(ev.get("state") or "failed")

    # 3 & 4. Version log completeness & structural documentation on incremental/composite stages
    logged_keys = {(e.get("stage_id"), e.get("attempt_index")): e for e in entries}
    missing_logs: list[str] = []
    missing_struct_docs: list[str] = []
    for sid, stage in stages.items():
        for idx, _att in enumerate(stage.get("attempts") or [], 1):
            entry = logged_keys.get((sid, idx))
            if entry is None:
                missing_logs.append(f"{sid}#{idx}")
                continue
            if require_structural_log and stage["kind"] in INCREMENTAL_STAGE_KINDS:
                has_sc = bool(entry.get("structural_changes"))
                has_why = bool(entry.get("rationale") or entry.get("parameter_diff"))
                if not (has_sc and has_why):
                    missing_struct_docs.append(f"{sid}#{idx} ({entry.get('version')})")

    # 5. HFSS evidence check on every passed stage
    evidence_failures: list[str] = []
    for sid, stage in stages.items():
        if stage.get("state") != "passed":
            continue
        att = stage["attempts"][-1] if stage.get("attempts") else {}
        gr = att.get("gate_result") or {}
        if not (
            att.get("model")
            and att.get("touchstone")
            and att.get("model_sha256")
            and att.get("touchstone_sha256")
            and gr.get("passed") is True
        ):
            evidence_failures.append(sid)

    checks = [
        {"check": "bottom_up_prerequisites_valid", "passed": not prereq_failures, "detail": prereq_failures},
        {"check": "no_premature_downstream_submission", "passed": not premature_failures, "detail": premature_failures},
        {"check": "every_attempt_version_logged", "passed": not missing_logs, "detail": missing_logs},
        {"check": "structural_changes_documented", "passed": not missing_struct_docs, "detail": missing_struct_docs},
        {"check": "hfss_evidence_verified", "passed": not evidence_failures, "detail": evidence_failures},
    ]
    failed = [c["check"] for c in checks if not c["passed"]]
    return {
        "plan_id": plan_id,
        "passed": not failed,
        "checks": checks,
        "failed_checks": failed,
        "changelog_count": len(entries),
        "changelog_md": str(_changelog_md_path(plan_id, base)),
    }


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


def antenna_unit_gate(band_ghz: list[float], *, return_loss_db: float = 10.0) -> dict[str, Any]:
    """Default S-parameter match gate of a single-port antenna unit or modified antenna element."""
    return {"band_ghz": band_ghz, "checks": [
        {"metric": "reflection_db", "ports": [1], "max": -abs(return_loss_db)},
    ]}


def antenna_array_gate(
    band_ghz: list[float],
    ports: list[int],
    *,
    return_loss_db: float = 10.0,
    mutual_coupling_db: float = 15.0,
    active_reflection_db: float = 10.0,
) -> dict[str, Any]:
    """Default multi-port S-parameter gate of an antenna array: port RL, mutual coupling, and active reflection."""
    return {
        "band_ghz": band_ghz,
        "checks": [
            {"metric": "reflection_db", "ports": ports, "max": -abs(return_loss_db)},
            {"metric": "mutual_coupling_db", "ports": ports, "max": -abs(mutual_coupling_db)},
            {"metric": "active_reflection_db", "ports": ports, "max": -abs(active_reflection_db)},
        ],
    }
