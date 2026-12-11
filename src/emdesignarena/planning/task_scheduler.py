"""Pure task-DAG validation/readiness; no execution or fabricated solver result."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..contracts import ContractError


@dataclass(frozen=True)
class DesignTask:
    task_id: str
    kind: str
    backend: str
    target_keys: tuple[str, ...]
    depends_on: tuple[str, ...]
    evidence_scope: str
    calls_reserved: int
    purpose: str


def topological_batches(tasks: tuple[DesignTask, ...]) -> tuple[tuple[str, ...], ...]:
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ContractError("duplicate task ID")
    for task in tasks:
        if (type(task.calls_reserved) is not int or task.calls_reserved < 0
                or len(set(task.depends_on)) != len(task.depends_on)):
            raise ContractError("invalid task resource reservation or repeated dependency")
        if set(task.depends_on) - by_id.keys():
            raise ContractError(f"unknown dependency for {task.task_id}")
    remaining = set(by_id)
    done = set()
    batches = []
    while remaining:
        ready = tuple(sorted(k for k in remaining if set(by_id[k].depends_on) <= done))
        if not ready:
            raise ContractError("task dependency cycle; coupling must become a joint task")
        batches.append(ready)
        done.update(ready)
        remaining.difference_update(ready)
    return tuple(batches)


def ready_tasks(tasks: tuple[DesignTask, ...], completed: set[str], running: set[str] | None = None) -> tuple[str, ...]:
    topological_batches(tasks)
    known = {t.task_id for t in tasks}
    running = running or set()
    if (completed | running) - known or completed & running:
        raise ContractError("unknown or contradictory task state")
    # Completion markers must be dependency-closed; not model-authored claims.
    for task in tasks:
        if task.task_id in completed | running and not set(task.depends_on) <= completed:
            raise ContractError("task state violates dependency order")
    return tuple(sorted(t.task_id for t in tasks if t.task_id not in completed | running and set(t.depends_on) <= completed))


def replan_tasks(tasks: tuple[DesignTask, ...], dirty_keys: frozenset[str], completed: set[str]) -> dict:
    topological_batches(tasks)
    ready_tasks(tasks, completed)
    dirty = {t.task_id for t in tasks if set(t.target_keys) & dirty_keys}
    for batch in topological_batches(tasks):
        for key in batch:
            task = next(t for t in tasks if t.task_id == key)
            if set(task.depends_on) & dirty:
                dirty.add(key)
    preserved = completed - dirty
    return {"invalidated_tasks": sorted(dirty), "preserved_completed": sorted(preserved),
            "ready_tasks": list(ready_tasks(tasks, preserved)), "solver_started": False}


def task_dicts(tasks):
    return [asdict(t) for t in tasks]
