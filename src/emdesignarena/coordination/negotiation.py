"""Evidence-bound local-budget negotiation; system thresholds stay immutable."""
from dataclasses import asdict, dataclass, replace
import math

from ..contracts import ContractError
from ..contracts.hierarchy import _number, _text
from ..contracts.requirement_budget import AllocationRevision
from .propagation import check_allocation


@dataclass(frozen=True)
class LocalObservation:
    budget_hash: str
    requirement_id: str
    module_id: str
    module_hash: str
    condition_id: str
    value: float
    unit: str
    local_definition: str
    validity: str
    evidence_ref: str

    def __post_init__(self):
        for key in ("budget_hash", "requirement_id", "module_id", "module_hash", "condition_id", "unit", "local_definition", "evidence_ref"):
            _text(getattr(self, key), key)
        _number(self.value, "observation.value")
        if self.value < 0 or self.validity not in {"PASS", "FAIL", "UNKNOWN"}:
            raise ContractError("nonnegative local loss/error and explicit validity required")


def negotiate_transfer(budget, allocation, spec, paths, observations, *, requirement_id,
                       donor_module, receiver_module, amount, donor_headroom=0.0):
    _number(amount, "transfer.amount", positive=True)
    _number(donor_headroom, "donor_headroom")
    if donor_headroom < 0 or donor_module == receiver_module:
        raise ContractError("distinct donor/receiver and nonnegative headroom required")
    before = check_allocation(budget, allocation, spec, paths)
    if before["status"] != "PLANNING_FEASIBLE":
        return {"status": "REJECTED", "reason": "starting allocation invalid/infeasible", "checks": before}
    req = next((r for r in budget.requirements if r.requirement_id == requirement_id), None)
    if req is None or req.aggregation not in {"matched_path_bound", "absolute_error_bound"}:
        raise ContractError("only explicit additive planning bounds can be negotiated")
    values = {}
    for obs in observations:
        if type(obs) is not LocalObservation:
            raise ContractError("typed local observations required")
        key = (obs.requirement_id, obs.module_id, obs.condition_id)
        if key in values:
            raise ContractError("duplicate observation for metric/module/condition")
        values[key] = obs
    entries = { (a.requirement_id, a.module_id, a.condition_id): a for a in allocation.allocations }
    evidence = []
    for condition in budget.conditions:
        for module in (donor_module, receiver_module):
            key = (requirement_id, module, condition.condition_id)
            entry, obs = entries.get(key), values.get(key)
            if entry is None or obs is None or obs.validity != "PASS" or obs.budget_hash != budget.identity or obs.module_hash != entry.module_hash or obs.unit != entry.unit or obs.local_definition != entry.local_definition:
                return {"status": "NEEDS_EVIDENCE", "reason": f"complete matching valid evidence required: {key}"}
            proposed = entry.max_value + (amount if module == receiver_module else -amount)
            required = obs.value + (donor_headroom if module == donor_module else 0)
            if proposed < required - 1e-12:
                return {"status": "REJECTED", "reason": f"insufficient all-condition margin: {key}"}
            evidence.append(obs.evidence_ref)
    patched = tuple(replace(a, max_value=a.max_value + (amount if a.module_id == receiver_module else -amount))
                    if a.requirement_id == requirement_id and a.module_id in {donor_module, receiver_module} else a for a in allocation.allocations)
    revision = AllocationRevision(budget.identity, allocation.revision + 1, allocation.identity,
                                  patched, allocation.reserves,
                                  f"transfer {amount} {req.unit}: {donor_module} -> {receiver_module}; system thresholds unchanged",
                                  tuple(sorted(set(evidence))))
    after = check_allocation(budget, revision, spec, paths)
    if after["status"] != "PLANNING_FEASIBLE":
        return {"status": "REJECTED", "reason": "transfer violates another actual path", "checks": after}
    return {"status": "PROPOSED_REQUIRES_SYSTEM_VERIFICATION", "revision": revision,
            "allocation_hash": revision.identity, "checks": after, "physics_verified": False,
            "task_hash": budget.task_hash, "budget_hash": budget.identity}


def pareto_front(candidates, objective_names):
    """Minimization of finite, complete metrics within one local context only."""
    if not candidates or not objective_names or len(set(objective_names)) != len(objective_names):
        raise ContractError("nonempty candidate/objective set required")
    context = candidates[0].get("context_hash")
    if not context or len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ContractError("unique candidates and explicit shared context required")
    for c in candidates:
        if c.get("context_hash") != context or not c.get("evidence_ref"):
            raise ContractError("Pareto comparison requires same module/condition context and evidence refs")
        for name in objective_names:
            _number(c["metrics"].get(name), name)
    return tuple(c["candidate_id"] for c in candidates if not any(
        all(d["metrics"][n] <= c["metrics"][n] for n in objective_names)
        and any(d["metrics"][n] < c["metrics"][n] for n in objective_names) for d in candidates))


def finite_difference(base, perturbed, *, delta, parameter_kind, base_context,
                      perturbed_context, base_evidence, perturbed_evidence):
    """Derivatives of already frozen signed constraints, not invented signs."""
    if parameter_kind != "continuous":
        return {"status": "UNSUPPORTED", "reason": "enumerate discrete topology/control candidates"}
    _number(delta, "delta")
    if delta == 0 or base_context != perturbed_context or not base_context or not base_evidence or not perturbed_evidence:
        return {"status": "UNKNOWN", "reason": "nonzero controlled perturbation and matching evidenced context required"}
    if set(base) != set(perturbed) or not base:
        return {"status": "UNKNOWN", "reason": "complete same constraint vector required"}
    for value in (*base.values(), *perturbed.values()):
        _number(value, "constraint residual")
    return {"status": "ESTIMATED", "derivatives": {k: (perturbed[k] - base[k]) / delta for k in base},
            "evidence_refs": [base_evidence, perturbed_evidence], "delta": delta,
            "note": "forward local estimate, not a global monotonicity or optimality guarantee"}


def coordination_action(*, data_validity, system_violation, transfer_status=None, local_repair_available=False, remaining_attempts=0):
    if system_violation is not None and type(system_violation) is not bool or type(local_repair_available) is not bool:
        raise ContractError("explicit boolean/unknown system violation and boolean repair flag required")
    if data_validity != "PASS":
        return "ACQUIRE_EVIDENCE"
    if type(remaining_attempts) is not int or remaining_attempts < 0:
        raise ContractError("explicit nonnegative remaining attempts required")
    if system_violation is None:
        return "ACQUIRE_EVIDENCE"
    if system_violation is False:
        return "FREEZE_FOR_INDEPENDENT_ACCEPTANCE"
    if transfer_status == "PROPOSED_REQUIRES_SYSTEM_VERIFICATION":
        return "BUDGET_REALLOCATION"
    if local_repair_available and remaining_attempts:
        return "LOCAL_REPAIR"
    return "ARCHITECTURE_REPLANNING" if remaining_attempts else "BUDGET_EXHAUSTED"
