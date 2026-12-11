"""Feasible weighted path allocation baseline, not a global optimizer."""
from dataclasses import asdict

from ..contracts import ContractError, canonical_hash
from ..contracts.hierarchy import _number
from ..contracts.requirement_budget import AllocationRevision, LocalAllocation
from .propagation import check_allocation


def allocate_path_bounds(budget, spec, paths, *, weights, reserves, local_definitions):
    """Normalize explicit engineering weights by the heaviest actual path.

    Each instance receives one contract per condition, shared across all paths
    using it. Nonadditive requirements produce system checks, not scalar sums.
    """
    members = set(m for p in paths for m in p.modules)
    modules = {m.instance_id: m for m in spec.modules if m.kind != "assembly"}
    if not paths or not members <= modules.keys():
        raise ContractError("existing physical module paths required")
    entries = []
    reserve_rows = []
    for req in budget.requirements:
        if req.aggregation not in {"matched_path_bound", "absolute_error_bound"}:
            continue
        provided = weights.get(req.requirement_id)
        if not isinstance(provided, dict) or set(provided) != members:
            raise ContractError("explicit per-instance weights must cover exact path members")
        for value in provided.values():
            _number(value, "allocation weight", positive=True)
        normalization = max(sum(provided[m] for m in path.modules) for path in paths)
        for condition in budget.conditions:
            key = (req.requirement_id, condition.condition_id)
            if key not in reserves:
                raise ContractError("explicit reserve required for every additive metric/condition")
            reserve = reserves[key]
            _number(reserve, "reserve")
            if not 0 <= reserve <= req.limit:
                raise ContractError("reserve outside metric bound")
            reserve_rows.append((req.requirement_id, condition.condition_id, reserve))
            for member in sorted(members):
                definition = local_definitions.get((req.requirement_id, member))
                if not definition:
                    raise ContractError("explicit local normalization/definition required")
                entries.append(LocalAllocation(req.requirement_id, member, canonical_hash(asdict(modules[member])),
                    condition.condition_id, (req.limit - reserve) * provided[member] / normalization,
                    req.unit, definition))
    revision = AllocationRevision(budget.identity, 1, None, tuple(entries), tuple(reserve_rows),
                                  "explicit weighted actual-path allocation; no global optimality claim", ())
    report = check_allocation(budget, revision, spec, paths)
    if report["status"] != "PLANNING_FEASIBLE":
        raise ContractError(f"weighted allocation failed deterministic validation: {report}")
    return revision
