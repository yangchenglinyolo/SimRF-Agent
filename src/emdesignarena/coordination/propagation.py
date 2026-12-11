"""Bounded simple-path tracing and explicit per-instance budget feasibility."""
from dataclasses import asdict

from ..contracts import ContractError, canonical_hash
from ..contracts.requirement_budget import SignalPath
from ..system_graph import validate_system


def trace_signal_paths(spec, source, sinks, flows, *, max_paths=256, max_hops=512):
    """Trace declared forward flow, not arbitrary passive-network direction.

    flows maps instance ID to explicit (input_port, output_port) pairs; an RF
    port's input/output label alone never authorizes a propagation assumption.
    Unmodeled scattering/reflections are handled by network integration later.
    """
    if validate_system(spec).status != "VALID":
        raise ContractError("invalid system")
    if type(max_paths) is not int or type(max_hops) is not int or not 1 <= max_paths <= 4096 or not 1 <= max_hops <= 4096:
        raise ContractError("bounded path search limits required")
    ports = {f"{m.instance_id}.{p.port_id}" for m in spec.modules for p in m.ports}
    sinks = tuple(sinks)
    if not sinks or len(set(sinks)) != len(sinks) or source not in ports or set(sinks) - ports:
        raise ContractError("explicit unique existing source/sinks required")
    edges = {p: [] for p in ports}
    for c in spec.connections:
        edges[c.port_a].append(c.port_b)
        edges[c.port_b].append(c.port_a)
    for module, pairs in flows.items():
        for a, b in pairs:
            start, end = f"{module}.{a}", f"{module}.{b}"
            if start not in ports or end not in ports or start == end:
                raise ContractError("invalid declared module flow")
            edges[start].append(end)
    paths = []
    # Explicit stack prevents Python recursion overflow; cycles are rejected per
    # branch, and path/hop bounds prevent combinatorial unbounded enumeration.
    pending = [(source, (source,))]
    expansions = 0
    while pending:
        endpoint, route = pending.pop()
        expansions += 1
        if expansions > max_paths * max_hops:
            raise ContractError("path expansion limit exceeded")
        if endpoint in sinks:
            # Charge only modules actually traversed. Arrival at an antenna's
            # feed port does not include radiation loss in the feed-chain IL.
            modules = tuple(a.split(".")[0] for a, b in zip(route, route[1:])
                            if a.split(".")[0] == b.split(".")[0])
            paths.append(SignalPath(f"path_{len(paths):03d}", route, modules))
            if len(paths) > max_paths:
                raise ContractError("path count limit exceeded")
            continue
        for neighbor in sorted(edges[endpoint], reverse=True):
            if neighbor not in route:
                if len(route) >= max_hops:
                    raise ContractError("path hop limit exceeded")
                pending.append((neighbor, route + (neighbor,)))
    if {p.endpoints[-1] for p in paths} != set(sinks):
        raise ContractError("one or more sinks unreachable under declared flow")
    return tuple(paths)


def check_allocation(budget, allocation, spec, paths):
    """Validate complete path/condition coverage. This never certifies physics."""
    issues = []
    if allocation.budget_hash != budget.identity or budget.system_hash != canonical_hash(spec.to_dict()) or budget.system_id != spec.system_id or budget.task_hash != spec.task_revision:
        issues.append("budget/task/system identity mismatch")
    if budget.paths_hash != canonical_hash([asdict(p) for p in paths]):
        issues.append("signal path set differs from frozen budget")
    modules = {m.instance_id: canonical_hash(asdict(m)) for m in spec.modules if m.kind != "assembly"}
    members = {m for p in paths for m in p.modules}
    scope_ports = {endpoint for p in paths for endpoint in (p.endpoints[0], p.endpoints[-1])}
    if any(not spec.frequency_hz[0] <= c.frequency_hz <= spec.frequency_hz[1] for c in budget.conditions):
        issues.append("budget condition outside frozen system frequency band")
    conditions = {c.condition_id for c in budget.conditions}
    requirements = {r.requirement_id: r for r in budget.requirements}
    lookup = {}
    for entry in allocation.allocations:
        key = (entry.requirement_id, entry.module_id, entry.condition_id)
        req = requirements.get(entry.requirement_id)
        if key in lookup:
            issues.append(f"duplicate allocation: {key}")
        lookup[key] = entry
        if req is None or req.aggregation not in {"matched_path_bound", "absolute_error_bound"}:
            issues.append(f"nonadditive/unknown metric cannot be locally summed: {key}")
        elif req.unit != entry.unit:
            issues.append(f"unit mismatch: {key}")
        if modules.get(entry.module_id) != entry.module_hash or entry.condition_id not in conditions or entry.module_id not in members:
            issues.append(f"stale module/condition: {key}")
    reserves = {}
    for rid, cid, value in allocation.reserves:
        if (rid, cid) in reserves or rid not in requirements or cid not in conditions:
            issues.append("duplicate/unknown reserve")
        elif requirements[rid].aggregation not in {"matched_path_bound", "absolute_error_bound"}:
            issues.append("cannot reserve additive margin for a system-only metric")
        reserves[rid, cid] = value
    if not paths or len({p.path_id for p in paths}) != len(paths):
        issues.append("nonempty unique signal paths required")
    checks = []
    system_tasks = []
    for req in budget.requirements:
        if req.aggregation not in {"matched_path_bound", "absolute_error_bound"}:
            system_tasks.append({"requirement_id": req.requirement_id, "metric": req.metric,
                                 "kind": "geometry_verification" if req.aggregation == "geometry_only" else "system_verification",
                                 "port_scope": list(req.port_scope), "status": "NEEDS_EVIDENCE"})
            continue
        if set(req.port_scope) != scope_ports:
            issues.append(f"additive metric scope does not cover exact frozen path endpoints: {req.requirement_id}")
        for condition in conditions:
            if (req.requirement_id, condition) not in reserves:
                issues.append(f"missing reserve declaration: {req.requirement_id}/{condition}")
            for path in paths:
                if path.endpoints[0] not in req.port_scope or path.endpoints[-1] not in req.port_scope:
                    issues.append(f"path not in requirement port scope: {path.path_id}")
                if any(m not in modules for m in path.modules):
                    issues.append(f"unknown/nonphysical module in path: {path.path_id}")
                missing = [m for m in path.modules if (req.requirement_id, m, condition) not in lookup]
                if missing:
                    issues.append(f"missing path allocations: {req.requirement_id}/{condition}/{path.path_id}/{missing}")
                    continue
                total = sum(lookup[req.requirement_id, m, condition].max_value for m in path.modules) + reserves.get((req.requirement_id, condition), 0)
                margin = req.limit - total
                checks.append({"requirement_id": req.requirement_id, "condition_id": condition,
                               "path_id": path.path_id, "sum_with_reserve": total,
                               "signed_margin": margin, "status": "WITHIN_PLANNING_BOUND" if margin >= -1e-12 else "EXCEEDS_PLANNING_BOUND", "hard": req.hard})
    status = "INVALID" if issues else "INFEASIBLE" if any(c["status"] == "EXCEEDS_PLANNING_BOUND" and c["hard"] for c in checks) else "PLANNING_FEASIBLE"
    return {"status": status, "issues": issues, "path_checks": sorted(checks, key=lambda c: (c["requirement_id"], c["condition_id"], c["path_id"])),
            "system_verification_tasks": system_tasks, "requires_system_verification": True, "physics_verified": False}
