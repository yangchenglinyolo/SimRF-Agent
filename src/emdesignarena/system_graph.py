"""Static connectivity validation and conservative dependency invalidation.

No graph result certifies simulated physics. Explicit coupling groups invalidate
all member contexts transitively; this intentionally favors safety over reuse.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Iterable

from .contracts import ContractError, SystemSpec, canonical_hash


@dataclass(frozen=True)
class Issue:
    code: str
    path: str
    message: str


@dataclass(frozen=True)
class GraphReport:
    issues: tuple[Issue, ...]

    @property
    def status(self) -> str:
        return "INVALID" if self.issues else "VALID"

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "scope": "static_contract_only",
                "physics_verified": False, "issues": [asdict(i) for i in self.issues]}


def validate_system(spec: SystemSpec) -> GraphReport:
    """Validate ownership, hierarchy, full-band compatibility and port coverage.

    A direct connection is an ideal zero-length join of already aligned ports.
    A physical transition must be an interface module with its own two or more
    ports, not an edge annotation. Unsupported conversions fail closed.
    """
    issues: list[Issue] = []

    def add(code: str, path: str, message: str) -> None:
        issues.append(Issue(code, path, message))

    def unique(values: Iterable[str], path: str) -> None:
        seen: set[str] = set()
        for value in values:
            if value in seen:
                add("DUPLICATE_ID", path, value)
            seen.add(value)

    unique((m.instance_id for m in spec.modules), "modules")
    unique((c.connection_id for c in spec.connections), "connections")
    unique((r.region_id for r in spec.coupling_regions), "coupling_regions")
    unique((i.module_id for i in spec.interfaces), "interfaces")
    modules = {m.instance_id: m for m in spec.modules}
    if spec.system_id in modules:
        add("ROOT_COLLISION", "system_id", "system ID must differ from module IDs")
    ports = {}
    owners: dict[str, str] = {}
    for m in spec.modules:
        path = f"modules.{m.instance_id}"
        if m.parent_id != spec.system_id:
            parent = modules.get(m.parent_id)
            if parent is None or parent.kind != "assembly":
                add("INVALID_PARENT", path, "parent must be root or assembly container")
        visited: set[str] = set()
        current = m.instance_id
        while current in modules:
            if current in visited:
                add("HIERARCHY_CYCLE", path, current)
                break
            visited.add(current)
            current = modules[current].parent_id
        unique((p.port_id for p in m.ports), f"{path}.ports")
        unique((p.name for p in m.parameters), f"{path}.parameters")
        unique(m.geometry_regions, f"{path}.geometry_regions")
        for region in m.geometry_regions:
            if region in owners and owners[region] != m.instance_id:
                add("GEOMETRY_OVERLAP", path, f"region {region} already owned by {owners[region]}")
            owners[region] = m.instance_id
        for p in m.ports:
            endpoint = f"{m.instance_id}.{p.port_id}"
            ports[endpoint] = p
            if p.frequency_hz[0] > spec.frequency_hz[0] or p.frequency_hz[1] < spec.frequency_hz[1]:
                add("BAND_COVERAGE", endpoint, "port validity band does not cover system band")
    interfaces = {i.module_id: i for i in spec.interfaces}
    for interface in spec.interfaces:
        module = modules.get(interface.module_id)
        if module is None or module.kind != "interface":
            add("INVALID_INTERFACE", interface.module_id, "interface metadata needs an interface module")
        if interface.geometry_owner != interface.module_id:
            add("INTERFACE_OWNER", interface.module_id, "physical interface must own its geometry")
        if module is not None and not module.geometry_regions:
            add("INTERFACE_GEOMETRY", interface.module_id, "physical region ownership must be explicit")
    for m in spec.modules:
        if m.kind == "interface" and m.instance_id not in interfaces:
            add("MISSING_INTERFACE", m.instance_id, "interface metadata required")
    uses: dict[str, list[str]] = defaultdict(list)
    for c in spec.connections:
        if c.port_a == c.port_b:
            add("SELF_CONNECTION", c.connection_id, c.port_a)
        for endpoint in (c.port_a, c.port_b):
            uses[endpoint].append(c.connection_id)
            if endpoint not in ports:
                add("UNKNOWN_PORT", c.connection_id, endpoint)
        a, b = ports.get(c.port_a), ports.get(c.port_b)
        if a is not None and b is not None:
            for field in ("mode", "polarity", "wave_definition", "impedance_ohm", "reference_plane"):
                if getattr(a, field) != getattr(b, field):
                    add("PORT_MISMATCH", c.connection_id, f"{field}: explicit modeled transformation required")
    # Terminations mean explicitly matched loads at each port's own reference
    # impedance; arbitrary loads and external-port aliases are not supported.
    for name in ("external_ports", "terminated_ports"):
        for endpoint in getattr(spec, name):
            uses[endpoint].append(name)
            if endpoint not in ports:
                add("UNKNOWN_PORT", name, endpoint)
    for endpoint in sorted(ports):
        if not uses[endpoint]:
            add("DANGLING_PORT", endpoint, "connect, expose or explicitly match-terminate port")
        elif len(uses[endpoint]) > 1:
            add("PORT_REUSED", endpoint, ", ".join(uses[endpoint]))
    for region in spec.coupling_regions:
        for member in region.members:
            if member not in modules or modules[member].kind == "assembly":
                add("INVALID_COUPLING_MEMBER", region.region_id, member)
    return GraphReport(tuple(issues))


class DependencyIndex:
    """Versioned dependency closure, supporting cycles only in coupling edges.

    Edges mean 'a change in source invalidates consumer'. Connections don't
    invalidate isolated neighboring modules: joint contexts must be declared
    as coupling regions. Global stackup/task/builder changes invalidate all.
    """

    def __init__(self, spec: SystemSpec):
        report = validate_system(spec)
        if report.issues:
            raise ContractError(f"invalid system graph: {report.to_dict()}")
        self.spec = spec
        self.root = f"system:{spec.system_id}"
        self.edges: dict[str, set[str]] = defaultdict(set)
        self.fingerprints: dict[str, str] = {}
        metadata = {i.module_id: asdict(i) for i in spec.interfaces}
        for m in spec.modules:
            key = f"module:{m.instance_id}"
            parent = self.root if m.parent_id == spec.system_id else f"module:{m.parent_id}"
            self.edges[key].add(parent)
            self.fingerprints[key] = canonical_hash({"module": asdict(m), "interface": metadata.get(m.instance_id)})
        for c in spec.connections:
            key = f"connection:{c.connection_id}"
            self.fingerprints[key] = canonical_hash(asdict(c))
            self.edges[key].add(self.root)
            for endpoint in (c.port_a, c.port_b):
                self.edges[f"module:{endpoint.split('.')[0]}"].add(key)
        for region in spec.coupling_regions:
            key = f"coupling:{region.region_id}"
            self.fingerprints[key] = canonical_hash(asdict(region))
            self.edges[key].add(self.root)
            for member in region.members:
                node = f"module:{member}"
                self.edges[node].add(key)
                self.edges[key].add(node)
        self.fingerprints[self.root] = canonical_hash(spec.to_dict())
        self.edges = MappingProxyType({k: frozenset(v) for k, v in self.edges.items()})
        self.fingerprints = MappingProxyType(self.fingerprints)

    def affected(self, changed: Iterable[str]) -> frozenset[str]:
        seeds = set(changed)
        unknown = seeds - self.fingerprints.keys()
        if unknown:
            raise ContractError(f"unknown dependency keys: {sorted(unknown)}")
        result = set(seeds)
        pending = deque(seeds)
        while pending:
            for consumer in self.edges.get(pending.popleft(), ()):
                if consumer not in result:
                    result.add(consumer)
                    pending.append(consumer)
        return frozenset(result)

    def invalidated_by(self, newer: DependencyIndex) -> frozenset[str]:
        """Compare snapshots using union of old/new edges, including removals.

        Contract is pure: return invalid keys, never delete raw evidence or
        mark a solver cache physically reusable without evidence checks.
        """
        all_keys = self.fingerprints.keys() | newer.fingerprints.keys()
        globals_old = (self.spec.system_id, self.spec.task_revision, self.spec.stackup_revision,
                       self.spec.builder_revision, self.spec.frequency_hz)
        globals_new = (newer.spec.system_id, newer.spec.task_revision, newer.spec.stackup_revision,
                       newer.spec.builder_revision, newer.spec.frequency_hz)
        if globals_old != globals_new:
            return frozenset(all_keys)
        changed = {k for k in all_keys if self.fingerprints.get(k) != newer.fingerprints.get(k)}
        result = set(changed)
        pending = deque(changed)
        while pending:
            key = pending.popleft()
            for consumer in self.edges.get(key, set()) | newer.edges.get(key, set()):
                if consumer not in result:
                    result.add(consumer)
                    pending.append(consumer)
        return frozenset(result)

    def cache_key(self, node: str, *, solver_config_hash: str, evidence_scope: str) -> str:
        """Bind exact transitive inputs, context, solver settings and evidence scope.

        This is an identity key, not proof that a cached artifact is valid.
        """
        if node not in self.fingerprints:
            raise ContractError(f"unknown dependency key: {node}")
        if (not isinstance(solver_config_hash, str)
                or not isinstance(evidence_scope, str)
                or not solver_config_hash.strip() or not evidence_scope.strip()):
            raise ContractError("explicit solver config hash and evidence scope required")
        reverse: dict[str, set[str]] = defaultdict(set)
        for source, consumers in self.edges.items():
            for consumer in consumers:
                reverse[consumer].add(source)
        inputs = {node}
        pending = deque([node])
        while pending:
            for source in reverse.get(pending.popleft(), ()):
                if source not in inputs:
                    inputs.add(source)
                    pending.append(source)
        return canonical_hash({
            "schema": self.spec.schema, "system_id": self.spec.system_id, "node": node,
            "inputs": {k: self.fingerprints[k] for k in sorted(inputs)},
            "task": self.spec.task_revision, "stackup": self.spec.stackup_revision,
            "builder": self.spec.builder_revision, "frequency_hz": self.spec.frequency_hz,
            "solver_config_hash": solver_config_hash, "evidence_scope": evidence_scope,
        })
