"""Independent metric/allocation contracts; never overload geometry units."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from .hierarchy import ContractError, _items, _number, _text, canonical_hash


@dataclass(frozen=True)
class OperatingCondition:
    condition_id: str
    frequency_hz: float
    control_state: str
    scan_deg: tuple[float, float]
    corner_revision: str

    def __post_init__(self):
        for name in ("condition_id", "control_state", "corner_revision"):
            _text(getattr(self, name), name)
        _number(self.frequency_hz, "frequency_hz", positive=True)
        if not isinstance(self.scan_deg, tuple) or len(self.scan_deg) != 2:
            raise ContractError("scan_deg must be an immutable (az, el) pair")
        for value in self.scan_deg:
            _number(value, "scan_deg")


_METRICS = {
    "excess_path_loss": ("dB", "<=", "matched_path_bound"),
    "additional_phase_error": ("deg", "<=", "absolute_error_bound"),
    "relative_amplitude_error": ("dB", "<=", "system_only"),
    "isolation": ("dB", ">=", "system_only"),
    "return_loss": ("dB", ">=", "system_only"),
    "sidelobe_level": ("dB", "<=", "system_only"),
    "board_width": ("mm", "<=", "geometry_only"),
    "board_height": ("mm", "<=", "geometry_only"),
}


@dataclass(frozen=True)
class MetricRequirement:
    requirement_id: str
    metric: str
    unit: str
    operator: str
    limit: float
    hard: bool
    aggregation: str
    port_scope: tuple[str, ...]
    definition: str

    def __post_init__(self):
        _text(self.requirement_id, "requirement_id", identifier=True)
        if self.metric not in _METRICS or (self.unit, self.operator, self.aggregation) != _METRICS[self.metric]:
            raise ContractError("unsupported metric/unit/operator/aggregation combination")
        _number(self.limit, "metric.limit")
        if type(self.hard) is not bool:
            raise ContractError("hard must be boolean")
        _items(self.port_scope, str, "port_scope")
        if not self.port_scope or len(set(self.port_scope)) != len(self.port_scope):
            raise ContractError("explicit distinct metric ports or board scope required")
        _text(self.definition, "metric.definition")
        if self.metric != "sidelobe_level" and self.limit < 0:
            raise ContractError("negative bound not supported for this metric")


@dataclass(frozen=True)
class RequirementBudgetSpec:
    system_id: str
    task_hash: str
    system_hash: str
    paths_hash: str
    conditions: tuple[OperatingCondition, ...]
    requirements: tuple[MetricRequirement, ...]
    allocation_policy_revision: str

    def __post_init__(self):
        for name in ("system_id", "task_hash", "system_hash", "paths_hash", "allocation_policy_revision"):
            _text(getattr(self, name), name)
        _items(self.conditions, OperatingCondition, "conditions")
        _items(self.requirements, MetricRequirement, "requirements")
        for values in ([c.condition_id for c in self.conditions], [r.requirement_id for r in self.requirements]):
            if not values or len(set(values)) != len(values):
                raise ContractError("conditions/requirements must be nonempty and unique")

    @property
    def identity(self):
        return canonical_hash(asdict(self))


@dataclass(frozen=True)
class SignalPath:
    path_id: str
    endpoints: tuple[str, ...]
    modules: tuple[str, ...]

    def __post_init__(self):
        _text(self.path_id, "path_id", identifier=True)
        _items(self.endpoints, str, "endpoints")
        _items(self.modules, str, "modules")
        if len(self.endpoints) < 2 or not self.modules or len(set(self.modules)) != len(self.modules):
            raise ContractError("finite simple signal path required")


@dataclass(frozen=True)
class LocalAllocation:
    requirement_id: str
    module_id: str
    module_hash: str
    condition_id: str
    max_value: float
    unit: str
    local_definition: str

    def __post_init__(self):
        for name in ("requirement_id", "module_id", "module_hash", "condition_id", "unit", "local_definition"):
            _text(getattr(self, name), name)
        _number(self.max_value, "max_value")
        if self.max_value < 0:
            raise ContractError("local upper bounds must be nonnegative")


@dataclass(frozen=True)
class AllocationRevision:
    budget_hash: str
    revision: int
    parent_hash: str | None
    allocations: tuple[LocalAllocation, ...]
    reserves: tuple[tuple[str, str, float], ...]
    reason: str
    evidence_refs: tuple[str, ...]

    def __post_init__(self):
        _text(self.budget_hash, "budget_hash")
        if type(self.revision) is not int or self.revision < 1:
            raise ContractError("positive allocation revision required")
        if (self.revision == 1) != (self.parent_hash is None):
            raise ContractError("revision 1 has no parent; later revisions require parent hash")
        if self.parent_hash is not None:
            _text(self.parent_hash, "parent_hash")
        _items(self.allocations, LocalAllocation, "allocations")
        if not isinstance(self.reserves, tuple):
            raise ContractError("immutable reserves required")
        for item in self.reserves:
            if not isinstance(item, tuple) or len(item) != 3:
                raise ContractError("reserve needs (requirement_id, condition_id, value)")
            _text(item[0], "reserve.requirement_id")
            _text(item[1], "reserve.condition_id")
            _number(item[2], "reserve.value")
            if item[2] < 0:
                raise ContractError("reserve cannot be negative")
        _text(self.reason, "reason")
        _items(self.evidence_refs, str, "evidence_refs")

    @property
    def identity(self):
        return canonical_hash(asdict(self))
