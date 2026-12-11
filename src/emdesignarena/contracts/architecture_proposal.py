"""Opt-in planning contracts. Missing requirements stay unknown, never PASS."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from typing import Any

from .hierarchy import ContractError, _band, _choice, _number, _text

REQUIREMENTS_SCHEMA = "rfdesignbench.array_requirements.v0.1"
PROPOSAL_SCHEMA = "rfdesignbench.architecture_proposal.v0.1"


@dataclass(frozen=True)
class ArrayRequirements:
    schema: str
    system_id: str
    rows: int | None
    cols: int | None
    frequency_hz: tuple[float, float] | None
    scan_max_deg: float | None
    scan_axis: str | None
    phase_bits: int | None
    control_granularity: str | None
    layers: tuple[str, ...] | None
    feed_layer: str | None
    radiator_layer: str | None
    stackup_revision: str | None
    reference_impedance_ohm: float | None
    spacing_m: tuple[float, float] | None
    max_excess_loss_db: float | None
    return_loss_db: float | None
    sidelobe_limit_db: float | None
    budget_ads: int | None
    budget_hfss: int | None

    def __post_init__(self):
        if self.schema != REQUIREMENTS_SCHEMA:
            raise ContractError("unsupported array requirements schema")
        _text(self.system_id, "system_id", identifier=True)
        for name in ("rows", "cols", "phase_bits", "budget_ads", "budget_hfss"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < (0 if name.startswith("budget") else 1)):
                raise ContractError(f"{name}: integer outside supported range")
        if self.phase_bits is not None and self.phase_bits > 8:
            raise ContractError("phase_bits: supported range is 1..8")
        if self.frequency_hz is not None:
            _band(self.frequency_hz, "frequency_hz")
        for name in ("scan_max_deg", "max_excess_loss_db", "return_loss_db", "sidelobe_limit_db", "reference_impedance_ohm"):
            value = getattr(self, name)
            if value is not None:
                _number(value, name, positive=name in {"return_loss_db", "reference_impedance_ohm"})
        if self.scan_max_deg is not None and not 0 <= self.scan_max_deg < 90:
            raise ContractError("scan_max_deg: broadside convention, 0 <= angle < 90")
        if self.max_excess_loss_db is not None and self.max_excess_loss_db < 0:
            raise ContractError("max_excess_loss_db cannot be negative")
        if self.sidelobe_limit_db is not None and self.sidelobe_limit_db >= 0:
            raise ContractError("sidelobe_limit_db: use negative relative-power dB")
        if self.scan_axis is not None:
            _choice(self.scan_axis, {"x", "y", "both_principal"}, "scan_axis")
        if self.control_granularity is not None:
            _choice(self.control_granularity, {"element", "system"}, "control_granularity")
        if self.layers is not None:
            if not isinstance(self.layers, tuple) or not self.layers:
                raise ContractError("layers: distinct layer IDs required")
            for layer in self.layers:
                _text(layer, "layer", identifier=True)
            if len(set(self.layers)) != len(self.layers):
                raise ContractError("layers: distinct layer IDs required")
        for name in ("feed_layer", "radiator_layer", "stackup_revision"):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)
        for name in ("feed_layer", "radiator_layer"):
            if getattr(self, name) is not None and self.layers is not None and getattr(self, name) not in self.layers:
                raise ContractError(f"{name} not declared in layers")
        if self.spacing_m is not None:
            if not isinstance(self.spacing_m, tuple) or len(self.spacing_m) != 2:
                raise ContractError("spacing_m: (dx, dy) required")
            for spacing in self.spacing_m:
                _number(spacing, "spacing_m", positive=True)

    @classmethod
    def from_dict(cls, value: dict[str, Any]):
        if not isinstance(value, dict) or any(type(k) is not str for k in value):
            raise ContractError("requirements: JSON object with string keys required")
        names = {f.name for f in fields(cls)}
        if set(value) - names:
            raise ContractError(f"unknown requirement fields: {sorted(set(value) - names)}")
        if not {"schema", "system_id"} <= set(value):
            raise ContractError("schema and system_id required")
        normalized = {name: value.get(name) for name in names}
        for name in ("frequency_hz", "spacing_m", "layers"):
            if normalized[name] is not None:
                if not isinstance(normalized[name], list):
                    raise ContractError(f"{name}: JSON array required")
                normalized[name] = tuple(normalized[name])
        return cls(**normalized)

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    def unresolved(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is None)


@dataclass(frozen=True)
class PlanLimits:
    max_candidates: int = 4
    max_depth: int = 8
    max_modules: int = 512
    max_elements: int = 64
    max_tasks: int = 1024

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or not 1 <= value <= 4096:
                raise ContractError(f"{field.name}: integer in 1..4096 required")
        if self.max_depth > 64 or self.max_candidates > 16:
            raise ContractError("depth <= 64 and candidates <= 16 required")


@dataclass(frozen=True)
class PlanningCapability:
    capability_id: str
    task_kind: str
    backend: str
    frequency_hz: tuple[float, float]
    stackup_revision: str
    template_id: str
    phase_bits: int | None
    evidence_scope: str
    evidence_ref: str
    adapter_entrypoint: str

    def __post_init__(self):
        for name in ("capability_id", "task_kind", "backend", "stackup_revision", "template_id",
                     "evidence_scope", "evidence_ref", "adapter_entrypoint"):
            _text(getattr(self, name), name)
        _band(self.frequency_hz, "capability.frequency_hz")
        if self.phase_bits is not None and (type(self.phase_bits) is not int or not 1 <= self.phase_bits <= 8):
            raise ContractError("capability phase_bits must be 1..8")
