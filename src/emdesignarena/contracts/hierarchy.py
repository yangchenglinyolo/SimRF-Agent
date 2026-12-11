"""Strict, immutable contracts for the first hierarchical RF design slice.

Only constant positive real impedances and explicitly aligned modal power-wave
ports are supported. No solver, renormalization, deembedding or EM validity is
implied by construction or graph validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import re
from typing import Any

SCHEMA = "rfdesignbench.hierarchy.v0.3.1"


class ContractError(ValueError):
    """Invalid or unsupported contract; never silently fill physical fields."""


def _text(value: Any, name: str, *, identifier: bool = False) -> None:
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or value.upper() in {"UNKNOWN", "TBD", "NONE", "NULL"}):
        raise ContractError(f"{name}: explicit nonempty value required")
    if identifier and not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ContractError(f"{name}: use letters, digits, underscores or hyphens")


def _number(value: Any, name: str, *, positive: bool = False) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ContractError(f"{name}: finite number required (not boolean)")
    if positive and value <= 0:
        raise ContractError(f"{name}: must be positive")


def _band(value: Any, name: str) -> None:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ContractError(f"{name}: two-element tuple required")
    for item in value:
        _number(item, name, positive=True)
    if value[0] >= value[1]:
        raise ContractError(f"{name}: strictly increasing range required")


def _items(value: Any, item_type: type, name: str) -> None:
    if not isinstance(value, tuple) or any(type(v) is not item_type for v in value):
        raise ContractError(f"{name}: immutable tuple of {item_type.__name__} required")


def _choice(value: Any, choices: set[str], name: str) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ContractError(f"{name}: expected one of {sorted(choices)}")


def canonical_hash(value: Any) -> str:
    """Hash JSON semantics; object order ignored, array order preserved.

    Units are explicit and not normalized: 1 mm and 0.001 m intentionally have
    different identities in this version. Reject non-JSON and nonfinite input.
    """
    def check(obj: Any) -> None:
        if obj is None or type(obj) in (str, bool, int):
            return
        if type(obj) is float:
            _number(obj, "hash input")
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                check(v)
        elif isinstance(obj, dict) and all(type(k) is str for k in obj):
            for v in obj.values():
                check(v)
        else:
            raise ContractError("hash input must be JSON with string object keys")
    check(value)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    value: float
    unit: str

    def __post_init__(self) -> None:
        _text(self.name, "parameter.name", identifier=True)
        _number(self.value, "parameter.value")
        _choice(self.unit, {"m", "mm", "um", "Hz", "GHz", "ohm", "deg", "1"}, "parameter.unit")


@dataclass(frozen=True)
class PortSpec:
    port_id: str
    mode: str
    polarity: str
    wave_definition: str
    impedance_ohm: float
    reference_plane: str
    frequency_hz: tuple[float, float]
    role: str

    def __post_init__(self) -> None:
        _text(self.port_id, "port_id", identifier=True)
        _text(self.mode, "port.mode")
        _choice(self.polarity, {"normal", "reversed"}, "port.polarity")
        _choice(self.wave_definition, {"power"}, "port.wave_definition")
        _number(self.impedance_ohm, "port.impedance_ohm", positive=True)
        _text(self.reference_plane, "port.reference_plane")
        _band(self.frequency_hz, "port.frequency_hz")
        # Roles describe intended use, not one-way propagation of a passive port.
        _choice(self.role, {"input", "output", "bidirectional"}, "port.role")


@dataclass(frozen=True)
class ModuleSpec:
    instance_id: str
    parent_id: str
    template_id: str
    template_revision: str
    design_revision: str
    context_revision: str
    kind: str
    ports: tuple[PortSpec, ...]
    geometry_regions: tuple[str, ...]
    parameters: tuple[ParameterSpec, ...]

    def __post_init__(self) -> None:
        for name in ("instance_id", "parent_id", "template_id"):
            _text(getattr(self, name), name, identifier=True)
        for name in ("template_revision", "design_revision", "context_revision"):
            _text(getattr(self, name), name)
        _choice(self.kind, {"component", "interface", "assembly"}, "module.kind")
        _items(self.ports, PortSpec, "module.ports")
        _items(self.parameters, ParameterSpec, "module.parameters")
        _items(self.geometry_regions, str, "module.geometry_regions")
        for region in self.geometry_regions:
            _text(region, "geometry_region", identifier=True)
        if self.kind == "assembly" and (self.ports or self.geometry_regions or self.parameters):
            raise ContractError("assembly containers cannot own ports/geometry/parameters in v0.3.1")
        if self.kind != "assembly" and not self.ports:
            raise ContractError("physical module requires at least one explicit port")


@dataclass(frozen=True)
class InterfaceDesignSpec:
    module_id: str
    interface_kind: str
    geometry_owner: str
    model_scope: str

    def __post_init__(self) -> None:
        _text(self.module_id, "interface.module_id", identifier=True)
        _text(self.interface_kind, "interface.kind")
        _text(self.geometry_owner, "interface.geometry_owner", identifier=True)
        _choice(self.model_scope, {"isolated", "neighbor_aware", "subarray", "full_assembly"}, "interface.model_scope")


@dataclass(frozen=True)
class ConnectionSpec:
    connection_id: str
    port_a: str
    port_b: str

    def __post_init__(self) -> None:
        _text(self.connection_id, "connection_id", identifier=True)
        for name in ("port_a", "port_b"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", value):
                raise ContractError(f"{name}: expected instance_id.port_id")


@dataclass(frozen=True)
class CouplingRegion:
    region_id: str
    members: tuple[str, ...]
    revision: str

    def __post_init__(self) -> None:
        _text(self.region_id, "coupling.region_id", identifier=True)
        _text(self.revision, "coupling.revision")
        _items(self.members, str, "coupling.members")
        if len(self.members) < 2 or len(set(self.members)) != len(self.members):
            raise ContractError("coupling region needs at least two distinct module instances")
        for member in self.members:
            _text(member, "coupling.member", identifier=True)


@dataclass(frozen=True)
class SystemSpec:
    schema: str
    system_id: str
    task_revision: str
    stackup_revision: str
    builder_revision: str
    frequency_hz: tuple[float, float]
    modules: tuple[ModuleSpec, ...]
    interfaces: tuple[InterfaceDesignSpec, ...]
    connections: tuple[ConnectionSpec, ...]
    coupling_regions: tuple[CouplingRegion, ...]
    external_ports: tuple[str, ...]
    terminated_ports: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ContractError(f"unsupported schema; expected {SCHEMA}")
        _text(self.system_id, "system_id", identifier=True)
        for name in ("task_revision", "stackup_revision", "builder_revision"):
            _text(getattr(self, name), name)
        _band(self.frequency_hz, "system.frequency_hz")
        for name, cls in (("modules", ModuleSpec), ("interfaces", InterfaceDesignSpec),
                          ("connections", ConnectionSpec), ("coupling_regions", CouplingRegion),
                          ("external_ports", str), ("terminated_ports", str)):
            _items(getattr(self, name), cls, name)
        if not self.modules:
            raise ContractError("system requires at least one module")

    def to_dict(self) -> dict[str, Any]:
        # JSON round trip converts immutable tuples to ordinary JSON arrays.
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SystemSpec:
        return _decode(cls, value)


_NESTED = {
    SystemSpec: {"modules": ModuleSpec, "interfaces": InterfaceDesignSpec,
                 "connections": ConnectionSpec, "coupling_regions": CouplingRegion},
    ModuleSpec: {"ports": PortSpec, "parameters": ParameterSpec},
}
_ARRAYS = {
    SystemSpec: {"frequency_hz", "external_ports", "terminated_ports"},
    ModuleSpec: {"geometry_regions"}, PortSpec: {"frequency_hz"},
    CouplingRegion: {"members"},
}


def _decode(cls: type, value: Any) -> Any:
    if not isinstance(value, dict):
        raise ContractError(f"{cls.__name__}: JSON object required")
    expected = {f.name for f in fields(cls)}
    if set(value) != expected:
        raise ContractError(f"{cls.__name__}: missing={sorted(expected - set(value))}, "
                            f"unknown={sorted(set(value) - expected)}")
    kwargs = dict(value)
    nested = _NESTED.get(cls, {})
    for name in _ARRAYS.get(cls, set()) | set(nested):
        if not isinstance(value[name], list):
            raise ContractError(f"{cls.__name__}.{name}: JSON array required")
        kwargs[name] = tuple(_decode(nested[name], item) for item in value[name]) if name in nested else tuple(value[name])
    return cls(**kwargs)
