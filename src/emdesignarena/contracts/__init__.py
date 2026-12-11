"""Opt-in hierarchical contracts; independent of the legacy runtime schemas."""

from .hierarchy import (
    SCHEMA, ContractError, SystemSpec, ModuleSpec, PortSpec, ParameterSpec,
    ConnectionSpec, InterfaceDesignSpec, CouplingRegion, canonical_hash,
)

__all__ = [
    "SCHEMA", "ContractError", "SystemSpec", "ModuleSpec", "PortSpec",
    "ParameterSpec", "ConnectionSpec", "InterfaceDesignSpec", "CouplingRegion",
    "canonical_hash",
]
