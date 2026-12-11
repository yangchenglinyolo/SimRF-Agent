"""Opt-in complex multiport integration with explicit, immutable data identity.

NumPy is loaded only at numerical evaluation time (engineering extra). Same
condition grid and aligned real-impedance power-wave ports are required. No
interpolation, renormalization, deembedding or missing coupling is invented.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

from .contracts import ContractError, PortSpec, canonical_hash
from .contracts.hierarchy import _items, _text
from .contracts.requirement_budget import OperatingCondition
from .system_graph import validate_system


@dataclass(frozen=True)
class NetworkSample:
    condition: OperatingCondition
    s: tuple[tuple[complex, ...], ...]

    def __post_init__(self):
        if type(self.condition) is not OperatingCondition or not isinstance(self.s, tuple) or not self.s:
            raise ContractError("typed condition and nonempty immutable square S required")
        n = len(self.s)
        for row in self.s:
            if not isinstance(row, tuple) or len(row) != n:
                raise ContractError("complete square S matrix required")
            for value in row:
                if type(value) not in (int, float, complex) or not math.isfinite(complex(value).real) or not math.isfinite(complex(value).imag):
                    raise ContractError("finite complex S values required, not boolean")


@dataclass(frozen=True)
class NetworkModel:
    module_id: str
    module_hash: str
    ports: tuple[PortSpec, ...]
    samples: tuple[NetworkSample, ...]
    solver_config_hash: str
    evidence_kind: str
    evidence_ref: str
    source_path: str | None
    source_sha256: str | None

    def __post_init__(self):
        for name in ("module_id", "module_hash", "solver_config_hash", "evidence_ref"):
            _text(getattr(self, name), name)
        _items(self.ports, PortSpec, "network.ports")
        _items(self.samples, NetworkSample, "network.samples")
        if self.evidence_kind not in {"synthetic", "circuit", "hfss"}:
            raise ContractError("explicit supported evidence kind required")
        if not self.ports or not self.samples or any(len(s.s) != len(self.ports) for s in self.samples):
            raise ContractError("network sample/port dimension mismatch")
        if len({p.port_id for p in self.ports}) != len(self.ports) or len({s.condition.condition_id for s in self.samples}) != len(self.samples):
            raise ContractError("duplicate network port or condition")
        if self.evidence_kind != "synthetic" and (not self.source_path or not self.source_sha256):
            raise ContractError("real solver evidence needs a hash-verifiable source file")
        if (self.source_path is None) != (self.source_sha256 is None):
            raise ContractError("source path and hash must be provided together")

    @property
    def identity(self):
        return canonical_hash({"module_id": self.module_id, "module_hash": self.module_hash,
                               "ports": [asdict(p) for p in self.ports],
                               "samples": [{"condition": asdict(s.condition),
                                            "s_ri": [[[complex(v).real, complex(v).imag] for v in row] for row in s.s]} for s in self.samples],
                               "solver_config_hash": self.solver_config_hash,
                               "evidence_kind": self.evidence_kind, "evidence_ref": self.evidence_ref,
                               "source_sha256": self.source_sha256})


def compose_network(spec, models, conditions, *, allow_approximate_coupling=False,
                    max_condition_number=1e12, passivity_tolerance=1e-9, max_total_ports=1024):
    import numpy as np

    if validate_system(spec).status != "VALID":
        raise ContractError("invalid system connectivity")
    if (type(allow_approximate_coupling) is not bool or type(max_total_ports) is not int
            or not 1 <= max_total_ports <= 4096):
        raise ContractError("explicit approximation flag and bounded port limit required")
    for value in (max_condition_number, passivity_tolerance):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ContractError("finite numerical tolerance required")
    if max_condition_number < 1 or not 0 <= passivity_tolerance <= 1e-3:
        raise ContractError("invalid numerical tolerance")
    _items(conditions, OperatingCondition, "conditions")
    _items(models, NetworkModel, "models")
    if not conditions or len({c.condition_id for c in conditions}) != len(conditions):
        raise ContractError("nonempty unique conditions required")
    leaves = [m for m in spec.modules if m.kind != "assembly"]
    if len({m.module_id for m in models}) != len(models) or {m.module_id for m in models} != {m.instance_id for m in leaves}:
        raise ContractError("exactly one network per physical instance required")
    by_id = {m.module_id: m for m in models}
    endpoints = []
    for module in leaves:
        model = by_id[module.instance_id]
        if model.module_hash != canonical_hash(asdict(module)) or model.ports != module.ports:
            raise ContractError(f"stale model or port-order/normalization mismatch: {module.instance_id}")
        if tuple(s.condition for s in model.samples) != conditions:
            raise ContractError("exact same ordered frequency/state/scan/corner grid required")
        for condition in conditions:
            if not spec.frequency_hz[0] <= condition.frequency_hz <= spec.frequency_hz[1]:
                raise ContractError("condition outside frozen system frequency band")
        if model.source_path is not None:
            try:
                digest = hashlib.sha256(Path(model.source_path).read_bytes()).hexdigest()
            except OSError as exc:
                raise ContractError(f"missing source evidence: {module.instance_id}") from exc
            if digest != model.source_sha256:
                raise ContractError("source evidence hash mismatch")
        endpoints.extend(f"{module.instance_id}.{p.port_id}" for p in module.ports)
    if not spec.external_ports or len(endpoints) > max_total_ports:
        raise ContractError("external ports required and total port cap must be respected")
    limitations = [r.region_id for r in spec.coupling_regions]
    manifest = {"system_hash": canonical_hash(spec.to_dict()), "task_hash": spec.task_revision,
                "model_hashes": {m.module_id: m.identity for m in models},
                "conditions": [asdict(c) for c in conditions], "external_ports": list(spec.external_ports),
                "missing_joint_regions": limitations, "physics_verified": False,
                "evidence_kinds": sorted({m.evidence_kind for m in models}),
                "max_condition_number": max_condition_number, "passivity_tolerance": passivity_tolerance}
    if limitations and not allow_approximate_coupling:
        return {**manifest, "status": "NEEDS_JOINT_EM", "samples": []}
    indices = {p: i for i, p in enumerate(endpoints)}
    external = [indices[p] for p in spec.external_ports]
    internal = [i for i in range(len(endpoints)) if i not in external]
    local = {global_index: local_index for local_index, global_index in enumerate(internal)}
    cmat = np.zeros((len(internal), len(internal)), dtype=complex)
    for connection in spec.connections:
        a, b = local[indices[connection.port_a]], local[indices[connection.port_b]]
        cmat[a, b] = cmat[b, a] = 1.0
    # Unconnected internal ports are explicit matched terminations: a_i = 0.
    results = []
    for step, condition in enumerate(conditions):
        s = np.zeros((len(endpoints), len(endpoints)), dtype=complex)
        offset = 0
        maximum_sigma = 0.0
        for module in leaves:
            block = np.asarray(by_id[module.instance_id].samples[step].s, dtype=complex)
            sigma = float(np.linalg.svd(block, compute_uv=False)[0])
            maximum_sigma = max(maximum_sigma, sigma)
            if sigma > 1 + passivity_tolerance:
                raise ContractError("passive-network model violates complete-matrix singular-value bound")
            size = len(block)
            s[offset:offset + size, offset:offset + size] = block
            offset += size
        see, sei = s[np.ix_(external, external)], s[np.ix_(external, internal)]
        sie, sii = s[np.ix_(internal, external)], s[np.ix_(internal, internal)]
        if internal:
            matrix = np.eye(len(internal)) - sii @ cmat
            condition_number = float(np.linalg.cond(matrix))
            if not math.isfinite(condition_number) or condition_number > max_condition_number:
                raise ContractError("singular/ill-conditioned internal connection; no pseudoinverse fallback")
            outgoing = np.linalg.solve(matrix, sie)
            incoming = cmat @ outgoing
            effective = see + sei @ incoming
            residual = float(np.max(np.abs(matrix @ outgoing - sie)))
        else:
            condition_number, residual = 1.0, 0.0
            outgoing = incoming = np.zeros((0, len(external)), dtype=complex)
            effective = see
        if not np.all(np.isfinite(effective)) or residual > 1e-9:
            raise ContractError("nonfinite solution or excessive equation residual")
        # Transfer operators map arbitrary external incident waves to all ports.
        a_all = np.zeros((len(endpoints), len(external)), dtype=complex)
        b_all = np.zeros_like(a_all)
        a_all[external] = np.eye(len(external))
        b_all[external] = effective
        a_all[internal], b_all[internal] = incoming, outgoing
        pack = lambda a: [[[float(v.real), float(v.imag)] for v in row] for row in a]
        results.append({"condition_id": condition.condition_id, "s_ri": pack(effective),
                        "port_order": endpoints, "incident_transfer_ri": pack(a_all),
                        "outgoing_transfer_ri": pack(b_all), "condition_number": condition_number,
                        "equation_residual": residual, "max_local_singular_value": maximum_sigma})
    return {**manifest, "status": "NUMERICALLY_SOLVED_APPROXIMATION" if limitations else "NUMERICALLY_SOLVED",
            "samples": results, "independent_acceptance_status": "NOT_RUN"}
