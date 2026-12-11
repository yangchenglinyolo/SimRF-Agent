"""System metrics on complete complex responses, with explicit references."""
import cmath
import math

from ..contracts import ContractError


def _complex_matrix(raw):
    if not isinstance(raw, list) or not raw:
        raise ContractError("nonempty packed complex matrix required")
    try:
        matrix = [[complex(*v) for v in row] for row in raw]
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid complex matrix") from exc
    if any(not math.isfinite(v.real) or not math.isfinite(v.imag) for row in matrix for v in row):
        raise ContractError("nonfinite complex response")
    return matrix


def relative_excitation_errors(actual, target):
    """Minimax common phase and midpoint common log-amplitude convention.

    Target is the desired DISCRETE-state excitation, not a continuous steering
    command; quantization must be evaluated separately in beam performance.
    """
    if not actual or len(actual) != len(target):
        raise ContractError("equal nonempty actual/target excitations required")
    for value in (*actual, *target):
        if type(value) not in (int, float, complex) or not math.isfinite(complex(value).real) or not math.isfinite(complex(value).imag):
            raise ContractError("finite excitations required")
    if any(abs(v) <= 1e-15 for v in (*actual, *target)):
        return {"status": "UNKNOWN", "reason": "zero/near-zero actual or target excitation makes phase/log ratio undefined"}
    phases = sorted(math.degrees(cmath.phase(a / t)) % 360 for a, t in zip(actual, target))
    gaps = [(phases[(i + 1) % len(phases)] - phases[i]) % 360 for i in range(len(phases))]
    if len(phases) == 1 or phases[-1] - phases[0] <= 1e-12:
        center, radius = phases[0], 0.0
    else:
        index = max(range(len(gaps)), key=lambda i: gaps[i])
        arc = 360 - gaps[index]
        center = (phases[(index + 1) % len(phases)] + arc / 2) % 360
        radius = arc / 2
    logs = [20 * math.log10(abs(a / t)) for a, t in zip(actual, target)]
    a0 = (min(logs) + max(logs)) / 2
    return {"status": "COMPUTED", "common_phase_deg": (center + 180) % 360 - 180,
            "max_additional_phase_error_deg": radius,
            "common_path_loss_db": -a0, "max_relative_amplitude_error_db": max(abs(v - a0) for v in logs),
            "amplitude_normalization": "midpoint_of_minmax_log_ratios", "phase_normalization": "shortest_covering_circular_arc_minimax"}


def evaluate_external_network(integration, *, input_port, output_ports, target_shares,
                              target_phase_deg, isolation_pairs=()):
    """Matched external outputs only; no hidden antenna-port substitution."""
    if integration.get("status") not in {"NUMERICALLY_SOLVED", "NUMERICALLY_SOLVED_APPROXIMATION"}:
        return {"status": "UNKNOWN", "reason": "no complete numerical integration", "physics_verified": False}
    names = integration["external_ports"]
    if input_port not in names or len(set(output_ports)) != len(output_ports) or input_port in output_ports or not set(output_ports) <= set(names):
        raise ContractError("explicit distinct existing external input/output ports required")
    phase_map = target_phase_deg if isinstance(target_phase_deg, dict) else None
    if phase_map is not None and set(phase_map) != {s["condition_id"] for s in integration["samples"]}:
        raise ContractError("explicit target phase for every integrated condition required")
    phase_vectors = list(phase_map.values()) if phase_map is not None else [target_phase_deg]
    if len(output_ports) != len(target_shares) or not output_ports or any(len(v) != len(output_ports) for v in phase_vectors):
        raise ContractError("target share and phase required for each output")
    if any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in target_shares) or not math.isclose(sum(target_shares), 1, abs_tol=1e-12):
        raise ContractError("positive ideal output shares must sum to one")
    if any(type(v) not in (float, int) or not math.isfinite(v) for row in phase_vectors for v in row):
        raise ContractError("finite target discrete-state phases required")
    for a, b in isolation_pairs:
        if a == b or a not in names or b not in names:
            raise ContractError("isolation needs two distinct named external ports")
    results = []
    i = names.index(input_port)
    for sample in integration["samples"]:
        phases = phase_map[sample["condition_id"]] if phase_map is not None else target_phase_deg
        reference = [math.sqrt(p) * cmath.exp(1j * math.radians(phi)) for p, phi in zip(target_shares, phases)]
        s = _complex_matrix(sample["s_ri"])
        if len(s) != len(names) or any(len(row) != len(names) for row in s):
            raise ContractError("external matrix dimensions mismatch")
        actual = [s[names.index(p)][i] for p in output_ports]
        response = relative_excitation_errors(actual, reference)
        path_losses = [None if abs(v) == 0 else -20 * math.log10(abs(v) / math.sqrt(share)) for v, share in zip(actual, target_shares)]
        isolations = []
        for a, b in isolation_pairs:
            magnitude = abs(s[names.index(a)][names.index(b)])
            isolations.append({"to": a, "from": b, "magnitude": magnitude,
                               "isolation_db": None if magnitude == 0 else -20 * math.log10(magnitude),
                               "zero_magnitude": magnitude == 0})
        results.append({"condition_id": sample["condition_id"], "excitation_errors": response,
                        "excess_path_loss_db": dict(zip(output_ports, path_losses)),
                        "input_reflection_magnitude": abs(s[i][i]), "isolation": isolations})
    return {"status": "COMPUTED", "conditions": results, "physics_verified": False,
            "input_port": input_port, "output_ports": list(output_ports),
            "target_shares": list(target_shares), "target_phase_deg": target_phase_deg,
            "termination_policy": "all other external ports matched; not arbitrary array loading",
            "acceptance_status": "NOT_RUN"}


def synthesize_embedded_fields(coefficients, fields, *, includes_position_phase):
    """Sum consistent complex vector embedded fields without extra phase factors.

    Requires caller-audited normalization/common frame. No realized gain, SLL or
    scan acceptance is inferred from a field sum alone.
    """
    import numpy as np
    if includes_position_phase is not True:
        raise ContractError("only common-frame embedded fields already including placement are supported")
    a = np.asarray(coefficients, dtype=complex)
    e = np.asarray(fields, dtype=complex)
    if a.ndim != 1 or e.ndim < 2 or e.shape[0] != len(a) or not len(a) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(e)):
        raise ContractError("consistent finite embedded field/excitation dimensions required")
    return np.tensordot(a, e, axes=(0, 0))


def evaluate_internal_excitation(integration, *, source_port, element_ports,
                                 target_excitation_by_condition):
    """Incident waves for embedded-field synthesis and net terminal powers.

    Actual loads are already in the network solve. Incident power and net
    delivered power are deliberately separate and are not both called IL.
    """
    if integration.get("status") not in {"NUMERICALLY_SOLVED", "NUMERICALLY_SOLVED_APPROXIMATION"}:
        return {"status": "UNKNOWN", "reason": "complete integrated wave solution required"}
    if source_port not in integration["external_ports"] or not element_ports or len(set(element_ports)) != len(element_ports):
        raise ContractError("existing source and distinct element ports required")
    if set(target_excitation_by_condition) != {s["condition_id"] for s in integration["samples"]}:
        raise ContractError("target discrete excitations required at every condition")
    source = integration["external_ports"].index(source_port)
    results = []
    for sample in integration["samples"]:
        if not set(element_ports) <= set(sample["port_order"]):
            raise ContractError("requested element port missing from integration")
        a, b = _complex_matrix(sample["incident_transfer_ri"]), _complex_matrix(sample["outgoing_transfer_ri"])
        if len(a) != len(sample["port_order"]) or len(b) != len(a) or any(len(row) != len(integration["external_ports"]) for row in a + b):
            raise ContractError("internal transfer dimensions mismatch")
        indices = [sample["port_order"].index(p) for p in element_ports]
        actual = [a[i][source] for i in indices]
        reflection = [b[i][source] for i in indices]
        target = target_excitation_by_condition[sample["condition_id"]]
        results.append({"condition_id": sample["condition_id"],
            "incident_excitation_ri": [[v.real, v.imag] for v in actual],
            "incident_power": [abs(v) ** 2 for v in actual],
            "net_delivered_power": [abs(v) ** 2 - abs(r) ** 2 for v, r in zip(actual, reflection)],
            "excitation_errors": relative_excitation_errors(actual, target)})
    return {"status": "COMPUTED", "element_ports": list(element_ports), "source_port": source_port,
            "conditions": results, "normalization": "unit incident wave at source; all other external ports matched",
            "physics_verified": False, "note": "net terminal power is not radiation efficiency or realized gain"}
