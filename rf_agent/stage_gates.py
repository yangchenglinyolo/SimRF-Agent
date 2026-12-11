"""Numeric gates for staged builds, evaluated on exported Touchstone samples only.

Every check is taken over the exported samples inside a declared band whose two
edges must themselves be exported samples. Nothing is interpolated and no
frequency is re-selected. Ports are 1-based, as in the Touchstone file.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

C0_MM_GHZ = 299.792458  # speed of light in mm * GHz
CHECKS = {"reflection_db", "transmission_db", "isolation_db", "imbalance_db", "phase_difference_deg",
          "excess_loss_db", "line_z0_ohm", "line_eps_eff", "multiline_eps_eff",
          "mutual_coupling_db", "active_reflection_db"}


def _db(value) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(value), np.finfo(float).tiny))


def band_samples(freqs, band_ghz) -> np.ndarray:
    freqs = np.asarray(freqs, float)
    lo, hi = float(band_ghz[0]), float(band_ghz[1])
    for edge in (lo, hi):
        if np.count_nonzero(np.isclose(freqs, edge, rtol=0, atol=1e-7)) != 1:
            raise ValueError(f"Band edge {edge} GHz is not an exported sample")
    return np.flatnonzero((freqs >= lo - 1e-7) & (freqs <= hi + 1e-7))


def extract_line(freqs_ghz, s, z_ref: float, length_mm: float, er_max: float) -> dict[str, np.ndarray]:
    """Characteristic impedance and effective permittivity of a uniform two-port line.

    Uses the ABCD form of the measured S matrix: Zc = sqrt(B/C), cosh(gamma l) = (A+D)/2.
    Zc is ill-conditioned where sin(beta l) is near zero, so `well_conditioned` marks
    samples with |sin(beta l)| >= 0.3; only those enter a gate. The reference planes
    are the ports, so launch parasitics are part of the result.
    """
    f = np.asarray(freqs_ghz, float)
    s = np.asarray(s)
    s11, s12, s21, s22 = s[:, 0, 0], s[:, 0, 1], s[:, 1, 0], s[:, 1, 1]
    a = ((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21)
    b = z_ref * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)
    c = ((1 - s11) * (1 - s22) - s12 * s21) / (2 * z_ref * s21)
    d = ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21)
    zc = np.sqrt(b / c)
    zc = np.where(zc.real < 0, -zc, zc)
    half = (a + d) / 2
    root = np.sqrt(half**2 - 1)
    grow = half + root
    grow = np.where(np.abs(grow) < 1, half - root, grow)       # e^{+gamma l}, magnitude >= 1
    beta_l = np.unwrap(np.angle(grow))
    # Resolve the 2*pi branch from the lowest sample: eps_eff must lie in [1, er_max].
    k0l = 2 * np.pi * f * length_mm / C0_MM_GHZ
    turns = [n for n in range(0, 64)
             if 1.0 <= ((beta_l[0] + 2 * np.pi * n) / k0l[0]) ** 2 <= er_max + 1e-9]
    if len(turns) != 1:
        raise ValueError("Line length and sweep start do not fix a unique phase branch; start the sweep lower")
    beta_l = beta_l + 2 * np.pi * turns[0]
    return {"z0_ohm": zc, "eps_eff": (beta_l / k0l) ** 2, "beta_l_rad": beta_l,
            "loss_db_per_mm": 20 * np.log10(np.abs(grow)) / length_mm,
            "well_conditioned": np.abs(np.sin(beta_l)) >= 0.3}


def _cascade(s: np.ndarray) -> np.ndarray:
    """Wave cascade (T) matrices of two-port S matrices, shape (n, 2, 2)."""
    s11, s12, s21, s22 = s[:, 0, 0], s[:, 0, 1], s[:, 1, 0], s[:, 1, 1]
    t = np.empty_like(s)
    t[:, 0, 0] = -(s11 * s22 - s12 * s21) / s21
    t[:, 0, 1] = s11 / s21
    t[:, 1, 0] = -s22 / s21
    t[:, 1, 1] = 1 / s21
    return t


def multiline_eps_eff(freqs_ghz, s_short, s_long, delta_length_mm: float, er_max: float) -> dict[str, np.ndarray]:
    """Effective permittivity and loss from two lines that differ only in length.

    T_long * inv(T_short) has eigenvalues exp(+-gamma * dL) when both lines share the
    same launches, so the port parasitics cancel. Needs identical width, stack and
    port construction; `delta_length_mm` is the added length of the longer line.
    """
    f = np.asarray(freqs_ghz, float)
    if delta_length_mm <= 0:
        raise ValueError("delta_length_mm must be positive")
    pair = np.matmul(_cascade(np.asarray(s_long)), np.linalg.inv(_cascade(np.asarray(s_short))))
    eig = np.linalg.eigvals(pair)
    k0d = 2 * np.pi * f * delta_length_mm / C0_MM_GHZ
    # exp(+gamma*dL) has phase +beta*dL. In a low-loss line the two eigenvalue magnitudes are
    # nearly equal, so the branch is fixed by phase: unique within [k0, k0*sqrt(er)]*dL at the
    # first sample, then followed by continuity (beta roughly proportional to frequency).
    start = [(np.angle(e) + 2 * np.pi * n, e) for e in eig[0] for n in range(0, 64)
             if k0d[0] - 1e-9 <= np.angle(e) + 2 * np.pi * n <= k0d[0] * math.sqrt(er_max) + 1e-9]
    if len(start) != 1:
        raise ValueError("Length difference and sweep start do not fix a unique phase branch; start the sweep lower")
    beta_d = np.empty(len(f))
    grow = np.empty(len(f), complex)
    beta_d[0], grow[0] = start[0]
    for i in range(1, len(f)):
        predicted = beta_d[i - 1] * f[i] / f[i - 1]
        options = [(np.angle(e) + 2 * np.pi * round((predicted - np.angle(e)) / (2 * np.pi)), e) for e in eig[i]]
        beta_d[i], grow[i] = min(options, key=lambda item: abs(item[0] - predicted))
    return {"eps_eff": (beta_d / k0d) ** 2,
            "loss_db_per_mm": 20 * np.log10(np.abs(grow)) / delta_length_mm,
            # Near beta*dL = n*pi the two eigenvalues coincide and the phase is poorly resolved.
            "well_conditioned": np.abs(np.sin(beta_d)) >= 0.3}


def evaluate_gate(ts: dict[str, Any], gate: dict[str, Any],
                  references: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Apply every check in `gate` to a parsed Touchstone. Returns per-check results and `passed`.

    `references` maps a stage id to the parsed Touchstone of an earlier passed stage,
    for checks that compare against it (multiline_eps_eff).
    """
    freqs = np.asarray(ts["freqs_ghz"], float)
    s_all = np.asarray(ts["S"])
    idx = band_samples(freqs, gate["band_ghz"])
    f, s = freqs[idx], s_all[idx]
    n = s.shape[1]
    out = []
    derived: dict[str, Any] = {}

    def port(p):
        if type(p) is not int or not 1 <= p <= n:
            raise ValueError(f"Port {p} is outside 1..{n}")
        return p - 1

    for check in gate["checks"]:
        kind = check.get("metric")
        if kind not in CHECKS:
            raise ValueError(f"Unknown gate metric {kind!r}; choose from {sorted(CHECKS)}")
        if ("max" in check) == ("min" in check) and kind != "line_z0_ohm":
            raise ValueError(f"{kind} needs exactly one of max or min")
        f_used = f
        if kind == "reflection_db":
            values = np.max(np.stack([_db(s[:, port(p), port(p)]) for p in check["ports"]]), axis=0)
        elif kind == "transmission_db":
            values = _db(s[:, port(check["to"]), port(check["from"])])
        elif kind == "isolation_db":
            i, j = (port(p) for p in check["ports"])
            values = np.maximum(_db(s[:, i, j]), _db(s[:, j, i]))
        elif kind == "mutual_coupling_db":
            if "max" not in check:
                raise ValueError("mutual_coupling_db requires a max threshold in dB")
            if "pairs" in check and check["pairs"] is not None:
                raw_pairs = check["pairs"]
                if not isinstance(raw_pairs, list) or not raw_pairs:
                    raise ValueError("mutual_coupling_db pairs must be a non-empty list of [port_i, port_j]")
                pair_idx = []
                for pair in raw_pairs:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]:
                        raise ValueError(f"Invalid mutual_coupling_db pair: {pair!r}")
                    pair_idx.append((port(pair[0]), port(pair[1])))
            else:
                raw_ports = list(check.get("ports") or range(1, n + 1))
                idx_ports = [port(p) for p in raw_ports]
                if len(set(idx_ports)) < 2 or len(set(idx_ports)) != len(idx_ports):
                    raise ValueError("mutual_coupling_db requires at least two distinct ports")
                pair_idx = [(idx_ports[a], idx_ports[b]) for a in range(len(idx_ports)) for b in range(a + 1, len(idx_ports))]
            values = np.max(np.stack([np.maximum(_db(s[:, i, j]), _db(s[:, j, i])) for i, j in pair_idx]), axis=0)
        elif kind == "active_reflection_db":
            if "max" not in check:
                raise ValueError("active_reflection_db requires a max threshold in dB")
            raw_ports = list(check.get("ports") or range(1, n + 1))
            idx_ports = [port(p) for p in raw_ports]
            if len(idx_ports) < 2 or len(set(idx_ports)) != len(idx_ports):
                raise ValueError("active_reflection_db requires at least two distinct ports")
            raw_phases = check.get("phases_deg")
            if raw_phases is None:
                phases = np.zeros(len(idx_ports), dtype=float)
            else:
                if not isinstance(raw_phases, list) or len(raw_phases) != len(idx_ports):
                    raise ValueError("active_reflection_db phases_deg must match ports length")
                phases = np.asarray(raw_phases, dtype=float)
            exc = np.exp(1j * np.radians(phases))
            gammas = []
            for m_idx, pi in enumerate(idx_ports):
                active_gamma = np.zeros(len(f), dtype=complex)
                for k_idx, pk in enumerate(idx_ports):
                    active_gamma = active_gamma + s[:, pi, pk] * exc[k_idx]
                active_gamma = active_gamma / exc[m_idx]
                gammas.append(_db(active_gamma))
            values = np.max(np.stack(gammas), axis=0)
        elif kind in ("imbalance_db", "phase_difference_deg", "excess_loss_db"):
            src = port(check["from"])
            outs = [s[:, port(p), src] for p in check["outputs"]]
            if kind == "excess_loss_db":
                values = -10 * np.log10(np.maximum(sum(np.abs(o) ** 2 for o in outs), np.finfo(float).tiny))
            elif len(outs) != 2:
                raise ValueError(f"{kind} compares exactly two outputs")
            elif kind == "imbalance_db":
                values = np.abs(_db(outs[0]) - _db(outs[1]))
            else:
                # angle(first) - angle(second), compared with the signed target.
                delta = np.degrees(np.angle(outs[0] * outs[1].conj())) - float(check.get("target", 0.0))
                values = np.abs((delta + 180) % 360 - 180)
        elif kind == "multiline_eps_eff":
            ref = (references or {}).get(check["reference_stage"])
            if ref is None:
                raise ValueError(f"multiline_eps_eff needs the passed stage {check['reference_stage']!r} as reference")
            ref_f = np.asarray(ref["freqs_ghz"], float)
            if n != 2 or len(ref_f) != len(freqs) or not np.allclose(ref_f, freqs, rtol=0, atol=1e-7):
                raise ValueError("Both lines must be two-ports exported on the same frequency grid")
            pair = multiline_eps_eff(freqs, np.asarray(ref["S"]), s_all, float(check["delta_length_mm"]),
                                     float(check["er_max"]))
            good = pair["well_conditioned"][idx]
            if np.count_nonzero(good) < 3:
                raise ValueError("Fewer than three well-conditioned samples in band; change the length difference")
            values = pair["eps_eff"][idx][good]
            derived["eps_eff_multiline_median"] = float(np.median(values))
            derived["loss_db_per_mm_multiline_median"] = float(np.median(pair["loss_db_per_mm"][idx][good]))
            f_used = f[good]
        else:
            if n != 2:
                raise ValueError("Line extraction needs a two-port file")
            line = extract_line(freqs, s_all, float(ts["z0_ohm"]), float(check["length_mm"]),
                                float(check["er_max"]))
            good = line["well_conditioned"][idx]
            if np.count_nonzero(good) < 3:
                raise ValueError("Fewer than three well-conditioned samples in band; change the line length")
            if kind == "line_z0_ohm":
                target = float(check["target"])
                z0 = line["z0_ohm"][idx][good].real
                values = 100 * np.abs(z0 - target) / target
                derived["z0_ohm_median"] = float(np.median(z0))
                derived["z0_ohm_range"] = [float(z0.min()), float(z0.max())]
                check = dict(check, max=float(check["max_deviation_pct"]))
            else:
                values = line["eps_eff"][idx][good]
                derived["eps_eff_median"] = float(np.median(values))
                derived["loss_db_per_mm_median"] = float(np.median(line["loss_db_per_mm"][idx][good]))
            f_used = f[good]
        k = int(np.argmax(values) if "max" in check else np.argmin(values))
        limit = check["max"] if "max" in check else check["min"]
        ok = values[k] <= limit if "max" in check else values[k] >= limit
        out.append({"metric": kind, "value": float(values[k]), "frequency_ghz": float(f_used[k]),
                    "limit": float(limit), "sense": "max" if "max" in check else "min", "passed": bool(ok),
                    "samples": int(len(values)),
                    **{key: check[key] for key in ("ports", "pairs", "phases_deg", "to", "from", "outputs", "target") if key in check}})
    if not out:
        raise ValueError("A gate needs at least one check")
    # The two-length value is free of launch parasitics, so it takes precedence for the wavelength.
    eps = derived.get("eps_eff_multiline_median", derived.get("eps_eff_median"))
    if eps is not None and gate.get("center_ghz"):
        derived["guided_wavelength_mm"] = C0_MM_GHZ / (float(gate["center_ghz"]) * math.sqrt(eps))
        derived["guided_wavelength_basis"] = ("two-length" if "eps_eff_multiline_median" in derived
                                              else "single line, port parasitics included")
    return {"band_ghz": [float(f[0]), float(f[-1])], "samples": int(len(f)), "checks": out,
            "derived": derived, "passed": all(row["passed"] for row in out)}
