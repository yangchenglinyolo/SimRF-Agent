"""Tier-1 default card and Tier-2 gates (field feedback, 2026-12-06).

Tier-1 runs after every HFSS solve at near-zero cost and returns one compact card:
validity (passivity, reciprocity), contiguous matched band and in-band worst value,
normalised impedance quadrant at the worst and centre samples, detuning with a
constrained scaling candidate, a single-section port-side match candidate, and an
optional radiation summary. Every prediction in the card is circuit level and needs a
new HFSS solve before it counts as a result.

Tier-2 tools are opened only when their physical precondition holds (tier2_gates).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .devices_v4.common_v4 import longest_contiguous_span
from .evidence_reliability import check_physical_validity
from .frequency_scaling import NOTICE, observed_center_ghz, propose_frequency_scaling, tdr_applicable  # noqa: F401
from .physics_reduction import dissipation_eigenmodes, impedance_quadrant_and_notch_robustness

C0_MM_GHZ = 299.792458


def _db(x) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(np.asarray(x)), 1e-15))


def single_section_match(freqs_ghz, gamma, band_ghz, *, z0: float = 50.0, eps_eff: float = 2.9,
                         z_range_ohm=(20.0, 120.0), z_step_ohm: float = 1.0, grid_mm: float = 0.1) -> dict[str, Any]:
    """Best single line section (Zs, length) inserted at the port reference plane.

    Zin = Zs (ZL + j Zs tan(bl)) / (Zs + j ZL tan(bl)) with ZL from the solved reflection.
    One eps_eff is used for every Zs, so the electrical length of a section much wider or
    narrower than the reference line is approximate. Circuit-level prediction.
    """
    f = np.asarray(freqs_ghz, float)
    sel = (f >= band_ghz[0] - 1e-7) & (f <= band_ghz[1] + 1e-7)
    if not sel.any():
        raise ValueError("No exported samples inside the band")
    g = np.asarray(gamma)[sel]
    fb = f[sel]
    zl = z0 * (1 + g) / np.where(np.abs(1 - g) > 1e-12, 1 - g, 1e-12)
    lam_mid = C0_MM_GHZ / (0.5 * (fb[0] + fb[-1]) * math.sqrt(eps_eff))
    lengths = np.arange(grid_mm, 0.5 * lam_mid + grid_mm / 2, grid_mm)
    zs = np.arange(z_range_ohm[0], z_range_ohm[1] + z_step_ohm / 2, z_step_ohm)
    beta = 2 * math.pi * fb * math.sqrt(eps_eff) / C0_MM_GHZ
    t = np.tan(lengths[:, None] * beta[None, :])[None, :, :]               # (1, L, F)
    zsv = zs[:, None, None]
    zin = zsv * (zl[None, None, :] + 1j * zsv * t) / (zsv + 1j * zl[None, None, :] * t)
    worst = np.max(np.abs((zin - z0) / (zin + z0)), axis=-1)                 # (Z, L)
    i, j = np.unravel_index(int(np.argmin(worst)), worst.shape)
    base = float(np.max(_db(g)))
    best = float(20 * np.log10(max(worst[i, j], 1e-15)))
    # An optimum on the edge of the impedance range is not a real optimum: the true one lies
    # outside what a printable line can do.
    at_bound = bool(i in (0, len(zs) - 1))
    return {"status": "CANDIDATE", "notice": NOTICE, "section_z_ohm": float(zs[i]),
            "section_length_mm": round(float(lengths[j]), 6), "eps_eff_assumed": eps_eff,
            "baseline_worst_db": base, "predicted_worst_db": best, "predicted_improvement_db": base - best,
            "at_search_bound": at_bound, "z_range_ohm": list(z_range_ohm),
            "note": ("Optimum sits on the impedance search bound; a single section is not a good fit here"
                     if at_bound else
                     "Convert section_z_ohm to a width from a verified line stage, then solve the cascade in HFSS")}


def tier2_gates(*, freqs_ghz=None, eps_eff: float | None = None, device_length_mm: float | None = None,
                solved_samples: int | None = None, free_parameters: int | None = None,
                rounds_without_progress: int = 0, monotonicity_conflict: bool = False,
                suspected_higher_mode: bool = False) -> dict[str, Any]:
    """Which expert tools may run now, each with the precondition that decided it."""
    gates: dict[str, Any] = {}
    if freqs_ghz is None or eps_eff is None or device_length_mm is None:
        gates["tdr"] = {"allowed": False, "reason": "needs the sweep, eps_eff and device_length_mm"}
    else:
        t = tdr_applicable(freqs_ghz, eps_eff, device_length_mm)
        gates["tdr"] = {"allowed": t["applicable"],
                        "reason": f"dz={t['spatial_resolution_mm']:.1f} mm vs 0.3 x L = {t['limit_mm']:.1f} mm"}
    if solved_samples is None or free_parameters is None:
        gates["jacobian_svd"] = {"allowed": False, "reason": "needs solved_samples and free_parameters"}
    else:
        need = free_parameters + 2
        gates["jacobian_svd"] = {"allowed": solved_samples >= need,
                                 "reason": f"{solved_samples} solved samples of the same topology, needs p+2={need}"}
    gates["bode_fano"] = {"allowed": rounds_without_progress >= 2,
                          "reason": f"{rounds_without_progress} consecutive solves without progress; opens at 2"}
    trigger = [name for name, on in (("monotonicity conflict", monotonicity_conflict),
                                     ("suspected higher-order mode", suspected_higher_mode)) if on]
    gates["l3_fields"] = {"allowed": bool(trigger),
                          "reason": ("; ".join(trigger) + " -> export one-frequency fields") if trigger else
                          "escalation only: needs a monotonicity conflict or a suspected higher-order mode"}
    for name in ("space_mapping", "srft", "internal_port", "symmetry_modes", "group_delay"):
        gates[name] = {"allowed": True, "reason": "no automatic gate; use when the Tier-1 card does not explain the failure"}
    return gates


def _network_diagnostics(f: np.ndarray, s: np.ndarray, sel_idx: np.ndarray, center_ghz: float,
                         reflection_limit_db: float, *, split_limit_db: float = 0.3,
                         topology_hint: str = "branchline") -> tuple[dict[str, Any], list[str]]:
    """Zero-cost multiport transmission, split, phase, isolation, and 3-port even/odd mode summary."""
    n = s.shape[1]
    k_mid = int(sel_idx[int(np.argmin(np.abs(f[sel_idx] - center_ghz)))])
    actions: list[str] = []

    s21_db = _db(s[sel_idx, 1, 0])
    s31_db = _db(s[sel_idx, 2, 0])
    signed_split = s21_db - s31_db  # positive => P2 receives more power than P3
    i_wsplit = int(np.argmax(np.abs(signed_split)))
    s31_over_s21 = float(abs(s[k_mid, 2, 0]) / max(abs(s[k_mid, 1, 0]), 1e-12))
    out_pwr_worst_db = float(
        np.min(10.0 * np.log10(np.maximum(np.abs(s[sel_idx, 1, 0]) ** 2 + np.abs(s[sel_idx, 2, 0]) ** 2, 1e-15)))
    )
    dphi = np.angle(s[sel_idx, 2, 0] * np.conj(s[sel_idx, 1, 0]), deg=True)
    dphi_c = float(np.angle(s[k_mid, 2, 0] * np.conj(s[k_mid, 1, 0]), deg=True))
    dphi_rel = ((dphi - dphi_c + 180.0) % 360.0) - 180.0 + dphi_c

    split_info = {
        "center_ghz": round(float(f[k_mid]), 4),
        "s21_center_db": round(float(_db(s[k_mid, 1, 0])), 3),
        "s31_center_db": round(float(_db(s[k_mid, 2, 0])), 3),
        "signed_split_center_db": round(float(_db(s[k_mid, 1, 0]) - _db(s[k_mid, 2, 0])), 3),
        "s31_over_s21_mag_center": round(s31_over_s21, 4),
        "max_abs_split_db": round(float(abs(signed_split[i_wsplit])), 3),
        "signed_split_at_worst_db": round(float(signed_split[i_wsplit]), 3),
        "worst_split_ghz": round(float(f[sel_idx[i_wsplit]]), 4),
        "total_output_power_worst_db": round(out_pwr_worst_db, 3),
        "phase_s31_minus_s21_center_deg": round(dphi_c, 2),
        "phase_s31_minus_s21_range_deg": [round(float(np.min(dphi_rel)), 2), round(float(np.max(dphi_rel)), 2)],
    }

    if n == 3:
        iso_db_all = np.maximum(_db(s[:, 1, 2]), _db(s[:, 2, 1]))
        iso_channel = "S23/S32"
    else:
        iso_db_all = _db(s[:, 3, 0])
        iso_channel = "S41"
    k_wiso = int(sel_idx[int(np.argmax(iso_db_all[sel_idx]))])
    k_miso = int(np.argmin(iso_db_all))
    iso_meets = bool(iso_db_all[k_wiso] <= reflection_limit_db)
    iso_info = {
        "channel": iso_channel,
        "in_band_worst_db": round(float(iso_db_all[k_wiso]), 3),
        "worst_ghz": round(float(f[k_wiso]), 4),
        "meets_limit": iso_meets,
        "sweep_min_db": round(float(iso_db_all[k_miso]), 3),
        "sweep_min_ghz": round(float(f[k_miso]), 4),
        "sweep_min_at_edge": bool(k_miso in (0, len(f) - 1)),
    }

    net: dict[str, Any] = {"split": split_info, "isolation": iso_info}

    if n == 3:
        gamma_e = complex(s[k_mid, 1, 1] + s[k_mid, 1, 2])
        gamma_o = complex(s[k_mid, 1, 1] - s[k_mid, 1, 2])
        mag_e, mag_o = abs(gamma_e), abs(gamma_o)
        dom = ("odd_mode" if mag_o > 1.25 * mag_e else
               "even_mode" if mag_e > 1.25 * mag_o else "mixed_even_and_odd")
        net["output_even_odd_center"] = {
            "freq_ghz": round(float(f[k_mid]), 4),
            "even_mag_db": round(float(_db(mag_e)), 3),
            "even_phase_deg": round(float(np.angle(gamma_e, deg=True)), 1),
            "odd_mag_db": round(float(_db(mag_o)), 3),
            "odd_phase_deg": round(float(np.angle(gamma_o, deg=True)), 1),
            "dominant_mode": dom,
        }

    if split_info["max_abs_split_db"] > float(split_limit_db):
        sign_worst = split_info["signed_split_at_worst_db"]
        if n >= 4:
            if topology_hint == "siw_coupler":
                direction = (
                    "P2 > P3 (under-coupled): increase TE10/TE20 coupling beat phase (lengthen aperture l_ap_mm or tune dual-mode width w_coup_mm)"
                    if sign_worst > 0 else
                    "P3 > P2 (over-coupled): reduce TE10/TE20 coupling beat phase (shorten aperture l_ap_mm or tune dual-mode width w_coup_mm)"
                )
            else:
                direction = (
                    "P2 > P3 (through-heavy): raise shunt admittance (widen shunt arm) and/or narrow series arm, keeping Ys^2 - Yp^2 = Y0^2 to preserve match"
                    if sign_worst > 0 else
                    "P3 > P2 (coupled-heavy): lower shunt admittance (narrow shunt arm) and/or widen series arm, keeping Ys^2 - Yp^2 = Y0^2 to preserve match"
                )
            actions.append(
                f"Power split |S21-S31| reaches {split_info['max_abs_split_db']:.2f} dB at "
                f"{split_info['worst_split_ghz']:.3f} GHz (|S31/S21|={s31_over_s21:.3f} at center, limit {float(split_limit_db):g} dB) -> {direction}"
            )
        else:
            actions.append(
                f"Output power split asymmetry |S21-S31| reaches {split_info['max_abs_split_db']:.2f} dB at "
                f"{split_info['worst_split_ghz']:.3f} GHz (limit {float(split_limit_db):g} dB): check arm symmetry"
            )

    if not iso_meets:
        edge_note = " (sweep edge; true isolation null is outside sweep)" if iso_info["sweep_min_at_edge"] else ""
        mode_note = ""
        if n == 3:
            dom = net["output_even_odd_center"]["dominant_mode"]
            lever = {
                "odd_mode": "dominated by arm electrical length / isolation resistor resonance -> tune arm length first",
                "even_mode": "dominated by branch quarter-wave Z0 / arm length -> tune branch width w70 and arm length",
                "mixed_even_and_odd": "tune arm length and branch width w70 together",
            }[dom]
            mode_note = f"; output center mismatch is {dom} ({lever})"
        actions.append(
            f"Isolation {iso_channel} worst in-band is {iso_info['in_band_worst_db']:.2f} dB at "
            f"{iso_info['worst_ghz']:.3f} GHz; sweep minimum {iso_info['sweep_min_db']:.2f} dB at "
            f"{iso_info['sweep_min_ghz']:.3f} GHz{edge_note}{mode_note}"
        )

    return net, actions


def tier1_card(ts: dict[str, Any], *, band_ghz, center_ghz: float, reflection_limit_db: float = -15.0,
               ports: list[int] | None = None, eps_eff: float = 2.9, parameters: dict[str, float] | None = None,
               locked: list[str] | None = None, scale_locked: list[str] | None = None,
               scale_origins: dict[str, float] | None = None,
               scale_bounds: dict[str, tuple[float, float]] | None = None, grid_mm: float = 0.1,
               split_limit_db: float = 0.3, include_port_side_match: bool = True, allow_scaling: bool = True,
               topology_hint: str = "branchline",
               radiation: dict[str, Any] | None = None, tier2_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compact Tier-1 card for one solved Touchstone. Ports are 1-based."""
    f = np.asarray(ts["freqs_ghz"], float)
    s = np.asarray(ts["S"])
    n = s.shape[1]
    ports = ports or list(range(1, n + 1))
    if any(type(p) is not int or not 1 <= p <= n for p in ports):
        raise ValueError(f"ports must be 1..{n}")
    for edge in band_ghz:
        if np.count_nonzero(np.isclose(f, edge, rtol=0, atol=1e-7)) != 1:
            raise ValueError(f"Band edge {edge} GHz is not an exported sample")
    sel = (f >= band_ghz[0] - 1e-7) & (f <= band_ghz[1] + 1e-7)
    sel_idx = np.flatnonzero(sel)
    z0 = float(ts.get("z0_ohm", 50.0))

    d = dissipation_eigenmodes(ts)
    physical = check_physical_validity(ts)
    card: dict[str, Any] = {
        "band_ghz": list(band_ghz), "center_ghz": center_ghz, "samples_in_band": int(sel.sum()),
        "validity": {"passive": bool(d["passivity_ok"]), "lambda_min": d["lambda_min"],
                     "lambda_min_ghz": d["lambda_min_freq_ghz"], "physically_valid": bool(physical["valid"])},
        "reflection": [], "impedance": [], "next_actions": [],
    }
    if not physical["valid"]:
        card["next_actions"].append("S parameters fail passivity or reciprocity: recheck ports, references and "
                                    "convergence before changing geometry")
        return card

    worst_overall = None
    for p in ports:
        db = _db(s[:, p - 1, p - 1])
        ok = db <= reflection_limit_db
        width, lo, hi = longest_contiguous_span(f, ok, containing_ghz=center_ghz)
        k = int(sel_idx[np.argmax(db[sel_idx])])
        row = {"port": p, "in_band_worst_db": float(db[k]), "worst_ghz": float(f[k]),
               "contiguous_band_ghz": [lo, hi] if width > 0 else None,
               "contiguous_width_mhz": 1000 * width, "covers_band": bool(width > 0 and lo <= band_ghz[0] + 1e-7
                                                                          and hi >= band_ghz[1] - 1e-7)}
        card["reflection"].append(row)
        if worst_overall is None or row["in_band_worst_db"] > worst_overall["in_band_worst_db"]:
            worst_overall = row
        quad = impedance_quadrant_and_notch_robustness(ts, target_band_ghz=band_ghz, port_index=p - 1)
        card["impedance"].append({"port": p, "at_worst": quad["impedance_worst"], "at_centre": quad["impedance_center"],
                                  "steep_notches": quad["robustness_flags"]})

    meets = worst_overall["in_band_worst_db"] <= reflection_limit_db
    card["meets_reflection_limit"] = bool(meets)
    if meets:
        card["next_actions"].append(f"Reflection meets {reflection_limit_db} dB on every exported band sample; "
                                    "check transmission, isolation and phase next")

    # Detuning from the contiguous matched run of the worst port.
    worst_port = worst_overall["port"]
    effective_locked = scale_locked if scale_locked is not None else (locked or [])
    obs = None
    try:
        obs = observed_center_ghz(f, s[:, worst_port - 1, worst_port - 1], reflection_limit_db, center_ghz)
    except ValueError:
        card["detuning"] = {"port": worst_port, "observed_center_ghz": None,
                            "reason": f"no contiguous run below {reflection_limit_db} dB in the sweep"}

    if obs is not None:
        factor = obs["center_ghz"] / center_ghz
        min_factor = obs["min_s11_ghz"] / center_ghz
        card["detuning"] = {
            "port": worst_port, "observed_center_ghz": obs["center_ghz"], "run_ghz": obs["run_ghz"],
            "sweep_ghz": obs["sweep_ghz"], "basis": obs["basis"], "scale_factor": factor,
            "truncated": obs["truncated"], "truncated_low": obs["truncated_low"],
            "truncated_high": obs["truncated_high"], "center_bound": obs["center_bound"],
            "min_s11_ghz": obs["min_s11_ghz"], "min_s11_db": obs["min_s11_db"],
        }
        if not meets and obs["truncated"]:
            if obs["center_bound"] == "lower_bound" and (factor >= 1.015 or min_factor >= 1.05) and obs["min_s11_ghz"] >= center_ghz:
                undershoot = f"; midpoint {factor:.4f} undershoots" if factor >= 1.015 else ""
                card["next_actions"].append(
                    f"Matched band of P{worst_port} ({obs['run_ghz'][0]:.3f}-{obs['run_ghz'][1]:.3f} GHz) is clipped at "
                    f"the upper sweep edge; min |S11|={obs['min_s11_db']:.2f} dB at {obs['min_s11_ghz']:.3f} GHz, so true "
                    f"resonance >= {obs['min_s11_ghz']:.3f} GHz (scale >= {min_factor:.4f}{undershoot}). "
                    "Extend resonant electrical lengths"
                )
            elif obs["center_bound"] == "upper_bound" and (factor <= 0.985 or min_factor <= 0.95) and obs["min_s11_ghz"] <= center_ghz:
                undershoot = f"; midpoint {factor:.4f} undershoots" if factor <= 0.985 else ""
                card["next_actions"].append(
                    f"Matched band of P{worst_port} ({obs['run_ghz'][0]:.3f}-{obs['run_ghz'][1]:.3f} GHz) is clipped at "
                    f"the lower sweep edge; min |S11|={obs['min_s11_db']:.2f} dB at {obs['min_s11_ghz']:.3f} GHz, so true "
                    f"resonance <= {obs['min_s11_ghz']:.3f} GHz (scale <= {min_factor:.4f}{undershoot}). "
                    "Shorten resonant electrical lengths"
                )
        elif not meets and abs(factor - 1) >= 0.015:
            if allow_scaling:
                card["next_actions"].append(
                    f"Matched band of P{worst_port} is centred at {obs['center_ghz']:.3f} GHz (scale {factor:.4f}): "
                    "try constrained frequency scaling before local edits")
                if parameters:
                    try:
                        card["scaling_candidate"] = propose_frequency_scaling(
                            {"freqs_ghz": f, "S": s[:, worst_port - 1:worst_port, worst_port - 1:worst_port]},
                            parameters, target_center_ghz=center_ghz, locked=effective_locked,
                            limit_db=reflection_limit_db, grid_mm=grid_mm, origins=scale_origins,
                            bounds=scale_bounds)
                    except ValueError as exc:
                        card["scaling_error"] = str(exc)
            else:
                card["next_actions"].append(
                    f"Matched band of P{worst_port} is centred at {obs['center_ghz']:.3f} GHz (scale {factor:.4f}); "
                    "check dual-band ratio / stub tuning rather than uniform single-band scaling")

    if not meets:
        imp = next(i for i in card["impedance"] if i["port"] == worst_port)["at_worst"]
        card["next_actions"].append(
            f"P{worst_port} at {imp['freq_ghz']} GHz: z = {imp['r_norm']:+.3f} {imp['x_norm']:+.3f}j ({imp['tag']}) "
            f"-> {imp['directional_hint']}")
        if include_port_side_match:
            match = single_section_match(f, s[:, worst_port - 1, worst_port - 1], band_ghz, z0=z0,
                                         eps_eff=eps_eff, grid_mm=grid_mm)
            card["port_side_match"] = match
            if (not match["at_search_bound"] and match["predicted_improvement_db"] >= 3
                    and match["predicted_worst_db"] <= reflection_limit_db):
                card["next_actions"].append(
                    f"A {match['section_z_ohm']:.0f} ohm, {match['section_length_mm']:.1f} mm section at P{worst_port} "
                    f"is predicted to reach {match['predicted_worst_db']:.1f} dB (circuit level): build and solve it")

    if n >= 3:
        net, net_actions = _network_diagnostics(f, s, sel_idx, center_ghz, reflection_limit_db,
                                                split_limit_db=split_limit_db, topology_hint=topology_hint)
        card["network"] = net
        card["next_actions"].extend(net_actions)

    steep = [n_ for i in card["impedance"] for n_ in i["steep_notches"]]
    context = dict(tier2_context or {})
    context.setdefault("freqs_ghz", f)
    context.setdefault("eps_eff", eps_eff)
    if steep:
        context["suspected_higher_mode"] = True
    card["tier2"] = tier2_gates(**context)
    if radiation is not None:
        card["radiation"] = radiation
        beam = radiation.get("beam", {})
        e, h = beam.get("planes", {}).get("E", {}), beam.get("planes", {}).get("H", {})
        for name, plane in (("E", e), ("H", h)):
            if plane.get("peak_angle_deg") is not None and abs(plane["peak_angle_deg"]) > 5:
                card["next_actions"].append(f"{name}-plane beam peak is {plane['peak_angle_deg']:+.0f} deg off broadside: "
                                            "check feed symmetry before trading match for gain")
        fbr = beam.get("front_to_back_db")
        if fbr is not None and fbr < 15:
            card["next_actions"].append(f"Front-to-back ratio {fbr:.1f} dB: check ground size and back radiation")
    card["notice"] = NOTICE + "（预测项）；反射、阻抗、分配、隔离与辐射读数来自已求解的 HFSS 导出"
    return card
