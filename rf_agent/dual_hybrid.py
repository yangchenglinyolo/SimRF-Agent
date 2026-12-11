"""Assess a terminated dual hybrid and select single-load trials from its native six-port model."""
from pathlib import Path

import numpy as np

from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal

F0 = 3.5
NOTICE = "电路级预测，未经 HFSS 验证"
LIMITS = {"amplitude_error_db": 0.5, "phase_error_deg": 5.0, "return_loss_db": 15.0}


def network(path, ports):
    freq, values, names = read_snp(Path(path), ports)
    if names != {i: f"P{i}" for i in range(1, ports + 1)}:
        raise ValueError("Unexpected port order for the dual-hybrid fixture")
    require_linear_grid(freq, 3.1, 3.9, 201)
    require_passive_reciprocal(values)
    return np.asarray(freq), np.asarray(values)


def terminate(matrix, resistance, reactance):
    """P1/P2 external. P3/P4 equal jX, P5/P6 equal R. Include all internal reflections."""
    loads = np.stack(np.broadcast_arrays(1j * reactance, 1j * reactance, resistance, resistance), axis=-1)
    gamma = ((loads - 50) / (loads + 50))[..., :, None]
    internal = np.linalg.solve(np.eye(4) - gamma * matrix[..., 2:, 2:], gamma * matrix[..., 2:, :2])
    return matrix[..., :2, :2] + matrix[..., :2, 2:] @ internal


def db(values):
    return 20 * np.log10(np.maximum(np.abs(values), 1e-15))


def observables(matrix, attenuation_db, phase_deg):
    transmission = matrix[..., 1, 0]
    phase_error = np.angle(transmission * np.exp(-1j * np.deg2rad(phase_deg)), deg=True)
    return {"s21_db": db(transmission), "phase_deg": np.angle(transmission, deg=True),
            "s11_db": db(matrix[..., 0, 0]), "s22_db": db(matrix[..., 1, 1]),
            "amplitude_error_db": db(transmission) + attenuation_db, "phase_error_deg": phase_error}


def violations(obs):
    return np.stack(np.broadcast_arrays(
        np.abs(obs["amplitude_error_db"]) / LIMITS["amplitude_error_db"],
        np.abs(obs["phase_error_deg"]) / LIMITS["phase_error_deg"],
        10 ** ((obs["s11_db"] + LIMITS["return_loss_db"]) / 20),
        10 ** ((obs["s22_db"] + LIMITS["return_loss_db"]) / 20)), axis=-1)


def summarize(freq, matrix, attenuation_db, phase_deg):
    center = int(np.argmin(abs(freq - F0)))
    if abs(freq[center] - F0) > 1e-8:
        raise ValueError("The registered center is missing from the frequency grid")
    obs = observables(matrix, attenuation_db, phase_deg)
    ratio = violations(obs)
    valid = np.max(ratio, axis=1) <= 1
    interval = None
    if valid[center]:
        left = next((j+1 for j in range(center-1, -1, -1) if not valid[j]), 0)
        right = next((j-1 for j in range(center+1, len(freq)) if not valid[j]), len(freq)-1)
        interval = {"lower_ghz": float(freq[left]), "upper_ghz": float(freq[right]),
                    "points": right-left+1, "width_mhz": float(1000*(freq[right]-freq[left]))}
    return {"center": {name: float(value[center]) for name, value in obs.items()},
            "limits": dict(LIMITS), "center_band": interval, "passing_points": int(valid.sum()),
            "whole_band_pass": bool(valid.all()), "center_normalized_error": float(ratio[center].max()),
            "worst": {key: {"ratio": float(col.max()), "frequency_ghz": float(freq[int(col.argmax())])}
                      for key, col in zip(("amplitude", "phase", "input_match", "output_match"), ratio.T)}}


def load_response(six, freq, state):
    """Preserve series LC or RLC dispersion when scoring a fixed component state across the band."""
    omega = 2*np.pi*freq
    if "ca_pf" in state:
        xa = omega*state["la_nh"] - 1000/(omega*state["ca_pf"])
        xb = omega*state["lb_nh"] - 1000/(omega*state["cb_pf"])
        return terminate(six, state["r_ohm"] + 1j*xb, xa)
    return terminate(six, state["r"], state["x"]*F0/freq)


def propose(freq, six, direct, state, attenuation_db, phase_deg):
    """Anchor the reduced model at a fresh direct solve. Rank changes to exactly one paired control."""
    fixed = "ca_pf" in state
    if fixed:
        state = {k: state[k] for k in ("ca_pf", "cb_pf", "r_ohm", "la_nh", "lb_nh")}
        if (state["r_ohm"] != 50 or state["la_nh"] != 3 or state["lb_nh"] != 3
                or any(not .2 <= state[k] <= 2. for k in ("ca_pf", "cb_pf"))):
            raise ValueError("Fixed-load protocol uses R=50 ohm, both L=3 nH, C=0.2..2 pF")
        grid = np.arange(200, 2001) / 1000.
        axes = [(key, state[key], grid) for key in ("ca_pf", "cb_pf")]
    else:
        state = {k:state[k] for k in ("r", "x")}
        if not (0 < state["r"] and state["x"] < 0):
            raise ValueError("This protocol requires a resistive pair and a capacitive pair")
        c0 = -1000/(2*np.pi*F0*state["x"])
        axes = [("capacitance_pf", c0, np.unique(np.r_[np.geomspace(.04, 5., 2200).round(3), c0])),
                ("resistance_ohm", state["r"], np.unique(np.r_[np.arange(.5,120.01,.1).round(1), state["r"]]))]

    def changed(key, value):
        if fixed:
            return {**state, key:value}
        if key == "capacitance_pf":
            return {**state, "x":-1000/(2*np.pi*F0*value)}
        return {**state, "r":value}

    index = int(np.argmin(abs(freq-F0)))
    observed = summarize(freq, direct, attenuation_db, phase_deg)
    base = load_response(six, freq, state)
    residual = direct - base
    ranked = []
    for key, old, grid in axes:
        forecast = load_response(six[index], F0, changed(key,grid)) + residual[index]
        costs = violations(observables(forecast, attenuation_db, phase_deg)).max(axis=-1)
        # A center-passing trial must also be evaluated across the band to avoid choosing a one-point notch.
        for i in np.flatnonzero(costs <= max(1.0, costs.min()+1e-7)):
            if abs(grid[i]-old) < 1e-7:
                continue
            settings = changed(key, float(grid[i]))
            predicted = load_response(six, freq, settings) + residual
            summary = summarize(freq, predicted, attenuation_db, phase_deg)
            span = (summary["center_band"] or {}).get("width_mhz", 0)
            priority = (max(1., costs[i]), -round(span, 6), costs[i], abs(np.log(grid[i]/old)))
            ranked.append((priority, key, float(old), float(grid[i]), settings, summary))
    response = {"observed":observed, "calibration":{"at_center_max_complex_residual":float(abs(residual[index]).max()),
                "band_max_complex_residual":float(abs(residual).max())}, "proposal":None}
    if ranked:
        _, key, old, new, settings, prediction = min(ranked,key=lambda row:row[0])
        old_span = (observed["center_band"] or {}).get("width_mhz",0)
        new_span = (prediction["center_band"] or {}).get("width_mhz",0)
        improves = prediction["center_normalized_error"] < observed["center_normalized_error"]-1e-5
        if (old_span > 0 and new_span <= old_span+1e-5) or not (improves or new_span > old_span+1e-5):
            return response
        response["proposal"] = {"status":"candidate","notice":NOTICE,"parameter":key,"old":old,"new":new,
            "settings":settings,"prediction":prediction,
            "decision_rule":"Prioritize passing the registered center, then the width of its contiguous passing sample interval."}
    return response


def paired_capacitors(freq, six, direct, state, attenuation_db, phase_deg, prioritize_transfer=False):
    """Select a prospective two-capacitor code at f0, holding the resistor and inductors fixed."""
    anchor = {k:state[k] for k in ("r_ohm", "la_nh", "lb_nh", "ca_pf", "cb_pf")}
    index = int(np.argmin(abs(freq-F0)))
    residual = direct - load_response(six, freq, anchor)

    def costs(ca, cb):
        candidate = {**anchor, "ca_pf":ca, "cb_pf":cb}
        center = load_response(six[index], F0, candidate) + residual[index]
        ratios = violations(observables(center, attenuation_db, phase_deg))
        return ratios[..., :2].max(axis=-1) if prioritize_transfer else ratios.max(axis=-1)

    coarse = np.arange(200, 2001, 10)/1000.
    ca, cb = np.meshgrid(coarse, coarse)
    scores = costs(ca,cb)
    # Preserve candidates on either side of the attenuator's series resonance.
    split = 1000/((2*np.pi*F0)**2*anchor["lb_nh"])
    finalists = set()
    for branch in (cb < split, cb >= split):
        score = np.where(branch, scores, np.inf)
        i,j = np.unravel_index(int(score.argmin()), score.shape)
        u = np.unique(np.clip(np.arange(-14,15)+round(ca[i,j]*1000),200,2000))/1000.
        v = np.unique(np.clip(np.arange(-14,15)+round(cb[i,j]*1000),200,2000))/1000.
        qa,qb = np.meshgrid(u,v)
        refined = costs(qa,qb)
        for k in np.argsort(refined,axis=None)[:32]:
            finalists.add((float(qa.flat[k]),float(qb.flat[k])))
    choices = []
    for a,b in sorted(finalists):
        candidate = {**anchor,"ca_pf":a,"cb_pf":b}
        projected = load_response(six,freq,candidate)+residual
        rows = summarize(freq,projected,attenuation_db,phase_deg)
        span = (rows["center_band"] or {}).get("width_mhz",0)
        score = rows["center_normalized_error"]
        transfer = max(abs(rows["center"]["amplitude_error_db"])/LIMITS["amplitude_error_db"],
                       abs(rows["center"]["phase_error_deg"])/LIMITS["phase_error_deg"])
        rank = ((round(transfer,3),score) if prioritize_transfer else (max(1.,score),-round(span,6),score))
        choices.append((rank,candidate,rows))
    _, state, forecast = min(choices,key=lambda row:row[0])
    return {"status":"candidate","notice":NOTICE,"settings":state,"prediction":forecast,
            "priority":"center_transfer" if prioritize_transfer else "transfer_and_match",
            "selection":"Two capacitor codes selected together on the registered frequency grid. Both fixed inductors and the absorber are frozen."}


def from_case(case, attenuation_db=None, phase_deg=None, paired=False, prioritize_transfer=False):
    from hub.rag.corpus import path_for
    meta = case["details"].get("dual_hybrid")
    if not meta:
        raise ValueError("The case has no dual-hybrid calibration and target")
    runs = {r["arm"]:r for r in case["details"]["native_runs"]}
    direct = runs[meta["direct"]]
    six = runs[meta["six"]]
    if any(name not in case["file_sha256"] for name in (direct["export"], six["export"], meta["configuration"])):
        raise ValueError("Missing verified dual-hybrid evidence")
    import json
    settings = json.loads(path_for(meta["configuration"]).read_bytes())
    f, sd = network(path_for(direct["export"]),2)
    g, ss = network(path_for(six["export"]),6)
    np.testing.assert_array_equal(f,g)
    goal_db = meta["attenuation_db"] if attenuation_db is None else attenuation_db
    goal_phase = meta["phase_deg"] if phase_deg is None else phase_deg
    result = propose(f, ss, sd, settings, goal_db, goal_phase)
    if paired:
        if "ca_pf" not in settings:
            raise ValueError("Paired capacitor control requires a verified fixed-R LC/RLC case")
        result["paired_candidate"] = paired_capacitors(f, ss, sd, settings, goal_db, goal_phase, prioritize_transfer)
    elif prioritize_transfer:
        raise ValueError("The center-transfer option applies to paired capacitor synthesis")
    return {"case_id": case["id"], "reference_ohm": 50, "target": {"attenuation_db": goal_db, "phase_deg": goal_phase},
            "evidence": [{k: r[k] for k in ("project", "export")} for r in (direct, six)], **result}
