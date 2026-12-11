"""Plan a physical P1 transformer and audit input matching at a common reference plane."""

import json
from pathlib import Path, PureWindowsPath
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import NOTICE, network
from .dual_hybrid_devices import _loaded


def cascade(a, b):
    """External two-port after joining a:P2 to b:P1 at the same real reference impedance."""
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    if a.shape[-2:] != (2, 2):
        raise ValueError("Expected two complex two-ports")
    den = 1 - a[..., 1, 1] * b[..., 0, 0]
    if np.any(abs(den) < 1e-12):
        raise ValueError("Singular internal reflection loop")
    out = np.empty_like(a, dtype=complex)
    out[..., 0, 0] = a[..., 0, 0] + a[..., 0, 1] * b[..., 0, 0] * a[..., 1, 0] / den
    out[..., 1, 0] = b[..., 1, 0] * a[..., 1, 0] / den
    out[..., 0, 1] = a[..., 0, 1] * b[..., 0, 1] / den
    out[..., 1, 1] = b[..., 1, 1] + b[..., 1, 0] * a[..., 1, 1] * b[..., 0, 1] / den
    return out


def external_metrics(freq, s, indices=None):
    """Matched P2 and 50 ohms at P1. Keep the source reflection in the impedance conversion."""
    center = int(np.argmin(abs(freq - 3.5)))
    power = abs(s[:, 1, 0]) ** 2
    reflection = abs(s[:, 0, 0]) ** 2
    points = []
    for i in (0, center, len(freq) - 1) if indices is None else indices:
        g = s[i, 0, 0]
        z = 50 * (1 + g) / (1 - g) if abs(1 - g) > 1e-12 else None
        points.append(
            dict(
                ghz=float(freq[i]),
                output=float(power[i]),
                reflected=float(reflection[i]),
                zin_ohm=[float(z.real), float(z.imag)] if z is not None else None,
                output_per_accepted_power=float(power[i] / (1 - reflection[i]))
                if reflection[i] < 1 - 1e-12
                else None,
            )
        )
    return dict(
        references=points,
        worst_high_output=float(power.min()),
        worst_low_error=float(abs(power - 0.1).max()),
        worst_reflection=float(reflection.max()),
        minimum_output_ghz=float(freq[np.argmin(power)]),
    )


def propose(case):
    """Cascade ADS two-ports with the original HFSS boards for candidate selection."""
    protocol = case["details"]["input_match_grid"]
    pins = case["file_sha256"]
    if protocol not in pins:
        raise ValueError("The selection index is missing")
    grid = json.loads(path_for(protocol).read_bytes())
    if pins.get(grid["archive_bank"]) != grid["bank_sha256"] or any(
        pins.get(v["archive"]) != v["sha256"] for v in grid["datasets"]
    ):
        raise ValueError("ADS data or candidate line bank differs from the source lock")
    runs = {r["arm"]: r for r in case["details"]["native_runs"]}
    rows = [_loaded(case, runs[grid[k]]) for k in ("anchor", "low")]
    if (
        any(rows[0][k] != rows[1][k] for k in ("part", "sources", "geometry", "fixed", "phase_side_sha256"))
        or rows[0]["control"][1] == rows[1]["control"][1]
    ):
        raise ValueError("High and low states must be paired on identical geometry and phase bias")
    freq, high = network(path_for(runs[grid["anchor"]]["export"]), 2)
    _, low = network(path_for(runs[grid["low"]]["export"]), 2)
    with np.load(path_for(grid["archive_bank"]), allow_pickle=False) as bank:
        widths = bank["width_mm"]
        lines = bank["s"]
        if (
            list(widths) != grid["widths"]
            or not np.all(np.diff(widths) > 0)
            or lines.shape != (len(widths), len(freq), 2, 2)
            or not np.allclose(bank["frequency_ghz"], freq, atol=1e-9, rtol=0)
            or not np.isfinite(lines).all()
        ):
            raise ValueError("Invalid ADS width sweep or frequency registration")
    estimates = [
        dict(
            width_mm=float(w),
            high=external_metrics(freq, cascade(a, high)),
            low=external_metrics(freq, cascade(a, low)),
        )
        for w, a in zip(widths, lines)
    ]
    (ref,) = [v for v in estimates if v["width_mm"] == grid["reference_width_mm"]]
    choices = [
        v
        for v in estimates
        if v["high"]["worst_high_output"] > ref["high"]["worst_high_output"]
        and v["high"]["references"][-1]["reflected"] < ref["high"]["references"][-1]["reflected"]
    ]
    observed = {r["arm"]: external_metrics(freq, m) for r, m in zip(rows, (high, low))}
    if not choices:
        return dict(
            case_id=case["id"], observed=observed, evidence=[r["evidence"] for r in rows], proposal=None
        )
    floor = max(choices, key=lambda v: v["high"]["worst_high_output"])
    balanced = max(
        choices, key=lambda v: v["high"]["worst_high_output"] + v["high"]["references"][1]["output"]
    )
    q = dict(
        status="candidate",
        notice=NOTICE,
        parameter="match_width_mm",
        anchor=grid["anchor"],
        low=grid["low"],
        control_width_mm=ref["width_mm"],
        length_mm=grid["length_mm"],
        collar_mm=grid["collar_mm"],
        tab_width_mm=grid["tab_width_mm"],
        candidates=dict(balanced=balanced["width_mm"], band=floor["width_mm"]),
        screen=estimates,
        criterion="Same tab and P1 plane. Band prioritizes minimum high-state transmission. Balanced gives equal weight to center and full-band minimum high-state transmission. Both require lower 3.9 GHz reflection. Audit the unchanged low bias independently.",
    )
    return dict(case_id=case["id"], observed=observed, evidence=[r["evidence"] for r in rows], proposal=q)


def as_built(project, original, state, gate):
    """Compare saved CAD primitives and both reference planes to the released extension."""
    from .dual_hybrid_linewidth import boxes

    def copper(name):
        path = Path(name).with_name("presolve.aedt").as_posix()
        return boxes(path_for(path).read_text(encoding="ascii", errors="replace"))

    old, new = copper(original), copper(project)
    width, length, collar, tab = (
        state[k] for k in ("match_width_mm", "match_length_mm", "collar_mm", "tab_width_mm")
    )
    x = state["arm_mm"]
    y = state["vertical_arm_mm"] + 4
    specs = {
        "InputMatchLine": (x - width / 2, y, 0, width, length, 0.035),
        "InputMatchCollar": (x - 0.85, y + length, 0, 1.7, collar, 0.035),
        "TabCore": (x - tab / 2, y, -0.762, tab, length + collar, 0.762),
        "TabGround": (x - tab / 2, y, -0.797, tab, length + collar, 0.035),
    }
    keys = ("XPosition", "YPosition", "ZPosition", "XSize", "YSize", "ZSize")
    cad_tab = [new[name]["XSize"] for name in ("TabCore", "TabGround")]
    for name, expected in specs.items():
        part = new.pop(name)
        if not np.allclose([part[k] for k in keys], expected, rtol=0, atol=1e-7):
            raise ValueError("Saved input matching tab or conductor differs from the proposal")
    old["Air"]["YSize"] = round(old["Air"]["YSize"] + length + collar, 8)
    measured = [gate[k] for k in ("match_width_mm", "match_length_mm", "collar_mm", "p1_y_mm", "p2_y_mm")]
    if new != old or not np.allclose(
        measured, [width, length, collar, y + length + collar, y], atol=1e-7, rtol=0
    ):
        raise ValueError("Original bridge, stack, airbox or port plane changed unexpectedly")
    return tab_measurement_report(gate, state["design"], cad_tab)


def tab_measurement_report(gate, design, cad_tab):
    """Recover the known legacy log overwrite only after the two native CAD widths agree."""
    if len(cad_tab) != 2 or not np.isclose(cad_tab[0], cad_tab[1], rtol=0, atol=1e-7):
        raise ValueError("Substrate and ground differ at the matching tab")
    logged = gate["tab_width_mm"]
    if isinstance(logged, str):
        overwritten = PureWindowsPath(logged)
        if overwritten.name != "DtcCB.tab" or overwritten.parent.name != design:
            raise ValueError("Unknown nonnumeric tab-width entry")
        return dict(
            recorded=logged,
            core_mm=cad_tab[0],
            ground_mm=cad_tab[1],
            source="fingerprinted presolve CAD",
            status="incorrect_log_field",
        )
    faces = gate.get("tab_face_widths_mm", [])
    if len(faces) != 2 or not np.allclose([logged, *faces], cad_tab[0], atol=1e-7, rtol=0):
        raise ValueError("Tab face widths disagree with the preserved CAD")
    return dict(
        recorded=logged,
        core_mm=cad_tab[0],
        ground_mm=cad_tab[1],
        source="native CAD and readback",
        status="verified",
    )


def assess(case, parent_case):
    """Recalculate the six direct trials, pairing the same bias and external reference planes."""
    meta = case["details"]["input_match_trials"]
    pins = case["file_sha256"]
    receipt = meta["proposal"]
    if receipt not in pins:
        raise ValueError("Missing preregistered selection receipt")
    proposal = json.loads(path_for(receipt).read_bytes())["proposal"]
    parents = {r["arm"]: r for r in parent_case["details"]["native_runs"]}
    widths = dict(proposal["candidates"], control=proposal["control_width_mm"])
    states = {}
    direct = {}
    evidence = []
    for run in case["details"]["native_runs"]:
        config = json.loads(path_for(run["configuration"]).read_bytes())
        gate = json.loads(path_for(run["readback"]).read_bytes())
        parent = parents[config["parent"]]
        role = config["role"]
        if parent["arm"] not in (proposal["anchor"], proposal["low"]) or any(
            config[k] != v
            for k, v in (
                ("match_width_mm", widths[role]),
                ("match_length_mm", proposal["length_mm"]),
                ("collar_mm", proposal["collar_mm"]),
                ("tab_width_mm", proposal["tab_width_mm"]),
            )
        ):
            raise ValueError("Input matching geometry differs from M3 selection")
        release = Path(run["project"]).with_name("release.json").as_posix()
        inputs = json.loads(path_for(release).read_bytes())["inputs"]
        if (
            pins[receipt] not in inputs.values()
            or parent_case["file_sha256"][parent["export"]] not in inputs.values()
            or parent_case["file_sha256"][parent["project"]] not in inputs.values()
        ):
            raise ValueError("M4 omitted the original project, data or M3 proposal")
        before = _loaded(parent_case, parent)
        after = _loaded(case, run)
        if any(
            before[k] != after[k]
            for k in (
                "part",
                "source_kind",
                "control",
                "geometry",
                "fixed",
                "sources",
                "curve_sha256",
                "boundary_loads",
            )
        ):
            raise ValueError("Port extension changed a frozen device parameter")
        tab_check = as_built(run["project"], parent["project"], config, gate)
        f, s = network(path_for(run["export"]), 2)
        power = "high" if parent["arm"] == proposal["anchor"] else "low"
        if (power, role) in direct:
            raise ValueError("Duplicate input match role")
        d = external_metrics(f, s)
        direct[power, role] = dict(
            arm=run["arm"],
            role=role,
            power_state=power,
            width_mm=config["match_width_mm"],
            tab_audit=tab_check,
            **d,
        )
        if parent["arm"] not in states:
            freq, matrix = network(path_for(parent["export"]), 2)
            states[parent["arm"]] = external_metrics(freq, matrix)
            evidence.append(before["evidence"])
        evidence.append(after["evidence"])
    if set(direct) != {(p, k) for p in ("high", "low") for k in widths}:
        raise ValueError("Incomplete matched-plane high and low experiment")
    ref = direct["high", "control"]
    low_ref = direct["low", "control"]
    comparisons = []
    for role in proposal["candidates"]:
        hi = direct["high", role]
        lo = direct["low", role]
        lower, center, upper = range(3)
        floor_gain = hi["worst_high_output"] - ref["worst_high_output"]
        center_gain = hi["references"][center]["output"] - ref["references"][center]["output"]
        edge_gain = ref["references"][upper]["reflected"] - hi["references"][upper]["reflected"]
        comparisons.append(
            dict(
                role=role,
                width_mm=widths[role],
                high_center_gain=center_gain,
                high_band_floor_gain=floor_gain,
                high_edge_reflection_reduction=edge_gain,
                low_band_error_reduction=low_ref["worst_low_error"] - lo["worst_low_error"],
                high_edge_output_gain=hi["references"][upper]["output"] - ref["references"][upper]["output"],
                high_bottom_output_gain=hi["references"][lower]["output"]
                - ref["references"][lower]["output"],
                passed_registered_high_objective=bool(
                    edge_gain > 0 and floor_gain > 0 and (role == "band" or center_gain + floor_gain > 0)
                ),
            )
        )
    balanced = next(c for c in comparisons if c["role"] == "balanced")
    repeat = None
    if balanced["high_center_gain"] * balanced["high_band_floor_gain"] < 0:
        repeat = dict(
            status="candidate",
            test="repeat_equal_weight_tradeoff",
            metric="center_output_plus_minimum_band_output",
            control=ref["arm"],
            candidate=direct["high", "balanced"]["arm"],
            max_delta_s=0.01,
            rule="Require positive equal-weight gain at both thresholds and a smaller absolute gain change than both gains. Require lower upper-edge reflection and a higher band floor at both thresholds.",
        )
    return dict(
        case_id=case["id"],
        observed=dict(direct=list(direct.values()), original=states, comparisons=comparisons),
        evidence=evidence,
        proposal=repeat,
    )


def repeat_result(case, standard_case):
    """Replay the equal-weight tradeoff with both tolerance settings."""
    from .dual_hybrid_linewidth import boxes

    meta = case["details"]["input_match_repeat"]
    receipt = meta["proposal"]
    pins = case["file_sha256"]
    if receipt not in pins:
        raise ValueError("Missing released repeat proposal")
    proposal = json.loads(path_for(receipt).read_bytes())["proposal"]
    if proposal["test"] != "repeat_equal_weight_tradeoff" or proposal["max_delta_s"] != 0.01:
        raise ValueError("Wrong repeat protocol")
    standards = {run["arm"]: run for run in standard_case["details"]["native_runs"]}
    observed = {}
    evidence = []
    for run in case["details"]["native_runs"]:
        state = json.loads(path_for(run["configuration"]).read_bytes())
        name = state["standard_run"]
        if name not in (proposal["control"], proposal["candidate"]):
            raise ValueError("Unregistered fine state")
        standard = standards[name]
        old = json.loads(path_for(standard["configuration"]).read_bytes())
        if any(state[k] != v for k, v in old.items() if k != "design") or state["max_delta_s"] != 0.01:
            raise ValueError("Attempted mesh comparison also changes the geometry or load")
        release = Path(run["project"]).with_name("release.json").as_posix()
        inputs = json.loads(path_for(release).read_bytes())["inputs"]
        if not {
            pins[receipt],
            standard_case["file_sha256"][standard["project"]],
            standard_case["file_sha256"][standard["export"]],
        }.issubset(inputs.values()):
            raise ValueError("M4 did not bind the directly solved comparison")
        pair = []
        for owner, item, threshold in ((standard_case, standard, 0.02), (case, run, 0.01)):
            row = _loaded(owner, item)
            evidence.append(row["evidence"])
            prefix = Path(item["project"])
            text = path_for(prefix.with_name("presolve.aedt").as_posix()).read_text(
                encoding="ascii", errors="replace"
            )
            if f"MaxDeltaS={threshold}" not in (line.strip() for line in text.splitlines()):
                raise ValueError("Wrong saved adaptive convergence threshold")
            if owner is case:
                gate = json.loads(path_for(item["readback"]).read_bytes())
                if (
                    gate.get("max_delta_s") != threshold
                    or gate.get("tab_width_mm") != state["tab_width_mm"]
                    or gate.get("tab_face_widths_mm") != [state["tab_width_mm"]] * 2
                ):
                    raise ValueError(
                        "New native readback must measure the substrate and ground tab numerically"
                    )
            freq, s = network(path_for(item["export"]), 2)
            result = external_metrics(freq, s)
            pair.append((row, boxes(text)))
            role = "control" if name == proposal["control"] else "candidate"
            key = ("standard" if threshold == 0.02 else "fine") + "_" + role
            if key in observed:
                raise ValueError("Duplicate mesh control")
            observed[key] = dict(arm=item["arm"], threshold=threshold, **result)
        if pair[0][1] != pair[1][1] or any(
            pair[0][0][k] != pair[1][0][k]
            for k in ("part", "control", "sources", "geometry", "fixed", "curve_sha256", "boundary_loads")
        ):
            raise ValueError("Device or native primitive differences found in the repeated model")
    if len(observed) != 4:
        raise ValueError("Incomplete mesh repeat")
    gains = {}
    for level in ("standard", "fine"):
        a, b = (observed[level + "_" + role] for role in ("control", "candidate"))
        center = b["references"][1]["output"] - a["references"][1]["output"]
        floor = b["worst_high_output"] - a["worst_high_output"]
        reflected = a["references"][-1]["reflected"] - b["references"][-1]["reflected"]
        gains[level] = dict(
            center=center,
            band_floor=floor,
            equal_weight_sum=center + floor,
            edge_reflection_reduction=reflected,
        )
    difference = abs(gains["standard"]["equal_weight_sum"] - gains["fine"]["equal_weight_sum"])
    confirmed = all(
        g["equal_weight_sum"] > difference and min(g["band_floor"], g["edge_reflection_reduction"]) > 0
        for g in gains.values()
    )
    return dict(
        case_id=case["id"],
        observed=dict(
            states=observed,
            gains=gains,
            empirical_gain_shift=difference,
            resolved_equal_weight_improvement=confirmed,
        ),
        evidence=evidence,
    )
