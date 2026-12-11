"""Select and audit a physical shunt inductance on both absorber branches at fixed diode bias."""

import json
import re
from pathlib import Path
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import NOTICE, network
from .dual_hybrid_devices import _loaded, _read
from .mxd_loads import fixture_response
from .dual_hybrid_linewidth import boxes


def native_board(raw):
    geometry = boxes(raw)
    if len(geometry) < 20:
        raise ValueError("Incomplete native geometry history")
    ports = []
    for name in ("P1", "P2"):
        block = raw.rsplit("$begin '" + name + "'", 1)[-1].split("$end '" + name + "'", 1)[0]
        xyz = re.findall(r"[XYZ]Position='([-+.\deE]+)(?:mm)?'", block)
        if len(xyz) != 6 or any(
            item not in block
            for item in (
                "UseIntLine=true",
                "RenormImp='50ohm'",
                "DoDeembed=false",
                "BoundType='Lumped Port'",
            )
        ):
            raise ValueError("Missing native reference plane, integration line or impedance")
        ports.append(tuple(round(float(v), 10) for v in xyz))
    return geometry, ports


def sheet_inductance(physical_nh, reference_nh, reference_sheet_nh):
    """Preserve the inverse inductance added in the equivalent diode susceptance decomposition."""
    values = np.asarray([physical_nh, reference_nh, reference_sheet_nh], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Inductances must be finite and positive")
    offset = 1.0 / reference_sheet_nh - 1.0 / reference_nh
    if offset < -1e-10:
        raise ValueError("The reference decomposition has a negative compensation")
    return 1.0 / (1.0 / physical_nh + offset)


def metrics(power):
    return dict(
        center=float(power[100]),
        edge=float(power[-1]),
        floor=float(power.min()),
        floor_ghz=float(3.1 + 0.004 * power.argmin()),
        low_error=float(abs(power - 0.1).max()),
    )


def compare(high, low, ref_high, ref_low):
    edge = high["edge"] - ref_high["edge"]
    center = high["center"] - ref_high["center"]
    floor = high["floor"] - ref_high["floor"]
    low_error = ref_low["low_error"] - low["low_error"]
    return dict(
        edge=edge,
        center=center,
        floor=floor,
        low_error_reduction=low_error,
        score=edge + min(0.0, center) + min(0.0, floor) + min(0.0, low_error),
    )


def check_device_impedance(freq, curve, ga, gb, reference_nh):
    """Recover the diode alone from each physical control's released HFSS boundary table."""
    w = 2 * np.pi * freq
    grid = np.asarray(curve["frequency_ghz"])

    def interpolate(name):
        return np.interp(freq, grid, curve[name])

    if abs(freq[0] - grid[0]) > 1e-9 or abs(freq[-1] - grid[-1]) > 1e-9:
        raise ValueError("The diode curve must cover the original sweep")
    za = interpolate("DtcRA") + 1j * (
        w * curve["additional_series_l_nh"] - 1000 / (w * interpolate("DtcCA"))
    )
    offset = 1 / curve["equivalent_parallel_l_nh"] - 1 / reference_nh
    yb = 1 / interpolate("DtcRB") + 1j * (w * interpolate("DtcCB") / 1000 - offset / w)
    for reference, value in ((za, ga), (1 / yb, gb)):
        if value.shape != freq.shape or not np.allclose(
            value, (reference - 50) / (reference + 50), atol=1e-8, rtol=0
        ):
            raise ValueError("ADS device reflection differs from the released native diode table")


def propose(card):
    from .dual_hybrid_power import from_case as read_absorbers

    form = card["details"]["absorber_inductance_screen"]
    files = card["file_sha256"]
    runs = {r["arm"]: r for r in card["details"]["native_runs"]}
    grid = json.loads(path_for(form).read_bytes())
    if files.get(grid["archive_bank"]) != grid["bank_sha256"] or any(
        files.get(r["archive_ds"]) != r["sha256"] for r in grid["rows"].values()
    ):
        raise ValueError("Missing locked ADS screen")
    probe = json.loads(path_for(grid["probe_receipt"]).read_bytes())["observed"]["absorber_power"][0]
    if probe["parent"] != grid["rows"]["high"]["parent"] or grid["probe_receipt"] not in files:
        raise ValueError("Absorber-port power was not measured on the high reference")
    probe_only = dict(card, details=dict(card["details"], native_runs=[runs[probe["arm"]]]))
    readout = read_absorbers(probe_only, [card])["observed"]["absorber_power"][0]
    for stored, actual in zip(
        probe["at_reference_frequencies"], readout["at_reference_frequencies"], strict=True
    ):
        for name in (
            "frequency_ghz",
            "absorbed_in_pair",
            "transmitted",
            "direct_transmission",
            "reflected",
        ):
            if not np.isclose(stored[name], actual[name], atol=1e-12, rtol=0):
                raise ValueError("The registered diagnosis differs from the native port-power readout")
    mid, top = probe["at_reference_frequencies"][1:]
    fixture, _, freq, s, ev = _read(card, runs[grid["fixture"]], 10)
    evidence = [ev]
    with np.load(path_for(grid["archive_bank"]), allow_pickle=False) as bank:
        if not np.allclose(bank["frequency_ghz"], freq, atol=1e-9, rtol=0):
            raise ValueError("Different model and HFSS frequency grids")
        values = bank["values_nh"]
        nominal = np.asarray(grid["nominals"], dtype=float)
        ids = [int(np.flatnonzero(values == n).item()) for n in nominal]
        base = int(np.flatnonzero(nominal == grid["reference_nh"]).item())
        curves = {}
        controls = {}
        for role, row in grid["rows"].items():
            r = runs[row["parent"]]
            actual = _loaded(card, r)
            if (
                actual["control"] != row["bias"]
                or actual["fixed"] != [50.0, 2.2, 4.7, grid["reference_nh"]]
                or any(fixture[k] != v for k, v in actual["geometry"].items())
            ):
                raise ValueError("Fixture and fixed-voltage controls do not match")
            _, _, f, direct, source = _read(card, r, 2)
            if not np.array_equal(freq, f):
                raise ValueError("Control frequency mismatch")
            (curve_path,) = [p for p, h in files.items() if h == actual["curve_sha256"]]
            check_device_impedance(
                f,
                json.loads(path_for(curve_path).read_bytes()),
                bank["ga_" + role],
                bank["gb_" + role],
                grid["reference_nh"],
            )
            evidence.append(source)
            native = abs(direct[:, 1, 0]) ** 2
            predicted = fixture_response(
                s, f, bank["ga_" + role], bank["gb_" + role], absorber_l_nh=values[ids, None]
            )
            powers = abs(predicted[:, :, 1, 0]) ** 2
            curves[role] = [metrics(native + q - powers[base]) for q in powers]
            controls[role] = metrics(native)
    ranking = []
    for i, n in enumerate(nominal):
        if i != base:
            ranking.append(
                dict(
                    lb_nh=float(n),
                    index=ids[i],
                    **compare(curves["high"][i], curves["low"][i], controls["high"], controls["low"]),
                )
            )
    best = max(ranking, key=lambda r: (r["score"], r["edge"], -abs(r["lb_nh"] - grid["reference_nh"])))
    return dict(
        case_id=card["id"],
        observed=dict(
            high_absorption_center=mid["absorbed_in_pair"],
            high_absorption_edge=top["absorbed_in_pair"],
            controls=controls,
        ),
        evidence=evidence,
        proposal=dict(
            status="candidate",
            notice=NOTICE,
            parameter="lb_nh",
            old_nh=grid["reference_nh"],
            new_nh=best["lb_nh"],
            index=best["index"],
            ranking=ranking,
            control_arms={role: x["parent"] for role, x in grid["rows"].items()},
            criterion="High-state 3.9 GHz power gain minus declines in center power, band-floor power and low-state maximum error. Equal absolute power weights.",
            direct_checks=["high", "low", "high_absorber_readout"],
        ),
    )


def compare_loads(before, after, old_nh, new_nh):
    """Check both physical branches, including a diode represented with inverse-L compensation."""
    if len(before) != 8 or [r[0] for r in before] != [r[0] for r in after]:
        raise ValueError("Different load sheets")
    verified = {}
    for old, new in zip(before, after):
        name = old[0]
        if name not in ("LoadB0", "LoadB1"):
            if old != new:
                raise ValueError("Another sheet changed: " + name)
            continue
        if old[:3] != new[:3] or old[4:] != new[4:] or old[1] != "Parallel":
            raise ValueError("Absorber topology or diode data changed")
        expected = sheet_inductance(new_nh, old_nh, old[3])
        if not np.isclose(new[3], expected, atol=1e-9, rtol=0):
            raise ValueError("Incorrect physical-to-sheet inductance")
        verified[name] = float(new[3])
    if set(verified) != {"LoadB0", "LoadB1"}:
        raise ValueError("Both symmetric absorber branches are required")
    return verified


def assess(card):
    from .dual_hybrid_power import from_case as read_absorbers

    meta = card["details"]["absorber_inductance_trials"]
    pins = card["file_sha256"]
    form = meta["receipt"]
    proposal = json.loads(path_for(form).read_bytes())["proposal"]
    runs = {r["arm"]: r for r in card["details"]["native_runs"]}
    controls = proposal["control_arms"]
    states = {}
    evidence = []
    phase_changes = {}
    for role in ("high", "low"):
        parent = runs[controls[role]]
        selected = runs[meta["roles"][role]]
        old, new = [_loaded(card, r) for r in (parent, selected)]
        if (
            new["parent"] != old["arm"]
            or old["fixed"][:3] != new["fixed"][:3]
            or [old["fixed"][3], new["fixed"][3]] != [proposal["old_nh"], proposal["new_nh"]]
            or any(
                old[k] != new[k]
                for k in ("control", "sources", "curve_sha256", "geometry", "part", "phase_side_sha256")
            )
        ):
            raise ValueError("Another device parameter changed")
        effective = compare_loads(
            old["boundary_loads"], new["boundary_loads"], old["fixed"][3], new["fixed"][3]
        )
        geometry = []
        transfers = []
        for label, run in (("reference", parent), ("trial", selected)):
            folder = Path(run["project"]).parent
            raw = path_for((folder / "presolve.aedt").as_posix()).read_text("ascii", errors="replace")
            geometry.append(native_board(raw))
            config, gate, f, s, ev = _read(card, run, 2)
            transfers.append(s[:, 1, 0])
            m = metrics(abs(s[:, 1, 0]) ** 2)
            states[role + "_" + label] = dict(
                arm=run["arm"],
                bias=[config["state_a"], config["state_b"]],
                lb_nh=config["lb_nh"],
                edge_reflected=float(abs(s[-1, 0, 0]) ** 2),
                low_edge=float(abs(s[0, 1, 0]) ** 2),
                **m,
            )
            if label == "trial":
                release = json.loads(path_for((folder / "release.json").as_posix()).read_bytes())
                required = {pins[form], pins[parent["project"]], pins[parent["export"]]}
                if not required.issubset(release["inputs"].values()):
                    raise ValueError("M4 did not bind the selected action and its control")
                if not np.allclose(
                    gate["effective_lb_readback_nh"], list(effective.values()), rtol=0, atol=1e-9
                ):
                    raise ValueError("Saved inductance differs from AEDT readback")
                states[role + "_" + label]["sheet_nh"] = effective
            evidence.append(ev)
        if geometry[0] != geometry[1]:
            raise ValueError("Board primitive geometry changed")
        before, after = transfers
        if min(abs(before).min(), abs(after).min()) <= 1e-10:
            raise ValueError("Transfer phase undefined at a transmission zero")
        delta = np.angle(after * before.conj(), deg=True)
        largest = int(np.argmax(abs(delta)))
        phase_changes[role] = dict(
            center_deg=float(delta[100]),
            edge_deg=float(delta[-1]),
            worst_abs_deg=float(abs(delta[largest])),
            worst_frequency_ghz=float(f[largest]),
        )
    probe_runs = [runs["rp_high_edge"], runs[meta["roles"]["probe"]]]
    probes = dict(card, details=dict(card["details"], native_runs=probe_runs))
    budget = read_absorbers(probes, [card])
    budgets = budget["observed"]["absorber_power"]
    if [r["parent"] for r in budgets] != [controls["high"], meta["roles"]["high"]]:
        raise ValueError("Diagnostic port readout used a different high-state board")
    gains = compare(
        states["high_trial"], states["low_trial"], states["high_reference"], states["low_reference"]
    )
    a, b = [r["at_reference_frequencies"][-1] for r in budgets]
    gains["edge_absorption_reduction"] = a["absorbed_in_pair"] - b["absorbed_in_pair"]
    gains["probe_edge_output_gain"] = b["transmitted"] - a["transmitted"]
    gains["probe_gain_error"] = gains["probe_edge_output_gain"] - gains["edge"]
    bottleneck = states["high_trial"]["floor_ghz"]
    allocation = {}
    for probe, diagnostic in zip(probe_runs, budgets):
        parent = runs[diagnostic["parent"]]
        freq, measured = network(path_for(probe["export"]), 4)
        direct_freq, direct = network(path_for(parent["export"]), 2)
        if not np.array_equal(freq, direct_freq):
            raise ValueError("Power-split frequencies differ from the direct board")
        samples = []
        for target in (bottleneck, 3.9):
            i = int(np.argmin(abs(freq - target)))
            if abs(freq[i] - target) > 1e-8:
                raise ValueError("Limiting frequency absent from the probe data")
            reflected, transmitted, upper, lower = abs(measured[i, :, 0]) ** 2
            samples.append(
                dict(
                    ghz=float(freq[i]),
                    transmitted=float(transmitted),
                    reflected=float(reflected),
                    absorbed=float(upper + lower),
                    other=float(1 - reflected - transmitted - upper - lower),
                    direct=float(abs(direct[i, 1, 0]) ** 2),
                )
            )
        allocation[parent["arm"]] = samples
    low_run = runs[controls["low"]]
    fine_run = runs[meta["fine_control"]]
    standard, fine = compare_thresholds(card, low_run, fine_run)
    shift = abs(standard["low_error"] - fine["low_error"])
    followup = None
    if abs(gains["low_error_reduction"]) <= shift:
        followup = dict(
            status="candidate",
            test="complete_low_inductance_pair",
            low_trial=meta["roles"]["low"],
            fine_control=fine_run["arm"],
            old_nh=proposal["old_nh"],
            new_nh=proposal["new_nh"],
            max_delta_s=0.01,
            criterion="The signs must agree and the smaller absolute paired gain must exceed the change between the two paired gains.",
        )
    return dict(
        case_id=card["id"],
        observed=dict(
            states=states,
            gains=gains,
            absorbers=budgets,
            power_at_trial_floor_and_edge=allocation,
            phase_changes=phase_changes,
            reference_low_error_mesh_shift=shift,
            absorption_and_output_improve=min(gains["edge"], gains["edge_absorption_reduction"]) > 0,
            all_objectives_improve=min(
                gains[k] for k in ("center", "floor", "edge", "low_error_reduction")
            )
            >= 0,
        ),
        evidence=evidence + budget["evidence"] + [fine["evidence"]],
        proposal=followup,
    )


def compare_thresholds(card, standard, fine):
    rows = []
    geometries = []
    for run, threshold in ((standard, 0.02), (fine, 0.01)):
        loaded = _loaded(card, run)
        _, _, freq, s, ev = _read(card, run, 2)
        raw = path_for(Path(run["project"]).with_name("presolve.aedt").as_posix()).read_text(
            "ascii", errors="replace"
        )
        if re.search(r"^\s*MaxDeltaS=" + re.escape(str(threshold)) + r"\s*$", raw, re.M) is None:
            raise ValueError("Native adaptive threshold differs")
        geometries.append(native_board(raw))
        rows.append(
            dict(
                arm=run["arm"],
                lb_nh=loaded["fixed"][3],
                loaded=loaded,
                evidence=ev,
                **metrics(abs(s[:, 1, 0]) ** 2),
            )
        )
    if geometries[0] != geometries[1] or any(
        rows[0]["loaded"][k] != rows[1]["loaded"][k]
        for k in ("control", "geometry", "part", "fixed", "curve_sha256", "boundary_loads")
    ):
        raise ValueError("The adaptive rerun changed the board or device")
    return rows


def repeat(card):
    meta = card["details"]["absorber_inductance_repeat"]
    receipt = meta["receipt"]
    q = json.loads(path_for(receipt).read_bytes())["proposal"]
    runs = {r["arm"]: r for r in card["details"]["native_runs"]}
    roles = meta["roles"]
    if (
        q["test"] != "complete_low_inductance_pair"
        or q["low_trial"] != roles["standard_trial"]
        or q["fine_control"] != roles["fine_control"]
        or q["max_delta_s"] != 0.01
    ):
        raise ValueError("Wrong registered low-state repeat")
    inputs = json.loads(
        path_for(
            Path(runs[roles["fine_trial"]]["project"]).with_name("release.json").as_posix()
        ).read_bytes()
    )["inputs"]
    for f in [receipt] + [
        runs[roles[k]][a] for k in ("fine_control", "standard_trial") for a in ("project", "export")
    ]:
        if card["file_sha256"][f] not in inputs.values():
            raise ValueError("M4 did not bind the matched controls")
    controls = compare_thresholds(card, runs[roles["standard_control"]], runs[roles["fine_control"]])
    trials = compare_thresholds(card, runs[roles["standard_trial"]], runs[roles["fine_trial"]])
    gains = []
    for a, b in zip(controls, trials):
        if [a["lb_nh"], b["lb_nh"]] != [q["old_nh"], q["new_nh"]]:
            raise ValueError("Released inductance differs from the original trial")
        compare_loads(
            a["loaded"]["boundary_loads"], b["loaded"]["boundary_loads"], a["lb_nh"], b["lb_nh"]
        )
        gains.append(a["low_error"] - b["low_error"])
    shift = abs(gains[0] - gains[1])
    resolved = gains[0] * gains[1] > 0 and min(abs(g) for g in gains) > shift
    rows = [
        {k: r[k] for k in ("arm", "lb_nh", "center", "floor", "edge", "low_error")}
        for r in (controls[0], trials[0], controls[1], trials[1])
    ]
    return dict(
        case_id=card["id"],
        observed=dict(
            states=rows,
            low_error_reduction=gains,
            gain_shift=shift,
            resolved=resolved,
            direction=("improvement" if gains[0] > 0 else "degradation") if resolved else "unresolved",
        ),
        evidence=[r["evidence"] for r in controls + trials],
        proposal=None,
    )
