"""Select a single physical bridge spacing and validate independently solved high and low states."""

import json
from math import isclose
from pathlib import Path

import numpy as np

from hub.rag.corpus import path_for
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_devices import _read
from .dual_hybrid_stage_power import read_lines


def validate_translation(before, after, length):
    original, ports = native_board(before)
    observed, new_ports = native_board(after)
    delta = length - 8.0
    if original.keys() != observed.keys():
        raise ValueError("A primitive was added or removed")
    for name, old in original.items():
        expect = old.copy()
        if name in {"Substrate", "Ground", "Air", "Interstage"}:
            expect["XSize"] += delta
        elif name.startswith(("B", "Island", "InputFeedB", "LoadFeedB", "PadB", "ViaB")):
            expect["XPosition"] += delta
        if expect.keys() != observed[name].keys() or any(
            abs(v - observed[name][k]) > 1e-7 for k, v in expect.items()
        ):
            raise ValueError("Uncontrolled board change in " + name)
    expected = np.array(ports)
    expected[1, [0, 3]] += delta
    if not np.allclose(expected, new_ports, atol=1e-7, rtol=0):
        raise ValueError("The external reference plane did not follow its own bridge")


def validate_load_lines(before, after, delta):
    for name in ("LoadA00", "LoadA01", "LoadA10", "LoadA11", "LoadR0", "LoadR1", "LoadB0", "LoadB1"):
        required = ("BoundType='Lumped RLC'",)
        expected = np.array(read_lines(before, name, required))
        if not name.startswith("LoadA"):
            expected[[0, 3]] += delta
        actual = read_lines(after, name, required)
        if not np.allclose(expected, actual, rtol=0, atol=1e-7):
            raise ValueError("A component current line moved relative to its bridge: " + name)


def native_metrics(f, s):
    t = abs(s[:, 1, 0]) ** 2
    r = abs(s[:, 0, 0]) ** 2
    return dict(
        center=float(t[100]),
        edge=float(t[-1]),
        floor=float(t.min()),
        floor_ghz=float(f[t.argmin()]),
        low_error=float(abs(t - 0.1).max()),
        low_error_ghz=float(f[abs(t - 0.1).argmax()]),
        edge_reflected=float(r[-1]),
        edge_residual=float(1 - t[-1] - r[-1]),
        center_phase_deg=float(np.angle(s[100, 1, 0], deg=True)),
    )


def feedback(case):
    details = case["details"]
    pins = case["file_sha256"]
    form = details["bridge_spacing_study"]
    fixture = details["power_diagnosis"]
    if form not in pins or fixture not in pins:
        raise ValueError("Missing ADS or four-geometry power diagnosis")
    diagnostic = json.loads(path_for(fixture).read_bytes())
    if (
        diagnostic["case_id"] != "dual35-stage-absorber-direct"
        or len(diagnostic["observed"]["widths"]) != 4
    ):
        raise ValueError("Expected four independently observed absorber geometries")
    ads = json.loads(path_for(form).read_bytes())
    rows = ads["rows"]
    bank = {(r["code"], r["length_mm"]): r for r in rows}
    lengths = sorted({r["length_mm"] for r in rows})
    grid = {4.0, 5.0, 6.0, 9.0, 10.0, 11.0, 12.0, *(k / 10 for k in range(70, 90))}
    if (
        len(bank) != len(rows)
        or set(bank) != {(c, l) for c in (120, 125) for l in grid}
        or any(pins.get(r["dataset"]) != r["sha256"] or r["netlist"] not in pins for r in rows)
    ):
        raise ValueError("Uncontrolled paired ADS screen")
    data = {}
    actual = {}
    evidence = []
    designs = {}
    for run in details["native_runs"]:
        state, gate, f, s, ev = _read(case, run, 2)
        code = state["ads_code"]
        length = state.get("stage_spacing_mm", 8.0)
        if (
            state["state_a"] != 12
            or state["state_b"] != {120: 0.5, 125: 6.0}[code]
            or (code, length) in actual
            or set(gate["ports"]) != {"P1", "P2"}
            or len(gate["loads"]) != 8
        ):
            raise ValueError("Incorrect readback, diode bias or duplicate run")
        if length != 8 and any(
            abs(gate[k] - length) > 1e-7 for k in ("interconnect_mm", "stage_spacing_readback_mm")
        ):
            raise ValueError("Spacing was not read back")
        actual[code, length] = dict(
            arm=run["arm"], length_mm=length, b_v=state["state_b"], **native_metrics(f, s)
        )
        data[code, length] = abs(s[:, 1, 0]) ** 2
        designs[code, length] = (state, gate, run)
        evidence.append(ev)
    ranks = []
    for length in lengths:
        predicted = {}
        for code in (120, 125):
            base_row = bank[code, 8.0]
            if (
                base_row["parent"] != actual[code, 8.0]["arm"]
                or bank[code, length]["parent"] != base_row["parent"]
            ):
                raise ValueError("ADS and native anchor differ")
            p = data[code, 8.0] + np.asarray(bank[code, length]["power"]) - np.asarray(base_row["power"])
            if p.shape != (201,) or not np.isfinite(p).all():
                raise ValueError("ADS sweep is incomplete")
            predicted[code] = p
        gain = float(predicted[125].min() - actual[125, 8.0]["floor"])
        low_gain = float(actual[120, 8.0]["low_error"] - abs(predicted[120] - 0.1).max())
        ranks.append(dict(length_mm=length, high_floor_change=gain, low_error_reduction=low_gain))
    # Equal incident-power units. Prefer a joint predicted gain, then highest summed improvement.
    choice = max(
        (r for r in ranks if r["length_mm"] != 8),
        key=lambda r: (
            min(r["high_floor_change"], r["low_error_reduction"]) >= 0,
            r["high_floor_change"] + r["low_error_reduction"],
            -abs(r["length_mm"] - 8),
        ),
    )
    length = choice["length_mm"]
    variants = [
        dict(
            key=f"gap_run_{c}",
            **{k: bank[c, length][k] for k in ("parent", "cell", "length_mm", "sha256", "dataset")},
        )
        for c in (120, 125)
    ]
    plan = dict(
        test="straight_interstage_spacing",
        variants=variants,
        length_mm=length,
        nominal_width_mm=1.7,
        repeat=dict(
            max_delta_s=0.01,
            reused_low_control="pb_anchor_fine",
            runs=[
                dict(key="gpf_base_high", parent="ht_dev_smv32_125", length_mm=8.0),
                dict(key="gpf_high", parent="ht_dev_smv32_125", length_mm=length),
                dict(key="gpf_low", parent="ht_dev_smv32_120", length_mm=length),
            ],
            criterion="Require both standard and tightened gains to have the same sign and their smaller magnitude to exceed the absolute difference between meshes; apply separately to each objective.",
        ),
        decision="Compare high-state minimum power and low-state worst absolute error from 0.1 over the same 201 points; report both centers and phase separately.",
    )
    obj = dict(
        case_id=case["id"],
        observed=dict(states=list(actual.values())),
        evidence=evidence,
        proposal=plan,
        screen=dict(notice="电路级预测，未经 HFSS 验证", ranking=ranks),
    )
    if len(actual) == 2:
        return obj
    if set(actual) != {(c, l) for c in (120, 125) for l in (8.0, length)}:
        raise ValueError("Missing paired direct control")
    for c in (120, 125):
        old, g0, r0 = designs[c, 8.0]
        new, g1, r1 = designs[c, length]
        if (
            any(
                old[k] != new[k]
                for k in (
                    "part",
                    "state_a",
                    "state_b",
                    "r_ohm",
                    "la1_nh",
                    "la2_nh",
                    "lb_nh",
                    "source_kind",
                    "arm_mm",
                    "horizontal_width_mm",
                    "vertical_arm_mm",
                    "dataset_spec",
                )
            )
            or g0["loads"] != g1["loads"]
            or g0["source_sha256"] != g1["source_sha256"]
        ):
            raise ValueError("Another load or dimension changed")

        def raw(r):
            return path_for(r["project"]).with_name("presolve.aedt").read_text("ascii", errors="replace")

        before, after = raw(r0), raw(r1)
        validate_translation(before, after, length)
        validate_load_lines(before, after, length - 8.)
        release = Path(r1["project"]).with_name("release.json").as_posix()
        locked = json.loads(path_for(release).read_bytes())["inputs"].values()
        if not {pins[details["proposal_record"]], bank[c, length]["sha256"]} <= set(locked):
            raise ValueError("Different preregistration or ADS input")
    hg = actual[125, length]["floor"] - actual[125, 8.0]["floor"]
    lg = actual[120, 8.0]["low_error"] - actual[120, length]["low_error"]
    obj["observed"].update(
        high_floor_change=hg, low_error_reduction=lg, nominal_joint_gain=hg > 0 and lg > 0
    )
    obj["proposal"] = None
    return obj


def resolved_change(standard, tightened):
    spread = abs(standard - tightened)
    resolved = standard * tightened > 0 and min(abs(standard), abs(tightened)) > spread
    return dict(
        standard=standard,
        tightened=tightened,
        mesh_spread=spread,
        resolved=resolved,
        direction=("improved" if tightened > 0 else "worsened") if resolved else "unresolved",
    )


def same_observations(left, right):
    """Allow last-place roundoff only in recalculated floating-point values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_observations(v, right[k]) for k, v in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(same_observations(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
    return left == right


def resolution(case):
    details = case["details"]
    pins = case["file_sha256"]
    if details["spacing_resolution"] not in pins:
        raise ValueError("Missing completed standard-mesh comparison")
    nominal = json.loads(path_for(details["spacing_resolution"]).read_bytes())
    if nominal["case_id"] != "dual35-bridge-spacing-direct":
        raise ValueError("Wrong nominal comparison")
    plan = json.loads(path_for(details["proposal_record"]).read_bytes())["proposal"]
    length = plan["length_mm"]
    rep = plan["repeat"]
    arms = {r["arm"]: r for r in details["native_runs"]}
    standard = {r["arm"] for r in nominal["observed"]["states"]}
    if set(arms) != standard | {r["key"] for r in rep["runs"]} | {rep["reused_low_control"]}:
        raise ValueError("Incomplete paired standard and tightened controls")
    basecase = dict(
        case,
        details=dict(details, native_runs=[r for r in details["native_runs"] if r["arm"] in standard]),
    )
    replay = feedback(basecase)
    if not same_observations(replay["observed"], nominal["observed"]):
        raise ValueError("Standard source no longer reproduces its original comparison")
    rows = []
    sweep = {}
    evidence = list(replay["evidence"])
    for record in nominal["observed"]["states"]:
        low = record["b_v"] == 0.5
        anchor = record["length_mm"] == 8
        key = (
            (rep["reused_low_control"] if low else "gpf_base_high")
            if anchor
            else ("gpf_low" if low else "gpf_high")
        )
        ref = arms[record["arm"]]
        run = arms[key]
        s0, g0, f0, m0, _ = _read(case, ref, 2)
        s1, g1, f1, m1, ev = _read(case, run, 2)
        if (
            not np.array_equal(f0, f1)
            or any(
                s0[k] != s1[k]
                for k in (
                    "part",
                    "state_a",
                    "state_b",
                    "arm_mm",
                    "horizontal_width_mm",
                    "vertical_arm_mm",
                    "dataset_spec",
                    "source_kind",
                    "r_ohm",
                    "la1_nh",
                    "la2_nh",
                    "lb_nh",
                )
            )
            or g0["loads"] != g1["loads"]
            or g0["source_sha256"] != g1["source_sha256"]
        ):
            raise ValueError("A physical control changed across mesh repeats")

        def raw(r):
            return path_for(r["project"]).with_name("presolve.aedt").read_text("ascii", errors="replace")

        a, b = raw(ref), raw(run)
        validate_load_lines(a, b, 0.)
        if (
            native_board(a) != native_board(b)
            or "MaxDeltaS=0.02" not in a
            or "MaxDeltaS=0.01" not in b
            or g1["max_delta_s"] != rep["max_delta_s"]
        ):
            raise ValueError("Geometry, ports or adaptive targets differ")
        if key != rep["reused_low_control"]:
            release = Path(run["project"]).with_name("release.json").as_posix()
            if (
                pins[details["proposal_record"]]
                not in json.loads(path_for(release).read_bytes())["inputs"].values()
            ):
                raise ValueError("Fine solve does not cite the original preregistration")
        metrics = native_metrics(f1, m1)
        rows.append(
            dict(
                arm=key,
                standard_arm=ref["arm"],
                b_v=s1["state_b"],
                length_mm=record["length_mm"],
                **metrics,
            )
        )
        sweep[s1["state_b"], record["length_mm"]] = metrics
        evidence.append(ev)
    high = sweep[6.0, length]["floor"] - sweep[6.0, 8.0]["floor"]
    low = sweep[0.5, 8.0]["low_error"] - sweep[0.5, length]["low_error"]
    objectives = dict(
        high=resolved_change(nominal["observed"]["high_floor_change"], high),
        low=resolved_change(nominal["observed"]["low_error_reduction"], low),
    )
    reverse = None
    if any(v["direction"] == "worsened" for v in objectives.values()):
        mirror = round(16.0 - length, 1)
        bank = json.loads(path_for(details["bridge_spacing_study"]).read_bytes())["rows"]
        rows_at_mirror = {r["code"]: r for r in bank if r["length_mm"] == mirror}
        if set(rows_at_mirror) == {120, 125}:
            variants = []
            for code, r in sorted(rows_at_mirror.items()):
                for mesh, target in (("std", 0.02), ("fine", 0.01)):
                    variants.append(
                        dict(
                            key=f"gap_rev_{mesh}_{code}",
                            parent=r["parent"],
                            cell=r["cell"],
                            dataset=r["dataset"],
                            sha256=r["sha256"],
                            max_delta_s=target,
                        )
                    )
            reverse = dict(
                test="opposite_spacing",
                length_mm=mirror,
                original_mm=8.0,
                first_mm=length,
                variants=variants,
                criterion=rep["criterion"],
            )
    return dict(
        case_id=case["id"],
        observed=dict(
            states=rows,
            objectives=objectives,
            joint_gain=all(r["direction"] == "improved" for r in objectives.values()),
        ),
        evidence=evidence,
        proposal=reverse,
        criterion=rep["criterion"],
    )


def opposite(case, controls):
    details = case["details"]
    receipt = details["spacing_opposite"]
    pins = case["file_sha256"]
    if receipt not in pins:
        raise ValueError("Missing signed direction-change proposal")
    previous = json.loads(path_for(receipt).read_bytes())
    verified = resolution(controls)
    plan = verified["proposal"]
    if (
        not plan
        or plan != previous["proposal"]
        or not same_observations(verified["observed"], previous["observed"])
    ):
        raise ValueError("The original measured direction no longer reproduces")
    runs = {r["arm"]: r for r in details["native_runs"]}
    if set(runs) != {v["key"] for v in plan["variants"]}:
        raise ValueError("Opposite-spacing controls must cover both mesh targets and biases")
    references = {r["arm"]: r for r in controls["details"]["native_runs"]}
    observed = []
    evidence = []
    changes = {}
    for v in plan["variants"]:
        run = runs[v["key"]]
        fine = v["max_delta_s"] == 0.01
        state, gate, f, s, ev = _read(case, run, 2)
        high = state["state_b"] == 6
        anchor = ("gpf_base_high" if high else "pb_anchor_fine") if fine else v["parent"]
        base = references[anchor]
        old, old_gate, f0, s0, e0 = _read(controls, base, 2)
        if (
            not np.array_equal(f, f0)
            or any(
                old[k] != state[k]
                for k in (
                    "dataset_spec",
                    "state_a",
                    "state_b",
                    "la1_nh",
                    "la2_nh",
                    "lb_nh",
                    "r_ohm",
                    "part",
                    "source_kind",
                    "arm_mm",
                    "horizontal_width_mm",
                    "vertical_arm_mm",
                )
            )
            or old_gate["loads"] != gate["loads"]
            or old_gate["source_sha256"] != gate["source_sha256"]
        ):
            raise ValueError("Opposite-spacing physical controls changed")
        if (
            state["stage_spacing_mm"] != plan["length_mm"]
            or gate["stage_spacing_readback_mm"] != plan["length_mm"]
        ):
            raise ValueError("Unexpected realized spacing")

        def raw(r):
            return path_for(r["project"]).with_name("presolve.aedt").read_text("ascii", errors="replace")

        a, b = raw(base), raw(run)
        validate_translation(a, b, plan["length_mm"])
        validate_load_lines(a, b, plan["length_mm"] - 8.)
        target = f"MaxDeltaS={v['max_delta_s']:g}"
        if target not in a or target not in b or state["ads_cell"] != v["cell"]:
            raise ValueError("Wrong mesh or ADS control")
        release = Path(run["project"]).with_name("release.json").as_posix()
        inputs = json.loads(path_for(release).read_bytes())["inputs"].values()
        if not {pins[receipt], v["sha256"]} <= set(inputs):
            raise ValueError("Opposite-spacing release lost its previous experiment or ADS evidence")
        candidate, control = native_metrics(f, s), native_metrics(f0, s0)
        gain = (
            candidate["floor"] - control["floor"]
            if high
            else control["low_error"] - candidate["low_error"]
        )
        changes[high, fine] = gain
        observed.append(
            dict(
                arm=run["arm"],
                reference=anchor,
                length_mm=plan["length_mm"],
                max_delta_s=v["max_delta_s"],
                b_v=state["state_b"],
                candidate=candidate,
                original=control,
                gain=gain,
            )
        )
        evidence.extend((ev, e0))
    objectives = {
        name: resolved_change(changes[h, False], changes[h, True])
        for h, name in ((True, "high"), (False, "low"))
    }
    return dict(
        case_id=case["id"],
        observed=dict(
            states=observed,
            objectives=objectives,
            joint_gain=all(v["direction"] == "improved" for v in objectives.values()),
        ),
        evidence=evidence,
        criterion=plan["criterion"],
        proposal=None,
    )
