"""Choose one physical A2 inductance against the original measured phase trajectory."""

import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import NOTICE
from .dual_hybrid_devices import _loaded, _read
from .dual_hybrid_phase_arc import interval_probes, select_codes
from .mxd_loads import fixture_response
from .dual_hybrid_coverage import centered_interval, trajectory


def common_span(high, low):
    """Maximum overlap of two ordered, unwrapped phase intervals modulo an integer turn."""
    ranges = sorted((float(high[0]), float(high[-1]))), sorted((float(low[0]), float(low[-1])))
    (h0, h1), (l0, l1) = ranges
    nearest = round(((h0 + h1) - (l0 + l1)) / 720)
    return max(
        max(0.0, min(h1, l1 + 360 * k) - max(h0, l0 + 360 * k)) for k in range(nearest - 1, nearest + 2)
    )


def match_measured_phase(codes, high, low, freq):
    """Choose each low command at the center and replay that exact pair across frequency."""
    center = int(np.argmin(abs(freq - 3.5)))
    if np.any(abs(high[:, center]) < 1e-10) or np.any(abs(low[:, center]) < 1e-10):
        raise ValueError("Measured command matching requires defined center phase")
    matched = []
    for i, h in enumerate(high):
        differences = abs(np.angle(low[:, center] * h[center].conj(), deg=True))
        j = min(
            range(len(codes)),
            key=lambda j: (differences[j], abs(abs(low[j, center]) ** 2 - 0.1), codes[j]),
        )
        band = np.angle(low[j] * h.conj(), deg=True)
        worst = int(np.argmax(abs(band)))
        matched.append(
            dict(
                high_code=codes[i],
                low_code=codes[j],
                center_phase_error_deg=float(band[center]),
                center_high_power=float(abs(h[center]) ** 2),
                center_low_power=float(abs(low[j, center]) ** 2),
                worst_abs_phase_error_deg=float(abs(band[worst])),
                worst_ghz=float(freq[worst]),
            )
        )
    return dict(
        pairs=matched,
        unique_low_commands=len({r["low_code"] for r in matched}),
        center_max_abs_phase_error_deg=max(abs(r["center_phase_error_deg"]) for r in matched),
        best_pair=min(
            matched, key=lambda r: (abs(r["center_phase_error_deg"]), abs(r["center_low_power"] - 0.1))
        ),
    )


def paired_coverage(low_card, high_card):
    from .dual_hybrid_phase_arc import coverage

    outputs = [coverage(c) for c in (high_card, low_card)]
    receipts = [c["details"]["device_codebook"]["proposal"] for c in (high_card, low_card)]
    high, low = [json.loads(path_for(p).read_bytes())["proposal"] for p in receipts]
    if (
        low["high_receipt_sha256"] != high_card["file_sha256"][receipts[0]]
        or high["direct_codes"] != low["direct_codes"]
        or high["bias_v"] != low["bias_v"]
        or high["new_nh"] != low["new_nh"]
        or high["fixed_b_v"] == low["fixed_b_v"]
    ):
        raise ValueError("Independent power rows do not share one locked phase command table")
    command_rows = [out["rows"][0]["commands"] for out in outputs]
    codes = [r["code"] for r in command_rows[0]]
    if codes != [r["code"] for r in command_rows[1]]:
        raise ValueError("Paired native studies contain different measured phase commands")
    arrays = []
    per_code = []
    for i, (c, result) in enumerate(zip((high_card, low_card), outputs)):
        runs = {r["arm"]: r for r in c["details"]["native_runs"]}
        row = result["rows"][0]["commands"]
        traces = []
        states = []
        for code, cmd in zip(codes, row, strict=True):
            native = runs[cmd["arm"]]
            loaded = _loaded(c, native)
            if cmd["code"] != code:
                raise ValueError("Different command order")
            _, _, freq, raw, _ = _read(c, native, 2)
            traces.append(raw[:, 1, 0])
            states.append(loaded)
        arrays.append(np.asarray(traces))
        per_code.append(states)
    for a, b in zip(*per_code, strict=True):
        if a["control"][0] != b["control"][0] or any(
            a[k] != b[k]
            for k in ("geometry", "part", "source_kind", "sources", "phase_side_sha256", "fixed")
        ):
            raise ValueError("The phase path or fixed components differ between the two power rows")
    hi, lo = arrays
    ph = abs(hi) ** 2
    pl = abs(lo) ** 2
    offset = np.angle(lo * hi.conj(), deg=True)
    overlap = []
    summary = []
    for j, f in enumerate(freq):
        zh, zl = hi[:, j], lo[:, j]
        checks = [
            trajectory(codes, z, 128, direction=q["expected_direction"])
            for z, q in ((zh, high), (zl, low))
        ]
        measurable = all(v["sampled_span_deg"] is not None and v["reversed_steps"] == 0 for v in checks)
        span = (
            common_span(*[np.rad2deg(np.unwrap(np.angle(z))) for z in (zh, zl)]) if measurable else None
        )
        overlap.append(span)
        if j in (0, 100, len(freq) - 1):
            summary.append(
                dict(
                    ghz=float(f),
                    high_power=[float(ph[:, j].min()), float(ph[:, j].max())],
                    low_power=[float(pl[:, j].min()), float(pl[:, j].max())],
                    max_low_error=float(abs(pl[:, j] - 0.1).max()),
                    max_same_code_phase_change_deg=float(abs(offset[:, j]).max()),
                    sampled_common_phase_deg=span,
                )
            )
    high_steps = np.angle(hi[1:, 100] * hi[:-1, 100].conj(), deg=True)
    low_steps = np.angle(lo[1:, 100] * lo[:-1, 100].conj(), deg=True)
    steps = np.maximum(abs(high_steps), abs(low_steps))
    coarse = [
        dict(first=a, last=b, largest_phase_step_deg=float(step), midpoint=(a + b) // 2)
        for a, b, step in zip(codes[:-1], codes[1:], steps)
        if b - a > 1 and step > 90.0
    ]
    reference = outputs[1]
    reverse = [
        dict(first=a, last=b, high_step_deg=float(h), low_step_deg=float(l), midpoint=(a + b) // 2)
        for a, b, h, l in zip(codes[:-1], codes[1:], high_steps, low_steps)
        if b - a > 1 and min(h * high["expected_direction"], l * low["expected_direction"]) < -5.0
    ]
    confirmed = []
    refinement_receipts=low_card["details"]["device_codebook"].get("refinements",[])
    if refinement_receipts:
        previous=json.loads(path_for(refinement_receipts[-1]).read_bytes())["paired"]
        for r in previous["center_intervals_with_reverse_step"]:
            a,b=r["first"],r["last"];m=(a+b)//2
            i,j,k=(codes.index(code) for code in (a,m,b))
            for which,delta,direction in (("high",high_steps,high["expected_direction"]),("low",low_steps,low["expected_direction"])):
                if (i+1==j and j+1==k and r[which+"_step_deg"]*direction < -5
                        and all(-90 < v*direction < -1 for v in delta[i:k])):
                    confirmed.append(dict(row=which,first=a,middle=m,last=b,
                                          observed_steps_deg=[float(v) for v in delta[i:k]]))
    for r in reverse:
        r["confirmed_rows"]=[v["row"] for v in confirmed if
            (r["first"],r["last"]) in ((v["first"],v["middle"]),(v["middle"],v["last"]))]
    unresolved=[r for r in reverse if any(r[k+"_step_deg"]*q["expected_direction"] < -5 and
                k not in r["confirmed_rows"] for k,q in (("high",high),("low",low)))]
    refines = sorted({code for r in coarse+unresolved for code in
                      interval_probes(r["first"],r["last"],r.get("largest_phase_step_deg",0))})
    if refines:
        reference["proposal"] = dict(
            status="candidate",
            test="resolve_center_command_intervals",
            direct_codes=refines,
            parent_codes=codes,
            la2_nh=high["new_nh"],
            bias_v=high["bias_v"],
            high_b_v=high["fixed_b_v"],
            low_b_v=low["fixed_b_v"],
            center_ghz=3.5,
            selection="At the center, bisect intervals with a measured principal step over 90 degrees or a reverse step over five degrees in either row. At 150 degrees or more, add the two quarter points when at least six code increments are available. Solve both biases at every added code.",
        )
    reference["paired"] = dict(
        reference_frequencies=summary,
        center_intervals_exceeding_quarter_turn=coarse,
        center_intervals_with_reverse_step=reverse,
        center_confirmed_reverse_intervals=confirmed,
        center_intervals_requiring_direction_check=unresolved,
        center_selected_mapping=match_measured_phase(codes, hi, lo, freq),
        center_connected_common_ge370_ghz=centered_interval(
            freq, [v is not None and v >= 370 for v in overlap], 100
        ),
        center_connected_common_ge380_ghz=centered_interval(
            freq, [v is not None and v >= 380 for v in overlap], 100
        ),
        center_commands=[
            dict(
                code=k,
                bias_v=high["bias_v"][k],
                high_arm=per_code[0][i]["arm"],
                low_arm=per_code[1][i]["arm"],
                high_power=float(ph[i, 100]),
                low_power=float(pl[i, 100]),
                low_minus_high_phase_deg=float(offset[i, 100]),
            )
            for i, k in enumerate(codes)
        ],
        sampled=len(codes),
        total=128,
        complete=len(codes) == 128,
    )
    reference["evidence"] += outputs[0]["evidence"]
    return reference


def pair_low(card):
    details = card["details"]
    pins = card["file_sha256"]
    form = json.loads(path_for(details["phase_inductance_pair"]).read_bytes())
    inputs = ("archive_ds", "archive_bank", "high_proposal")
    hashes = ("ds_sha256", "bank_sha256", "high_proposal_sha256")
    if any(pins.get(form[k]) != form[h] for k, h in zip(inputs, hashes)):
        raise ValueError("Low-state screen or high-state command declaration changed")
    high = json.loads(path_for(form["high_proposal"]).read_bytes())["proposal"]
    runs = {r["arm"]: r for r in details["native_runs"]}
    (fixture,) = [r for r in runs.values() if r["export"].endswith(".s10p")]
    _, _, f, s, ev = _read(card, fixture, 10)
    row = _loaded(card, runs[form["parent"]])
    if (
        high["new_nh"] != form["new_nh"]
        or high["fixed_b_v"] == form["fixed_b_v"]
        or row["control"] != [high["bias_v"][high["anchor_code"]], form["fixed_b_v"]]
        or row["fixed"] != [50.0, 2.2, high["old_nh"], 1.2]
    ):
        raise ValueError("Mismatched phase or absorber control")
    with np.load(path_for(form["archive_bank"]), allow_pickle=False) as bank:
        if bank["bias"].tolist() != high["bias_v"] or not np.allclose(
            f, bank["frequency_ghz"], rtol=0, atol=1e-9
        ):
            raise ValueError("Low-state grid differs from the original high control table")
        z = fixture_response(
            s[100], f[100], bank["ga"][:, 100], bank["gb"][100], phase_l2_nh=high["new_nh"]
        )[:, 1, 0]
    signed = np.diff(np.unwrap(np.angle(z))).sum()
    return dict(
        case_id=card["id"],
        observed=dict(reference_power=row["power"], bias=row["control"]),
        evidence=[ev, row["evidence"]],
        proposal=dict(
            status="candidate",
            notice=NOTICE,
            parameter="la2_nh",
            old_nh=high["old_nh"],
            new_nh=high["new_nh"],
            anchor=form["parent"],
            anchor_code=high["anchor_code"],
            cell=form["cell"],
            center_ghz=high["center_ghz"],
            expected_direction=int(np.sign(signed)),
            bias_v=high["bias_v"],
            fixed_b_v=form["fixed_b_v"],
            direct_codes=high["direct_codes"],
            high_receipt_sha256=pins[form["high_proposal"]],
            selection="Use exactly the original high-state codes and A voltages. Change only the common B reverse bias to the previously solved low control.",
        ),
    )


def propose(card):
    form = card["details"]["phase_inductance_grid"]
    files = card["file_sha256"]
    index = json.loads(path_for(form).read_bytes())
    if files.get(index["bank"]) != index["bank_sha256"] or any(
        files.get(r["archive"]) != r["sha256"] for r in index["rows"]
    ):
        raise ValueError("ADS scan or frozen diode bank differs from the release")
    runs = card["details"]["native_runs"]
    (fixture,) = [r for r in runs if r["export"].endswith(".s10p")]
    fixture_state, _, f, s, ev = _read(card, fixture, 10)
    center = int(np.argmin(abs(f - 3.5)))
    evidence = [ev]
    measurements = {}
    with np.load(path_for(index["bank"]), allow_pickle=False) as bank:
        bias = bank["bias_v"]
        ga = bank["gamma_a"][:, center]
        gb = bank["gamma_b"][center]
        if not np.allclose(bank["frequency_ghz"], f, atol=1e-9, rtol=0):
            raise ValueError("Device data and native fixture have different frequency grids")
        if bias.tolist() != index["bias_v"] or len(bias) != 128 or not np.all(np.diff(bias) > 0):
            raise ValueError("Voltage table mismatch")

    def model(n):
        return fixture_response(s[center], f[center], ga, gb, phase_l2_nh=n)[:, 1, 0]

    old = model(4.7)
    anchor = None
    for run in runs:
        if run == fixture:
            continue
        row = _loaded(card, run)
        a, b = row["control"]
        if (
            b != index["fixed_b_v"]
            or row["fixed"] != [50.0, 2.2, 4.7, 1.2]
            or any(fixture_state[k] != v for k, v in row["geometry"].items())
        ):
            raise ValueError("Original inductors or absorber bias differ")
        code = int(np.flatnonzero(bias == a).item())
        _, _, _, direct, reference = _read(card, run, 2)
        if code in measurements:
            raise ValueError("Duplicate phase-bias reference")
        measurements[code] = direct[center, 1, 0]
        evidence.append(reference)
        if a == 12.0:
            anchor = code, run["arm"]
    codes = sorted(measurements)
    if not anchor or codes[0] != 0 or codes[-1] != 127:
        raise ValueError("Missing endpoint or original high-bias anchor")
    ratio = np.asarray([measurements[i] / old[i] for i in codes])
    grid = np.arange(128)
    correction = np.interp(grid, codes, abs(ratio)) * np.exp(
        1j * np.interp(grid, codes, np.unwrap(np.angle(ratio)))
    )
    candidates = []
    for r in index["rows"]:
        if r["nh"] == 4.7:
            continue
        z = model(r["nh"]) * correction
        degrees = np.rad2deg(np.unwrap(np.angle(z)))
        signed = float(degrees[-1] - degrees[0])
        steps = np.diff(degrees) * np.sign(signed)
        if abs(z).min() <= 1e-9 or max(abs(steps)) >= 55:
            continue
        candidates.append(
            dict(
                la2_nh=r["nh"],
                cell=r["cell"],
                span=abs(signed),
                direction=int(np.sign(signed)),
                power_floor=float((abs(z) ** 2).min()),
                reversed_steps=int(np.count_nonzero(steps < -0.05)),
            )
        )
    if not candidates:
        raise ValueError("No phase path with resolvable adjacent voltage steps")

    def rank(r):
        span = r["span"]
        tier = 0 if 380 <= span <= 400 else 1 if 370 <= span <= 400 else 2
        return (
            r["reversed_steps"] > 0,
            tier,
            -r["power_floor"] if tier < 2 else abs(span - 380),
            abs(span - 380),
        )

    selected = min(candidates, key=rank)
    n = selected["la2_nh"]
    signal = model(n) * correction
    direct_codes = select_codes(signal, anchor[0])
    return dict(
        case_id=card["id"],
        evidence=evidence,
        observed=dict(
            reference_codes=codes,
            reference_power_range=[
                float(min(abs(v) ** 2 for v in measurements.values())),
                float(max(abs(v) ** 2 for v in measurements.values())),
            ],
        ),
        proposal=dict(
            status="candidate",
            notice=NOTICE,
            anchor=anchor[1],
            anchor_code=anchor[0],
            center_ghz=3.5,
            parameter="la2_nh",
            old_nh=4.7,
            new_nh=n,
            cell=selected["cell"],
            bias_v=bias.tolist(),
            fixed_b_v=index["fixed_b_v"],
            expected_direction=selected["direction"],
            direct_codes=direct_codes,
            ranking=candidates,
            selection="Prefer a monotone 380–400 degree sweep, then 370–400 degrees. Within the achieved tier prefer the higher minimum center output. Directly test endpoints, high-bias anchor, minimum predicted power and intervals below 55 degrees.",
        ),
    )
