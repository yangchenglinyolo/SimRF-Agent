"""Replay three directly loaded commands at each common phase code and suggest one bias correction."""

from datetime import datetime
from itertools import product
import json
from pathlib import Path

import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_coverage import trajectory, centered_interval
from .dual_hybrid_devices import _loaded, _read
from .dual_hybrid_interstage import validate_load_lines


def shared_phase_span(traces):
    """Intersect ordered continuous intervals on one common phase lift, allowing whole-turn offsets."""
    bounds = [(min(t[0], t[-1]), max(t[0], t[-1])) for t in traces]
    if not bounds or not np.isfinite(bounds).all():
        raise ValueError("Empty or nonfinite phase intervals")
    start, end = bounds[0]
    options = []
    for lo, hi in bounds[1:]:
        first = int(np.ceil((start - hi) / 360))
        last = int(np.floor((end - lo) / 360))
        if first > last:
            return 0.0
        options.append([(lo + 360 * k, hi + 360 * k) for k in range(first, last + 1)])
    return max(
        max(0.0, min([end] + [b for _, b in choice]) - max([start] + [a for a, _ in choice]))
        for choice in product(*options)
    )


def next_voltage(v, p, target, step=0.1):
    """Use native same-code brackets. Keep the next realizable voltage strictly inside a measured bracket."""
    v = np.asarray(v, dtype=float)
    p = np.asarray(p, dtype=float)
    if (
        len(v) != 3
        or p.shape != v.shape
        or not np.isfinite([*v, *p, target, step]).all()
        or step <= 0
        or np.any(np.diff(v) < 0)
    ):
        raise ValueError("Need three ordered bias voltages and finite measurements")
    if (
        v[1] in (v[0], v[2])
        or not p[0] < p[1] < p[2]
        or not p[0] < target < p[2]
        or np.isclose(p[1], target, atol=1e-12, rtol=0)
    ):
        return None
    l = 0 if p[1] > target else 1
    a, b = v[l : l + 2]
    lo, hi = p[l : l + 2]
    estimate = a + (target - lo) / (hi - lo) * (b - a)
    # A steep RF response can vary within a wide bracket. Limit the first trial to two DAC increments.
    candidates = [
        round(n * step, 10)
        for n in range(int(np.floor(a / step)), int(np.ceil(b / step)) + 1)
        if a + 1e-9 < n * step < b - 1e-9 and abs(n * step - v[1]) <= 2 * step + 1e-9
    ]
    if not candidates:
        return None
    choice = min(candidates, key=lambda x: (abs(x - estimate), abs(x - v[1])))
    if abs(choice - estimate) >= abs(v[1] - estimate) - 1e-10:
        return None
    return dict(
        new_b_v=choice,
        old_b_v=float(v[1]),
        bracket_v=[float(a), float(b)],
        secant_estimate_v=float(estimate),
    )


def _controls(card):
    return {r["arm"]: r for r in card["details"]["native_runs"]}


def feed_lengths(shape):
    """Read the copper length and independently check its endpoint against each port's integral line."""
    boxes, ports = shape
    lengths = []
    for stage, port in zip("AB", ports, strict=True):
        trace = boxes["InputFeed" + stage]
        end = trace["YPosition"] + trace["YSize"]
        if trace["YSize"] <= 0 or not np.allclose([port[1], port[4]], end, atol=1e-7, rtol=0):
            raise ValueError("External feed does not end on its own port plane")
        lengths.append(trace["YSize"])
    return lengths


def assess(case, low, high):
    info = case["details"]
    pins = case["file_sha256"]
    receipt = info["intermediate_row"]
    plan = json.loads(path_for(receipt).read_bytes())
    q = plan["proposal"]
    target = q["target_power"]
    if (
        receipt not in pins
        or plan["case_id"] != low["id"]
        or q["high_case"] != high["id"]
        or q["test"] != "intermediate_power_row"
    ):
        raise ValueError("Wrong three-level reference")
    bank = {k["code"]: k for k in q["states"]}
    runs = info["native_runs"]
    middle = {}
    for r in runs:
        s = json.loads(path_for(r["configuration"]).read_bytes())
        if s["code"] in middle:
            raise ValueError("Duplicate intermediate code")
        middle[s["code"]] = r
    codes = sorted(bank)
    if sorted(middle) != codes:
        raise ValueError("Missing intermediate reference code")
    lowruns = _controls(low)
    highruns = _controls(high)
    arrays = [[], [], []]
    refs = []
    commands = []
    corrections = []
    feed_audit = []
    for code in codes:
        ctrl = bank[code]
        mid = middle[code]
        entry = []
        physics = []
        locations = []
        run_evidence = {}
        for j, (card, r, voltage, label) in enumerate(
            (
                (low, lowruns[ctrl["low_arm"]], q["low_b_v"], "low"),
                (case, mid, q["bias_b_v"][code], "middle"),
                (high, highruns[ctrl["high_arm"]], q["high_b_v"], "high"),
            )
        ):
            s, g, f, raw, ev = _read(card, r, 2)
            loaded = _loaded(card, r)
            if (
                loaded["control"] != [q["bias_a_v"][code], voltage]
                or g["physical_la2_nh"] != q["phase_l2_nh"]
                or s["code"] != code
            ):
                raise ValueError("Bias or phase inductance changed")
            pre = Path(r["project"]).with_name("presolve.aedt").as_posix()
            text = path_for(pre).read_bytes().decode("latin1")
            shape = native_board(text)
            entry.append(raw[100, 1, 0])
            arrays[j].append(raw[:, 1, 0])
            refs.append(ev)
            lengths = feed_lengths(shape)
            feed_audit.append(
                dict(
                    arm=r["arm"],
                    recorded_mm=g["feed_mm"],
                    cad_mm=lengths,
                    agrees=bool(np.allclose(lengths, g["feed_mm"], atol=1e-7, rtol=0)),
                )
            )
            physics.append(loaded)
            locations.append((shape, text))
            run_evidence[label] = r["arm"]
        for j in (0, 2):
            if (
                any(
                    physics[j][k] != physics[1][k]
                    for k in ("geometry", "phase_side_sha256", "part", "fixed", "sources", "source_kind")
                )
                or locations[j][0] != locations[1][0]
            ):
                raise ValueError("Phase side or physical geometry changed")
            validate_load_lines(locations[j][1], locations[1][1], 0.0)
        release_name = mid["release"]
        release = json.loads(path_for(release_name).read_bytes())
        gate = json.loads(path_for(mid["readback"]).read_bytes())
        if (
            release_name not in pins
            or pins[receipt] not in release["inputs"].values()
            or release["decision"].get("selected_action") != "sample_intermediate_row"
            or not release["decision"].get("token")
            or datetime.fromisoformat(release["proposed_utc"]).timestamp() > gate["checked_at"]
        ):
            raise ValueError("Missing M3/M4 release before native readback")
        powers = abs(np.array(entry)) ** 2
        midv = q["bias_b_v"][code]
        row = dict(
            code=code,
            a_v=q["bias_a_v"][code],
            middle_b_v=midv,
            **run_evidence,
            center_power=powers.tolist(),
            center_error=float(powers[1] - target),
            center_mid_minus_high_deg=float(np.angle(entry[1] * entry[2].conjugate(), deg=True)),
            center_mid_minus_low_deg=float(np.angle(entry[1] * entry[0].conjugate(), deg=True)),
        )
        correction = next_voltage([q["low_b_v"], midv, q["high_b_v"]], powers, target)
        if correction:
            corrections.append(
                dict(code=code, center_error=row["center_error"], reference=mid["arm"], **correction)
            )
        commands.append(row)
    z = np.asarray(arrays)
    p = abs(z) ** 2
    series = []
    for i, mhz in enumerate(np.rint(f * 1000).astype(int)):
        phases = z[:, :, i]
        stats = [trajectory(codes, v, 128, direction=q["direction"]) for v in phases]
        valid = all(r["sampled_span_deg"] is not None and r["reversed_steps"] == 0 for r in stats)
        overlap = (
            shared_phase_span([np.rad2deg(np.unwrap(np.angle(v))) for v in phases]) if valid else None
        )
        errors = p[1, :, i] - target
        worst = int(np.argmax(abs(errors)))
        series.append(
            dict(
                mhz=int(mhz),
                middle_range=[float(p[1, :, i].min()), float(p[1, :, i].max())],
                ordered=int(np.sum((p[0, :, i] < p[1, :, i]) & (p[1, :, i] < p[2, :, i]))),
                worst_abs_error=float(abs(errors[worst])),
                worst_code=codes[worst],
                worst_signed_error=float(errors[worst]),
                common_phase_deg=overlap,
                mid_phase_span_deg=stats[1]["sampled_span_deg"],
                mid_reversed_steps=stats[1]["reversed_steps"],
            )
        )
    corrections.sort(key=lambda r: (-abs(r["center_error"]), r["code"]))
    worst = max(series, key=lambda r: r["worst_abs_error"])
    return dict(
        case_id=case["id"],
        rows=commands,
        evidence=refs,
        frequency=series,
        feed_audit=feed_audit,
        observed=dict(
            target_power=target,
            sampled=len(codes),
            total=len(q["bias_a_v"]),
            complete=len(codes) == len(q["bias_a_v"]),
            center=series[100],
            worst_band=worst,
            frequencies_all_ordered=sum(r["ordered"] == len(codes) for r in series),
            center_connected_all_ordered_ghz=centered_interval(
                f, [r["ordered"] == len(codes) for r in series], 100
            ),
            center_connected_common_ge380_ghz=centered_interval(
                f,
                [r["common_phase_deg"] is not None and r["common_phase_deg"] >= 380 for r in series],
                100,
            ),
        ),
        proposal=dict(
            test="correct_intermediate_bias",
            target_power=target,
            selected=corrections[:3],
            mesh_check=(
                dict(
                    code=corrections[0]["code"],
                    max_delta_s=0.01,
                    original_delta_s=0.02,
                    adaptive_ghz=3.5,
                    minimum_converged_passes=2,
                    criterion="Resolve a reduction only if both mesh targets give the same sign and its smaller magnitude exceeds their spread.",
                )
                if corrections
                else None
            ),
            selection="Select up to three largest center errors with a strict measured same-code power bracket; use one or two 0.1 V increments toward the secant estimate, frozen across the band.",
        ),
    )
