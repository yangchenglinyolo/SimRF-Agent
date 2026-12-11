"""Replay the frozen revised center-power commands against their original loaded-board solutions."""

import json
from datetime import datetime
from pathlib import Path
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _read, _loaded
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_interstage import validate_load_lines
from .dual_hybrid_three_levels import feed_lengths, shared_phase_span
from .dual_hybrid_coverage import trajectory, centered_interval
from .dual_hybrid_input_match import external_metrics


def window_summary(series, codes, signals, names, band_mhz, direction):
    grid = [row["mhz"] for row in series]
    if (len(band_mhz) != 2 or any(type(x) is not int or x not in grid for x in band_mhz)
            or not band_mhz[0] < 3500 < band_mhz[1]):
        raise ValueError("Endpoints must be solved frequencies on either side of 3500 MHz")
    first, last = map(grid.index, band_mhz)
    rows = series[first:last + 1]
    levels = {}
    for label, signal, arms in zip(("low", "middle", "high"), signals, names):
        band = abs(signal[:, first:last + 1]) ** 2
        center = abs(signal[:, grid.index(3500)]) ** 2
        limits = {}
        for key, index in (("minimum", band.argmin()), ("maximum", band.argmax())):
            code_index, freq_index = np.unravel_index(index, band.shape)
            limits[key] = dict(power=float(band[code_index, freq_index]), arm=arms[code_index],
                               code=codes[code_index], mhz=rows[freq_index]["mhz"])
        winding = trajectory(codes, signal[:, grid.index(3500)], 128, direction=direction)
        levels[label] = dict(center_range=[float(center.min()), float(center.max())],
                             center_trajectory=winding, arms=arms, **limits)
    common = [float(r["common_phase_deg"]) for r in rows if r["common_phase_deg"] is not None]
    ordered = [r["ordered"] == len(codes) for r in rows]
    return dict(band_mhz=list(band_mhz), codes=codes, levels=levels, frequency=rows,
                sampled_points=len(rows), all_ordered_points=sum(ordered),
                center_connected_ordered_mhz=centered_interval([r["mhz"] for r in rows], ordered, grid.index(3500)-first),
                resolved_common_points=len(common), common_ge370_points=sum(p >= 370 for p in common),
                common_ge380_points=sum(p >= 380 for p in common),
                resolved_common_range_deg=[min(common), max(common)] if common else None)


def phase_priority(window, series, signals, direction, target_deg, preferred_power):
    if not (0 < preferred_power[0] < preferred_power[1] <= 1 and 0 < target_deg <= 720):
        raise ValueError("Expected positive increasing power bounds and a positive phase target")
    codes = window["codes"]
    frequencies = [r["mhz"] for r in series]
    rows = []
    for point in window["frequency"]:
        idx = frequencies.index(point["mhz"])
        z = [signal[:, idx] for signal in signals[1:]]
        stats = [trajectory(codes, v, 128, direction) for v in z]
        spans = [r["sampled_span_deg"] for r in stats]
        valid = all(s is not None and r["reversed_steps"] == 0 for s, r in zip(spans,stats))
        common = float(shared_phase_span([np.rad2deg(np.unwrap(np.angle(v))) for v in z])) if valid else None
        power = [abs(v)**2 for v in z]
        rows.append(dict(mhz=point["mhz"], span_deg=spans, reversed_steps=[r["reversed_steps"] for r in stats],
                         common_deg=common, middle_range=[float(power[0].min()),float(power[0].max())],
                         high_range=[float(power[1].min()),float(power[1].max())],
                         same_code_ordered=int(np.count_nonzero(power[0]<power[1]))))
    eligible = [r for r in rows if r["common_deg"] is not None and r["common_deg"] >= target_deg]
    observable = [r for r in rows if r["common_deg"] is not None]
    result = dict(levels=["middle","high"], target_deg=target_deg, preferred_power=preferred_power,
                center=next(r for r in rows if r["mhz"]==3500), frequency=rows,
                resolved_points=len(observable), phase_passing_points=len(eligible),
                largest_common=max(observable,key=lambda r:r["common_deg"]) if observable else None,
                all_codes_verified=len(codes)==128,
                band_phase_verified=len(codes)==128 and len(eligible)==len(rows))
    if eligible:
        result["phase_passing_power"] = dict(
            middle_ceiling=max(r["middle_range"][1] for r in eligible),
            high_floor=min(r["high_range"][0] for r in eligible),
            points_bracketing_preference=sum(r["middle_range"][1]<=preferred_power[0] and
                                             r["high_range"][0]>=preferred_power[1] for r in eligible),
            qualifying_mhz=[r["mhz"] for r in eligible],
        )
    return result


def assess(case, previous, low, high, band_mhz=None, phase_goal_deg=None, preferred_power=None):
    cfg = case["details"]
    pins = case["file_sha256"]
    receipt = cfg["corrected_middle_row"]
    first = previous["details"]["intermediate_row"]
    if receipt not in pins or first not in previous["file_sha256"]:
        raise ValueError("Unpinned original row")
    result = json.loads(path_for(receipt).read_bytes())
    book = json.loads(path_for(first).read_bytes())["proposal"]
    q = result["proposal"]
    target = q["target_power"]
    if (
        result["case_id"] != previous["id"]
        or q["test"] != "correct_intermediate_bias"
        or target != book["target_power"]
    ):
        raise ValueError("Invalid parent feedback")
    form = cfg["corrected_codebook"]
    if form not in pins:
        raise ValueError("Unpinned revised voltage table")
    revised = json.loads(path_for(form).read_bytes())
    expected = list(book["bias_b_v"])
    updates = {r["code"]: r for r in q["selected"]}
    for c, r in updates.items():
        expected[c] = r["new_b_v"]
    if (
        revised["bias_b_v"] != expected
        or revised["bias_a_v"] != book["bias_a_v"]
        or revised["proposal_sha256"] != pins[receipt]
    ):
        raise ValueError("Revision altered an unselected voltage")

    def by_arm(card):
        return {r["arm"]: r for r in card["details"]["native_runs"]}

    originals = by_arm(previous)
    lo = by_arm(low)
    hi = by_arm(high)
    changes = {}
    for r in cfg["native_runs"]:
        state = json.loads(path_for(r["configuration"]).read_bytes())
        if state["code"] in changes:
            raise ValueError("Duplicate command")
        changes[state["code"]] = r
    if set(changes) != set(updates):
        raise ValueError("Missing or additional correction run")
    old_rows = result["rows"]
    codes = [r["code"] for r in old_rows]
    if codes != sorted(set(codes)) or set(originals) != {r["middle"] for r in old_rows}:
        raise ValueError("Incomplete original row")
    old_z = []
    new_z = []
    high_z = []
    low_z = []
    evidence = []
    corrected = []
    for row in old_rows:
        c = row["code"]
        parent = originals[row["middle"]]
        _, _, f, raw, original_evidence = _read(previous, parent, 2)
        old = raw[:, 1, 0]
        new = old
        lowresp = _read(low, lo[row["low"]], 2)
        highresp = _read(high, hi[row["high"]], 2)
        low_z.append(lowresp[3][:, 1, 0])
        high_z.append(highresp[3][:, 1, 0])
        evidence.extend([original_evidence, lowresp[-1], highresp[-1]])
        if c in changes:
            run = changes[c]
            state, g, f2, mat, ev = _read(case, run, 2)
            evidence.append(ev)
            new = mat[:, 1, 0]
            r = updates[c]
            if (
                not np.array_equal(f, f2)
                or state["parent"] != parent["arm"]
                or state["state_a"] != row["a_v"]
                or state["state_b"] != r["new_b_v"]
                or r["old_b_v"] != row["middle_b_v"]
            ):
                raise ValueError("Different frozen command")
            before, after = _loaded(previous, parent), _loaded(case, run)
            if any(
                before[k] != after[k]
                for k in ("part", "fixed", "sources", "phase_side_sha256", "geometry", "source_kind")
            ):
                raise ValueError("Different component or phase control")
            structs = [
                path_for(run0["presolve"]).read_bytes().decode("latin1") for run0 in (parent, run)
            ]
            shape = native_board(structs[1])
            sizes = feed_lengths(shape)
            if (
                native_board(structs[0]) != shape
                or sizes != g["external_feeds_mm"]
                or not np.allclose(sizes, g["feed_mm"], atol=1e-7, rtol=0)
            ):
                raise ValueError("Geometry or feed measurement differs")
            validate_load_lines(*structs, 0.0)
            rel = json.loads(path_for(run["release"]).read_bytes())
            if (
                pins[receipt] not in rel["inputs"].values()
                or rel["decision"].get("selected_action") != "correct_target_power"
                or not rel["decision"].get("token")
                or datetime.fromisoformat(rel["proposed_utc"]).timestamp() > g["checked_at"]
            ):
                raise ValueError("Missing M4 released decision")
            po, pn = abs(old) ** 2, abs(new) ** 2
            delta = pn - po
            olderr = abs(po - target)
            newerr = abs(pn - target)
            j = int(newerr.argmax())
            corrected.append(
                dict(
                    code=c,
                    old_arm=parent["arm"],
                    arm=run["arm"],
                    a_v=row["a_v"],
                    old_b_v=r["old_b_v"],
                    new_b_v=r["new_b_v"],
                    center_old=float(po[100]),
                    center_new=float(pn[100]),
                    center_error_reduction=float(olderr[100] - newerr[100]),
                    center_phase_shift_deg=float(np.angle(new[100] * old[100].conjugate(), deg=True)),
                    band_error_reduction=float(olderr.max() - newerr.max()),
                    new_worst_mhz=round(float(f[j]) * 1000),
                    closer_frequencies=int((newerr < olderr).sum()),
                    feed_mm=sizes,
                )
            )
        old_z.append(old)
        new_z.append(new)
    low_z, old_z, new_z, high_z = map(np.asarray, (low_z, old_z, new_z, high_z))
    series = []
    for j, ghz in enumerate(f):
        orig = abs(old_z[:, j]) ** 2
        new = abs(new_z[:, j]) ** 2
        levels = [low_z[:, j], new_z[:, j], high_z[:, j]]
        rowstats = [trajectory(codes, v, len(expected), direction=book["direction"]) for v in levels]
        observable = all(
            v["sampled_span_deg"] is not None and v["reversed_steps"] == 0 for v in rowstats
        )
        span = (
            shared_phase_span([np.rad2deg(np.unwrap(np.angle(v))) for v in levels])
            if observable
            else None
        )
        i = int(np.argmax(abs(new - target)))
        old_err = float(abs(orig - target).max())
        if abs(old_err - result["frequency"][j]["worst_abs_error"]) > 1e-12:
            raise ValueError("Original direct sweep disagrees with feedback")
        ordered = (abs(levels[0]) ** 2 < new) & (new < abs(levels[2]) ** 2)
        series.append(
            dict(
                mhz=round(float(ghz) * 1000),
                range=[float(new.min()), float(new.max())],
                worst_abs_error=float(abs(new[i] - target)),
                worst_code=codes[i],
                original_worst_abs_error=old_err,
                ordered=int(ordered.sum()),
                common_phase_deg=span,
                mid_span_deg=rowstats[1]["sampled_span_deg"],
                mid_reverse=rowstats[1]["reversed_steps"],
            )
        )
    worst_index = max(range(len(series)), key=lambda j: series[j]["worst_abs_error"])
    worst = series[worst_index]
    culprit = worst["worst_code"]
    row = old_rows[codes.index(culprit)]
    middle_case, middle_run = (
        (case, changes[culprit]) if culprit in changes else (previous, originals[row["middle"]])
    )
    port_budget = []
    for level, card, run in (
        ("low", low, lo[row["low"]]),
        ("middle", middle_case, middle_run),
        ("high", high, hi[row["high"]]),
    ):
        state, _, f, matrix, _ = _read(card, run, 2)
        (point,) = external_metrics(f, matrix, [worst_index])["references"]
        port_budget.append(
            dict(
                level=level,
                arm=run["arm"],
                b_v=state["state_b"],
                **point,
                residual=1 - point["output"] - point["reflected"],
            )
        )
    p_low, p_mid, p_high = (abs(x[:, worst_index]) ** 2 for x in (low_z, new_z, high_z))
    ordering = dict(
        low_at_or_above_middle=int((p_low >= p_mid).sum()),
        middle_at_or_above_high=int((p_mid >= p_high).sum()),
    )
    extra = {}
    if band_mhz is not None:
        arms = [[r["low"] for r in old_rows],
                [changes[r["code"]]["arm"] if r["code"] in changes else r["middle"] for r in old_rows],
                [r["high"] for r in old_rows]]
        extra["window"] = window_summary(series, codes, [low_z, new_z, high_z], arms, band_mhz, book["direction"])
        if phase_goal_deg is not None:
            extra["phase_priority"] = phase_priority(extra["window"], series, [low_z, new_z, high_z],
                                                    book["direction"], phase_goal_deg, preferred_power)
    return dict(
        **extra,
        case_id=case["id"],
        rows=corrected,
        evidence=evidence,
        frequency=series,
        observed=dict(
            target_power=target,
            sampled=len(codes),
            total=len(expected),
            center=series[100],
            band_worst=worst,
            limiting_state=dict(code=culprit, mhz=worst["mhz"], ordering=ordering, ports=port_budget),
            original_band_worst=max(r["original_worst_abs_error"] for r in series),
            all_ordered_points=sum(r["ordered"] == len(codes) for r in series),
            center_connected_all_ordered_ghz=centered_interval(
                f, [r["ordered"] == len(codes) for r in series], 100
            ),
            center_connected_common_ge380_ghz=centered_interval(
                f,
                [r["common_phase_deg"] is not None and r["common_phase_deg"] >= 380 for r in series],
                100,
            ),
        ),
    )
