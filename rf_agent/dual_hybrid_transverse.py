"""Select and verify a B-bridge transverse arm width on matched loaded-board comparisons."""

import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _read
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_interstage import native_metrics, resolved_change, validate_load_lines


def verify_width(before, after, width):
    base, p0 = native_board(before)
    trial, p1 = native_board(after)
    if set(base) != set(trial) or not {"BB", "BT"} <= set(base):
        raise ValueError("B transverse trace names differ")
    np.testing.assert_allclose(p1, p0, atol=1e-7, rtol=0)
    for name, params in base.items():
        expected = params.copy()
        if name in ("BB", "BT"):
            if abs(params["YSize"] - 3) > 1e-7:
                raise ValueError("Expected 3 mm baseline")
            expected["YPosition"] -= (width - 3) / 2
            expected["YSize"] = width
        if set(trial[name]) != set(expected) or any(
            abs(trial[name][k] - v) > 1e-7 for k, v in expected.items()
        ):
            raise ValueError("Changed physical parameter on " + name)
    validate_load_lines(before, after, 0)


def screen(case):
    details = case["details"]
    pins = case["file_sha256"]
    form, fields = details["b_transverse_screen"], details["intact_fields"]
    if not {form, fields} <= set(pins):
        raise ValueError("Unregistered ADS or intact-field diagnosis")
    record = json.loads(path_for(form).read_bytes())
    observations = json.loads(path_for(fields).read_bytes())
    if {(r["spacing_mm"], r["mhz"]) for r in observations["records"]} != {
        (s, f) for s in (7.9, 8, 8.1) for f in (3268, 3900)
    }:
        raise ValueError("Missing intact-board field control")
    bank = {(r["code"], r["width_mm"]): r for r in record["rows"]}
    if len(record["rows"]) != 6 or set(bank) != {(c, w) for c in (120, 125) for w in (2.9, 3, 3.1)}:
        raise ValueError("Incomplete paired width screen")
    if any(pins.get(r["dataset"]) != r["sha256"] or r["netlist"] not in pins for r in bank.values()):
        raise ValueError("ADS source not bound to plan")
    ref = {}
    native = {}
    evidence = []
    for run in details["native_runs"]:
        cfg, gate, f, s, ev = _read(case, run, 2)
        code = 125 if cfg["state_b"] == 6 else 120
        if (
            cfg["state_a"] != 12
            or cfg["state_b"] != {120: 0.5, 125: 6}[code]
            or gate["horizontal_width_mm"] != 3
            or gate["interconnect_mm"] != 8
        ):
            raise ValueError("Incorrect loaded reference")
        if code in ref:
            raise ValueError("Duplicate reference state")
        ref[code] = abs(s[:, 1, 0]) ** 2
        native[code] = run["arm"]
        evidence.append(ev)
    scores = []
    for width in (2.9, 3.1):
        pred = {}
        for code in (120, 125):
            row = bank[code, width]
            if row["parent"] != native[code]:
                raise ValueError("ADS and HFSS baseline mismatch")
            delta = np.array(row["power"]) - np.array(bank[code, 3]["power"])
            if delta.shape != (201,) or not np.isfinite(delta).all():
                raise ValueError("Missing ADS samples")
            pred[code] = ref[code] + delta
        scores.append(
            dict(
                width_mm=width,
                high_floor_gain=float(pred[125].min() - ref[125].min()),
                low_error_gain=float(max(abs(ref[120] - 0.1)) - max(abs(pred[120] - 0.1))),
            )
        )
    chosen = max(
        scores,
        key=lambda r: (
            min(r["high_floor_gain"], r["low_error_gain"]),
            r["high_floor_gain"] + r["low_error_gain"],
        ),
    )["width_mm"]
    trials = []
    for code in (120, 125):
        for mesh in (0.02, 0.01):
            parent = (
                native[code] if mesh == 0.02 else ("gpf_base_high" if code == 125 else "pb_anchor_fine")
            )
            trials.append(
                dict(
                    arm=f"bhor_{int(round(mesh*100))}_{code}",
                    parent=parent,
                    code=code,
                    max_delta_s=mesh,
                    **{k: bank[code, chosen][k] for k in ("dataset", "sha256", "cell")},
                )
            )
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            high_floor=float(ref[125].min()),
            low_max_error=float(max(abs(ref[120] - 0.1))),
            source_arms=native,
            field_frequency_mhz=[3268, 3900],
        ),
        screen=dict(notice="电路级预测，未经 HFSS 验证", ranking=scores),
        proposal=dict(
            test="b_transverse_width",
            width_mm=chosen,
            spacing_mm=8.0,
            variants=trials,
            criterion="Require improved high-state band floor and reduced low-state worst absolute error from 0.1 on both adaptive targets, with each change larger than its between-mesh spread.",
        ),
    )


def assess(case):
    details = case["details"]
    pins = case["file_sha256"]
    receipt = details["b_transverse_result"]
    if receipt not in pins:
        raise ValueError("Missing original M3 proposal")
    proposal = json.loads(path_for(receipt).read_bytes())["proposal"]
    runs = {r["arm"]: r for r in details["native_runs"]}
    if set(runs) != {v[k] for v in proposal["variants"] for k in ("arm", "parent")}:
        raise ValueError("Missing paired full-board controls")
    rows = []
    evidence = []
    for v in proposal["variants"]:
        pair = []
        for key in ("parent", "arm"):
            run = runs[v[key]]
            cfg, g, f, s, ev = _read(case, run, 2)
            if (
                cfg["state_a"] != 12
                or cfg["state_b"] != {120: 0.5, 125: 6.0}[v["code"]]
                or cfg.get("max_delta_s", 0.02) != v["max_delta_s"]
            ):
                raise ValueError("Bias or mesh target changed")
            if run["presolve"] not in pins:
                raise ValueError("Missing saved geometry")
            pair.append(
                (cfg, g, native_metrics(f, s), path_for(run["presolve"]).read_bytes().decode("latin1"))
            )
            evidence.append(ev)
        base, candidate = pair
        if (
            candidate[1]["b_transverse_width_mm"] != proposal["width_mm"]
            or candidate[1]["stage_spacing_readback_mm"] != 8
        ):
            raise ValueError("Native width or spacing not verified")
        verify_width(base[3], candidate[3], proposal["width_mm"])
        for k in (
            "part",
            "r_ohm",
            "la1_nh",
            "la2_nh",
            "lb_nh",
            "horizontal_width_mm",
            "vertical_arm_mm",
            "arm_mm",
        ):
            if base[0][k] != candidate[0][k]:
                raise ValueError("Different reference " + k)
        a, b = base[2], candidate[2]
        gain = b["floor"] - a["floor"] if v["code"] == 125 else a["low_error"] - b["low_error"]
        rows.append(
            dict(
                arm=v["arm"],
                parent=v["parent"],
                code=v["code"],
                delta_s=v["max_delta_s"],
                base=a,
                trial=b,
                gain=gain,
            )
        )
    objectives = {
        label: resolved_change(
            *(
                next(r["gain"] for r in rows if r["code"] == code and r["delta_s"] == delta)
                for delta in (0.02, 0.01)
            )
        )
        for label, code in (("high", 125), ("low", 120))
    }
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            states=rows,
            objectives=objectives,
            width_mm=proposal["width_mm"],
            joint_gain=all(x["direction"] == "improved" for x in objectives.values()),
        ),
    )
