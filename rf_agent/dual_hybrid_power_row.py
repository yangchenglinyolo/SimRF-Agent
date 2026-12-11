"""Freeze an intermediate power command at the center frequency using a paired native reference."""

import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _read
from .dual_hybrid_phase_inductance import paired_coverage
from .mxd_loads import fixture_response


def select_crossings(power, target):
    """Start at the low-bias end and take the nearest realizable side of the first upward crossing."""
    power = np.asarray(power, dtype=float)
    if power.ndim != 2 or power.shape[1] < 2 or not np.isfinite(power).all() or not 0 < target < 1:
        raise ValueError("Invalid bias power grid or intermediate command")
    indices = []
    bracketed = []
    for row in power:
        crossings = np.flatnonzero((row[:-1] <= target) & (row[1:] >= target))
        if len(crossings):
            left = int(crossings[0])
            index = left + int(abs(row[left + 1] - target) < abs(row[left] - target))
        else:
            index = int(np.argmin(abs(row - target)))
        indices.append(index)
        bracketed.append(bool(len(crossings)))
    return np.asarray(indices), bracketed


def plan(low_card, high_card, fixture_card, target):
    control = paired_coverage(low_card, high_card)
    commands = control["paired"]["center_commands"]
    lowpath = low_card["details"]["device_codebook"]["proposal"]
    low = json.loads(path_for(lowpath).read_bytes())
    high = json.loads(path_for(high_card["details"]["device_codebook"]["proposal"]).read_bytes())[
        "proposal"
    ]
    if low["case_id"] != fixture_card["id"] or "phase_inductance_pair" not in fixture_card["details"]:
        raise ValueError("Missing fixture that supplied these bias controls")
    q = low["proposal"]
    ref = fixture_card["details"]["phase_inductance_pair"]
    info = json.loads(path_for(ref).read_bytes())
    bank_file = info["archive_bank"]
    pins = fixture_card["file_sha256"]
    if ref not in pins or pins.get(bank_file) != info["bank_sha256"]:
        raise ValueError("Missing pinned diode bank")
    (fixture,) = [r for r in fixture_card["details"]["native_runs"] if r["export"].endswith(".s10p")]
    _, _, freq, matrix, evidence = _read(fixture_card, fixture, 10)
    with np.load(path_for(bank_file), allow_pickle=False) as data:
        bias = data["bias"]
        ga = data["ga"]
        gb = data["gb"]
        if (
            bias.tolist() != q["bias_v"]
            or ga.shape != (len(bias), len(freq))
            or not np.allclose(freq, data["frequency_ghz"], atol=1e-10, rtol=0)
        ):
            raise ValueError("Original command or frequency axis changed")
        lo, hi = q["fixed_b_v"], high["fixed_b_v"]
        valid = np.flatnonzero((bias >= lo) & (bias <= hi))
        if np.any(np.diff(bias) <= 0) or len(valid) < 3 or bias[valid[0]] != lo or bias[valid[-1]] != hi:
            raise ValueError("Reference biases must bound an ordered device bank")
        np.testing.assert_allclose(ga[valid[0]], gb, rtol=0, atol=1e-12)
        complex_grid = fixture_response(
            matrix[100], freq[100], ga[:, 100, None], ga[valid, 100][None, :], phase_l2_nh=q["new_nh"]
        )[..., 1, 0]
    samples = [r["code"] for r in commands]
    low_native = np.array([r["low_power"] for r in commands])
    high_native = np.array([r["high_power"] for r in commands])
    if not np.all((low_native < target) & (target < high_native)):
        raise ValueError(
            "Target outside the measured center-power bracket for at least one reference code"
        )
    power = abs(complex_grid) ** 2
    indices, bracketed = select_crossings(power, target)
    states = [dict(code=r["code"], high_arm=r["high_arm"], low_arm=r["low_arm"]) for r in commands]
    return dict(
        case_id=low_card["id"],
        rows=control["rows"],
        evidence=control["evidence"] + [evidence],
        observed=dict(
            registered_codes=samples,
            measured_low=low_native.tolist(),
            measured_high=high_native.tolist(),
        ),
        prediction=dict(
            notice="电路级预测，未经 HFSS 验证",
            screen="loaded ten-port fixture at center frequency",
            center_power=power[np.arange(len(bias)), indices].tolist(),
            bracketed=bracketed,
            maximum_control_power_error=dict(
                low=float(max(abs(power[samples, 0] - low_native))),
                high=float(max(abs(power[samples, -1] - high_native))),
            ),
        ),
        proposal=dict(
            test="intermediate_power_row",
            target_power=target,
            center_ghz=float(freq[100]),
            high_case=high_card["id"],
            fixture_case=fixture_card["id"],
            bias_a_v=bias.tolist(),
            bias_b_v=bias[valid[indices]].tolist(),
            low_b_v=lo,
            high_b_v=hi,
            phase_l2_nh=q["new_nh"],
            direction=q["expected_direction"],
            states=states,
            fixture_export=fixture["export"],
            diode_bank=bank_file,
            selection="For each original A command take the nearest voltage at the first upward target crossing of B. If no pair brackets the target take the closest sampled B voltage. Freeze every pair across frequency. Test all codes previously solved on both reference rows.",
        ),
    )
