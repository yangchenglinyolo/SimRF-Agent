"""Select and independently verify the physical frequency interval of a frozen power-order reversal."""

import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _read
from .dual_hybrid_power_correction import assess as replay_commands
from .dual_hybrid_input_match import external_metrics


def crossing_grid(mhz, margin, failure, center):
    """Find the first strict order recovery from the failure toward the center, retaining zero plateaus."""
    mhz = np.asarray(mhz)
    margin = np.asarray(margin)
    if (
        mhz.ndim != 1
        or margin.shape != mhz.shape
        or len(mhz) < 3
        or np.any(np.diff(mhz) <= 0)
        or not np.isfinite(margin).all()
        or failure not in mhz
        or center not in mhz
    ):
        raise ValueError("Invalid frequency grid or reference")
    i, j = (int(np.flatnonzero(mhz == f)[0]) for f in (failure, center))
    if margin[i] >= 0 or margin[j] <= 0:
        raise ValueError("Need a reversed state and a recovered center order")
    step = 1 if j > i else -1
    positive = next(k for k in range(i + step, j + step, step) if margin[k] > 0)
    negative = next(k for k in range(positive - step, i - step, -step) if margin[k] < 0)
    bracket = sorted([int(mhz[negative]), int(mhz[positive])])
    selected = {int(mhz[0]), int(mhz[-1]), int(center), int(failure), *bracket}
    selected.update(int(mhz[k]) for k in (i - 1, i + 1) if 0 <= k < len(mhz))
    return sorted(selected), bracket


def channels(frequencies, matrices):
    """Matched P2, unit incident power at P1. Use the same columns for both sweep types."""
    indices = range(len(frequencies))
    states = [external_metrics(frequencies, m, indices)["references"] for m in matrices]
    results = []
    for i, f in enumerate(frequencies):
        levels = [s[i] for s in states]
        for p in levels:
            p["residual"] = 1 - p["reflected"] - p["output"]
        low, mid, high = levels
        gain = high["output"] - mid["output"]
        refl = mid["reflected"] - high["reflected"]
        rest = mid["residual"] - high["residual"]
        if abs(gain - refl - rest) > 1e-12:
            raise ValueError("External power difference is inconsistent")
        accepted = [p["output_per_accepted_power"] for p in levels]
        results.append(
            dict(
                mhz=round(float(f) * 1000),
                levels=levels,
                high_minus_middle=gain,
                reflection_contribution=refl,
                residual_contribution=rest,
                low_to_middle=mid["output"] - low["output"],
                accepted_margin=(
                    accepted[2] - accepted[1] if accepted[1] is not None and accepted[2] is not None else None
                ),
            )
        )
    return results


def propose(corrected, original, low, high):
    replay = replay_commands(corrected, original, low, high)
    target = replay["observed"]["limiting_state"]
    inputs = []
    matrices = []
    ev = []
    settings = []
    for port, card in zip(target["ports"], (low, None, high), strict=True):
        arm = port["arm"]
        if card is None:
            card = (
                corrected if arm in {r["arm"] for r in corrected["details"]["native_runs"]} else original
            )
        (run,) = [r for r in card["details"]["native_runs"] if r["arm"] == arm]
        state, gate, f, m, evidence = _read(card, run, 2)
        if state["state_b"] != port["b_v"] or state["code"] != target["code"]:
            raise ValueError("Mismatch in actual frozen control")
        settings.append(
            [state[k] for k in ("code", "state_a", "part", "la1_nh", "la2_nh", "lb_nh", "r_ohm")]
        )
        inputs.append(dict(level=port["level"], arm=arm, b_v=port["b_v"], parent_case=card["id"]))
        matrices.append(m)
        ev.append(evidence)
    if settings[0] != settings[1] or settings[1] != settings[2]:
        raise ValueError("Different phase control or hardware")
    rows = channels(f, matrices)
    mhz = [r["mhz"] for r in rows]
    center = 3500
    grid, bracket = crossing_grid(mhz, [r["high_minus_middle"] for r in rows], target["mhz"], center)
    return dict(
        case_id=corrected["id"],
        evidence=ev,
        observed=dict(rows=rows),
        proposal=dict(
            test="power_order_discrete",
            code=target["code"],
            arms=inputs,
            a_v=settings[0][1],
            adapt_mhz=target["mhz"],
            frequency_mhz=grid,
            field_mhz=sorted([target["mhz"], center]),
            original_bracket_mhz=bracket,
            center_mhz=center,
            max_delta_s=0.01,
            consecutive=2,
            criterion="Repeat the high-minus-middle sign at the failure and center. Recheck the transition on the registered bracket. Split the change into reflected power and residual, and compare output per accepted power on the same states.",
        ),
    )
