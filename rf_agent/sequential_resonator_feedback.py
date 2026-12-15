"""Compare two orders of an independent resonator bias update at fixed frequency and code."""
import numpy as np


def compare_update_orders(initial, after_a, after_b, final):
    """Compare the two intermediate complex S21 values, keeping command endpoints fixed.

    The last dimension normally indexes frequency. Phase increments are principal
    values. Loops that accumulate an extra full turn are flagged separately.
    Powers are matched output/incident ratios at the supplied reference planes.
    """
    z = np.asarray([initial, after_a, after_b, final], dtype=complex)
    if z.ndim < 2 or not np.isfinite(z).all() or np.any(abs(z) <= 1e-12):
        raise ValueError("Finite, nonzero complex waves of identical shape are required.")
    start, a, b, end = z
    angle = lambda left, right: np.angle(right * left.conj(), deg=True)
    total = angle(start, end)
    aa, ab = angle(start, a), angle(b, end)
    ba, bb = angle(a, end), angle(start, b)
    power = np.abs(z)**2
    floor = np.minimum(power[0], power[3])
    return dict(
        total_phase_deg=total, a_then_b_steps_deg=np.stack([aa, ba]),
        b_then_a_steps_deg=np.stack([bb, ab]),
        a_then_b_turns=np.rint((aa + ba - total) / 360).astype(int),
        b_then_a_turns=np.rint((bb + ab - total) / 360).astype(int),
        intermediate_power=power[[1, 2]], endpoint_power_floor=floor,
        intermediate_shortfall=np.maximum(0, floor[None] - power[[1, 2]]),
    )

