"""Choose one physical middle bias over a development grid, with fixed center calibration."""
import numpy as np
from .common_b_power import equal_load_transmission, transmission_coefficients
from .intermediate_power_bias import triplet_metrics
from .passive_load_power import close_ports


def tracking_error(wave, center, accessible):
    """Per-code supremum on the requested interval, with nominal center decisions held fixed."""
    power = abs(wave)**2
    reference = power[1, :, :, center]
    if np.any(np.diff(reference, axis=0) <= 0):
        raise ValueError("Calibration tiers must be in strictly increasing power order")
    lower = np.maximum(.30, reference[0]) if accessible else np.full(reference.shape[1], .30)
    upper = np.minimum(.90, reference[-1]) if accessible else np.full(reference.shape[1], .90)
    boundaries = (reference[:-1]+reference[1:])/2
    worst = np.full(reference.shape[1], -np.inf)
    for t in range(len(reference)):
        left = lower if t == 0 else np.maximum(lower, boundaries[t-1])
        right = upper if t == len(reference)-1 else np.minimum(upper, boundaries[t])
        # At a midpoint the lower tier wins. Its singleton at the left target boundary can matter.
        valid = (lower < upper) & (left <= right)
        if t > 0:
            valid &= right > boundaries[t-1]
        if valid.any():
            worst[valid] = np.maximum(worst[valid], np.maximum(abs(power[:, t, valid] - left[valid,None]),
                        abs(power[:, t, valid] - right[valid,None])).max(axis=(0,2)))
    covered = worst[np.isfinite(worst)]
    if not len(covered):
        raise ValueError("No covered target interval")
    return dict(maximum=float(covered.max()), mean=float(covered.mean()), codes=len(covered))


def choose(six, ga, gb, volts, endpoints, center):
    fixed = close_ports(six[:,None], [2,3], np.stack([ga,ga],axis=-1))
    coeff = transmission_coefficients(fixed)
    valid = []
    for i, cv in enumerate(volts):
        mid = equal_load_transmission(coeff, gb[i])
        z = np.stack([endpoints[:,0],mid,endpoints[:,1]],axis=1)
        if (abs(mid).min() < 1e-12 or np.any(abs(mid) <= abs(endpoints[:,0])+1e-10)
                or np.any(abs(mid) >= abs(endpoints[:,1])-1e-10)):
            continue
        score = triplet_metrics(z)
        if score['span'] < 380 or score['min_step'] <= 0 or score['max_step'] > 7:
            continue
        valid.append(dict(cv=int(cv), **score, accessible=tracking_error(z,center,True),
                          requested=tracking_error(z,center,False)))
    if not valid:
        return dict(eligible=0, selected=None)
    winner = min(valid,key=lambda r:(r['accessible']['maximum'],r['accessible']['mean'],r['max_tier_switch'],r['cv']))
    return dict(eligible=len(valid),selected=winner,eligible_voltages=[r['cv'] for r in valid])
