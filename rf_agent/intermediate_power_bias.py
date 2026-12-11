"""Select one additional B voltage on the high-tier A schedule at the calibration frequency."""
import numpy as np
from .common_b_power import equal_load_transmission, transmission_coefficients
from .passive_load_power import close_ports
from .power_command_resolution import resolution


def triplet_metrics(z):
    """The input axes are crossing assumption, tier, code and frequency."""
    z = np.asarray(z)
    phase = np.rad2deg(np.unwrap(np.angle(z), axis=2))
    middle = (phase[:, :, 0] + phase[:, :, -1]) / 2
    shift = 360 * np.rint((middle[:, :1] - middle) / 360)
    span = (phase[:, :, -1] + shift).min(axis=1) - (phase[:, :, 0] + shift).max(axis=1)
    steps = np.diff(phase, axis=2)
    p = np.abs(z) ** 2
    delta = np.diff(p, axis=1)
    phase_switch = max(float(np.abs(np.angle(z[:, i] * z[:, j].conj(), deg=True)).max())
                       for i in range(1, z.shape[1]) for j in range(i))
    return dict(span=float(span.min()), min_step=float(steps.min()), max_step=float(steps.max()),
                min_power_increment=float(delta.min()), max_low=float(p[:, 0].max()),
                max_tier_switch=phase_switch, min_high=float(p[:, -1].min()), max_high=float(p[:, -1].max()))


def nearest_error(levels, low, high):
    """Largest distance from an interval to a finite set of increasing powers, along axis zero."""
    p = np.asarray(levels)
    left = np.min(np.abs(p - low), axis=0)
    right = np.min(np.abs(p - high), axis=0)
    mid = (p[:-1] + p[1:]) / 2
    interior = np.max(np.where((mid >= low) & (mid <= high), np.diff(p, axis=0) / 2, 0.), axis=0)
    return np.maximum(np.maximum(left, right), interior)


def select(six, ga, gb, low, high, volts, center):
    """All voltage decisions use only center data. The 50 held-out frequencies are unavailable here."""
    four = close_ports(six[:, center], [2, 3], np.stack([ga[:, center]] * 2, axis=-1)[:, None])
    coeff = transmission_coefficients(four)  # code, crossing assumption
    endpoints = np.stack([low[:, :, center], high[:, :, center]], axis=1)
    if endpoints.ndim != 3 or endpoints.shape[1:3] != (2, 128):
        raise ValueError("Expected paired fixed 128-command rows")
    epower = np.abs(endpoints) ** 2
    left = np.maximum(.30, epower[:, 0])
    right = np.minimum(.90, epower[:, 1])
    inside = left <= right
    if not np.any(inside):
        raise ValueError("No command intersects the preferred interval")
    def errors(p):
        accessible = nearest_error(p.swapaxes(0, 1), left, right)[inside]
        full = nearest_error(p.swapaxes(0, 1), .30, .90)
        return dict(reachable_max_error=float(accessible.max()), reachable_mean_error=float(accessible.mean()),
                    target_max_error=float(full.max()), target_mean_error=float(full.mean()))
    base = dict(**errors(epower), **triplet_metrics(endpoints[..., None]))
    ranked = []
    for i, cv in enumerate(volts):
        mid = equal_load_transmission(coeff, gb[i, center]).T
        rows = np.stack([endpoints[:, 0], mid, endpoints[:, 1]], axis=1)
        score = triplet_metrics(rows[..., None])
        if score['min_power_increment'] <= 1e-10 or score['span'] < 380 or not 0 < score['min_step'] or score['max_step'] > 7:
            continue
        ranked.append(dict(cv=int(cv), **errors(abs(rows)**2), **score))
    preserved = [r for r in ranked if r['max_tier_switch'] <= base['max_tier_switch'] + 1e-10]
    def best(group):
        return min(group, key=lambda r:(r['reachable_max_error'], r['reachable_mean_error'], r['max_tier_switch'], r['cv'])) if group else None
    return dict(baseline=base, selected=best(ranked), phase_preserving=best(preserved), eligible=len(ranked),
                eligible_phase_preserving=len(preserved), reachable_count=int(inside.sum()))


def validate_levels(wave, mhz):
    """Freeze all 128 amplitude lookups on the nominal crossing at center, including at off-nominal crossings."""
    f = np.asarray(mhz)
    z = np.asarray(wave)
    ic = int(np.flatnonzero(f == 3500).item())
    if z.ndim != 4 or z.shape[0] != 3 or z.shape[1] not in (2, 3) or z.shape[2:] != (128, len(f)):
        raise ValueError("Expected three physical assumptions and a complete code table")
    tiers = list(range(z.shape[1]))
    calibration = abs(z[1, :, :, ic])**2
    metrics = triplet_metrics(z)
    worst = {}
    reachable = 0
    for code in range(128):
        upper = min(.9, calibration[-1, code])
        lower = max(.3, calibration[0, code])
        targets = {'requested': (.3, .9)}
        if upper > lower:
            targets['reachable'] = (lower, upper)
            reachable += 1
        for label, interval in targets.items():
            for cap in range(3):
                score = resolution(f, z[cap, :, code], tiers, interval, calibration_power=calibration[:, code])
                for k in ('center','worst'):
                    key = label + '_' + k
                    if key not in worst or score[k]['error'] > worst[key]['error']:
                        worst[key] = dict(code=code, cap=cap, **score[k])
    return dict(metrics=metrics, worst=worst, reachable_codes=reachable)
