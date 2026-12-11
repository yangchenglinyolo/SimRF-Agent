"""Recover phase span by stretching only the middle tier's A voltage endpoint."""
import numpy as np
from .intermediate_power_bias import triplet_metrics
from .band_power_bias import tracking_error
from .common_b_power import equal_load_transmission, transmission_coefficients
from .passive_load_power import close_ports


def ordered_bias(six, ga, gb, volts, ends):
    four = close_ports(six[:,None],[2,3],np.stack([ga,ga],axis=-1))
    coeff = transmission_coefficients(four)
    best = None
    for v, gamma in zip(volts, gb, strict=True):
        mid = equal_load_transmission(coeff,gamma)
        if np.any(abs(mid) <= abs(ends[:,0])+1e-10) or np.any(abs(mid) >= abs(ends[:,1])-1e-10):
            continue
        z = np.stack([ends[:,0],mid,ends[:,1]],axis=1)
        score = triplet_metrics(z)
        if score['min_step'] <= 0 or score['max_step'] > 7:
            continue
        if best is None or score['span'] > best['span']:
            best = dict(cv=int(v), **score)
    if best is None:
        raise ValueError("No ordered phase-step control")
    return best


def stretch(six, gamma_a_grid, gamma_b, volts, original, ends):
    """Hold code zero and every B fixed. Round each resulting A to the nearest 0.01 V."""
    volts = np.asarray(volts, dtype=int)
    original = np.asarray(original, dtype=int)
    bottom, top = original[[0,-1]]
    if (np.any(np.diff(volts)!=1) or original.shape!=(128,) or np.any(np.diff(original)<=0)
            or bottom < volts[0] or top > volts[-1]):
        raise ValueError("Invalid frozen voltage grid or A schedule")
    four = close_ports(six,[4,5],np.stack([gamma_b,gamma_b],axis=-1))
    coeff = transmission_coefficients(four)
    mid = equal_load_transmission(tuple(x[:,None] for x in coeff), gamma_a_grid[None])
    rows = []
    selected = None
    # Round exact half-grid values upward using integer arithmetic.
    for finish in range(top, volts[-1]+1):
        codes = bottom + (2*(original-bottom)*(finish-bottom)+(top-bottom))//(2*(top-bottom))
        z = np.stack([ends[:,0], mid[:,codes-volts[0]], ends[:,1]],axis=1)
        score = triplet_metrics(z)
        passed = score['min_power_increment']>1e-10 and score['span']>=380 and score['min_step']>0 and score['max_step']<=7
        rows.append(dict(end_cv=int(finish),eligible=bool(passed),**score))
        if passed and selected is None:
            selected=dict(**rows[-1],a_cv=codes.tolist(), tracking=tracking_error(z,z.shape[-1]//2,True))
    return dict(original_end_cv=int(top), eligible=sum(r['eligible'] for r in rows), rows=rows, selected=selected)
