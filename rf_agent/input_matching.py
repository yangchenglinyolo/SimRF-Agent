"""Bounds on improving a frozen set of loaded two-ports by matching only their common input."""
from itertools import combinations

import numpy as np


def delivered(reflection, power, source):
    """Matched output, unit available power, a lossless input network and fixed source reflection."""
    return power * (1 - abs(source) ** 2) / abs(1 - reflection * source) ** 2


def _witness(centers, radii):
    # A nonempty intersection either contains a disk center or has a vertex on two circles.
    candidates = list(centers)
    for i, j in combinations(range(len(centers)), 2):
        delta = centers[j] - centers[i]
        distance = abs(delta)
        a, b = radii[i], radii[j]
        if distance < 1e-14 or distance > a+b+1e-12 or distance < abs(a-b)-1e-12:
            continue
        along = (a*a - b*b + distance*distance) / (2 * distance)
        offset = np.sqrt(max(0., a*a - along*along))
        unit = delta / distance
        candidates.extend([centers[i] + unit*(along + 1j*offset), centers[i] + unit*(along - 1j*offset)])
    for w in candidates:
        if np.all(abs(w - centers) <= radii + 1e-12):
            return w
    return None


def _feasibility(reflection, power, target):
    denominator = power + target*abs(reflection)**2
    radicand = power*(power - target*(1 - abs(reflection)**2))
    if radicand.min() < 0:
        return None, [int(radicand.argmin())]
    centers = target*reflection.conj()/denominator
    radii = np.sqrt(radicand)/denominator
    active = [int(radii.argmin())]
    while True:
        w = _witness(centers[active], radii[active])
        if w is None:
            # Extract a small, independently checkable contradiction. Helly's theorem in R²
            # guarantees that at most three disks suffice in exact arithmetic.
            for size in (2, 3):
                for subset in combinations(active, size):
                    ids = list(subset)
                    if _witness(centers[ids], radii[ids]) is None:
                        return None, ids
            raise ValueError("Could not certify the empty disk intersection")
        violation = abs(w-centers)-radii
        worst = int(violation.argmax())
        if violation[worst] <= 1e-12:
            return w, []
        if worst in active:
            raise ValueError("Inconsistent disk witness")
        active.append(worst)


def common_source_bound(reflection, power, tolerance=1e-6):
    """Return a feasible gain and an upper bound for a single source common to every command."""
    r = np.asarray(reflection, dtype=complex)
    t = np.asarray(power, dtype=float)
    if (r.ndim != 1 or not r.size or t.shape != r.shape or not np.isfinite(r).all()
            or not np.isfinite(t).all() or t.min() < 0 or np.max(abs(r)**2+t) > 1+1e-9
            or not 1e-10 <= tolerance <= .01):
        raise ValueError("Expected passive P1-driven command traces and a positive power tolerance")
    if t.min() == 0:
        return dict(lower=0., upper=0., source=[0., 0.], upper_codes=[int(t.argmin())], kind="zero_transfer")
    accepted = 1-abs(r)**2
    if accepted.min() <= 0:
        raise ValueError("Nonzero transmission at zero accepted power")
    individual = t/accepted
    high = float(individual.min())
    low = float(t.min())
    witness = 0j
    limiting = [int(individual.argmin())]
    kind = "single_command"
    while high-low > tolerance:
        target = (high+low)/2
        w, certificate = _feasibility(r, t, target)
        if w is None:
            high, limiting, kind = target, certificate, "incompatible_commands" if len(certificate)>1 else "single_command"
        else:
            attained = float(delivered(r, t, w).min())
            if abs(w)>=1 or attained < target-1e-10:
                raise ValueError("Nonpassive or infeasible source witness")
            low, witness = min(high, max(low, attained)), w
    return dict(lower=low, upper=high, source=[float(witness.real), float(witness.imag)],
                upper_codes=limiting, kind=kind)


def band_bound(s):
    """Allow frequency dependence for the bound while keeping each command fixed across frequency."""
    bank = np.asarray(s)
    if bank.ndim!=4 or bank.shape[-2:]!=(2,2):
        raise ValueError("Expected [code,frequency,Pout,Pin]")
    return [common_source_bound(m[:,0,0], abs(m[:,1,0])**2) for m in bank.swapaxes(0,1)]
