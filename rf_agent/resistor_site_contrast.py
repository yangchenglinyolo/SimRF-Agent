"""Changes in the inward power of the two separately enclosed fixed resistors."""
import numpy as np

from .b_bias_evidence import sign_interval


SITES = ("BLoad0R", "BLoad1R")


def compare_sites(values, port_errors, controls):
    """Compare matched surfaces on one mesh or on a coarse and a fine mesh, in that order."""
    flux = np.asarray(values, dtype=float)
    errors = np.asarray(port_errors, dtype=float)
    controls = np.asarray(controls)
    if (flux.ndim != 4 or flux.shape[0] not in (1, 2) or flux.shape[1:] != (2, 2, 6)
            or errors.shape != flux.shape[:2] or controls.shape != errors.shape
            or controls.dtype.kind != "b" or not np.isfinite(flux).all()
            or not np.isfinite(errors).all() or np.any(errors < 0)):
        raise ValueError("Expected two conditions, two fixed-resistor sites and six matched surfaces per mesh")

    delta = flux[:, 1] - flux[:, 0]
    result = dict(mesh_count=len(flux), paired_change_w=delta.tolist(), sites=list(SITES),
                  interval_w={k:dict(sign="unresolved") for k in SITES},
                  change_1_minus_change_0_w=dict(sign="unresolved"), direction="unresolved")
    if not controls.all() or errors.max() >= 1 or np.any(flux <= 0):
        return result

    scale = errors[:, :, None, None]
    lower_flux = flux / (1 + scale)
    upper_flux = flux / (1 - scale)
    lower = lower_flux[:, 1] - upper_flux[:, 0]
    upper = upper_flux[:, 1] - lower_flux[:, 0]

    def interval(observed, low, high):
        # Only like-for-like quadrature settings enter a mesh difference.
        if len(flux) == 2:
            shift = np.abs(observed[1] - observed[0])
            return sign_interval(min(low[0].min(), (low[1]-shift).min()),
                                 max(high[0].max(), (high[1]+shift).max()))
        return sign_interval(low.min(), high.max())

    ranges = {name:interval(delta[:, i], lower[:, i], upper[:, i]) for i, name in enumerate(SITES)}
    signs = {r["sign"] for r in ranges.values()}
    direction = "unresolved"
    if "unresolved" not in signs:
        direction = "opposite" if len(signs) == 2 else "both_" + ranges[SITES[0]]["sign"]
    # Permit independent calibration error at the two sites. Form each difference on the same six surfaces.
    difference = interval(delta[:, 1] - delta[:, 0], lower[:, 1] - upper[:, 0], upper[:, 1] - lower[:, 0])
    result.update(interval_w=ranges, change_1_minus_change_0_w=difference, direction=direction)
    return result


def compare_edges(measurement, spread_limit):
    """Apply the two-site contrast to the native field integration at the two band edges."""
    if measurement["direct_mhz"] != [3400, 3500, 3600]:
        raise ValueError("The registered high-command edge frequencies changed")
    rows = [measurement["rows"][i] for i in (0, -1)]
    powers = np.array([[r["site_inward_w"][name] for name in SITES] for r in rows])
    stable = np.ptp(powers, axis=-1) <= spread_limit * np.mean(powers, axis=-1)
    controls = np.array([r["groups"]["R"]["usable"] for r in rows]) & stable.all(axis=1)
    return compare_sites(powers[None], [[r["port_relative_error"] for r in rows]], controls[None])
