"""Necessary ideal-lattice checks only; no array or EM performance claim."""
import math

from ..contracts.architecture_proposal import ArrayRequirements

C0 = 299792458.0


def precheck(req: ArrayRequirements, architecture: str) -> list[dict]:
    checks = []
    if architecture == "subarray_control" and req.control_granularity == "element":
        checks.append({"id": "control_granularity", "status": "FAIL", "reason": "subarray control cannot satisfy independently controlled elements"})
    else:
        checks.append({"id": "control_granularity", "status": "PASS" if req.control_granularity else "UNKNOWN", "reason": "structural control count only; beam quality still unknown"})
    if req.frequency_hz and req.scan_max_deg is not None and req.scan_axis:
        bound = C0 / req.frequency_hz[1] / (1 + abs(math.sin(math.radians(req.scan_max_deg))))
        spacing = req.spacing_m or (C0 / req.frequency_hz[1] / 2,) * 2
        axes = [0, 1] if req.scan_axis == "both_principal" else [0 if req.scan_axis == "x" else 1]
        # Equality admits a grazing grating-lobe boundary, so it is not a pass.
        fail = any(spacing[a] > bound * (1 + 1e-12) for a in axes)
        boundary = any(math.isclose(spacing[a], bound, rel_tol=1e-12) for a in axes)
        checks.append({"id": "principal_axis_grating_bound", "status": "FAIL" if fail else "UNKNOWN" if boundary else "PASS",
                       "bound_m": bound, "spacing_m": list(spacing), "spacing_origin": "user" if req.spacing_m else "half_wavelength_proposal",
                       "reason": "necessary ideal periodic principal-cut test; equality is a grazing boundary, 2-D scan/element factor/quantization require evidence"})
    else:
        checks.append({"id": "principal_axis_grating_bound", "status": "UNKNOWN", "reason": "frequency, scan angle and axis needed"})
    checks.extend([
        {"id": "beam_performance", "status": "UNKNOWN", "reason": "finite array, quantized phase, loading and scan evidence required"},
        {"id": "layout_dfm", "status": "UNKNOWN", "reason": "positions are proposals; routing, material stack and physical clearances not solved"},
    ])
    return checks
