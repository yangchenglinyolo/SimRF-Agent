"""Zero-thickness, lossless quasi-static microstrip estimates (mm, Hz, ohm)."""
import math


def positive(**values):
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def microstrip(width_mm, height_mm, er):
    positive(width_mm=width_mm, height_mm=height_mm, er=er)
    if er < 1:
        raise ValueError("er must be >= 1")
    u = width_mm / height_mm
    ee = (er + 1) / 2 + (er - 1) / 2 * ((1 + 12 / u) ** -.5 + (0.04 * (1-u)**2 if u < 1 else 0))
    z = 60 / math.sqrt(ee) * math.log(8/u + u/4) if u <= 1 else 120*math.pi / (math.sqrt(ee)*(u+1.393+.667*math.log(u+1.444)))
    return {"impedance_ohm": z, "effective_er": ee}


def width_for_impedance(impedance_ohm, height_mm, er, grid_mm=.1):
    positive(impedance_ohm=impedance_ohm, height_mm=height_mm, grid_mm=grid_mm)
    low, high = height_mm * 1e-4, height_mm * 1e4
    if not microstrip(high, height_mm, er)["impedance_ohm"] <= impedance_ohm <= microstrip(low, height_mm, er)["impedance_ohm"]:
        raise ValueError("target outside inversion range")
    for _ in range(100):
        mid = (low+high)/2
        if microstrip(mid, height_mm, er)["impedance_ohm"] > impedance_ohm:
            low = mid
        else:
            high = mid
    continuous = (low+high)/2
    width = max(grid_mm, math.floor(continuous/grid_mm+.5)*grid_mm)
    return {"width_mm": width, "continuous_width_mm": continuous, "grid_mm": grid_mm,
            "target_impedance_ohm": impedance_ohm, **microstrip(width, height_mm, er)}


def wilkinson(frequency_hz, height_mm, er, reference_ohm=50):
    positive(frequency_hz=frequency_hz, reference_ohm=reference_ohm)
    feed = width_for_impedance(reference_ohm, height_mm, er)
    branch = width_for_impedance(math.sqrt(2)*reference_ohm, height_mm, er)
    return {"feed": feed, "branch": branch, "branch_length_mm": 299792458e3/(4*frequency_hz*math.sqrt(branch["effective_er"])),
            "isolation_resistance_ohm": 2*reference_ohm,
            "assumptions": ["zero copper thickness in impedance estimate", "no dispersion, junction, bend or package correction"],
            "status": "PREVIEW"}
