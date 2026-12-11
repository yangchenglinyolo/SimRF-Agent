"""Microstrip parallel-coupled-line directional coupler: synthesis + IR.

Closed form gives the required even/odd impedances from the coupling target:
    k  = 10^(-C_dB/20)
    Ze = Z0*sqrt((1+k)/(1-k))      Zo = Z0*sqrt((1-k)/(1+k))

Mapping (Ze, Zo) to microstrip width/spacing has no closed form. This module uses the
standard coupled-microstrip synthesis of Hammerstad/Bahl via the even/odd mode
capacitance model, solved by bisection on (w, s) against the two targets.

Scope: edge-coupled, quarter-wave, single section, RO4350B-class substrate.
"""
import math
from decimal import Decimal

TOPOLOGY = "single_section_microstrip_coupled_line_coupler"
PARAMETERS = ("line_width_mm", "gap_mm", "coupled_length_mm",
              "feed_width_mm", "feed_length_mm")
VARIABLES = {k: k for k in PARAMETERS}

BOUNDS = {
    "line_width_mm": (0.15, 3.0),
    "gap_mm": (0.1, 3.0),
    "coupled_length_mm": (2.0, 40.0),
    "feed_width_mm": (0.8, 3.0),
    "feed_length_mm": (0.5, 12.0),
}

# Physical floor: most cheap processes cannot etch below ~0.1 mm.
MIN_GAP_MM = 0.1
ER_DEFAULT = 3.66
H_DEFAULT = 0.762


def coupling_impedances(c_db, z0=50.0):
    """Even/odd mode impedances required for a backward-wave coupler of C dB."""
    k = 10 ** (-c_db / 20.0)
    if not 0.0 < k < 1.0:
        raise ValueError("Coupling must be strictly between 0 and 20 dB")
    return z0 * math.sqrt((1 + k) / (1 - k)), z0 * math.sqrt((1 - k) / (1 + k)), k


def _eeff_single(w_over_h, er):
    """Hammerstad single-line effective permittivity (used for the coupled pair)."""
    u = w_over_h
    a = 1 + (1 / 49) * math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) \
        + (1 / 18.7) * math.log(1 + (u / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def _z0_single(w_over_h, er):
    """Hammerstad single-line characteristic impedance."""
    u = w_over_h
    f = 6 + (2 * math.pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    z01 = 60 * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))
    return z01 / math.sqrt(_eeff_single(u, er))


def _coupled_ze_zo(w_mm, s_mm, h_mm, er):
    """Even/odd impedances of an edge-coupled pair (quasi-static, Garg/Bahl style).

    Uses the closed-form fits for coupled microstrip: the pair is modelled as two
    lines of width w separated by s, with the coupling expressed through the
    even/odd effective widths derived from s/h.
    """
    u = w_mm / h_mm
    g = s_mm / h_mm
    # even/odd mode effective width corrections
    ue = u + (1.0 / math.pi) * math.log(1 + math.tanh(math.pi * g / 2) / math.tanh(math.pi * u / 2 + 1e-9)) \
        if u > 1e-6 else u
    uo = u + (1.0 / math.pi) * math.log(1 + math.tanh(math.pi * g / 2) * math.tanh(math.pi * u / 2))
    ze = _z0_single(max(ue, 1e-4), er) * math.sqrt(1 + 0.6 * g / (1 + g))
    zo = _z0_single(max(uo, 1e-4), er) * math.sqrt(1 / (1 + 0.9 * g))
    return ze, zo


def synthesize(c_db, f0_ghz, er=ER_DEFAULT, h_mm=H_DEFAULT, z0=50.0):
    """Find (w, s) matching the target (Ze, Zo); returns grid-snapped dimensions."""
    ze_t, zo_t, k = coupling_impedances(c_db, z0)

    def err(w, s):
        ze, zo = _coupled_ze_zo(w, s, h_mm, er)
        return (ze - ze_t) ** 2 + (zo - zo_t) ** 2

    # coarse grid then local refine
    best = None
    w = BOUNDS["line_width_mm"][0]
    while w <= BOUNDS["line_width_mm"][1] + 1e-9:
        s = MIN_GAP_MM
        while s <= BOUNDS["gap_mm"][1] + 1e-9:
            e = err(w, s)
            if best is None or e < best[0]:
                best = (e, w, s)
            s = round(s + 0.01, 4)
        w = round(w + 0.01, 4)
    _, w0, s0 = best
    # refine around the coarse optimum
    for _ in range(3):
        for dw in (-0.02, -0.01, 0.0, 0.01, 0.02):
            for ds in (-0.02, -0.01, 0.0, 0.01, 0.02):
                w2, s2 = round(w0 + dw, 4), round(s0 + ds, 4)
                if not (BOUNDS["line_width_mm"][0] <= w2 <= BOUNDS["line_width_mm"][1]):
                    continue
                if not (MIN_GAP_MM <= s2 <= BOUNDS["gap_mm"][1]):
                    continue
                e = err(w2, s2)
                if e < best[0]:
                    best = (e, w2, s2)
        _, w0, s0 = best

    w_mm = round(w0, 1)
    s_mm = round(s0, 1)
    if s_mm < MIN_GAP_MM:
        s_mm = MIN_GAP_MM
    eeff = _eeff_single(w_mm / h_mm, er)
    # c/(4 f) in mm: 299.792458 / f[GHz] is already millimetres, do NOT multiply by 1000.
    lam_mm = 299.792458 / f0_ghz / math.sqrt(eeff)
    length = round(lam_mm / 4.0, 1)
    ze, zo = _coupled_ze_zo(w_mm, s_mm, h_mm, er)
    return dict(
        f0_ghz=f0_ghz, coupling_db=c_db, k=round(k, 6),
        target_even_ohm=round(ze_t, 3), target_odd_ohm=round(zo_t, 3),
        line_width_mm=w_mm, gap_mm=s_mm, coupled_length_mm=length,
        feed_width_mm=1.7, feed_length_mm=3.0,
        achieved_even_ohm=round(ze, 3), achieved_odd_ohm=round(zo, 3),
        eeff=round(eeff, 6), quarter_wave_mm=round(lam_mm / 4.0, 3),
        model="quasi-static coupled microstrip, zero thickness; EM solve required",
    )


def validate_ir(ir, f0_ghz=None):
    if (not isinstance(ir, dict)
            or ir.keys() != {"design_id", "revision", "topology", "units", "parameters"}
            or ir["units"] != "mm" or ir["topology"] != TOPOLOGY):
        raise ValueError("Invalid coupled-line coupler Geometry IR")
    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != VARIABLES.keys():
        raise ValueError("Expected five coupler dimensions in mm")
    for key, (lo, hi) in BOUNDS.items():
        v = p[key]
        if (type(v) not in (int, float) or not math.isfinite(v)
                or not lo <= v <= hi or Decimal(str(v)) % Decimal(".1")):
            raise ValueError(f"{key} must be on the 0.1 mm grid in [{lo}, {hi}]")
    if p["gap_mm"] < MIN_GAP_MM:
        raise ValueError(f"gap_mm below the {MIN_GAP_MM} mm process floor")
    if p["line_width_mm"] <= 0 or p["coupled_length_mm"] <= 0:
        raise ValueError("Width and coupled length must be positive")
    return ir
