"""Zero-cost radiation and aperture reductions from exported HFSS far-field data.

Field feedback (2026-12-06): fixing S11 alone can distort the pattern, worsen front-to-back
ratio, move the phase centre or drop aperture efficiency. These operators read the far-field
grid HFSS already exports and report the radiation side next to the port metrics.

Conventions
- Angles in degrees; theta from +z (broadside), phi from +x. Gains are linear power ratios
  unless a name ends in _db (10 log10).
- Beamwidth and symmetry use principal cuts phi = 0 (E plane for an x-polarised source) and
  phi = 90 (H plane). The caller states which cut is E and which is H.
- Results come only from exported grid points; no interpolation between theta samples except
  the linear crossing used to locate a -3 or -10 dB edge between two neighbouring samples.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

C0_MM_GHZ = 299.792458


def _db(x):
    return 10 * np.log10(np.maximum(np.asarray(x, float), 1e-30))


def load_gain_grid(csv_path: str | Path, expression: str = "RealizedGainTotal") -> dict[str, Any]:
    """Read an HFSS far-field CSV into a theta x phi linear-gain grid at one frequency."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig") as fh:
        head = fh.readline()
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter=";" if ";" in head and "," not in head else ",")
        cols = reader.fieldnames or []
        key = expression.lower()
        th_c = next((c for c in cols if c.lower().startswith("theta")), None)
        ph_c = next((c for c in cols if c.lower().startswith("phi")), None)
        f_c = next((c for c in cols if c.lower().startswith("freq")), None)
        g_c = next((c for c in cols if c.lower().replace(" ", "").startswith(key) and "imag" not in c.lower()), None)
        if not (th_c and ph_c and g_c):
            raise ValueError(f"{path.name}: missing theta, phi or {expression} column; found {cols}")
        in_db = "[db" in g_c.lower()
        rows = []
        for row in reader:
            g = float(row[g_c])
            rows.append((float(row[th_c]), float(row[ph_c]), 10 ** (g / 10) if in_db else g,
                         float(row[f_c]) if f_c else None))
    freqs = {r[3] for r in rows}
    if len(freqs) > 1:
        raise ValueError(f"{path.name} holds {len(freqs)} frequencies; export one frequency per file")
    thetas = np.array(sorted({round(r[0], 6) for r in rows}))
    phis = np.array(sorted({round(r[1], 6) for r in rows}))
    grid = np.full((len(thetas), len(phis)), np.nan)
    ti = {v: i for i, v in enumerate(thetas)}
    pj = {v: j for j, v in enumerate(phis)}
    for th, ph, g, _ in rows:
        grid[ti[round(th, 6)], pj[round(ph, 6)]] = g
    if np.isnan(grid).any():
        raise ValueError(f"{path.name}: theta/phi grid is incomplete")
    return {"theta_deg": thetas, "phi_deg": phis, "gain": grid, "frequency_ghz": next(iter(freqs)),
            "expression": expression, "source": str(path)}


def _cut(grid: dict[str, Any], phi_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Full principal cut through broadside: signed angle -180..180 from phi and phi+180."""
    phis = grid["phi_deg"]

    def col(p):
        hits = np.flatnonzero(np.isclose(phis % 360, p % 360, atol=1e-6))
        if len(hits) == 0:
            raise ValueError(f"phi = {p} deg is not an exported cut")
        return grid["gain"][:, hits[0]]

    th = grid["theta_deg"]
    front = col(phi_deg)
    back = col(phi_deg + 180)
    angle = np.concatenate([-th[::-1], th[1:]])
    gain = np.concatenate([back[::-1], front[1:]])
    return angle, gain


def _edges(angle: np.ndarray, gain_db: np.ndarray, peak_index: int, drop_db: float) -> tuple[float | None, float | None]:
    level = gain_db[peak_index] - drop_db

    def walk(step):
        k = peak_index
        while 0 <= k + step < len(gain_db):
            nxt = k + step
            if gain_db[nxt] <= level:
                a0, a1, g0, g1 = angle[k], angle[nxt], gain_db[k], gain_db[nxt]
                return float(a0 + (level - g0) * (a1 - a0) / (g1 - g0)) if g1 != g0 else float(a1)
            k = nxt
        return None

    return walk(-1), walk(+1)


def beam_summary(grid: dict[str, Any], *, e_plane_phi_deg: float = 0.0, h_plane_phi_deg: float = 90.0,
                 back_cone_deg: float = 30.0) -> dict[str, Any]:
    """-3 and -10 dB beamwidths, beam squint and symmetry in E and H planes, and front-to-back ratio.

    Front-to-back uses the broadside gain over the strongest gain within back_cone_deg of
    theta = 180, which is stricter than the single theta = 180 sample.
    """
    th = grid["theta_deg"]
    out: dict[str, Any] = {"frequency_ghz": grid["frequency_ghz"], "planes": {}}
    for name, phi in (("E", e_plane_phi_deg), ("H", h_plane_phi_deg)):
        angle, gain = _cut(grid, phi)
        g_db = _db(gain)
        front = np.flatnonzero(np.abs(angle) <= 90)
        k = int(front[np.argmax(g_db[front])])
        row = {"phi_deg": phi, "peak_angle_deg": float(angle[k]), "peak_db": float(g_db[k])}
        for drop in (3.0, 10.0):
            lo, hi = _edges(angle, g_db, k, drop)
            tag = f"{int(drop)}db"
            row[f"beamwidth_{tag}_deg"] = None if lo is None or hi is None else hi - lo
            # Symmetry: how far the beam centre sits from broadside, and the left/right width ratio.
            if lo is not None and hi is not None:
                row[f"centre_{tag}_deg"] = 0.5 * (lo + hi)
                row[f"asymmetry_{tag}_deg"] = abs(abs(hi) - abs(lo))
        out["planes"][name] = row
    i0 = int(np.argmin(np.abs(th)))
    broadside = float(np.mean(grid["gain"][i0]))
    back = grid["gain"][th >= 180 - back_cone_deg - 1e-9]
    if back.size == 0:
        out["front_to_back_db"] = None
        out["front_to_back_note"] = "theta grid does not reach the back hemisphere"
    else:
        out["front_to_back_db"] = float(_db(broadside) - _db(back.max()))
        out["back_cone_deg"] = back_cone_deg
    e3, h3 = out["planes"]["E"]["beamwidth_3db_deg"], out["planes"]["H"]["beamwidth_3db_deg"]
    out["eh_3db_ratio"] = None if not (e3 and h3) else float(e3 / h3)
    return out


def radiation_efficiency(grid: dict[str, Any], expression_is_realized: bool = False) -> dict[str, Any]:
    """(1/4 pi) integral of gain over the sphere. GainTotal gives radiation efficiency;
    RealizedGainTotal gives total efficiency including port mismatch."""
    th = np.radians(grid["theta_deg"])
    phis = grid["phi_deg"]
    keep = phis < 360 - 1e-6
    if th[0] > 1e-6 or th[-1] < math.pi - 1e-6:
        raise ValueError("Efficiency needs theta from 0 to 180 deg")
    g = grid["gain"][:, keep]
    if not np.allclose(np.diff(phis[keep]), np.diff(phis[keep])[0]):
        raise ValueError("Efficiency integration expects a uniform phi grid")
    per_phi = np.trapezoid(g * np.sin(th)[:, None], th, axis=0)
    value = float(np.sum(per_phi) * (2 * math.pi / keep.sum()) / (4 * math.pi))
    return {"value": value, "kind": "total (includes mismatch)" if expression_is_realized else "radiation"}


def phase_centre_fit(theta_deg, phi_deg, field_phase_rad, frequency_ghz: float, *,
                     max_theta_deg: float = 30.0) -> dict[str, Any]:
    """Least-squares phase centre from the co-polar far-field phase over a cone.

    Model: phase(theta, phi) = phi0 + k (x0 sin(th) cos(ph) + y0 sin(th) sin(ph) + z0 cos(th)).
    Needs the complex field (rE phase); HFSS gain exports carry no phase. Returns the offset
    (x0, y0, z0) in mm from the HFSS coordinate origin and the RMS phase residual.
    """
    th = np.radians(np.asarray(theta_deg, float))
    ph = np.radians(np.asarray(phi_deg, float))
    psi = np.asarray(field_phase_rad, float)
    sel = th <= math.radians(max_theta_deg) + 1e-12
    if sel.sum() < 6:
        raise ValueError("Phase-centre fit needs at least six samples inside the cone")
    th, ph, psi = th[sel], ph[sel], psi[sel]
    # Unwrap against the broadside sample so phase jumps of 2 pi do not bias the fit.
    psi = psi[np.argmin(th)] + np.angle(np.exp(1j * (psi - psi[np.argmin(th)])))
    k = 2 * math.pi * frequency_ghz / C0_MM_GHZ
    a = np.column_stack([np.ones_like(th), k * np.sin(th) * np.cos(ph), k * np.sin(th) * np.sin(ph), k * np.cos(th)])
    coef, *_ = np.linalg.lstsq(a, psi, rcond=None)
    resid = psi - a @ coef
    return {"x0_mm": float(coef[1]), "y0_mm": float(coef[2]), "z0_mm": float(coef[3]),
            "rms_residual_deg": float(np.degrees(np.sqrt(np.mean(resid ** 2)))),
            "cone_deg": max_theta_deg, "samples": int(sel.sum())}


def reflector_efficiencies(feed_grid: dict[str, Any], half_angle_deg: float) -> dict[str, Any]:
    """Spillover and illumination (taper) efficiency of a feed illuminating a focal-point reflector
    or reflectarray that subtends half_angle_deg, with a uniform-phase aperture assumed.

    eta_spill = power inside the cone / total radiated power.
    eta_ap    = cot^2(th0/2) / (4 pi^2) * | integral_0^2pi integral_0^th0 sqrt(D) tan(th/2) dth dph |^2
                (Balanis, Antenna Theory, sec. 15.4; D is feed directivity, i.e. gain normalised
                so that its integral over the sphere is 4 pi).
    eta_illum = eta_ap / eta_spill (taper, phase-uniform aperture assumed).
    A feed with D proportional to sec^4(th/2) inside the cone and zero outside gives 1, 1, 1.
    """
    th = np.radians(feed_grid["theta_deg"])
    phis = feed_grid["phi_deg"]
    keep = phis < 360 - 1e-6
    g = feed_grid["gain"][:, keep]
    dphi = 2 * math.pi / keep.sum()
    th0 = math.radians(half_angle_deg)
    if not 0 < th0 < math.pi / 2:
        raise ValueError("half_angle_deg must be between 0 and 90")
    inside = th <= th0 + 1e-12
    if inside.sum() < 3:
        raise ValueError("Too few theta samples inside the subtended cone")
    total = np.sum(np.trapezoid(g * np.sin(th)[:, None], th, axis=0)) * dphi
    cone = np.sum(np.trapezoid(g[inside] * np.sin(th[inside])[:, None], th[inside], axis=0)) * dphi
    spill = float(cone / total)
    # Aperture efficiency (Balanis eq. 15-63a), split into spillover x illumination.
    t = th[inside]
    directivity = g[inside] * (4 * math.pi / total)
    amp = np.sum(np.trapezoid(np.sqrt(directivity) * np.tan(t / 2)[:, None], t, axis=0)) * dphi
    eta_ap = float((1 / math.tan(th0 / 2)) ** 2 * amp ** 2 / (4 * math.pi ** 2))
    illum = eta_ap / spill if spill > 0 else None
    return {"half_angle_deg": half_angle_deg, "spillover_efficiency": spill,
            "illumination_efficiency": illum, "aperture_efficiency": eta_ap,
            "edge_taper_db": float(_db(np.mean(g[np.argmin(np.abs(th - th0))])) - _db(np.mean(g[0])))}


def scan_active_reflection(s_by_angle: dict[float, np.ndarray], freqs_ghz, band_ghz) -> dict[str, Any]:
    """Drift of the active reflection of a periodic unit cell over incidence angle.

    s_by_angle maps an incidence angle (deg) to the complex reflection of the Floquet/port
    excitation on the same frequency grid, as exported from each scan-angle solve.
    """
    f = np.asarray(freqs_ghz, float)
    sel = (f >= band_ghz[0] - 1e-7) & (f <= band_ghz[1] + 1e-7)
    if not sel.any():
        raise ValueError("No exported samples in the band")
    rows = []
    for angle in sorted(s_by_angle):
        g = np.asarray(s_by_angle[angle])[sel]
        db = 20 * np.log10(np.maximum(np.abs(g), 1e-15))
        k = int(np.argmax(db))
        z = (1 + g) / (1 - g)
        rows.append({"angle_deg": angle, "worst_db": float(db[k]), "worst_ghz": float(f[sel][k]),
                     "z_at_worst": [float(z[k].real), float(z[k].imag)]})
    base = rows[0]["worst_db"]
    return {"band_ghz": list(band_ghz), "angles": rows,
            "max_drift_db": float(max(r["worst_db"] for r in rows) - base),
            "worst_angle_deg": max(rows, key=lambda r: r["worst_db"])["angle_deg"]}


def radiation_brief(csv_path: str | Path, *, e_plane_phi_deg: float = 0.0, h_plane_phi_deg: float = 90.0,
                    reflector_half_angle_deg: float | None = None) -> dict[str, Any]:
    """One compact record for a solved antenna: beams, symmetry, front-to-back, efficiency."""
    total = load_gain_grid(csv_path, "GainTotal")
    out = {"source": str(csv_path), "frequency_ghz": total["frequency_ghz"],
           "beam": beam_summary(total, e_plane_phi_deg=e_plane_phi_deg, h_plane_phi_deg=h_plane_phi_deg)}
    try:
        out["radiation_efficiency"] = radiation_efficiency(total)
    except ValueError as exc:
        out["radiation_efficiency"] = {"value": None, "reason": str(exc)}
    if reflector_half_angle_deg is not None:
        out["reflector"] = reflector_efficiencies(total, reflector_half_angle_deg)
    out["phase_centre"] = {"available": False,
                           "reason": "gain export has no field phase; export rETheta/rEPhi to fit the phase centre"}
    return out
