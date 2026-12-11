"""Replay the seven reviewed chapter 9 interventions on their native frequency grids."""
import numpy as np

from hub.rag.corpus import check_native_runs, path_for
from tools.hfss.hfss_evidence import read_snp


PORT_NAMES = {
    "coupler": ("P1", "P2", "P3", "P4"),
    "divider": ("P1", "P2", "P3"),
    "filter": ("T1", "T2"),
    "matching": ("P1", "P2"),
    "circulator": ("Port1", "Port2", "Port3"),
    "diplexer": ("P1", "P2", "P3"),
    "balun": ("P1", "P2", "P3", "P4"),
}
METRICS = ("low_db", "center_db", "worst_db")
ROUNDOFF_DB = 1e-12


def reflection_trace(run, ports, band):
    f, matrix, names = read_snp(path_for(run["export"]), len(ports))
    if names != dict(enumerate(ports, 1)) or any(v not in f for v in band):
        raise ValueError("Port roles or registered band anchors differ from the native sweep")
    lo, _, hi = band
    f = np.asarray(f)
    inside = (lo <= f) & (f <= hi)
    s = np.asarray(matrix)[inside]
    # At 50 ohm reference, Gamma(100 ohm) = 1/3. Other ports are matched.
    # Retain both transmissions independently, including for the nonreciprocal case.
    gamma = s[:, 0, 0] + s[:, 0, 1] * s[:, 1, 0] / (3 - s[:, 1, 1])
    magnitude = np.abs(gamma)
    if not np.all(np.isfinite(magnitude) & (magnitude > 0)):
        raise ValueError("Cannot compare finite dB readings on this native sweep")
    return f[inside], 20 * np.log10(magnitude)


def replay(card):
    prefix = "ch9-m1-m4-"
    family = card["id"].removeprefix(prefix)
    if card["kind"] != "reviewed_intervention" or card["id"] != prefix + family or family not in PORT_NAMES:
        raise ValueError("Expected a reviewed chapter 9 passive-family intervention")
    d = card["details"]
    check_native_runs(d, 2)
    band = d["band_GHz"]
    baseline = d["baseline"]
    runs = {r["arm"]: r for r in d["native_runs"]}
    if len(runs) != len(d["native_runs"]) or runs["F"]["project"] != d["project"]:
        raise ValueError("Duplicate arm or incorrect registered candidate")
    curves, metrics, evidence = {}, {}, {}
    grid = None
    for arm, run in runs.items():
        f, curve = reflection_trace(run, PORT_NAMES[family], band)
        if grid is not None and not np.array_equal(f, grid):
            raise ValueError("Native in-band grids differ")
        grid = f
        values = np.array([curve[0], curve[f.tolist().index(band[1])], curve.max()])
        stored = d["reflection_dB"][arm]
        if not np.allclose(values, [stored[k] for k in METRICS], atol=1e-9, rtol=0):
            raise ValueError(f"Archived reflection metrics differ for {arm}")
        worst = np.atleast_1d(stored["worst_at_GHz"])
        if any(x not in f or abs(curve[f.tolist().index(x)] - values[2]) > 1e-9 for x in worst):
            raise ValueError(f"Archived worst frequency differs for {arm}")
        curves[arm], metrics[arm] = curve, values
        evidence[arm] = {key: run[key] for key in ("project", "export")}

    candidate = curves["F"]
    control = curves[baseline]
    delta = candidate - control
    peak = int(np.argmax(delta))
    delta_metrics = metrics["F"] - metrics[baseline]
    if not np.allclose(delta_metrics, [d["delta_dB"][k] for k in METRICS], atol=1e-9, rtol=0):
        raise ValueError("Changes differ from the registered F-versus-control comparison")
    dominated_by = {}
    for arm, values in metrics.items():
        dominated_by[arm] = [key for key, other in metrics.items()
                             if np.all(other <= values + ROUNDOFF_DB) and np.any(other < values - ROUNDOFF_DB)]
    return dict(case_id=card["id"], baseline=baseline, candidate="F", conditions=d["controlled_conditions"],
                interpretation=d["interpretation"], route=d["route"], band_GHz=band, evidence=evidence,
                frequency_GHz=grid.tolist(), delta_curve_dB=delta.tolist(),
                decreased_samples=int(np.sum(delta < -ROUNDOFF_DB)), increased_samples=int(np.sum(delta > ROUNDOFF_DB)),
                tied_samples=int(np.sum(abs(delta) <= ROUNDOFF_DB)), delta_metrics_dB=dict(zip(METRICS, delta_metrics.tolist())),
                maximum_signed_change=dict(frequency_GHz=float(grid[peak]), dB=float(delta[peak]),
                                           baseline_abs_gamma=float(10**(control[peak]/20)),
                                           candidate_abs_gamma=float(10**(candidate[peak]/20))),
                three_metric_frontier=[key for key, peers in dominated_by.items() if not peers],
                dominated_by=dominated_by, numerical_tolerance_dB=ROUNDOFF_DB,
                scope="Nominal native readings within one family. Counts refer to exported samples. The three-metric ordering uses reflection only. Physical resolution and device-specific tradeoffs follow the archived interpretation.")
