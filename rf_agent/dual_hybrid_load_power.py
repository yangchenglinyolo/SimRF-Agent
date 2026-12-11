"""Use fixed-state power deficits to select intact-field and matched-load readout comparisons."""
import numpy as np


def propose(case, signals):
    observed = signals["observed"]
    focus = sorted(set(observed["interpolated_minimum_mhz"] + observed["direct_minimum_mhz"]))
    rows = [row for row in observed["rows"] if row["mhz"] in focus]
    if not rows or any(
        row[mode] >= 0 or row["channels"][mode]["residual_contribution"] >= 0
        or abs(row["channels"][mode]["residual_contribution"]) <= abs(row["channels"][mode]["reflection_contribution"])
        for row in rows for mode in ("original", "trial")
    ):
        raise ValueError("The residual-power channel does not dominate both reversed orders")
    runs = case["details"]["native_runs"]
    if {(r["mode"], r["level"]) for r in runs} != {(m, l) for m in ("original","trial") for l in ("middle","high")}:
        raise ValueError("Missing intact board controls")
    return dict(case_id=case["id"], evidence=signals["evidence"], observed=dict(limiting_rows=rows),
        proposal=dict(test="compare_intact_and_matched_resistor_readouts", focus_mhz=focus, frequency_mhz=observed["selection"],
        adapt_mhz=3316, match_ohm=50, incident_w=1, code=119,
        states=[dict(arm=r["arm"],level=r["level"],mode=r["mode"],reference_sha256=case["file_sha256"][r["export"]]) for r in runs],
        criterion="Compare same-terminal S4P matched powers with two intact sheet voltages on three paths. Quantify the external complex-matrix substitution error, high-minus-middle channel differences and intact residual; distinguish diagnostic powers from original resistor loss."))
