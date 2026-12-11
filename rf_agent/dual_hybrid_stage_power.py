"""Locate the width interaction in the two absorber readouts, tracking substitution error."""

import json
import re
from pathlib import Path

import numpy as np

from hub.rag.corpus import path_for
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_devices import _read
from .dual_hybrid_linewidth import stage_copper, stage_loaded_feedback
from .dual_hybrid_power import from_case as verify_readouts

CORNERS = ((1.7, 1.7), (1.5, 1.7), (1.7, 1.5), (1.5, 1.5))


def interaction(values):
    if set(values) != set(CORNERS):
        raise ValueError("Need four distinct registered linewidth combinations")
    base, a, b, both = (values[k] for k in CORNERS)
    return (both - b) - (a - base)


def power_channels(probe, intact):
    reflected, transmitted, upper, lower = abs(probe[:, :, 0].T) ** 2
    direct_r, direct_t = abs(intact[:, :, 0].T) ** 2
    other = 1 - reflected - transmitted - upper - lower
    shift = (direct_r - reflected) + (direct_t - transmitted)
    return dict(
        direct_t=direct_t,
        direct_r=direct_r,
        direct_residual=1 - direct_r - direct_t,
        probe_t=transmitted,
        probe_r=reflected,
        upper=upper,
        lower=lower,
        pair=upper + lower,
        other=other,
        shift=shift,
        t_shift=transmitted - direct_t,
        r_shift=reflected - direct_r,
    )


def read_lines(raw, name, tokens):
    block = raw.rsplit("$begin '" + name + "'", 1)[-1].split("$end '" + name + "'", 1)[0]
    points = re.findall(r"[XYZ]Position='([-+.\deE]+)(?:mm)?'", block)
    if len(points) != 6 or not all(t in block for t in tokens):
        raise ValueError("Invalid line or boundary for " + name)
    return tuple(round(float(v), 9) for v in points)


def feedback(case, controls):
    details = case["details"]
    pins = case["file_sha256"]
    form = details["stage_absorber_study"]
    if form not in pins:
        raise ValueError("Missing preregistered ADS controls")
    rows = json.loads(path_for(form).read_bytes())
    corners = {tuple(row["widths"]): row for row in rows}
    if (
        len(rows) != 4
        or set(corners) != set(CORNERS)
        or any(
            pins.get(row["dataset"]) != row["ds_sha256"] or row["netlist"] not in pins for row in rows
        )
    ):
        raise ValueError("Incomplete four-corner ADS sources")
    original = stage_loaded_feedback(controls)
    readouts = verify_readouts(case, [controls])
    direct = {r["arm"]: r for r in controls["details"]["native_runs"]}
    runs = {r["arm"]: r for r in details["native_runs"]}
    if set(runs) not in ({corners[CORNERS[0]]["arm"]}, {r["arm"] for r in rows}):
        raise ValueError("Incomplete measured factorial")
    data = {}
    evidence = readouts["evidence"]
    for widths, row in corners.items():
        parent = direct[row["parent"]]
        source, _, f, s2, ev = _read(controls, parent, 2)

        def raw(run):
            return (
                Path(path_for(run["project"]))
                .with_name("presolve.aedt")
                .read_text("ascii", errors="replace")
            )

        if (source["state_a"], source["state_b"]) != (12, 6) or stage_copper(parent["project"])[
            0
        ] != list(widths):
            raise ValueError("Wrong parent control or geometry")
        if row["arm"] not in runs:
            evidence.append(ev)
            continue
        probe = runs[row["arm"]]
        state, gate, fp, s4, _ = _read(case, probe, 4)
        if state["parent"] != row["parent"] or not np.array_equal(f, fp):
            raise ValueError("Mismatched parent or sweep")
        before, after = raw(parent), raw(probe)
        if native_board(before) != native_board(after):
            raise ValueError("Copper or external port planes changed")
        for j in (0, 1):
            line = read_lines(before, "LoadR" + str(j), ("BoundType='Lumped RLC'", "Resistance='50ohm'"))
            port = read_lines(
                after,
                "P" + str(3 + j),
                ("BoundType='Lumped Port'", "RenormImp='50ohm'", "DoDeembed=false", "UseIntLine=true"),
            )
            if line != port or min(gate["contact_faces"]["LoadR" + str(j)]) <= 0:
                raise ValueError("Absorber terminal or metal contact changed")
        if row["key"] != "ap_base":
            token = Path(probe["project"]).with_name("release.json").as_posix()
            hashes = json.loads(path_for(token).read_bytes())["inputs"].values()
            if not {row["ds_sha256"], pins[details["proposal_record"]]} <= set(hashes):
                raise ValueError("Missing preregistration or stage-specific ADS dataset")
        data[widths] = power_channels(s4, s2)
    plan = dict(
        test="stage_absorber_power",
        frequency_ghz=3.9,
        control_v=[12.0, 6.0],
        variants=[corners[w] for w in CORNERS[1:]],
        baseline=corners[CORNERS[0]]["arm"],
        observable="Upper and lower power contrasts, unassigned power and signed substitution change compared with the intact direct residual.",
    )
    result = dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(reference=original["case_id"]),
        proposal=plan,
    )
    if len(data) != 4:
        return result
    contrasts = {name: interaction({w: v[name] for w, v in data.items()}) for name in data[CORNERS[0]]}
    np.testing.assert_allclose(
        contrasts["direct_residual"],
        contrasts["pair"] + contrasts["other"] - contrasts["shift"],
        atol=2e-14,
        rtol=0,
    )
    resolution = sum(abs(v["shift"]) for v in data.values())
    indices = [0, int(np.argmin(abs(f - 3.5))), len(f) - 1]
    result["observed"].update(
        widths=[
            dict(
                arm=corners[w]["arm"],
                parent=corners[w]["parent"],
                widths=list(w),
                reference_rows=[
                    dict(frequency_ghz=float(f[i]), **{k: float(a[i]) for k, a in data[w].items()})
                    for i in indices
                ],
                max_abs_shift=float(abs(data[w]["shift"]).max()),
            )
            for w in CORNERS
        ],
        frequency_ghz=f.tolist(),
        interactions={k: v.tolist() for k, v in contrasts.items()},
        external_sensitivity=resolution.tolist(),
        interpretation="Direct and substituted sheets have independent meshes. Sum of absolute external residual shifts is a sensitivity indicator, not an uncertainty bound on intact resistor dissipation.",
    )
    result["proposal"] = None
    return result
