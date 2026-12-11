"""Compare the two B-arm widths on the same independent, directly solved frequency grid."""

import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_input_match import external_metrics
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_interstage import same_observations
from .dual_hybrid_transverse import assess as assess_width
from .dual_hybrid_devices import _read
from .dual_hybrid_interstage import resolved_change


def audit_limiting_points(case):
    """Compare power channels at identical physical frequencies on both linewidths and both meshes."""
    result = assess_width(case)
    states = result["observed"]["states"]
    runs = {r["arm"]: r for r in case["details"]["native_runs"]}
    records = []
    comparisons = []
    for code in sorted({s["code"] for s in states}):
        pairs = sorted((s for s in states if s["code"] == code), key=lambda s: -s["delta_s"])
        if [s["delta_s"] for s in pairs] != [0.02, 0.01]:
            raise ValueError("Need both registered adaptive tolerances")
        metric = "floor_ghz" if code == 125 else "low_error_ghz"
        points = sorted(
            {3100, 3500, 3900} | {round(s[k][metric] * 1000) for s in pairs for k in ("base", "trial")}
        )
        deltas = []
        for pair in pairs:
            measured = []
            for key in ("parent", "arm"):
                name = pair[key]
                _, _, freq, matrix, _ = _read(case, runs[name], 2)
                indices = [int(np.argmin(abs(freq - mhz / 1000))) for mhz in points]
                np.testing.assert_allclose(freq[indices], np.asarray(points) / 1000, rtol=0, atol=1e-9)
                samples = external_metrics(freq, matrix, indices)["references"]
                for sample in samples:
                    sample["residual"] = 1 - sample["output"] - sample["reflected"]
                measured.append(samples)
            changes = []
            for mhz, before, after in zip(points, *measured, strict=True):
                change = {k: after[k] - before[k] for k in ("output", "reflected", "residual")}
                if abs(sum(change.values())) > 1e-12:
                    raise ValueError("Unbalanced external power difference")
                changes.append(change)
                records.append(
                    dict(
                        code=code,
                        mhz=mhz,
                        delta_s=pair["delta_s"],
                        base=pair["parent"],
                        trial=pair["arm"],
                        before=before,
                        after=after,
                        change=change,
                    )
                )
            deltas.append(changes)
        for mhz, regular, fine in zip(points, *deltas, strict=True):
            channels = {}
            for key in regular:
                estimate = resolved_change(regular[key], fine[key])
                estimate["direction"] = {
                    "improved": "increased",
                    "worsened": "decreased",
                    "unresolved": "unresolved",
                }[estimate["direction"]]
                channels[key] = estimate
            comparisons.append(dict(code=code, mhz=mhz, channels=channels))
    return dict(
        case_id=case["id"],
        evidence=result["evidence"],
        observed=dict(
            rows=records,
            comparisons=comparisons,
            width_mm=result["observed"]["width_mm"],
            convention="P1 incident power unity, P2 matched. Residual includes all power absent from the two external ports. Positive channel change means an increase.",
        ),
    )


def assess(case, widths, reference):
    cfg = case["details"]
    receipt = cfg["width_discrete"]
    receipt_digest = case["file_sha256"][receipt]
    initial = json.loads(path_for(receipt).read_bytes())
    repeated = audit_limiting_points(widths)
    if (
        not same_observations(repeated["observed"], initial["observed"])
        or initial["case_id"] != widths["id"]
    ):
        raise ValueError("The original width comparison changed")
    series = [s for s in initial["observed"]["rows"] if s["code"] == 125 and s["delta_s"] == 0.01]
    mother = {r["arm"]: r for r in widths["details"]["native_runs"]}
    (old_name,) = {s["base"] for s in series}
    (new_name,) = {s["trial"] for s in series}
    (original,) = [r for r in reference["details"]["native_runs"] if r["arm"] == old_name]
    (candidate,) = cfg["native_runs"]
    if candidate["arm"] != new_name:
        raise ValueError("The independent mesh was built on another board")
    evidence = []
    samples = []
    settings = []
    lines = []
    for card, run in ((reference, original), (case, candidate)):
        pins = card["file_sha256"]
        arm = run["arm"]
        names = (
            "project",
            "export",
            "presolve",
            "release",
            "log",
            "readback",
            "profile",
            "convergence",
            "mesh",
        )
        if any(run[k] not in pins for k in names):
            raise ValueError("Missing registered direct-sweep evidence")
        release, gate, log = [
            json.loads(path_for(run[k]).read_bytes()) for k in ("release", "readback", "log")
        ]
        mhz = gate["frequency_mhz"]
        settings.append((release["adapt_mhz"], mhz, release["field_mhz"], release["sweep"]))
        if (
            gate["ports"] != ["P1", "P2"]
            or not gate["pass"]
            or log["errors"]
            or not release["released_at"] <= gate["checked_at"] <= log["solve_start"] <= log["solve_end"]
            or gate["frequency_mhz"] != release["frequency_mhz"]
            or gate["adapt_mhz"] != release["adapt_mhz"]
            or release["parent_sha256"] != widths["file_sha256"][mother[arm]["project"]]
            or gate["presolve_sha256"] != pins[run["presolve"]]
            or log["final_sha256"] != pins[run["project"]]
        ):
            raise ValueError("Wrong direct-solve parent, grid, or session chronology")
        if card is case and (
            receipt_digest not in release["inputs"].values()
            or release["decision"].get("selected_action") != "width_discrete_control"
            or not release["decision"].get("token")
        ):
            raise ValueError("Missing pre-solve M4 release")
        src = native_board(path_for(mother[arm]["presolve"]).read_bytes().decode("latin1"))
        current = native_board(path_for(run["presolve"]).read_bytes().decode("latin1"))
        if src != current:
            raise ValueError("Copper or port position changed at independent adaptation")
        lines.append({k: v["world_mm"] for k, v in gate["resolved_load_lines"].items()})
        conv = require_convergence(path_for(run["convergence"]), target=0.01, require_current=True)
        profile = path_for(run["profile"]).read_text(errors="replace")
        if (
            conv["target"] != 0.01
            or "Discrete HFSS Frequency Sweep" not in profile
            or "Normal Completion" not in profile
        ):
            raise ValueError("Incomplete independent point solve")
        mat = direct_matrix(path_for(run["export"]), mhz)
        samples.append(external_metrics(np.asarray(mhz) / 1000, mat, range(len(mhz)))["references"])
        evidence.append({k: run[k] for k in names})
    if settings[0] != settings[1] or len(lines[0]) != 8 or lines[0] != lines[1]:
        raise ValueError("Different point-solve settings or load directions")
    comparison = {v["mhz"]: v for v in initial["observed"]["comparisons"] if v["code"] == 125}
    rows = []
    for mhz, before, after in zip(settings[0][1], *samples, strict=True):
        for v in (before, after):
            v["residual"] = 1 - v["output"] - v["reflected"]
        change = {k: after[k] - before[k] for k in ("output", "reflected", "residual")}
        repeated_sign = {}
        if mhz in comparison:
            for k, v in change.items():
                earlier = comparison[mhz]["channels"][k]
                repeated_sign[k] = earlier["resolved"] and earlier["tightened"] * v > 0
        rows.append(
            dict(mhz=mhz, before=before, after=after, change=change, same_direction=repeated_sign)
        )
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            base=old_name,
            trial=new_name,
            adapt_mhz=settings[0][0],
            points=len(rows),
            rows=rows,
            scope="Signs at individual direct samples. Full-band extrema remain those of the separate 201-point studies.",
        ),
    )
