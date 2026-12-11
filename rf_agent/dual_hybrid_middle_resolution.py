"""Check a fixed power-bias correction using directly solved original and independent mesh pairs."""

from datetime import datetime
from pathlib import Path
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_devices import _read, _loaded
from .dual_hybrid_interstage import resolved_change, validate_load_lines
from .dual_hybrid_three_levels import feed_lengths


def assess(fine, corrected, original):
    details = fine["details"]
    pins = fine["file_sha256"]
    receipt = details["middle_resolution"]
    if receipt not in pins:
        raise ValueError("Missing registered resolution plan")
    q = json.loads(path_for(receipt).read_bytes())["proposal"]
    check = q["mesh_check"]
    v = q["selected"][0]
    target = q["target_power"]
    if check["code"] != v["code"] or corrected["details"]["reference_case"] != original["id"]:
        raise ValueError("Mismatched correction baseline")
    fine_by_parent = {
        json.loads(path_for(r["configuration"]).read_bytes())["parent"]: r
        for r in details["native_runs"]
    }
    (orig,) = [r for r in original["details"]["native_runs"] if r["arm"] == v["reference"]]
    (rev,) = [
        r
        for r in corrected["details"]["native_runs"]
        if json.loads(path_for(r["configuration"]).read_bytes())["code"] == v["code"]
    ]
    parents = [(original, orig), (corrected, rev)]
    if len(fine_by_parent) != 2 or set(fine_by_parent) != {r["arm"] for _, r in parents}:
        raise ValueError("Need independent mesh controls for both B voltages")
    rows = []
    ev = []
    measure = []
    for i, (card, parent) in enumerate(parents):
        metrics = []
        shapes = []
        texts = []
        states = []
        native = []
        for source, r, delta in [
            (card, parent, check["original_delta_s"]),
            (fine, fine_by_parent[parent["arm"]], check["max_delta_s"]),
        ]:
            s, g, f, m, evidence = _read(source, r, 2)
            physical = _loaded(source, r)
            ev.append(evidence)
            conv = require_convergence(path_for(r["convergence"]), target=delta, require_current=True)
            if (
                s["state_b"] != v["new_b_v" if i else "old_b_v"]
                or s["code"] != check["code"]
                or not np.isclose(conv["target"], delta, rtol=0, atol=1e-12)
            ):
                raise ValueError("Wrong bias, command, or adaptive target")
            raw = path_for(r["presolve"]).read_bytes().decode("latin1")
            shape = native_board(raw)
            texts.append(raw)
            shapes.append(shape)
            states.append(physical)
            native.append(r["arm"])
            if source is fine:
                release = json.loads(path_for(r["release"]).read_bytes())
                if (
                    release["inputs"].get(
                        next((k for k in release["inputs"] if Path(k).name == Path(receipt).name), "")
                    )
                    != pins[receipt]
                    or release["decision"].get("selected_action") != "refine_intermediate_mesh"
                    or not release["decision"].get("token")
                    or datetime.fromisoformat(release["proposed_utc"]).timestamp() > g["checked_at"]
                    or g["external_feeds_mm"] != feed_lengths(shape)
                    or g["max_delta_s"] != delta
                ):
                    raise ValueError("Missing released plan or restored feed measurement")
            z = m[:, 1, 0]
            p = abs(z) ** 2
            err = abs(p - target)
            j = int(err.argmax())
            metrics.append(
                dict(
                    center=float(p[100]),
                    center_abs_error=float(err[100]),
                    center_phase_deg=float(np.angle(z[100], deg=True)),
                    band_abs_error=float(err[j]),
                    worst_mhz=round(float(f[j]) * 1000),
                )
            )
        if shapes[0] != shapes[1] or any(
            states[0][k] != states[1][k]
            for k in (
                "control",
                "curve_sha256",
                "sources",
                "fixed",
                "geometry",
                "phase_side_sha256",
                "absorber_side_sha256",
            )
        ):
            raise ValueError("Fine mesh changed hardware")
        validate_load_lines(texts[0], texts[1], 0)
        rows.append(
            dict(
                b_v=v["new_b_v" if i else "old_b_v"],
                standard_arm=native[0],
                tightened_arm=native[1],
                standard=metrics[0],
                tightened=metrics[1],
            )
        )
        measure.append(metrics)
    objectives = {
        label: resolved_change(*[measure[0][j][key] - measure[1][j][key] for j in (0, 1)])
        for label, key in [("center", "center_abs_error"), ("band", "band_abs_error")]
    }
    return dict(
        case_id=fine["id"],
        rows=rows,
        evidence=ev,
        observed=dict(code=check["code"], target_power=target, objectives=objectives),
    )
