"""Verify a denser discrete sweep against the original point solutions and unchanged adaptive meshes."""

import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_order_direct import assess as direct_baseline
from .dual_hybrid_point_audit import direct_matrix


def assess(case, parent):
    c = case["details"]
    pins = case["file_sha256"]
    source = c["order_cross"]
    if source not in pins:
        raise ValueError("Unpinned crossing record")
    rec = json.loads(path_for(source).read_bytes())
    if rec["case_id"] != parent["id"]:
        raise ValueError("Wrong independent reference")
    base = direct_baseline(parent)["observed"]
    lower, upper = rec["coarse_bracket"]
    if [lower, upper] not in base["crossing_brackets_mhz"]:
        raise ValueError("Not a directly observed bracket")
    points = list(range(lower, upper + 1, 4))
    if rec["mhz"] != points or points[-1] != upper:
        raise ValueError("Incomplete 4 MHz grid")
    old = {r["arm"]: r for r in parent["details"]["native_runs"]}
    runs = c["native_runs"]
    if [r["level"] for r in runs] != ["middle", "high"]:
        raise ValueError("Need both original voltage levels")
    powers = []
    ev = []
    for r in runs:
        p = old[r["arm"]]
        if p["level"] != r["level"] or any(
            r[k] not in pins
            for k in (
                "before",
                "after",
                "convergence",
                "export",
                "log",
                "profile",
                "project",
                "presolve",
                "readback",
                "release",
            )
        ):
            raise ValueError("Missing direct control")
        rel, g, log = [json.loads(path_for(r[k]).read_bytes()) for k in ("release", "readback", "log")]
        if (
            not g["passed"]
            or log["errors"]
            or not rel["released_at"] <= g["checked_at"] <= log["solve_start"] <= log["solve_end"]
            or pins[r["project"]] != log["final_sha256"]
            or pins[r["presolve"]] != g["presolve_sha256"]
            or not rel["decision"].get("token")
            or rel["decision"].get("selected_action") != "measure_recovery_bracket"
            or rel["parent_sha256"] != parent["file_sha256"][p["project"]]
            or rel["mesh_sha256"] != parent["file_sha256"][p["mesh"]]
            or log["mesh"] != g["mesh"]
            or log["mesh"] != rel["mesh_sha256"]
            or g["mhz"] != points
        ):
            raise ValueError("Refinement modified the independent mesh or source")
        require_convergence(path_for(r["convergence"]), target=0.01, require_current=True)
        if "Discrete HFSS Frequency Sweep" not in path_for(r["profile"]).read_text(errors="replace"):
            raise ValueError("Incomplete direct refinement")
        oldpoints = [x["mhz"] for x in base["rows"]]
        original = direct_matrix(path_for(p["export"]), oldpoints)
        for tag in ("before", "after"):
            np.testing.assert_allclose(
                direct_matrix(path_for(r[tag]), oldpoints), original, rtol=0, atol=1e-12
            )
        matrix = direct_matrix(path_for(r["export"]), points)
        np.testing.assert_allclose(
            matrix[[0, -1]],
            original[[oldpoints.index(lower), oldpoints.index(upper)]],
            rtol=0,
            atol=1e-6,
        )
        powers.append(abs(matrix[:, 1, 0]) ** 2)
        ev.append(
            {
                k: r[k]
                for k in ("arm", "project", "export", "readback", "release", "convergence", "profile")
            }
        )
    difference = powers[1] - powers[0]
    np.testing.assert_allclose(difference, rec["margin"], rtol=0, atol=1e-12)
    brackets = [
        [a, b]
        for a, b, prev, nex in zip(points, points[1:], difference, difference[1:])
        if (prev > 0) != (nex > 0)
    ]
    if brackets != rec["crossings"]:
        raise ValueError("Crossing bracket differs from archived mesh")
    return dict(
        case_id=case["id"],
        evidence=ev,
        observed=dict(
            points=len(points),
            coarse_bracket=rec["coarse_bracket"],
            crossings=brackets,
            frequency_mhz=points,
            margin=difference.tolist(),
        ),
    )
