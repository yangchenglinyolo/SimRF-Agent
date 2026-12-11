"""Choose common direct-solve frequencies from native high-state minima on matched mesh controls."""

import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import network
from tools.hfss.hfss_evidence import read_snp, require_passive_reciprocal, require_convergence
from .dual_hybrid_devices import _read
from .dual_hybrid_interstage import native_metrics


def propose(case, controls):
    if "spacing_opposite" not in case["details"] or "spacing_resolution" not in controls["details"]:
        raise ValueError("Need the two completed, paired-mesh spacing experiments")
    rows = []
    refs = []
    seen = set()
    for card in (controls, case):
        for r in card["details"]["native_runs"]:
            state = json.loads(path_for(r["configuration"]).read_bytes())
            if state.get("max_delta_s") != 0.01 or state["state_b"] != 6 or state["state_a"] != 12:
                continue
            _, gate, f, s, ev = _read(card, r, 2)
            length = gate.get("stage_spacing_readback_mm", gate["interconnect_mm"])
            if length in seen:
                raise ValueError("Ambiguous same-geometry mesh control")
            seen.add(length)
            metric = native_metrics(f, s)
            rows.append(
                dict(
                    arm=r["arm"],
                    spacing_mm=length,
                    minimum_mhz=round(1000 * metric["floor_ghz"]),
                    minimum_power=metric["floor"],
                    center_power=metric["center"],
                )
            )
            refs.append(ev)
    if len(rows) != 3 or sorted(round(x, 1) for x in seen) != [7.9, 8.0, 8.1]:
        raise ValueError("Expected three independently verified high-state geometries")
    rows.sort(key=lambda r: r["spacing_mm"])
    focus = rows[-1]["minimum_mhz"]
    frequency = sorted(
        {3100, 3500, 3900, *[r["minimum_mhz"] + offset for r in rows for offset in (-12, -4, 0, 4, 12)]}
    )
    return dict(
        case_id=case["id"],
        evidence=refs,
        observed=dict(interpolated_high=rows),
        proposal=dict(
            test="frozen_mesh_discrete",
            frequency_mhz=frequency,
            focus_mhz=focus,
            field_mhz=[focus, 3900],
            arms=[r["arm"] for r in rows],
            excitation_w=[1, 0],
            match_ohm=50,
            sidebands_mhz=[-4, 4],
            comparison="At matched frequencies measure direct and interpolated transmission and reflection. Check whether each former local minimum is lower than both immediate sampled neighbors. Reuse the archived adaptive mesh and retain intact RLC sheets.",
        ),
    )


def compare_sweeps(parent, points, frequencies, minimum):
    f, s = network(parent, 2)
    fp, sp, ports = read_snp(points, 2)
    fp = np.asarray(fp)
    sp = np.asarray(sp)
    if ports != {1: "P1", 2: "P2"}:
        raise ValueError(ports)
    require_passive_reciprocal(sp)
    np.testing.assert_allclose(fp * 1000, frequencies, rtol=0, atol=1e-6)
    target = np.searchsorted(np.rint(f * 1000).astype(int), frequencies)
    if np.any(target == len(f)) or sorted(set(frequencies)) != list(frequencies):
        raise ValueError("Direct sweep contains an unmatched or unordered frequency")
    np.testing.assert_array_equal(np.rint(f[target] * 1000), frequencies)
    result = []
    for i, k in enumerate(target):
        old, new = s[k], sp[i]
        out = dict(
            mhz=frequencies[i],
            interpolated=float(abs(old[1, 0]) ** 2),
            discrete=float(abs(new[1, 0]) ** 2),
            old_reflected=float(abs(old[0, 0]) ** 2),
            new_reflected=float(abs(new[0, 0]) ** 2),
            worst_complex_delta=float(np.max(abs(old - new))),
        )
        result.append(out)
    lookup = {r["mhz"]: r for r in result}

    def depth(name):
        left, mid, right = (lookup[minimum + x][name] for x in (-4, 0, 4))
        return dict(
            below_both=mid < min(left, right),
            left_minus_mid=left - mid,
            right_minus_mid=right - mid,
            mean_shoulders_minus_mid=(left + right) / 2 - mid,
        )

    return result, dict(interpolated=depth("interpolated"), discrete=depth("discrete"))


def assess(case):
    details = case["details"]
    pins = case["file_sha256"]
    manifest = details["point_audit"]
    if manifest not in pins:
        raise ValueError("Discrete sweep has no registered plan")
    record = json.loads(path_for(manifest).read_bytes())
    plan = record["proposal"]
    expected = {r["arm"]: r for r in record["observed"]["interpolated_high"]}
    runs = details["native_runs"]
    if {r["arm"] for r in runs} != set(plan["arms"]) or len(runs) != len(expected):
        raise ValueError("Missing direct geometry control")
    observed = []
    evidence = []
    for run in runs:
        arm = run["arm"]
        fields = (
            "project",
            "parent_project",
            "export",
            "parent_export",
            "convergence",
            "profile",
            "before",
            "after",
            "release",
            "gate",
            "presolve",
            "mesh",
            "log",
        )
        if any(run[k] not in pins for k in fields):
            raise ValueError("Unpinned source in direct sweep")
        release, gate, session = [
            json.loads(path_for(run[k]).read_bytes()) for k in ("release", "gate", "log")
        ]
        if (
            not gate["passed"]
            or session["errors"]
            or not release["released_at"]
            <= gate["checked_at"]
            <= session["solve_start"]
            <= session["solve_end"]
            or release["mesh_sha256"] != gate["adaptive_mesh_sha256"]
            or session["mesh_sha256"] != pins[run["mesh"]]
            or release["mesh_sha256"] != pins[run["mesh"]]
            or gate["presolve_sha256"] != pins[run["presolve"]]
            or release["parent_sha256"] != pins[run["parent_project"]]
            or session["final_sha256"] != pins[run["project"]]
            or pins[manifest] not in release["inputs"].values()
            or release["frequency_mhz"] != plan["frequency_mhz"]
            or len(gate["resolved_load_lines"]) != 8
            or sorted(gate["ports"]) != ["P1", "P2"]
        ):
            raise ValueError("Discrete readback or original mesh verification failed")
        for line in gate["resolved_load_lines"].values():
            if (
                len(line["world_mm"]) != 6
                or line["face"] <= 0
                or not np.allclose(line["world_mm"], line["original_mm"], rtol=0, atol=1e-7)
            ):
                raise ValueError("Intact current line differs")
        profile = path_for(run["profile"]).read_text(errors="replace")
        if "Discrete HFSS Frequency Sweep" not in profile or "Normal Completion" not in profile:
            raise ValueError("No discrete solve in native solver profile")
        require_convergence(path_for(run["convergence"]), target=0.01, require_current=True)
        f, base = network(path_for(run["parent_export"]), 2)
        deltas = []
        for k in ("before", "after"):
            f0, s = network(path_for(run[k]), 2)
            if not np.array_equal(f, f0):
                raise ValueError("Cached original frequency grid differs")
            deltas.append(float(np.max(abs(base - s))))
        if max(deltas) > 1e-10:
            raise ValueError("Original S matrix changed when adding a discrete sweep")
        info = expected[arm]
        rows, shoulders = compare_sweeps(
            path_for(run["parent_export"]),
            path_for(run["export"]),
            plan["frequency_mhz"],
            info["minimum_mhz"],
        )
        observed.append(
            dict(
                arm=arm,
                spacing_mm=info["spacing_mm"],
                original_floor_mhz=info["minimum_mhz"],
                rows=rows,
                shoulders=shoulders,
                mesh_sha256=pins[run["mesh"]],
                cached_matrix_max_change=max(deltas),
            )
        )
        evidence.append({k: run[k] for k in fields})
    # Adapt independently at the suspect frequency before assigning a geometry-wide physical cause.
    focus = plan["focus_mhz"]
    wider = sorted(set(plan["frequency_mhz"]) | set(range(focus - 24, focus + 37, 4)))
    return dict(
        case_id=case["id"],
        observed=dict(states=observed, focus_mhz=focus),
        evidence=evidence,
        proposal=dict(
            test="independent_frequency_mesh",
            adapt_mhz=focus,
            frequency_mhz=wider,
            arms=plan["arms"],
            max_delta_s=0.01,
            minimum_converged_passes=2,
            field_mhz=plan["field_mhz"],
        ),
    )


def direct_matrix(path, expected_mhz):
    frequencies, matrix, ports = read_snp(path, 2)
    if ports != {1: "P1", 2: "P2"} or sorted(set(expected_mhz)) != list(expected_mhz):
        raise ValueError("Direct comparison requires a unique, ordered grid and matched P1/P2")
    np.testing.assert_allclose(np.asarray(frequencies) * 1000, expected_mhz, rtol=0, atol=1e-6)
    matrix = np.asarray(matrix)
    require_passive_reciprocal(matrix)
    return matrix


def direct_power_samples(path, expected_mhz):
    matrix = direct_matrix(path, expected_mhz)
    return {f: float(abs(s[1, 0]) ** 2) for f, s in zip(expected_mhz, matrix)}


def local_shoulders(curve, center, step=4):
    left = curve[center - step] - curve[center]
    right = curve[center + step] - curve[center]
    return dict(left_minus_mid=left, right_minus_mid=right, below_both=min(left, right) > 0)


def assess_independent(case, original):
    details = case["details"]
    pins = case["file_sha256"]
    source = details["frequency_mesh"]
    earlier = assess(original)
    plan = earlier["proposal"]
    receipt = json.loads(path_for(source).read_bytes())
    if source not in pins or receipt["proposal"] != plan or receipt["case_id"] != original["id"]:
        raise ValueError("Independent mesh does not match the registered direct-sweep plan")
    originals = {r["arm"]: r for r in original["details"]["native_runs"]}
    states = {r["arm"]: r for r in earlier["observed"]["states"]}
    runs = details["native_runs"]
    if len(runs) != len(states) or {r["arm"] for r in runs} != set(states):
        raise ValueError("Missing paired adaptive frequency control")
    results = []
    evidence = []
    for run in runs:
        arm = run["arm"]
        previous = originals[arm]
        state = states[arm]
        artifacts = (
            "project",
            "export",
            "readback",
            "presolve",
            "profile",
            "convergence",
            "log",
            "release",
            "mesh",
        )
        if any(run[k] not in pins for k in artifacts):
            raise ValueError("Incomplete independent solve receipt")
        release, gate, session = [
            json.loads(path_for(run[k]).read_bytes()) for k in ("release", "readback", "log")
        ]
        if (
            not gate["pass"]
            or session["errors"]
            or gate["adapt_mhz"] != plan["adapt_mhz"]
            or release["frequency_mhz"] != plan["frequency_mhz"]
            or gate["frequency_mhz"] != plan["frequency_mhz"]
            or release["parent_sha256"] != original["file_sha256"][previous["parent_project"]]
            or pins[run["mesh"]] == state["mesh_sha256"]
            or gate["presolve_sha256"] != pins[run["presolve"]]
            or session["final_sha256"] != pins[run["project"]]
            or pins[source] not in release["inputs"].values()
            or not release["released_at"]
            <= gate["checked_at"]
            <= session["solve_start"]
            <= session["solve_end"]
        ):
            raise ValueError(
                "Original geometry, chronological release or independent mesh verification failed"
            )
        old_gate = json.loads(path_for(previous["gate"]).read_bytes())
        if (
            gate["boundaries"] != old_gate["boundaries"]
            or gate["resolved_load_lines"] != old_gate["resolved_load_lines"]
        ):
            raise ValueError("Geometry assignments changed between meshes")
        profile = path_for(run["profile"]).read_text(errors="replace")
        if "Discrete HFSS Frequency Sweep" not in profile or "Normal Completion" not in profile:
            raise ValueError("Missing direct sweep on independent mesh")
        require_convergence(
            path_for(run["convergence"]), target=plan["max_delta_s"], require_current=True
        )
        curve = direct_power_samples(path_for(run["export"]), plan["frequency_mhz"])
        old = {r["mhz"]: r["discrete"] for r in state["rows"]}
        minimum = state["original_floor_mhz"]
        focus = plan["adapt_mhz"]
        shared = sorted(old)
        shoulders = [local_shoulders(c, minimum) for c in (old, curve)]
        results.append(
            dict(
                arm=arm,
                spacing_mm=state["spacing_mm"],
                original_floor_mhz=minimum,
                old_shoulders=shoulders[0],
                new_shoulders=shoulders[1],
                minimum_on_both_meshes=all(s["below_both"] for s in shoulders),
                original_mesh_focus=old[focus],
                independent_mesh_focus=curve[focus],
                original_mesh_minimum_mhz=min(shared, key=old.get),
                new_mesh_minimum_common_mhz=min(shared, key=curve.get),
                new_mesh_minimum_sampled_mhz=min(curve, key=curve.get),
                common_grid_max_power_change=max(abs(curve[f] - old[f]) for f in old),
                rows=[dict(mhz=f, independent_power=curve[f], original_power=old.get(f)) for f in curve],
            )
        )
        evidence.append(
            dict(
                arm=arm,
                original_project=previous["project"],
                original_export=previous["export"],
                **{k: run[k] for k in artifacts},
            )
        )
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            states=results,
            adapt_mhz=plan["adapt_mhz"],
            scope="Matched two-port high-state transmission on the sampled frequencies only",
        ),
    )
