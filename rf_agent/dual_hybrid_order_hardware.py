"""Verify a physical B shunt-inductance change against the complete and point-sampled native controls."""

import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_devices import _read, _loaded
from .dual_hybrid_absorber_l import native_board, sheet_inductance
from .dual_hybrid_interstage import validate_load_lines, resolved_change
from .dual_hybrid_order_audit import channels
from .dual_hybrid_order_direct import assess as baseline, score
from .dual_hybrid_point_audit import direct_matrix


def read(p):
    return json.loads(path_for(p).read_bytes())


def accepted_power_split(middle, high):
    """Split the product T = (1-R) * eta symmetrically between its two measured factors."""
    a, b = (1 - p["reflected"] for p in (middle, high))
    if min(a, b) <= 1e-12:
        return None
    e, f = middle["output"] / a, high["output"] / b
    acceptance = (b - a) * (e + f) / 2
    efficiency = (f - e) * (a + b) / 2
    if not np.isclose(acceptance + efficiency, high["output"] - middle["output"], rtol=0, atol=1e-12):
        raise ValueError("Accepted-power decomposition failed")
    return dict(
        acceptance_term=acceptance, efficiency_term=efficiency, middle_efficiency=e, high_efficiency=f
    )


def assess(case, reference):
    cfg = case["details"]
    pins = case["file_sha256"]
    receipt = cfg["order_hardware"]
    q = read(receipt)["proposal"]
    old = baseline(reference)
    if q != old["proposal"] or q["test"] != "one_absorber_inductance":
        raise ValueError("Hardware is not the selected physical trial")
    control = {r["arm"]: r for r in reference["details"]["native_runs"]}
    runs = {r["level"]: r for r in cfg["native_runs"]}
    zold = []
    znew = []
    dold = []
    dnew = []
    evidence = []
    for item in q["arms"]:
        level = item["level"]
        parent = control[item["arm"]]
        r = runs[level]
        name = r["arm"]
        if (
            r["parent"] != item["arm"]
            or len(runs) != 3
            or any(p not in pins for k, p in r.items() if k.startswith(("direct_", "parent_")))
        ):
            raise ValueError("Missing state control or direct evidence")
        state, gate, f, m, ev = _read(case, r, 2)
        _loaded(case, r)
        before = read(r["parent_configuration"])
        g0 = read(r["parent_readback"])
        rel = read(r["release"])
        changed = {
            "parent",
            "design",
            "lb_nh",
            "ads_cell",
            "proposal_file",
            "reference_lb_nh",
            "effective_lb_nh",
        }
        if (
            any(state[k] != v for k, v in before.items() if k not in changed)
            or state["parent"] != item["arm"]
            or state["lb_nh"] != q["inductance_nh"]
            or state["reference_lb_nh"] != q["reference_nh"]
            or before["state_b"] != item["b_v"]
            or before["code"] != q["code"]
            or not rel["decision"].get("token")
            or rel["decision"].get("selected_action") != "change_absorber_inductance"
            or pins[receipt] not in rel["inputs"].values()
            or rel["released_at"] > gate["checked_at"]
            or gate["physical_lb_nh"] != q["inductance_nh"]
            or gate["physical_la2_nh"] != g0["physical_la2_nh"]
            or gate["source_sha256"] != g0["source_sha256"]
        ):
            raise ValueError("Changed control or absence of M4 release")
        loads = {x[0]: x for x in g0["loads"]}
        after = {x[0]: x for x in gate["loads"]}
        if len(loads) != 8 or set(loads) != set(after):
            raise ValueError("Unexpected load count")
        for tag, p in loads.items():
            expected = p.copy()
            if tag in ("LoadB0", "LoadB1"):
                expected[3] = sheet_inductance(q["inductance_nh"], q["reference_nh"], p[3])
                if not np.isclose(after[tag][3], expected[3], rtol=0, atol=1e-10):
                    raise ValueError("Invalid shunt equivalent")
                expected[3] = after[tag][3]
            if expected != after[tag]:
                raise ValueError("An additional lumped boundary parameter changed")
        orig, current, fine = [
            path_for(n).read_bytes().decode("latin1")
            for n in (parent["parent_presolve"], r["presolve"], r["direct_presolve"])
        ]
        if native_board(orig) != native_board(current) or native_board(current) != native_board(fine):
            raise ValueError("Geometry or reference planes changed")
        validate_load_lines(orig, current, 0.0)
        drel, dg, log = [read(r["direct_" + k]) for k in ("release", "readback", "log")]
        original_gate = read(parent["readback"])
        grid = original_gate["frequency_mhz"]
        if (
            drel["decision"].get("selected_action") != "verify_changed_order"
            or not drel["decision"].get("token")
            or pins[receipt] not in drel["inputs"].values()
            or drel["parent_sha256"] != pins[r["project"]]
            or log["final_sha256"] != pins[r["direct_project"]]
            or dg["presolve_sha256"] != pins[r["direct_presolve"]]
            or log["errors"]
            or not dg["pass"]
            or not drel["released_at"] <= dg["checked_at"] <= log["solve_start"] <= log["solve_end"]
            or dg["frequency_mhz"] != grid
            or dg["adapt_mhz"] != original_gate["adapt_mhz"]
            or {k: v["world_mm"] for k, v in dg["resolved_load_lines"].items()}
            != {k: v["world_mm"] for k, v in original_gate["resolved_load_lines"].items()}
        ):
            raise ValueError("Different independent-grid comparison")
        require_convergence(path_for(r["direct_convergence"]), target=0.01, require_current=True)
        profile = path_for(r["direct_profile"]).read_text(errors="replace")
        if "Discrete HFSS Frequency Sweep" not in profile or "Normal Completion" not in profile:
            raise ValueError("Incomplete direct sweep")
        _, p = network(path_for(parent["parent_export"]), 2)
        zold.append(p)
        znew.append(m)
        dold.append(direct_matrix(path_for(parent["export"]), grid))
        dnew.append(direct_matrix(path_for(r["direct_export"]), grid))
        evidence.append(dict(level=level, parent=parent, hardware=r))
    base, changed = channels(f, zold), channels(f, znew)
    orig, trial = (channels(np.asarray(grid) / 1000, v) for v in (dold, dnew))

    def metrics(rows, mats):
        x = score(np.asarray([abs(z[:, 1, 0]) ** 2 for z in mats]), 10 ** (-0.5))
        worst = min(rows, key=lambda r: r["high_minus_middle"])
        return dict(
            **x,
            worst_mhz=worst["mhz"],
            ordered_points=sum(r["low_to_middle"] > 0 and r["high_minus_middle"] > 0 for r in rows),
        )

    def pairs(oldrows, newrows):
        return [
            dict(
                mhz=o["mhz"],
                original=o["high_minus_middle"],
                trial=n["high_minus_middle"],
                delta_margin=n["high_minus_middle"] - o["high_minus_middle"],
                original_mid=o["levels"][1]["output"],
                trial_mid=n["levels"][1]["output"],
                original_levels=o["levels"],
                trial_levels=n["levels"],
                original_split=accepted_power_split(*o["levels"][1:]),
                trial_split=accepted_power_split(*n["levels"][1:]),
            )
            for o, n in zip(oldrows, newrows, strict=True)
        ]

    broad = pairs(base, changed)
    direct = pairs(orig, trial)
    byfreq = {r["mhz"]: r for r in broad}
    for r in direct:
        r["margin_resolution"] = resolved_change(byfreq[r["mhz"]]["delta_margin"], r["delta_margin"])
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            code=q["code"],
            old_nh=q["reference_nh"],
            new_nh=q["inductance_nh"],
            original=metrics(base, zold),
            trial=metrics(changed, znew),
            sweep=broad,
            direct=direct,
            center_phase_change_deg=[
                float(np.angle(n[100, 1, 0] * np.conjugate(o[100, 1, 0]), deg=True))
                for o, n in zip(zold, znew)
            ],
        ),
    )
