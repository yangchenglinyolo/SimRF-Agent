"""Audit the native ordering crossover and select one physical branch-inductance test."""

import json
from pathlib import Path
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_order_audit import channels
from .dual_hybrid_absorber_l import native_board


def score(power, target):
    low, mid, high = power
    return dict(
        worst_margin=float(min(high - mid)),
        middle_error=float(max(abs(mid - target))),
        center_margin=float(high[100] - mid[100]),
        center_low_margin=float(mid[100] - low[100]),
        low_error=float(max(abs(low - 0.1))),
        high_floor=float(min(high)),
    )


def assess(case):
    details = case["details"]
    pins = case["file_sha256"]
    plan_file = details["order_discrete"]
    screen_file = details["order_ads"]
    if not {plan_file, screen_file} <= pins.keys():
        raise ValueError("Missing original comparison")
    plan = json.loads(path_for(plan_file).read_bytes())
    q = plan["proposal"]
    book = json.loads(path_for(screen_file).read_bytes())
    if book["proposal_sha256"] != pins[plan_file]:
        raise ValueError("Screen uses another phase command")
    mats = []
    original = []
    evidence = []
    lines = []
    grid = q["frequency_mhz"]
    for item in q["arms"]:
        (r,) = [r for r in details["native_runs"] if r["arm"] == item["arm"]]
        if r["level"] != item["level"] or any(
            r[k] not in pins
            for k in (
                "parent_project",
                "parent_export",
                "parent_presolve",
                "project",
                "presolve",
                "export",
                "log",
                "release",
                "profile",
                "readback",
                "convergence",
                "mesh",
            )
        ):
            raise ValueError("Native control missing")
        rel, g, log = [json.loads(path_for(r[k]).read_bytes()) for k in ("release", "readback", "log")]
        if (
            not g["pass"]
            or log["errors"]
            or pins[plan_file] not in rel["inputs"].values()
            or pins[r["parent_project"]] != rel["parent_sha256"]
            or log["final_sha256"] != pins[r["project"]]
            or g["presolve_sha256"] != pins[r["presolve"]]
            or rel["decision"].get("selected_action") != "verify_power_order"
            or not rel["decision"].get("token")
            or not rel["released_at"] <= g["checked_at"] <= log["solve_start"] <= log["solve_end"]
            or set(g["ports"]) != {"P1", "P2"}
            or g["adapt_mhz"] != q["adapt_mhz"]
            or g["frequency_mhz"] != grid
            or rel["field_mhz"] != q["field_mhz"]
        ):
            raise ValueError("Independent direct setup or same-session evidence differs")
        conv = require_convergence(
            path_for(r["convergence"]), target=q["max_delta_s"], require_current=True
        )
        profile = path_for(r["profile"]).read_text(errors="replace")
        if (
            conv["target"] != q["max_delta_s"]
            or "Discrete HFSS Frequency Sweep" not in profile
            or "Normal Completion" not in profile
        ):
            raise ValueError("Unconfirmed independent adaptation or discrete sweep")
        parent, native = [
            path_for(r[k]).read_bytes().decode("latin1") for k in ("parent_presolve", "presolve")
        ]
        if native_board(parent) != native_board(native):
            raise ValueError("Native copper or reference plane moved")
        lines.append({n: v["world_mm"] for n, v in g["resolved_load_lines"].items()})
        f, m = network(path_for(r["parent_export"]), 2)
        original.append(m)
        mats.append(direct_matrix(path_for(r["export"]), grid))
        evidence.append(
            {
                k: r[k]
                for k in (
                    "arm",
                    "project",
                    "export",
                    "presolve",
                    "readback",
                    "log",
                    "convergence",
                    "profile",
                    "release",
                    "parent_project",
                    "parent_export",
                )
            }
        )
    if len(lines[0]) != 8 or lines[0] != lines[1] or lines[0] != lines[2]:
        raise ValueError("Load integration line changed")
    rows = channels(np.asarray(grid) / 1000, mats)
    old = channels(f, original)
    interp = {r["mhz"]: r for r in old}
    direct = {r["mhz"]: r for r in rows}
    for row in rows:
        row["original_margin"] = interp[row["mhz"]]["high_minus_middle"]
    a, b = q["original_bracket_mhz"]
    fail = q["adapt_mhz"]
    center = q["center_mhz"]
    survives = direct[fail]["high_minus_middle"] < 0 < direct[center]["high_minus_middle"]
    bracket_repeated = direct[a]["high_minus_middle"] * direct[b]["high_minus_middle"] < 0
    crossings = [
        [u, v]
        for u, v in zip(grid, grid[1:])
        if direct[u]["high_minus_middle"] * direct[v]["high_minus_middle"] < 0
    ]
    power = np.array([abs(m[:, 1, 0]) ** 2 for m in original])
    if book["physical_nh"] != [1.1, 1.2, 1.3] or not np.allclose(
        book["frequency_ghz"], f, rtol=0, atol=1e-9
    ):
        raise ValueError("Unknown ADS grid")
    ads = []
    for item in q["arms"]:
        s = book["levels"][item["level"]]
        if (
            s["a_v"] != q["a_v"]
            or s["b_v"] != item["b_v"]
            or s["arm"] != item["arm"]
            or any(
                not any(Path(k).name == Path(s[p]).name and h == s[sha] for k, h in pins.items())
                for p, sha in (("dataset", "sha256"), ("netlist", "netlist_sha256"))
            )
        ):
            raise ValueError("Circuit state or ADS evidence differs")
        ads.append(s["power"])
    sur = np.array(ads)
    if sur.shape != (3, 3, 201) or not np.isfinite(sur).all():
        raise ValueError("Incomplete three-state circuit sweep")
    rankings = [
        dict(physical_nh=v, **score(power + sur[:, i] - sur[:, 1], 10 ** (-0.5)))
        for i, v in enumerate(book["physical_nh"])
    ]
    winner = max([rankings[0], rankings[2]], key=lambda v: (v["worst_margin"], -v["middle_error"]))
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            code=q["code"],
            rows=rows,
            adapt_mhz=fail,
            center_mhz=center,
            bracket_mhz=[a, b],
            crossing_brackets_mhz=crossings,
            original_bracket_repeated=bool(bracket_repeated),
            reversal_repeated=bool(survives),
        ),
        prediction=dict(
            notice="电路级预测，未经 HFSS 验证",
            method="Apply ADS power changes relative to 1.2 nH to the native controls; rank the minimum high-minus-middle margin over the whole 201-point grid.",
            ranking=rankings,
        ),
        proposal=dict(
            test="one_absorber_inductance" if survives else "review_direct_disagreement",
            inductance_nh=winner["physical_nh"] if survives else None,
            reference_nh=1.2,
            arms=q["arms"],
            code=q["code"],
            failed_mhz=fail,
            center_mhz=center,
            observable="Compare the minimum high-minus-middle margin across the band, middle target error, center order, low target error and high-state minimum.",
        ),
    )
