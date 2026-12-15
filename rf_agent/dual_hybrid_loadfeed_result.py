"""Verify a complete native load-feed experiment against its original locked multi-bias controls."""
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import branch_record, branch_voltages
from .dual_hybrid_devices import _read, _loaded
from .dual_hybrid_loadfeed import criteria, gains, read, verify_feed, LEVELS
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_point_audit import direct_matrix


def summarize(power, mhz):
    low, mid, high = power
    return dict(
        criteria(power),
        center=power[:, mhz.index(3500)].tolist(),
        ordered_points=int(np.count_nonzero((high > mid) & (mid > low))),
        worst_mhz=mhz[int(np.argmin(high - mid))],
        high_floor_mhz=mhz[int(np.argmin(high))],
    )


def assess(case, reference):
    c = case["details"]
    pins = case["file_sha256"]
    form = c["loadfeed_result"]
    receipt = read(form)
    q = receipt["proposal"]
    delta = q["delta_mm"]
    if receipt["case_id"] != reference["id"] or q["test"] != "common_b_load_feeds":
        raise ValueError("Not the registered single-variable feed experiment")
    old = {run["level"]: run for run in reference["details"]["native_runs"] if run["mode"] == "original"}
    new = {run["level"]: run for run in c["native_runs"]}
    if set(old) != set(LEVELS) or set(new) != set(old) or len(c["native_runs"]) != 3:
        raise ValueError("Missing voltage control")
    full = [[], []]
    direct = [[], []]
    evidence = []
    fields = []
    grid = q["frequency_mhz"]
    for item in q["arms"]:
        level = item["level"]
        r = new[level]
        p = old[level]
        cfg, g, f, m, _ = _read(case, r, 2)
        _loaded(case, r)
        before = read(p["configuration"])
        if (
            any(cfg[k] != v for k, v in before.items() if k not in ("design", "parent", "proposal_file", "ads_cell"))
            or p["arm"] != item["arm"]
            or cfg["parent"] != p["arm"]
            or cfg["load_feed_delta_mm"] != delta
            or cfg["state_b"] != item["b_v"]
            or g["load_feed_mm"] != q["length_mm"]
        ):
            raise ValueError("Different hardware or bias from registered baseline")
        pre = read(r["parent_readback"])
        rel = read(r["release"])
        if (
            g["loads"] != pre["loads"]
            or g["source_sha256"] != pre["source_sha256"]
            or pins[r["parent_presolve"]] != pre["presolve_sha256"]
            or g["parent_snapshot_sha256"] != pre["presolve_sha256"]
            or not rel["decision"].get("token")
            or rel["decision"]["selected_action"] != "change_b_loadfeed"
            or pins[form] not in rel["inputs"].values()
            or rel["parent_sha256"] != reference["file_sha256"][p["full_project"]]
            or rel["released_at"] > g["checked_at"]
        ):
            raise ValueError("Additional component change or invalid release")
        raw0, raw1, rawd = [
            path_for(r[k]).read_bytes().decode("latin1")
            for k in ("parent_presolve", "presolve", "direct_presolve")
        ]
        verify_feed(raw0, raw1, delta)
        if native_board(rawd) != native_board(raw1):
            raise ValueError("Direct mesh geometry changed")
        dg, dl, dr = [read(r["direct_" + k]) for k in ("readback", "log", "release")]
        p0 = read(p["readback"])
        if (
            dg.get("pass") is not True
            or dl["errors"]
            or dg["frequency_mhz"] != grid
            or dg["adapt_mhz"] != q["adapt_mhz"]
            or pins[r["direct_project"]] != dl["final_sha256"]
            or pins[r["direct_presolve"]] != dg["presolve_sha256"]
            or dr["decision"]["selected_action"] != "audit_loadfeed_direct"
            or not dr["decision"].get("token")
            or dr["parent_sha256"] != pins[r["project"]]
            or pins[form] not in dr["inputs"].values()
            or not (dr["released_at"] <= dg["checked_at"] <= dl["solve_start"] <= dl["solve_end"])
        ):
            raise ValueError("Independent-mesh S2P or its release is inconsistent")
        lines = dg["resolved_load_lines"]
        if set(lines) != set(p0["resolved_load_lines"]) or len(lines) != 8:
            raise ValueError("Missing component reference line")
        for tag, line in lines.items():
            expected = np.array(p0["resolved_load_lines"][tag]["world_mm"])
            if tag.startswith(("LoadB", "LoadR")):
                expected[[0, 3]] += delta
            np.testing.assert_allclose(line["world_mm"], expected, rtol=0, atol=1e-7)
        require_convergence(path_for(r["direct_convergence"]), target=0.01, require_current=True)
        if not all(
            k in path_for(r["direct_profile"]).read_text(errors="replace")
            for k in ("Discrete HFSS Frequency Sweep", "Normal Completion")
        ):
            raise ValueError("Unconfirmed direct sweep")
        ff, refmat = network(path_for(p["full_export"]), 2)
        np.testing.assert_allclose(ff, f, rtol=0, atol=1e-9)
        full[0].append(refmat)
        full[1].append(m)
        direct[0].append(direct_matrix(path_for(p["export"]), grid))
        trial_points = direct_matrix(path_for(r["direct_export"]), grid)
        direct[1].append(trial_points)
        ex = read(r["field_record"])
        if (
            ex["errors"]
            or not ex.get("finished")
            or ex["arm"] != r["arm"]
            or ex["sources"] != [1, 0]
            or ex["ref_ohm"] != 50
            or ex["lines"] != lines
            or ex["point_mhz"] != q["field_mhz"]
            or set(ex["exports"]) != set(r["surfaces"])
            or any(v not in pins for v in r["surfaces"].values())
        ):
            raise ValueError("Postsolve branch fields do not refer to the direct board")
        for mhz in q["field_mhz"]:
            field = branch_record(
                {k: path_for(v) for k, v in r["surfaces"].items()},
                dg,
                rawd,
                mhz,
                trial_points[grid.index(mhz)],
            )
            fields.append(dict(mode="feed", level=level, arm=r["arm"], **field))
        evidence.append(
            dict(
                original={k: p[k] for k in ("arm", "project", "export", "full_project", "full_export")},
                trial=r,
            )
        )
    mhz = np.rint(f * 1000).astype(int).tolist()
    mats = np.asarray(full)
    dmats = np.asarray(direct)
    power = abs(mats[:, :, :, 1, 0]) ** 2
    dp = abs(dmats[:, :, :, 1, 0]) ** 2
    rows = [summarize(x, mhz) for x in power]
    improvement = gains(*rows)
    checks = []
    for i, m in enumerate(grid):
        k = mhz.index(m)
        a, b = dp[:, :, i]
        d0 = float(a[2] - a[1])
        d1 = float(b[2] - b[1])
        shifts = [v[2, k] - v[1, k] for v in power]
        checks.append(
            dict(
                mhz=m,
                original=d0,
                trial=d1,
                original_output=a.tolist(),
                trial_output=b.tolist(),
                original_reflected=(abs(dmats[0, :, i, 0, 0]) ** 2).tolist(),
                trial_reflected=(abs(dmats[1, :, i, 0, 0]) ** 2).tolist(),
                resolution=resolved_change(float(shifts[1] - shifts[0]), d1 - d0),
            )
        )
    limited = next(r for r in checks if r["mhz"] == q["adapt_mhz"])
    accept = (
        improvement["band_margin"] > 0
        and min(improvement.values()) >= 0
        and limited["resolution"]["direction"] == "improved"
    )
    offsets = []
    for mode, run, readback in (
        [(r["mode"], r, r["readback"]) for r in reference["details"]["native_runs"]]
        + [("feed", r, r["direct_readback"]) for r in new.values()]
    ):
        files = {k: path_for(v) for k, v in run["surfaces"].items()}
        gate = read(readback)
        for frequency in q["field_mhz"]:
            for offset in (-0.2, 0, 0.2):
                up, lo, ratio = branch_voltages(files, gate, frequency, offset)
                offsets.append(
                    dict(
                        mode=mode,
                        level=run["level"],
                        mhz=frequency,
                        offset_mm=offset,
                        relative_phase_deg=ratio["phase_deg"],
                        upper_over_lower=ratio["magnitude_ratio"],
                        upper_reactive_over_resistor=up["reactive_over_resistor"]["magnitude_ratio"],
                        lower_reactive_over_resistor=lo["reactive_over_resistor"]["magnitude_ratio"],
                    )
                )
    return dict(
        case_id=case["id"],
        evidence=evidence,
        observed=dict(
            reference_mm=q["reference_mm"],
            length_mm=q["length_mm"],
            code=q["code"],
            parallel_cuts=offsets,
            original=rows[0],
            trial=rows[1],
            gain=improvement,
            direct=checks,
            fields=fields,
            retained=accept,
            center_phase_delta_deg=np.angle(
                mats[1, :, 100, 1, 0] * mats[0, :, 100, 1, 0].conj(), deg=True
            ).tolist(),
        ),
    )
