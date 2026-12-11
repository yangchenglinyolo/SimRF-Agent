"""Two-port quarter-wave transformer: Geometry IR, build/solve, evaluate and inspect.

Fills the last capability gap in the device registry: the family had `size` and
`validate_ir` but no native build/evaluate, so `rf_list_devices` advertised only
`["size"]` even though the design had been built and measured by hand.

Contract mirrors the other native adapters:
    build_and_solve(ir, run_id) -> evidence dict   (idempotent per run_id + IR)
    evaluate(model, s2p, expected_sha256=...)      -> metric report
    inspect_run(run_id)                            -> published evidence

The transformer is specified into its load, so the acceptance metric is the input
reflection seen through the declared real load, not the 50-ohm S11.
"""
from copy import deepcopy
from decimal import Decimal
import json
import math
from pathlib import Path

from tools.hfss import hfss_common as hf
from . import builder
from .evidence_reliability import _parse_convergence

DEVICE = "quarter_wave_transformer"
ARCHIVE = builder.ARCHIVE / DEVICE
TOPOLOGY = "single_section_microstrip_qwt"
PARAMETERS = ("section_width_mm", "section_length_mm", "feed_width_mm", "feed_length_mm")
VARIABLES = {k: k for k in PARAMETERS}

BOUNDS = {
    "section_width_mm": (0.3, 3.0),
    "section_length_mm": (2.0, 25.0),
    "feed_width_mm": (0.8, 3.0),
    "feed_length_mm": (0.2, 12.0),
}

QUARTER_WAVE_TOL = 0.05
QUARTER_WAVE_PROBES_GHZ = (1.5, 2.0, 2.4, 3.0, 3.5, 4.0, 5.0, 5.8, 6.5, 7.5, 8.5, 9.0)
LOAD_CANDIDATES_OHM = (75.0, 100.0, 150.0)

# Engineering acceptance for the transformer, stated once here.
LIMITS = {
    "reflection_db": -20.0,      # input reflection into the declared load
    "insertion_min_db": -0.5,    # transducer loss at f0
}

PROTOCOL = {
    "id": "rf_agent_quarter_wave_50_to_100_v1",
    "source": "project-defined engineering acceptance",
    "reference_ohm": 50,
    "load_ohm": 100.0,
    "port_roles": {"P1": "source", "P2": "load"},
    "limits": LIMITS,
    "reflection_definition": "20log10|Gin| with Gin = S11 + S12*S21*GL/(1-S22*GL), GL=(ZL-50)/(ZL+50)",
    "insertion_definition": "10log10(1-|Gin|^2), lossless-port convention",
    "aggregation": "Worst case across all discrete HFSS samples in the acceptance band.",
}


def _read(path):
    return json.loads(Path(path).read_bytes())


def _name(run_id):
    if not isinstance(run_id, str) or not builder.SAFE_NAME.fullmatch(run_id):
        raise ValueError("Expected a short ASCII run identifier")
    return run_id


def baseline_ir():
    from .device_families import size_device

    dims = size_device("quarter_wave_transformer", f0_ghz=2.4, load_ohm=100.0)
    return {
        "design_id": "RF_AGENT_QWT",
        "revision": 1,
        "topology": TOPOLOGY,
        "units": "mm",
        "parameters": {
            "section_width_mm": float(dims["section"]["width_mm"]),
            "section_length_mm": float(dims["section_length_mm"]),
            "feed_width_mm": 1.7,
            "feed_length_mm": 0.2,
        },
    }


def _on_grid(v):
    return Decimal(str(v)) % Decimal(".1") == 0


def validate_ir(ir, f0_ghz=None, load_ohm=None):
    if (
        not isinstance(ir, dict)
        or ir.keys() != {"design_id", "revision", "topology", "units", "parameters"}
        or ir["units"] != "mm"
        or ir["topology"] != TOPOLOGY
    ):
        raise ValueError("Invalid two-port transformer Geometry IR")
    if (
        not isinstance(ir["design_id"], str)
        or not builder.SAFE_NAME.fullmatch(ir["design_id"])
        or type(ir["revision"]) is not int
        or ir["revision"] < 1
    ):
        raise ValueError("Invalid design identity or revision")

    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != VARIABLES.keys():
        raise ValueError("Expected four transformer dimensions in mm")
    for key, (lo, hi) in BOUNDS.items():
        v = p[key]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not lo <= v <= hi
            or not _on_grid(v)
        ):
            raise ValueError(f"{key} must be on the 0.1 mm grid in [{lo}, {hi}]")

    if p["section_width_mm"] >= p["feed_width_mm"]:
        raise ValueError("Section must be narrower than the feed for a Zload > Zref design")
    if p["section_length_mm"] <= 2 * p["feed_length_mm"]:
        raise ValueError("Section must be longer than both feeds combined")

    # The 90-degree check must not be skippable: recover the design target when f0 is
    # absent, so a length that is not a quarter wave anywhere in band is rejected.
    from .device_families import size_device

    candidates = []
    if f0_ghz is not None:
        ref = size_device("quarter_wave_transformer", f0_ghz=f0_ghz,
                          load_ohm=load_ohm if load_ohm is not None else 100.0)
        candidates = [(f0_ghz, float(ref["section"]["quarter_wave_mm"]))]
    else:
        for probe in QUARTER_WAVE_PROBES_GHZ:
            for zl in LOAD_CANDIDATES_OHM:
                try:
                    ref = size_device("quarter_wave_transformer", f0_ghz=probe, load_ohm=zl)
                except Exception:
                    continue
                if abs(float(ref["section"]["width_mm"]) - p["section_width_mm"]) <= 0.05:
                    candidates.append((probe, float(ref["section"]["quarter_wave_mm"])))
    if candidates:
        probe, ideal = min(candidates, key=lambda c: abs(p["section_length_mm"] - c[1]))
        if abs(p["section_length_mm"] - ideal) > QUARTER_WAVE_TOL * ideal:
            raise ValueError(
                f"section_length_mm {p['section_length_mm']} is not within "
                f"{QUARTER_WAVE_TOL:.0%} of the {ideal:.3f} mm quarter wave at {probe} GHz")
    return ir


# ---------------------------------------------------------------- native build ---
def _build(app, ir):
    """Draw parametric feed + section + feed as solid copper and place face-contact ports."""
    p = ir["parameters"]
    for key, var in VARIABLES.items():
        app[var] = f"{p[key]:.1f}mm"
    h = hf.SUBSTRATE["height_mm"]
    t = hf.SUBSTRATE["copper_thickness_mm"]
    app["z_SUB_h"] = f"{h}mm"
    app["z_CU_h"] = f"{t}mm"

    wsec, lsec = p["section_width_mm"], p["section_length_mm"]
    wf, lf = p["feed_width_mm"], p["feed_length_mm"]
    wsec_v, lsec_v = VARIABLES["section_width_mm"], VARIABLES["section_length_mm"]
    wf_v, lf_v = VARIABLES["feed_width_mm"], VARIABLES["feed_length_mm"]

    m = app.modeler
    hf.ensure_substrate(app)
    # Keep P1/P2 port planes flush with substrate & ground X boundaries so port sheets never float.
    x0_expr = f"-{lf_v}"
    span_x_expr = f"{lsec_v}+2*{lf_v}"
    m.create_box(
        [x0_expr, "-6mm", "-z_SUB_h"],
        [span_x_expr, "12mm", "z_SUB_h"],
        name="Substrate",
        material=hf.SUBSTRATE["name"],
    )
    ground = m.create_box(
        [x0_expr, "-6mm", "-z_SUB_h-z_CU_h"],
        [span_x_expr, "12mm", "z_CU_h"],
        name="Ground",
        material="copper",
    )
    ground.solve_inside = False

    bodies = [
        m.create_box(["0mm", f"-{wsec_v}/2", "0mm"], [lsec_v, wsec_v, "z_CU_h"], name="Section", material="copper").name,
        m.create_box([x0_expr, f"-{wf_v}/2", "0mm"], [lf_v, wf_v, "z_CU_h"], name="FeedIn", material="copper").name,
        m.create_box([lsec_v, f"-{wf_v}/2", "0mm"], [lf_v, wf_v, "z_CU_h"], name="FeedOut", material="copper").name,
    ]
    if not m.unite(bodies):
        raise RuntimeError("Could not unite transformer sections")
    m["Section"].solve_inside = False

    ports = [("P1", -lf, 0.0), ("P2", lsec + lf, 0.0)]
    for name, x, y in ports:
        _, port = hf.create_lumped_port(app, name, x, y, wf, z_bottom=-h - t, z_top=t)
        if not port:
            raise RuntimeError("HFSS could not create " + name)

    board = (-lf, -6.0, lsec + lf, 6.0)
    pad = 299.792458 / 2.4 / 4
    ax, ay, bx, by = board
    hf.create_airbox(app, (ax - pad, ay - pad, -pad, bx + pad, by + pad, pad), board)
    return ports


def _protocol_for(ir, f0_ghz):
    load = PROTOCOL["load_ohm"]
    return dict(
        PROTOCOL,
        center_ghz=f0_ghz,
        load_ohm=load,
        band_ghz=[round(f0_ghz * 0.98, 6), round(f0_ghz * 1.02, 6)],
    )


def build_and_solve(ir, run_id, f0_ghz=2.4):
    validate_ir(ir, f0_ghz=f0_ghz)
    name = _name(run_id)
    work = builder.WORK / name
    archive = ARCHIVE / name
    if (archive / "evidence.json").exists():
        registered = inspect_run(name)
        if registered["geometry_ir"] != ir:
            raise FileExistsError("Run already belongs to another transformer geometry")
        return registered
    hf.assert_ascii_short_path(work, max_len=140)
    if work.exists() or archive.exists():
        raise FileExistsError("Transformer run needs a fresh short ASCII solve and archive directory")
    proto = _protocol_for(ir, f0_ghz)

    app = hf.launch_hfss("QWT")
    try:
        _build(app, ir)
        hf.configure_setup(app, proto["center_ghz"], *proto["band_ghz"], 21, max_passes=12, sweep_type="Discrete", max_delta_s=0.02)
        if not bool(app.validate_simple()):
            raise RuntimeError("AEDT validate_simple failed for quarter_wave_transformer")
        summary = hf.solve_and_export(app, work, "qwt.s2p", ir, "qwt", hpc_cores=4, hpc_tasks=1)
        if not all(summary.get(k) for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError(f"Transformer HFSS solve incomplete: {summary}")
    finally:
        try:
            app.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass

    conv = _parse_convergence(work / "convergence.prop")
    if not conv.get("converged") or (conv.get("delta_s") is not None and conv["delta_s"] > 0.02):
        raise RuntimeError(f"Transformer convergence gate failed: {conv}")

    hf.write_json(work / "protocol.json", proto)
    hf.write_json(work / "geometry_ir.json", ir)
    hf.publish_artifacts(work, archive, "qwt", "qwt.s2p", ["protocol.json", "geometry_ir.json"])

    expected_sha = {
        "model": hf.sha256_file(archive / "qwt.aedt"),
        "touchstone": hf.sha256_file(archive / "qwt.s2p"),
    }
    report = evaluate(archive / "qwt.aedt", archive / "qwt.s2p", expected_sha256=expected_sha, root=archive)
    tracked = ["qwt.aedt", "qwt.s2p", "protocol.json", "geometry_ir.json", "run_summary.json", "convergence.prop"]
    evidence = {
        **report,
        "model_path": str(archive / "qwt.aedt"),
        "touchstone_path": str(archive / "qwt.s2p"),
        "model_sha256": expected_sha["model"],
        "touchstone_sha256": expected_sha["touchstone"],
        "convergence": conv,
        "files": {fname: hf.sha256_file(archive / fname) for fname in tracked if (archive / fname).is_file()},
    }
    hf.write_json(archive / "evidence.json", evidence)
    return inspect_run(name)


def run_design(job_id, max_repairs, job_dir, geometry=None, baseline_run_id=None):
    """Execute budgeted native QWT HFSS build/repair loop and archive verified trajectory."""
    from .feedback_loop import newly_failed_metrics, save, solve_candidate

    _name(job_id)
    if type(max_repairs) is not int or not 0 <= max_repairs <= 12:
        raise ValueError("Expected an integer repair budget between 0 and 12")
    if geometry is not None and baseline_run_id is not None:
        raise ValueError("Choose a new geometry or a registered baseline run")
    seed = _name(baseline_run_id) if baseline_run_id else _name(job_id + "_seed")
    folder = Path(job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "qwt_trajectory.json"
    trace = {
        "status": "running",
        "device": DEVICE,
        "initial_run": seed,
        "max_repairs": max_repairs,
        "repair_solves": 0,
        "reused_baseline": baseline_run_id is not None,
        "protocol_id": PROTOCOL["id"],
        "decisions": [],
        "attempts": [],
        "trajectory_path": str(journal),
    }
    if baseline_run_id is not None:
        current = inspect_run(seed)
    else:
        ir = baseline_ir() if geometry is None else deepcopy(geometry)
        validate_ir(ir)
        current = solve_candidate(build_and_solve, ir, seed, trace, journal)

    def _obs(report):
        return {
            "run_id": report["run_id"],
            "model_path": report["model_path"],
            "touchstone_path": report["touchstone_path"],
            "model_sha256": report["model_sha256"],
            "touchstone_sha256": report["touchstone_sha256"],
            "passed": report["passed"],
            "metrics": report["metrics"],
            "geometry_ir": report["geometry_ir"],
        }

    trace["baseline_observation"] = _obs(current)
    save(journal, trace)
    ir = current["geometry_ir"]
    seen = {tuple(sorted(ir["parameters"].items()))}
    revision = ir["revision"]
    for number in range(1, max_repairs + 1):
        if current["passed"]:
            break
        worst = current["metrics"]["reflection_db"]
        direction = 1 if worst["frequency_ghz"] <= 2.4 else -1
        trials = []
        for axis, step in (("section_length_mm", 0.3), ("section_width_mm", 0.1)):
            for sign in (direction, -direction):
                cand = deepcopy(current["geometry_ir"])
                cand["parameters"][axis] = round(cand["parameters"][axis] + sign * step, 1)
                sig = tuple(sorted(cand["parameters"].items()))
                if sig in seen:
                    continue
                seen.add(sig)
                try:
                    validate_ir(cand)
                except ValueError:
                    continue
                trials.append((cand, {"parameter": axis, "from_mm": current["geometry_ir"]["parameters"][axis],
                                      "to_mm": cand["parameters"][axis], "trigger": "reflection_db"}))
        if not trials:
            break
        trial, proposal = trials[0]
        revision += 1
        trial["revision"] = revision
        result = solve_candidate(build_and_solve, trial, f"{job_id}_r{number}", trace, journal,
                                 parent_run=current["run_id"], proposal=proposal)
        trace["repair_solves"] += 1
        lost = newly_failed_metrics(
            {k: v["passed"] for k, v in current["metrics"].items()},
            {k: v["passed"] for k, v in result["metrics"].items()},
        )
        accepted = not lost and (
            result["metrics"]["reflection_db"]["value"] > current["metrics"]["reflection_db"]["value"] + 0.05
            or (result["passed"] and not current["passed"])
        )
        trace["decisions"].append({"parent_run": current["run_id"], "candidate_run": result["run_id"],
                                   "proposal": proposal, "decision": "accept" if accepted else "reject"})
        if accepted:
            current = result
        save(journal, trace)

    trace.update(
        _obs(current),
        status="SOLVED",
        all_constraints_passed=current["passed"],
        model=current["model_path"],
        touchstone=current["touchstone_path"],
    )
    save(journal, trace)
    return {
        "status": "SOLVED",
        "device": DEVICE,
        "run_id": current["run_id"],
        "all_constraints_passed": current["passed"],
        "model": current["model_path"],
        "touchstone": current["touchstone_path"],
        "metrics": current["metrics"],
        "geometry_ir": current["geometry_ir"],
        "trajectory_path": str(journal),
        "repair_solves": trace["repair_solves"],
        "decisions": trace["decisions"],
    }


# ---------------------------------------------------------------- evaluation ---
def _read_s2p(path):
    import numpy as np
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    tok = [l for l in lines if l.lstrip().startswith("#")][0].strip().upper().split()
    scale = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}[tok[1]]
    fmt = tok[3]
    nums = []
    for line in lines:
        body = line.split("!")[0].strip()
        if body and not body.startswith("#"):
            nums.extend(float(x.replace("D", "E").replace("d", "e")) for x in body.split())
    arr = np.asarray(nums, dtype=float)
    rows = arr.reshape(-1, 9)
    freq = rows[:, 0] * scale
    v = rows[:, 1:].reshape(-1, 2, 2, 2)
    mag, ang = v[..., 0], v[..., 1]
    if fmt == "RI":
        s = mag + 1j * ang
    elif fmt == "MA":
        s = mag * np.exp(1j * np.deg2rad(ang))
    else:
        s = np.power(10.0, mag / 20.0) * np.exp(1j * np.deg2rad(ang))
    return freq, np.transpose(s, (0, 2, 1))


def _metrics(freq, matrix, protocol):
    import numpy as np
    lo, hi = protocol["band_ghz"]
    zl = protocol["load_ohm"]
    gl = (zl - 50.0) / (zl + 50.0)
    s11, s12, s21, s22 = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 1, 0], matrix[:, 1, 1]
    gin = s11 + s12 * s21 * gl / (1 - s22 * gl)
    mask = (freq >= lo) & (freq <= hi)
    with np.errstate(divide="ignore"):
        refl = 20 * np.log10(np.abs(gin[mask]))
        ins = 10 * np.log10(np.maximum(1 - np.abs(gin[mask]) ** 2, 1e-12))
    return {
        "reflection_db": float(refl.max()),
        "insertion_min_db": float(ins.min()),
        "worst_reflection_ghz": float(freq[mask][int(np.argmax(refl))]),
        "worst_insertion_ghz": float(freq[mask][int(np.argmin(ins))]),
    }


def evaluate(model, s2p, *, expected_sha256, root=None):
    model, s2p = Path(model).resolve(), Path(s2p).resolve()
    base = Path(root).resolve() if root is not None else model.parent
    if model.name != "qwt.aedt" or s2p != base / "qwt.s2p":
        raise ValueError("Expected the registered qwt.aedt and qwt.s2p pair")
    if set(expected_sha256) != {"model", "touchstone"}:
        raise ValueError("Expected model and touchstone digests")
    if hf.sha256_file(model) != expected_sha256["model"]:
        raise ValueError("Transformer model fingerprint mismatch")
    if hf.sha256_file(s2p) != expected_sha256["touchstone"]:
        raise ValueError("Transformer touchstone fingerprint mismatch")

    summary = _read(base / "run_summary.json")
    if not all(summary.get(k) is True for k in ("solved", "setup_solved_flag", "sweep_solved")):
        raise ValueError("The native setup and sweep must finish")
    ir = _read(base / "geometry_ir.json")
    validate_ir(ir)
    if summary.get("design_payload") != ir:
        raise ValueError("Geometry differs from the solved design variation")

    protocol = _read(base / "protocol.json")
    freq, matrix = _read_s2p(s2p)
    m = _metrics(freq, matrix, protocol)
    limits = protocol["limits"]
    checks = {
        "reflection_db": dict(value=m["reflection_db"], limit=limits["reflection_db"],
                              passed=m["reflection_db"] <= limits["reflection_db"],
                              frequency_ghz=m["worst_reflection_ghz"]),
        "insertion_min_db": dict(value=m["insertion_min_db"], limit=limits["insertion_min_db"],
                                 passed=m["insertion_min_db"] >= limits["insertion_min_db"],
                                 frequency_ghz=m["worst_insertion_ghz"]),
    }
    return {
        "device": DEVICE,
        "run_id": base.name,
        "passed": all(c["passed"] for c in checks.values()),
        "metrics": checks,
        "band_ghz": protocol["band_ghz"],
        "load_ohm": protocol["load_ohm"],
        "geometry_ir": ir,
        "sha256": dict(expected_sha256),
    }


def inspect_run(run_id):
    name = _name(run_id)
    base = ARCHIVE / name
    evidence = _read(base / "evidence.json")
    required = {"qwt.aedt", "qwt.s2p", "protocol.json", "geometry_ir.json",
                "run_summary.json", "convergence.prop"}
    manifest = evidence["files"]
    missing = required - manifest.keys()
    if missing:
        raise ValueError("Transformer archive is missing: " + ", ".join(sorted(missing)))
    for fname, digest in manifest.items():
        if hf.sha256_file(base / fname) != digest:
            raise ValueError("Transformer artifact fingerprint mismatch: " + fname)
    return evidence
