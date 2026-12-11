"""Evaluate native HFSS Wilkinson data with the published divider task card."""
import hashlib
import json
import math
from pathlib import Path

from src.emdesignarena.metrics import Dataset, SPoint, db20, evaluate_task
from tools.hfss.hfss_common import sha256_file
from tools.hfss.hfss_evidence import (
    read_snp, require_convergence, require_grid, require_hfss_variation,
    require_linear_grid, require_passive_reciprocal,
)


WILKINSON_CARD = Path(__file__).resolve().parents[1] / "benchmarks/tasks/divider_3p5_wilkinson.json"


def read_hfss_touchstone(path, *, expected_ports, expected_sha256):
    """Read a 50-ohm full matrix with explicit HFSS P1..PN names and unchanged bytes."""
    path = Path(path)
    if type(expected_ports) is not int or expected_ports not in (3, 4) or path.suffix.lower() != f".s{expected_ports}p":
        raise ValueError("Expected the matching .s3p or .s4p extension and port count")
    if sha256_file(path) != expected_sha256:
        raise ValueError("Touchstone SHA-256 does not match the registered export")
    try:
        freqs, matrices, port_names = read_snp(path, expected_ports)
    except OverflowError as exc:
        raise ValueError("Unrepresentable S parameter in Touchstone file") from exc
    if port_names != {i: f"P{i}" for i in range(1, expected_ports + 1)}:
        raise ValueError("Missing, permuted or ambiguous native HFSS port map")
    if sha256_file(path) != expected_sha256:
        raise ValueError("Touchstone changed while being read")
    return Dataset(points=[SPoint(f, tuple(tuple(row) for row in matrix)) for f, matrix in zip(freqs, matrices)],
                   ports=expected_ports, source="touchstone")


def _branch_observations(dataset, band):
    """Both arms' deviation from an ideal equal split is supplemental to the benchmark."""
    points = [p for p in dataset.points if band[0] - 1e-9 <= p.freq_ghz <= band[1] + 1e-9]
    observations = {}
    for k in (1, 2):
        deviations = [abs(db20(p.s[k][0]) + 10 * math.log10(2)) for p in points]
        i = max(range(len(points)), key=deviations.__getitem__)
        observations[f"S{k+1}1"] = {"worst_abs_ideal_split_deviation_db": deviations[i],
                                      "worst_frequency_ghz": points[i].freq_ghz}
    return observations


def evaluate_wilkinson(model, wide, discrete, *, expected_sha256, limits=None):
    """Recheck a registered project and its wide/discrete S3P exports without solving.

    expected_sha256 is keyed by model, touchstone and acceptance. Optional positive
    limits override numerical thresholds; the task card still determines hard/soft roles.
    All three files, run_summary.json, convergence.prop and the native solution tree
    must belong to the same HFSS run. A missing or mismatched artifact raises ValueError.
    """
    paths = dict(model=Path(model).resolve(), touchstone=Path(wide).resolve(), acceptance=Path(discrete).resolve())
    project = paths["model"]
    root = project.parent
    if (project.suffix.lower() != ".aedt" or len(set(paths.values())) != 3
            or any(p.parent != root for p in paths.values()) or set(paths) != set(expected_sha256)):
        raise ValueError("Expected the registered AEDT and two distinct sibling S3P artifacts with SHA-256")
    native = project.with_suffix(".aedtresults")
    if not native.is_dir() or not any(p.is_file() for p in native.rglob("*")):
        raise ValueError("Missing native HFSS results")
    summary = json.loads((root / "run_summary.json").read_bytes())
    fields = ("solved", "setup_solved_flag", "sweep_solved", "acceptance_solved")
    if not all(summary.get(k) is True for k in fields):
        raise ValueError("Both HFSS sweeps must have completed")
    for key, field in (("model", "project_sha256"), ("touchstone", "touchstone_sha256"),
                       ("acceptance", "acceptance_touchstone_sha256")):
        if expected_sha256[key] != summary.get(field):
            raise ValueError("Registered fingerprint differs from solve summary: " + key)
    if sha256_file(project) != expected_sha256["model"]:
        raise ValueError("HFSS project fingerprint differs from its registered solve")
    convergence_file = root / "convergence.prop"
    convergence = require_convergence(convergence_file, require_current=True)
    ir_path = root / "geometry_ir.json"
    native_ir = ir_path.is_file() or "builder_sha256" in summary
    if native_ir:
        from .wilkinson import VARIABLES, validate_ir

        ir = json.loads(ir_path.read_bytes())
        validate_ir(ir)
        if summary.get("design_payload") != ir:
            raise ValueError("Wilkinson geometry differs from the solved design variation")
        dimensions = {name: ir["parameters"][key] for key, name in VARIABLES.items()}
        for path in (convergence_file, paths["touchstone"], paths["acceptance"]):
            require_hfss_variation(path, dimensions)
    card_bytes = WILKINSON_CARD.read_bytes()
    task = json.loads(card_bytes)
    if limits is not None:
        if (not isinstance(limits, dict) or limits.keys() - task["limits"].keys()
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in limits.values())):
            raise ValueError("Expected known Wilkinson metric limits with finite positive thresholds")
        task["limits"].update(limits)
    plan = task["frequency_plan"]
    band, center = plan["band_GHz"], plan["center_GHz"]
    wide_ds = read_hfss_touchstone(paths["touchstone"], expected_ports=3, expected_sha256=expected_sha256["touchstone"])
    accept_ds = read_hfss_touchstone(paths["acceptance"], expected_ports=3, expected_sha256=expected_sha256["acceptance"])
    lo, hi = plan["simulation_GHz"]
    require_grid(wide_ds.frequencies(), lo, hi, plan["grid_points_min"], max_gap=(hi-lo)/(plan["grid_points_min"]-1))
    require_grid(accept_ds.frequencies(), *band, 51, required=(*band, center), max_gap=(band[1]-band[0])/50)
    if abs(accept_ds.points[0].freq_ghz - band[0]) > 1e-8 or abs(accept_ds.points[-1].freq_ghz - band[1]) > 1e-8:
        raise ValueError("Discrete sweep endpoints differ from the acceptance band")
    if native_ir:
        require_linear_grid(wide_ds.frequencies(), lo, hi, plan["grid_points_min"])
        require_linear_grid(accept_ds.frequencies(), *band, 51)
    # A duplicate frequency is replaced for scoring only after both raw exports
    # pass numerical checks. This prevents the discrete sweep masking bad wide data.
    quality = [require_passive_reciprocal([p.s for p in ds.points]) for ds in (wide_ds, accept_ds)]
    sigma = max(item[0] for item in quality)
    reciprocity = max(item[1] for item in quality)
    merged = {round(p.freq_ghz, 10): p for ds in (wide_ds, accept_ds) for p in ds.points}
    dataset = Dataset([merged[k] for k in sorted(merged)], ports=3, source="hfss")
    verdict = evaluate_task(task, dataset).to_dict()
    return {"device": "wilkinson", "data_source": "fullwave_simulation",
            "status": verdict["status"], "passed": verdict["status"] == "PASS", "task_result": verdict,
            "port_roles": task["port_roles"], "band_ghz": band, "limits": task["limits"],
            "task_card": str(WILKINSON_CARD), "task_card_sha256": hashlib.sha256(card_bytes).hexdigest(),
            "limit_overrides": dict(limits or {}), "branch_observations": _branch_observations(dataset, band),
            "samples": {"wide": len(wide_ds.points), "discrete": len(accept_ds.points), "merged": len(dataset.points)},
            "convergence": convergence, "max_singular_value": sigma, "max_reciprocity_error": reciprocity,
            "artifacts": {k: {"path": str(p), "sha256": expected_sha256[k]} for k, p in paths.items()}}
