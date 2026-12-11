"""Screen short- and extended-feed Geometry IR using an explicit set of archived HFSS runs.

电路级预测，未经 HFSS 验证。This module neither launches HFSS nor registers a simulation result.
"""
import argparse
from copy import copy, deepcopy
import json
from pathlib import Path

import numpy as np

from . import builder, feedback_loop, synthesis, web_data


METHOD = "branchline-modal-ridge-v1"
NAMES = synthesis.NAMES
SCALE_MM = np.array([0.55, 0.4, 1.0, 0.35, 2.5])
GRID = 0.1
# Integer tenths for (series width, shunt width, arm length, feed width, feed length).
BOUNDS = {
    "short": ((16, 8, 122, 7, 32), (65, 47, 162, 43, 159)),
    "extended": ((16, 8, 122, 7, 160), (65, 47, 162, 43, 300)),
}
POPULATION = 48
GENERATIONS = 85


def _load_runs(ids, anchor_id):
    rows, fitted, kept = {}, {}, {}
    # The explicit anchor wins any tie for the same physical geometry.
    for run_id in dict.fromkeys([anchor_id, *ids]):
        # The public archive accessor also checks registration, symlinks and canonical records.
        path = web_data.archive_file(run_id, "touchstone")
        snapshot = feedback_loop.inspect_run(path.parent)
        circuit, dimensions = synthesis._fit(snapshot)
        key = tuple(dimensions)
        original = kept.setdefault(key, run_id)
        if original == run_id:
            fitted[run_id] = (circuit, dimensions)
        rows[run_id] = {
            "run_id": run_id, "used_for_fit": original == run_id,
            "geometry_representative": original, "geometry_ir": snapshot["geometry_ir"],
            "geometry_sha256": feedback_loop.digest(path.parent / "geometry_ir.json"),
            "protocol_sha256": snapshot["protocol_sha256"], **snapshot["evidence"],
        }
    if len({r["protocol_sha256"] for r in rows.values()}) != 1:
        raise ValueError("Calibration references use different metric protocols")
    return [rows[i] for i in dict.fromkeys(ids)], fitted


class _Ensemble:
    def __init__(self, fitted, anchor_id):
        self.anchor, self.origin = fitted[anchor_id]
        self.designs = np.asarray([dims for _, dims in fitted.values()])
        self.run_ids = list(fitted)
        responses = []
        for circuit, _ in fitted.values():
            if not np.array_equal(circuit.freqs, self.anchor.freqs):
                raise ValueError("Calibration requires matching native sweep frequency grids")
            responses.append((circuit.junction - self.anchor.junction).ravel())
        # Fit the complex junction residual at each frequency and in each parity mode.
        # Ridge shrinks unsupported geometry directions towards the analytical model.
        self.x = (self.designs - self.origin) / SCALE_MM
        weights = np.exp(-0.5 * np.sum((self.x / 7.0) ** 2, axis=1))
        weighted_t = self.x.T * weights
        self.gradient = np.linalg.solve(weighted_t @ self.x + 0.13 * np.eye(len(NAMES)),
                                        weighted_t @ np.asarray(responses))

    def distances(self, designs):
        return np.linalg.norm((designs[:, None, :] - self.designs) / SCALE_MM, axis=2)

    def score(self, designs):
        offset = np.clip((designs - self.origin) / SCALE_MM, -2.5, 2.5)
        # Feed length is already propagated by the transmission line model. Constrain
        # the extrapolated residual of the feed separately outside sampled lengths.
        offset[:, -1] = np.clip(offset[:, -1], -0.8, 0.8)
        shape = (len(designs), *self.anchor.junction.shape[1:])
        correction = (offset @ self.gradient).reshape(shape)
        trial = copy(self.anchor)
        trial.junction = self.anchor.junction + correction
        ratios = trial.constraint_ratios(designs)
        trial.junction = self.anchor.junction + 0.5 * correction
        ratios = np.maximum(ratios, trial.constraint_ratios(designs))
        proximity = self.distances(designs).min(axis=1)
        result = ratios.max(axis=1) + 0.035 * ratios.mean(axis=1) + 0.003 * proximity
        widths = designs[:, [0, 1, 3]].max(axis=1)
        valid = (2 * widths < designs[:, 2]) & (designs[:, 1] / 2 < designs[:, 4])
        return np.where(valid & np.isfinite(result), result, np.inf)


def _screen(model, family, rng):
    lower, upper = map(np.array, BOUNDS[family])
    pop = rng.integers(lower, upper + 1, size=(POPULATION, len(NAMES)))
    # Seed with actual geometry projected into this search region. Leave at least half
    # of the population random even when the caller supplies a large reference set.
    seeds = model.designs[:POPULATION // 2]
    pop[:len(seeds)] = np.clip(np.rint(seeds * 10).astype(int), lower, upper)
    scores = model.score(pop / 10)
    for _ in range(GENERATIONS):
        donors = np.argsort(rng.random((POPULATION, POPULATION)), axis=1)[:, :3]
        a, b, c = (pop[donors[:, index]] for index in range(3))
        changes = np.clip(np.rint(a + 0.72 * (b-c)), lower, upper)
        mask = rng.random(pop.shape) < 0.85
        mask[np.arange(POPULATION), rng.integers(0, len(NAMES), POPULATION)] = True
        candidates = np.where(mask, changes, pop).astype(int)
        new_scores = model.score(candidates / 10)
        better = new_scores < scores
        pop[better], scores[better] = candidates[better], new_scores[better]
    best = scores.argmin()
    if not np.isfinite(scores[best]):
        raise ValueError(f"No valid candidate was found in the {family} feed region")
    return pop[best] / 10, scores[best]


def calibrate_candidates(run_ids, *, reference_run_id=None, seed=55731):
    """Return two geometry-only candidates and a manifest. Read exactly the supplied run IDs."""
    if not isinstance(run_ids, (list, tuple)) or not run_ids:
        raise ValueError("Supply a nonempty explicit list of calibration run IDs")
    ids = list(run_ids)
    if any(not isinstance(i, str) or not builder.SAFE_NAME.fullmatch(i) for i in ids):
        raise ValueError("Invalid calibration run ID")
    reference = ids[0] if reference_run_id is None else reference_run_id
    if reference not in ids:
        raise ValueError("reference_run_id must be in the explicit calibration set")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    sources, fitted = _load_runs(ids, reference)
    records = {s["run_id"]: s for s in sources}
    model = _Ensemble(fitted, reference)
    candidates, scores = {}, {}
    lower, upper = model.designs.min(axis=0), model.designs.max(axis=0)
    for family, subseed in zip(BOUNDS, np.random.SeedSequence(seed).spawn(len(BOUNDS))):
        parameters, scores[family] = _screen(model, family, np.random.default_rng(subseed))
        ir = deepcopy(records[reference]["geometry_ir"])
        ir["parameters"] = dict(zip(NAMES, parameters.tolist()))
        ir["revision"] += 1
        builder.validate_ir(ir)
        distances = model.distances(parameters[None])[0]
        extrapolated = [name for name, dim, lo, hi in zip(NAMES, parameters, lower, upper) if not lo <= dim <= hi]
        candidates[family] = {
            "family": family, "geometry_ir": ir, "status": "CANDIDATE", "notice": synthesis.NOTICE,
            "search_bounds_mm": {k: [a/10, b/10] for k, a, b in zip(NAMES, *BOUNDS[family])},
            "outside_observed_dimensions": extrapolated,
            "nearest_reference_run_id": model.run_ids[int(distances.argmin())],
            "range_note": "超出标定集逐维范围。" if extrapolated else "位于标定集逐维范围内，联合尺寸组合仍需 HFSS 核验。",
        }
    method_path = Path(__file__)
    return {
        "status": "CANDIDATE", "notice": synthesis.NOTICE, "method": METHOD, "grid_mm": GRID,
        "inputs": {"run_ids": ids, "reference_run_id": reference, "seed": seed},
        "reference_run_id": reference, "sources": sources, "fit_run_ids": model.run_ids,
        "source_code_sha256": {p.name: feedback_loop.digest(p) for p in
                               (method_path, Path(synthesis.__file__), Path(synthesis.microstrip.__code__.co_filename))},
        "numpy_version": np.__version__, "population": POPULATION, "generations": GENERATIONS,
        "training_bounds_mm": {k: [float(a), float(b)] for k, a, b in zip(NAMES, lower, upper)},
        "candidates": candidates, "recommended_family": min(scores, key=scores.get),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--reference-run-id")
    parser.add_argument("--seed", type=int, default=55731)
    args = parser.parse_args()
    print(json.dumps(calibrate_candidates(args.run_ids, reference_run_id=args.reference_run_id, seed=args.seed),
                     indent=2, ensure_ascii=False, allow_nan=False))
