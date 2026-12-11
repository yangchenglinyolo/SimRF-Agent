"""Select grid-aligned Geometry IR candidates. 电路级预测，未经 HFSS 验证."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import numpy as np

from phase0.scripts.compute_s4p_metrics import parse_s4p
from src.emdesignarena.predesign.transmission_line import microstrip, width_for_impedance
from . import builder, feedback_loop


NOTICE = "电路级预测，未经 HFSS 验证"
NAMES = ("series_width_mm", "shunt_width_mm", "arm_length_mm", "feed_width_mm", "feed_length_mm")
# Columns are the (++), (-+), (+-), (--) parity modes of the rectangular loop.
PARITY = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, -1, -1, 1], [1, 1, -1, -1]])


def dimensions_for_bridge(ir, substrate, frequency_ghz, reference_ohm):
    """Dimension worksheet for the fixed equal-split topology. All lengths here are mm."""
    builder.validate_ir(ir)
    if not all(math.isfinite(x) and x > 0 for x in (frequency_ghz, reference_ohm)):
        raise ValueError("Positive frequency (GHz) and reference impedance (ohm) required")
    height, er = substrate["height_mm"], substrate["permittivity"]
    lines = {}
    for arm, target in (("series", reference_ohm / math.sqrt(2)), ("shunt", reference_ohm)):
        line = width_for_impedance(target, height, er)
        line["width_mm"] = round(line["width_mm"], 1)
        line["quarter_wave_centerline_mm"] = 299.792458 / (4 * frequency_ghz * math.sqrt(line["effective_er"]))
        lines[arm] = line
    p = ir["parameters"]
    return {
        "status": "CANDIDATE", "notice": NOTICE, "topology": ir["topology"], "stack": substrate,
        "f0_ghz": frequency_ghz, "reference_ohm": reference_ohm, "grid_mm": 0.1,
        "classical_equal_split_seed": {"notice": NOTICE, "arms": lines,
            "method": "Zseries=Zref/sqrt(2), Zshunt=Zref; invert microstrip Z(W/h,er); L=c/(4*f*sqrt(eeff)).",
            "assumptions": "Zero-thickness, lossless quasi-static initial widths. The reference HFSS solution includes finite copper, junctions and ports."},
        "candidate_dimensions_mm": dict(p),
        "aedt_parameters": {name: {"variable": builder.PARAMETERS[name][0], "value_mm": value}
                            for name, value in p.items()},
        "geometry_checks_mm": {"inner_opening_x": round(p["arm_length_mm"] - p["shunt_width_mm"], 6),
                               "inner_opening_y": round(p["arm_length_mm"] - p["series_width_mm"], 6),
                               "feed_beyond_junction": round(p["feed_length_mm"] - p["shunt_width_mm"] / 2, 6),
                               "core": height, "copper": substrate["copper_thickness_mm"]},
        "length_convention": "Common arm length is junction center to junction center. Feed length runs from that center to the port plane. Feed width may implement an impedance transformer; reference impedance is the port normalization.",
    }


class _CalibratedCircuit:
    def __init__(self, freqs, matrices, reference, substrate):
        self.freqs = np.asarray(freqs)[None, :, None]
        self.substrate = substrate
        self.lines = {}
        measured = np.asarray(matrices)
        modal = np.diagonal(PARITY.T @ measured @ PARITY / 4, axis1=-2, axis2=-1)
        central, z, theta = self.components(np.array([reference]))
        # De-embed the reference feed, then retain the unexplained junction admittance
        # at each frequency and in each parity mode. All admittances use 50 ohms.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            terminal = (1 - modal) / (1 + modal)
            internal = self.through_feed(terminal, z, -theta)
        self.junction = internal - central
        if not np.isfinite(self.junction).all():
            raise ValueError("HFSS reference gives a singular circuit calibration")
        self.asymmetry = self.observed_ports(measured) - self.port_modes(modal)

    @staticmethod
    def observed_ports(matrix):
        return np.stack([matrix[..., i, j] for i, j in [(0,0), (1,0), (2,0), (3,0), (1,2)]], axis=-1)

    @staticmethod
    def port_modes(modal):
        scattering = modal @ PARITY.T / 4
        # S23 and S41 are equivalent in the symmetric model; the measured residual
        # restores the distinct values of these paths at the reference geometry.
        return scattering[..., [0, 1, 2, 3, 3]]

    def line(self, widths, lengths):
        for w in np.unique(widths):
            if w not in self.lines:
                line = microstrip(float(w), self.substrate["height_mm"], self.substrate["permittivity"])
                self.lines[w] = (line["impedance_ohm"] / 50, np.sqrt(line["effective_er"]))
        z, refractive_index = np.asarray([self.lines[w] for w in widths]).T
        theta = self.freqs * (2 * np.pi / 299.792458) * (refractive_index * lengths)[:, None, None]
        return z[:, None, None], theta

    def components(self, designs):
        w, s, length, feed, distance = designs.T
        za, ta = self.line(w, length)
        zb, tb = self.line(s, length)
        central = (1j * (PARITY[1] - np.cos(ta)) / (za * np.sin(ta))
                   + 1j * (PARITY[3] - np.cos(tb)) / (zb * np.sin(tb)))
        z, theta = self.line(feed, distance)
        return central, z, theta

    @staticmethod
    def through_feed(y, z, theta):
        return (y * np.cos(theta) + 1j * np.sin(theta) / z) / (np.cos(theta) + 1j * y * z * np.sin(theta))

    def predict(self, designs):
        central, z, theta = self.components(designs)
        y = self.through_feed(central + self.junction, z, theta)
        return self.port_modes((1 - y) / (1 + y)) + self.asymmetry

    def constraint_ratios(self, designs):
        signals = self.predict(designs)
        magnitude = np.maximum(abs(signals), 1e-14)
        db = 20 * np.log10(magnitude)
        return_loss = magnitude[..., 0].max(axis=1) * 10 ** (10/20)
        isolation = magnitude[..., 3:].max(axis=(1, 2)) * 10 ** (15/20)
        coupling = abs(db[..., 1] + 10*np.log10(2)).max(axis=1)
        balance = abs(db[..., 1] - db[..., 2]).max(axis=1)
        phase = abs(np.rad2deg(np.angle(signals[..., 1] * signals[..., 2].conj())) - 90).max(axis=1) / 10
        return np.stack([return_loss, isolation, coupling, balance, phase], axis=1)

    def score(self, designs):
        ratios = self.constraint_ratios(designs)
        score = ratios.max(axis=1) + 0.04 * ratios.mean(axis=1)
        return np.where(np.isfinite(score), score, np.inf)


def _fit(reference):
    ir = reference["geometry_ir"]
    builder.validate_ir(ir)
    baseline = np.array([ir["parameters"][key] for key in NAMES])
    touchstone = Path(reference["evidence"]["touchstone_path"])
    freqs, matrices, _ = parse_s4p(touchstone)
    if feedback_loop.digest(touchstone) != reference["evidence"]["touchstone_sha256"]:
        raise ValueError("S4P changed after reference verification")
    substrate = feedback_loop.read_json(Path(reference["run_dir"]) / "preflight.json")["material"]
    if substrate != builder.hf.SUBSTRATE:
        raise ValueError("Reference stack does not match the branchline builder")
    band = (np.asarray(freqs) >= 3.1 - 1e-9) & (np.asarray(freqs) <= 3.9 + 1e-9)
    freqs, matrices = np.asarray(freqs)[band], np.asarray(matrices)[band]
    return _CalibratedCircuit(freqs, matrices, baseline, substrate), baseline


def suggest_geometry(run_dir):
    """Return editable candidate geometry calibrated to the indicated archive's native S4P.

    This fixed-band, fixed-stack method screens the existing 3.5 GHz branchline family.
    It has no solver side effects. The candidate requires a separate HFSS build and solve.
    """
    reference = feedback_loop.inspect_run(run_dir)
    ir = reference["geometry_ir"]
    circuit, baseline = _fit(reference)
    # The search spans the quarter-wave region for this specific substrate and band.
    # Work in integer tenths so rounding is incorporated in every comparison.
    lower = np.array([19, 9, 112, 7, 32])
    upper = np.array([45, 29, 145, 37, 157])
    rng = np.random.default_rng(55731)
    size = 56
    population = rng.integers(lower, upper + 1, size=(size, 5))
    population[0] = np.clip(np.rint(baseline * 10), lower, upper)
    scores = circuit.score(population / 10)
    for _ in range(80):
        # Use disjoint donors for each row. Crossing in at least one coordinate
        # avoids a no-op when every coordinate happens to match the old design.
        donors = np.argsort(rng.random((size, size)), axis=1)[:, :3]
        a, b, c = (population[donors[:, i]] for i in range(3))
        proposal = np.clip(np.rint(a + .72 * (b-c)), lower, upper)
        cross = rng.random(population.shape) < .85
        cross[np.arange(size), rng.integers(0, 5, size)] = True
        trials = np.where(cross, proposal, population).astype(int)
        values = circuit.score(trials / 10)
        replace = values < scores
        population[replace], scores[replace] = trials[replace], values[replace]
    # Include the equal-split transmission-line seed as a competing geometry. Keep the
    # common arm length required by this builder and use the original port-feed length.
    worksheet = dimensions_for_bridge(ir, circuit.substrate, feedback_loop.F0, 50.0)
    arms = worksheet["classical_equal_split_seed"]["arms"]
    quarter_wave = (arms["series"]["quarter_wave_centerline_mm"] + arms["shunt"]["quarter_wave_centerline_mm"]) / 2
    classical = np.array([arms["series"]["width_mm"], arms["shunt"]["width_mm"], round(quarter_wave, 1),
                          arms["shunt"]["width_mm"], baseline[4]])
    finalists = np.array([population[scores.argmin()] / 10, classical])
    final_scores = circuit.score(finalists)
    best = final_scores.argmin()
    if not np.isfinite(final_scores[best]):
        raise ValueError("No finite geometry candidate in the calibrated circuit")
    selected = finalists[best]
    result = deepcopy(ir)
    result["revision"] += 1
    result["parameters"] = dict(zip(NAMES, selected.tolist()))
    builder.validate_ir(result)
    return result


def calibrated_options(snapshot, excluded=(), bounds_mm=None):
    """Rank single-dimension probes for the standalone loop using its last verified HFSS run."""
    if snapshot["passed"]:
        return []
    features = snapshot["features"]
    if not 0 < features["center"]["signed_quadrature_deg"] < 180:
        raise ValueError("Unexpected signed quadrature; verify physical port mapping before tuning")
    circuit, baseline = _fit(snapshot)
    # Widths and arm length are local probes. The feed can also explore the approach
    # to a quarter-wave transformer, which may lie several mm from the current end.
    radii = (0.6, 0.5, 1.3, 0.6, 8.0)
    hypotheses = ("series_arm_admittance", "shunt_arm_admittance", "arm_electrical_length",
                  "feed_transformer_impedance", "feed_transformer_electrical_length")
    metric_ids = ("return_loss_db", "isolation_db", "coupling_error_db",
                  "amplitude_imbalance_db", "phase_imbalance_deg")
    observed = {row["metric"]: row for row in snapshot["metrics"]}
    passed = np.array([observed[k]["passed"] for k in metric_ids])
    failures = [row for row in snapshot["metrics"] if not row["passed"]]
    initial = circuit.constraint_ratios(baseline[None, :])[0]
    if not np.isfinite(initial).all():
        raise ValueError("Incumbent circuit prediction is not finite")
    ranked = []
    for i, name in enumerate(NAMES):
        if name in excluded or (bounds_mm is not None and name not in bounds_mm):
            continue
        old = float(baseline[i])
        low, high = (0.1, 45.0) if bounds_mm is None else bounds_mm[name]
        if not low <= old <= high or any(round(limit, 1) != limit for limit in (low, high)):
            raise ValueError("Repair bounds must contain the incumbent dimension on the 0.1 mm grid")
        low = max(round(low * 10), round((old - radii[i]) * 10), 1)
        high = min(round(high * 10), round((old + radii[i]) * 10), 450)
        values = np.arange(low, high + 1) / 10
        trials = np.tile(baseline, (len(values), 1))
        trials[:, i] = values
        # Same two topology limits as builder.validate_ir; validate each selected IR below.
        widths = trials[:, [0, 1, 3]].max(axis=1)
        trials = trials[(values != old) & (trials[:, 2] > 2 * widths) & (trials[:, 4] > trials[:, 1] / 2)]
        if not len(trials):
            continue
        ratios = circuit.constraint_ratios(trials)
        finite = np.isfinite(ratios).all(axis=1)
        trials, ratios = trials[finite], ratios[finite]
        if not len(trials):
            continue
        # Prefer preserving previously satisfied constraints. Rank remaining candidates by
        # the worst full-band margin and the combined violations, then smaller intervention.
        excess = np.maximum(ratios - 1, 0)
        score = ratios.max(axis=1) + 0.2 * excess.sum(axis=1)
        losses = np.sum(excess[:, passed] > 1e-8, axis=1)
        lost_margin = excess[:, passed].sum(axis=1)
        distance = abs(trials[:, i] - old)
        best = np.lexsort((distance, score, lost_margin, losses))[0]
        new = float(trials[best, i])
        ir = snapshot["geometry_ir"]
        builder.validate_ir(feedback_loop.changed_ir(ir, name, new, ir["revision"] + 1))
        # Identify a falsifiable full-band prediction using the most improved failed
        # metric. The subsequent HFSS export decides acceptance even if this differs.
        improved = (initial - ratios[best]).copy()
        improved[passed] = -np.inf
        probe = int(improved.argmax())
        response = (f"{metric_ids[probe]} 的带内最差裕度应改善。" if improved[probe] > 0
                    else "该方向用于探查局部响应，模型未预测已超限指标的裕度改善。")
        proposal = {"parameter": name, "old_mm": old, "new_mm": new, "hypothesis": hypotheses[i],
                    "status": "candidate", "notice": NOTICE, "baseline_evidence": snapshot["evidence"],
                    "features_used": features, "violated_constraints": failures,
                    "metric_expected_to_improve": metric_ids[probe] if improved[probe] > 0 else None,
                    "expected_response": NOTICE + "。" + response}
        ranked.append(((losses[best], lost_margin[best], score[best], distance[best]), proposal))
    return [proposal for _, proposal in sorted(ranked, key=lambda entry: entry[0])]


def candidate_from_run(run_id=None, *, calibration_run_ids=None):
    from . import web_data

    profile = None
    if run_id is None and calibration_run_ids is None:
        profile_path = Path(__file__).with_name("branchline_sizing_profile.json")
        profile = feedback_loop.read_json(profile_path)
        run_id = profile["reference_run_id"]
        calibration_run_ids = [row["run_id"] for row in profile["sources"]]
    elif run_id is None:
        if not calibration_run_ids:
            raise ValueError("Supply at least one calibration run ID")
        run_id = calibration_run_ids[0]
    reference = web_data.run_detail(run_id, include_history=False)
    calibration = None
    if calibration_run_ids is None:
        geometry = suggest_geometry(builder.ARCHIVE / run_id)
    else:
        from .sizing_calibration import calibrate_candidates
        calibration = calibrate_candidates(calibration_run_ids, reference_run_id=run_id)
        if profile is not None:
            observed = [{k: row[k] for k in ("run_id", "model_sha256", "touchstone_sha256")}
                        for row in calibration["sources"]]
            if observed != profile["sources"]:
                raise ValueError("HFSS calibration sources have changed since the sizing profile was recorded")
            calibration["profile"] = {"id": profile["id"], "sha256": feedback_loop.digest(profile_path)}
        geometry = calibration["candidates"][calibration["recommended_family"]]["geometry_ir"]
    worksheet = dimensions_for_bridge(geometry, builder.hf.SUBSTRATE, reference["f0_ghz"],
                                      reference["geometry"]["ports"][0]["reference_ohm"])
    result = {"status": "CANDIDATE", "notice": NOTICE, "geometry_ir": geometry, "reference_run_id": run_id,
            "dimensioning": worksheet,
            "synthesis_sha256": feedback_loop.digest(Path(__file__)), "numpy_version": np.__version__,
            "archive_root": str(builder.ROOT), "reference_artifacts": reference["artifacts"]}
    if calibration is not None:
        result["calibration"] = calibration
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(NOTICE, file=sys.stderr)
    print(json.dumps(suggest_geometry(args.run_dir), ensure_ascii=False, indent=2))
