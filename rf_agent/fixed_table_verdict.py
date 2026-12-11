"""Decide sampled-band coverage from the registered direct HFSS summary, one metric at a time."""
import hashlib
import json
from pathlib import Path

from .fixed_table_coverage_band import DIRECT_MHZ, FREEZE_MHZ, GOAL, SWEEP_MHZ

MESHES = ("C", "F")
METRICS = ("low", "high", "common")
# The upstream extent is computed in double precision. A tiny shortfall cannot
# certify failure; a value below the target cannot certify success either.
ROUND_OFF_DEG = 1e-9


def _bounds(row, metric, use_common_reference=True):
    """Return only widths certified by consecutive direct measurements on this mesh."""
    if row is None:
        return dict(lower=None, upper=None, upper_basis=None, complete=False)
    tiers = row["tiers"]
    counts = row["evidence_counts"]
    if len(tiers) != 2 or len(counts) != 2 or any(
        item["interpolated"] or item["direct"] != len(tier["codes"])
        for tier, item in zip(tiers, counts)
    ):
        raise ValueError("Non-direct samples in a registered direct coverage row")
    if metric != "common":
        tier = tiers[METRICS.index(metric)]
        width = tier["measured_span_lower_bound_deg"]
        return dict(lower=width, upper=width if tier["full_table"] else None,
                    upper_basis="complete_tier" if tier["full_table"] else None,
                    complete=len(tier["codes"]) == 128)
    common = row["common"]
    ready = use_common_reference and common["frequency_reference"]["relative_status"] == "connected"
    lo = common["span_deg"] if ready else None
    upper = common["measured_upper_bound_deg"]
    basis = ("complete_" + METRICS[common["upper_bound_tier"]]) if upper is not None else None
    if all(tier["full_table"] for tier in tiers):
        # Independent of any unknown integral turn between tier references:
        # bounding the best possible overlap by aligning interval centers modulo 360.
        segments = [tier["segments"][0] for tier in tiers]
        widths = [s["max_deg"] - s["min_deg"] for s in segments]
        centers = [(s["max_deg"] + s["min_deg"]) / 2 for s in segments]
        distance = abs((centers[0] - centers[1] + 180) % 360 - 180)
        cap = max(0., min(*widths, sum(widths) / 2 - distance))
        if upper is None or cap < upper:
            upper, basis = cap, "best_overlap_over_all_integral_turns"
    if ready and common["exact"]:
        upper, basis = lo, "complete_common_interval"
    return dict(lower=lo, upper=upper, upper_basis=basis,
                complete=all(len(t["codes"]) == 128 for t in tiers))


def _side(bounds):
    if bounds["lower"] is not None and bounds["lower"] >= GOAL:
        return "above"
    if bounds["upper"] is not None and bounds["upper"] < GOAL - ROUND_OFF_DEG:
        return "below"
    return None


def _index(rows, allowed):
    index = {}
    for row in rows:
        key = row["mesh"], row["mhz"]
        if key in index or key[0] not in MESHES or key[1] not in allowed:
            raise ValueError("Unexpected or duplicate direct mesh-frequency row")
        index[key] = row
    return index


def _same_reference(sparse, dense, mhz):
    if mhz == FREEZE_MHZ:
        return True
    if sparse is None or dense is None:
        return False
    references = [row["common"]["frequency_reference"] for row in (sparse, dense)]
    return (all(ref["relative_status"] == "connected" for ref in references)
            and abs(references[0]["relative_deg"] - references[1]["relative_deg"]) <= ROUND_OFF_DEG)


def evaluate_verdict(status):
    """Accept the validated data from tandem_fixed_coverage_measurements.result.

    A failure needs the same frequency and direct grid on both meshes. Positive
    evidence is restricted to the 51-point direct grid. No between-point claim.
    """
    dense = _index(status.get("direct_51_rows", []), SWEEP_MHZ)
    sparse = _index(status.get("rows", []), DIRECT_MHZ)
    metrics = {}
    for metric in METRICS:
        failures, supported, conflicts, unresolved, ambiguous = [], [], [], [], []
        all_inputs_measured = True
        for mhz in SWEEP_MHZ:
            fine = {mesh: _bounds(dense.get((mesh, mhz)), metric) for mesh in MESHES}
            all_inputs_measured &= all(b["complete"] for b in fine.values())
            sides = {_side(b) for b in fine.values()}
            if sides == {"above"}:
                supported.append(mhz)
                continue
            if sides == {"below"}:
                failures.append(dict(mhz=mhz, grid="direct_51", meshes=fine))
                continue
            if mhz in DIRECT_MHZ:
                coarse = {}
                for mesh in MESHES:
                    key = mesh, mhz
                    # A missing 4-MHz reference could hide a full turn between
                    # 20-MHz anchors. In that case only turn-invariant caps can fail.
                    use_ref = metric != "common" or _same_reference(sparse.get(key), dense.get(key), mhz)
                    coarse[mesh] = _bounds(sparse.get(key), metric, use_ref)
                sparse_sides = {_side(b) for b in coarse.values()}
                # Once a denser directly measured reference on either mesh refutes
                # the coarse-grid shortfall, never declare a coarse-grid failure.
                if sparse_sides == {"below"} and "above" not in sides:
                    failures.append(dict(mhz=mhz, grid="direct_11", meshes=coarse))
                    continue
            else:
                sparse_sides = set()
            if sides == {"above", "below"} or (
                    None in sides and sparse_sides == {"above", "below"}):
                conflicts.append(mhz)
            if all(b["complete"] for b in fine.values()) and None in sides:
                # Missing code-zero frequency links may still yield future evidence.
                # Reserve ambiguous for fully supplied but unresolvable signal or winding.
                linked = metric != "common" or all(
                    dense[mesh, mhz]["common"]["frequency_reference"]["relative_status"]
                    not in ("missing_center_reference", "disconnected_reference_frequency")
                    for mesh in MESHES)
                if linked:
                    ambiguous.append(mhz)
            unresolved.append(mhz)
        verdict = ("below_target" if failures else "supported" if len(supported) == len(SWEEP_MHZ)
                   else "indeterminate" if conflicts or ambiguous or all_inputs_measured else "pending")
        metrics[metric] = dict(status=verdict, counterexample_mhz=[f["mhz"] for f in failures],
                               counterexamples=failures, supported_mhz=supported,
                               mesh_disagreement_mhz=conflicts, ambiguous_mhz=ambiguous,
                               unresolved_mhz=unresolved, all_direct_inputs_measured=all_inputs_measured)
    decided = all(m["status"] in ("supported", "below_target") for m in metrics.values())
    complete = metrics["common"]["all_direct_inputs_measured"]
    terminal = all(m["status"] in ("supported", "below_target") or m["all_direct_inputs_measured"]
                   for m in metrics.values())
    # Retain the source hashes and native paths through the original status.
    # This small fingerprint also identifies which set of direct receipts decided a run.
    evidence = [(s["mesh"], s["tier"], s["code"], s["project"], s["model_sha256"],
                 s["export"], s["export_sha256"], sorted(s["direct_mhz"]))
                for s in status.get("source_runs", [])]
    encoded = json.dumps(sorted(evidence), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return dict(metrics=metrics, all_decided=decided, terminal=terminal,
                all_direct_states_measured=complete, goal_deg=GOAL, freeze_mhz=FREEZE_MHZ,
                grid_mhz=list(SWEEP_MHZ), table_sha256=status.get("table_sha256"),
                request_sha256=status.get("request_sha256"), source_runs_count=len(evidence),
                direct_source_index_sha256=hashlib.sha256(encoded).hexdigest())


def evaluate_verdict_file(path):
    """Read one immutable snapshot and attach its exact path and SHA-256 for replay."""
    source = Path(path).resolve()
    raw = source.read_bytes()
    return dict(evaluate_verdict(json.loads(raw)), source=str(source),
                source_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", type=Path)
    print(json.dumps(evaluate_verdict_file(parser.parse_args().status), indent=2))
