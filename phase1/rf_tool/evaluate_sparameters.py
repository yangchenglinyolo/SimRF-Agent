#!/usr/bin/env python3
"""Read a registered simulation and return deterministically computed RF feedback."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PHASE0 = Path(__file__).resolve().parents[2] / "phase0"
sys.path.insert(0, str(PHASE0 / "scripts"))
from validate_phase0 import EvidenceError, compute_report, read, require, within  # noqa: E402


def _lookup_report(simulation_id, design_id):
    if simulation_id.startswith("rf:"):
        sys.path.insert(0,str(PHASE0.parent))
        from rf_agent.records import read_feedback
        return read_feedback(simulation_id,design_id)
    candidates = []
    for entry in read(PHASE0 / "dataset_manifest.json")["records"]:
        result = read(within(PHASE0, entry["simulation_result"]))
        if result["id"] == simulation_id:
            candidates.append((entry, result))
    require(bool(candidates), "UNKNOWN_SIMULATION_ID", simulation_id)
    require(len(candidates) == 1, "AMBIGUOUS_SIMULATION_ID", simulation_id)
    entry, result = candidates[0]
    require(entry["data_origin"] == "fullwave_simulation", "SOURCE_MISMATCH", "registered source is not HFSS")
    design = read(within(PHASE0, entry["design_spec"]))
    require(design["design_id"] == design_id, "DESIGN_ID_MISMATCH", design_id)
    geometry = read(within(PHASE0, entry["geometry_spec"]))
    return compute_report(design, geometry, result)


def evaluate_sparameters(simulation_id: str, design_id: str) -> dict:
    try:
        require(all(isinstance(i, str) and i.strip() for i in (simulation_id, design_id)),
                "INVALID_INPUT", "two non-empty string IDs are required")
        report = _lookup_report(simulation_id, design_id)
        source = report["provenance"]
        return {
            "status": "OK", "simulation_id": simulation_id, "design_id": design_id,
            "data_source": report["data_origin"], "metric_protocol": report["metric_protocol"],
            "model_path": source["project_path"], "model_sha256": source["project_sha256"],
            "touchstone_path": source["data_path"], "touchstone_sha256": source["data_sha256"],
            "constraint_violations": {row["metric"]: row["violation"] for row in report["metrics"]},
            "metrics": report["metrics"], "pvs": report["pvs"], "passed": report["all_constraints_passed"],
            "feedback_report": report,
        }
    except EvidenceError as exc:
        return {"status": "ERROR", "error_code": exc.code, "message": str(exc)}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "ERROR", "error_code": "INVALID_RECORD", "message": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("simulation_id")
    parser.add_argument("design_id")
    args = parser.parse_args()
    print(json.dumps(evaluate_sparameters(args.simulation_id, args.design_id), ensure_ascii=False,
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
