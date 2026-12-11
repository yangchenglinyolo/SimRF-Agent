"""Validate an opt-in hierarchy snapshot and optionally compare dependencies.

Run: python -m tools.validate_system input.json [--compare newer.json]
No solver is launched. Exit 0 = static contract valid; 2 = invalid input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from emdesignarena.contracts import ContractError, SystemSpec
from emdesignarena.system_graph import DependencyIndex, validate_system


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load(path: Path) -> SystemSpec:
    return SystemSpec.from_dict(json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        spec = load(args.input)
        report = validate_system(spec).to_dict()
        if args.compare and report["status"] == "VALID":
            newer = load(args.compare)
            new_report = validate_system(newer).to_dict()
            report["comparison"] = new_report
            if new_report["status"] == "VALID":
                report["invalidated_keys"] = sorted(DependencyIndex(spec).invalidated_by(DependencyIndex(newer)))
            else:
                report["status"] = "INVALID"
    except (ContractError, OSError, ValueError) as exc:
        report = {"status": "INVALID", "scope": "static_contract_only",
                  "physics_verified": False, "error": str(exc)}
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        # Preserve evidence and input snapshots; never overwrite existing files.
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return 0 if report["status"] == "VALID" else 2


if __name__ == "__main__":
    raise SystemExit(main())
