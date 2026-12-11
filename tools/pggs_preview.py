"""Offline PGGS entry point. Does not launch HFSS or invent solver evidence."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emdesignarena.geometry import Recipe, Stackup, compile_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.recipe.read_text(encoding="utf-8"))
    raw["stackup"] = Stackup(**raw["stackup"])
    recipe = Recipe(**raw)
    report = compile_geometry(recipe)
    report["recipe"] = asdict(recipe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(report["status"])
    return 0 if report.get("static_gates_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
