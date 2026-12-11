"""Build v0.3.2 architecture proposals without launching solvers or model APIs.

python -m tools.agent.system_planner --requirements path.json --output new.json
python -m tools.agent.system_planner --brief brief.txt --output new.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from emdesignarena.contracts import ContractError
from emdesignarena.contracts.architecture_proposal import ArrayRequirements, PlanLimits
from emdesignarena.planning import parse_requirements, plan_system
from tools.validate_system import _unique_object


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requirements", type=Path)
    inputs.add_argument("--brief", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--max-modules", type=int, default=512)
    parser.add_argument("--strategy", choices=("rules", "hybrid"), default="rules")
    parser.add_argument("--model", help="explicit compatible-API model; required for hybrid")
    args = parser.parse_args(argv)
    try:
        parsed = None
        if args.brief:
            parsed = parse_requirements(args.brief.read_text(encoding="utf-8-sig"))
            raw = parsed["requirements"]
        else:
            raw = json.loads(args.requirements.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
        requirements = ArrayRequirements.from_dict(raw)
        limits = PlanLimits(max_candidates=args.max_candidates, max_depth=args.max_depth, max_modules=args.max_modules)
        # Check output before any paid model request. Final write remains exclusive.
        if args.output.exists() or not args.output.parent.is_dir():
            raise ContractError("output must be a new file in an existing directory")
        if args.strategy == "hybrid":
            if not args.model:
                raise ContractError("hybrid requires an explicit --model and compatible API credentials")
            from tools.agent.llm import OpenAICompatibleClient, LLMError
            from tools.agent.architecture_policy import plan_with_model
            try:
                client = OpenAICompatibleClient(model=args.model, max_output_tokens=1024, timeout_s=60)
            except LLMError as exc:
                raise ContractError(str(exc)) from exc
            report = plan_with_model(requirements, client, limits=limits,
                                     source_text=parsed["source_text"] if parsed else None)
        else:
            report = plan_system(requirements, limits=limits)
        if parsed:
            report["requirement_extraction"] = parsed
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"output": str(args.output.resolve()), "status": report["status"],
                          "candidates": [{"id": c["architecture_id"], "status": c["status"],
                                          "structure": c["structural_status"],
                                          "execution": c.get("execution_feasibility", "NOT_COMPILED")} for c in report["candidates"]]}, ensure_ascii=False, indent=2))
        return 0 if any(c["system_spec"] for c in report["candidates"]) and report["status"] != "MODEL_PROPOSAL_FAILED" else 2
    except (ContractError, OSError, ValueError) as exc:
        print(json.dumps({"status": "INVALID_INPUT_OR_OUTPUT", "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
