"""Exercise opt-in retrieval through the real controller using an archived baseline, without a solve."""
import argparse
import json
from pathlib import Path
import sys

from . import controller, feedback_loop
from .knowledge_acceptance import verify_retrieval
from .verify_controller import replay, require


def check_delivery(handoff, knowledge):
    packet = feedback_loop.read_json(Path(handoff["input_path"]))
    native = [json.loads(line) for line in Path(handoff["native_session"]).read_bytes().splitlines()]
    payload = json.dumps(packet, ensure_ascii=False)
    delivered = [t["text"] for event in native if event["type"] == "user/message"
                 for t in event["data"]["content"] if t["type"] == "text" and payload in t["text"]]
    require(delivered and packet["evidence"]["retrieved_knowledge"] == knowledge
            and controller.digest(handoff["input_path"]) == handoff["packet_sha256"]
            and controller.digest(handoff["native_session"]) == handoff["session_sha256"]
            and controller.digest(handoff["handoff_path"]) == handoff["handoff_sha256"],
            "Role's native Session does not contain the registered retrieval context")
    return {**handoff, "context_observed_in_native_input": True,
            "card_ids_cited_in_rationale": [c["id"] for c in knowledge["cards"] if c["id"] in handoff["rationale"]]}


def verify(baseline, previous_check=None):
    task = "Plan amplitude and quadrature balance diagnostics for this 3.5 GHz four-port branchline hybrid."
    before = feedback_loop.inspect_run(baseline)
    flow = controller.run_agent(task, baseline_dir=baseline, max_repairs=0, knowledge=True)
    workflow = replay(flow["workflow_path"])
    require(flow["status"] == "completed" and workflow["repair_solves"] == 0
            and flow["baseline_run"] == flow["current_run"] == before["run_id"]
            and flow["current_evidence"] == before["evidence"] and flow["pvs"] == before["pvs"],
            "Opt-in workflow failed to reuse the existing HFSS evidence")
    knowledge = flow["knowledge"]
    require(knowledge["status"] == "MATCHED" and any(c["id"] == "branchline-method" for c in knowledge["cards"]),
            "No applicable branch-line method was retrieved for the positive control")
    planner, builder = flow["roles"]
    planner_proof = check_delivery(planner, knowledge)
    retrieval = verify_retrieval(Path(flow["working_dir"]) / "knowledge_retrieval" / "retrieval.json")
    require(retrieval["session_sha256"] == knowledge["session_sha256"], "Wrong retrieval in workflow")
    require("retrieved_knowledge" not in feedback_loop.read_json(Path(builder["input_path"]))["evidence"],
            "Knowledge was unexpectedly injected into the Builder prompt")
    directory = feedback_loop.ARCHIVE / "validation" / ("knowledge_handoffs_" + flow["workflow_id"])
    directory.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(controller.PHASE))
    env = controller.runtime()

    handoffs = []
    def role(name, instruction, choices, evidence):
        previous = handoffs[-1] if handoffs else builder
        handoff = controller._role_with_context(name, instruction, choices, evidence, previous,
                                               directory / name.lower(), env, knowledge)
        handoffs.append(handoff)
        return handoff

    options = feedback_loop.repair_options(before)
    repair, candidates = controller._diagnose_and_select(before, options, planner["choice"], role)
    diagnostic = handoffs[0]
    diagnostic_proof = check_delivery(diagnostic, knowledge)
    packet = feedback_loop.read_json(Path(diagnostic["input_path"]))
    require(packet["evidence"]["metrics"] == before["metrics"] and packet["evidence"]["pvs"] == before["pvs"]
            and packet["evidence"]["artifacts"] == before["evidence"]
            and diagnostic["predecessor_sha256"] == builder["handoff_sha256"], "Diagnosis evidence differs")
    repair_packet = feedback_loop.read_json(Path(repair["input_path"]))
    selected = next(o for o in options if o["parameter"] == repair["choice"])
    require(repair["predecessor_sha256"] == diagnostic["handoff_sha256"]
            and repair_packet["evidence"]["recommended_parameter"] == diagnostic["choice"]
            and repair_packet["evidence"]["artifacts"] == selected["baseline_evidence"] == before["evidence"]
            and repair_packet["evidence"]["metrics"] == before["metrics"]
            and "retrieved_knowledge" not in repair_packet["evidence"]
            and repair_packet["choices"] == candidates and candidates[repair["choice"]]["new_mm"] == selected["new_mm"],
            "Repair handoff no longer matches the current solve or allowed candidate")
    require(feedback_loop.inspect_run(baseline) == before, "Source baseline changed")
    plan_packet = feedback_loop.read_json(Path(planner["input_path"]))
    preserved = planner["choice"] == "balance" and set(plan_packet["choices"]) == {"balance", "unsupported"}
    result = {"verified": preserved, "purpose": "Knowledge delivery, diagnostic and candidate selection only",
              "additional_hfss_solves": 0, "workflow": workflow, "knowledge": knowledge,
              "planner": planner_proof, "diagnostician": diagnostic_proof,
              "explicit_balance_priority_preserved": preserved, "retrieval_verified": retrieval,
              "repair": repair, "selected_candidate": selected, "candidate_dispatched": False,
              "current_hfss_evidence": before["evidence"], "current_pvs": before["pvs"],
              "all_constraints_passed": before["passed"]}
    if previous_check:
        previous_check = Path(previous_check).resolve(strict=True)
        prior = feedback_loop.read_json(previous_check)
        prior_input = feedback_loop.read_json(Path(prior["planner"]["input_path"]))
        require(prior_input["evidence"]["user_task"] == task and prior["planner"]["choice"] != "balance"
                and prior["current_hfss_evidence"] == before["evidence"], "Prior check differs in task or baseline")
        result["previous_priority_mismatch"] = {"path": str(previous_check), "sha256": controller.digest(previous_check),
                                               "observed_choice": prior["planner"]["choice"], "requested": "balance"}
    controller.save(directory / "verification.json", result)
    require(result["explicit_balance_priority_preserved"], "Planner missed the explicit output-balance priority")
    return directory / "verification.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=str(feedback_loop.ARCHIVE / "baseline_002"))
    parser.add_argument("--compare-with", type=Path)
    args = parser.parse_args()
    print(verify(args.baseline, args.compare_with))
