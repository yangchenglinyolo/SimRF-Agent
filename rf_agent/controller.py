"""Route live DSH role decisions to the controlled builder and feedback loop."""
import hashlib
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from . import builder, feedback_loop
from .session import PHASE, ROOT, runtime

TOOLS = {
    "Planner": "rf_plan_design",
    "Builder": "rf_prepare_baseline",
    "Diagnostician": "rf_diagnose_failed_constraints",
    "Repair": "rf_request_repair_solve",
}
PROTOCOL = ROOT / "phase0/evaluation_protocol.json"
PROFILE = Path(__file__).with_name("design-profile.patch.yml")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    feedback_loop.save(path, data)


def role_turn(role, instruction, options, evidence, previous, directory, runtime_options):
    """Submit one typed action, then correlate the native Session, CLI, and immutable input."""
    from dsh_local_session import run_session
    directory.mkdir()
    predecessor = {} if previous is None else {
        key: previous[key] for key in ("role", "choice", "rationale", "session_id", "handoff_sha256")}
    packet = {"role": role, "instruction": instruction, "choices": options,
              "evidence": evidence, "previous_handoff": predecessor}
    input_path = directory / "input.json"
    save(input_path, packet)
    ticket = {"role": role, "choices": list(options), "packet_sha256": digest(input_path),
              "predecessor_sha256": predecessor.get("handoff_sha256")}
    operation = TOOLS[role]
    prompt = (f"Role: {role}. {instruction}\nUse {operation} exactly once with choice and rationale. "
              "Choose one exact key from choices. A hypothesis is provisional until an HFSS solve.\n"
              + json.dumps(packet, ensure_ascii=False))
    for attempt in (1, 2):
        folder = directory / f"attempt_{attempt}"
        stream, native, artifact = run_session(**runtime_options, task=prompt, files={}, output=folder,
            profiles=[PHASE/"local_read.patch.yml", PROFILE],
            environment={"RF_DSH_ROOT": str(runtime_options["dsh"]), "RF_ROLE_TICKET": json.dumps(ticket)})
        headers = [e["data"]["header"] for e in native if e["type"] == "request/header"]
        if not headers or any(h["config"]["model"] != runtime_options["model"] or
                h["config"]["provider"] != "rf-local" or [t["name"] for t in h["tools"]] != [operation]
                for h in headers):
            raise ValueError("Role model selection or tool isolation failed")
        calls = [e["data"] for e in native if e["type"] == "tool/call"]
        results = [e["data"] for e in native if e["type"] == "tool/result"]
        cli_calls = [r for r in stream if r["type"] == "tool_call"]
        cli_results = [r for r in stream if r["type"] == "tool_result"]
        if (stream[-1].get("reason", {}).get("kind") == "completed" and
                len(calls) == len(results) == len(cli_calls) == len(cli_results) == 1 and
                not results[0]["message"]["isError"] and cli_results[0]["status"] == "completed"):
            break
        prompt += f"\nYour previous attempt produced no usable handoff. Call {operation} once, using " \
                  "only choice and rationale, then stop."
    else:
        raise RuntimeError(f"{role} failed to submit one valid action; inspect {directory}")
    call, result, wire = calls[0], results[0], cli_calls[0]
    meta = result["meta"]
    args = json.loads(call["arguments"])
    if (call["name"] != operation or wire["tool"] != operation or wire["input"] != args or
        call["callId"] != result["message"]["toolCallId"] or call["callId"] != wire["callId"] or
        cli_results[0]["callId"] != wire["callId"] or meta["packet_sha256"] != digest(input_path) or
        meta["predecessor_sha256"] != ticket["predecessor_sha256"] or meta["role"] != role or
        meta["status"] != "queued" or meta["operation"] != operation or meta["choice"] not in options or
        args != {"choice":meta["choice"], "rationale":meta["rationale"]}):
        raise ValueError("Uncorrelated or unauthorized role operation")
    record = {**meta, "session_id": native[0]["id"], "call_id": call["callId"], "model": runtime_options["model"],
              "native_session": str(artifact), "session_sha256": digest(artifact), "input_path": str(input_path),
              "stream_path": str(folder/"stream.jsonl"), "stream_sha256": digest(folder/"stream.jsonl")}
    file = directory/"handoff.json"
    save(file, record)
    return {**record, "handoff_path": str(file), "handoff_sha256": digest(file)}


def _retrieve_context(task, directory, options):
    from .knowledge import retrieve_for_role

    result = retrieve_for_role(task, output_dir=directory, runtime_options=options,
                               layer="L2", kind="method", status="published", limit=1)
    if result["status"] != "OK":
        raise RuntimeError(f"Knowledge retrieval did not complete: {result.get('error_code', result['status'])}")
    path = Path(result["session_path"]).resolve(strict=True)
    if result["tool"] != "rf_query_knowledge" or digest(path) != result["session_sha256"]:
        raise ValueError("Unverified knowledge retrieval session")
    cards = []
    for source in result["cards"]:
        if (source["layer"] != "L2" or source["kind"] != "method" or source["status"] != "published"
                or source["current_device_performance_evidence"] is not False
                or not all(source.get(k) for k in ("id", "revision", "source", "locator", "scope", "source_sha256"))):
            raise ValueError("Retrieved card lacks verified applicability, source, or publication status")
        entry = {k: source[k] for k in ("id", "revision", "source", "source_sha256", "locator", "scope", "summary", "use")}
        for k in ("notice", "repair", "validation"):
            if source.get("details", {}).get(k):
                entry[k] = source["details"][k]
        cards.append(entry)
    from .case_library import find, get
    cases = []
    for hit in find(task, limit=3)["cases"]:
        try:
            case = get(hit["id"])["case"]
        except (ValueError, OSError):
            continue
        cases.append({**hit, "scope": case["details"]["scope"], "source_sha256": case["source_sha256"]})
    return {"status": "MATCHED" if cards else "NO_MATCH", "query": result["query"], "cards": cards,
            "historical_cases": cases,
            "tool": result["tool"], "session_path": str(path), "session_sha256": result["session_sha256"],
            "session_id": result["session_id"], "call_id": result["call_id"],
            "db_sha256": result["db_sha256"], "source_lock_sha256": result["source_lock_sha256"],
            "use_boundary": "Candidate methods only. Compute performance and scores from the current HFSS solve and its S4P."}


def _role_with_context(name, instruction, choices, evidence, previous, directory, env, knowledge):
    if knowledge is not None and name in {"Planner", "Diagnostician"}:
        evidence = {**evidence, "retrieved_knowledge": knowledge}
        if name == "Planner":
            priority = _explicit_priority(evidence["user_task"])
            if priority:
                choices = {k: v for k, v in choices.items() if k in {priority, "unsupported"}}
                evidence["user_requested_priority"] = priority
                instruction += (" Honor the user's explicit diagnostic priority. Choose unsupported only if the "
                                "requested physical design is incompatible.")
        if knowledge["cards"] or knowledge.get("historical_cases"):
            instruction += (" Cite the ID of any relevant method or historical case you use. "
                            "Use historical cases to propose checks and hypotheses within their scope. "
                            "Evaluate the current design using its own HFSS evidence.")
    return role_turn(name, instruction, choices, evidence, previous, directory, env)


def _explicit_priority(task):
    """Only bind an unambiguous request when the optional knowledge-enabled planner is active."""
    families = {
        "balance": r"\b(?:amplitude|quadrature|imbalance|balance|phase)\b|幅相|幅度|振幅|正交|相位|平衡",
        "matching": r"\b(?:match(?:ing)?|mismatch|isolation|return loss|s11|s41)\b|匹配|回波|回损|隔离",
    }

    def mentioned(text):
        return {name for name, pattern in families.items() if re.search(pattern, text, re.IGNORECASE)}

    all_families = mentioned(task)
    if len(all_families) == 1:
        if re.search(r"\b(?:do not|ignore|exclude|avoid|without)\b.{0,30}(?:match|return loss|isolation|amplitude|"
                     r"phase|balance|quadrature)|(?:不考虑|忽略|不要求|排除|不要).{0,12}(?:匹配|隔离|幅相|相位|平衡)",
                     task, re.IGNORECASE):
            return None
        return all_families.pop()
    if not all_families:
        return None
    priorities = set()
    for part in re.split(r"[,;:.，；。]|\bover\b|\brather than\b|\binstead of\b|同时兼顾|兼顾|其次|而非|而不是",
                         task, flags=re.IGNORECASE):
        # Mixed unranked lists such as "prioritize matching and balance" keep both options.
        for marker in re.finditer(r"\b(?:prioriti[sz](?:e|ing)|focus(?:ing)? on|primary objective is|first priority is)"
                                  r"\b|优先(?:考虑|改善|优化)?|重点(?:关注)?|主要关注|只做|首要目标(?:是|为)?",
                                  part, re.IGNORECASE):
            if re.search(r"(?:不|并非|不要|\bdo not |\bwithout )$", part[:marker.start()], re.IGNORECASE):
                continue
            priorities.update(mentioned(part[marker.end():]) or mentioned(part[:marker.start()]))
        if re.search(r"\bfirst\s*$", part.strip(), re.IGNORECASE):
            priorities.update(mentioned(part))
    return priorities.pop() if len(priorities) == 1 else None


def _plan(task, max_repairs, role):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    return role("Planner", "Plan the engineering diagnostic priority for the user's four-port branchline task. "
                "Use unsupported only when the requested topology, operating band or physical goal is incompatible.",
                {"matching":"Prioritize matching and isolation across the target band.",
                 "balance":"Prioritize amplitude and quadrature balance of through and coupled ports.",
                 "unsupported":"Decline an incompatible design or solver request."},
                {"user_task":task, "topology":builder.TOPOLOGY, "band_ghz":protocol["frequency"]["target_band"],
                 "metrics":protocol["metrics"], "repairs_available":max_repairs})


def _diagnose(snapshot, proposals, priority, role):
    evidence = {"artifacts":snapshot["evidence"], "run_id":snapshot["run_id"], "features":snapshot["features"],
                "metrics":snapshot["metrics"], "pvs":snapshot["pvs"], "priority":priority}
    option_by_param = {p["parameter"]: p for p in proposals}
    hypotheses = {key: {"hypothesis":p["hypothesis"], "expected_response":p["expected_response"]}
                  for key,p in option_by_param.items()}
    diag = role("Diagnostician", "Using the failed metrics and the HFSS curve features, select the parameter "
                "whose physical hypothesis should be tested first. Explain which observed feature led to the choice.",
                hypotheses, evidence)
    return diag, option_by_param, evidence


def _diagnose_and_select(snapshot, proposals, priority, role):
    diag, option_by_param, evidence = _diagnose(snapshot, proposals, priority, role)
    candidates = {key: {"old_mm":p["old_mm"],"new_mm":p["new_mm"], "expected_response":p["expected_response"]}
                  for key,p in option_by_param.items()}
    repair = role("Repair", "Choose one bounded, single-parameter intervention to verify by HFSS. "
                  "Consider the diagnosis, proposed changes and expected effect on the failed constraints.",
                  candidates, {**evidence, "recommended_parameter":diag["choice"]})
    return repair, candidates


def run_repair_roles(snapshot, proposals, *, output_dir, priority="balance", runtime_options=None):
    """Run the design controller's live diagnosis and repair policy without launching an HFSS solve.

    Returns both Session-linked handoffs in order. The last handoff's 'choice'
    selects the actual candidate to execute in a separately budgeted experiment.
    """
    if not proposals:
        raise ValueError("No vetted HFSS intervention available")
    sys.path.insert(0, str(PHASE))
    options = runtime_options or runtime()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    handoffs = []
    def role(name, instruction, choices, evidence):
        previous = handoffs[-1] if handoffs else None
        current = role_turn(name, instruction, choices, evidence, previous,
                            directory/f"{len(handoffs)+1:02}_{name.lower()}", options)
        handoffs.append(current)
        return current
    _diagnose_and_select(snapshot, proposals, priority, role)
    return [{**handoff, "session_path": handoff["native_session"]} for handoff in handoffs]


def run_agent(task, *, baseline_dir=None, max_repairs=1, bounds_mm=None, knowledge=False):
    """Run one four-role branchline design workflow and return verified artifact references."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("A non-empty RF task is required")
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError("max_repairs must be a non-negative integer")
    if type(knowledge) is not bool:
        raise ValueError("knowledge must be a boolean")
    from .device_families import check_native_task
    check_native_task("branchline", task, max_repairs=max_repairs)
    from .records import register_run
    sys.path.insert(0, str(PHASE))
    env = runtime()
    job_id = "ma_" + uuid4().hex[:12]
    job = builder.ARCHIVE/"controller"/job_id
    job.mkdir(parents=True)
    summary = {"status": "running", "workflow_id": job_id, "task": task, "max_repairs": max_repairs,
               "working_dir": str(job), "protocol": str(PROTOCOL), "protocol_sha256": digest(PROTOCOL),
               "roles": [], "operations": [], "registrations": []}
    journal = job/"workflow.json"
    save(journal, summary)

    def role(name, instruction, choices, evidence):
        prior = summary["roles"][-1] if summary["roles"] else None
        handoff = _role_with_context(name, instruction, choices, evidence, prior,
                                     job/f"{len(summary['roles'])+1:02}_{name.lower()}", env, summary.get("knowledge"))
        summary["roles"].append(handoff)
        save(journal, summary)
        return handoff

    def register(directory):
        path = Path(directory).resolve()
        objs = register_run(path)
        report_file = path / "records/FeedbackReport.json"
        summary["registrations"].append({"run_id": path.name, "simulation_id": objs["SimulationResult"]["id"],
                                         "report": str(report_file), "report_sha256": digest(report_file)})

    try:
        if knowledge:
            try:
                summary["knowledge"] = _retrieve_context(task, job/"knowledge_retrieval", env)
            except Exception as exc:
                summary["knowledge"] = {"status": "RETRIEVAL_ERROR", "error": str(exc),
                                        "output_dir": str(job/"knowledge_retrieval")}
                raise
            save(journal, summary)
        plan = _plan(task, max_repairs, role)
        if plan["choice"] == "unsupported":
            summary.update(status="unsupported", reason=plan["rationale"])
            return summary
        seed = builder.baseline_ir()
        if baseline_dir is not None:
            first = feedback_loop.inspect_run(baseline_dir)
            choices = {"reuse_verified":"Open this existing, converged baseline and preserve its solved Geometry IR."}
            build_evidence = {"geometry_ir":first["geometry_ir"], "artifacts":first["evidence"]}
        else:
            choices = {"reference_seed":"Build the supplied 0.1 mm-grid reference geometry.",
                       "longer_seed":"Increase the seed arm length by 0.1 mm; evaluate this candidate through HFSS."}
            build_evidence = {"seed_ir":seed, "grid_mm":0.1}
        b = role("Builder", "Select the initial geometry operation within this project's 0.1 mm grid.",
                 choices, build_evidence)
        if baseline_dir is None:
            if b["choice"] == "longer_seed":
                seed["parameters"]["arm_length_mm"] = round(seed["parameters"]["arm_length_mm"] + 0.1, 1)
            builder.validate_ir(seed)
            ev = builder.build_and_solve(seed, job_id + "_baseline")
            baseline_dir = ev["archive_dir"]
            first = feedback_loop.inspect_run(baseline_dir)
        register(baseline_dir)
        summary.update(baseline=first["evidence"], baseline_run=first["run_id"])
        summary["operations"].append({"role":"Builder","call_id":b["call_id"],"choice":b["choice"],
                                      "result":first["evidence"], "geometry_ir":first["geometry_ir"]})
        save(journal, summary)

        def choose_repair(snapshot, proposals):
            repair, candidates = _diagnose_and_select(snapshot, proposals, plan["choice"], role)
            summary["operations"].append({"role":"Repair", "call_id":repair["call_id"], "choice":repair["choice"],
                                          "candidate":candidates[repair["choice"]], "baseline":snapshot["evidence"]})
            save(journal, summary)
            return repair["choice"]

        trace = feedback_loop.run_feedback(baseline_dir, job_id, max_repairs=max_repairs, choose_repair=choose_repair,
                                           bounds_mm=bounds_mm)
        if trace["status"] != "completed":
            raise RuntimeError(f"Feedback loop did not complete: {trace['status']}")
        decisions = [op for op in summary["operations"] if op["role"] == "Repair"]
        trials = [e for e in trace["events"] if e["type"] == "repair"]
        if len(trials) != len(decisions):
            raise ValueError("Unmatched role decision or HFSS trial")
        for decision, trial in zip(decisions, trials):
            if (trial["status"] != "hfss_verified" or decision["choice"] != trial["proposal"]["parameter"] or
                decision["candidate"]["new_mm"] != trial["proposal"]["new_mm"] or
                decision["baseline"] != trial["proposal"]["baseline_evidence"]):
                raise ValueError("Chosen repair does not match the solved intervention")
            run = feedback_loop.inspect_run(trial["result"]["run_dir"])
            decision.update(result=run["evidence"], decision=trial["comparison"]["decision"])
            register(run["run_dir"])
        current = first if trace["current_run"] == first["run_id"] else feedback_loop.inspect_run(
            builder.ARCHIVE/trace["current_run"])
        summary.update(status="completed", current_run=current["run_id"], current_evidence=current["evidence"],
                      metrics=current["metrics"], pvs=current["pvs"], all_constraints_passed=current["passed"],
                      repair_solves=trace["repair_solves"], accepted_repairs=trace["accepted_repairs"],
                      trajectory_path=str(builder.ARCHIVE/"feedback"/job_id/"trajectory.json"))
        return summary
    except Exception as exc:
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["workflow_path"] = str(journal)
        save(journal, summary)
