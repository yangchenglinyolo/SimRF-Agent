"""Cold replay of the six-arm, one-repair HFSS experiment; writes only its verification report."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import skrf

from . import builder, feedback_loop as fb, records

ROOT = builder.ROOT
PROTOCOL = ROOT / "benchmarks/pvda/frozen_protocol.json"
SCORE = ROOT / "phase0/evaluation_protocol.json"
FROZEN_PROTOCOL_HASH = "7ff658398db698e4485d4f9ba03d6abb202f29840aeb83093bb6523acf73a258"
FROZEN_SCORE_HASH = "9e65cf9d7cd20787b31af528409489e051d14a0328e04ff6288e9753ab192e91"
MASKS = {"default": (False, False, "none", False, False), "tools": (True, False, "none", False, False),
         "pvs": (True, True, "none", False, False), "rule": (True, True, "rule", False, False),
         "pvda_open": (True, True, "hypotheses", True, False), "full": (True, True, "hypotheses", True, True)}
BLIND_PERSONA = "Answer the engineering task by choosing one legal candidate and following the requested output format."
ROLE_PERSONA = ("You are the assigned RF design specialist. Use your single role tool exactly once. "
                "Choose a listed action using the supplied evidence. After the tool returns, end the turn.")
ROLE_INSTRUCTIONS = {
    "Diagnostician": ("Using the failed metrics and the HFSS curve features, select the parameter whose physical "
                      "hypothesis should be tested first. Explain which observed feature led to the choice."),
    "Repair": ("Choose one bounded, single-parameter intervention to verify by HFSS. "
               "Consider the diagnosis, proposed changes and expected effect on the failed constraints."),
}
ROLE_TOOLS = {"Diagnostician": "rf_diagnose_failed_constraints", "Repair": "rf_request_repair_solve"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(left, right, name):
    # The JavaScript Session serializes 10.0 as 10. Preserve booleans as a
    # distinct JSON type and keep finite numbers numerically comparable.
    def comparable(v):
        if isinstance(v, dict):
            return ("object", {k:comparable(x) for k,x in v.items()})
        if isinstance(v, list):
            return ("array", [comparable(x) for x in v])
        if type(v) in (int,float):
            require(math.isfinite(v), name)
            return ("number",v)
        return (type(v),v)
    require(comparable(left)==comparable(right), name)


def near(a, b, name):
    require(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10), name)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(run_id, protocol):
    """Check four-object provenance; independently recalculate each endpoint using scikit-rf."""
    require(isinstance(run_id, str) and builder.SAFE_NAME.fullmatch(run_id), "invalid archived run ID")
    folder = builder.ARCHIVE / run_id
    snap = fb.inspect_run(folder)
    feedback = records.read_feedback("rf:" + run_id, snap["geometry_ir"]["design_id"])
    pair = snap["evidence"]
    for key, file in [("model", "coupler.aedt"), ("touchstone", "coupler.s4p")]:
        require(Path(pair[key+"_path"]).resolve() == (folder/file).resolve() and
                digest(folder/file) == pair[key+"_sha256"], run_id + " source pair")
    equal(snap["metrics"], feedback["metrics"], run_id + " registered metrics")
    net = skrf.Network(str(folder/"coupler.s4p"))
    freq = net.f / 1e9
    mask = (freq >= 3.1-1e-10) & (freq <= 3.9+1e-10)
    freq, s = freq[mask], net.s[mask]
    require(net.nports == 4 and np.allclose(net.z0, 50) and len(freq) == 161 and
            np.allclose(freq, np.linspace(3.1, 3.9, 161)), run_id + " sweep")
    db = lambda x: 20*np.log10(np.maximum(np.abs(x), 1e-15))
    s21, s31 = s[:, 1, 0], s[:, 2, 0]
    phi = (np.angle(s21 / s31, deg=True) + 180) % 360 - 180
    curves = {"return_loss_db": -db(s[:, 0, 0]), "coupling_error_db": abs(db(s21) + 10*np.log10(2)),
              "isolation_db": -db(np.maximum(abs(s[:, 3, 0]), abs(s[:, 1, 2]))),
              "amplitude_imbalance_db": abs(db(s21/s31)), "phase_imbalance_deg": abs(phi - 90)}
    specs = protocol["metrics"]
    equal(sorted(curves), sorted(specs), "metric protocol")
    equal(sorted(curves), sorted(row["metric"] for row in snap["metrics"]), run_id + " metric names")
    violations = []
    for row in snap["metrics"]:
        key = row["metric"]
        threshold, low = specs[key]["threshold"], specs[key]["direction"] == "gte"
        series = curves[key]
        extreme = float(np.min(series) if low else np.max(series))
        index = int(np.argmin(abs(freq-row["worst_frequency_ghz"])))
        near(freq[index], row["worst_frequency_ghz"], key+" frequency")
        near(series[index], extreme, key+" extremum frequency")
        near(row["worst_value"], extreme, key+" worst value")
        violation = max(0.0, threshold-extreme if low else extreme-threshold)
        near(row["violation"], violation, key+" violation")
        require(row["threshold"] == threshold and row["unit"] == specs[key]["unit"] and
                row["passed"] is (violation <= 1e-12), key+" specification")
        violations.append(violation/max(abs(threshold), 1.0))
    near(snap["pvs"], math.exp(-sum(violations)), run_id + " independent PVS")
    require(snap["passed"] is all(r["passed"] for r in snap["metrics"]), run_id + " all constraints")
    return snap


def read_session(path, model, tools, prompt, persona):
    stream_file = path.with_name("stream.jsonl")
    ev, wire = ([json.loads(row) for row in p.read_bytes().splitlines() if row] for p in (path, stream_file))
    data = lambda kind: [e["data"] for e in ev if e["type"] == kind]
    sid = ev[0]["id"]
    require(ev[0]["type"] == "session" and wire[0]["sessionId"] == wire[-1]["sessionId"] == sid, "native/CLI Session")
    headers = data("request/header")
    require(headers and all(h["header"]["config"]["model"] == model and h["header"]["config"]["provider"] == "rf-local"
            and [t["name"] for t in h["header"].get("tools", [])] == tools for h in headers), "capability mask or model")
    equal([m["message"]["content"] for m in data("system/message")], [[dict(type="text", text=persona)]], "system prompt")
    users = data("user/message")
    equal([e["content"] for e in users if e["source"]["kind"] == "user"], [[dict(type="text", text=prompt)]], "blinded prompt")
    for u in users:
        if u["source"]["kind"] == "user":
            continue
        require(u["source"]["kind"] == "runtime-context" and
                [x["name"] for x in u["source"]["sections"]] == ["working-directory:current"] and
                all("rf-dsh-" in x["text"] for x in u["source"]["sections"]) and
                not any("coupler." in x["text"] for x in u["content"]), "unexpected runtime context")
    calls, results = data("tool/call"), data("tool/result")
    wc = [x for x in wire if x["type"] == "tool_call"]
    wr = [x for x in wire if x["type"] == "tool_result"]
    require(len(calls) == len(results) == len(wc) == len(wr), "unmatched tool calls")
    for c, r, c2, r2 in zip(calls, results, wc, wr):
        require(c["name"] in tools and c["name"] == c2["tool"] and
                c["callId"] == c2["callId"] == r2["callId"] == r["message"]["toolCallId"] and
                json.loads(c["arguments"]) == c2["input"] and
                r["message"]["content"] == [{"type":"text","text":r2["result"]}], "unauthorized tool call or unmatched result")
    require(all(m["message"]["source"].get("provider") == "rf-local" and m["message"]["source"].get("model") == model
                for m in data("assistant/message")), "wrong assistant identity")
    tail = wire[-1]
    complete = tail.get("reason", {}).get("kind") == "completed"
    native_text = "".join(i["text"] for i in data("assistant/message")[-1]["message"]["content"] if i["type"]=="text")
    require(data("turn/end")[-1]["reason"] == tail["reason"] and native_text == tail["text"], "DSH outcome")
    return {"id":sid, "path":str(path), "sha256":digest(path), "stream_sha256":digest(stream_file), "created_ms":ev[0]["createdAt"],
            "end_ms":ev[-1]["time"], "complete":complete, "text":native_text, "calls":calls, "results":results}


def session_summary(s):
    return {k:s[k] for k in ("id", "path", "sha256", "stream_sha256", "created_ms", "end_ms")}


def observation(method, before, repairs):
    if not method["rf_tool"]:
        return {}
    info = {k:before["evidence"][k] for k in ("model_path", "touchstone_path")}
    info["metrics"] = before["metrics"]
    if method["pvs"]:
        info["pvs"] = before["pvs"]
    if method["diagnosis"] != "none":
        center = before["features"]["feature_center_ghz"]
        info.update(feature_center_ghz=center, rule_diagnosis="feature_center_above_target" if center>3.5 else "feature_center_at_or_below_target")
    if method["directed"]:
        info.update(features=before["features"], competing_hypotheses=[o["hypothesis"] for o in repairs])
    return info


def role_sessions(folder, claims, before, repairs, model):
    previous = {}
    sessions = []
    fixed = {"artifacts":before["evidence"], "run_id":before["run_id"], "features":before["features"],
             "metrics":before["metrics"], "pvs":before["pvs"], "priority":"balance"}
    require(len(claims) == 2, "two physical reasoning roles required")
    for idx,(role, h) in enumerate(zip(ROLE_TOOLS, claims), 1):
        root = folder/"roles"/f"{idx:02}_{role.lower()}"
        tool = ROLE_TOOLS[role]
        inp, handoff = root/"input.json", root/"handoff.json"
        record = read(handoff)
        such = dict(record, handoff_path=str(handoff), handoff_sha256=digest(handoff), session_path=record["native_session"])
        equal(h, such, role+" handoff")
        keys = ("hypothesis","expected_response") if idx==1 else ("old_mm","new_mm","expected_response")
        choices = {o["parameter"]:{k:o[k] for k in keys} for o in repairs}
        packet = {"role":role, "instruction":ROLE_INSTRUCTIONS[role], "choices":choices, "evidence":dict(fixed),
                  "previous_handoff": previous}
        if idx==2:
            packet["evidence"]["recommended_parameter"] = previous["choice"]
        equal(read(inp), packet, role+" baseline-only packet")
        prompt = (f"Role: {role}. {ROLE_INSTRUCTIONS[role]}\nUse {tool} exactly once with choice and rationale. "
                  "Choose one exact key from choices. A hypothesis is provisional until an HFSS solve.\n" +
                  json.dumps(packet, ensure_ascii=False))
        attempts = sorted(root.glob("attempt_*/session.v4.jsonl"))
        require(1 <= len(attempts) <= 2, "role attempt count")
        for path in attempts:
            # Serialization order is part of the prompt, so use the actual validated packet.
            actual_prompt = prompt[:prompt.index("\n{")+1] + json.dumps(read(inp), ensure_ascii=False)
            if path.parent.name != "attempt_1":
                actual_prompt += (f"\nYour previous attempt produced no usable handoff. Call {tool} once, using "
                                  "only choice and rationale, then stop.")
            s = read_session(path, model, [tool], actual_prompt, ROLE_PERSONA)
            sessions.append(session_summary(s))
        require(s["complete"] and len(s["calls"]) == 1 and str(path) == h["native_session"] and s["id"] == h["session_id"] and
                digest(inp) == h["packet_sha256"] and s["sha256"] == h["session_sha256"] and
                s["stream_sha256"] == h["stream_sha256"] and str(inp)==h["input_path"] and
                str(path.with_name("stream.jsonl")) == h["stream_path"] and h["model"] == model, role+" session/packet bindings")
        c, result = s["calls"][0], s["results"][0]
        args = json.loads(c["arguments"])
        require(h["call_id"] == c["callId"] and not result["message"]["isError"] and args == {"choice":h["choice"],"rationale":h["rationale"]}
                and h["choice"] in choices and h["rationale"].strip(), role+" submitted action")
        meta = {"status":"queued", "role":role, "operation":tool, **args, "packet_sha256":digest(inp),
                "predecessor_sha256":previous.get("handoff_sha256")}
        equal(meta, result["meta"], role+" result metadata")
        equal(json.loads(result["message"]["content"][0]["text"]), {"status":"queued","choice":h["choice"]}, role+" result content")
        for k,v in meta.items():
            equal(h[k], v, role+" handoff "+k)
        previous = {key:h[key] for key in ("role","choice","rationale","session_id","handoff_sha256")}
    return sessions, previous["choice"]


def replay_selection(folder, method, claim, before, specs, model):
    packet = read(folder/"experiment_input.json")
    repairs = fb.repair_options(before) if method["directed"] else []
    allowed = observation(method, before, repairs)
    dims = before["geometry_ir"]["parameters"]
    if method["directed"]:
        choices = {f"A{i:02}":{k:r[k] for k in ("parameter", "new_mm", "hypothesis", "expected_response")}
                   for i,r in enumerate(repairs, 1)}
    else:
        moves = [(k,n) for k,span in [("arm_length_mm",13),("series_width_mm",2)]
                 for n in range(-span,span+1) if n]
        choices = {f"A{i:02}":dict(parameter=k, new_mm=round(dims[k]+n/10, 1)) for i,(k,n) in enumerate(moves,1)}
    public = {"task":"Repair target-band matching, equal split, isolation and +90-degree quadrature.",
              "reference_ghz":3.5, "band_ghz":[3.1,3.9], "geometry":dims, "requirements":specs, "choices":choices}
    equal(packet, dict(method=method, public=public, permitted_observation=allowed), "method mask, baseline or action set")
    code = claim["choice"]
    require(code in choices, "unlisted action")
    equal(claim["intervention"], choices[code], "intervention differs from selection")
    if method["directed"]:
        sessions, choice = role_sessions(folder, claim["role_handoffs"], before, repairs, model)
        require(choice == choices[code]["parameter"] and claim["tool_calls"] == 2, "directed action differs from repair role")
    else:
        prompt = ("Select one candidate from this JSON for the four-port branchline coupler. End with a single line "
                  "CHOICE=Axx, replacing Axx with one listed ID. " + json.dumps(packet["public"]))
        tools = ["rf_observe_baseline"] if method["rf_tool"] else []
        if tools:
            prompt = "First call rf_observe_baseline once with {} to get your observations. " + prompt
        sessions = []
        paths = sorted(folder.glob("attempt_*/session.v4.jsonl"))
        require(1 <= len(paths) <= 3, "number of selection attempts")
        for i,path in enumerate(paths, 1):
            require(path.parent.name == f"attempt_{i}", "missing selection attempt")
            s = read_session(path, model, tools, prompt, BLIND_PERSONA)
            for call, result in zip(s["calls"], s["results"]):
                equal(json.loads(call["arguments"]), {}, "baseline observation must be unparameterized")
                equal(result["meta"], allowed, "observation metadata, including mask")
                equal(json.loads(result["message"]["content"][0]["text"]), allowed, "model-visible observation")
                require(not result["message"]["isError"], "failed baseline observation")
            sessions.append(session_summary(s))
            prompt += "\nReturn exactly one of the listed identifiers on the last line as CHOICE=Axx."
        ids = {x.upper() for x in re.findall(r"\bCHOICE\s*=\s*(A\d\d)\b", s["text"], re.I)}
        require(s["complete"] and ids == {code} and len(s["calls"]) == claim["tool_calls"]
                and bool(s["calls"]) == bool(tools), "native selection, completion or tool count")
    require(len(sessions) == claim["attempts"] and claim["session"] == sessions[-1]["path"] and
            claim["session_sha256"] == sessions[-1]["sha256"], "proposal session or attempt count")
    return sessions


def start_time(folder):
    profile = (folder/"solver_profile.prof").read_text(errors="replace")
    stamp = re.search(r"Solution Process\s+Start Time:\s*([\d/]+ [\d:]+)", profile)
    require(stamp is not None, "native solve start timestamp missing")
    # AEDT native profiles use the local clock of this Windows host (Asia/Shanghai).
    local = datetime.strptime(stamp[1], "%m/%d/%Y %H:%M:%S")
    return int(local.replace(tzinfo=timezone(timedelta(hours=8))).timestamp()*1000)


def conditions(run_id):
    native = read(builder.ARCHIVE / run_id / "evidence.json")
    setup = native["preflight"]
    return {**{k:native[k] for k in ("solver", "pyaedt_version", "builder_sha256", "hfss_common_sha256")},
            **{k:setup[k] for k in ("adaptive", "sweep", "material", "grid_mm", "port_roles", "radiation")}}


def verify(results):
    results = Path(results).resolve(strict=True)
    folder = results.parent
    raw = read(results)
    require(results.name=="results.json" and raw.get("status")=="completed", "completed six-arm results required")
    frozen, specs = read(PROTOCOL), read(SCORE)
    equal(frozen, raw["protocol"], "frozen protocol content changed")
    require(raw["protocol_sha256"] == digest(PROTOCOL) == FROZEN_PROTOCOL_HASH and
            raw["score_protocol_sha256"] == digest(SCORE) == FROZEN_SCORE_HASH, "frozen protocol digest")
    require(frozen["id"] == "RFDesignBench-PVDA-one-repair-v1" and frozen["baseline_shared"] is True and
            frozen["repairs_per_method"] == 1 and frozen["metric_protocol"] == specs["protocol_id"], "not the one-repair experiment")
    require([m["id"] for m in frozen["methods"]] == list(MASKS) and raw["methods"].keys() == MASKS.keys(), "arm set")
    equal(raw["same_proposal_pairs"], [["pvda_open","full"]], "designated shared proposal")
    limits = {"arm_length_mm_delta":[-1.3,1.3], "series_width_mm_delta":[-0.2,0.2], "grid_mm":0.1,
              "changed_dimensions_per_proposal":1}
    equal(frozen["design_space"], limits, "one intervention space")
    runtime = read(ROOT/"phase1/local_model_runtime.json")
    require(digest(runtime["model_path"]) == runtime["model_sha256"], "local model weights differ")
    before = score(raw["starting_run"]["run_id"], specs)
    equal(before, raw["starting_run"], "starting evidence or physical observation changed")
    require(not before["passed"] and before["protocol"]==specs["protocol_id"], "shared failing start")
    physical, sessions, arms = {}, {}, {}
    setup = conditions(before["run_id"])
    starting = {r["metric"]:r for r in before["metrics"]}
    for method in frozen["methods"]:
        key = method["id"]
        row = raw["methods"][key]
        capability = [method[k] for k in ("rf_tool","pvs","diagnosis","directed","active_verification")]
        equal(capability, list(MASKS[key]), key+" capability flags")
        require(row["label"] == method["label"] and row["budget_spent"] == 1 and
                row["shared_physical_run"] is (key=="full"), key+" label or charge")
        run_id = folder.name+"_"+("pvda_open" if key=="full" else key)
        require(row["candidate_run"] == run_id, key+" candidate is not this experiment's physical execution")
        if key == "full":
            equal(row["proposal"],raw["methods"]["pvda_open"]["proposal"],"paired proposal")
            arm_sessions = arms["pvda_open"]["session_ids"]
        else:
            logs = replay_selection(folder/key, method, row["proposal"], before, specs["metrics"], runtime["model"])
            require(not set(l["id"] for l in logs).intersection(sessions), "unintended reuse of DSH session")
            sessions.update({l["id"]:l for l in logs})
            arm_sessions = [l["id"] for l in logs]
            physical[run_id] = score(run_id, specs)
            equal(conditions(run_id), setup, key+" solver, material, mesh, sweep or software differs from shared start")
        after = physical[run_id]
        expected = json.loads(json.dumps(before["geometry_ir"]))
        expected["revision"] += 1
        move = row["proposal"]["intervention"]
        k,v = move["parameter"], move["new_mm"]
        delta_mm = v - expected["parameters"][k]
        low, high = limits[k+"_delta"]
        require(abs(delta_mm) > .05 and low-1e-10 <= delta_mm <= high+1e-10 and
                abs(10*v-round(10*v)) < 1e-9, key+" repair bounds")
        expected["parameters"][k] = v
        equal(expected, after["geometry_ir"], key+" single revised native geometry")
        require(after["evidence"]["touchstone_sha256"] != before["evidence"]["touchstone_sha256"], "stale candidate S4P")
        equal(after["evidence"], row["candidate_evidence"], key+" candidate .aedt/.s4p")
        lost = [r["metric"] for r in after["metrics"] if starting[r["metric"]]["passed"] and not r["passed"]]
        delta = after["pvs"] - before["pvs"]
        decision = ("accept" if delta > 1e-6 and not lost else "rollback") if key=="full" else "precommitted"
        delivered = before if decision=="rollback" else after
        expected_rule = "recheck_then_accept_or_rollback" if key=="full" else "deliver_proposed_revision"
        require(row["pre_solve_commit"] == expected_rule and row["decision"] == decision and
                row["delivered_run"] == delivered["run_id"] and row["all_constraints_passed"] is delivered["passed"],
                key+" precommit, rollback or final delivery")
        equal(row["newly_failed_metrics"], lost, key+" lost constraints")
        equal(row["delivered_evidence"], delivered["evidence"], key+" delivered .aedt/.s4p")
        for name,wanted in [("candidate_pvs",after["pvs"]),("candidate_delta_pvs",delta),("delivered_pvs",delivered["pvs"]),
                            ("delta_pvs",delivered["pvs"]-before["pvs"])]:
            near(row[name], wanted, key+" "+name)
        arms[key] = {"session_ids":arm_sessions, "logical_budget":1, "shared_physical_run":key=="full",
                     "candidate":after["evidence"], "delivered_pvs":delivered["pvs"],
                     "candidate_metrics":after["metrics"], "candidate_pvs":after["pvs"], "delivered":delivered["evidence"],
                     "delivered_metrics":delivered["metrics"], "delta_pvs":delivered["pvs"]-before["pvs"],
                     "all_constraints_passed":delivered["passed"], "decision":decision}
    # Count licensed HFSS executions by run and native start, not by the number of unique geometries.
    starts = {k:start_time(builder.ARCHIVE/k) for k in physical}
    require(len(physical)==raw["physical_solves"]==5 and sum(a["logical_budget"] for a in arms.values())==6, "solve accounting")
    published = read(builder.ARCHIVE / before["run_id"] / "evidence.json")["completed_utc"]
    baseline_time = datetime.fromisoformat(published).timestamp()*1000
    require(baseline_time < min(s["created_ms"] for s in sessions.values()), "baseline postdates a decision session")
    require(max(s["end_ms"] for s in sessions.values()) < min(starts.values()), "a proposal followed a candidate solve")
    return {"status":"verified", "results_sha256":digest(results), "benchmark_protocol_sha256":digest(PROTOCOL),
            "scoring_protocol_sha256":digest(SCORE), "model":runtime["model"], "llm_weights_sha256":runtime["model_sha256"],
            "shared_start":before["evidence"], "shared_start_metrics":before["metrics"], "starting_pvs":before["pvs"],
            "shared_start_publication_utc":published, "common_simulation_conditions":setup,
            "unique_hfss_solves":len(physical), "logical_candidate_evaluations":6, "native_solver_start_ms":starts,
            "latest_preselection_session_end_ms":max(s["end_ms"] for s in sessions.values()), "sessions":sessions,
            "methods":arms, "scikit_rf_version":skrf.__version__, "verified_utc":datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    path = parser.parse_args().results.resolve(strict=True)
    try:
        report = verify(path)
    except (KeyError, ValueError, TypeError, RuntimeError, OSError, IndexError) as exc:
        report = {"status":"failed", "error":str(exc), "results_sha256":digest(path)}
    out = path.with_name("verification.json")
    fb.save(out, report)
    print(json.dumps({"status":report["status"], "verification":str(out), "error":report.get("error")}, ensure_ascii=False))
    return 0 if report["status"]=="verified" else 1


if __name__=="__main__":
    sys.exit(main())
