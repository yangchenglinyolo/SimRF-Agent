"""Regressions for the six audit findings plus bounded recovery and cancellation."""
import copy
import io
import json
import subprocess
import sys
import threading
import time
import urllib.error
from unittest.mock import patch

import pytest

from tools.agent import contracts, design, design_spec, llm, multi_agent
from tools.agent.team_runtime import Cancelled, TeamRuntime
from tools.studio.core import TASK, dump
from tools.studio.evidence import collect
from tools.studio.processes import SOLVER_SLOT, run_process
from test_studio import studio, model_service, responses
from test_multi_agent import Client, responses as solver_responses, propose


def configure(studio, model_service):
    url, replies, requests = model_service
    studio.configure({"api_key": "test", "model": "test", "base_url": url})
    return replies, requests


@pytest.mark.parametrize("decision", ["stop", "needs_input"])
def test_a1_coordinator_can_prevent_studio_commit(studio, model_service, decision):
    replies, _ = configure(studio, model_service)
    rows = responses()
    rows[-1]["decision"] = decision
    replies.extend(rows)
    sid = studio.create()["id"]
    before = studio.load(sid)["plan"]
    studio.start_chat(sid, "讨论初步设计", background=False)
    after = studio.load(sid)
    assert after["jobs"][-1]["status"] == "DONE"
    assert after["revision"] == 1 and after["params"]["arm_end_x_mm"] == 22
    assert after["plan"] == before
    assert not after["jobs"][-1]["applied"]


def test_a2_real_current_and_historical_evidence_reaches_team(studio, model_service):
    replies, requests = configure(studio, model_service)
    replies.extend(responses())
    sid = studio.create()["id"]
    data = studio.load(sid)
    data["jobs"].append({"id": "evidence", "kind": "simulation", "status": "DONE", "revision": 1,
                         "verdict": {"status": "FAIL", "parameters": data["params"], "reason": "ISOLATION_FIXTURE_8DB"}})
    studio.save(data)
    old = design.default_params()
    old["arm_end_x_mm"] = 20
    run = studio.path(sid) / "simulations/evidence/run"
    dump(run / "001_ads_observation.json", {"status": "FAIL", "simulation_result_status": "VALID",
         "design": {"parameters": old}, "reason": "HISTORICAL_ONLY_FIXTURE"})
    studio.start_chat(sid, "解释已有仿真", background=False)
    context = json.loads(requests[0]["messages"][1]["content"])["context"]
    assert context["simulation_status"] == "CURRENT_EVIDENCE_AVAILABLE"
    assert context["solver_evidence"]["current"][0]["reason"] == "ISOLATION_FIXTURE_8DB"
    assert context["solver_evidence"]["historical"][0]["matches_current"] is False
    assert "HISTORICAL_ONLY_FIXTURE" in requests[0]["messages"][1]["content"]
    # Parameter update makes the old result historical even though the saved job revision is still 1.
    assert not collect(studio, studio.load(sid))["current"]


def test_a3_rejected_candidate_never_replaces_accepted_plan(studio, model_service):
    replies, _ = configure(studio, model_service)
    replies.extend(responses(approved=False))
    sid = studio.create()["id"]
    before = studio.load(sid)["plan"]
    studio.start_chat(sid, "讨论初步设计", background=False)
    data = studio.load(sid)
    assert data["jobs"][-1]["status"] == "DONE"
    assert data["plan"] == before and data["revision"] == 1
    assert data["discussion"]["review"]["approved"] is False
    assert data["discussion"]["candidate"]["parameters"]["arm_end_x_mm"] == 21


@pytest.mark.parametrize("wrong_spec", [False, True])
@pytest.mark.parametrize("message", ["设计一个10 GHz Wilkinson", "Design a 10 GHz Wilkinson"])
def test_a4_false_supported_flag_cannot_run_wrong_frequency(studio, model_service, wrong_spec, message):
    replies, _ = configure(studio, model_service)
    rows = responses()
    if wrong_spec:
        rows[0]["requested_task"]["center_GHz"] = 10
    ph = contracts.candidate_report(design.default_params(), TASK)["candidate_hash"]
    rows[2]["candidate_hash"] = rows[-1]["candidate_hash"] = ph
    rows[-1]["decision"] = "stop"
    replies.extend(rows)
    sid = studio.create()["id"]
    studio.start_chat(sid, message, background=False)
    data = studio.load(sid)
    assert data["jobs"][-1]["status"] == "DONE"
    assert not data["simulation_eligible"] and data["revision"] == 1
    with pytest.raises(ValueError, match="建模范围"):
        studio.start_run(sid, {})


def test_a5_candidate_dfm_and_geometry_reach_reviewer(studio, model_service):
    replies, requests = configure(studio, model_service)
    replies.extend(responses())
    sid = studio.create()["id"]
    studio.start_chat(sid, "讨论初步设计", background=False)
    report = json.loads(requests[2]["messages"][1]["content"])["team_messages"]["candidate_checks"]
    assert report["dfm"]["checks"]
    assert report["geometry"]["min_trace_width_mm"] == .9
    assert report["parameters"]["arm_end_x_mm"] == 21
    assert report["cad_verified"] is False


def test_hard_dfm_failure_overrides_model_approval(studio, model_service, monkeypatch):
    replies, _ = configure(studio, model_service)
    replies.extend(responses())
    sid = studio.create()["id"]
    before = studio.load(sid)["plan"]
    monkeypatch.setattr(contracts.dfm, "check_design", lambda *args: {"status": "FAIL", "checks": []})
    studio.start_chat(sid, "讨论初步设计", background=False)
    data = studio.load(sid)
    assert data["jobs"][-1]["status"] == "DONE"
    assert not data["jobs"][-1]["applied"]
    assert data["revision"] == 1 and data["plan"] == before


def test_a6_empty_analyst_fails_after_one_repair():
    client = Client([{}, {}])
    with pytest.raises(multi_agent.TeamError) as error:
        propose(client)
    assert client.calls == 2
    assert error.value.record["call_count"] == 2
    assert all(row["status"] == "FAILED" for row in error.value.record["agents"])


def test_one_role_format_repair_is_recorded():
    rows = solver_responses()
    rows.insert(0, {})
    result = propose(Client(rows))
    assert result["action"] == "modify"
    assert result["llm_record"]["call_count"] == 5
    assert result["llm_record"]["agents"][0]["status"] == "FAILED"


def test_hash_mismatch_cannot_submit_different_candidate(studio, model_service):
    replies, _ = configure(studio, model_service)
    rows = responses()
    rows[2]["candidate_hash"] = "wrong-hash"
    replies.extend(rows[:3] + [rows[2]])
    sid = studio.create()["id"]
    studio.start_chat(sid, "讨论初步设计", background=False)
    assert studio.load(sid)["jobs"][-1]["status"] == "FAILED"
    assert studio.load(sid)["revision"] == 1


def test_review_rework_can_accept_only_the_revised_hash():
    rows = solver_responses()
    rejected = {**rows[2], "approved": False}
    revised = copy.deepcopy(rows[1])
    revised["patch"]["arm_end_x_mm"] = 20
    ph = contracts.candidate_report(design.apply_patch(design.default_params(), revised["patch"]), TASK)["candidate_hash"]
    result = propose(Client(rows[:2] + [rejected, revised,
                         {**rows[2], "candidate_hash": ph}, {**rows[3], "candidate_hash": ph}]))
    assert result["patch"]["arm_end_x_mm"] == 20
    assert result["llm_record"]["call_count"] == 6


def test_studio_usage_and_manual_plan_follow_revision(studio, model_service):
    replies, _ = configure(studio, model_service)
    replies.extend(responses())
    sid = studio.create()["id"]
    studio.start_chat(sid, "讨论初步设计", background=False)
    data = studio.load(sid)
    assert data["llm_usage"]["calls"] == 4
    assert data["llm_usage"]["total_tokens"] == 20
    assert data["jobs"][-1]["checkpoint"]["status"] == "DONE"
    updated = studio.update_params(sid, {"arm_end_x_mm": 20})
    assert updated["plan"]["parameter_hash"] == updated["spec"]["parameter_hash"]
    assert updated["plan"]["source"] == "MANUAL_PARAMETERS"


def test_cancel_during_model_call_discards_response(studio, monkeypatch):
    studio.configure({"api_key": "test", "model": "test"})
    sid = studio.create()["id"]
    entered, release = threading.Event(), threading.Event()

    class SlowClient:
        model = "test"
        def complete(self, **kwargs):
            entered.set()
            assert release.wait(5)
            return llm.LLMResponse(json.dumps(responses()[0]), "stub", "test", {"total_tokens": 5})

    monkeypatch.setattr("tools.studio.team_chat.llm.OpenAICompatibleClient", lambda **kwargs: SlowClient())
    studio.start_chat(sid, "讨论初步设计")
    assert entered.wait(5)
    studio.cancel(sid)
    release.set()
    deadline = time.monotonic() + 5
    while studio.load(sid)["busy"] and time.monotonic() < deadline:
        time.sleep(.02)
    data = studio.load(sid)
    assert not data["busy"] and data["jobs"][-1]["status"] == "CANCELLED"
    assert data["revision"] == 1


def test_queued_solver_cancel_never_starts_process(studio, monkeypatch):
    studio.configure({"api_key": "test", "model": "test"})
    sid = studio.create()["id"]
    with patch("tools.studio.core.run_process") as runner, SOLVER_SLOT:
        studio.start_run(sid, {})
        studio.cancel(sid)
        deadline = time.monotonic() + 5
        while studio.load(sid)["busy"] and time.monotonic() < deadline:
            time.sleep(.02)
        assert not runner.called
        assert studio.load(sid)["jobs"][-1]["status"] == "CANCELLED"


def test_cancel_running_owned_process(tmp_path):
    started = time.monotonic()
    with (tmp_path / "log.txt").open("w") as output:
        with pytest.raises(Cancelled):
            run_process([sys.executable, "-c", "import time; time.sleep(20)"], cwd=tmp_path,
                        env=__import__('os').environ.copy(), stdout=output,
                        cancelled=lambda: time.monotonic() - started > .2)
    assert time.monotonic() - started < 6


def test_task_hash_is_validated_at_solver_submission(studio):
    studio.configure({"api_key": "test", "model": "test"})
    sid = studio.create()["id"]
    with pytest.raises(ValueError, match="任务绑定"):
        studio.start_run(sid, {"task_hash": "stale"})


def test_team_call_budget_stops_before_next_request():
    client = Client([solver_responses()[0]])
    team = TeamRuntime(client, mode="simulation", params=design.default_params(), system="", context={}, max_calls=1)
    team.call("analyst", "analyze")
    with pytest.raises(llm.LLMError, match="预算"):
        team.call("designer", "design")
    assert client.calls == 1


def test_transient_http_errors_have_bounded_backoff(monkeypatch):
    requests, delays = [], []
    body = json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()
    def open_request(req, **kwargs):
        requests.append(json.loads(req.data))
        if len(requests) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "rate limited", {}, io.BytesIO(b"busy"))
        return io.BytesIO(body)
    monkeypatch.setattr("urllib.request.urlopen", open_request)
    monkeypatch.setattr("tools.agent.llm.time.sleep", delays.append)
    response = llm.OpenAICompatibleClient(model="stub", api_key="test").complete(system_prompt="", user_prompt="")
    assert response.meta["http_attempts"] == 3 and delays == [.5, 1]
    assert all(row["max_tokens"] == 2048 for row in requests)


def test_cancel_during_backoff_prevents_another_http_attempt(monkeypatch):
    calls, cancelled = [], threading.Event()
    def fail(req, **kwargs):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 429, "busy", {}, io.BytesIO(b"busy"))
    monkeypatch.setattr("urllib.request.urlopen", fail)
    monkeypatch.setattr("tools.agent.llm.time.sleep", lambda delay: cancelled.set())
    client = llm.OpenAICompatibleClient(model="stub", api_key="test")
    client.cancel_check = cancelled.is_set
    with pytest.raises(llm.LLMError, match="取消"):
        client.complete(system_prompt="", user_prompt="")
    assert len(calls) == 1


def test_restart_marks_cancelling_job_interrupted(studio):
    studio.configure({"api_key": "test", "model": "test"})
    sid = studio.create()["id"]
    studio.reserve(sid, "chat")
    studio.cancel(sid)
    restarted = type(studio)(studio.root)
    assert not restarted.load(sid)["busy"]
    assert restarted.load(sid)["jobs"][-1]["status"] == "INTERRUPTED"


def test_token_budget_stops_next_role():
    client = Client([solver_responses()[0]])
    team = TeamRuntime(client, mode="simulation", params=design.default_params(), system="", context={}, max_tokens=5)
    team.call("analyst", "analyze")
    with pytest.raises(llm.LLMError, match="预算"):
        team.call("designer", "design")
    assert client.calls == 1


def test_transport_error_is_not_mistaken_for_a_format_repair():
    class BadClient:
        model = "stub"
        calls = 0
        def complete(self, **kwargs):
            self.calls += 1
            raise llm.LLMError('LLM HTTP 401: JSON authentication error')
    client = BadClient()
    team = TeamRuntime(client, mode="simulation", params=design.default_params(), system="", context={})
    with pytest.raises(llm.LLMError, match="401"):
        team.call("analyst", "analyze")
    assert client.calls == 1 and team.records[0]["status"] == "FAILED"


def test_provider_echoed_key_is_redacted_from_records():
    class EchoClient:
        model = "stub"
        api_key = "supersecret-example"
        def complete(self, **kwargs):
            raise llm.LLMError("HTTP 401 echoed supersecret-example")
    saved = []
    team = TeamRuntime(EchoClient(), mode="simulation", params=design.default_params(),
                       system="", context={}, persist=saved.append)
    with pytest.raises(llm.LLMError):
        team.call("analyst", "analyze")
    assert "supersecret-example" not in json.dumps(saved)
    assert "supersecret-example" not in json.dumps(team.record())
