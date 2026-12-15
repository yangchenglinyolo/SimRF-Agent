import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools.agent import design, llm, multi_agent, contracts
from tools.studio.core import TASK


def candidate():
    params = design.default_params()
    params["arm_end_x_mm"] = 21
    return {"action": "modify", "patch": {k: params[k] for k in design.EDITABLE_BOUNDS},
            "reason": "隔离度未达标，保持量化线宽并调整臂长", "strategy": "retune", "confidence": 0.8}


def responses(approved=True):
    ph = contracts.candidate_report(design.apply_patch(design.default_params(), candidate()["patch"]), TASK)["candidate_hash"]
    review = {"approved": approved, "reason": "审核依据", "checks": ["几何检查"], "candidate_hash": ph}
    rows = [{"diagnosis": "低隔离", "recommendation": "修改臂长"}, candidate(), review]
    if not approved:
        rows += [candidate(), review]
    return rows + [{"decision": "execute" if approved else "stop", "reason": "审核结论", "candidate_hash": ph}]


class Client:
    model = "test-model"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        return llm.LLMResponse(json.dumps(next(self.responses)), "test", self.model,
                               {"total_tokens": 10})


def propose(client, status="FAIL"):
    return multi_agent.multi_agent_propose(
        {"status": status}, [], params=design.default_params(), client=client,
        task=TASK, design_spec=None)


def test_reviewed_candidate_and_usage():
    client = Client(responses())
    result = propose(client)
    assert result["patch"] == candidate()["patch"]
    assert result["llm_record"]["usage"]["total_tokens"] == 40
    assert [r["role"] for r in result["llm_record"]["agents"]] == [
        "analyst", "designer", "reviewer", "coordinator"]


def test_review_veto_prevents_execution():
    client = Client(responses(False))
    result = propose(client)
    assert result["action"] == "stop"
    assert result["strategy"] == "review_veto"
    assert client.calls == 6


@pytest.mark.parametrize("status", ["PASS", "INVALID"])
def test_guards_do_not_call_api(status):
    client = Client([])
    assert propose(client, status)["action"] == "stop"
    assert client.calls == 0


def test_illegal_parameters_stop_and_preserve_trace():
    bad = candidate()
    bad["patch"]["unexpected"] = 42
    with pytest.raises(multi_agent.TeamError) as error:
        propose(Client([responses()[0], bad, bad]))
    assert error.value.record["call_count"] == 3
    assert "不可编辑参数" in error.value.record["error"]


def test_compatible_http_team_round():
    replies = iter(responses())
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers.get("Authorization"),
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"choices": [{"message": {"content": json.dumps(next(replies))}}],
                               "usage": {"total_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = propose(llm.OpenAICompatibleClient(
            model="local-test", api_key="test-only", base_url=f"http://127.0.0.1:{server.server_port}/v1"))
        assert result["llm_record"]["usage"]["total_tokens"] == 28
        assert len(requests) == 4
        assert all(path == "/v1/chat/completions" and auth == "Bearer test-only"
                   and body["model"] == "local-test" for path, auth, body in requests)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
