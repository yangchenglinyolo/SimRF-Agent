import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.agent import design, contracts
from tools.studio.core import Studio, dump, TASK
from tools.studio.server import make_server


@pytest.fixture
def studio(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "RFDB_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return Studio(tmp_path / "studio")


def test_revision_validation_and_views(studio):
    data = studio.create()
    sid = data["id"]
    first = data["spec"]["parameter_hash"]
    updated = studio.update_params(sid, {"arm_end_x_mm": 21})
    assert updated["revision"] == 2
    assert updated["layout"]["arm_end_x_mm"] == 21
    assert updated["spec"]["parameter_hash"] != first
    assert "11.45" in studio.svg(sid, "layout")
    assert "100" in studio.svg(sid, "circuit")
    concept = studio.path(sid) / "concepts/r0002"
    manifest = json.loads((concept / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameter_hash"] == updated["spec"]["parameter_hash"]
    assert not manifest["cad_verified"]
    assert "0.797" in (concept / "model.obj").read_text(encoding="utf-8")
    for patch in ({"w50_mm": 1.75}, {"arm_end_x_mm": float("nan")}, {"w50_mm": True}):
        with pytest.raises(ValueError):
            studio.update_params(sid, patch)
    assert studio.load(sid)["revision"] == 2


def test_config_not_persisted_and_failed_validation_atomic(studio):
    studio.configure({"api_key": "local-test-secret", "model": "test", "base_url": "http://127.0.0.1:1234/v1"})
    studio.create()
    assert studio.public_config()["has_key"]
    assert "api_key" not in studio.public_config()
    assert all("local-test-secret" not in p.read_text(encoding="utf-8") for p in studio.root.rglob("*.json"))
    with pytest.raises(ValueError):
        studio.configure({"base_url": "invalid"})
    assert studio.config["base_url"] == "http://127.0.0.1:1234/v1"


@pytest.fixture
def model_service():
    replies = []
    seen = []

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": json.dumps(replies.pop(0))}}],
                               "usage": {"total_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", replies, seen
    server.shutdown()
    server.server_close()
    thread.join()


def responses(supported=True, approved=True):
    p = design.default_params()
    patch = {k: p[k] for k in design.EDITABLE_BOUNDS}
    patch["arm_end_x_mm"] = 21
    candidate = {"parameters": patch if supported else None, "rationale": "测试参数"}
    ph = contracts.candidate_report(design.apply_patch(p, patch) if supported else p, TASK)["candidate_hash"]
    review = {"approved": approved, "reason": "独立审核", "checks": ["参数已检查"], "candidate_hash": ph}
    rows = [{"supported": supported, "summary": "初步设想", "steps": ["检查几何"], "questions": [],
             "requested_task": contracts.task_spec(TASK) if supported else None}, candidate, review]
    if not approved and supported:
        rows += [candidate, review]
    return rows + [{"reply": "讨论完成", "next_steps": ["真实仿真"], "reason": "汇总审核结论",
                    "decision": "execute" if approved and supported else "stop", "candidate_hash": ph}]


@pytest.mark.parametrize("supported,approved,revision", [(True, True, 2), (True, False, 1), (False, True, 1)])
def test_chat_team_and_scope(studio, model_service, supported, approved, revision):
    url, replies, seen = model_service
    replies.extend(responses(supported, approved))
    studio.configure({"api_key": "test-key", "model": "test", "base_url": url})
    sid = studio.create()["id"]
    studio.start_chat(sid, "讨论初步方案", background=False)
    data = studio.view(sid)
    assert not data["busy"]
    assert data["jobs"][-1]["status"] == "DONE"
    assert data["revision"] == revision
    assert data["simulation_eligible"] is supported
    count = 6 if supported and not approved else 4
    assert len(seen) == count
    assert len(list((studio.path(sid) / "calls").rglob("*.json"))) == count
    if not supported:
        assert data["plan"]["source"] == "PROJECT_TEMPLATE"
        with pytest.raises(ValueError, match="建模范围"):
            studio.start_run(sid, {})


def test_invalid_model_output_preserves_geometry(studio, model_service):
    url, replies, _ = model_service
    replies.extend([responses()[0], {"parameters": {"w50_mm": 99}, "rationale": "bad"},
                    {"parameters": {"w50_mm": 99}, "rationale": "bad"}])
    studio.configure({"api_key": "test-key", "model": "test", "base_url": url})
    sid = studio.create()["id"]
    studio.start_chat(sid, "修改参数", background=False)
    data = studio.load(sid)
    assert data["jobs"][-1]["status"] == "FAILED"
    assert data["params"] == design.default_params()
    assert not data["busy"]


def test_busy_guard_and_restart(studio):
    sid = studio.create()["id"]
    studio.configure({"api_key": "test", "model": "test"})
    studio.reserve(sid, "chat")
    with pytest.raises(ValueError, match="正在运行"):
        studio.update_params(sid, {"arm_end_x_mm": 20})
    restarted = Studio(studio.root)
    assert not restarted.load(sid)["busy"]
    assert restarted.load(sid)["jobs"][-1]["status"] == "INTERRUPTED"


def test_artifact_containment_and_real_curves(studio):
    sid = studio.create()["id"]
    folder = studio.path(sid)
    (folder / "actual.s2p").write_text("# GHZ S RI R 50\n3.4 .1 0 .5 0 .5 0 .1 0\n3.5 .2 0 .4 0 .4 0 .2 0\n")
    curves = studio.curves(sid, "actual.s2p")
    assert curves["series"][0]["points"][0] == [3.4, -20]
    assert curves["series"][1]["label"] == "S21"
    with pytest.raises(ValueError):
        studio.artifact_path(sid, "../../outside")


def test_simulator_uses_fixed_cli_and_snapshot(studio, monkeypatch):
    sid = studio.create()["id"]
    studio.configure({"api_key": "test", "model": "test"})
    seen = []

    def simulate(command, **kwargs):
        seen.append((command, kwargs))
        output = Path(command[command.index("--output-dir") + 1])
        dump(output / "verdict.json", {"status": "ADS_ONLY_PASS", "reason": "fixture only", "parameters": design.default_params()})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.studio.core.run_process", simulate)
    studio.start_run(sid, {"ads_rounds": 3}, background=False)
    assert seen[0][0][0] == sys.executable
    assert "--auto-approve" in seen[0][0]
    assert seen[0][1]["env"]["OPENAI_API_KEY"] == "test"
    assert studio.view(sid)["jobs"][-1]["result_status"] == "ADS_ONLY_PASS"


def test_browser_api_and_terminal_share_session(studio, model_service):
    url, replies, seen = model_service
    replies.extend(responses())
    studio.configure({"api_key": "test", "model": "test", "base_url": url})
    server = make_server(0, studio)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def request(path, payload=None, token=None):
        req = urllib.request.Request(base + path, data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Content-Type": "application/json", "X-Studio-Token": token or ""})
        with urllib.request.urlopen(req) as response:
            return json.load(response)

    try:
        boot = request("/api/bootstrap")
        with pytest.raises(urllib.error.HTTPError) as error:
            request("/api/sessions", {})
        assert error.value.code == 403
        data = request("/api/sessions", {}, boot["token"])
        sid = data["id"]
        request(f"/api/sessions/{sid}/params", {"patch": {"arm_end_x_mm": 20}}, boot["token"])
        command = [sys.executable, "-m", "tools.studio", "chat", "--port", str(server.server_port),
                   "--session", sid, "--message", "解释方案"]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                env={**__import__('os').environ, "PYTHONIOENCODING": "utf-8"}, timeout=20)
        assert result.returncode == 0, result.stderr
        updated = request(f"/api/sessions/{sid}")
        assert updated["revision"] == 3
        assert updated["messages"][-1]["role"] == "assistant"
        assert len(seen) == 4
        studio.reserve(sid, "chat")
        cancelled = request(f"/api/sessions/{sid}/cancel", {}, boot["token"])
        assert cancelled["status"] == "CANCELLING"
        studio.finish(sid, cancelled["job_id"], "CANCELLED")
        with urllib.request.urlopen(base) as response:
            assert "三维模型" in response.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
