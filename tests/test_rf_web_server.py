"""Exercise the browser/API boundary and real RF reads without starting a solver."""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from rf_agent import jobs, web_server


class WebServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = web_server.LocalServer(0)
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def request(self, method, path, payload=None, headers=None):
        host = f"127.0.0.1:{self.server.server_port}"
        merged = {"Host": host, "Origin": "http://" + host, "X-RF-CSRF": self.server.csrf_token,
                  "Content-Type": "application/json"}
        merged.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            conn.request(method, path, body=json.dumps(payload) if payload is not None else None, headers=merged)
            res = conn.getresponse()
            data = res.read()
            if "application/json" in res.getheader("Content-Type", ""):
                data = json.loads(data) if data else None
            return res.status, dict(res.getheaders()), data
        finally:
            conn.close()

    def test_evaluation_matches_downloaded_registered_report(self):
        status, _, bootstrap = self.request("GET", "/api/bootstrap")
        self.assertEqual(status, 200)
        self.assertEqual(bootstrap["csrf_token"], self.server.csrf_token)
        run = "baseline_002"
        self.assertIn(run, [item["id"] for item in bootstrap["runs"]])
        status, _, data = self.request("POST", "/api/evaluate", {"run_id": run})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["status"], "OK")
        self.assertTrue(data["model_path"].endswith("coupler.aedt"))
        self.assertTrue(data["touchstone_path"].endswith("coupler.s4p"))
        status, headers, report = self.request("GET", f"/api/runs/{run}/files/report")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(report, data["feedback_report"])

    def test_host_origin_csrf_and_file_allowlist(self):
        for path, method, body, headers, expected in (
                ("/api/bootstrap", "GET", None, {"Host": "other.invalid"}, 403),
                ("/api/bootstrap", "GET", None, {"Origin": "http://other.invalid"}, 403),
                ("/api/jobs", "POST", {"kind": "build", "payload": {}}, {"X-RF-CSRF": ""}, 403),
                ("/api/jobs", "POST", {"kind": "build", "payload": {}}, {"Origin": ""}, 403),
                ("/api/evaluate", "POST", {"run_id": "../phase0"}, {}, 400),
                ("/api/evaluate", "POST", {"run_id": "unknown_test_run_111"}, {}, 404),
                ("/api/evaluate", "POST", {"run_id": "baseline_002"}, {"Content-Type": "text/plain"}, 415),
                ("/api/runs/baseline_002/files/geometry_ir.json", "GET", None, {}, 404),
                ("/../rf_agent/web_server.py", "GET", None, {}, 404)):
            with self.subTest(path=path, headers=headers):
                status, _, data = self.request(method, path, body, headers)
                self.assertEqual(status, expected, data)
                self.assertTrue(data["error"]["code"])

    def test_dialogue_compiles_a_custom_ir_and_reuses_the_native_queue_receipt(self):
        real_submit = jobs.submit_job
        conversation_id = "745bd7c904694e4ca914dc6a9bcdd389"
        def turn(message, state=None):
            return self.request("POST", "/api/conversation", {
                "conversation_id": conversation_id, "message": message, "state": state})
        with TemporaryDirectory() as tmp:
            def enqueue(kind, payload, **kw):
                return real_submit(kind, payload, base=Path(tmp), autostart=False, **kw)
            with patch.object(jobs, "submit_job", side_effect=enqueue):
                _, _, first = turn("我想做一个 3.5 GHz 的微带功分器")
                self.assertEqual(first["stage"], "clarify")
                _, _, second = turn("两路等分、输出同相，用隔离电阻，参考阻抗 50 Ω", first["state"])
                self.assertEqual(second["device"], "wilkinson")
                _, _, edited = turn("把两条支路的宽度改为 1.0 mm，其他尺寸保持", second["state"])
                self.assertEqual(edited["geometry_ir"]["parameters"]["w70_mm"], 1.0)
                self.assertEqual(jobs.list_jobs(base=Path(tmp)), [])
                for _ in range(2):
                    status, _, result = turn("按当前尺寸开始 HFSS 求解，最多修正 0 次", edited["state"])
                    self.assertEqual((status, result["stage"]), (202, "submitted"), result)
                queued = jobs.list_jobs(base=Path(tmp))
                self.assertEqual(len(queued), 1)
                self.assertEqual(queued[0]["id"], result["job"]["id"])
                self.assertEqual(queued[0]["payload"], {"ir": edited["geometry_ir"], "max_repairs": 0})
                _, _, reset = turn("重新开始", result["state"])
                self.assertTrue(reset["reset"])
                self.assertEqual(reset["state"]["turns"], [])
                self.assertNotIn("job", reset)
                self.assertEqual(len(jobs.list_jobs(base=Path(tmp))), 1)

    def test_knowledge_queries_use_local_cards(self):
        status, _, data = self.request("POST", "/api/knowledge", {"query": "电桥", "layer": "L2", "limit": 1})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["match_status"], "MATCH")
        self.assertEqual(len(data["cards"]), 1)
        self.assertTrue(data["cards"][0]["source"])

    def test_open_dialogue_revises_array_without_queuing_a_device_job(self):
        conversation_id = "745bd7c904694e4ca914dc6a9bcdd389"
        with patch.object(jobs, "submit_job") as submit:
            status, _, first = self.request("POST", "/api/conversation", {"conversation_id": conversation_id,
                "message": "做一个 4×4 相控阵，3.4–3.6 GHz，支持 ±30° 扫描，馈网使用 Wilkinson 功分器"})
            self.assertEqual((status, first["stage"]), (200, "draft"), first)
            status, _, refined = self.request("POST", "/api/conversation", {"conversation_id": conversation_id,
                "message": "先改成 2×2，开始 HFSS 求解", "state": first["state"]})
            self.assertEqual((status, refined["stage"]), (200, "draft"), refined)
            plan = refined["system_plan"]
            self.assertEqual(plan["requirements"]["rows"], 2)
            self.assertEqual(plan["requirements"]["frequency_hz"], [3.4e9, 3.6e9])
            self.assertFalse(plan["physics_verified"])
            self.assertFalse(plan["solver_started"])
            submit.assert_not_called()

    def test_dialogue_diagnosis_consumes_a_named_verified_job(self):
        report = {"run_id": "coupler_demo", "job_id": "j_0123456789abcdefab", "device": "branchline",
                  "passed": False, "metrics": [{"metric": "input_return_loss_db"}], "artifacts": {}}
        with patch("rf_agent.capabilities._dialogue_feedback", return_value=report) as lookup:
            status, _, turn = self.request("POST", "/api/conversation", {
                "conversation_id": "745bd7c904694e4ca914dc6a9bcdd389", "message": "为什么 S11 这么差？",
                "job_id": report["job_id"]})
            self.assertEqual((status, turn["stage"]), (200, "diagnosis"), turn)
            self.assertEqual(turn["feedback"], report)
            self.assertIn("参考面", turn["reply"])
            self.assertNotIn("job", turn)
            self.assertEqual(lookup.call_args.args[1], report["job_id"])

    def test_discussion_and_scoped_edits_do_not_silently_change_native_geometry(self):
        from rf_agent.open_dialogue import process_turn
        first = process_turn("我想做一共一分四的功分器2.45ghz")
        chosen = process_turn("四路等幅同相，用 RO4350B 0.762 mm，50 欧", first["state"])
        self.assertEqual(chosen["stage"], "candidate")
        question = process_turn("为什么 2.3 GHz 那里的 S11 可能比较差？", chosen["state"])
        self.assertEqual(question["stage"], "draft")
        self.assertEqual(question["draft"]["frequency_ghz"], 2.45)
        ready = process_turn("按当前尺寸开始 HFSS 求解", question["state"])
        self.assertEqual(ready["action"]["payload"]["ir"], chosen["geometry_ir"])
        limited = process_turn("先别动核心，只改端口", question["state"])
        self.assertEqual(limited["spec"]["local_edit_scope"], "port_and_transition")
        queued = process_turn("按当前尺寸开始 HFSS 求解，最多修正 2 次", limited["state"])
        self.assertIsNone(queued["action"])

    def test_ads_topic_uses_the_verified_index(self):
        status, _, data = self.request("POST", "/api/knowledge", {"query": "MCLIN", "topic": "ads", "limit": 1})
        self.assertEqual(status, 200, data)
        self.assertEqual((data["match_status"], data["topic"]), ("MATCH", "ads"))
        card = data["cards"][0]
        self.assertIn("MCLIN", card["title"])
        self.assertEqual(card["details"]["topic"], "ads")
        self.assertTrue(card["verified_source_files"])
        status, _, error = self.request("POST", "/api/knowledge", {"query": "MCLIN", "topic": "unknown"})
        self.assertEqual((status, error["error"]["code"]), (400, "INVALID_INPUT"))

    def test_ui_reopens_only_the_same_workbench(self):
        with patch("webbrowser.open") as open_browser, redirect_stdout(StringIO()):
            self.assertEqual(web_server.main(["--open", "--port", str(self.server.server_port)]), 0)
            open_browser.assert_called_once_with(self.server.url)

        class OtherProject(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(dict(web_server.IDENTITY, workspace="other")).encode())

        with HTTPServer(("127.0.0.1", 0), OtherProject) as other:
            worker = Thread(target=other.serve_forever, daemon=True)
            worker.start()
            try:
                with patch("webbrowser.open") as open_browser, redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    web_server.main(["--open", "--port", str(other.server_port)])
                open_browser.assert_not_called()
            finally:
                other.shutdown()
                worker.join()

    def test_job_validation_submission_and_readback(self):
        real_submit, real_get, real_list = jobs.submit_job, jobs.get_job, jobs.list_jobs
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            def submit_temp(kind, payload, timeout_s):
                return real_submit(kind, payload, timeout_s, base=base, autostart=False)
            with patch.object(jobs, "submit_job", side_effect=submit_temp), \
                    patch.object(jobs, "get_job", side_effect=lambda i, **kw: real_get(i, base=base)), \
                    patch.object(jobs, "list_jobs", side_effect=lambda **kw: real_list(base=base)):
                status, _, data = self.request("POST", "/api/jobs", {"kind": "bench", "payload": {}})
                self.assertEqual((status, data["error"]["code"]), (400, "UNSUPPORTED_JOB"))
                status, _, data = self.request("POST", "/api/jobs", {"kind": "build", "payload": {"script": "a"}})
                self.assertEqual(status, 400)
                status, _, job = self.request("POST", "/api/jobs", {"kind": "build", "payload": {}})
                self.assertEqual(status, 202, job)
                self.assertEqual(job["state"], "queued")
                self.assertEqual(self.request("GET", "/api/jobs/" + job["id"])[2], job)
                self.assertEqual(self.request("GET", "/api/jobs")[2], {"jobs": [job]})


if __name__ == "__main__":
    unittest.main()
