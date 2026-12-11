from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from rf_agent import capabilities as api, jobs
from rf_agent.tool_policy import ToolError, ToolPolicy, host_policy


class ToolContracts(unittest.TestCase):
    def test_native_job_cannot_publish_a_different_model_or_touchstone(self):
        record = {
            "run_id": "ring_test", "device": "rat_race", "all_constraints_passed": True,
            "model": "valid.aedt", "touchstone": "valid.s4p",
        }
        verified = {"passed": True, "model_path": "valid.aedt", "touchstone_path": "valid.s4p"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            receipt = dict.fromkeys(("id", "kind", "submitted", "started", "finished", "message",
                                     "job_dir", "result_path", "result_sha256"))
            receipt.update(kind="rat_race", state="completed", result_path=str(path))
            with patch.object(api.device_families, "inspect_device", return_value=verified):
                for field in ("model", "touchstone"):
                    path.write_text(json.dumps({**record, field: "other.txt"}), encoding="utf-8")
                    receipt["result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, "result disagree"):
                        api._job_output(receipt)
                path.write_text(json.dumps(record), encoding="utf-8")
                receipt["result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertTrue(api._job_output(receipt)["delivery_passed"])

    def test_bad_input_cannot_submit_a_hfss_job(self):
        with patch.object(jobs, "submit_job") as submit:
            geometry = api.invoke("rf_validate_geometry", {})["geometry_ir"]
            geometry["parameters"]["arm_length_mm"] += .05
            for name, args in [("rf_submit_build", {"geometry": geometry, "request_id": "grid-check"}),
                               ("rf_submit_repair", {"run_id": "../foo", "max_repairs": 1, "request_id": "id-check"}),
                               ("rf_submit_repair", {"run_id": "baseline_002", "max_repairs": True, "request_id": "type-check"}),
                               ("rf_list_runs", {"path": "."})]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    api.invoke(name, args, policy=ToolPolicy("contract", 6))
            submit.assert_not_called()

    def test_concurrent_retry_uses_one_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            def submit(count):
                return jobs.submit_job("repair", {"baseline_run_id": "baseline_002", "max_repairs": count},
                                       base=Path(tmp), autostart=False, request_id="shared-bridge-trial")
            with ThreadPoolExecutor(max_workers=3) as executor:
                receipts = list(executor.map(submit, [1, 1, 1]))
            self.assertEqual(len({r["id"] for r in receipts}), 1)
            self.assertEqual(len(jobs.list_jobs(base=tmp)), 1)
            with self.assertRaisesRegex(ValueError, "different job"):
                submit(2)

    def test_host_policy_limits_dispatch_and_normalizes_json_integers(self):
        args = {"max_repairs": 1.0, "request_id": "first"}
        receipt = dict.fromkeys(("id", "kind", "submitted", "started", "finished", "message",
                                "job_dir", "result_path", "result_sha256"))
        receipt.update(id="j_" + "1" * 18, state="queued")
        with patch.object(jobs, "submit_job", return_value=receipt) as submit:
            denied = api.tool_response("rf_submit_design", args, policy=ToolPolicy())
            self.assertEqual(denied["error"]["code"], "RF_JOB_WRITE_DENIED")
            denied = api.tool_response("rf_submit_design", dict(args, max_repairs=6), policy=ToolPolicy("unit", 6))
            self.assertEqual(denied["error"]["code"], "SOLVE_BUDGET_EXCEEDED")
            submit.assert_not_called()
            allowed = api.tool_response("rf_submit_design", args, policy=ToolPolicy("unit", 2))
            self.assertTrue(allowed["ok"])
            self.assertIs(type(submit.call_args.args[1]["max_repairs"]), int)
            self.assertEqual(submit.call_args.kwargs["tool_budget"], ("unit:", 2, 2))

    def test_aggregate_budget_and_retry_are_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            def submit(key):
                return jobs.submit_job("build", {}, base=tmp, autostart=False, request_id=key,
                                       tool_budget=("agent", 1, 1))
            with ThreadPoolExecutor(max_workers=3) as executor:
                rows = list(executor.map(submit, ["same"] * 3))
            job_id = rows[0]["id"]
            self.assertEqual({row["id"] for row in rows}, {job_id})
            with self.assertRaises(jobs.BudgetExceeded):
                submit("new")
            self.assertEqual([row["id"] for row in jobs.list_jobs(base=tmp)], [job_id])
            self.assertIsNone(jobs.get_job(job_id, base=tmp, tool_scope="unrelated"))
            self.assertEqual(jobs.get_job(job_id, base=tmp, tool_scope="agent")["id"], job_id)

    def test_status_does_not_initialize_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "missing"
            self.assertIsNone(jobs.get_job("j_" + "0" * 18, base=base))
            self.assertEqual(jobs.list_jobs(base=base), [])
            self.assertFalse(base.exists())

    def test_frozen_archive_permissions_precede_evidence_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            scope = Path(tmp) / "scope.json"
            raw = b'{"readable_runs":["train","read-only"],"calibration_runs":["train"]}'
            scope.write_bytes(raw)
            env = {"RF_TOOL_ARCHIVE_SCOPE": str(scope), "RF_TOOL_ARCHIVE_SHA256": hashlib.sha256(raw).hexdigest()}
            with patch.dict(os.environ, env, clear=True):
                policy = host_policy()
                with patch.object(api.web_data, "run_detail") as read:
                    for name, args, error in [
                        ("rf_get_run", {"run_id": "heldout"}, "RUN_NOT_PERMITTED"),
                        ("rf_get_run", {"run_id": "train", "device": "wilkinson"}, "RUN_NOT_PERMITTED"),
                        ("rf_synthesize_geometry", {"run_id": "read-only"}, "RUN_NOT_PERMITTED"),
                        ("rf_synthesize_geometry", {}, "CALIBRATION_SCOPE_REQUIRED"),
                    ]:
                        with self.subTest(name=name, args=args):
                            self.assertEqual(api.tool_response(name, args, policy=policy)["error"]["code"], error)
                    read.assert_not_called()
                scope.write_text(json.dumps({"readable_runs": [], "calibration_runs": []}), encoding="utf-8")
                with self.assertRaises(ToolError):
                    host_policy()

    def test_dialogue_explicit_geometry_reaches_queue_and_preserves_budget(self):
        turns = api.invoke("rf_design_turn", {"message": "3.5 GHz Wilkinson，支路宽度改为 1.0 mm，开始 HFSS 求解"})
        self.assertEqual(turns["stage"], "ready_to_submit")
        geometry = turns["geometry_ir"]
        self.assertEqual(geometry["parameters"]["w70_mm"], 1.0)
        args = {"geometry": geometry, "max_repairs": 1, "request_id": "dialogue-design"}
        policy = ToolPolicy("read-write", 2)
        with tempfile.TemporaryDirectory() as tmp:
            enqueue = jobs.submit_job
            def local_enqueue(*a, **kw):
                return enqueue(*a, **kw, autostart=False, base=tmp)
            with patch.object(jobs, "submit_job", side_effect=local_enqueue):
                for invalid, code in (({"reference_run_id": "baseline_002"}, "INVALID_INPUT"),
                                      ({"calibration_run_ids": ["baseline_002"]}, "INVALID_INPUT"),
                                      ({"device": "rat_race"}, "INVALID_GEOMETRY"),
                                      ({"max_repairs": 2}, "SOLVE_BUDGET_EXCEEDED")):
                    error = api.tool_response("rf_submit_design", {**args, **invalid}, policy=policy)
                    self.assertEqual(error["error"]["code"], code)
                self.assertFalse(jobs.list_jobs(base=tmp))
                first = api.invoke("rf_submit_design", args, policy=policy)
                again = api.invoke("rf_submit_design", args, policy=policy)
                self.assertEqual(first["id"], again["id"])
                [job] = jobs.list_jobs(base=tmp)
                self.assertEqual(job["kind"], "wilkinson")
                self.assertEqual(job["payload"], {"ir": geometry, "max_repairs": 1})

    def test_frozen_dialogue_cannot_use_archive_or_submit(self):
        frozen = ToolPolicy(readable_runs=frozenset(), calibration_runs=frozenset())
        with patch.object(api.device_families.synthesis, "candidate_from_run") as archive, patch.object(jobs, "submit_job") as submit:
            result = api.invoke("rf_design_turn", {"message": "设计 3.5 GHz 分支线电桥，开始 HFSS 求解"}, policy=frozen)
            self.assertEqual(result["stage"], "candidate")
            self.assertIsNone(result["geometry_ir"])
            self.assertNotIn("action", result)
            archive.assert_not_called()
            submit.assert_not_called()

    def test_sizing_overflow_returns_structured_error(self):
        failure = api.tool_response("rf_size_device", {"device": "rat_race", "f0_ghz": 1e-320},
                                    policy=ToolPolicy())
        self.assertEqual(failure["error"]["code"], "INVALID_INPUT")
        self.assertEqual(set(failure["error"]), {"code", "field", "message", "retryable"})

    def test_standalone_cannot_silently_ignore_a_second_starting_point(self):
        with self.assertRaises(ValueError):
            jobs._validate("standalone", {"baseline_run_id": "baseline_002", "synthesis_run_id": "another"}, 60)
        with self.assertRaises(ValueError):
            jobs._validate("standalone", {"ir": api.builder.baseline_ir(), "calibration_run_ids": ["baseline_002"]}, 60)
        with self.assertRaises(ValueError):
            jobs._validate("standalone", {"synthesis_run_id": "other", "calibration_run_ids": ["baseline_002"]}, 60)
