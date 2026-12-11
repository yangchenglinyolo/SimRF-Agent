"""Windows job ownership, queue serialization and interrupted-worker recovery."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import psutil
from rf_agent import jobs


class JobTests(unittest.TestCase):
    def test_design_submission_cannot_bypass_template_specification(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for task in (
                "设计 -3.5 GHz 分支线电桥",
                "做一个 3.5 GHz Wilkinson 功分器",
                "设计 3.5 GHz 分支线电桥，馈线宽度 2.1 mm",
                "设计 3.5 GHz 分支线电桥，最多修正 0 次",
            ):
                with self.subTest(task=task), self.assertRaises(ValueError):
                    jobs.submit_job("design", {"task": task, "max_repairs": 1}, base=base, autostart=False)
            self.assertEqual(jobs.list_jobs(base=base), [])
            job = jobs.submit_job(
                "design", {"task": "改善 3.5 GHz 分支线电桥的匹配与隔离", "max_repairs": 1},
                base=base, autostart=False,
            )
            self.assertEqual(job["state"], "queued")

    def test_owned_process_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.assertEqual(jobs._run_owned([sys.executable, "-c", "print('verified')"], directory, 10), ("completed", 0))
            self.assertIn("verified", (directory/"stdout.log").read_text())
            self.assertEqual(jobs._run_owned([sys.executable, "-c", "raise SystemExit(9)"], directory, 10), ("failed", 9))

    def test_timeout_reaps_spawned_child_and_leaves_unrelated_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            outsider = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(10)"])
            try:
                code = ("import subprocess,sys,time,pathlib; "
                        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']); "
                        "pathlib.Path('child.pid').write_text(str(p.pid));time.sleep(20)")
                self.assertEqual(jobs._run_owned([sys.executable,"-c",code], directory, 2), ("timed_out",1460))
                pid = int((directory/"child.pid").read_text())
                for _ in range(20):
                    if not psutil.pid_exists(pid): break
                    time.sleep(.1)
                self.assertFalse(psutil.pid_exists(pid))
                self.assertIsNone(outsider.poll())
            finally:
                outsider.terminate()
                outsider.wait(5)

    def test_fifo_status_recovery_retry_and_budget_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = jobs.submit_job("build", {}, base=base, autostart=False)
            second = jobs.submit_job("repair", {"baseline_run_id":"unit","max_repairs":0}, base=base, autostart=False)
            got=[]
            def run(argv, directory, timeout_s):
                got.append(directory.name)
                (directory/"result.json").write_text(json.dumps({"checked":True}))
                return "completed", 0
            with patch.object(jobs, "_run_owned", side_effect=run):
                jobs.worker(base=base)
            self.assertEqual(got, [first["id"],second["id"]])
            self.assertTrue(all(j["state"]=="completed" and j["result_sha256"] for j in jobs.list_jobs(base=base)))
            with jobs._db(base) as db:
                db.execute("UPDATE jobs SET state='running' WHERE id=?", (first["id"],))
            self.assertEqual(jobs.get_job(first["id"], base=base)["state"], "running")
            self.assertEqual(jobs.list_jobs(base=base)[0]["state"], "running")
            jobs.worker(base=base)
            self.assertEqual(jobs.get_job(first["id"], base=base)["state"], "interrupted")
            retry = jobs.retry_job(first["id"],base=base,autostart=False)
            self.assertEqual(retry["previous_job"],first["id"])
            self.assertNotEqual(retry["id"],first["id"])
            with self.assertRaises(ValueError):
                jobs.submit_job("repair",{"baseline_run_id":"../wrong"},base=base)

    def test_benchmark_retry_uses_a_new_experiment_and_preserves_first_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            opts = dict(base=base, autostart=False)
            submitted = jobs.submit_job("bench", {"baseline_run_id": "baseline_002", "experiment_id": "experiment1"}, **opts)
            with jobs._db(base) as db:
                db.execute("UPDATE jobs SET state='failed' WHERE id=?", (submitted["id"],))
            automatic = jobs.retry_job(submitted["id"], **opts)
            self.assertNotIn("experiment_id", automatic["payload"])
            self.assertNotEqual(automatic["id"], submitted["id"])
            manual = jobs.retry_job(submitted["id"], experiment_id="experiment2", **opts)
            self.assertEqual(manual["payload"]["experiment_id"], "experiment2")
            self.assertEqual(manual["previous_job"], submitted["id"])
            self.assertEqual(jobs.get_job(submitted["id"], base=base)["payload"]["experiment_id"], "experiment1")
            for invalid in ("experiment1", "../test", "wrong-id", "NUL", "1startswrong", "x" * 25):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    jobs.retry_job(submitted["id"], experiment_id=invalid, **opts)

    def test_completed_device_evaluations_preserve_performance_verdict(self):
        for device in ("wilkinson", "rat_race"):
            for passed in (False, True):
                with self.subTest(device=device, passed=passed), tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    job = jobs.submit_job(device, {"baseline_run_id": "unit", "max_repairs": 0}, base=base, autostart=False)
                    job_id = job["id"]
                    with jobs._db(base) as db:
                        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
                    (base / job_id).mkdir()
                    report = {"run_id": "unit", "geometry_ir": {"revision": 1, "parameters": {}}, "model_path": "test.aedt",
                              "touchstone_path": "test.s3p" if device == "wilkinson" else "test.s4p",
                              "passed": passed, "metrics": {"unit": {"value": 0 if passed else 2, "limit": 1}},
                              "model_sha256": "model", "touchstone_sha256": "touchstone"}
                    with patch(f"rf_agent.{device}.inspect_run", return_value=report), patch(f"rf_agent.{device}.build_and_solve") as solve:
                        jobs._execute(base, job_id)
                        solve.assert_not_called()
                    result = json.loads((base / job_id / "result.json").read_bytes())
                    self.assertEqual(result["status"], "completed")
                    self.assertIs(result["all_constraints_passed"], passed)
                    self.assertEqual(result, json.loads(Path(result["trajectory_path"]).read_bytes()))

    def test_bench_cli_routes_paired_pso_and_six_arm_experiments(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for flags, runner in [(["--paired-pso"], "rf_agent.paired_pso.run_pair"),
                                  ([], "rf_agent.ablation.run_benchmark")]:
                with self.subTest(runner=runner), contextlib.redirect_stdout(io.StringIO()) as out:
                    jobs.main(["--base", str(base), "submit", "bench", "--baseline-run-id", "baseline_002",
                               "--experiment-id", "unit_pair", "--queue-only", *flags])
                    job_id = json.loads(out.getvalue())["id"]
                    with jobs._db(base) as db:
                        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
                    (base / job_id).mkdir()
                    with patch(runner, return_value={"status": "completed"}) as solve:
                        jobs._execute(base, job_id)
                    solve.assert_called_once_with(jobs.builder.ARCHIVE / "baseline_002", "unit_pair")
                    self.assertEqual(json.loads((base / job_id / "result.json").read_bytes())["status"], "completed")
            with self.assertRaises(ValueError):
                jobs.submit_job("bench", {"baseline_run_id": "baseline_002", "paired_pso": 1},
                                base=base, autostart=False)

    def test_m4_trial_and_audit3d_accept_blind_sandbox_env(self):
        from rf_agent import capabilities

        case_f = (Path(__file__).resolve().parents[1] / "runs" / "rf_agent" / "blind_cases" / "case_f")
        if not (case_f / "design_variables.json").is_file():
            self.skipTest("blind case_f fixture absent")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            env_cfg = {
                "RF_BLIND_SANDBOX": "1",
                "RF_BLIND_CASE_ROOT": str(case_f.resolve()),
                "RF_BLIND_TRIAL_ROOT": str((Path(tmp) / "trials").resolve()),
                "RF_AUTO_PRUNE_AEDTRESULTS": "1",
                "RF_SOLVER_WORK_DIR": str((Path(tmp) / "work").resolve()),
            }
            j = jobs.submit_job(
                "m4_trial",
                {
                    "device_id": "mmw_28g_siw_coupler_v4",
                    "base_archive_dir": str(case_f.resolve()),
                    "trial_name": "unit_blind_01",
                    "parameter_overrides": {"l_ap_mm": 8.0},
                    "archive_scope": "unit_scope",
                    "blind_sandbox_env": env_cfg,
                },
                base=base,
                autostart=False,
            )
            self.assertEqual(j["state"], "queued")
            with self.assertRaises(ValueError):
                jobs.submit_job(
                    "m4_trial",
                    {
                        "device_id": "mmw_28g_siw_coupler_v4",
                        "base_archive_dir": str(case_f.resolve()),
                        "trial_name": "unit_blind_bad",
                        "parameter_overrides": {"l_ap_mm": 8.0},
                        "blind_sandbox_env": {"PATH": "C:\\bad"},
                    },
                    base=base,
                    autostart=False,
                )

    def test_rmtree_safe_prune_and_stall_timeout(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # 1. rmtree_safe handles read-only files cleanly
            victim = troot / "deep" / "sub" / "demo.aedtresults"
            victim.mkdir(parents=True, exist_ok=True)
            f = victim / "data.txt"
            f.write_text("cached", encoding="utf-8")
            os.chmod(f, 0o444)
            self.assertTrue(jobs.rmtree_safe(victim))
            self.assertFalse(victim.exists())

            # 2. prune_hfss_solver_caches removes target .aedtresults while preserving srw_v4_fast_01
            trial_arch = troot / "trial_arch"
            (trial_arch / "trial_arch.aedtresults").mkdir(parents=True, exist_ok=True)
            (trial_arch / "trial_arch.aedt").write_text("keep", encoding="utf-8")
            prev_prune = os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS")
            os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = "1"
            try:
                res_p = jobs.prune_hfss_solver_caches(archive_dir=trial_arch)
                self.assertEqual(len(res_p["pruned_dirs"]), 1)
                self.assertFalse((trial_arch / "trial_arch.aedtresults").exists())
                self.assertTrue((trial_arch / "trial_arch.aedt").is_file())

                prot = (jobs.builder.ARCHIVE / "srw_v4_fast_01").resolve()
                res_prot = jobs.prune_hfss_solver_caches(archive_dir=prot)
                self.assertEqual(res_prot["pruned_dirs"], [])
            finally:
                if prev_prune is None:
                    os.environ.pop("RF_AUTO_PRUNE_AEDTRESULTS", None)
                else:
                    os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = prev_prune

            # 3. _run_owned stall timeout terminates idle subprocess quickly
            job_dir = troot / "stall_job"
            job_dir.mkdir(parents=True, exist_ok=True)
            state, rc = jobs._run_owned(
                [sys.executable, "-c", "import time; time.sleep(4)"],
                job_dir,
                timeout_s=10,
                stall_timeout_s=0.35,
                poll_interval_s=0.05,
            )
            self.assertEqual(state, "timed_out")
            self.assertEqual(rc, 1460)
            self.assertIn("stall heartbeat timeout", (job_dir / "stderr.log").read_text(encoding="utf-8"))

            # 4. _latest_tree_mtime sees depth-4 updates past sibling deep directories
            wroot = troot / "watch_hfss"
            sib_deep = wroot / "0_other" / "x" / "y" / "z"
            sib_deep.mkdir(parents=True, exist_ok=True)
            (sib_deep / "stale.txt").write_text("0", encoding="utf-8")
            deep_target = wroot / "a" / "b" / "c" / "d" / "progress.txt"
            deep_target.parent.mkdir(parents=True, exist_ok=True)
            deep_target.write_text("0", encoding="utf-8")
            job_ok = troot / "active_job"
            job_ok.mkdir(parents=True, exist_ok=True)
            script_ok = "\n".join([
                "import pathlib, time",
                f"p = pathlib.Path(r'{deep_target}')",
                "for i in range(6):",
                "    p.write_text(str(i))",
                "    time.sleep(0.12)",
            ])
            state2, rc2 = jobs._run_owned(
                [sys.executable, "-c", script_ok],
                job_ok,
                timeout_s=10,
                stall_timeout_s=0.45,
                watch_dirs=[wroot],
                poll_interval_s=0.05,
            )
            self.assertEqual(state2, "completed")
            self.assertEqual(rc2, 0)

    def test_prune_job_caches_covers_planar_wilkinson_and_failed_m4(self):
        import os

        prev_prune = os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS")
        prev_work = os.environ.get("RF_SOLVER_WORK_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            work_dir = troot / "work_ascii"
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                # 1. planar_candidate result + job-scoped staging dir
                os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = "1"
                os.environ["RF_SOLVER_WORK_DIR"] = str(work_dir)
                p_arch = troot / "planar" / "j_111_line50"
                p_cache = p_arch / "j_111_line50.aedtresults"
                p_cache.mkdir(parents=True, exist_ok=True)
                (p_cache / "mesh.bin").write_text("x", encoding="utf-8")
                (p_arch / "j_111_line50.aedt").write_text("$begin", encoding="utf-8")
                (p_arch / "native.s2p").write_text("# GHz", encoding="utf-8")
                p_stage = work_dir / "j_111_line50"
                p_stage.mkdir(parents=True, exist_ok=True)
                (p_stage / "tmp.aedt").write_text("$begin", encoding="utf-8")

                out1 = jobs._prune_job_caches(
                    "planar_candidate",
                    "j_111",
                    {},
                    {"model": str(p_arch / "j_111_line50.aedt")},
                )
                self.assertTrue(out1["enabled"])
                self.assertFalse(p_cache.exists())
                self.assertFalse(p_stage.exists())
                self.assertTrue((p_arch / "j_111_line50.aedt").is_file())
                self.assertTrue((p_arch / "native.s2p").is_file())

                # 2. wilkinson result (attempts[-1].artifacts.model.path)
                w_arch = troot / "wilkinson" / "j_222_seed"
                w_cache = w_arch / "divider.aedtresults"
                w_cache.mkdir(parents=True, exist_ok=True)
                (w_cache / "pass1.dat").write_text("y", encoding="utf-8")
                (w_arch / "divider.aedt").write_text("$begin", encoding="utf-8")
                (w_arch / "divider.s3p").write_text("# GHz", encoding="utf-8")
                out2 = jobs._prune_job_caches(
                    "wilkinson",
                    "j_222",
                    {},
                    {"attempts": [{"artifacts": {"model": {"path": str(w_arch / "divider.aedt")}}}]},
                )
                self.assertTrue(out2["enabled"])
                self.assertFalse(w_cache.exists())
                self.assertTrue((w_arch / "divider.aedt").is_file())
                self.assertTrue((w_arch / "divider.s3p").is_file())

                # 3. Failed/timed-out m4_trial with blind_sandbox_env while os.environ unset
                os.environ.pop("RF_AUTO_PRUNE_AEDTRESULTS", None)
                os.environ.pop("RF_SOLVER_WORK_DIR", None)
                m4_stage = work_dir / "T_timeout_trial"
                (m4_stage / "sub.aedtresults").mkdir(parents=True, exist_ok=True)
                (m4_stage / "sub.aedtresults" / "m.bin").write_text("z", encoding="utf-8")
                out3 = jobs._prune_job_caches(
                    "m4_trial",
                    "j_333",
                    {
                        "trial_name": "T_timeout_trial",
                        "blind_sandbox_env": {
                            "RF_AUTO_PRUNE_AEDTRESULTS": "1",
                            "RF_SOLVER_WORK_DIR": str(work_dir),
                        },
                    },
                    result=None,
                )
                self.assertTrue(out3["enabled"])
                self.assertFalse(m4_stage.exists())
                self.assertIsNone(os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS"))
                self.assertIsNone(os.environ.get("RF_SOLVER_WORK_DIR"))
            finally:
                if prev_prune is None:
                    os.environ.pop("RF_AUTO_PRUNE_AEDTRESULTS", None)
                else:
                    os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = prev_prune
                if prev_work is None:
                    os.environ.pop("RF_SOLVER_WORK_DIR", None)
                else:
                    os.environ["RF_SOLVER_WORK_DIR"] = prev_work


if __name__ == "__main__":
    unittest.main()
