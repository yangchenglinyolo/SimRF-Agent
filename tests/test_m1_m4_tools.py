"""Unit tests for M1-M4 RF tools, DSH schemas, and queue wiring."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from rf_agent import capabilities, jobs, m1_m4_tools
from rf_agent.devices_v4.parametric_hfss_v4 import ARCHIVE_V4
from rf_agent.tool_policy import ToolError


class M1M4ToolsTests(unittest.TestCase):
    def test_m4_lists_exact_nine_non_array_devices_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            listed = m1_m4_tools.m4_list_devices(archive_root=tmp)
        self.assertEqual(listed["total_devices"], 9)
        ids = [d["device_id"] for d in listed["devices"]]
        self.assertEqual(len(ids), 9)
        for arr in m1_m4_tools.ARRAY_EXCLUDED_IDS:
            self.assertNotIn(arr, ids)
        self.assertTrue(all(d["reproduced"] is False for d in listed["devices"]))

    def test_m1_never_converts_unknown_to_pass_and_separates_layers(self):
        # Empty archive -> FAIL/UNKNOWN, never PASS
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / "wilkinson_1to4_wideband_v4"
            arch.mkdir(parents=True)
            res = m1_m4_tools.m1_validity_gate(
                device_id="wilkinson_1to4_wideband_v4",
                archive_dir=arch,
                knowledge_notes=["Historical 2-section Wilkinson note"],
            )
            self.assertEqual(res["model_validity"]["status"], "FAIL")
            self.assertEqual(res["physical_consistency"]["status"], "UNKNOWN")
            self.assertEqual(res["spec_compliance"]["status"], "UNKNOWN")
            self.assertFalse(res["ready_for_acceptance"])
            self.assertEqual(res["domain_knowledge_notes"][0]["interpretive_aid_only"], True)
            self.assertEqual(res["domain_knowledge_notes"][0]["proof_of_cause"], False)

        # Copy existing Touchstone + evidence WITHOUT audit_3d.json -> geometry_3d_audit stays UNKNOWN!
        src = ARCHIVE_V4 / "wilkinson_1to4_wideband_v4"
        if (src / "native.s5p").is_file() and (src / "wilkinson_1to4_wideband_v4.aedt").is_file():
            with tempfile.TemporaryDirectory() as tmp:
                arch = Path(tmp) / "wilkinson_1to4_wideband_v4"
                shutil.copytree(src, arch, ignore=shutil.ignore_patterns("*.aedtresults", "audit_3d"))
                ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))
                ev["model_path"] = str(arch / "wilkinson_1to4_wideband_v4.aedt")
                ev["touchstone_path"] = str(arch / "native.s5p")
                (arch / "evidence.json").write_text(json.dumps(ev), encoding="utf-8")
                m1 = m1_m4_tools.m1_validity_gate(device_id="wilkinson_1to4_wideband_v4", archive_dir=arch)
                self.assertEqual(m1["model_validity"]["checks"]["geometry_3d_audit"], "UNKNOWN")
                self.assertEqual(m1["model_validity"]["status"], "UNKNOWN")
                self.assertEqual(m1["physical_consistency"]["status"], "PASS")
                self.assertEqual(m1["spec_compliance"]["status"], "PASS")
                self.assertIn("z11_ohm", m1["engineering_diagnostics"])
                self.assertIn("sweep_features", m1["engineering_diagnostics"])
                self.assertIn("current_parameters", m1["engineering_diagnostics"])
                self.assertIsNotNone(m1["engineering_diagnostics"]["tightest_metric"])
                self.assertLess(len(json.dumps(m1, ensure_ascii=True)), 7000)
                self.assertFalse(m1["ready_for_acceptance"])

                # M3 rejects claiming acceptance before 3D audit passes, rejects knowledge-only causal claims,
                # and rejects mislabeling a PASS metric via causal_target or PASS spec_compliance fact citation.
                first_pass_metric = m1["spec_compliance"]["passing_metrics"][0]
                pass_spec_fact = next(
                    f["fact_id"]
                    for f in m1["evidence_facts"]
                    if f["layer"] == "spec_compliance" and f["status"] == "PASS"
                )
                m3 = m1_m4_tools.m3_eval_audit(
                    device_id="wilkinson_1to4_wideband_v4",
                    archive_dir=arch,
                    claims=[
                        {
                            "claim_id": "C1",
                            "claim_text": "Ready for acceptance because specs passed.",
                            "cited_evidence_ids": ["F1"],
                            "causal_target": "acceptance",
                        },
                        {
                            "claim_id": "C2",
                            "claim_text": "Bandwidth follows prior Wilkinson design note.",
                            "cited_evidence_ids": ["K-1"],
                            "causal_target": "bandwidth",
                        },
                        {
                            "claim_id": "C3",
                            "claim_text": "该指标在全波下未达标。",
                            "cited_evidence_ids": ["F1"],
                            "causal_target": first_pass_metric,
                        },
                        {
                            "claim_id": "C4",
                            "claim_text": "回波指标在全波下未达标。",
                            "cited_evidence_ids": [pass_spec_fact],
                            "causal_target": "return_loss",
                        },
                    ],
                )
                self.assertEqual(m3["claims"][0]["label"], "Contradicted")
                self.assertEqual(m3["claims"][1]["label"], "Not Addressed")
                self.assertEqual(m3["claims"][2]["label"], "Contradicted")
                self.assertEqual(m3["claims"][2]["reason"], "mislabeled_passing_metric_as_failing")
                self.assertEqual(m3["claims"][3]["label"], "Contradicted")

        # Word-boundary & negation-aware M3 check on failing passband case (must NOT confuse "passband" with "pass")
        case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
        if (case_a / "metrics.json").is_file():
            m1_a = m1_m4_tools.m1_validity_gate(device_id="mmw_28g_siw_bpf_v4", archive_dir=case_a)
            fail_s11_fact = next(f["fact_id"] for f in m1_a["evidence_facts"] if f["key"] == "metric:passband_worst_s11_db")
            m3_a = m1_m4_tools.m3_eval_audit(
                device_id="mmw_28g_siw_bpf_v4",
                archive_dir=case_a,
                claims=[
                    {
                        "claim_id": "D1",
                        "claim_text": "In the baseline archive the passband worst S11 is -0.7277 dB, which FAILS the -13.0 dB limit.",
                        "cited_evidence_ids": [fail_s11_fact],
                        "causal_target": "passband_worst_s11_db",
                    },
                    {
                        "claim_id": "P1",
                        "claim_text": "Shortening cav1_len_mm will raise the TE101 resonance and thereby fix the match.",
                        "cited_evidence_ids": [fail_s11_fact],
                        "causal_target": "cav1_len_mm",
                    },
                ],
            )
            self.assertEqual(m3_a["claims"][0]["label"], "Supported")
            self.assertEqual(m3_a["claims"][1]["label"], "Not Addressed")

    def test_m2_predict_then_test_no_probabilities_and_explicit_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / "mmw_28g_siw_bpf_v4"
            arch.mkdir(parents=True)
            diag = m1_m4_tools.m2_diagnose(
                device_id="mmw_28g_siw_bpf_v4",
                archive_dir=arch,
                solve_budget=5,
                solves_used=5,
            )
            self.assertFalse(diag["uniqueness_proven"])
            self.assertTrue(len(diag["unresolved_hypotheses"]) >= 2)
            for h in diag["hypotheses"]:
                self.assertNotIn("probability", h)
            for v in diag["deterministic_verification"]:
                self.assertIn(v["classification"], ("matched", "sensitive", "contradicted", "not_tested", "indeterminate"))

    def test_capabilities_and_jobs_validation_cover_m1_m4_tools(self):
        catalog = capabilities.tool_specs(catalog=True)
        names = {spec["name"] for spec in catalog}
        expected = {
            "rf_m4_list_devices",
            "rf_m1_validity_gate",
            "rf_m2_diagnose",
            "rf_m3_eval_audit",
            "rf_m4_submit_reproduce",
            "rf_m4_submit_audit_3d",
            "rf_m4_submit_trial",
        }
        self.assertTrue(expected <= names)
        res = capabilities.invoke("rf_m4_list_devices", {})
        self.assertEqual(res["total_devices"], 9)

        # validate_m4_trial_params snaps to grid, rejects unknown keys & disconnected geometry, reads base archive only
        src_bpf = ARCHIVE_V4 / "mmw_28g_siw_bpf_v4"
        if not (src_bpf / "design_variables.json").is_file():
            src_bpf = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "mmw_28g_siw_bpf_v4"
        if (src_bpf / "design_variables.json").is_file():
            with tempfile.TemporaryDirectory(dir=m1_m4_tools.ROOT / "runs" / "rf_agent") as tmp_runs:
                base_case = Path(tmp_runs) / "case_tmp"
                base_case.mkdir()
                shutil.copy2(src_bpf / "design_variables.json", base_case / "design_variables.json")
                trial_params, changed = m1_m4_tools.validate_m4_trial_params(
                    "mmw_28g_siw_bpf_v4",
                    base_case,
                    {"cav1_len_mm": 4.27},
                )
                self.assertEqual(trial_params["cav1_len_mm"], 4.25)
                self.assertEqual(changed["cav1_len_mm"]["new"], 4.25)
                with self.assertRaises(ValueError):
                    m1_m4_tools.validate_m4_trial_params("mmw_28g_siw_bpf_v4", base_case, {"nonexistent_param": 1.0})
                with self.assertRaises(ValueError):
                    m1_m4_tools.validate_m4_trial_params("mmw_28g_siw_bpf_v4", base_case, {"a_siw_mm": -1.0})
        src_wk = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "wilkinson_1to4_wideband_v4"
        if (src_wk / "design_variables.json").is_file():
            with tempfile.TemporaryDirectory(dir=m1_m4_tools.ROOT / "runs" / "rf_agent") as tmp_runs:
                wk_case = Path(tmp_runs) / "wk_tmp"
                wk_case.mkdir()
                shutil.copy2(src_wk / "design_variables.json", wk_case / "design_variables.json")
                with self.assertRaises(ValueError):
                    # Collapsed arm spacing breaks Shapely resistor-gap / connected layout check
                    m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", wk_case, {"arm_y_mm": 0.2})

        # Blind sandbox fails closed without RF_BLIND_CASE_ROOT, and restricts to configured case root + rf_m4_list_devices denial
        prev_sbx = os.environ.get("RF_BLIND_SANDBOX")
        prev_case = os.environ.get("RF_BLIND_CASE_ROOT")
        prev_trial = os.environ.get("RF_BLIND_TRIAL_ROOT")
        os.environ["RF_BLIND_SANDBOX"] = "1"
        os.environ.pop("RF_BLIND_CASE_ROOT", None)
        os.environ.pop("RF_BLIND_TRIAL_ROOT", None)
        try:
            with self.assertRaises(ValueError):
                m1_m4_tools.validate_archive_dir_in_runs("runs/rf_agent/blind_cases/case_a")
            os.environ["RF_BLIND_CASE_ROOT"] = str((m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a").resolve())
            with self.assertRaises(ValueError):
                m1_m4_tools.validate_archive_dir_in_runs(m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "mmw_28g_siw_bpf_v4")
            with self.assertRaises(ValueError):
                m1_m4_tools.validate_archive_dir_in_runs("runs/rf_agent/blind_cases/case_b")
            allowed_p = m1_m4_tools.validate_archive_dir_in_runs("runs/rf_agent/blind_cases/case_a")
            self.assertTrue(str(allowed_p).endswith("case_a"))
            with self.assertRaises(ToolError) as ctx:
                capabilities.invoke("rf_m4_list_devices", {})
            self.assertEqual(ctx.exception.error["code"], "RF_TOOL_SANDBOX_DENIED")
            with self.assertRaises(ToolError) as ctx2:
                capabilities.invoke("rf_m1_validity_gate", {"device_id": "mmw_28g_siw_bpf_v4"})
            self.assertEqual(ctx2.exception.error["code"], "INVALID_INPUT")
            sbx_names = {s["name"] for s in capabilities.tool_specs(catalog=True)}
            self.assertEqual(sbx_names, capabilities._BLIND_SANDBOX_TOOLS)
        finally:
            if prev_sbx is None:
                os.environ.pop("RF_BLIND_SANDBOX", None)
            else:
                os.environ["RF_BLIND_SANDBOX"] = prev_sbx
            if prev_case is None:
                os.environ.pop("RF_BLIND_CASE_ROOT", None)
            else:
                os.environ["RF_BLIND_CASE_ROOT"] = prev_case
            if prev_trial is None:
                os.environ.pop("RF_BLIND_TRIAL_ROOT", None)
            else:
                os.environ["RF_BLIND_TRIAL_ROOT"] = prev_trial

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for arr in m1_m4_tools.ARRAY_EXCLUDED_IDS:
                with self.assertRaises(ValueError):
                    jobs.submit_job("m4_reproduce", {"device_id": arr}, base=base, autostart=False)
            job = jobs.submit_job(
                "m4_reproduce",
                {"device_id": "wilkinson_1to4_wideband_v4"},
                base=base,
                autostart=False,
            )
            self.assertEqual(job["kind"], "m4_reproduce")
            self.assertEqual(job["state"], "queued")
            with jobs._db(base) as db:
                db.execute("UPDATE jobs SET state='running' WHERE id=?", (job["id"],))
            self.assertTrue(jobs.reconcile_orphans(base=base))
            self.assertEqual(jobs.get_job(job["id"], base=base)["state"], "interrupted")

            # rf_job_status supports wait_seconds (returns immediately on terminal/completed jobs, rejects >45)
            import hashlib
            from unittest import mock
            job_dir = Path(job["job_dir"])
            job_dir.mkdir(parents=True, exist_ok=True)
            res_payload = json.dumps({"device_id": "wilkinson_1to4_wideband_v4"}).encode("utf-8")
            (job_dir / "result.json").write_bytes(res_payload)
            res_sha = hashlib.sha256(res_payload).hexdigest()
            with jobs._db(base) as db:
                db.execute("UPDATE jobs SET kind='m4_audit_3d', state='completed', result_sha256=? WHERE id=?", (res_sha, job["id"]))
            orig_get_job = jobs.get_job
            with mock.patch.object(jobs, "get_job", side_effect=lambda jid, tool_scope=None: orig_get_job(jid, base=base, tool_scope=tool_scope)):
                res_wait = capabilities.invoke("rf_job_status", {"job_id": job["id"], "wait_seconds": 1})
                self.assertEqual(res_wait["state"], "completed")
                with self.assertRaises(ToolError) as wait_err:
                    capabilities.invoke("rf_job_status", {"job_id": job["id"], "wait_seconds": 60})
                self.assertEqual(wait_err.exception.error["code"], "INVALID_INPUT")

        # Bare blind ablation mode restricts tools strictly to {rf_m4_submit_trial, rf_job_status}
        prev_sbx = os.environ.get("RF_BLIND_SANDBOX")
        prev_bare = os.environ.get("RF_BLIND_BARE")
        os.environ["RF_BLIND_SANDBOX"] = "1"
        os.environ["RF_BLIND_BARE"] = "1"
        try:
            bare_names = {s["name"] for s in capabilities.tool_specs(catalog=True)}
            self.assertEqual(bare_names, {"rf_m4_submit_trial", "rf_job_status"})
            with self.assertRaises(ToolError) as bare_err:
                capabilities.invoke("rf_m1_validity_gate", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": "runs/rf_agent/blind_cases/case_a"})
            self.assertEqual(bare_err.exception.error["code"], "RF_TOOL_SANDBOX_DENIED")
        finally:
            if prev_sbx is None:
                os.environ.pop("RF_BLIND_SANDBOX", None)
            else:
                os.environ["RF_BLIND_SANDBOX"] = prev_sbx
            if prev_bare is None:
                os.environ.pop("RF_BLIND_BARE", None)
            else:
                os.environ["RF_BLIND_BARE"] = prev_bare

    def test_m1_size_budget_all_devices_and_machine_trial_comparison(self):
        repro_root = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT
        if all((repro_root / d / "evidence.json").is_file() for d in m1_m4_tools.M4_DEVICE_ORDER):
            for dev in m1_m4_tools.M4_DEVICE_ORDER:
                m1 = m1_m4_tools.m1_validity_gate(
                    device_id=dev,
                    archive_dir=repro_root / dev,
                    knowledge_notes=["N1 " + ("x" * 1200), "N2 " + ("y" * 1200)],
                )
                cap = 7000 if dev == "wilkinson_1to4_wideband_v4" else 7800
                self.assertLess(len(json.dumps(m1, ensure_ascii=True)), cap, f"{dev} exceeded {cap} bytes")

        # Lossless JSON (-0.0 elimination), case_c realizability DFM override, and blind allowlist sync
        t2 = m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / "b_hy4fl_072206" / "trial2_cav_recenter_28g"
        if (t2 / "native.s2p").is_file():
            pr = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(t2)})
            def _check_no_neg_zero(obj):
                if isinstance(obj, float) and obj == 0.0:
                    self.assertGreater(math.copysign(1.0, obj), 0.0)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        _check_no_neg_zero(v)
                elif isinstance(obj, list):
                    for v in obj:
                        _check_no_neg_zero(v)
            _check_no_neg_zero(pr)

        case_c = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_c"
        if (case_c / "design_variables.json").is_file():
            rg = capabilities.invoke("rf_m4_realizability_gate", {"device_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4", "archive_dir": str(case_c)})
            self.assertTrue(rg["l4_realizability"]["dfm_passed"])
            self.assertTrue(rg["cannot_veto_solved_hfss_archive"])

        # Regression checks for 4 tool bugs surfaced in hard-blind evaluation:
        # 1) r2_ohm=200/300 accepted for Wilkinson while mm>200 rejected;
        # 2) presolve_checks unsupported keys return INVALID_INPUT (not RF_INTERNAL_ERROR);
        # 3) 40-char trial_name accepted by rf_m4_submit_trial schema.
        case_g = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_g"
        if (case_g / "design_variables.json").is_file():
            tp200, _ = m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", case_g, {"r2_ohm": 200.0})
            self.assertEqual(tp200["r2_ohm"], 200.0)
            tp300, _ = m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", case_g, {"r2_ohm": 300.0})
            self.assertEqual(tp300["r2_ohm"], 300.0)
            with self.assertRaises(ValueError):
                m1_m4_tools.validate_m4_trial_params("wilkinson_1to4_wideband_v4", case_g, {"sec1_horiz_mm": 250.0})
            with self.assertRaises(ToolError) as pre_err:
                capabilities.invoke(
                    "rf_m4_realizability_gate",
                    {
                        "device_id": "wilkinson_1to4_wideband_v4",
                        "archive_dir": str(case_g),
                        "presolve_checks": {"enable": True},
                    },
                )
            self.assertEqual(pre_err.exception.error["code"], "INVALID_INPUT")

        from jsonschema import Draft202012Validator
        trial_schema = capabilities._TOOLS["rf_m4_submit_trial"].input_schema
        self.assertTrue(
            Draft202012Validator(trial_schema).is_valid(
                {
                    "device_id": "wilkinson_1to4_wideband_v4",
                    "base_archive_dir": "runs/rf_agent/blind_cases/case_g",
                    "trial_name": "a" * 40,
                    "parameter_overrides": {"r2_ohm": 200.0},
                    "request_id": "req_long_name_01",
                }
            )
        )

        from scripts import direct_blind_eval
        self.assertEqual(
            direct_blind_eval.ALLOWED_BLIND_TOOLS,
            capabilities._BLIND_SANDBOX_TOOLS | {"todo_write", "create_goal", "update_goal", "get_goal"},
        )

        # P0-2: paper devices default to 0.1 mm grid snapping end-to-end
        for dev, good_ov, snapped_checks, bad_ov in (
            (
                "paper_p04_zhu_mwcl2005_uwb_mmr_v4",
                {"central_len_mm": 7.73},
                {"central_len_mm": 7.7},
                None,
            ),
            (
                "paper_alazemi_jmw2025_triband_blc_v4",
                {"l11_mm": 7.53},
                {"l11_mm": 7.5},
                None,
            ),
            (
                "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
                {"lc1_mm": 16.0, "h_12_mm": 2.4},
                {"lc1_mm": 16.0, "h_12_mm": 2.4},
                {"off_12_mm": 4.2},  # collides with WR34 sidewall a/2=4.318 with r=0.6
            ),
        ):
            src_dev = repro_root / dev
            if not (src_dev / "design_variables.json").is_file():
                src_dev = m1_m4_tools.ROOT / "runs" / "rf_agent" / "devices_v4_20261202" / dev
            if (src_dev / "design_variables.json").is_file():
                with tempfile.TemporaryDirectory(dir=m1_m4_tools.ROOT / "runs" / "rf_agent") as tmp_runs:
                    base_case = Path(tmp_runs) / f"tmp_{dev[:10]}"
                    base_case.mkdir()
                    shutil.copy2(src_dev / "design_variables.json", base_case / "design_variables.json")
                    tp, ch = m1_m4_tools.validate_m4_trial_params(dev, base_case, good_ov)
                    for k, expected_v in snapped_checks.items():
                        self.assertAlmostEqual(tp[k], expected_v, places=5)
                        self.assertIn(k, ch)
                    if bad_ov is not None:
                        with self.assertRaises(ValueError):
                            m1_m4_tools.validate_m4_trial_params(dev, base_case, bad_ov)

        # P0-4 / P0-C: multi-variable comparison cannot prove single-variable causal attribution
        case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
        trial_win = m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / "b_ds_115746" / "t2_cav_center_28g"
        if (case_a / "evidence.json").is_file() and (trial_win / "evidence.json").is_file():
            comps = m1_m4_tools.compare_trial_archives("mmw_28g_siw_bpf_v4", case_a, [trial_win])
            self.assertEqual(len(comps), 1)
            self.assertFalse(comps[0]["is_single_variable"])
            self.assertEqual(comps[0]["verdict"], "indeterminate")
            self.assertGreater(comps[0]["delta_pvs"], 0.9)
            m2 = m1_m4_tools.m2_diagnose(
                device_id="mmw_28g_siw_bpf_v4",
                archive_dir=case_a,
                solve_budget=2,
                solves_used=2,
                trial_archive_dirs=[trial_win],
            )
            self.assertEqual(len(m2["archive_comparisons"]), 1)
            self.assertTrue(all(v["classification"] != "matched" for v in m2["deterministic_verification"]))
            m3 = m1_m4_tools.m3_eval_audit(
                device_id="mmw_28g_siw_bpf_v4",
                archive_dir=case_a,
                claims=[
                    {
                        "claim_id": "CMP_CLAIM",
                        "claim_text": "Controlled trial CMP1 therefore fixed the passband match by shortening cav1_len_mm.",
                        "cited_evidence_ids": ["CMP1"],
                        "causal_target": "cav1_len_mm",
                    }
                ],
                trial_archive_dirs=[trial_win],
            )
            self.assertEqual(m3["claims"][0]["label"], "Not Addressed")

        # Single-variable comparison yields matched + Supported, and negative delta_pvs yields sensitive (not contradicted)
        from unittest import mock
        base_mock = {
            "archive_dir": "runs/base",
            "gate_verdict": "VALID_FAIL",
            "ready_for_acceptance": False,
            "model_validity": {"status": "PASS", "convergence": {"gate_passed": True}},
            "physical_consistency": {"status": "PASS"},
            "spec_compliance": {
                "status": "FAIL",
                "pvs": 0.4,
                "passing_metrics": [],
                "failing_metrics": ["s11_db"],
                "metrics": [{"metric": "s11_db", "worst_value": -4.0, "threshold": -14.0, "violation": 10.0}],
            },
            "engineering_diagnostics": {"current_parameters": {"cav1_len_mm": 4.65, "cav2_len_mm": 5.05}},
            "evidence_facts": [],
            "domain_knowledge_notes": [],
            "artifacts": {"model_path": "b.aedt", "model_sha256": "aaa", "touchstone_path": "b.s2p", "touchstone_sha256": "bbb"},
        }
        sv_good = {
            **base_mock,
            "archive_dir": "runs/sv_good",
            "gate_verdict": "VALID_PASS",
            "spec_compliance": {"status": "PASS", "pvs": 0.95, "passing_metrics": ["s11_db"], "failing_metrics": [], "metrics": [{"metric": "s11_db", "worst_value": -16.0, "threshold": -14.0, "violation": 0.0}]},
            "engineering_diagnostics": {"current_parameters": {"cav1_len_mm": 4.25, "cav2_len_mm": 5.05}},
            "artifacts": {"model_path": "g.aedt", "model_sha256": "ccc", "touchstone_path": "g.s2p", "touchstone_sha256": "ddd"},
        }
        sv_bad = {
            **base_mock,
            "archive_dir": "runs/sv_bad",
            "spec_compliance": {"status": "FAIL", "pvs": 0.25, "passing_metrics": [], "failing_metrics": ["s11_db"], "metrics": [{"metric": "s11_db", "worst_value": -2.0, "threshold": -14.0, "violation": 12.0}]},
            "engineering_diagnostics": {"current_parameters": {"cav1_len_mm": 4.85, "cav2_len_mm": 5.05}},
            "artifacts": {"model_path": "d.aedt", "model_sha256": "eee", "touchstone_path": "d.s2p", "touchstone_sha256": "fff"},
        }
        mock_by_dir = {"runs/base": base_mock, "runs/sv_good": sv_good, "runs/sv_bad": sv_bad}
        with mock.patch.object(m1_m4_tools, "m1_validity_gate", side_effect=lambda device_id=None, archive_dir=None, **kw: mock_by_dir[str(archive_dir)]):
            sv_comps = m1_m4_tools.compare_trial_archives("mmw_28g_siw_bpf_v4", "runs/base", ["runs/sv_good", "runs/sv_bad"])
            self.assertEqual(sv_comps[0]["verdict"], "matched")
            self.assertTrue(sv_comps[0]["is_single_variable"])
            self.assertEqual(sv_comps[1]["verdict"], "sensitive")
            self.assertEqual(sv_comps[1]["sensitivity"], "sensitive")
            m3_sv = m1_m4_tools.m3_eval_audit(
                device_id="mmw_28g_siw_bpf_v4",
                archive_dir="runs/base",
                claims=[
                    {
                        "claim_id": "SV_CLAIM",
                        "claim_text": "Controlled trial CMP1 therefore fixed s11_db by tuning cav1_len_mm.",
                        "cited_evidence_ids": ["CMP1"],
                        "causal_target": "cav1_len_mm",
                    }
                ],
                trial_archive_dirs=["runs/sv_good"],
            )
            self.assertEqual(m3_sv["claims"][0]["label"], "Supported")

    def test_rf_task_decompose_plan_loop(self):
        from rf_agent.fault_injection import assert_no_ground_truth_leakage
        from rf_agent.m3_coopt_and_routing import build_rf_task_plan_loop
        from unittest import mock

        case_g = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_g"
        if (case_g / "evidence.json").is_file():
            res = capabilities.invoke(
                "rf_task_decompose_plan_loop",
                {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_g), "solve_budget": 3, "solves_used": 0},
            )
            self.assertEqual(res["loop"]["loop_action"], "EXECUTE_NEXT_TRIAL")
            self.assertGreaterEqual(len(res["decomposition"]["subtasks"]), 2)
            self.assertFalse(res["decomposition"]["orthogonality_verified"])
            self.assertNotIn("can tune independently", res["decomposition"]["coupling_note"])
            self.assertNotIn("circuit_level_prediction_unverified_by_hfss", res)
            self.assertTrue(res["hfss_evidence_grounded"])
            self.assertEqual(res["plan"]["remaining_budget"], 3)
            # P1-1, P1-2, P1-3: single-variable step, aligned next_trial_hint, direction-aware prediction wording
            first_step = next(s for s in res["plan"]["steps"] if s["step_id"] == res["loop"]["next_step_id"])
            self.assertEqual(first_step["trial_mode"], "single_variable_controlled")
            self.assertEqual(len(first_step["control_variables"]), 1)
            self.assertEqual(first_step["controlled_variable"], first_step["control_variables"][0])
            self.assertTrue(first_step["circuit_level_prediction_unverified_by_hfss"])
            self.assertNotIn("reduces", first_step["falsifiable_prediction"].lower())
            self.assertIn("improves", first_step["falsifiable_prediction"].lower())
            hint = res["loop"]["next_trial_hint"]
            self.assertIsNotNone(hint)
            self.assertTrue(hint["circuit_level_prediction_unverified_by_hfss"])
            self.assertEqual(hint["target_hypothesis_id"], first_step["target_hypothesis_id"])
            self.assertEqual(hint["controlled_variable"], first_step["controlled_variable"])
            self.assertEqual(set(hint["parameter_overrides"].keys()), {first_step["controlled_variable"]})
            assert_no_ground_truth_leakage(res)

            exhausted = capabilities.invoke(
                "rf_task_decompose_plan_loop",
                {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_g), "solve_budget": 2, "solves_used": 2},
            )
            self.assertEqual(exhausted["loop"]["loop_action"], "STOP_BUDGET_EXHAUSTED")
            self.assertIsNone(exhausted["loop"]["next_trial_hint"])

        case_b = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_b"
        if (case_b / "evidence.json").is_file():
            blk = capabilities.invoke(
                "rf_task_decompose_plan_loop",
                {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_b), "solve_budget": 2, "solves_used": 0},
            )
            self.assertEqual(blk["loop"]["loop_action"], "BLOCK_FIX_VALIDITY")
            self.assertEqual(blk["loop"]["recommended_tool"], "rf_m4_submit_audit_3d")

        case_c = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_c"
        if (case_c / "evidence.json").is_file():
            ok_res = capabilities.invoke(
                "rf_task_decompose_plan_loop",
                {"device_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4", "archive_dir": str(case_c), "solve_budget": 2, "solves_used": 0},
            )
            self.assertEqual(ok_res["loop"]["loop_action"], "DONE_VERIFY_AND_CLOSE")

        # Codex II-1, II-2, P1-4, P1-5, P1-c: cumulative baseline jump + 2 flat trials triggers stagnation,
        # excludes INVALID_UNKNOWN high-PVS trial, and emits S1_SWITCH_DIAGNOSIS (NO S1_HFSS_TRIAL).
        stag = build_rf_task_plan_loop(
            m1_result={
                "device_id": "wilkinson_1to4_wideband_v4",
                "archive_dir": "runs/rf_agent/blind_cases/case_g",
                "model_validity": {"status": "PASS"},
                "physical_consistency": {"status": "PASS"},
                "spec_compliance": {"status": "FAIL", "pvs": 0.10, "failing_metrics": ["wideband_min_iso_db"]},
            },
            physics_reduction={"dissipation_svd": {"lossiest_mode": "odd_anti_phase"}, "warm_start_length_scale_hint": 1.0},
            m2_diagnosis={
                "hypotheses": [{"hypothesis_id": "H_iso", "mechanism": "odd_mode", "suspected_parameters": ["r1_ohm", "r2_ohm"], "summary": "iso"}],
                "deterministic_verification": [],
                "archive_comparisons": [
                    {"comparison_id": "CMP_INV", "trial_name": "bad_unconverged", "trial_gate_verdict": "INVALID_UNKNOWN", "trial_valid": False, "trial_converged": False, "provenance_verified": True, "trial_pvs": 0.99, "delta_pvs": 0.89, "is_single_variable": True, "trial_archive_dir": "runs/bad"},
                    {"comparison_id": "CMP1", "trial_name": "t1", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.80, "delta_pvs": 0.70, "is_single_variable": True, "trial_archive_dir": "runs/t1"},
                    {"comparison_id": "CMP2", "trial_name": "t2", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.805, "delta_pvs": 0.705, "is_single_variable": True, "trial_archive_dir": "runs/t2"},
                    {"comparison_id": "CMP3", "trial_name": "t3", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.810, "delta_pvs": 0.710, "is_single_variable": True, "trial_archive_dir": "runs/t3"},
                ],
                "m4_routing": {},
            },
            solve_budget=5,
            solves_used=3,
        )
        self.assertTrue(stag["loop"]["stagnation_detected"])
        self.assertEqual(stag["loop"]["loop_action"], "SWITCH_DIAGNOSIS_STAGNATED")
        self.assertEqual(stag["loop"]["next_step_id"], "S1_SWITCH_DIAGNOSIS")
        self.assertEqual(stag["loop"]["recommended_tool"], "rf_m1_physics_reduce")
        self.assertIsNone(stag["loop"]["next_trial_hint"])
        self.assertNotIn("S1_HFSS_TRIAL", [s["step_id"] for s in stag["plan"]["steps"]])
        self.assertAlmostEqual(stag["loop"]["best_pvs"], 0.810, places=5)
        self.assertEqual(len(stag["loop"]["invalid_trials"]), 1)

        # Codex II-3: VALID_SPEC_UNKNOWN must NOT enter VALID_FAIL / EXECUTE_NEXT_TRIAL
        unk = build_rf_task_plan_loop(
            m1_result={
                "device_id": "wilkinson_1to4_wideband_v4",
                "archive_dir": "runs/rf_agent/blind_cases/case_g",
                "model_validity": {"status": "PASS"},
                "physical_consistency": {"status": "PASS"},
                "spec_compliance": {"status": "UNKNOWN", "pvs": None, "failing_metrics": []},
            },
            physics_reduction=None,
            m2_diagnosis={"hypotheses": [{"hypothesis_id": "H1", "suspected_parameters": ["r1_ohm"]}], "deterministic_verification": [], "archive_comparisons": []},
            solve_budget=3,
            solves_used=0,
        )
        self.assertEqual(unk["decomposition"]["overall_status"], "VALID_SPEC_UNKNOWN")
        self.assertEqual(unk["loop"]["loop_action"], "BLOCK_SPEC_UNKNOWN")
        self.assertEqual(unk["loop"]["next_step_id"], "S1_COMPLETE_SPEC_EVIDENCE")
        self.assertNotIn("S1_HFSS_TRIAL", [s["step_id"] for s in unk["plan"]["steps"]])

        # P1-6: zero active hypotheses never emits empty S1_HFSS_TRIAL
        no_hyp = build_rf_task_plan_loop(
            m1_result={
                "device_id": "wilkinson_1to4_wideband_v4",
                "archive_dir": "runs/rf_agent/blind_cases/case_g",
                "model_validity": {"status": "PASS"},
                "physical_consistency": {"status": "PASS"},
                "spec_compliance": {"status": "FAIL", "pvs": 0.4, "failing_metrics": ["s11"]},
            },
            physics_reduction=None,
            m2_diagnosis={"hypotheses": [], "deterministic_verification": [], "archive_comparisons": []},
            solve_budget=3,
            solves_used=0,
        )
        self.assertEqual(no_hyp["loop"]["loop_action"], "BLOCK_NO_ACTIVE_HYPOTHESIS")
        self.assertEqual(no_hyp["loop"]["next_step_id"], "S1_REDIAGNOSE_HYPOTHESES")
        self.assertNotIn("S1_HFSS_TRIAL", [s["step_id"] for s in no_hyp["plan"]["steps"]])

        # P1-8: m2_task_plan_loop propagates unexpected RuntimeError from m1_physics_reduce
        if (case_g / "evidence.json").is_file():
            with mock.patch.object(m1_m4_tools, "m1_physics_reduce", side_effect=RuntimeError("boom_bug")):
                with self.assertRaises(RuntimeError):
                    m1_m4_tools.m2_task_plan_loop("wilkinson_1to4_wideband_v4", archive_dir=case_g)

    def test_p0_a_and_blind_eval_scoring_and_persistence(self):
        from scripts import direct_blind_eval
        from unittest import mock

        # P0-A: _submit_m4_audit_3d binds output_dir + blind_sandbox_env into payload, and _sync_job_blind_env clears stale env
        case_a = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_a"
        if (case_a / "case_a.aedt").is_file():
            with tempfile.TemporaryDirectory(dir=m1_m4_tools.ROOT / "runs" / "rf_agent" / "m4_t") as scoped_dir:
                prev_env = {k: os.environ.get(k) for k in ("RF_BLIND_SANDBOX", "RF_BLIND_CASE_ROOT", "RF_BLIND_TRIAL_ROOT")}
                try:
                    os.environ["RF_BLIND_SANDBOX"] = "1"
                    os.environ["RF_BLIND_CASE_ROOT"] = str(case_a.resolve())
                    os.environ["RF_BLIND_TRIAL_ROOT"] = scoped_dir
                    from rf_agent.tool_policy import ToolPolicy
                    pol = ToolPolicy(scope="b_test_scope", solve_budget=3)
                    kind, payload = capabilities._submit_m4_audit_3d(pol, "mmw_28g_siw_bpf_v4", "req_p0a", archive_dir=str(case_a))
                    self.assertEqual(kind, "m4_audit_3d")
                    self.assertTrue(Path(payload["output_dir"]).resolve().is_relative_to(Path(scoped_dir).resolve()))
                    self.assertEqual(payload["blind_sandbox_env"]["RF_BLIND_TRIAL_ROOT"], scoped_dir)

                    # Simulate stale env from another session in worker, then verify _sync_job_blind_env resets cleanly
                    os.environ["RF_BLIND_CASE_ROOT"] = "C:/wrong_case"
                    jobs._sync_job_blind_env({"blind_sandbox_env": payload["blind_sandbox_env"]})
                    self.assertEqual(os.environ["RF_BLIND_CASE_ROOT"], str(case_a.resolve()))
                    jobs._sync_job_blind_env({})
                    self.assertNotIn("RF_BLIND_SANDBOX", os.environ)
                finally:
                    for k, v in prev_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v

        # Codex I-1, I-2, I-3: _audit_model_trials eligibility & _persist_hard_blind_attempt safety
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            def _mk_trial(name: str, *, pvs: float, sha_ok: bool, conv_ok: bool, audit_ok: bool | None, all_pass: bool):
                td = troot / name
                td.mkdir(parents=True)
                m = td / "m.aedt"
                ts = td / "t.s2p"
                m.write_text(name, encoding="utf-8")
                ts.write_text("# GHZ S MA R 50\n3.5 0.1 0 0.9 0 0.9 0 0.1 0\n", encoding="utf-8")
                from rf_agent.evidence_reliability import sha256_file
                (td / "evidence.json").write_text(json.dumps({
                    "model_path": str(m),
                    "model_sha256": sha256_file(m) if sha_ok else "badsha",
                    "touchstone_path": str(ts),
                    "touchstone_sha256": sha256_file(ts),
                    "convergence": {"gate_passed": conv_ok, "delta_s": 0.01, "passes": 10},
                }), encoding="utf-8")
                (td / "metrics.json").write_text(json.dumps({"pvs": pvs, "all_constraints_passed": all_pass}), encoding="utf-8")
                (td / "design_variables.json").write_text(json.dumps({"geometry_ir": {"parameters": {"w50_mm": 1.6}}}), encoding="utf-8")
                if audit_ok is not None:
                    (td / "audit_3d").mkdir()
                    (td / "audit_3d" / "audit_3d.json").write_text(json.dumps({"checks_passed": audit_ok}), encoding="utf-8")
                res_p = td / "res.json"
                res_p.write_text(json.dumps({"archive_dir": str(td)}), encoding="utf-8")
                return {"state": "completed", "result_path": str(res_p)}

            jmap = {
                "j_bad_sha": _mk_trial("t_bad_sha", pvs=1.0, sha_ok=False, conv_ok=True, audit_ok=True, all_pass=True),
                "j_bad_conv": _mk_trial("t_bad_conv", pvs=0.99, sha_ok=True, conv_ok=False, audit_ok=True, all_pass=True),
                "j_bad_3d": _mk_trial("t_bad_3d", pvs=0.98, sha_ok=True, conv_ok=True, audit_ok=False, all_pass=True),
                "j_good": _mk_trial("t_good", pvs=0.75, sha_ok=True, conv_ok=True, audit_ok=True, all_pass=False),
            }
            with mock.patch.object(jobs, "get_job", side_effect=lambda jid: jmap[jid]):
                aud = direct_blind_eval._audit_model_trials(list(jmap.keys()))
            self.assertEqual(aud["eligible_trials_count"], 1)
            self.assertEqual(aud["excluded_trials_count"], 3)
            self.assertEqual(aud["best_trial"]["trial_name"], "t_good")

            # Codex I-3: atomic non-destructive merge & JSONL attempt log
            rf = troot / "results.json"
            af = troot / "attempts.jsonl"
            direct_blind_eval._persist_hard_blind_attempt(
                {"ablation_mode": "full_m1_m4", "case_id": "case_g", "model": "m1", "session_id": "s_ok", "best_pvs": 1.0, "solved_all_constraints": True},
                results_file=rf, attempts_file=af,
            )
            merged = direct_blind_eval._persist_hard_blind_attempt(
                {"ablation_mode": "full_m1_m4", "case_id": "case_g", "model": "m1", "session_id": "s_err", "status": "error", "error": "boom"},
                results_file=rf, attempts_file=af,
            )
            self.assertEqual(len(merged["rows"]), 1)
            self.assertEqual(merged["rows"][0]["session_id"], "s_ok")
            self.assertEqual(len(af.read_text(encoding="utf-8").strip().splitlines()), 2)

    def test_m2_plan_loop_branches_from_best_converged_unaudited_trial(self):
        from rf_agent.fault_injection import assert_no_ground_truth_leakage

        case_f = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_f"
        src_coupler = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "mmw_28g_siw_coupler_v4"
        if not ((case_f / "evidence.json").is_file() and (src_coupler / "native.s4p").is_file()):
            return
        with tempfile.TemporaryDirectory(dir=m1_m4_tools.ROOT / "runs" / "rf_agent") as tmp_runs:
            tr_dir = Path(tmp_runs) / "t1_improved_unaudited"
            shutil.copytree(src_coupler, tr_dir, ignore=shutil.ignore_patterns("*.aedtresults", "audit_3d"))
            ev = json.loads((tr_dir / "evidence.json").read_text(encoding="utf-8-sig"))
            ev["model_path"] = str((tr_dir / "mmw_28g_siw_coupler_v4.aedt").resolve())
            ev["touchstone_path"] = str((tr_dir / "native.s4p").resolve())
            (tr_dir / "evidence.json").write_text(json.dumps(ev), encoding="utf-8")

            pl = m1_m4_tools.m2_task_plan_loop(
                "mmw_28g_siw_coupler_v4",
                archive_dir=case_f,
                trial_archive_dirs=[tr_dir],
                solve_budget=3,
                solves_used=1,
            )
            bg = pl["branch_guidance"]
            self.assertTrue(bg["beats_baseline"])
            self.assertEqual(Path(bg["recommended_base_archive_dir"]).resolve(), tr_dir.resolve())
            self.assertAlmostEqual(bg["best_pvs"], 1.0, places=5)
            self.assertEqual(Path(pl["active_best_diagnostics"]["archive_dir"]).resolve(), tr_dir.resolve())
            assert_no_ground_truth_leakage(pl)

    def test_validate_m4_trial_params_auto_snaps_inherited_off_grid_base(self):
        from rf_agent.devices_v4.parametric_hfss_v4 import validate_grid_params

        case_e = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_e"
        if not (case_e / "design_variables.json").is_file():
            return
        tp, changed = m1_m4_tools.validate_m4_trial_params(
            "paper_alazemi_jmw2025_triband_blc_v4",
            case_e,
            {"l11_mm": 7.4},
        )
        self.assertEqual(tp["l4_mm"], 2.5)
        self.assertIn("l4_mm", changed)
        validate_grid_params(tp, grid_mm=0.1)

    def test_iter7_joint_hint_alazemi_coupling_and_muntoni_cp(self):
        spec_e = m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_alazemi_jmw2025_triband_blc_v4"]
        active_e_m1 = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["kr_err_1p5g_db", "s21_4p2g_db", "kr_err_4p2g_db"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "l1_mm": 11.1, "w1_mm": 1.0, "l2_mm": 8.2, "w2_mm": 3.4,
                    "lf_mm": 36.0, "wf_mm": 3.4, "l3_mm": 6.7, "l4_mm": 2.5,
                    "l5_mm": 9.8, "l6_mm": 9.8, "l7_mm": 6.2, "l8_mm": 11.3,
                    "l9_mm": 18.5, "l10_mm": 18.5, "l11_mm": 9.1, "l12_mm": 9.5,
                }
            },
        }
        active_e_phys = {
            "multi_band": True,
            "scale_hint_applicable": False,
            "warm_start_length_scale_hint": 1.0,
            "matched_band_analysis": {"per_band_notches": [{"target_ghz": 1.5, "nearest_s11_notch_ghz": 1.53, "notch_shift_pct": 2.0}]},
            "band_checkpoints": [
                {"f_ghz": 1.5, "split_s41_minus_s31_db": 1.12, "phase_s41_minus_s31_deg": 91.5},
                {"f_ghz": 2.4, "split_s41_minus_s31_db": 1.75, "phase_s41_minus_s31_deg": 106.0},
                {"f_ghz": 4.2, "split_s41_minus_s31_db": 4.82, "phase_s41_minus_s31_deg": 59.4},
            ],
        }
        jh_w1 = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_alazemi_jmw2025_triband_blc_v4", spec_e, None, active_e_m1, active_e_phys, 0.1
        )
        self.assertIsNotNone(jh_w1)
        ov_w1 = jh_w1["parameter_overrides"]
        self.assertEqual(ov_w1.get("w1_mm"), 1.1)
        self.assertNotIn("l11_mm", ov_w1)
        self.assertNotIn("l12_mm", ov_w1)
        self.assertEqual(ov_w1.get("l5_mm"), 9.4)
        self.assertEqual(ov_w1.get("l6_mm"), 9.4)

        spec_m = m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_muntoni_access2024_cp_stacked_v4"]
        active_m_m1 = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["s11_2p6_db", "ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 41.5, "lc1_mm": 9.0,
                    "lp2_mm": 49.5, "lc2_mm": 8.0, "hb_mm": 13.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                }
            },
        }
        active_m_phys = {
            "multi_band": False,
            "scale_hint_applicable": True,
            "observed_center_ghz": 2.30,
            "target_center_ghz": 2.60,
            "warm_start_length_scale_hint": 2.30 / 2.60,
            "matched_band_analysis": {},
            "band_checkpoints": [],
        }
        jh_m = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m_m1, active_m_phys, 0.1
        )
        self.assertIsNotNone(jh_m)
        ov_m = jh_m["parameter_overrides"]
        self.assertLess(ov_m["lp1_mm"], 38.0)
        self.assertLess(ov_m["lp2_mm"], 45.0)
        self.assertGreater(ov_m["lc1_mm"], 9.0)
        self.assertGreater(ov_m["lc2_mm"], 8.0)

    def test_iter8_blind_default_and_muntoni_farfield_ar_shift_hint(self):
        # 1. Blind sandbox defaults archive_dir on rf_m1_physics_reduce / rf_m4_submit_trial while rf_m1_validity_gate stays strict
        case_h = m1_m4_tools.ROOT / "runs" / "rf_agent" / "blind_cases" / "case_h"
        if (case_h / "evidence.json").is_file():
            prev_sbx = os.environ.get("RF_BLIND_SANDBOX")
            prev_case = os.environ.get("RF_BLIND_CASE_ROOT")
            os.environ["RF_BLIND_SANDBOX"] = "1"
            os.environ["RF_BLIND_CASE_ROOT"] = str(case_h.resolve())
            try:
                pr_def = capabilities.invoke("rf_m1_physics_reduce", {"device_id": "paper_muntoni_access2024_cp_stacked_v4"})
                self.assertEqual(pr_def["module"], "M1_physics_reduction")
                pol = capabilities.ToolPolicy(scope="h_test_scope", solve_budget=3)
                kind, payload = capabilities._submit_m4_trial(
                    pol,
                    "paper_muntoni_access2024_cp_stacked_v4",
                    "x" * 52,
                    {"lp1_mm": 39.0},
                )
                self.assertEqual(kind, "m4_trial")
                self.assertLessEqual(len(payload["trial_name"]), 40)
            finally:
                if prev_sbx is None:
                    os.environ.pop("RF_BLIND_SANDBOX", None)
                else:
                    os.environ["RF_BLIND_SANDBOX"] = prev_sbx
                if prev_case is None:
                    os.environ.pop("RF_BLIND_CASE_ROOT", None)
                else:
                    os.environ["RF_BLIND_CASE_ROOT"] = prev_case

        # 2. Case 4 Muntoni AR-shift hint fires even when S11 matched center already passes
        spec_m = m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_muntoni_access2024_cp_stacked_v4"]
        active_m_m1 = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 39.0, "lc1_mm": 12.5,
                    "lp2_mm": 46.5, "lc2_mm": 12.0, "hb_mm": 13.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {"ar_min_db": 1.2, "ar_min_freq_ghz": 2.25, "ar_center_vs_f0_ghz": -0.35},
            },
        }
        active_m_phys = {"multi_band": False, "scale_hint_applicable": False, "warm_start_length_scale_hint": 1.0, "matched_band_analysis": {}, "band_checkpoints": []}
        jh_ar = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m_m1, active_m_phys, 0.1
        )
        self.assertIsNotNone(jh_ar)
        self.assertLess(jh_ar["parameter_overrides"]["lp1_mm"], 37.5)
        self.assertLess(jh_ar["parameter_overrides"]["lp2_mm"], 45.0)

    def test_iter9_blind_env_map_and_muntoni_saddle_hint(self):
        from scripts.direct_blind_eval import _blind_env_map, _sandbox_args

        for mode in ("full_m1_m4", "bare_no_m1_m3"):
            emap = _blind_env_map(ablation_mode=mode, case_id="case_h", write_scope="h_test")
            allowed = set(emap["RF_BLIND_ALLOWED_TOOLS"].split(","))
            self.assertNotIn("rf_m4_list_devices", allowed)
            self.assertEqual(emap["RF_AUTO_PRUNE_AEDTRESULTS"], "1")
            self.assertEqual(emap["RF_JOB_STALL_TIMEOUT_S"], "1200")
            sbx = _sandbox_args("C:/tmp/w", ablation_mode=mode, case_id="case_h", write_scope="h_test")
            self.assertEqual(sbx["extra_env"]["RF_BLIND_ALLOWED_TOOLS"], emap["RF_BLIND_ALLOWED_TOOLS"])

        # Muntoni AR dual-valley/saddle gentle trim when AR min passes (2.07 dB) & band width >= 0.25 GHz
        # while ar_3db_center is shifted (2.45 vs 2.60) and inter-valley saddle exceeds 2.3 dB -> raise hb_mm.
        spec_m = m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_muntoni_access2024_cp_stacked_v4"]
        active_m1 = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 39.0, "lc1_mm": 13.5,
                    "lp2_mm": 46.5, "lc2_mm": 12.0, "hb_mm": 13.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {
                    "ar_min_db": 0.17,
                    "ar_min_freq_ghz": 2.30,
                    "ar_at_f0_db": 2.07,
                    "ar_3db_band_ghz": [2.25, 2.65],
                    "ar_3db_center_ghz": 2.45,
                    "ar_saddle_max_db": 2.77,
                },
            },
        }
        active_phys = {"multi_band": False, "scale_hint_applicable": False, "warm_start_length_scale_hint": 1.0, "matched_band_analysis": {}, "band_checkpoints": []}
        jh = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m1, active_phys, 0.1
        )
        self.assertIsNotNone(jh)
        self.assertTrue(jh["advisory_only"])
        self.assertTrue(jh["circuit_level_prediction_unverified_by_hfss"])
        self.assertLess(jh["parameter_overrides"]["lp1_mm"], 39.0)
        self.assertLess(jh["parameter_overrides"]["lp2_mm"], 46.5)
        self.assertGreater(jh["parameter_overrides"]["hb_mm"], 13.5)

        # Narrow single-valley (ar_bw=0.05 < 0.25, ar_saddle=None) when S11 already passes -> Case 4 scales lp1/lp2
        # WITHOUT bumping hb_mm up (only over-coupled saddle > 2.3 raises hb_mm); lc1/lp1 ~ 0.39 is already optimal.
        active_m1_narrow = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": dict(active_m1["engineering_diagnostics"]["current_parameters"]),
                "far_field_cp": {
                    "ar_min_db": 1.2,
                    "ar_min_freq_ghz": 2.25,
                    "ar_3db_band_ghz": [2.25, 2.30],
                    "ar_3db_center_ghz": 2.275,
                },
            },
        }
        active_phys_case1_trap = {
            "multi_band": False,
            "scale_hint_applicable": True,
            "observed_center_ghz": 2.43,
            "target_center_ghz": 2.60,
            "warm_start_length_scale_hint": 0.9346,
            "matched_band_analysis": {},
            "band_checkpoints": [],
        }
        jh_nar = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m1_narrow, active_phys_case1_trap, 0.1
        )
        self.assertIsNotNone(jh_nar)
        self.assertLess(jh_nar["parameter_overrides"]["lp1_mm"], 35.0)
        self.assertLess(jh_nar["parameter_overrides"]["lp2_mm"], 41.5)
        self.assertNotIn("hb_mm", jh_nar["parameter_overrides"])

        # Case 1 blended S11 + AR min freq jump + asymmetric lc1~0.38*lp1, keeping hb_mm=13.5
        active_m1_base = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["s11_2p6_db", "ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 41.5, "lc1_mm": 11.5,
                    "lp2_mm": 49.5, "lc2_mm": 12.0, "hb_mm": 13.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {"ar_min_db": 6.1, "ar_min_freq_ghz": 2.1, "ar_3db_band_ghz": None, "ar_3db_center_ghz": 2.1},
            },
        }
        active_phys_base = {
            "multi_band": False,
            "scale_hint_applicable": True,
            "observed_center_ghz": 2.445,
            "target_center_ghz": 2.60,
            "warm_start_length_scale_hint": 0.9404,
            "matched_band_analysis": {},
            "band_checkpoints": [],
        }
        jh_base = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m1_base, active_phys_base, 0.1
        )
        self.assertIsNotNone(jh_base)
        self.assertLess(jh_base["parameter_overrides"]["lp1_mm"], 37.5)
        self.assertLess(jh_base["parameter_overrides"]["lp2_mm"], 44.5)
        self.assertGreater(jh_base["parameter_overrides"]["lc1_mm"], 11.5)
        self.assertNotIn("hb_mm", jh_base["parameter_overrides"])

        # Case 4 under-split dual valleys (ar_min=0.457, saddle=0.592 <= 1.5, arbw < 16%) -> lc1 up & hb_mm down (15.5 -> 14.5)
        active_m1_undersplit = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 35.8, "lc1_mm": 12.5,
                    "lp2_mm": 42.6, "lc2_mm": 12.0, "hb_mm": 15.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {
                    "ar_min_db": 0.457,
                    "ar_min_freq_ghz": 2.60,
                    "ar_3db_band_ghz": [2.45, 2.85],
                    "ar_3db_center_ghz": 2.65,
                    "ar_saddle_max_db": 0.592,
                },
            },
        }
        jh_us = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m1_undersplit, active_phys, 0.1
        )
        self.assertIsNotNone(jh_us)
        self.assertGreater(jh_us["parameter_overrides"]["lc1_mm"], 12.5)
        self.assertEqual(jh_us["parameter_overrides"]["hb_mm"], 14.5)

        # Float-edge check: ar_3db_center=2.475 with band=[2.40, 2.55] triggers lp1/lp2 re-centering cleanly
        active_m1_float_edge = {
            "spec_compliance": {"status": "FAIL", "failing_metrics": ["ar_3db_fbw_pct"]},
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 36.3, "lc1_mm": 11.6,
                    "lp2_mm": 43.3, "lc2_mm": 12.0, "hb_mm": 14.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {
                    "ar_min_db": 0.236,
                    "ar_min_freq_ghz": 2.45,
                    "ar_3db_band_ghz": [2.40, 2.55],
                    "ar_3db_center_ghz": 2.475,
                },
            },
        }
        jh_fe = m1_m4_tools._build_budget_aware_joint_hint(
            "paper_muntoni_access2024_cp_stacked_v4", spec_m, None, active_m1_float_edge, active_phys, 0.1
        )
        self.assertIsNotNone(jh_fe)
        self.assertLess(jh_fe["parameter_overrides"]["lp1_mm"], 36.3)
        self.assertGreater(jh_fe["parameter_overrides"]["lc1_mm"], 11.6)
        self.assertEqual(jh_fe["parameter_overrides"]["hb_mm"], 14.0)

    def test_m2_diagnose_exposes_joint_hint_and_upgrades_scarce_routing(self) -> None:
        from unittest import mock

        spec_m = m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_muntoni_access2024_cp_stacked_v4"]
        fake_m1 = {
            "archive_dir": "runs/rf_agent/blind_cases/case_h",
            "model_validity": {"status": "PASS", "verdict": "PASS"},
            "physical_consistency": {"status": "PASS", "verdict": "PASS"},
            "spec_compliance": {
                "status": "FAIL",
                "pvs": 0.41,
                "passing_metrics": [],
                "failing_metrics": ["s11_2p6_db", "ar_3db_fbw_pct"],
                "metrics": [
                    {"metric": "s11_2p6_db", "passed": False, "worst_value": -6.0, "threshold": -12.0, "violation": 6.0},
                    {"metric": "ar_3db_fbw_pct", "passed": False, "worst_value": 0.0, "threshold": 16.0, "violation": 16.0},
                ],
            },
            "gate_verdict": "VALID_FAIL",
            "engineering_diagnostics": {
                "current_parameters": {
                    "board_s_mm": 90.0, "lp1_mm": 41.5, "lc1_mm": 12.5,
                    "lp2_mm": 49.5, "lc2_mm": 12.0, "hb_mm": 13.5,
                    "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0,
                },
                "far_field_cp": {"ar_min_db": 6.1, "ar_min_freq_ghz": 2.1, "ar_3db_band_ghz": None, "ar_3db_center_ghz": 2.1},
                "physics_reduction_brief": {"summary": "shifted"},
            },
            "artifacts": {"touchstone_path": "fake.s1p"},
        }
        fake_phys = {
            "multi_band": False,
            "scale_hint_applicable": True,
            "observed_center_ghz": 2.445,
            "target_center_ghz": 2.60,
            "warm_start_length_scale_hint": 0.9404,
            "matched_band_analysis": {},
            "band_checkpoints": [],
        }
        with (
            mock.patch.object(m1_m4_tools, "resolve_m4_archive_dir", return_value=Path("runs/rf_agent/blind_cases/case_h")),
            mock.patch.object(m1_m4_tools, "validate_archive_dir_in_runs", side_effect=lambda p: p),
            mock.patch.object(m1_m4_tools, "m1_validity_gate", return_value=fake_m1),
            mock.patch.object(m1_m4_tools, "parse_touchstone", return_value={"freqs_ghz": [], "S": []}),
            mock.patch.object(m1_m4_tools, "_build_budget_aware_joint_hint", return_value={
                "advisory_only": True,
                "circuit_level_prediction_unverified_by_hfss": True,
                "recommended_base_archive_dir": "runs/rf_agent/blind_cases/case_h",
                "parameter_overrides": {"lp1_mm": 36.3, "lp2_mm": 43.3, "hb_mm": 14.5},
                "rationale": "blended joint scaling",
            }),
            mock.patch.object(m1_m4_tools, "compile_first_principle_symptom_vector", return_value=fake_phys),
            mock.patch.object(m1_m4_tools, "m4_route_decision", return_value={
                "decision_token": "RUN_CONTROLLED_TRIAL",
                "next_recommended_trial": {"strategy": "1d", "parameter_overrides": {"lp1_mm": 39.0}},
            }),
            mock.patch.object(m1_m4_tools, "Path") as mock_path_cls,
        ):
            fake_path_obj = mock.MagicMock()
            fake_path_obj.is_file.return_value = True
            mock_path_cls.return_value = fake_path_obj
            out = m1_m4_tools.m2_diagnose(
                device_id="paper_muntoni_access2024_cp_stacked_v4",
                archive_dir="runs/rf_agent/blind_cases/case_h",
                solve_budget=3,
                solves_used=1,
            )
            self.assertEqual(out["budget_aware_joint_hint"]["parameter_overrides"]["lp1_mm"], 36.3)
            self.assertEqual(out["m4_routing"]["next_recommended_trial"]["strategy"], "physics_warm_start_joint_repair")
            self.assertEqual(out["m4_routing"]["next_recommended_trial"]["parameter_overrides"]["hb_mm"], 14.5)


if __name__ == "__main__":
    unittest.main()
