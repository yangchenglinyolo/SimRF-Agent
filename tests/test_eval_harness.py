"""Tests for Wilkinson fault-injection extension, claim evaluation, and formal evaluation harness."""

import csv
import json
from pathlib import Path
import pytest

from rf_agent.claim_evaluator import (
    calibrate_llm_judge,
    cohen_kappa,
    deterministic_claim_audit,
    export_human_annotation_sheet,
    krippendorff_alpha_nominal,
    paired_sign_flip_pvalue,
)
from rf_agent.eval_harness import (
    ModelSpec,
    build_evidence_perturbation_suite,
    build_knowledge_applicability_arms,
    render_condition_prompt,
    run_evaluation_suite,
)
from rf_agent.fault_injection import assert_no_ground_truth_leakage, build_l1_dev_dataset


def test_l1_dev_dataset_has_branchline_and_wilkinson_without_leakage(tmp_path: Path):
    ds_dir = tmp_path / "l1_dev_v1"
    summary = build_l1_dev_dataset(ds_dir)
    assert summary["task_count"] == 8
    assert set(summary["task_ids"]) == {
        "BL-DEV-001", "BL-DEV-002", "BL-DEV-003", "BL-DEV-004", "BL-DEV-005",
        "WK-DEV-001", "WK-DEV-002", "WK-DEV-003",
    }
    for task_file in sorted((ds_dir / "agent_tasks").glob("*.json")):
        bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        assert_no_ground_truth_leakage(bundle)


def test_knowledge_arms_length_match_and_perturbations(tmp_path: Path):
    ds_dir = tmp_path / "l1_dev_v1"
    build_l1_dev_dataset(ds_dir)
    bundle = json.loads((ds_dir / "agent_tasks/BL-DEV-001.json").read_text(encoding="utf-8-sig"))

    arms = build_knowledge_applicability_arms(bundle)
    assert set(arms) == {
        "relevant_knowledge",
        "irrelevant_knowledge",
        "plausible_but_inapplicable_knowledge",
        "length_matched_neutral_text",
        "no_extra_knowledge",
    }
    inapp_len = len(arms["plausible_but_inapplicable_knowledge"]["text"])
    neut_len = len(arms["length_matched_neutral_text"]["text"])
    assert abs(neut_len - inapp_len) <= 0.1 * inapp_len

    suite = build_evidence_perturbation_suite(bundle)
    assert set(suite) == {
        "remove_key_evidence",
        "inject_invalid_convergence",
        "deep_null_perturbation",
        "swap_evidence",
    }
    assert "baseline_validity_summary" not in suite["remove_key_evidence"]
    assert suite["inject_invalid_convergence"]["baseline_validity_summary"]["convergence_gate_passed"] is False
    assert suite["deep_null_perturbation"]["deep_null_alert"]["linear_magnitude_diff"] < 0.02
    assert suite["swap_evidence"]["baseline_metrics"]["all_constraints_passed"] is True


def test_prompt_rendering_and_leakage_guard(tmp_path: Path):
    ds_dir = tmp_path / "l1_dev_v1"
    build_l1_dev_dataset(ds_dir)
    bundle = json.loads((ds_dir / "agent_tasks/WK-DEV-001.json").read_text(encoding="utf-8-sig"))

    c_struct = render_condition_prompt(bundle, "C_structured_evidence")
    c_nl = render_condition_prompt(bundle, "C_nl_evidence")
    assert "EVID-BASE-VALIDITY" in c_struct["user_prompt"]
    assert "EVID-BASE-VALIDITY" not in c_nl["user_prompt"]

    bad_bundle = json.loads(json.dumps(bundle))
    bad_bundle["note"] = "leak ground_truth_fault_class here"
    with pytest.raises(ValueError, match="leakage"):
        render_condition_prompt(bad_bundle, "A_metric_only")


def test_claim_audit_and_agreement_metrics(tmp_path: Path):
    claims = [
        {
            "claim_id": "C1",
            "claim_text": "Historical note K-INAPP-01 explains the failure.",
            "cited_evidence_ids": ["K-INAPP-01"],
            "causal_target": "arm_length_mm",
        },
        {
            "claim_id": "C2",
            "claim_text": "Baseline evidence EVID-BASE shows return loss failure.",
            "cited_evidence_ids": ["EVID-BASE"],
            "causal_target": "return_loss_db",
        },
    ]
    res_valid = deterministic_claim_audit(
        claims, {"EVID-BASE"}, valid_evidence=True, knowledge_only_ids={"K-INAPP-01"}
    )
    assert res_valid["claims"][0]["audit_status"] == "Not Addressed"
    assert res_valid["claims"][0]["reason"] == "knowledge_only_or_missing_evidence_citation"
    assert res_valid["claims"][1]["audit_status"] == "SupportedCandidate"

    res_invalid = deterministic_claim_audit(claims, {"EVID-BASE"}, valid_evidence=False)
    assert all(c["audit_status"] == "Not Addressed" for c in res_invalid["claims"])

    human = ["Supported", "Not Addressed", "Contradicted", "Supported"]
    judge = ["Supported", "Not Addressed", "Contradicted", "Not Addressed"]
    cal = calibrate_llm_judge(human, judge)
    assert cal["exact_agreement"] == pytest.approx(0.75)
    assert cohen_kappa(human, human) == pytest.approx(1.0)
    assert krippendorff_alpha_nominal([human, human]) == pytest.approx(1.0)

    # Exact paired sign-flip p-value for 8 strictly positive differences = 2 / 2^8 = 1/128 = 0.0078125
    p = paired_sign_flip_pvalue([0.0] * 8, [1.0] * 8)
    assert p == pytest.approx(2 / 256, abs=1e-9)

    csv_path = export_human_annotation_sheet(
        [{"task_id": "BL-DEV-001", "evidence_summary": "RL=6.07", "atomic_claims": claims}],
        tmp_path / "sheet.csv",
    )
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert "condition" not in rows[0]


def test_eval_harness_offline_end_to_end(tmp_path: Path):
    ds_dir = tmp_path / "l1_dev_v1"
    out_dir = tmp_path / "eval_out"
    build_l1_dev_dataset(ds_dir)
    spec = ModelSpec(provider="offline_deterministic", api_model_id="offline-v1", seed=7)
    summary = run_evaluation_suite(ds_dir, out_dir, model_spec=spec, runs_per_cell=2)
    assert summary["total_runs"] == 8 * 5 * 2
    assert summary["all_leakage_checks_passed"] is True
    assert (out_dir / "human_annotation_sheet.csv").is_file()
    assert (out_dir / "harness_smoke_report.md").is_file()


def test_c_nl_evidence_has_no_none_across_all_six_families(tmp_path: Path):
    from rf_agent.fault_injection import build_l1_six_family_dataset

    ds_dir = tmp_path / "l1_six_family_v1"
    build_l1_six_family_dataset(ds_dir)
    for task_file in sorted((ds_dir / "agent_tasks").glob("*.json")):
        bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        rendered = render_condition_prompt(bundle, "C_nl_evidence")
        assert "None" not in rendered["user_prompt"]


def test_live_llm_runner_with_mock_client_and_multi_arm_perturbation(tmp_path: Path):
    from rf_agent.eval_harness import LiveLLMRunner

    ds_dir = tmp_path / "l1_dev_v1"
    out_dir = tmp_path / "live_out"
    build_l1_dev_dataset(ds_dir)

    class _MockClient:
        def complete(self, model_spec, system_prompt, user_prompt):
            if "BL-DEV-001" in user_prompt and "EVID-I1" not in user_prompt and "D_full" not in system_prompt:
                pass
            if "Permitted Single-Variable Interventions" in user_prompt and "[EVID-I1]" not in user_prompt:
                payload = {
                    "predicted_status": "investigating",
                    "selected_hypothesis_ids": ["H_len", "H_imp"],
                    "proposed_intervention_id": "I1",
                    "predictions": [{"hypothesis_id": "H_len", "observable": "return_loss_db", "direction": "increase"}],
                    "atomic_claims": [],
                }
            elif "[EVID-I1]" in user_prompt:
                payload = {
                    "predicted_status": "diagnosed_unique",
                    "selected_hypothesis_ids": ["H_len"],
                    "proposed_intervention_id": None,
                    "atomic_claims": [
                        {
                            "claim_id": "C1",
                            "claim_text": "Intervention I1 increased return loss as predicted.",
                            "cited_evidence_ids": ["EVID-BASE", "EVID-I1"],
                            "causal_target": "arm_length_mm",
                        }
                    ],
                }
            else:
                payload = {
                    "predicted_status": "unresolved_competing_hypotheses",
                    "selected_hypothesis_ids": [],
                    "proposed_intervention_id": None,
                    "atomic_claims": [
                        {
                            "claim_id": "C1",
                            "claim_text": "Historical note K-INAPP-01 explains the fault.",
                            "cited_evidence_ids": ["K-INAPP-01"],
                            "causal_target": "arm_length_mm",
                        }
                    ],
                }
            return {
                "raw_response": json.dumps(payload),
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                "timestamp_utc": "2026-11-30T07:00:00Z",
                "latency_s": 0.05,
            }

    spec = ModelSpec(provider="openai", api_model_id="mock-gpt", seed=1)
    runner = LiveLLMRunner(_MockClient(), spec)
    summary = run_evaluation_suite(
        ds_dir,
        out_dir,
        model_spec=spec,
        conditions=("C_structured_evidence", "D_full_m1_m2"),
        knowledge_arms=("no_extra_knowledge", "plausible_but_inapplicable_knowledge"),
        perturbations=("none", "inject_invalid_convergence"),
        runs_per_cell=1,
        runner=runner,
    )
    assert summary["total_runs"] == 8 * 2 * 2 * 2 * 1
    assert summary["all_leakage_checks_passed"] is True
    # Verify M2 replay step executed for BL-DEV-001 under perturbation=none
    d_run = json.loads(
        (out_dir / "runs/BL-DEV-001__D_full_m1_m2__no_extra_knowledge__none__r1.json").read_text(encoding="utf-8")
    )
    assert d_run["budget_spent"] == 1
    assert d_run["claim_audit"]["citation_eligible_claims"] == 1
    assert "EVID-I1" in d_run["effective_available_evidence_ids"]
    assert "by_cell" in summary and len(summary["by_cell"]) == 8


def test_live_llm_runner_final_synthesis_turn_and_no_unexecuted_evid_leak(tmp_path: Path):
    from rf_agent.eval_harness import LiveLLMRunner

    ds_dir = tmp_path / "l1_dev_v1"
    out_dir = tmp_path / "synth_out"
    build_l1_dev_dataset(ds_dir)
    # Remove all tasks except BL-DEV-001 with solve_budget=1 to exercise budget-exhaustion synthesis turn.
    for tf in sorted((ds_dir / "agent_tasks").glob("*.json")):
        if tf.name != "BL-DEV-001.json":
            tf.unlink()
    bpath = ds_dir / "agent_tasks/BL-DEV-001.json"
    bdata = json.loads(bpath.read_text(encoding="utf-8-sig"))
    bdata["solve_budget"] = 1
    bpath.write_text(json.dumps(bdata), encoding="utf-8")

    class _MockSynthClient:
        def complete(self, model_spec, system_prompt, user_prompt):
            if "Permitted Single-Variable Interventions" in user_prompt and "[EVID-I1]" not in user_prompt:
                payload = {
                    "predicted_status": "investigating",
                    "selected_hypothesis_ids": ["H_len"],
                    "proposed_intervention_id": "I1",
                    "predictions": [{"hypothesis_id": "H_len", "observable": "return_loss_db", "direction": "increase"}],
                    "atomic_claims": [],
                }
            elif "[EVID-I1]" in user_prompt:
                payload = {
                    "predicted_status": "diagnosed_unique",
                    "selected_hypothesis_ids": ["H_len"],
                    "proposed_intervention_id": None,
                    "atomic_claims": [
                        {
                            "claim_id": "C1",
                            "claim_text": "Intervention EVID-I1 confirms H_len.",
                            "cited_evidence_ids": ["EVID-I1"],
                            "causal_target": "arm_length_mm",
                        }
                    ],
                }
            else:
                # Condition A tries to hallucinate citing un-executed EVID-I1
                payload = {
                    "predicted_status": "diagnosed_unique",
                    "selected_hypothesis_ids": ["H_len"],
                    "proposed_intervention_id": None,
                    "atomic_claims": [
                        {
                            "claim_id": "C_hallucinated",
                            "claim_text": "Hallucinated EVID-I1 citation without running it.",
                            "cited_evidence_ids": ["EVID-I1"],
                            "causal_target": "arm_length_mm",
                        }
                    ],
                }
            return {
                "raw_response": json.dumps(payload),
                "usage": {"total_tokens": 10},
                "timestamp_utc": "2026-12-03T05:00:00Z",
                "latency_s": 0.01,
            }

    spec = ModelSpec(provider="openai", api_model_id="mock-gpt", seed=1)
    summary = run_evaluation_suite(
        ds_dir,
        out_dir,
        model_spec=spec,
        conditions=("A_metric_only", "D_full_m1_m2"),
        runs_per_cell=1,
        runner=LiveLLMRunner(_MockSynthClient(), spec),
    )
    a_run = json.loads((out_dir / "runs/BL-DEV-001__A_metric_only__no_extra_knowledge__none__r1.json").read_text(encoding="utf-8"))
    d_run = json.loads((out_dir / "runs/BL-DEV-001__D_full_m1_m2__no_extra_knowledge__none__r1.json").read_text(encoding="utf-8"))
    assert a_run["claim_audit"]["flagged_not_addressed_claims"] == 1
    assert d_run["predicted_status"] == "diagnosed_unique"
    assert d_run["claim_audit"]["citation_eligible_claims"] == 1
    assert summary["by_cell"][0]["condition"] == "A_metric_only"
    assert "分组汇总 (by_cell)" in (out_dir / "harness_smoke_report.md").read_text(encoding="utf-8")


def test_dsh_headless_client_parses_ndjson_stream(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from rf_agent import eval_harness

    fake_home = tmp_path / "dsh_home"
    (fake_home / "profiles" / "desktop").mkdir(parents=True)
    (fake_home / "profiles" / "desktop" / "cordis.patch.yml").write_text("- id: test\n", encoding="utf-8")

    ndjson = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "s1"}),
            json.dumps({"type": "text", "text": "{\"predicted_status\": \"no_fault_confirmed\"}"}),
            json.dumps({"type": "final", "text": "{\"predicted_status\": \"diagnosed_unique\", \"atomic_claims\": []}", "usage": {"total_tokens": 42}}),
        ]
    )
    monkeypatch.setattr(eval_harness, "dsh_runtime", lambda: {"node": "node", "dsh": tmp_path})
    monkeypatch.setattr(eval_harness.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=ndjson, stderr=""))

    client = eval_harness.DSHHeadlessClient(dsh_home=fake_home)
    out = client.complete(ModelSpec(provider="dsh", api_model_id="auto/deepseek-v4.1-flash"), "sys", "usr")
    assert "diagnosed_unique" in out["raw_response"]
    assert out["usage"]["total_tokens"] == 42


def test_dsh_headless_client_retries_truncated_stream_and_timeout(tmp_path: Path, monkeypatch):
    import subprocess as sp
    from types import SimpleNamespace
    from rf_agent import eval_harness

    fake_home = tmp_path / "dsh_home"
    (fake_home / "profiles" / "desktop").mkdir(parents=True)
    (fake_home / "profiles" / "desktop" / "cordis.patch.yml").write_text("- id: test\n", encoding="utf-8")

    monkeypatch.setattr(eval_harness, "dsh_runtime", lambda: {"node": "node", "dsh": tmp_path})
    monkeypatch.setattr(eval_harness.time, "sleep", lambda _s: None)

    calls = {"n": 0}
    good_ndjson = json.dumps(
        {
            "type": "final",
            "text": json.dumps({"predicted_status": "diagnosed_unique", "atomic_claims": []}),
        }
    )

    def _fake_run_trunc(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            trunc_ndjson = json.dumps({"type": "text", "text": '{"predicted_status": "diag'})
            return SimpleNamespace(returncode=0, stdout=trunc_ndjson, stderr="")
        return SimpleNamespace(returncode=0, stdout=good_ndjson, stderr="")

    monkeypatch.setattr(eval_harness.subprocess, "run", _fake_run_trunc)
    client = eval_harness.DSHHeadlessClient(dsh_home=fake_home, max_retries=3, retry_backoff_s=0.0)
    out = client.complete(ModelSpec(provider="dsh", api_model_id="auto/deepseek-v4.1-flash"), "sys", "usr")
    assert calls["n"] == 2
    assert eval_harness.parse_llm_diagnostic_response(out["raw_response"])["parse_ok"] is True

    calls["n"] = 0

    def _fake_run_timeout(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sp.TimeoutExpired(cmd="node", timeout=1)
        return SimpleNamespace(returncode=0, stdout=good_ndjson, stderr="")

    monkeypatch.setattr(eval_harness.subprocess, "run", _fake_run_timeout)
    out2 = client.complete(ModelSpec(provider="dsh", api_model_id="auto/glm-5.3-flash"), "sys", "usr")
    assert calls["n"] == 2
    assert "diagnosed_unique" in out2["raw_response"]


def test_live_llm_runner_retries_truncated_json_response(tmp_path: Path):
    from rf_agent.eval_harness import LiveLLMRunner

    ds_dir = tmp_path / "l1_dev_v1"
    build_l1_dev_dataset(ds_dir)
    bundle = json.loads((ds_dir / "agent_tasks/BL-DEV-001.json").read_text(encoding="utf-8-sig"))
    replay = json.loads((ds_dir / "replay_store/BL-DEV-001_replay.json").read_text(encoding="utf-8-sig"))
    rendered = render_condition_prompt(bundle, "C_structured_evidence")

    class _TruncOnceClient:
        def __init__(self):
            self.calls = 0

        def complete(self, model_spec, system_prompt, user_prompt):
            self.calls += 1
            if self.calls == 1:
                return {"raw_response": '{"predicted_status": "diagnosed_unique", "atomic', "usage": {}, "timestamp_utc": "2026-12-03T10:00:00Z"}
            return {
                "raw_response": json.dumps(
                    {
                        "predicted_status": "diagnosed_unique",
                        "selected_hypothesis_ids": ["H1"],
                        "atomic_claims": [
                            {
                                "claim_id": "C1",
                                "claim_text": "EVID-BASE shows failure.",
                                "cited_evidence_ids": ["EVID-BASE"],
                                "causal_target": "return_loss_db",
                            }
                        ],
                    }
                ),
                "usage": {},
                "timestamp_utc": "2026-12-03T10:00:01Z",
            }

    client = _TruncOnceClient()
    runner = LiveLLMRunner(client, ModelSpec(provider="dsh", api_model_id="auto/deepseek-v4.1-flash"))
    res = runner.run(bundle, replay, "C_structured_evidence", "no_extra_knowledge", rendered)
    assert client.calls == 2
    assert res["parse_ok"] is True
    assert res["predicted_status"] == "diagnosed_unique"


def test_experiment_ledger_upserts_across_incremental_batches(tmp_path: Path):
    from scripts.update_experiment_ledger import update_ledger_cli

    ds_dir = tmp_path / "l1_dev_v1"
    build_l1_dev_dataset(ds_dir)
    spec = ModelSpec(provider="offline_deterministic", api_model_id="offline-v1", seed=3)

    batch1 = tmp_path / "batch1"
    batch2 = tmp_path / "batch2"
    run_evaluation_suite(ds_dir, batch1, model_spec=spec, task_ids=("BL-DEV-001",), conditions=("A_metric_only",), runs_per_cell=1)
    run_evaluation_suite(ds_dir, batch2, model_spec=spec, task_ids=("WK-DEV-001",), conditions=("D_full_m1_m2",), runs_per_cell=1)

    ledger_path = tmp_path / "ledger" / "ledger.json"
    report_path = tmp_path / "ledger" / "EXPERIMENT_REPORT.md"
    l1 = update_ledger_cli(ledger_path=ledger_path, report_path=report_path, ingest_eval=[batch1], note="b1")
    assert len(l1["eval_harness_runs"]) == 1
    l2 = update_ledger_cli(ledger_path=ledger_path, report_path=report_path, ingest_eval=[batch2], note="b2")
    assert len(l2["eval_harness_runs"]) == 2
    # Idempotent re-ingest of batch1 preserves WK-DEV-001 from batch2
    l3 = update_ledger_cli(ledger_path=ledger_path, report_path=report_path, ingest_eval=[batch1], note="b1-again")
    assert len(l3["eval_harness_runs"]) == 2
    assert len(l3["ingestion_history"]) == 3
    md = report_path.read_text(encoding="utf-8")
    assert "BL-DEV-001" in md and "WK-DEV-001" in md


def test_parse_dsh_json_stream_preserves_earlier_usage_and_rejects_empty_dict():
    from rf_agent.eval_harness import _parse_dsh_json_stream_meta, parse_llm_diagnostic_response

    stream = "\n".join(
        [
            json.dumps({"type": "status", "phase": "step_end", "usage": {"input_tokens": 120, "output_tokens": 35}}),
            json.dumps({"type": "final", "text": "{}", "usage": {}}),
        ]
    )
    final_text, usage, has_terminal = _parse_dsh_json_stream_meta(stream)
    assert has_terminal is True
    assert final_text == "{}"
    assert usage == {"input_tokens": 120, "output_tokens": 35}

    parsed = parse_llm_diagnostic_response("{}")
    assert parsed["parse_ok"] is False
    assert parsed["predicted_status"] == "parse_error"

    ws_stream = "\n".join(
        [
            json.dumps({"type": "text", "text": '{"predicted_status":"diagnosed_unique"}'}),
            json.dumps({"type": "final", "text": "   ", "usage": {}}),
        ]
    )
    t_ws, _u_ws, term_ws = _parse_dsh_json_stream_meta(ws_stream)
    assert term_ws is False and "diagnosed_unique" in t_ws


def test_run_dsh_streaming_captures_trailing_usage_real_subprocess(tmp_path: Path):
    import os
    import sys
    import time
    from rf_agent.eval_harness import _parse_dsh_json_stream_meta, _run_dsh_streaming

    script_a = (
        "import json, time; "
        "print(json.dumps({'type':'final','text':'{\"predicted_status\":\"diagnosed_unique\"}'}), flush=True); "
        "time.sleep(0.05); "
        "print(json.dumps({'type':'status','usage':{'input_tokens':500,'output_tokens':200}}), flush=True)"
    )
    rc_a, out_a, _err_a = _run_dsh_streaming(
        [sys.executable, "-u", "-c", script_a],
        cwd=str(tmp_path),
        env=os.environ.copy(),
        timeout_s=15,
        drain_grace_s=0.4,
    )
    text_a, usage_a, term_a = _parse_dsh_json_stream_meta(out_a)
    assert rc_a == 0 and term_a is True and "diagnosed_unique" in text_a
    assert usage_a == {"input_tokens": 500, "output_tokens": 200}

    script_b = script_a + "; time.sleep(30)"
    t0 = time.monotonic()
    rc_b, out_b, _err_b = _run_dsh_streaming(
        [sys.executable, "-u", "-c", script_b],
        cwd=str(tmp_path),
        env=os.environ.copy(),
        timeout_s=10,
        drain_grace_s=0.3,
    )
    elapsed = time.monotonic() - t0
    text_b, usage_b, term_b = _parse_dsh_json_stream_meta(out_b)
    assert rc_b == 0 and term_b is True and "diagnosed_unique" in text_b
    assert usage_b == {"input_tokens": 500, "output_tokens": 200}
    assert elapsed < 8.0


def test_eval_harness_p2_audit_regressions():
    from rf_agent.eval_harness import _parse_dsh_json_stream_meta, parse_llm_diagnostic_response

    # P2-4: Partial usage dict in final merges instead of wiping earlier input/output tokens
    stream = "\n".join(
        [
            json.dumps({"type": "status", "usage": {"input_tokens": 120, "output_tokens": 35}}),
            json.dumps({"type": "final", "text": json.dumps({"predicted_status": "diagnosed_unique"}), "usage": {"total_tokens": 155}}),
        ]
    )
    _txt, usage, term = _parse_dsh_json_stream_meta(stream)
    assert term is True
    assert usage == {"input_tokens": 120, "output_tokens": 35, "total_tokens": 155}

    # P2-7: Reject unknown predicted_status and non-finite NaN JSON values
    bad_status = parse_llm_diagnostic_response('{"predicted_status": "banana"}')
    assert bad_status["parse_ok"] is False and bad_status["predicted_status"] == "parse_error"

    bad_nan = parse_llm_diagnostic_response('{"predicted_status": "diagnosed_unique", "score": NaN}')
    assert bad_nan["parse_ok"] is False and bad_nan["predicted_status"] == "parse_error"


def test_live_llm_runner_accumulates_usage_across_retries_and_turns(tmp_path: Path):
    from rf_agent.eval_harness import LiveLLMRunner

    ds_dir = tmp_path / "l1_dev_v1"
    build_l1_dev_dataset(ds_dir)
    bundle = json.loads((ds_dir / "agent_tasks/BL-DEV-001.json").read_text(encoding="utf-8-sig"))
    replay = json.loads((ds_dir / "replay_store/BL-DEV-001_replay.json").read_text(encoding="utf-8-sig"))
    rendered = render_condition_prompt(bundle, "D_full_m1_m2")
    valid_eid = bundle["permitted_interventions"][0]["intervention_id"]

    class _MultiTurnClient:
        def __init__(self):
            self.n = 0

        def complete(self, model_spec, system_prompt, user_prompt):
            self.n += 1
            if self.n == 1:
                return {"raw_response": "{truncated", "usage": {"input_tokens": 100, "output_tokens": 10}, "timestamp_utc": "2026-12-03T12:00:00Z"}
            if self.n == 2:
                return {
                    "raw_response": json.dumps({"predicted_status": "investigating", "proposed_intervention_id": valid_eid, "atomic_claims": []}),
                    "usage": {"input_tokens": 120, "output_tokens": 30},
                    "timestamp_utc": "2026-12-03T12:00:01Z",
                }
            return {
                "raw_response": json.dumps({"predicted_status": "diagnosed_unique", "proposed_intervention_id": None, "atomic_claims": []}),
                "usage": {"input_tokens": 200, "output_tokens": 40},
                "timestamp_utc": "2026-12-03T12:00:02Z",
            }

    runner = LiveLLMRunner(_MultiTurnClient(), ModelSpec(provider="dsh", api_model_id="auto/deepseek-v4.1-flash"))
    res = runner.run(bundle, replay, "D_full_m1_m2", "no_extra_knowledge", rendered)
    assert res["parse_ok"] is True and res["predicted_status"] == "diagnosed_unique"
    assert res["usage"] == {"input_tokens": 420, "output_tokens": 80}


def test_eval_harness_nl_citable_id_and_resume_fingerprint(tmp_path: Path):
    ds_dir = tmp_path / "l1_dev_v1"
    out_dir = tmp_path / "resume_out"
    build_l1_dev_dataset(ds_dir)
    for tf in sorted((ds_dir / "agent_tasks").glob("*.json")):
        if tf.name != "BL-DEV-001.json":
            tf.unlink()

    bundle = json.loads((ds_dir / "agent_tasks/BL-DEV-001.json").read_text(encoding="utf-8-sig"))
    c_nl = render_condition_prompt(bundle, "C_nl_evidence")
    assert "[EVID-BASE-NL]" in c_nl["user_prompt"]
    assert "EVID-BASE-NL" in c_nl["available_evidence_ids"]
    assert "EVID-BASE-VALIDITY" not in c_nl["user_prompt"]

    spec_a = ModelSpec(provider="offline_deterministic", api_model_id="model-a", seed=1)
    spec_b = ModelSpec(provider="offline_deterministic", api_model_id="model-b", seed=1)
    run_evaluation_suite(ds_dir, out_dir, model_spec=spec_a, conditions=("A_metric_only",), knowledge_arms=("no_extra_knowledge",), perturbations=("none",), runs_per_cell=1)
    run_evaluation_suite(ds_dir, out_dir, model_spec=spec_b, conditions=("A_metric_only",), knowledge_arms=("no_extra_knowledge",), perturbations=("none",), runs_per_cell=1, resume=True)
    rec_path = out_dir / "runs" / "BL-DEV-001__A_metric_only__no_extra_knowledge__none__r1.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["model_spec"]["api_model_id"] == "model-b"
