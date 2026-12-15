"""Pilot isolation and provenance regressions; no HFSS solve is submitted."""
import json

import pytest

from paper.naacl2027_srw.pilot_equal_split.isolated_arm import PilotArm
from paper.naacl2027_srw.pilot_equal_split.score import evaluate
from rf_agent import jobs, wilkinson
from rf_agent.evidence_reliability import sha256_file


def test_scope_isolation(tmp_path, monkeypatch):
    submit, get = jobs.submit_job, jobs.get_job
    monkeypatch.setattr(jobs, "submit_job", lambda *a, **kw: submit(*a, **kw, base=tmp_path, autostart=False))
    monkeypatch.setattr(jobs, "get_job", lambda *a, **kw: get(*a, **(kw | {"base": tmp_path})))
    arms = [PilotArm("fixture", name) for name in ("cad", "rf_agent")]
    for arm, other in (arms, arms[::-1]):
        job = arm.submit(wilkinson.dimensioned_ir(), "same_request")
        assert arm.feedback(job) == {"state": "queued"}
        for forbidden in (job, "historical_job"):
            with pytest.raises(ValueError, match="outside"):
                other.feedback(forbidden)
        with pytest.raises(ValueError):
            arm.submit({"archive_dir": "history"}, "reference")


def test_native_receipt_replay(tmp_path, monkeypatch):
    job_id = "j_f3e94b9e595f4b3899"
    run_id = job_id + "_seed"
    if not (wilkinson.ARCHIVE / run_id).exists():
        pytest.skip("historical HFSS archive unavailable")
    report = wilkinson.inspect_run(run_id)
    geometry = report["geometry_ir"]
    attempt = dict(candidate_run=run_id, status="hfss_verified", geometry_ir=geometry, artifacts=report["artifacts"])
    receipt = dict(run_id=run_id, initial_run=run_id, attempts=[attempt], model=report["model_path"],
                   touchstone=report["touchstone_path"])
    file = tmp_path / "result.json"
    file.write_text(json.dumps(receipt))
    job = dict(state="completed", kind="wilkinson", payload={"ir": geometry, "max_repairs": 0},
               result_path=str(file), result_sha256=sha256_file(file))
    monkeypatch.setattr(jobs, "get_job", lambda *a, **kw: job)
    assert evaluate(job_id, "fixture")["run_id"] == run_id
    attempt["artifacts"] = {}
    file.write_text(json.dumps(receipt))
    job["result_sha256"] = sha256_file(file)
    with pytest.raises(ValueError, match="disagree"):
        evaluate(job_id, "fixture")
