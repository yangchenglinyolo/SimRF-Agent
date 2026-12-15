"""Planar candidate preflight, queue binding and exchange archive. No HFSS solve."""
import copy
import json
import re

import pytest

from rf_agent import exchange_log, jobs, planar_candidate
from rf_agent.evidence_reliability import ROOT
from rf_agent.planar_candidate import PreflightError, check_candidate

RULES = json.loads((ROOT / "paper/naacl2027_srw/p02_rules.json").read_bytes())


def _ring():
    """Stub-tapped ring on the paper's 60.6 x 61.8 mm centerline, stubs folded inward."""
    def trace(name, role, width, points):
        return {"name": name, "role": role, "width_mm": width, "points": points}
    return {
        "board_mm": [-50.0, -45.0, 50.0, 45.0],
        "stackup": {"er": 3.38, "tand": 0.0027, "h_mm": 0.81, "copper_mm": 0.035},
        "traces": [
            trace("ring_top_Z1", "ring", 5.2, [[-32.0, 30.9], [32.0, 30.9]]),
            trace("ring_bottom_Z1", "ring", 5.2, [[-32.0, -30.9], [32.0, -30.9]]),
            trace("ring_left_Z3", "ring", 3.4, [[-30.3, -33.5], [-30.3, 33.5]]),
            trace("ring_right_Z3", "ring", 3.4, [[30.3, -33.5], [30.3, 33.5]]),
            trace("stub_top_Z2", "stub", 0.9, [[0.0, 30.9], [0.0, 22.0], [20.0, 22.0], [20.0, 16.0], [-10.1, 16.0]]),
            trace("stub_bottom_Z2", "stub", 0.9,
                  [[0.0, -30.9], [0.0, -22.0], [-20.0, -22.0], [-20.0, -16.0], [10.1, -16.0]]),
            trace("stub_right_Z4", "stub", 0.4,
                  [[30.3, 0.0], [24.0, 0.0], [24.0, -10.0], [6.0, -10.0], [6.0, 10.0], [18.1, 10.0]]),
            trace("stub_left_Z4", "stub", 0.4,
                  [[-30.3, 0.0], [-24.0, 0.0], [-24.0, 10.0], [-6.0, 10.0], [-6.0, -10.0], [-18.1, -10.0]]),
            trace("feed_P1", "feed", 1.9, [[-30.3, 30.9], [-50.0, 30.9]]),
            trace("feed_P2", "feed", 1.9, [[30.3, 30.9], [50.0, 30.9]]),
            trace("feed_P3", "feed", 1.9, [[30.3, -30.9], [50.0, -30.9]]),
            trace("feed_P4", "feed", 1.9, [[-30.3, -30.9], [-50.0, -30.9]]),
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": -50.0, "y": 30.9, "width": 1.9},
            {"name": "P2", "axis": "X", "x": 50.0, "y": 30.9, "width": 1.9},
            {"name": "P3", "axis": "X", "x": 50.0, "y": -30.9, "width": 1.9},
            {"name": "P4", "axis": "X", "x": -50.0, "y": -30.9, "width": 1.9},
        ],
    }


def _trace(candidate, name):
    return next(t for t in candidate["traces"] if t["name"] == name)


def _rule_of(candidate):
    with pytest.raises(PreflightError) as caught:
        check_candidate(candidate, RULES)
    return caught.value.rule


def test_reference_candidate_passes_with_measurements():
    out = check_candidate(_ring(), RULES)
    assert out["warnings"] == []
    assert out["report"]["centerline_lengths_mm"]["stub_top_Z2"] == 65.0
    assert out["report"]["centerline_lengths_mm"]["stub_left_Z4"] == 66.4
    assert out["report"]["min_edge_gap"]["value_mm"] >= 0.2
    assert out["report"]["mitered_corners"] == 3 + 3 + 4 + 4
    assert len(out["layout"]["polygons"]) == 12


def test_port_position_and_width_are_checked():
    c = _ring()
    p = c["ports"]
    p[1]["y"], p[2]["y"] = p[2]["y"], p[1]["y"]
    assert _rule_of(c) == "port_position"
    c = _ring()
    for port in c["ports"]:
        port["y"] = -port["y"]
    assert _rule_of(c) == "port_position"
    c = _ring()
    c["ports"][0]["width"] = 1.5
    assert _rule_of(c) == "port_width"
    c = _ring()
    c["ports"][1]["name"], c["ports"][2]["name"] = "P3", "P2"
    assert _rule_of(c) == "port_order"


def test_clearance_between_and_within_traces():
    c = _ring()
    _trace(c, "stub_top_Z2")["points"][-1] = [-28.5, 16.0]      # 0.1 mm from the left ring side
    assert _rule_of(c) == "clearance"
    c = _ring()
    _trace(c, "stub_left_Z4")["points"] = [[-30.3, 0.0], [-24.0, 0.0], [-24.0, 15.3], [-5.0, 15.3]]
    assert _rule_of(c) == "clearance"                             # 0.05 mm beside another stub
    c = _ring()
    _trace(c, "stub_left_Z4")["points"] = [[-30.3, 0.0], [-24.0, 0.0], [-24.0, 16.0], [-10.2, 16.0]]
    assert _rule_of(c) == "clearance"                             # 0.1 mm tip to tip
    c = _ring()
    _trace(c, "stub_right_Z4")["points"] = [[30.3, 0.0], [24.0, 0.0], [24.0, -10.0], [23.5, -10.0], [23.5, 0.4]]
    assert _rule_of(c) == "self_clearance"                        # folds back 0.1 mm from itself
    c = _ring()
    _trace(c, "stub_top_Z2")["points"][-1] = [-28.3, 16.0]      # 0.25 mm gap is allowed
    check_candidate(c, RULES)


def test_contacts_and_topology():
    c = _ring()
    _trace(c, "stub_top_Z2")["points"][-1] = [-30.3, 16.0]
    assert _rule_of(c) == "stub_tap"
    c = _ring()
    _trace(c, "stub_left_Z4")["points"] = [[-30.3, 0.0], [-5.0, 0.0], [-5.0, 20.0]]
    assert _rule_of(c) == "unintended_contact"
    c = _ring()
    _trace(c, "feed_P1")["points"] = [[-30.3, 10.0], [-50.0, 10.0]]
    c["ports"][0]["y"] = 10.0
    assert _rule_of(c) == "feed_contact"
    c = _ring()
    _trace(c, "stub_top_Z2")["points"][-1] = [-10.15, 16.0]
    assert _rule_of(c) == "grid"
    c = _ring()
    c["stackup"]["er"] = 3.66
    assert _rule_of(c) == "substrate"


def test_length_deviation_is_reported_or_enforced():
    c = _ring()
    _trace(c, "stub_top_Z2")["points"][-1] = [9.9, 16.0]        # 20 mm shorter than the paper's L2
    warning = check_candidate(c, RULES)["warnings"][0]
    assert warning["trace"] == "stub_top_Z2" and warning["delta_mm"] == -20.0 and "p.107" in warning["source"]
    strict = copy.deepcopy(RULES)
    strict["expected_lengths_mm"][0]["severity"] = "error"
    with pytest.raises(PreflightError, match="expected_length"):
        check_candidate(c, strict)


def test_miter_removes_outer_corner_copper():
    plain = dict(RULES, miter_leg_ratio=0.0)
    area = lambda rules: check_candidate(_ring(), rules)["report"]["copper_area_mm2"]
    # 6 corners of 0.9 mm traces and 8 of 0.4 mm traces, each losing leg^2 / 2 with leg = width.
    assert area(plain) - area(RULES) == pytest.approx(6 * 0.9**2 / 2 + 8 * 0.4**2 / 2, abs=1e-3)
    assert check_candidate(_ring(), plain)["report"]["mitered_corners"] == 0


def test_archived_pilot_candidates_still_pass():
    run = ROOT / "runs/rf_sessions/srw_v2_opus_p02_pilot01"
    files = [run / f"{arm}_folded.json" for arm in ("basic_cad", "rfagent")]
    if not all(f.is_file() for f in files):
        pytest.skip("pilot session unavailable")
    for file in files:
        raw = json.loads(file.read_bytes())["choices"][0]["message"]["content"].strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.I | re.S)
        out = check_candidate(json.loads(fenced[1] if fenced else raw), RULES)
        assert out["warnings"] == [] and out["report"]["min_edge_gap"]["value_mm"] >= 1.0


def test_queue_binds_scope_budget_and_preflight(tmp_path):
    payload = {"candidate": _ring(), "rules": RULES, "case_id": "p02_fixture"}
    submit = lambda arm, request, body=payload: jobs.submit_job(
        "planar_candidate", body, request_id=request, tool_budget=(f"trial:{arm}", 2, 1),
        base=tmp_path, autostart=False)
    job = submit("a", "r1")
    assert job["state"] == "queued" and submit("a", "r1")["id"] == job["id"]
    assert jobs.get_job(job["id"], base=tmp_path, tool_scope="trial:b") is None
    submit("a", "r2")
    with pytest.raises(jobs.BudgetExceeded):
        submit("a", "r3")
    bad = copy.deepcopy(payload)
    bad["candidate"]["ports"][0]["width"] = 1.5
    with pytest.raises(PreflightError):
        submit("b", "r1", bad)
    with pytest.raises(ValueError):
        submit("b", "r2", dict(payload, archive_dir="history"))


def test_receipt_requires_a_completed_job_in_scope(monkeypatch):
    for found in (None, {"state": "queued", "kind": "planar_candidate"}, {"state": "completed", "kind": "wilkinson"}):
        monkeypatch.setattr(jobs, "get_job", lambda *a, **kw: found)
        with pytest.raises(ValueError, match="completed planar_candidate"):
            planar_candidate.load_receipt("j_x", "trial:a")


def test_exchange_is_recorded_once_and_verifiable(tmp_path):
    path = tmp_path / "turn1.json"
    request = {"model": "m", "messages": [{"role": "user", "content": "设计"}]}
    exchange_log.record_exchange(path, request, {"choices": []}, attachments={"source.pdf": "ab" * 32})
    assert exchange_log.verify_exchange(path)["request"] == request
    with pytest.raises(FileExistsError):
        exchange_log.record_exchange(path, request, {"choices": []})
    tampered = json.loads(path.read_bytes())
    tampered["request"]["messages"][0]["content"] = "other"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        exchange_log.verify_exchange(path)
