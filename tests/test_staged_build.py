"""Staged build ordering, gates and evidence binding. No HFSS solve."""
import json
import math

import numpy as np
import pytest

from rf_agent import jobs, stage_gates, staged_build
from rf_agent.staged_build import StageLocked

CONVERGED = """Setup : Setup1
Number of Passes
Completed : 9
Maximum   : 20
Criterion : Max Mag. Delta S
Target    : 0.02
Current   : 0.0092689
Target Consecutive Passes  : 2
Current Consecutive Passes : 2
Converged : Yes
"""
BAND = [3.4, 3.6]
FREQS = np.round(np.arange(2.5, 4.5001, 0.05), 4)


def _write(path, freqs, s):
    n = s.shape[1]
    lines = ["# GHz S RI R 50"] + [f"! Port[{i + 1}] = P{i + 1}" for i in range(n)]
    for f, m in zip(freqs, s):
        row = " ".join(f"{z.real:.12g} {z.imag:.12g}" for z in (m.T.reshape(-1) if n == 2 else m.reshape(-1)))
        lines.append(f"{f:.6g} {row}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _line_s(z0, eps_eff, length_mm, loss_np_per_mm=1e-4, freqs=FREQS):
    out = np.zeros((len(freqs), 2, 2), complex)
    for i, f in enumerate(freqs):
        gl = (loss_np_per_mm + 1j * 2 * math.pi * f * math.sqrt(eps_eff) / stage_gates.C0_MM_GHZ) * length_mm
        a, b, c = np.cosh(gl), z0 * np.sinh(gl), np.sinh(gl) / z0
        den = a + b / 50 + c * 50 + a
        out[i] = [[(b / 50 - c * 50) / den, 2 / den], [2 / den, (b / 50 - c * 50) / den]]
    return out


def _divider_s(imbalance_db=0.0, freqs=FREQS):
    out = np.zeros((len(freqs), 3, 3), complex)
    k = 10 ** (imbalance_db / 20)
    a, b = -1j * k / math.sqrt(1 + k * k), -1j / math.sqrt(1 + k * k)
    for i in range(len(freqs)):
        out[i] = 0.98 * np.array([[0, a, b], [a, 0, 0], [b, 0, 0]])
    return out


def _evidence(folder, name, freqs, s):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.aedt").write_text("$begin 'AnsoftProject'\n", encoding="ascii")
    (folder / "convergence.prop").write_text(CONVERGED, encoding="ascii")
    ts = _write(folder / f"{name}.s{s.shape[1]}p", freqs, s)
    return dict(model=str(folder / f"{name}.aedt"), touchstone=str(ts),
                convergence_file=str(folder / "convergence.prop"))


def _spec():
    return {"title": "Wilkinson with SMA", "solve_budget": 6, "stages": [
        {"id": "line50", "kind": "line", "gate": staged_build.line_gate(BAND, 3.5, 30.0, 3.66)},
        {"id": "unit", "kind": "unit", "requires": ["line50"], "gate": staged_build.divider_gate(BAND)},
        {"id": "device", "kind": "device", "requires": ["unit"], "gate": staged_build.divider_gate(BAND)},
        {"id": "sma", "kind": "sma_launch", "requires": ["line50"],
         "gate": staged_build.through_gate(BAND, return_loss_db=20, insertion_loss_db=0.3)},
        {"id": "full", "kind": "device_with_sma", "requires": ["device", "sma"],
         "gate": staged_build.divider_gate(BAND)},
    ]}


def test_line_extraction_recovers_impedance_and_permittivity():
    line = stage_gates.extract_line(FREQS, _line_s(52.0, 2.9, 30.0), 50.0, 30.0, 3.66)
    good = line["well_conditioned"]
    assert np.allclose(line["z0_ohm"][good].real, 52.0, atol=1e-6)
    assert np.allclose(line["eps_eff"], 2.9, atol=1e-6)
    assert np.allclose(line["loss_db_per_mm"], 8.686e-4, rtol=1e-3)
    with pytest.raises(ValueError, match="phase branch"):
        stage_gates.extract_line(FREQS, _line_s(52.0, 2.9, 300.0), 50.0, 300.0, 3.66)


def test_gate_uses_exported_band_samples_only():
    ts = {"freqs_ghz": FREQS, "S": _divider_s(0.5), "z0_ohm": 50.0}
    result = stage_gates.evaluate_gate(ts, staged_build.divider_gate(BAND))
    rows = {r["metric"]: r for r in result["checks"]}
    assert result["samples"] == 5 and not result["passed"]
    assert math.isclose(rows["imbalance_db"]["value"], 0.5, abs_tol=1e-9) and not rows["imbalance_db"]["passed"]
    assert rows["phase_difference_deg"]["passed"] and rows["isolation_db"]["passed"]
    with pytest.raises(ValueError, match="not an exported sample"):
        stage_gates.evaluate_gate(ts, staged_build.divider_gate([3.41, 3.6]))
    with pytest.raises(ValueError, match="Unknown gate metric"):
        stage_gates.evaluate_gate(ts, {"band_ghz": BAND, "checks": [{"metric": "best_frequency", "max": 1}]})


def test_plan_must_start_from_a_verified_line(tmp_path):
    bad = {"solve_budget": 3, "stages": [{"id": "device", "kind": "device", "gate": staged_build.divider_gate(BAND)}]}
    with pytest.raises(ValueError, match="preceded by a verified unit"):
        staged_build.create_plan("skip", bad, base=tmp_path)
    no_sma = _spec()
    no_sma["stages"][4]["requires"] = ["device"]
    with pytest.raises(ValueError, match="sma_launch"):
        staged_build.create_plan("nosma", no_sma, base=tmp_path)
    stacked = {"solve_budget": 3, "stages": [
        {"id": "l", "kind": "line", "gate": staged_build.line_gate(BAND, 3.5, 30.0, 3.66)},
        {"id": "u", "kind": "unit", "requires": ["l"], "gate": staged_build.divider_gate(BAND)},
        {"id": "s", "kind": "stacked_device", "requires": ["u"], "gate": staged_build.divider_gate(BAND)}]}
    with pytest.raises(ValueError, match="verified transition"):
        staged_build.create_plan("stack", stacked, base=tmp_path)


def test_stages_open_in_order_and_resolve_marks_downstream_stale(tmp_path):
    root = tmp_path / "repo"
    base = root / "plans"
    state = staged_build.create_plan("wk", _spec(), base=base)
    assert [s["open"] for s in state["stages"]] == [True, False, False, False, False]
    assert "line50" in state["next_action"]
    unit = _evidence(root / "unit", "unit", FREQS, _divider_s())
    with pytest.raises(StageLocked, match="line50 is pending"):
        staged_build.register_external("wk", "unit", **unit, base=base, root=root)

    # A 45 ohm line fails the impedance gate, so the unit stays closed.
    low = staged_build.register_external("wk", "line50", base=base, root=root,
                                         **_evidence(root / "line_a", "line", FREQS, _line_s(45.0, 2.9, 30.0)))
    assert low["state"] == "failed" and low["opens"] == []
    assert "line_z0_ohm" in staged_build.status("wk", base=base)["stages"][0]["failed_checks"]
    with pytest.raises(StageLocked):
        staged_build.register_external("wk", "unit", **unit, base=base, root=root)

    ok = staged_build.register_external("wk", "line50", base=base, root=root,
                                        **_evidence(root / "line_b", "line", FREQS, _line_s(50.5, 2.9, 30.0)))
    assert ok["state"] == "passed" and set(ok["opens"]) == {"unit", "sma"}
    hand = staged_build.handoff("wk", "line50", base=base)
    assert math.isclose(hand["derived"]["z0_ohm_median"], 50.5, abs_tol=1e-6)
    assert math.isclose(hand["derived"]["guided_wavelength_mm"], stage_gates.C0_MM_GHZ / 3.5 / math.sqrt(2.9), rel_tol=1e-6)

    assert staged_build.register_external("wk", "unit", **unit, base=base, root=root)["state"] == "passed"
    with pytest.raises(StageLocked, match="sma is pending"):
        staged_build.register_external("wk", "full", **unit, base=base, root=root)

    # Re-verifying the line invalidates what was built on it.
    staged_build.register_external("wk", "line50", base=base, root=root,
                                   **_evidence(root / "line_c", "line", FREQS, _line_s(49.8, 2.9, 30.0)))
    states = {s["id"]: s["state"] for s in staged_build.status("wk", base=base)["stages"]}
    assert states == {"line50": "passed", "unit": "stale", "device": "pending", "sma": "pending", "full": "pending"}
    with pytest.raises(StageLocked, match="unit is stale"):
        staged_build.register_external("wk", "device", **unit, base=base, root=root)
    journal = (base / "wk" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(journal) == 5 and json.loads(journal[-1])["stale"] == ["unit"]


def test_unusable_evidence_fails_the_stage(tmp_path):
    root = tmp_path / "repo"
    base = root / "plans"
    staged_build.create_plan("ev", _spec(), base=base)
    files = _evidence(root / "line", "line", FREQS, _line_s(50.0, 2.9, 30.0))
    (root / "line" / "convergence.prop").write_text(CONVERGED.replace("Converged : Yes", "Converged : No"))
    report = staged_build.register_external("ev", "line50", **files, base=base, root=root)
    assert report["state"] == "failed" and "convergence" in report["error"]
    outside = _evidence(tmp_path / "elsewhere", "line", FREQS, _line_s(50.0, 2.9, 30.0))
    with pytest.raises(ValueError, match="inside the repository"):
        staged_build.register_external("ev", "line50", **outside, base=base, root=root)
    with pytest.raises(ValueError, match="already exists"):
        staged_build.create_plan("ev", _spec(), base=base)


def test_queue_submission_respects_stage_order_scope_and_budget(tmp_path):
    base, jobs_base = tmp_path / "plans", tmp_path / "jobs"
    spec = _spec()
    spec["solve_budget"] = 1
    staged_build.create_plan("q", spec, base=base)
    from rf_agent import wilkinson
    payload = {"ir": wilkinson.dimensioned_ir(), "max_repairs": 0}
    submit = lambda stage, request: staged_build.submit_stage(
        "q", stage, "wilkinson", payload, request, base=base, jobs_base=jobs_base, autostart=False)
    with pytest.raises(StageLocked, match="line50 is pending"):
        submit("unit", "u1")
    with pytest.raises(ValueError, match="register_external"):
        staged_build.submit_stage("q", "line50", "m4_trial", {}, "x", base=base, jobs_base=jobs_base, autostart=False)
    first = submit("line50", "l1")
    assert submit("line50", "l1")["job_id"] == first["job_id"]
    with pytest.raises(StageLocked, match="in flight"):
        submit("line50", "l2")
    assert jobs.get_job(first["job_id"], base=jobs_base, tool_scope="staged:other") is None
    assert staged_build.settle_stage("q", "line50", base=base, jobs_base=jobs_base)["state"] == "submitted"
    assert staged_build.status("q", base=base)["solves_used"] == 1


def test_ledger_keeps_every_section_and_reports_all_p02_frequencies(tmp_path):
    from scripts import update_experiment_ledger as ledger_tool

    row = {"return_loss_db": 12.0, "isolation_db": 12.0, "imbalance_db": 1.9, "phase_s31_minus_s21_deg": -81.0}
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({
        "equal_split_trials": {"t": {"model": "m"}},
        "p02_paper_trials": {"p": {"arm": "basic_cad", "round": 1, "model_path": "a.aedt", "touchstone_path": "a.s4p",
                                   "frequencies_ghz": {f: row for f in ("0.9", "0.92", "2.0", "2.03")}}},
        "ingestion_history": [],
    }), encoding="utf-8")
    loaded = ledger_tool.load_ledger(path)
    assert "equal_split_trials" in loaded and "p02_paper_trials" in loaded
    ledger_tool.save_ledger(loaded, path)
    assert "p02_paper_trials" in ledger_tool.load_ledger(path)
    loaded["equal_split_trials"] = {}
    text = ledger_tool.render_experiment_report(loaded)
    assert all(f"| basic_cad | 1 | {f} |" in text for f in ("0.9", "0.92", "2.0", "2.03"))


def _launch(freqs, c_pf=0.08):
    """Shunt capacitance at a port: the same parasitic at both ends of every line."""
    out = np.zeros((len(freqs), 2, 2), complex)
    for i, f in enumerate(freqs):
        y = 1j * 2 * math.pi * f * 1e9 * c_pf * 1e-12 * 50
        out[i] = np.array([[-y, 2], [2, -y]]) / (2 + y)
    return out


def _chain(*blocks):
    t = stage_gates._cascade(blocks[0])
    for block in blocks[1:]:
        t = np.matmul(t, stage_gates._cascade(block))
    s = np.empty_like(t)
    s[:, 0, 0] = t[:, 0, 1] / t[:, 1, 1]
    s[:, 1, 0] = 1 / t[:, 1, 1]
    s[:, 0, 1] = t[:, 0, 0] - t[:, 0, 1] * t[:, 1, 0] / t[:, 1, 1]
    s[:, 1, 1] = -t[:, 1, 0] / t[:, 1, 1]
    return s


def test_two_length_extraction_removes_launch_parasitics(tmp_path):
    launch = _launch(FREQS)
    short = _chain(launch, _line_s(50.0, 2.87, 30.0), launch)
    long = _chain(launch, _line_s(50.0, 2.87, 50.0), launch)
    single = stage_gates.extract_line(FREQS, short, 50.0, 30.0, 3.66)
    # A 0.08 pF launch capacitance alone makes the single-line reading 44.6 ohm and eps_eff 3.0.
    band = (FREQS >= 3.4) & (FREQS <= 3.6)
    assert np.median(single["eps_eff"][band]) > 2.95 and np.median(single["z0_ohm"][band].real) < 46
    pair = stage_gates.multiline_eps_eff(FREQS, short, long, 20.0, 3.66)
    assert np.allclose(pair["eps_eff"], 2.87, atol=1e-6)
    assert np.allclose(pair["loss_db_per_mm"], 8.686e-4, rtol=1e-3)

    root, base = tmp_path / "repo", tmp_path / "repo" / "plans"
    gate_long = {"band_ghz": BAND, "center_ghz": 3.5, "checks": [
        {"metric": "multiline_eps_eff", "reference_stage": "short", "delta_length_mm": 20.0, "er_max": 3.66, "min": 1.0}]}
    staged_build.create_plan("ml", {"solve_budget": 2, "stages": [
        {"id": "short", "kind": "line", "gate": staged_build.line_gate(BAND, 3.5, 30.0, 3.66, z0_tolerance_pct=15,
                                                                      return_loss_db=10)},
        {"id": "long", "kind": "line", "requires": ["short"], "gate": gate_long}]}, base=base)
    staged_build.register_external("ml", "short", base=base, root=root, **_evidence(root / "s", "s", FREQS, short))
    report = staged_build.register_external("ml", "long", base=base, root=root, **_evidence(root / "l", "l", FREQS, long))
    assert report["state"] == "passed"
    derived = staged_build.handoff("ml", "long", base=base)["derived"]
    assert math.isclose(derived["eps_eff_multiline_median"], 2.87, abs_tol=1e-6)
    assert derived["guided_wavelength_basis"] == "two-length"
    assert staged_build.handoff("ml", "short", base=base)["derived"]["guided_wavelength_basis"].startswith("single line")
