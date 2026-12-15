"""Regression tests for restored knowledge module, hfss_common PyAEDT 1.9.0 fixes, DSH and skill upgrades."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from rf_agent import knowledge
from rf_agent.evidence_reliability import ROOT
from tools.hfss import hfss_common as hf


def test_assert_ascii_short_path_validates_ascii_and_length() -> None:
    short_ok = hf.assert_ascii_short_path(Path("C:/hfss_work/rfa/run01"))
    assert str(short_ok).isascii()

    with pytest.raises(ValueError, match="ASCII"):
        hf.assert_ascii_short_path("D:/工作区/模型/run01")

    with pytest.raises(ValueError, match="exceeds"):
        hf.assert_ascii_short_path("C:/hfss_work/" + ("a" * 210), max_len=200)


class _FakeObj:
    def __init__(self, name: str, *, object_type: str = "Solid", material_name: str = "copper", is_model: bool = True):
        self.name = name
        self.object_type = object_type
        self.material_name = material_name
        self.is_model = is_model
        self.solve_inside = True


class _FakeModeler:
    def __init__(self, initial_objs: dict[str, _FakeObj]):
        self._objs = dict(initial_objs)
        self.subtract_calls: list[tuple[str, list[str], bool]] = []
        self.model_units = "meter"

    @property
    def object_names(self) -> list[str]:
        return list(self._objs.keys())

    def __getitem__(self, key: str) -> _FakeObj:
        return self._objs[key]

    def create_box(self, origin, sizes, name, material="vacuum"):
        obj = _FakeObj(name, object_type="Solid", material_name=material, is_model=True)
        self._objs[name] = obj
        return obj

    def subtract(self, target, sources, keep_originals=True):
        self.subtract_calls.append((target, list(sources), keep_originals))
        return True

    def get_faceid_from_position(self, pos, assignment=None, units="mm"):
        # Return 6 distinct positive face IDs for the 6 outer faces of AirBox.
        idx = len(self.subtract_calls) + hash(tuple(round(float(x), 3) for x in pos)) % 1000
        return abs(idx) + 10


class _FakeMesh:
    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []

    def assign_length_mesh(self, objects, **kwargs):
        self.calls.append((list(objects), kwargs))
        return True


class _FakeSetup:
    def __init__(self):
        self.multi_freq_calls: list[dict] = []
        self.updated = False

    def enable_adaptive_setup_multifrequency(self, frequencies, max_delta_s):
        self.multi_freq_calls.append({"frequencies": list(frequencies), "max_delta_s": max_delta_s})
        return True

    def update(self):
        self.updated = True


class _FakeApp:
    def __init__(self, objs: dict[str, _FakeObj] | None = None):
        self.modeler = _FakeModeler(objs or {})
        self.mesh = _FakeMesh()
        self.rad_calls: list[tuple[list[int], str]] = []
        self.setup = _FakeSetup()
        self.sweeps: list[dict] = []
        self.sources_history: list[dict] = []
        self.edit_sources_return = True

    def assign_radiation_boundary_to_faces(self, faces, name="Radiation"):
        self.rad_calls.append((list(faces), name))
        return True

    def create_setup(self, **kwargs):
        return self.setup

    def create_linear_count_sweep(self, **kwargs):
        self.sweeps.append(kwargs)
        return {"name": kwargs.get("name")}

    def edit_sources(self, sources):
        self.sources_history.append(dict(sources))
        return self.edit_sources_return


def test_create_airbox_subtracts_model_solids_and_pec_but_skips_non_model() -> None:
    app = _FakeApp(
        {
            "Substrate": _FakeObj("Substrate", material_name="RO4350B", is_model=True),
            "Sub_Upper": _FakeObj("Sub_Upper", material_name="PLA", is_model=True),
            "SignalCopper": _FakeObj("SignalCopper", material_name="copper", is_model=True),
            "PEC_Cap": _FakeObj("PEC_Cap", material_name="pec", is_model=True),
            "Mesh_SlotL": _FakeObj("Mesh_SlotL", material_name="vacuum", is_model=False),
            "P1_sheet": _FakeObj("P1_sheet", object_type="Sheet", material_name="vacuum", is_model=True),
        }
    )
    air = hf.create_airbox(app, (-10, -10, -10, 10, 10, 10), None)
    assert air.name == "AirBox"
    assert len(app.modeler.subtract_calls) == 1
    target, subtracted, keep = app.modeler.subtract_calls[0]
    assert target == "AirBox"
    assert keep is True
    assert set(subtracted) == {"Substrate", "Sub_Upper", "SignalCopper", "PEC_Cap"}
    assert "Mesh_SlotL" not in subtracted
    assert "P1_sheet" not in subtracted
    assert len(app.rad_calls) == 1 and app.rad_calls[0][1] == "Radiation"


def test_create_non_model_mesh_box_sets_is_model_false_and_guards_z_overlap() -> None:
    app = _FakeApp()
    with pytest.raises(ValueError, match="Z-span"):
        hf.create_non_model_mesh_box(
            app,
            "Mesh_Float",
            [0.0, 0.0, 1.24],
            [5.0, 0.5, 0.08],
            0.25,
            require_z_overlap=(0.0, 0.035),
        )

    box = hf.create_non_model_mesh_box(
        app,
        "Mesh_SlotL",
        [0.0, -0.25, -0.05],
        [5.0, 0.5, 0.135],
        0.25,
        require_z_overlap=(0.0, 0.035),
    )
    assert app.modeler[box.name].is_model is False
    assert len(app.mesh.calls) == 1
    objs, kw = app.mesh.calls[0]
    assert objs == ["Mesh_SlotL"]
    assert kw["inside_selection"] is True
    assert kw["maximum_length"] == 0.25
    assert kw["name"] == "Mesh_Mesh_SlotL"


def test_configure_setup_and_apply_farfield_sources() -> None:
    app = _FakeApp()
    setup, _ = hf.configure_setup(
        app,
        center_ghz=1.45,
        start_ghz=0.5,
        stop_ghz=2.5,
        points=201,
        max_delta_s=0.015,
        adaptive_freqs_ghz=[0.90, 2.00],
    )
    assert len(setup.multi_freq_calls) == 1
    assert setup.multi_freq_calls[0] == {"frequencies": ["0.9GHz", "2GHz"], "max_delta_s": 0.015}
    assert setup.updated is True

    srcs = {"P1:1": ("1W", "0deg"), "P2:1": ("1W", "90deg"), "P3:1": ("1W", "180deg"), "P4:1": ("1W", "270deg")}
    assert hf.apply_farfield_sources(app, srcs) is True
    assert app.sources_history[-1] == srcs

    app.edit_sources_return = False
    with pytest.raises(RuntimeError, match="edit_sources"):
        hf.apply_farfield_sources(app, srcs)


def test_launch_hfss_retries_transient_startup_and_raises_when_exhausted() -> None:
    attempts = {"count": 0}
    fake_app = _FakeApp()

    class _FakeHfssModule:
        @staticmethod
        def Hfss(**kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise AttributeError("'NoneType' object has no attribute 'GetName'")
            return fake_app

    with patch.dict("sys.modules", {"ansys.aedt.core": _FakeHfssModule}):
        with patch("tools.hfss.hfss_common.time.sleep"):
            app = hf.launch_hfss("RetryDesign", retries=3, retry_delay_s=0.01)
    assert app is fake_app
    assert app.modeler.model_units == "mm"
    assert attempts["count"] == 3

    class _AlwaysFail:
        @staticmethod
        def Hfss(**kwargs):
            raise RuntimeError("gRPC failed")

    with patch.dict("sys.modules", {"ansys.aedt.core": _AlwaysFail}):
        with patch("tools.hfss.hfss_common.time.sleep"):
            with pytest.raises(RuntimeError, match="after 2 attempts"):
                hf.launch_hfss("FailDesign", retries=2, retry_delay_s=0.01)


def test_restored_knowledge_module_queries_live_index_and_validates_inputs() -> None:
    res = knowledge.query_cards("branchline coupler", layer="L2", limit=2)
    assert res["status"] == "OK"
    assert res["current_device_performance_evidence"] is False
    assert res["match_status"] in ("MATCH", "NO_MATCH")

    with pytest.raises(ValueError, match="nonempty"):
        knowledge.query_cards("   ")
    with pytest.raises(ValueError, match="L1, L2, L3 or L4"):
        knowledge.query_cards("coupler", layer="L9")


def test_upgraded_skills_contain_pyaedt_190_guardrails() -> None:
    rf_skill = (ROOT / ".agents/skills/rf-hfss-design/SKILL.md").read_text(encoding="utf-8")
    playbook = (ROOT / ".agents/skills/rf-hfss-design/references/hfss-reproduction-playbook.md").read_text(
        encoding="utf-8"
    )
    ant_skill = (ROOT / "hub/skills/pyaedt-hfss-antenna/SKILL.md").read_text(encoding="utf-8")
    pitfalls = (ROOT / "hub/skills/pyaedt-hfss-antenna/references/common-pitfalls.md").read_text(encoding="utf-8")

    for text in (rf_skill, playbook, ant_skill, pitfalls):
        assert "is_model = False" in text
        assert "solve_inside" in text
        assert "edit_sources" in text or "apply_farfield_sources" in text
    assert "wilkinson_1to4" in rf_skill
    assert "require_z_overlap" in rf_skill
    assert "create_non_model_mesh_box" in playbook
    assert "CapDisk" in playbook
    assert 'hfss["patch_w"]' in ant_skill


def test_git_free_dsh_commit_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "phase1"))
    import dsh_local_session as dls
    from rf_agent.integrations.dsh import launch

    fake_dsh = tmp_path / "dsh"
    (fake_dsh / ".git" / "refs" / "heads").mkdir(parents=True)
    expected = "fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159"
    (fake_dsh / ".git" / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    (fake_dsh / ".git" / "refs" / "heads" / "master").write_text(expected + "\n", encoding="utf-8")

    with patch("dsh_local_session.shutil.which", return_value=None), patch(
        "rf_agent.integrations.dsh.launch.shutil.which", return_value=None
    ):
        assert launch._verify_dsh_commit(fake_dsh, expected) is True
        assert launch._verify_dsh_commit(fake_dsh, "0" * 40) is False
        dls._verify_dsh_commit(fake_dsh, expected)
        with pytest.raises(ValueError, match="Unexpected DSH revision"):
            dls._verify_dsh_commit(fake_dsh, "0" * 40)


def test_qwt_registered_as_native_job_and_dsh_live_run_verified() -> None:
    from rf_agent import capabilities, device_families, jobs, quarter_wave

    assert "quarter_wave_transformer" in jobs.NATIVE_DEVICE_JOBS
    jobs._validate("quarter_wave_transformer", {"ir": quarter_wave.baseline_ir(), "max_repairs": 0}, 60)
    run = capabilities.invoke(
        "rf_get_run",
        {"device": "quarter_wave_transformer", "run_id": "j_6b83de5012724c26bb_seed"},
    )
    assert run["passed"] is True
    assert Path(run["artifacts"]["model"]["path"]).is_file()
    assert Path(run["artifacts"]["touchstone"]["path"]).is_file()
    inspected = device_families.inspect_device("quarter_wave_transformer", "j_6b83de5012724c26bb_seed")
    assert len(inspected["metrics"]) == 2


def test_solve_and_export_retries_once_on_transient_file_transfer_failure(tmp_path: Path) -> None:
    class _Desk:
        def __init__(self, script):
            self._script = list(script)
            self._msgs = []

        def GetMessages(self, proj, des, sev):
            return list(self._msgs)

    class _FakeSolveApp:
        def __init__(self, setup_outcomes, sweep_outcomes, msg_steps):
            self.setup_outcomes = list(setup_outcomes)
            self.sweep_outcomes = list(sweep_outcomes)
            self.msg_steps = list(msg_steps)
            self.calls = []
            self.cleanups = 0
            self.saves = 0
            self.setups = [types.SimpleNamespace(name="Setup1", is_solved=True)]
            self.project_name = "p"
            self.design_name = "d"
            self.odesktop = _Desk([])

        def save_project(self, path):
            self.saves += 1
            Path(path).write_text("stub", encoding="utf-8")

        def cleanup_solution(self):
            self.cleanups += 1

        def analyze_setup(self, name, blocking=True, **kw):
            self.calls.append((name, kw))
            outcomes = self.setup_outcomes if name == "Setup1" else self.sweep_outcomes
            ok = outcomes.pop(0)
            if self.msg_steps:
                self.odesktop._msgs.extend(self.msg_steps.pop(0))
            return ok

        def export_touchstone(self, **kw):
            p = Path(kw["output_file"])
            p.write_text("! stub\n# GHz S MA R 50\n3.5 0.01 0\n", encoding="utf-8")
            return str(p)

    # 1. Transient file transfer failure on Setup1 cleans solution & recovers; Sweep1 also retries on transient error
    app1 = _FakeSolveApp(
        [False, True],
        [False, True],
        [
            ["[error] Failed to copy local file Setup1.evtrs_3. Error: File transfer failed!"],
            [],
            ["[error] Unable to copy sweep file"],
            [],
        ],
    )
    with patch("tools.hfss.hfss_common.time.sleep"), patch(
        "tools.hfss.hfss_common._export_support_files", return_value={}
    ):
        res1 = hf.solve_and_export(app1, tmp_path / "r1", "out.s1p", {"x": 1.0}, transient_retries=1)
    assert res1["solved"] is True and res1["setup_attempts"] == 2
    assert res1["sweep_solved"] is True and res1["sweep_attempts"] == 2
    assert app1.cleanups == 2

    # 2. Normal solver failure does not retry even if earlier logs had nothing transient
    app2 = _FakeSolveApp([False, True], [True], [["[error] Adaptive mesh refinement diverged"]])
    with patch("tools.hfss.hfss_common.time.sleep"):
        with pytest.raises(RuntimeError, match="analyze_setup"):
            hf.solve_and_export(app2, tmp_path / "r2", "out.s1p", {"x": 1.0}, transient_retries=1)
    assert len(app2.calls) == 1

