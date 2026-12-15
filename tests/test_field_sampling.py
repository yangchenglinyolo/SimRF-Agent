import json
import math
from pathlib import Path

import pytest

from rf_agent import field_sampling as fs
from rf_agent.field_sampling import FieldSamplingError, export_samples, parse_fld

# Per-point complex field (x, y, z)
FIELD = [
    (complex(3, 4), complex(0, 0), complex(0, 1)),
    (complex(0, 0), complex(1, -1), complex(0, 0)),
]


class FakeReporter:
    def __init__(self):
        self.stack = []
        self.named = {}
        self.deleted = []

    def CalcStack(self, op):
        self.stack = []

    def EnterQty(self, q):
        self.stack.append(q)

    def CalcOp(self, op):
        self.stack.append(op)

    def AddNamedExpression(self, name, kind):
        self.named[name] = list(self.stack)

    def DeleteNamedExpr(self, name):
        self.deleted.append(name)


class FakePost:
    def __init__(self, app, fmt=None):
        self.ofieldsreporter = FakeReporter()
        self.app = app
        self.fmt = fmt
        self.calls = []

    def export_field_file(self, **kw):
        self.calls.append(kw)
        qty, scal, part = self.ofieldsreporter.named[kw["quantity"]]
        axis = "xyz".index(scal[-1].lower())
        pts = [l.split() for l in Path(kw["sample_points_file"]).read_text().splitlines()[1:]]
        lines = ["Grid Output Min: ...", "x y z value"]
        for p, f in zip(pts, self.app.field):
            v = f[axis].real if part == "Real" else f[axis].imag
            lines.append(" ".join(str(float(c) / 1000) for c in p) + f" {v}")
        if self.fmt:
            lines = self.fmt(lines)
        Path(kw["output_file"]).write_text("\n".join(lines) + "\n")
        return kw["output_file"]


class FakeApp:
    def __init__(self, project, fmt=None):
        self.project_file = str(project)
        self.existing_analysis_sweeps = ["Setup1 : LastAdaptive", "Setup1 : Sweep"]
        self.excitation_names = ["P1", "P2"]
        self.field = FIELD
        self.post = FakePost(self, fmt)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_FIELD_TMP", str(tmp_path / "t"))
    arc = tmp_path / "arc"
    arc.mkdir()
    (arc / "m.aedt").write_text("model")
    (arc / "m.s4p").write_text("ts")
    return arc


def kwargs(**over):
    kw = dict(
        quantity="Jsurf", solution="Setup1 : LastAdaptive", frequency_ghz=3.5,
        points_mm=[[1, 2, 0.035], [-1.5, 0, 0]], excitation="P1",
        termination="others 50 ohm", normalization="1 W incident", component="x",
        model="m.aedt", touchstone="m.s4p",
    )
    kw.update(over)
    return kw


def test_export_writes_schema(env):
    app = FakeApp(env / "m.aedt")
    out = export_samples(app, env, **kwargs())
    doc = json.loads(out.read_text())
    assert out.name == "field_samples.json"
    assert doc["model_sha256"] == fs._sha256(env / "m.aedt")
    assert doc["touchstone"] == "m.s4p" and doc["component"] == "x"
    s0, s1 = doc["samples"]
    assert s0["xyz_mm"] == [1.0, 2.0, 0.035]
    assert s0["magnitude"] == pytest.approx(math.sqrt(26))
    assert s0["phase_deg"] == pytest.approx(math.degrees(math.atan2(4, 3)))
    assert s1["magnitude"] == pytest.approx(math.sqrt(2))
    assert s1["phase_deg"] is None  # x component is zero
    assert len(app.post.calls) == 6
    assert app.post.calls[0]["intrinsics"] == {"Freq": "3.5GHz", "Phase": "0deg"}
    assert sorted(app.post.ofieldsreporter.deleted) == sorted(app.post.ofieldsreporter.named)
    with pytest.raises(FileExistsError):
        export_samples(app, env, **kwargs())


def test_phase_component_y(env):
    doc = json.loads(export_samples(FakeApp(env / "m.aedt"), env, **kwargs(component="y")).read_text())
    assert doc["samples"][1]["phase_deg"] == pytest.approx(-45.0)


@pytest.mark.parametrize("over", [
    {"quantity": "Etotal"}, {"component": "mag"}, {"solution": "Setup1"},
    {"solution": "Setup2 : LastAdaptive"}, {"excitation": "P9"}, {"frequency_ghz": 0},
    {"frequency_ghz": True}, {"frequency_ghz": float("nan")}, {"points_mm": []},
    {"points_mm": [[1, 2]]}, {"points_mm": [[1, 2, 3], [1, 2, 3]]}, {"points_mm": "1,2,3"},
    {"model": "../m.aedt"}, {"model": "m.s4p"}, {"touchstone": "m.aedt"},
    {"touchstone": "x.s4p"}, {"termination": ""}, {"normalization": " 1W"},
])
def test_rejects_invalid(env, over):
    with pytest.raises(FieldSamplingError):
        export_samples(FakeApp(env / "m.aedt"), env, **kwargs(**over))
    assert not (env / "field_samples.json").exists()


def test_rejects_other_project(env, tmp_path):
    (tmp_path / "o.aedt").write_text("x")
    with pytest.raises(FieldSamplingError):
        export_samples(FakeApp(tmp_path / "o.aedt"), env, **kwargs())


@pytest.mark.parametrize("fmt", [
    lambda ls: ls[:-1],                                   # missing row
    lambda ls: ls + ["0 0 0 1"],                          # extra row
    lambda ls: ls[:2] + [ls[2].replace(" ", ",")] + ls[3:],  # comma delimited
    lambda ls: ls[:3] + ["garbage"] + ls[3:],             # junk inside data
    lambda ls: ls[:2] + [ls[2] + " 7"] + ls[3:],          # 5 columns
    lambda ls: ls[:2] + ["9 9 9 1"] + ls[3:],             # point mismatch
])
def test_rejects_bad_export(env, fmt):
    with pytest.raises(FieldSamplingError):
        export_samples(FakeApp(env / "m.aedt", fmt), env, **kwargs())
    assert not (env / "field_samples.json").exists()


def test_parse_fld_si_to_mm(tmp_path):
    p = tmp_path / "a.fld"
    p.write_text("hdr\n0.001 0.002 0 5.5\n")
    assert parse_fld(p, [[1, 2, 0]]) == [5.5]
