"""Unit tests for P2 multilayer stripline/SIW builder, via fences, volume audit & wave-port modes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from shapely.geometry import box

from rf_agent.devices_v4.unified_planar_builder import (
    _validate_layout,
    audit_waveport_modes,
    expand_via_fences,
    make_unified_builder,
)
from rf_agent.visual_self_check import evaluate_3d_solid_integrity


def _stripline_layout(*, include_sig_via: bool = False):
    lay = {
        "board_mm": [0.0, 0.0, 20.0, 14.0],
        "stackup": {
            "dielectrics": [
                {"name": "Substrate", "material": "RO4350B", "er": 3.66, "tand": 0.0037, "h_mm": 0.508},
                {"name": "Substrate_1", "material": "RO4350B", "er": 3.66, "tand": 0.0037, "h_mm": 0.508},
            ],
            "copper_layers": [
                {"name": "Ground", "role": "ground", "interface": 0, "t_mm": 0.035, "windows_mm": []},
                {
                    "name": "SignalCopper",
                    "role": "signal",
                    "interface": 1,
                    "t_mm": 0.035,
                    "traces": [{"name": "strip", "width_mm": 0.5, "points": [[0.0, 7.0], [20.0, 7.0]]}],
                },
                {"name": "Ground_Top", "role": "ground", "interface": 2, "t_mm": 0.035, "windows_mm": []},
            ],
        },
        "via_fences": [
            {
                "name": "Fence_Bot",
                "points": [[1.0, 4.5], [19.0, 4.5]],
                "pitch_mm": 0.9,
                "drill_mm": 0.4,
                "solid": True,
                "clearance_mm": 1.0,
                "siw_max_freq_ghz": 12.0,
            },
            {
                "name": "Fence_Top",
                "points": [[1.0, 9.5], [19.0, 9.5]],
                "pitch_mm": 0.9,
                "drill_mm": 0.4,
                "solid": True,
                "clearance_mm": 1.0,
                "siw_max_freq_ghz": 12.0,
            },
        ],
        "ports": [
            {"name": "P1", "type": "wave", "axis": "X", "x": 0.0, "y": 7.0, "width": 0.5, "wave_width_mm": 4.2, "modes": 2},
            {"name": "P2", "type": "wave", "axis": "X", "x": 20.0, "y": 7.0, "width": 0.5, "wave_width_mm": 4.2, "modes": 2},
        ],
    }
    if include_sig_via:
        lay["stackup"]["copper_layers"].append({
            "name": "TopSig",
            "role": "signal",
            "interface": 2,
            "t_mm": 0.035,
            "traces": [{"name": "pad", "width_mm": 1.4, "points": [[9.0, 7.0], [11.0, 7.0]]}],
        })
        lay["stackup"]["copper_layers"][1]["traces"] = [
            {"name": "strip_l", "width_mm": 1.4, "points": [[0.0, 7.0], [11.0, 7.0]]},
            {"name": "strip_r", "width_mm": 0.5, "points": [[10.0, 7.0], [20.0, 7.0]]},
        ]
        lay["vias"] = [
            {"name": "SigVia1", "x": 10.0, "y": 7.0, "drill_mm": 0.3, "solid": True, "from_layer": "SignalCopper", "to_layer": "TopSig", "antipad_mm": 1.2}
        ]
    return lay


def test_via_fence_expansion_and_safety_guards():
    board = [0.0, 0.0, 20.0, 14.0]
    sig = {"SignalCopper": box(3.0, 6.75, 17.0, 7.25)}
    vias, audits = expand_via_fences(
        [{"name": "Perim", "perimeter_margin_mm": 1.0, "pitch_mm": 1.0, "drill_mm": 0.4, "clearance_mm": 0.5, "siw_max_freq_ghz": 10.0}],
        board,
        sig,
    )
    assert len(vias) > 40
    assert audits[0]["count"] == len(vias)
    assert audits[0]["pitch_to_lambda_g"] <= 0.10

    # Overlapping fence drills must fail
    with pytest.raises(ValueError, match="pitch_mm="):
        expand_via_fences([{"name": "BadPitch", "points": [[1.0, 2.0], [10.0, 2.0]], "pitch_mm": 0.42, "drill_mm": 0.4}], board, sig)

    # Signal trace clearance violation must fail
    with pytest.raises(ValueError, match="violates clearance"):
        expand_via_fences([{"name": "TooClose", "points": [[1.0, 7.3], [10.0, 7.3]], "pitch_mm": 1.0, "drill_mm": 0.4, "clearance_mm": 0.4}], board, sig)


def test_multilayer_validation_and_waveport_fence_collision():
    lay = _stripline_layout(include_sig_via=True)
    info = _validate_layout(lay)
    assert info["multilayer"] is True
    assert len(info["fence_audits"]) == 2
    assert len(info["wave_port_audit_pre"]) == 2
    assert info["wave_port_audit_pre"][0]["mode_env"] == "stripline"
    assert info["wave_port_audit_pre"][0]["est_te10_cutoff_ghz"] > 15.0

    # Wave port wide enough to intersect near-edge fence via must fail pre-solve
    bad = _stripline_layout()
    bad["via_fences"][0]["points"] = [[0.4, 4.5], [19.6, 4.5]]
    bad["ports"][0]["wave_width_mm"] = 6.0
    with pytest.raises(ValueError, match="intersects fence via"):
        make_unified_builder(bad)


def test_multilayer_per_layer_volume_conservation_pass_and_fail(monkeypatch):
    lay = _stripline_layout()
    builder = make_unified_builder(lay)
    h, t = 0.508, 0.035

    class _Obj:
        def __init__(self, name, vol=0.0, bb=None, z0=0.0, z1=0.0, area=0.0):
            self.name = name
            self.volume = vol
            self.bounding_box = bb or [0, 0, z0, 20, 14, z1]
            self.z0 = z0
            self.z1 = z1
            self.area = area
            self.material_name = "copper"
            self.solve_inside = False

    class _Modeler:
        def __init__(self, perturb_diel1: float = 0.0):
            self.objs = {}
            self.object_names = []
            self.perturb_diel1 = perturb_diel1

        def __getitem__(self, k):
            return self.objs[k]

        def _reg(self, o):
            self.objs[o.name] = o
            if o.name not in self.object_names:
                self.object_names.append(o.name)
            return o

        def create_box(self, origin, dims, name="", material=None):
            z0 = float(str(origin[2]).replace("mm", ""))
            dx = float(str(dims[0]).replace("mm", ""))
            dy = float(str(dims[1]).replace("mm", ""))
            dz = float(str(dims[2]).replace("mm", ""))
            return self._reg(_Obj(name, abs(dx * dy * dz), z0=z0, z1=z0 + dz, area=abs(dx * dy)))

        def create_polyline(self, pts, close_surface=True, cover_surface=True, name="", material=None):
            z0 = float(str(pts[0][2]).replace("mm", ""))
            return self._reg(_Obj(name, (20.0 * 0.5) * t, z0=z0, z1=z0 + t, area=20.0 * 0.5))

        def sweep_along_vector(self, name, vec):
            return True

        def create_cylinder(self, axis, origin, radius, height, name="", material=None):
            z0 = float(str(origin[2]).replace("mm", ""))
            r = float(str(radius).replace("mm", ""))
            hh = float(str(height).replace("mm", ""))
            return self._reg(_Obj(name, math.pi * r * r * hh, z0=z0, z1=z0 + hh, area=math.pi * r * r))

        def unite(self, names):
            total = sum(self.objs[n].volume for n in names)
            self.objs[names[0]].volume = total
            for n in names[1:]:
                self.objs.pop(n, None)
                if n in self.object_names:
                    self.object_names.remove(n)
            return True

        def rename(self, old, new):
            obj = self.objs.pop(old)
            obj.name = new
            self.objs[new] = obj
            self.object_names = [new if x == old else x for x in self.object_names]

        def subtract(self, targets, tools, keep_originals=False):
            tlist = [targets] if isinstance(targets, str) else list(targets)
            for tgt in tlist:
                tobj = self.objs[tgt]
                for tn in tools:
                    tool = self.objs[tn]
                    ov_z = max(0.0, min(tobj.z1, tool.z1) - max(tobj.z0, tool.z0))
                    if ov_z > 0.0 and tool.area > 0.0:
                        tobj.volume -= tool.area * ov_z
                if tgt == "Substrate_1" and any("Via" in tn for tn in tools):
                    tobj.volume += self.perturb_diel1
            return True

        def create_rectangle(self, plane, origin, dims, name=""):
            return self._reg(_Obj(name, 0.0))

    class _Boundary:
        def __init__(self, name):
            self.name = name

    class _App:
        def __init__(self, perturb_diel1: float = 0.0):
            self.modeler = _Modeler(perturb_diel1=perturb_diel1)

        def wave_port(self, *a, **kw):
            return _Boundary(kw["name"])

    import rf_agent.devices_v4.parametric_hfss_v4 as p4
    from tools.hfss import hfss_common as hf

    monkeypatch.setattr(p4, "ensure_material_v4", lambda *a, **kw: None)
    monkeypatch.setattr(hf, "create_airbox", lambda app, outer, *_a, **_kw: _Obj("AirBox", 1.0))

    sub = SimpleNamespace(name="RO4350B", h_mm=h, copper_mm=t)
    res = builder(_App(0.0), {}, {}, sub, {"airbox_margin_xy_mm": 15.0, "airbox_margin_z_mm": 15.0})
    per_layer = res["copper_volume_check"]["per_layer"]
    assert res["copper_volume_check"]["passed"] is True
    assert set(per_layer) == {"Substrate", "Substrate_1", "Ground", "Ground_Top", "SignalCopper", "ViaFenceCopper"}
    assert res["n_modal_terminals"] == 4

    with pytest.raises(RuntimeError, match="Substrate_1 volume mismatch"):
        builder(_App(perturb_diel1=2.5), {}, {}, sub, {"airbox_margin_xy_mm": 15.0, "airbox_margin_z_mm": 15.0})


def test_audit_waveport_modes_and_multilayer_integrity():
    good_payload = {
        "port_names": ["P1", "P2"],
        "n_modes": 2,
        "freqs_ghz": [2.0, 7.0, 12.0],
        "expressions": {
            "re(Zo(P1:1))": [49.2, 49.5, 49.8],
            "im(Zo(P1:1))": [-0.1, -0.2, -0.3],
            "re(Gamma(P1:1))": [0.1, 0.2, 0.3],
            "im(Gamma(P1:1))": [80.0, 280.0, 480.0],
            "re(Zo(P1:2))": [0.0, 0.0, 0.0],
            "im(Zo(P1:2))": [120.0, 140.0, 180.0],
            "re(Gamma(P1:2))": [720.0, 650.0, 520.0],
            "im(Gamma(P1:2))": [0.0, 0.0, 0.0],
            "re(Zo(P2:1))": [49.3, 49.6, 49.9],
            "im(Zo(P2:1))": [-0.1, -0.2, -0.3],
            "re(Gamma(P2:1))": [0.1, 0.2, 0.3],
            "im(Gamma(P2:1))": [80.0, 280.0, 480.0],
            "re(Zo(P2:2))": [0.0, 0.0, 0.0],
            "im(Zo(P2:2))": [120.0, 140.0, 180.0],
            "re(Gamma(P2:2))": [720.0, 650.0, 520.0],
            "im(Gamma(P2:2))": [0.0, 0.0, 0.0],
        },
    }
    ok = audit_waveport_modes(good_payload, band_ghz=(2.0, 12.0))
    assert ok["passed"] is True
    assert ok["ports"]["P1"]["mode_2"]["evanescent"] is True

    bad_payload = dict(good_payload, expressions=dict(good_payload["expressions"]))
    bad_payload["expressions"]["re(Gamma(P1:2))"] = [720.0, 0.2, 0.3]
    bad_payload["expressions"]["im(Gamma(P1:2))"] = [0.0, 50.0, 120.0]
    bad = audit_waveport_modes(bad_payload, band_ghz=(2.0, 12.0))
    assert bad["passed"] is False
    assert bad["ports"]["P1"]["mode_2"]["higher_order_propagating"] is True
    assert bad["ports"]["P1"]["mode_2"]["onset_ghz"] == 7.0

    # Multilayer visual integrity: SignalCopper between Ground & Ground_Top must pass
    solids_ok = {
        "Substrate": {"material": "RO4350B", "bounding_box": [0, 0, -0.508, 20, 14, 0]},
        "Substrate_1": {"material": "RO4350B", "bounding_box": [0, 0, 0, 20, 14, 0.508]},
        "Ground": {"material": "copper", "bounding_box": [0, 0, -0.543, 20, 14, -0.508]},
        "Ground_Top": {"material": "copper", "bounding_box": [0, 0, 0.508, 20, 14, 0.543]},
        "SignalCopper": {"material": "copper", "bounding_box": [0, 6.75, 0, 20, 7.25, 0.035]},
        "ViaFenceCopper": {"material": "copper", "bounding_box": [0.6, 4.3, -0.508, 19.4, 9.7, 0.508]},
    }
    sheets_ok = {
        "P1_sheet": {"bounding_box": [0, 4.9, -0.508, 0, 9.1, 0.508]},
        "P2_sheet": {"bounding_box": [20, 4.9, -0.508, 20, 9.1, 0.508]},
    }
    chk_ok = evaluate_3d_solid_integrity(solids_ok, sheets_ok)
    assert chk_ok["passed"] is True, chk_ok

    # Direct Z-overlap with Ground_Top must still be flagged as short
    solids_bad = dict(solids_ok)
    solids_bad["SignalCopper"] = {"material": "copper", "bounding_box": [0, 6.75, 0.49, 20, 7.25, 0.52]}
    chk_bad = evaluate_3d_solid_integrity(solids_bad, sheets_ok)
    assert chk_bad["passed"] is False
    assert "short_to_ground:SignalCopper" in chk_bad["short_circuit_defects"]
