"""Unit tests for unified_planar_builder (windows, plated/solid vias, LC, wave ports)."""
import math
from types import SimpleNamespace
import pytest

from rf_agent.devices_v4.unified_planar_builder import (
    export_waveport_modes,
    make_unified_builder,
)


def _sample_layout():
    return {
        "board_mm": [40.0, 30.0],
        "ground_windows_mm": [[10.0, 5.0, 14.0, 9.0]],
        "traces": [
            {"name": "arm1", "width_mm": 1.6, "points": [[0.0, 15.0], [18.0, 15.0]]},
            {"name": "arm2", "width_mm": 1.6, "points": [[20.0, 15.0], [40.0, 15.0]]},
        ],
        "ports": [
            {"name": "P1", "type": "lumped", "axis": "X", "x": 0.0, "y": 15.0, "width": 1.6},
            {"name": "P2", "type": "wave", "axis": "X", "x": 40.0, "y": 15.0, "width": 1.6, "modes": 2},
        ],
        "vias": [
            {"name": "V1", "x": 5.0, "y": 15.0, "drill_mm": 0.4, "plating_mm": 0.025},
        ],
        "lc": [
            {"name": "C1", "axis": "X", "x0": 17.9, "y0": 14.8, "x1": 20.1, "y1": 15.2, "rlc_type": "Serial", "capacitance": 1.5e-12},
        ],
    }


def test_unified_builder_validation_and_errors():
    lay = _sample_layout()
    assert callable(make_unified_builder(lay))

    # Via overlapping ground window must fail
    bad_win = _sample_layout()
    bad_win["traces"].append({"name": "pad", "width_mm": 2.0, "points": [[11.0, 7.0], [13.0, 7.0]]})
    bad_win["vias"] = [{"x": 12.0, "y": 7.0, "drill_mm": 0.4, "plating_mm": 0.025}]
    with pytest.raises(ValueError, match="overlaps ground window"):
        make_unified_builder(bad_win)

    # Non-ASCII port name must fail
    bad_port = _sample_layout()
    bad_port["ports"][0]["name"] = "端口1"
    with pytest.raises(ValueError, match="must be ASCII"):
        make_unified_builder(bad_port)

    # Missing via top landing coverage must fail
    bad_via = _sample_layout()
    bad_via["vias"] = [{"x": 5.0, "y": 25.0, "drill_mm": 0.4, "plating_mm": 0.025}]
    with pytest.raises(ValueError, match="landing coverage"):
        make_unified_builder(bad_via)


def test_unified_builder_volume_math_with_mock_aedt(tmp_path):
    lay = _sample_layout()
    builder = make_unified_builder(lay)
    h, t = 0.762, 0.035

    class _Obj:
        def __init__(self, name, vol=0.0, bb=None):
            self.name = name
            self.volume = vol
            self.bounding_box = bb or [0, 0, 0, 1, 1, 1]
            self.material_name = "copper"
            self.solve_inside = False

    class _Modeler:
        def __init__(self):
            self.objs = {}

        def __getitem__(self, k):
            return self.objs[k]

        def create_box(self, origin, dims, name="", material=None):
            dx = float(str(dims[0]).replace("mm", ""))
            dy = float(str(dims[1]).replace("mm", ""))
            dz = float(str(dims[2]).replace("mm", ""))
            self.objs[name] = _Obj(name, abs(dx * dy * dz))
            return self.objs[name]

        def create_polyline(self, pts, close_surface=True, cover_surface=True, name="", material=None):
            self.objs[name] = _Obj(name, 0.0)
            return self.objs[name]

        def sweep_along_vector(self, name, vec):
            # SignalCopper polygons: arm1 [0..18]x1.6 + arm2 [20..40]x1.6 = 38*1.6 = 60.8 mm2
            return True

        def unite(self, names):
            # Combined copper areas handled cleanly below
            if "SignalCopper" in names:
                self.objs["SignalCopper"].volume = (38.0 * 1.6) * t
            elif "Ground" in names:
                pass
            return True

        def create_cylinder(self, axis, origin, radius, height, name="", material=None):
            r = float(str(radius).replace("mm", ""))
            hh = float(str(height).replace("mm", ""))
            self.objs[name] = _Obj(name, math.pi * r * r * hh)
            return self.objs[name]

        def subtract(self, targets, tools, keep_originals=False):
            if targets == "Substrate":
                self.objs["Substrate"].volume -= sum(self.objs[x].volume for x in tools)
            elif "Ground" in targets and any("GroundWindowCut" in x for x in tools):
                self.objs["Ground"].volume -= 4.0 * 4.0 * t
            elif targets == ["Ground", "SignalCopper"]:
                # Bore r=0.175mm
                bore_area = math.pi * (0.175**2)
                self.objs["SignalCopper"].volume -= bore_area * t
                via_barrel = math.pi * (0.2**2 - 0.175**2) * h
                self.objs["Ground"].volume = self.objs["Ground"].volume - bore_area * t + via_barrel
            return True

        def create_rectangle(self, plane, origin, dims, name=""):
            self.objs[name] = _Obj(name, 0.0, [0, 0, -h - t, 1, 1, t])
            return self.objs[name]

    class _Boundary:
        def __init__(self, name):
            self.name = name
            self.props = {}

        def update(self):
            return True

    class _App:
        def __init__(self):
            self.modeler = _Modeler()
            self.post = None

        def assign_lumped_rlc_to_sheet(self, *a, **kw):
            return _Boundary(kw["name"])

        def lumped_port(self, *a, **kw):
            return _Boundary(kw["name"])

        def wave_port(self, *a, **kw):
            return _Boundary(kw["name"])

        def create_airbox(self, *a, **kw):
            return _Obj("AirBox", 1.0)

    # Patch hfss_common.create_airbox locally for unit test
    from tools.hfss import hfss_common as hf
    orig_airbox = hf.create_airbox
    hf.create_airbox = lambda app, outer, _: _Obj("AirBox", 1.0)
    try:
        app = _App()
        sub = SimpleNamespace(name="RO4350B", h_mm=h, copper_mm=t)
        res = builder(app, {}, {}, sub, {"airbox_margin_xy_mm": 30, "airbox_margin_z_mm": 30})
    finally:
        hf.create_airbox = orig_airbox

    assert res["copper_volume_check"]["passed"] is True
    assert res["wave_ports"] == ["P2"]
    assert res["vias"][0]["finished_diameter_mm"] == pytest.approx(0.35)

    # Test export_waveport_modes
    class _SolData:
        primary_sweep_values = [28.0, 29.0]

        def data_real(self, expr):
            return [50.1, 49.8] if "re(Zo" in expr else [0.0, 0.1]

    app.post = SimpleNamespace(get_solution_data=lambda **kw: _SolData())
    out_file = tmp_path / "modes.json"
    mode_res = export_waveport_modes(app, "Setup1 : Sweep1", ["P2"], n_modes=2, out_path=out_file)
    assert out_file.is_file()
    assert mode_res["expressions"]["re(Zo(P2:1))"] == [50.1, 49.8]


def test_unified_builder_preserves_loop_holes_and_via_pads():
    from rf_agent.devices_v4.unified_planar_builder import _validate_layout
    # Closed square loop trace (has interior hole) + via with pad_mm
    loop_layout = {
        "board_mm": [30.0, 30.0],
        "traces": [
            {"name": "loop", "width_mm": 1.6, "points": [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0]]},
            {"name": "feed1", "width_mm": 1.6, "points": [[0.0, 10.0], [10.0, 10.0]]},
            {"name": "feed2", "width_mm": 1.6, "points": [[20.0, 20.0], [30.0, 20.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.6},
            {"name": "P2", "axis": "X", "x": 30.0, "y": 20.0, "width": 1.6},
        ],
        "vias": [
            {"name": "Vpad", "x": 5.0, "y": 10.0, "drill_mm": 0.5, "pad_mm": 1.2, "plating_mm": 0.025},
        ],
    }
    info = _validate_layout(loop_layout)
    # Full square 11.6x11.6=134.56 minus hole 8.4x8.4=70.56 -> loop=64.0; feeds ~ 2*9.2*1.6 = 29.44 -> total < 100
    assert info["top_area"] < 100.0
    assert callable(make_unified_builder(loop_layout))


def test_unified_builder_uses_substrate_spec_height_and_copper():
    from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec

    lay = {
        "board_mm": [20.0, 20.0],
        "traces": [{"name": "line", "width_mm": 1.2, "points": [[0.0, 10.0], [20.0, 10.0]]}],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 10.0, "width": 1.2},
            {"name": "P2", "axis": "X", "x": 20.0, "y": 10.0, "width": 1.2},
        ],
    }
    builder = make_unified_builder(lay)
    sub = SubstrateSpec("RO3003", 3.0, 0.001, 0.508, 0.018)
    created_boxes = {}

    class _Obj:
        def __init__(self, name, vol=0.0):
            self.name = name
            self.volume = vol
            self.bounding_box = [0, 0, -0.526, 1, 1, 0.018]
            self.material_name = "copper"
            self.solve_inside = False

    class _Modeler:
        def __init__(self):
            self.objs = {}

        def __getitem__(self, k):
            return self.objs[k]

        def create_box(self, origin, dims, name="", material=None):
            dx = float(str(dims[0]).replace("mm", ""))
            dy = float(str(dims[1]).replace("mm", ""))
            dz = float(str(dims[2]).replace("mm", ""))
            created_boxes[name] = dz
            self.objs[name] = _Obj(name, abs(dx * dy * dz))
            return self.objs[name]

        def create_polyline(self, pts, close_surface=True, cover_surface=True, name="", material=None):
            self.objs[name] = _Obj(name, (20.0 * 1.2) * sub.copper_thickness_mm)
            return self.objs[name]

        def sweep_along_vector(self, name, vec):
            return True

        def create_rectangle(self, plane, origin, dims, name=""):
            self.objs[name] = _Obj(name, 0.0)
            return self.objs[name]

    class _Boundary:
        def __init__(self, name):
            self.name = name

    class _App:
        def __init__(self):
            self.modeler = _Modeler()

        def lumped_port(self, *a, **kw):
            return _Boundary(kw["name"])

    from tools.hfss import hfss_common as hf
    orig_airbox = hf.create_airbox
    hf.create_airbox = lambda app, outer, _: _Obj("AirBox", 1.0)
    try:
        res = builder(_App(), {}, {}, sub, {"airbox_margin_xy_mm": 20, "airbox_margin_z_mm": 20})
    finally:
        hf.create_airbox = orig_airbox

    assert created_boxes["Substrate"] == pytest.approx(0.508)
    assert created_boxes["Ground"] == pytest.approx(0.018)
    assert res["copper_volume_check"]["expected_substrate_mm3"] == pytest.approx(400.0 * 0.508)
    assert res["copper_volume_check"]["expected_signal_mm3"] == pytest.approx(24.0 * 0.018)


def test_auto_fill_orthogonal_corners_eliminates_step_notches():
    from shapely.geometry import Point, Polygon
    from rf_agent.devices_v4.unified_planar_builder import _extract_polygons

    layout = {
        "board_mm": [60.0, 50.0],
        "traces": [
            {"name": "b3_o2", "width_mm": 2.4, "points": [[30.0, 20.4], [47.2, 20.4]]},
            {"name": "b3_out", "width_mm": 1.6, "points": [[47.2, 20.4], [47.2, 40.0]]},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "x": 30.0, "y": 20.4, "width": 2.4},
            {"name": "P2", "axis": "Y", "x": 47.2, "y": 40.0, "width": 1.6},
        ],
    }
    corner_pt = Point(47.95, 19.25)
    polys_fixed = _extract_polygons({**layout, "auto_fill_corners": True})
    assert any(Polygon(p).covers(corner_pt) for p in polys_fixed)

    polys_raw = _extract_polygons({**layout, "auto_fill_corners": False})
    assert not any(Polygon(p).covers(corner_pt) for p in polys_raw)
