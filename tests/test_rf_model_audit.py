import unittest

from unittest.mock import patch

from rf_agent.model_audit import _com_query, _extract, _face_shape, _section


def rectangle(x0, y0, x1, y1):
    return [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]


def planar_face(loops, native_area):
    edges = []
    for points in loops:
        edges.extend(zip(points, points[1:] + points[:1]))
    return {"id": 23, "points": [p for loop in loops for p in loop], "edges": edges, "area": native_area}


class NativeFaceTests(unittest.TestCase):
    def test_inner_ring_larger_than_copper_area_is_preserved(self):
        face = planar_face([rectangle(0, 0, 20, 20), rectangle(1, 1, 19, 19)], 76)
        face["edges"].reverse()
        polygon = _face_shape(face, 2)
        self.assertEqual(polygon.area, 76)
        self.assertEqual(len(polygon.interiors), 1)

    def test_wrong_native_face_area_is_rejected(self):
        face = planar_face([rectangle(0, 0, 2, 3)], 7)
        with self.assertRaisesRegex(ValueError, "native planar face"):
            _face_shape(face, 2)

    def test_edge_only_contact_has_zero_face_overlap(self):
        a = {"faces": [planar_face([rectangle(0, 0, 2, 1)], 2)]}
        b = {"faces": [planar_face([rectangle(2, 0, 3, 1)], 1)]}
        self.assertEqual(_section(a, 2, 0).intersection(_section(b, 2, 0)).area, 0)


class ComQueryRetryTests(unittest.TestCase):
    def test_com_query_recovers_from_transient_none(self):
        class _Editor:
            def __init__(self):
                self.calls = 0

            def GetVertexIDsFromEdge(self, eid):
                self.calls += 1
                return None if self.calls == 1 else [10, 11]

        class _Model:
            def __init__(self):
                self.oeditor = _Editor()
                self.refreshed = 0

            def refresh(self):
                self.refreshed += 1

        model = _Model()
        with patch("rf_agent.model_audit.time.sleep"):
            verts = _com_query(model, "GetVertexIDsFromEdge", 7, attempts=3, delay_s=0.01)
        self.assertEqual(verts, [10, 11])
        self.assertEqual(model.refreshed, 1)

    def test_com_query_raises_runtime_error_when_persistent_none(self):
        class _Editor:
            def GetVertexPosition(self, vid):
                return None

        class _Model:
            oeditor = _Editor()

        with patch("rf_agent.model_audit.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "returned None"):
                _com_query(_Model(), "GetVertexPosition", 5, attempts=2, delay_s=0.01)

    def test_extract_outer_retry_handles_none_faces_attribute(self):
        class _Obj:
            def __init__(self, fail_first):
                self._fail = fail_first
                self.id = 1
                self.object_type = "Solid"
                self.material_name = "copper"
                self.solve_inside = False
                self.bounding_box = [0, 0, 0, 1, 1, 0.035]
                self.volume = 0.035

            @property
            def faces(self):
                return None if self._fail else []

        class _Modeler:
            def __init__(self):
                self.refreshed = 0
                self.object_names = ["SignalCopper"]
                self.model_units = "mm"

            def refresh_all_ids(self):
                self.refreshed += 1

            def __getitem__(self, k):
                return _Obj(self.refreshed == 0)

        class _Setup:
            name = "Setup1"
            props = {}

        class _Mat:
            def __init__(self):
                self.permittivity = type("V", (), {"value": 3.66})()
                self.dielectric_loss_tangent = type("V", (), {"value": 0.0037})()
                self.conductivity = type("V", (), {"value": 5.8e7})()

        class _App:
            modeler = _Modeler()
            boundaries = []
            materials = {"RO4350B": _Mat(), "copper": _Mat()}
            setups = [_Setup()]
            design_name = "D"
            solution_type = "Modal"
            excitation_names = []

            def get_evaluated_value(self, v, u):
                return 1.0

        with patch("rf_agent.model_audit.time.sleep"), patch("tools.hfss.hfss_common.native_sweeps", return_value={"Sweep1": {}}):
            out = _extract(_App(), "run_x", variables={"w": "1mm"})
        self.assertEqual(out["run_id"], "run_x")
        self.assertEqual(_App.modeler.refreshed, 1)
