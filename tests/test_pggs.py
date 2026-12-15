import math
import unittest
import tempfile
from pathlib import Path
from dataclasses import replace

from emdesignarena.geometry import Recipe, Stackup, compile_geometry
from emdesignarena.predesign import microstrip, width_for_impedance, wilkinson
from emdesignarena.component_library.cache import BuildCache


class PGGSTests(unittest.TestCase):
    def setUp(self):
        self.stack = Stackup("assumed", .8, 3.55, .035)
        self.recipe = Recipe("microstrip", self.stack, {"length_mm":12,"board_width_mm":8,"impedance_ohm":50}, 3.5e9)

    def test_physics_and_grid(self):
        result = width_for_impedance(50,.8,3.55)
        self.assertAlmostEqual(result["width_mm"]*10, round(result["width_mm"]*10))
        self.assertLess(abs(result["impedance_ohm"]-50), 2)
        self.assertGreater(width_for_impedance(50,.8,3.55)["width_mm"], width_for_impedance(70.71,.8,3.55)["width_mm"])
        self.assertAlmostEqual(wilkinson(3.5e9,.8,3.55)["isolation_resistance_ohm"],100)
        for value in [0,-1,math.nan,math.inf,True]:
            with self.assertRaises(ValueError):
                microstrip(value,.8,3.55)

    def test_stackup_drives_geometry_and_ports(self):
        a = compile_geometry(self.recipe)
        b = compile_geometry(replace(self.recipe,stackup=replace(self.stack,height_mm=1.6)))
        self.assertEqual(a["ports"][0]["integration_line"][1][2],.8)
        self.assertEqual(b["ports"][0]["integration_line"][1][2],1.6)
        self.assertNotEqual(a["identity"],b["identity"])
        self.assertEqual(a,compile_geometry(self.recipe))
        self.assertFalse(a["simulation_allowed"])

    def test_invalid_refused_before_geometry(self):
        for recipe in [replace(self.recipe,units="m"),replace(self.recipe,template="wilkinson"),replace(self.recipe,parameters={"length_mm":-1})]:
            report=compile_geometry(recipe)
            self.assertEqual(report["objects"],[])
            self.assertFalse(report["simulation_allowed"])

    def test_cache_identity_includes_solver_backend_and_connections(self):
        self.assertNotEqual(self.recipe.identity({"passes":2}),self.recipe.identity({"passes":3}))
        self.assertNotEqual(self.recipe.identity(),self.recipe.identity(backend="layout"))
        self.assertNotEqual(self.recipe.identity(),replace(self.recipe,connections={"input":"other"}).identity())

    def test_via_hollow_and_blocked(self):
        p=dict(board_length_mm=8,board_width_mm=8,hole_mm=.3,plating_mm=.025,pad_mm=.65,antipad_mm=1.1,annulus_mm=.1,clearance_mm=.2,return_pitch_mm=1.5)
        report=compile_geometry(Recipe("via_transition",self.stack,p,3.5e9))
        self.assertEqual([i["gate"] for i in report["issues"]],["G3"])
        self.assertTrue(any(op["blank"]=="SignalVia" and op["tool"]=="SignalViaDrill" for op in report["operations"]))
        bad=compile_geometry(Recipe("via_transition",self.stack,{**p,"antipad_mm":.85},3.5e9))
        self.assertIn("ANTIPAD_CLEARANCE",[i["failed_rule"] for i in bad["issues"]])

    def test_cache_rejects_changed_artifact_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact=Path(tmp)/"model.aedt"
            artifact.write_bytes(b"test artifact, not a native solver file")
            cache=BuildCache(Path(tmp)/"cache")
            key=self.recipe.identity()
            with self.assertRaises(ValueError):
                cache.store({"identity":key,"maturity":"PREVIEW"},[artifact])
            cache.store({"identity":key,"maturity":"BUILD_VERIFIED","native_validation":True,"solve_completed":False},[artifact])
            self.assertIsNotNone(cache.lookup(key))
            self.assertIsNone(cache.lookup(self.recipe.identity(backend="other")))
            artifact.write_bytes(b"changed")
            self.assertIsNone(cache.lookup(key))


if __name__ == "__main__":
    unittest.main()
