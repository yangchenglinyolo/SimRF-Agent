"""Hierarchy contracts and invalidation: no API, solver or license required."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from io import StringIO
import unittest

from emdesignarena.contracts import SCHEMA, ContractError, SystemSpec, canonical_hash
from emdesignarena.system_graph import DependencyIndex, validate_system


def example_system():
    def port(name, plane, role):
        return {"port_id": name, "mode": "quasi_TEM", "polarity": "normal",
                "wave_definition": "power", "impedance_ohm": 50.0,
                "reference_plane": plane, "frequency_hz": [3e9, 4e9], "role": role}

    def module(name, kind, ports):
        return {"instance_id": name, "parent_id": "feed", "template_id": name,
                "template_revision": "r1", "design_revision": "r1",
                "context_revision": "neighborhood-r1", "kind": kind,
                "ports": ports, "geometry_regions": [name + "_copper"],
                "parameters": [{"name": "width", "value": 1.0, "unit": "mm"}]}

    return {
        "schema": SCHEMA, "system_id": "demo", "task_revision": "demo-not-benchmark-r1",
        "stackup_revision": "ro4350b-r1", "builder_revision": "synthetic-r1",
        "frequency_hz": [3.325e9, 3.675e9],
        "modules": [
            {"instance_id": "feed", "parent_id": "demo", "template_id": "container",
             "template_revision": "r1", "design_revision": "r1", "context_revision": "r1",
             "kind": "assembly", "ports": [], "geometry_regions": [], "parameters": []},
            module("divider", "component", [port("in", "input", "input"),
                port("out1", "join_A", "output"), port("out2", "output2", "output")]),
            module("via", "interface", [port("in", "join_A", "input"),
                port("out", "join_B", "output")]),
            module("line", "component", [port("in", "join_B", "input"),
                port("out", "output1", "output")]),
            module("unrelated", "component", [port("in", "aux", "input")]),
        ],
        "interfaces": [{"module_id": "via", "interface_kind": "vertical_via",
                        "geometry_owner": "via", "model_scope": "neighbor_aware"}],
        "connections": [{"connection_id": "divider_via", "port_a": "divider.out1", "port_b": "via.in"},
                        {"connection_id": "via_line", "port_a": "via.out", "port_b": "line.in"}],
        "coupling_regions": [{"region_id": "via_neighborhood", "members": ["via", "line"], "revision": "r1"}],
        "external_ports": ["divider.in", "divider.out2", "line.out"],
        "terminated_ports": ["unrelated.in"],
    }


class TestSystemContracts(unittest.TestCase):
    def setUp(self):
        self.raw = example_system()

    def report(self):
        return validate_system(SystemSpec.from_dict(self.raw))

    def codes(self):
        return {i.code for i in self.report().issues}

    def test_roundtrip_and_static_scope(self):
        spec = SystemSpec.from_dict(self.raw)
        self.assertEqual(spec.to_dict(), self.raw)
        self.assertEqual(self.report().status, "VALID")
        self.assertFalse(self.report().to_dict()["physics_verified"])
        self.assertEqual(SystemSpec.from_dict(json.loads(json.dumps(spec.to_dict()))), spec)
        with self.assertRaises(FrozenInstanceError):
            spec.task_revision = "edited"
        self.raw["modules"][1]["parameters"][0]["value"] = 2.0
        self.assertEqual(spec.modules[1].parameters[0].value, 1.0)

    def test_missing_and_unknown_fields(self):
        for name in ["schema", "stackup_revision", "external_ports"]:
            raw = deepcopy(self.raw)
            del raw[name]
            with self.subTest(name=name), self.assertRaises(ContractError):
                SystemSpec.from_dict(raw)
        self.raw["modules"][1]["accidental_default"] = True
        with self.assertRaises(ContractError):
            SystemSpec.from_dict(self.raw)

    def test_nonfinite_boolean_and_unsupported_units(self):
        for value in [math.nan, math.inf, True, "50"]:
            raw = deepcopy(self.raw)
            raw["modules"][1]["ports"][0]["impedance_ohm"] = value
            with self.subTest(value=value), self.assertRaises(ContractError):
                SystemSpec.from_dict(raw)
        self.raw["modules"][1]["parameters"][0]["unit"] = "mils"
        with self.assertRaises(ContractError):
            SystemSpec.from_dict(self.raw)

    def test_unknown_reference_plane_and_wave_definition(self):
        for field, value in [("reference_plane", "UNKNOWN"), ("wave_definition", "voltage")]:
            raw = deepcopy(self.raw)
            raw["modules"][1]["ports"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ContractError):
                SystemSpec.from_dict(raw)

    def test_duplicate_instances_ports_parameters(self):
        self.raw["modules"].append(deepcopy(self.raw["modules"][1]))
        self.assertIn("DUPLICATE_ID", self.codes())
        self.raw = example_system()
        self.raw["modules"][1]["ports"].append(deepcopy(self.raw["modules"][1]["ports"][0]))
        self.assertIn("DUPLICATE_ID", self.codes())
        self.raw = example_system()
        self.raw["modules"][1]["parameters"] *= 2
        self.assertIn("DUPLICATE_ID", self.codes())

    def test_hierarchy_cycle_and_missing_parent(self):
        self.raw["modules"][0]["parent_id"] = "feed"
        self.assertIn("HIERARCHY_CYCLE", self.codes())
        self.raw["modules"][0]["parent_id"] = "absent"
        self.assertIn("INVALID_PARENT", self.codes())

    def test_noncontainer_parent(self):
        self.raw["modules"][2]["parent_id"] = "divider"
        self.assertIn("INVALID_PARENT", self.codes())

    def test_physical_region_double_count_and_interface_owner(self):
        self.raw["modules"][1]["geometry_regions"] = ["via_copper"]
        self.assertIn("GEOMETRY_OVERLAP", self.codes())
        self.raw["interfaces"][0]["geometry_owner"] = "divider"
        self.assertIn("INTERFACE_OWNER", self.codes())

    def test_interface_metadata_required(self):
        self.raw["interfaces"] = []
        self.assertIn("MISSING_INTERFACE", self.codes())

    def test_unsupported_direct_port_transformations(self):
        for field, value in [("reference_plane", "unshifted_plane"), ("impedance_ohm", 75.0),
                             ("polarity", "reversed"), ("mode", "TE10")]:
            self.raw = example_system()
            self.raw["modules"][2]["ports"][0][field] = value
            with self.subTest(field=field):
                self.assertIn("PORT_MISMATCH", self.codes())

    def test_passive_port_roles_are_not_directionality_rule(self):
        self.raw["modules"][2]["ports"][0]["role"] = "output"
        self.assertEqual(self.report().status, "VALID")

    def test_frequency_band_must_cover_system_not_just_overlap(self):
        self.raw["modules"][2]["ports"][0]["frequency_hz"] = [3.4e9, 4e9]
        self.assertIn("BAND_COVERAGE", self.codes())

    def test_unknown_dangling_reused_and_self_connected_ports(self):
        self.raw["connections"][0]["port_b"] = "via.absent"
        self.assertTrue({"UNKNOWN_PORT", "DANGLING_PORT"} <= self.codes())
        self.raw = example_system()
        self.raw["external_ports"].append("via.in")
        self.assertIn("PORT_REUSED", self.codes())
        self.raw = example_system()
        self.raw["connections"][0]["port_b"] = "divider.out1"
        self.assertIn("SELF_CONNECTION", self.codes())

    def test_duplicate_exposed_and_terminated_ports(self):
        self.raw["terminated_ports"].append("divider.in")
        self.assertIn("PORT_REUSED", self.codes())

    def test_unknown_coupling_member_and_invalid_graph_not_indexed(self):
        self.raw["coupling_regions"][0]["members"] = ["via", "missing"]
        self.assertIn("INVALID_COUPLING_MEMBER", self.codes())
        with self.assertRaises(ContractError):
            DependencyIndex(SystemSpec.from_dict(self.raw))

    def test_canonical_hash(self):
        self.assertEqual(canonical_hash({"a": 1, "b": 2}), canonical_hash({"b": 2, "a": 1}))
        self.assertNotEqual(canonical_hash([1, 2]), canonical_hash([2, 1]))
        for value in [float("nan"), {1: "ambiguous"}, object()]:
            with self.assertRaises(ContractError):
                canonical_hash(value)


class TestDependencyPropagation(unittest.TestCase):
    def setUp(self):
        self.raw = example_system()
        self.old = DependencyIndex(SystemSpec.from_dict(self.raw))

    def index(self):
        return DependencyIndex(SystemSpec.from_dict(self.raw))

    def key(self, index, node):
        return index.cache_key(node, solver_config_hash="settings-r1", evidence_scope="local_em")

    def test_unchanged_snapshot(self):
        self.assertEqual(self.old.invalidated_by(self.index()), frozenset())

    def test_interface_change_invalidates_joint_neighbors_and_ancestors(self):
        self.raw["modules"][2]["parameters"][0]["value"] = 1.2
        new = self.index()
        dirty = self.old.invalidated_by(new)
        self.assertTrue({"module:via", "module:line", "module:feed", "connection:divider_via",
                         "connection:via_line", "coupling:via_neighborhood", "system:demo"} <= dirty)
        self.assertNotIn("module:unrelated", dirty)
        self.assertNotIn("module:divider", dirty)
        for node in ["module:via", "module:line", "module:feed", "system:demo"]:
            self.assertNotEqual(self.key(self.old, node), self.key(new, node))
        self.assertEqual(self.key(self.old, "module:unrelated"), self.key(new, "module:unrelated"))

    def test_template_instances_contexts_and_scope_affect_identity(self):
        self.raw["modules"][2]["context_revision"] = "new-neighbor"
        self.assertIn("module:line", self.old.invalidated_by(self.index()))
        self.raw = example_system()
        self.raw["interfaces"][0]["model_scope"] = "isolated"
        self.assertIn("module:via", self.old.invalidated_by(self.index()))
        with self.assertRaises(ContractError):
            self.old.affected(["module:typo"])

    def test_overlapping_coupling_cycles_terminate(self):
        self.raw["coupling_regions"].append({"region_id": "second", "members": ["line", "divider"], "revision": "r1"})
        index = self.index()
        self.assertIn("module:divider", index.affected(["module:via"]))
        self.assertNotIn("module:unrelated", index.affected(["module:via"]))

    def test_removed_coupling_invalidates_old_neighbors(self):
        self.raw["coupling_regions"] = []
        new = self.index()
        dirty = self.old.invalidated_by(new)
        self.assertTrue({"module:via", "module:line", "coupling:via_neighborhood"} <= dirty)
        self.assertNotEqual(self.key(self.old, "module:line"), self.key(new, "module:line"))

    def test_removed_module_and_rewired_connection(self):
        self.raw["modules"] = [m for m in self.raw["modules"] if m["instance_id"] != "via"]
        self.raw["interfaces"] = []
        self.raw["coupling_regions"] = []
        self.raw["modules"][2]["ports"][0]["reference_plane"] = "join_A"
        self.raw["connections"] = [{"connection_id": "bypass", "port_a": "divider.out1", "port_b": "line.in"}]
        dirty = self.old.invalidated_by(self.index())
        self.assertTrue({"module:via", "module:line", "connection:divider_via", "connection:bypass", "system:demo"} <= dirty)

    def test_global_versions_invalidate_all_nodes(self):
        for field in ["stackup_revision", "builder_revision", "task_revision"]:
            self.raw = example_system()
            self.raw[field] = "r2"
            new = self.index()
            with self.subTest(field=field):
                self.assertEqual(self.old.invalidated_by(new), frozenset(new.fingerprints))
                self.assertNotEqual(self.key(self.old, "module:unrelated"), self.key(new, "module:unrelated"))

    def test_solver_settings_and_evidence_scope_are_not_interchangeable(self):
        node = "module:via"
        key = self.key(self.old, node)
        self.assertNotEqual(key, self.old.cache_key(node, solver_config_hash="r2", evidence_scope="local_em"))
        self.assertNotEqual(key, self.old.cache_key(node, solver_config_hash="settings-r1", evidence_scope="full_assembly"))
        with self.assertRaises(ContractError):
            self.old.cache_key(node, solver_config_hash="", evidence_scope="local_em")

    def test_system_identity_and_readonly_index(self):
        self.raw["system_id"] = "other_system"
        self.raw["modules"][0]["parent_id"] = "other_system"
        self.assertNotEqual(self.key(self.old, "module:via"), self.key(self.index(), "module:via"))
        with self.assertRaises(TypeError):
            self.old.fingerprints["module:via"] = "forged"
        with self.assertRaises(TypeError):
            self.old.edges["module:via"] = set()


class TestHierarchyCLI(unittest.TestCase):
    def test_valid_invalid_and_comparison(self):
        from tools.validate_system import main
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "base.json"
            newer = Path(folder) / "new.json"
            output = Path(folder) / "report.json"
            raw = example_system()
            base.write_text(json.dumps(raw), encoding="utf-8")
            raw["modules"][2]["parameters"][0]["value"] = 1.2
            newer.write_text(json.dumps(raw), encoding="utf-8")
            with redirect_stdout(StringIO()):
                result = main([str(base), "--compare", str(newer), "--output", str(output)])
            self.assertEqual(result, 0)
            self.assertIn("module:line", json.loads(output.read_text(encoding="utf-8"))["invalidated_keys"])
            raw["connections"][0]["port_a"] = "missing.port"
            newer.write_text(json.dumps(raw), encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(base), "--compare", str(newer)]), 2)
            with redirect_stdout(StringIO()), self.assertRaises(FileExistsError):
                main([str(base), "--output", str(output)])
            self.assertEqual(json.loads(base.read_text(encoding="utf-8")), example_system())

    def test_duplicate_json_keys_and_missing_file(self):
        from tools.validate_system import main
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.json"
            path.write_text('{"schema": "first", "schema": "second"}', encoding="utf-8")
            capture = StringIO()
            with redirect_stdout(capture):
                self.assertEqual(main([str(path)]), 2)
            self.assertIn("duplicate JSON field", capture.getvalue())
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(path.with_name("absent.json"))]), 2)


if __name__ == "__main__":
    unittest.main()
