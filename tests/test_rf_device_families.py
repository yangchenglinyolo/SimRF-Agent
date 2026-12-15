import math
import unittest
from unittest.mock import patch

from rf_agent import capabilities, device_families, jobs


class FamilyRoutingTests(unittest.TestCase):
    def test_forwarded_request_keeps_the_topology_and_rejects_conflicts(self):
        text = "请给 3.5 GHz 三端口同相等分功分器算尺寸，两输出之间有隔离电阻。"
        self.assertEqual(device_families.sizing_request(text), {"device":"wilkinson","f0_ghz":3.5})
        self.assertEqual(device_families.sizing_request("3.5 GHz 180° 环形电桥")["device"], "rat_race")
        for msg in ("做一个电桥", "Wilkinson 四端口功分器", "Wilkinson 正交功分器"):
            with self.assertRaises(ValueError):
                device_families.sizing_request(msg)
        with self.assertRaises(ValueError):
            capabilities.invoke("rf_size_device", {"task":text, "device":"branchline"})

    def test_ring_and_transformer_have_distinct_port_contracts(self):
        ring = capabilities.invoke("rf_size_device", {"device": "rat_race", "f0_ghz": 2.45})
        self.assertEqual(ring["port_roles"]["P3"], "sum")
        self.assertEqual(ring["arcs_in_order_deg"], [60, 60, 60, 180])
        self.assertAlmostEqual(ring["continuous_centerline_radius_mm"] * 2 * math.pi,
                               6 * ring["ring"]["quarter_wave_mm"])
        transformer = capabilities.invoke("rf_size_device", {"device": "quarter_wave_transformer", "load_ohm": 100})
        self.assertAlmostEqual(transformer["section"]["target_impedance_ohm"], math.sqrt(5000))
        self.assertEqual(len(transformer["port_roles"]), 2)
        self.assertEqual(transformer["status"], "CANDIDATE")

    def test_sizing_text_preserves_decimal_and_rejects_unhandled_dimensions(self):
        tool = "rf_size_device"
        result = capabilities.invoke(tool, {"task": "Wilkinson，.5 GHz，板厚 .762 mm"})
        self.assertEqual(result["f0_ghz"], .5)
        self.assertEqual(result["stack"]["height_mm"], .762)
        for msg in (
            "Wilkinson，-3.5 GHz",
            "Wilkinson，−3.5 GHz",
            "Wilkinson，3.5 GHz，参考阻抗 -50 Ω",
            "Wilkinson，3.5 GHz，板厚 30 mil",
            "Wilkinson，3.5 GHz，板厚 0.762 mm，支路宽度 1.0 mm",
        ):
            with self.subTest(msg=msg):
                with self.assertRaises(capabilities.ToolError) as raised:
                    capabilities.invoke(tool, {"task": msg})
                self.assertEqual(raised.exception.error["code"], "DEVICE_SPEC_REQUIRED")

    def test_fixed_native_template_and_general_sizing_have_different_domains(self):
        divider = device_families.size_device("wilkinson", f0_ghz=2.45)
        self.assertEqual(divider["isolation_resistance_ohm"], 100)
        self.assertFalse(divider["native_template_matches_inputs"])
        self.assertNotIn("geometry_ir", divider)
        with self.assertRaises(ValueError):
            device_families.size_device("quarter_wave_transformer")
        with patch.object(jobs, "submit_job") as submit:
            with self.assertRaises(ValueError):
                capabilities.invoke("rf_submit_design", {"device":"quarter_wave_transformer", "max_repairs":1})
            with self.assertRaises(ValueError):
                capabilities.invoke("rf_submit_design", {"device":"wilkinson", "max_repairs":1, "reference_run_id":"baseline_002"})
            submit.assert_not_called()

    def test_four_way_defaults_and_generic_balanced_tree_sizing(self):
        self.assertEqual(
            device_families.sizing_request("我想做一共一分四的功分器2.45ghz"),
            {"device": "wilkinson_1to4", "f0_ghz": 2.45},
        )
        default = device_families.size_device("wilkinson_1to4")
        self.assertEqual(default["f0_ghz"], 2.45)
        self.assertEqual(default["output_count"], 4)
        self.assertEqual(default["stack"]["material"], "ro4350b")
        self.assertTrue(default["native_template_matches_inputs"])
        self.assertEqual(default["geometry_ir"]["parameters"]["center_frequency_ghz"], 2.45)
        tree = device_families.equal_tree_sizing(16, 2.45)
        self.assertEqual(tree["status"], "CANDIDATE")
        self.assertEqual([row["divider_count"] for row in tree["stages"]], [1, 2, 4, 8])
        self.assertEqual([row["arm_count"] for row in tree["stages"]], [2, 4, 8, 16])
        self.assertNotIn("geometry_ir", tree)
        with self.assertRaises(ValueError):
            device_families.equal_tree_sizing(5, 2.45)

    def test_four_way_publishes_the_registered_model_and_single_discrete_export(self):
        adapter = device_families.native_module("wilkinson_1to4")
        inspected = {
            "model_path": "example.aedt", "model_sha256": "m" * 64,
            "touchstone_path": "divider.s5p", "touchstone_sha256": "f" * 64,
            "protocol_sha256": "b" * 64,
            "metrics": {"reflection_db": {"value": -11.5, "limit": -10, "passed": True}},
        }
        with patch.object(adapter, "inspect_run", return_value=inspected):
            result = device_families.inspect_device("wilkinson_1to4", "first")
        self.assertEqual(result["artifacts"], {
            "model": {"path": "example.aedt", "sha256": "m" * 64},
            "touchstone": {"path": "divider.s5p", "sha256": "f" * 64},
        })
        self.assertEqual(result["metrics"][0]["metric"], "reflection_db")
        self.assertEqual(result["metrics"][0]["status"], "PASS")

    def test_text_sizing_never_substitutes_unbound_material_impedance_or_constraints(self):
        for request in (
            "Wilkinson 3.5 GHz，使用 PTFE",
            "Wilkinson 3.5 GHz，参考阻抗 0.05 kΩ",
            "Wilkinson 3.5 GHz，1:2 分配",
            "Wilkinson 3.5 GHz，回波损耗 20 dB",
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                device_families.sizing_request(request)
        result = capabilities.invoke("rf_size_device", {
            "task": "3.5 GHz 分支线电桥，使用 PTFE，板厚 .762 mm，介电常数 3.66",
        })
        self.assertEqual(result["stack"]["material"], "ptfe")
        self.assertFalse(result["native_template_matches_inputs"])
        self.assertNotIn("geometry_ir", result)
        self.assertNotIn("reference_artifacts", result)

    def test_fixed_design_checks_original_request_before_using_template(self):
        gate = device_families.check_native_task
        for request in (
            "中心 -3.5 GHz", "中心 3.325 GHz", "PTFE 基板", "板厚 .8 mm",
            "参考阻抗 75 Ω", "回波损耗 20 dB", "支路宽度改为 1.1 mm",
            "P9 激励", "P1、P2 为输出", "不要开始 HFSS 求解", "最多修正 3 次",
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                gate("wilkinson", request, max_repairs=0)
        gate("wilkinson", "3.5 GHz，3.325–3.675 GHz，参考阻抗 50 Ω，最多修正 0 次", max_repairs=0)
