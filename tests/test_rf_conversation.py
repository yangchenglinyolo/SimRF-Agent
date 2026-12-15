"""Conversation contracts from user requirements through native queue validation."""

import unittest

from rf_agent import jobs
from rf_agent.conversation import MAX_TURNS, process_turn


class NativeConversationTests(unittest.TestCase):
    def test_multi_turn_numeric_edit_and_explicit_solve(self):
        first = process_turn("我想做一个 3500 MHz 的微带功分器")
        self.assertEqual(first["stage"], "clarify")
        second = process_turn("两路等分，输出同相，用隔离电阻，参考阻抗 50 Ω", first["state"])
        self.assertEqual(second["device"], "wilkinson")
        self.assertEqual(second["stage"], "candidate")
        base = second["geometry_ir"]
        third = process_turn("把两条支路的宽度改为 1000 微米，其他尺寸保持", second["state"])
        ir = third["geometry_ir"]
        self.assertEqual(ir["parameters"], {**base["parameters"], "w70_mm": 1.0})
        self.assertEqual(ir["revision"], base["revision"] + 1)
        self.assertIsNone(third["action"])
        for text in ("如何开始 HFSS 求解？", "不要开始 HFSS 求解", "只要候选尺寸"):
            self.assertIsNone(process_turn(text, third["state"])["action"])
        final = process_turn("按当前尺寸开始 HFSS 求解，最多修正 0 次", third["state"])
        self.assertEqual(final["action"], {"kind": "wilkinson", "payload": {"ir": ir, "max_repairs": 0}})
        jobs._validate(final["action"]["kind"], final["action"]["payload"], 1800)

    def test_non_native_specs_and_electrical_limits_never_submit(self):
        for requirement in (
            "验收带 2.9 至 4.1 GHz",
            "回损大于 20 dB",
            "增加一个过孔",
            "改为 8 端口",
            "板材采用蓝宝石",
            "把两条支路的宽度改为 -.25 mm",
        ):
            with self.subTest(requirement=requirement):
                first = process_turn("3.5 GHz Wilkinson")
                edit = process_turn(requirement, first["state"])
                self.assertEqual(edit["stage"], "unsupported")
                self.assertIsNone(process_turn("立即求解", edit["state"])["action"])
        first = process_turn("5 GHz Wilkinson，开始求解")
        self.assertEqual(first["stage"], "candidate")
        self.assertFalse(first["candidate"]["native_template_matches_inputs"])
        self.assertIsNone(first["geometry_ir"])
        self.assertIsNone(first["action"])

    def test_quoted_deferred_and_negative_commands_only_preview(self):
        source = process_turn("3.5 GHz Wilkinson")
        for message in (
            "暂时先不开始 HFSS 求解",
            "不开始仿真",
            "我想知道“开始 HFSS 求解”这个命令的用途",
            "等我确认，开始 HFSS 求解",
            "下次开始 HFSS 求解",
            "下次，开始 HFSS 求解",
            "示例：这个操作叫启动求解，开始 HFSS 求解",
            "给我看看开始求解前要做什么",
        ):
            with self.subTest(message=message):
                turn = process_turn(message, source["state"])
                self.assertEqual(turn["stage"], "candidate")
                self.assertIsNone(turn["action"])
        approved = process_turn("本次就按当前几何直接求解，不修正", source["state"])
        self.assertEqual(approved["stage"], "submit")
        self.assertEqual(approved["action"]["payload"]["max_repairs"], 0)

    def test_fixed_stack_and_symmetric_geometry_are_not_silently_substituted(self):
        source = process_turn("3.5 GHz Wilkinson")
        for requirement, expected in (
            ("使用 PTFE 基板", "clarify"),
            ("使用 Arlon 基板", "unsupported"),
            ("不使用 RO4350B", "unsupported"),
            ("去掉隔离电阻", "unsupported"),
            ("隔离电阻不要", "unsupported"),
            ("将两个输出交换", "unsupported"),
            ("只修改左边支路宽度到 1.0 mm", "unsupported"),
            ("把支路宽度改为 1.0 mm，另一边不变", "unsupported"),
        ):
            with self.subTest(requirement=requirement):
                turn = process_turn(requirement + "，开始求解", source["state"])
                self.assertEqual(turn["stage"], expected)
                self.assertIsNone(turn["action"])

    def test_ring_port_and_phase_must_match_each_excitation(self):
        source = process_turn("3.5 GHz 环形电桥")
        for requirement in (
            "P1 为和端",
            "端口P3作为差端",
            "和端接到P1",
            "和端激励时两路输出反相",
            "差端激励，两路输出相差 0 度",
            "输出始终同相",
        ):
            with self.subTest(requirement=requirement):
                turn = process_turn(requirement + "，开始求解", source["state"])
                self.assertEqual(turn["stage"], "unsupported")
                self.assertIsNone(turn["action"])
        turn = process_turn(
            "P1 差端、P3 和端；和端激励时输出相位差 0 度；差端激励，两路输出相差 180 度，开始求解",
            source["state"],
        )
        self.assertEqual(turn["stage"], "submit")
        self.assertEqual(turn["spec"]["sum_phase_deg"], 0)
        self.assertEqual(turn["spec"]["difference_phase_deg"], 180)

    def test_ring_transformer_and_undo(self):
        initial = process_turn("做一个四端口和差电桥，中心 3.5 GHz")
        self.assertEqual(initial["device"], "rat_race")
        self.assertEqual(initial["stage"], "candidate")
        edited = process_turn("环半径改为 13 mm", initial["state"])
        self.assertEqual(edited["geometry_ir"]["parameters"]["radius_mm"], 13)
        undone = process_turn("撤销上一条", edited["state"])
        self.assertEqual(undone["geometry_ir"], initial["geometry_ir"])
        self.assertFalse(undone["reset"])
        only = process_turn("5 GHz 四分之一波长阻抗变换器")
        self.assertEqual(only["stage"], "clarify")
        result = process_turn("负载阻抗取 75 Ω，请开始求解", only["state"])
        self.assertEqual(result["candidate"]["load_ohm"], 75)
        self.assertIsNone(result["action"])
        self.assertIsNone(result["geometry_ir"])

    def test_off_grid_then_correct_and_unsupported_device(self):
        source = process_turn("三端口 Wilkinson 3.5 GHz")
        off_grid = process_turn("请把支臂宽度设为 1.07 mm", source["state"])
        self.assertEqual(off_grid["stage"], "unsupported")
        corrected = process_turn("支臂宽度取 1.1 mm，开始 HFSS 求解", off_grid["state"])
        self.assertEqual(corrected["action"]["payload"]["ir"]["parameters"]["w70_mm"], 1.1)
        unknown = process_turn("设计一个 3.5 GHz 滤波器，启动 HFSS 求解")
        self.assertIsNone(unknown["action"])
        self.assertEqual(unknown["stage"], "unsupported")

    def test_history_validation_and_reset(self):
        with self.assertRaises(ValueError):
            process_turn("求解", {"geometry_ir": {}, "turns": []})
        continued = process_turn("继续", {"turns": ["一"] * 12})
        self.assertEqual(len(continued["state"]["turns"]), 13)
        with self.assertRaises(ValueError):
            process_turn("继续", {"turns": ["一"] * MAX_TURNS})
        with self.assertRaises(ValueError):
            process_turn("继续", {"turns": ["一" * 1200] * 7})
        reset = process_turn("重新开始。", {"turns": ["一"] * MAX_TURNS})
        self.assertEqual(reset["state"], {"turns": []})
        self.assertTrue(reset["reset"])

    def test_restricted_archive_gives_analytical_preview_only(self):
        result = process_turn("做一个 3.5 GHz 正交电桥，开始 HFSS 求解", allow_archive=False)
        self.assertEqual(result["stage"], "candidate")
        self.assertIsNotNone(result["candidate"])
        self.assertIsNone(result["geometry_ir"])
        self.assertIsNone(result["action"])

    def test_explicit_geometry_edits_match_branchline_worksheet(self):
        turn = process_turn("分支线电桥 3.5 GHz，将串联支路宽度设为 2.9 mm，开始求解")
        self.assertEqual(turn["stage"], "submit")
        params = turn["action"]["payload"]["ir"]["parameters"]
        self.assertEqual(params["series_width_mm"], 2.9)
        self.assertEqual(turn["candidate"]["candidate_dimensions_mm"], params)
        sheet = turn["candidate"]["dimensioning"]
        self.assertEqual(sheet["candidate_dimensions_mm"], params)
        self.assertEqual(sheet["aedt_parameters"]["series_width_mm"]["value_mm"], 2.9)

    def test_fixed_dimensions_allow_a_solve_but_reject_automatic_edits(self):
        first = process_turn("3.5 GHz Wilkinson，支路宽度设为 1.0 mm，其他尺寸保持")
        self.assertTrue(first["spec"]["geometry_locked"])
        invalid = process_turn("开始求解，最多修正 2 次", first["state"])
        self.assertEqual(invalid["stage"], "unsupported")
        self.assertIsNone(invalid["action"])
        valid = process_turn("开始求解，最多修正 0 次", first["state"])
        self.assertEqual(valid["action"]["payload"]["max_repairs"], 0)

    def test_four_way_user_request_preserves_specs_through_edits_and_solve(self):
        first = process_turn("我想做一共一分四的功分器2.45ghz")
        self.assertEqual(first["device"], "wilkinson_1to4")
        self.assertEqual(first["stage"], "candidate")
        self.assertIsNone(first["action"])
        self.assertIn("RO4350B", first["reply"])
        self.assertIn("50 Ω", first["reply"])
        self.assertIn("等分同相", first["reply"])
        self.assertEqual(first["candidate"]["port_roles"]["P5"], "output")
        self.assertNotIn("center_frequency_ghz", first["candidate"]["candidate_dimensions_mm"])
        edited = process_turn("第二级支路长度改为 18.7 mm", first["state"])
        submitted = process_turn("开始 HFSS 求解", edited["state"])
        self.assertEqual(submitted["stage"], "submit")
        self.assertEqual(submitted["action"]["kind"], "wilkinson_1to4")
        self.assertEqual(
            submitted["action"]["payload"]["ir"]["parameters"],
            {**first["geometry_ir"]["parameters"], "stage2_arm_length_mm": 18.7},
        )

    def test_four_way_only_submits_with_matching_ports_grid_and_native_frequency(self):
        for text in (
            "五端口功分器，2450 MHz，P1 输入、P5 输出",
            "1→4 Wilkinson 2.45 GHz",
            "四路输出的功率分配器，2.45 GHz",
        ):
            with self.subTest(text=text):
                self.assertEqual(process_turn(text)["device"], "wilkinson_1to4")
        for text in (
            "一分四功分器 2.45 GHz，P5 为输入",
            "一分四功分器 2.45 GHz，三路输出",
            "一分四不等分功分器 2.45 GHz",
            "一分四功分器 -2.45 GHz",
            "一分四功分器 2.45 GHz，馈线宽度改为 1.65 mm",
        ):
            with self.subTest(text=text):
                result = process_turn(text + "，开始 HFSS 求解")
                self.assertEqual(result["stage"], "unsupported")
                self.assertIsNone(result["action"])
        result = process_turn("一分四功分器 5.8 GHz，开始 HFSS 求解")
        self.assertEqual(result["stage"], "candidate")
        self.assertIsNone(result["action"])
        self.assertFalse(result["candidate"]["native_template_matches_inputs"])

    def test_four_way_center_specific_band_and_fixed_stack(self):
        for text in ("一分四功分器，2.80 GHz", "一分四功分器，2.75–2.85 GHz"):
            with self.subTest(text=text):
                result = process_turn(text + "，开始 HFSS 求解")
                self.assertEqual(result["stage"], "submit")
                self.assertEqual(result["candidate"]["native_band_ghz"], [2.75, 2.85])
                self.assertEqual(result["geometry_ir"]["parameters"]["center_frequency_ghz"], 2.8)
        result = process_turn("一分四功分器，2.8 GHz，2.65–2.95 GHz，开始 HFSS 求解")
        self.assertEqual(result["stage"], "unsupported")
        self.assertIsNone(result["action"])
        result = process_turn("一分四功分器，2.8 GHz，参考阻抗 75 Ω，开始 HFSS 求解")
        self.assertEqual(result["stage"], "candidate")
        self.assertIsNone(result["action"])
