"""Regression coverage for grounding and continuing open-ended design drafts."""

import unittest

from rf_agent import open_dialogue


class OpenDialogueTests(unittest.TestCase):
    def test_unconfirmed_values_stay_empty(self):
        request = "参考 1995 年的文章，设计一个低剖面宽带天线，并考虑多频去耦。"
        turn = open_dialogue.process_turn(request)
        self.assertEqual(turn["stage"], "draft")
        draft = turn["draft"]
        self.assertIsNone(draft["frequency_ghz"])
        self.assertIsNone(draft.get("frequency_band_ghz"))
        self.assertIsNone(draft["port_count"])
        self.assertFalse(draft["stackup"])
        displayed = "\n".join([turn["reply"], *draft["steps"]])
        for unsupported in ("1995 GHz", "0.1 mm", "100 mm", "50 mm", "已完成 HFSS 建模"):
            self.assertNotIn(unsupported, displayed)
        self.assertIsNone(turn["geometry_ir"])
        self.assertIsNone(turn["action"])

    def test_explicit_mhz_and_stackup_survive_a_diagnostic_frequency(self):
        request = "设计低剖面宽带天线，中心频率 1995 MHz，使用 2 个端口，板材采用 RO4350B。"
        stated = open_dialogue.process_turn(request)
        discussed = open_dialogue.process_turn("为什么 2.55 GHz 处可能失配？", stated["state"])
        for turn in (stated, discussed):
            self.assertEqual(turn["draft"]["frequency_ghz"], 1.995)
            self.assertEqual(turn["draft"]["port_count"], 2)
            self.assertIn("RO4350B", turn["draft"]["stackup"].upper())
            self.assertNotIn("FR4", turn["draft"]["stackup"].upper())
            self.assertIsNone(turn["action"])

    def test_working_band_is_preserved_without_a_made_up_center(self):
        request = "做低剖面宽带天线，工作频带 1700–2700 MHz。"
        turn = open_dialogue.process_turn(request)
        self.assertIsNone(turn["draft"]["frequency_ghz"])
        self.assertEqual(list(turn["draft"]["frequency_band_ghz"]), [1.7, 2.7])
        self.assertIsNone(turn["action"])

    def test_continue_advances_and_stops_for_missing_inputs(self):
        request = "我想做一个低剖面宽带天线和一个多频去耦平面天线。"
        turn = open_dialogue.process_turn(request)
        replies = []
        for _ in range(5):
            turn = open_dialogue.process_turn("继续", turn["state"])
            self.assertIsNone(turn["geometry_ir"])
            self.assertIsNone(turn["action"])
            replies.append(turn["reply"])
        self.assertEqual(len(set(replies[:3])), 3)
        self.assertRegex(replies[-1], r"补充|补齐|提供|确认|缺少|缺失")
        self.assertIn("频带", replies[-1])


if __name__ == "__main__":
    unittest.main()
