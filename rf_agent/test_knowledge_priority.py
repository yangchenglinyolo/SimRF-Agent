"""Regression for an optional method card overriding the explicitly requested diagnostic priority."""
import unittest
from unittest.mock import patch

from . import controller


class KnowledgePlannerTests(unittest.TestCase):
    def test_priority(self):
        cases = {
            "只做四端口电桥的幅相平衡诊断。": "balance",
            "核查输入匹配和隔离。": "matching",
            "Inspect amplitude and quadrature balance.": "balance",
            "Inspect return loss and isolation.": "matching",
            "幅度平衡、输入匹配与隔离均需诊断。": None,
            "Prioritize both matching and amplitude balance.": None,
            "优先优化幅相平衡，兼顾输入匹配。": "balance",
            "幅相平衡、匹配都检查，隔离优先。": "matching",
            "Prioritize matching over phase balance.": "matching",
            "Improve the four-port coupler under the frozen objectives.": None,
            "Do not evaluate matching.": None,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(controller._explicit_priority(text), expected)

    def test_allowed_action_and_frozen_packet(self):
        options = dict(balance="A", matching="B", unsupported="C")
        evidence = {"user_task": "Check quadrature balance."}
        with patch.object(controller, "role_turn") as turn:
            controller._role_with_context("Planner", "Plan.", options, evidence, None, None, None, None)
            self.assertEqual(turn.call_args.args[:4], ("Planner", "Plan.", options, evidence))
            controller._role_with_context("Planner", "Plan.", options, evidence, None, None, None, {"cards": []})
            _, _, bounded, enriched = turn.call_args.args[:4]
            self.assertEqual(set(bounded), {"balance", "unsupported"})
            self.assertEqual(enriched["user_requested_priority"], "balance")


if __name__ == "__main__":
    unittest.main()
