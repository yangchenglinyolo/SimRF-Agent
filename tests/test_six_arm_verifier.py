"""Exercise audit failures using copies of the completed experiment's in-memory records."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("skrf"), "cold benchmark re-evaluation requires scikit-rf")
class SixArmAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rf_agent import verify_benchmark
        cls.v = verify_benchmark
        cls.dir = cls.v.builder.ARCHIVE / "benchmarks" / "six_gate8_v2"
        cls.path = cls.dir / "results.json"

    def verify_with_change(self, path, edit, expected_message):
        read = self.v.read
        def edited(p):
            data = read(p)
            if p == path:
                edit(data)
            return data
        with patch.object(self.v, "read", side_effect=edited):
            with self.assertRaisesRegex(ValueError, expected_message):
                self.v.verify(self.path)

    def test_hidden_score_or_unlinked_role_action_is_rejected(self):
        self.verify_with_change(self.dir / "default" / "experiment_input.json",
                                lambda d: d["permitted_observation"].update(pvs=0.1), "method mask")
        self.verify_with_change(self.dir / "pvda_open" / "roles" / "02_repair" / "input.json",
                                lambda d: d["previous_handoff"].update(handoff_sha256="0"*64), "baseline-only packet")

    def test_double_charge_and_false_rollbacks_are_rejected(self):
        self.verify_with_change(self.path, lambda d: d.update(physical_solves=6), "solve accounting")
        self.verify_with_change(self.path, lambda d: d["methods"]["tools"].update(decision="rollback"), "precommit")


if __name__ == "__main__":
    unittest.main()
