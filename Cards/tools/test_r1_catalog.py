import unittest
from types import SimpleNamespace
from unittest.mock import patch

from compare_r1_catalog import compare
from stage_r1_catalog import generate_overlay


class LinkerTests(unittest.TestCase):
    def generate(self, rows, cards=None, blocked=0):
        cards = cards if cards is not None else [
            SimpleNamespace(id="probe", token=False, program=object(),
                            triggers=[], activations=[], modes=[])]
        with patch("stage_r1_catalog.decode_module", return_value=[
            SimpleNamespace(id="body_0"), SimpleNamespace(id="body_1")]), \
            patch("stage_r1_catalog.compile_program", side_effect=lambda p:p):
            return generate_overlay(cards, {}, {"blocked":blocked,"rows":rows}, [])

    def test_partial_migration_rejected(self):
        with self.assertRaisesRegex(ValueError, "no partial silent fallback"):
            self.generate([], blocked=1)

    def test_program_alias_rejected_even_with_equal_counts(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.generate([{"card_id":"probe","role":role,"module_id":"body_0"}
                           for role in ("spell","trigger_0")])

    def test_unused_program_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.generate([{"card_id":"probe","role":"spell","module_id":"body_0"}])

    def test_duplicate_identity_rejected(self):
        card = SimpleNamespace(id="probe", token=False)
        with self.assertRaisesRegex(ValueError, "duplicate card"):
            self.generate([], cards=[card,card])

    def test_differential_shared_failure_is_not_success(self):
        rows = {(1,2,3,4,5,6,7):("ok",2,"life=20"),
                (2,2,3,4,5,6,7):("undo_failed",2,"")}
        self.assertEqual(compare(rows,rows)["status"],"failed")
        self.assertEqual(compare(rows,rows,allow_shared_failures=True)["status"],
                         "passed_with_shared_failures")

    def test_differential_missing_scenario_or_changed_outcome(self):
        row = (1,2,3,4,5,6,7)
        a = {row:("ok",2,"life=20")}
        self.assertEqual(compare(a,{})["mismatch_count"],1)
        self.assertEqual(compare(a,{row:("ok",2,"life=19")})["mismatch_count"],1)
        self.assertEqual(compare(a,a)["status"],"passed")


if __name__ == "__main__":
    unittest.main()
