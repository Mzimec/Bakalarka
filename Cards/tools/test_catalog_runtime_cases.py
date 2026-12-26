from pathlib import Path
import tempfile
import json
import unittest

from catalog_runtime_cases import generate_cases
from run_catalog_batch import policy_flags

IDS = [{"id": "sample", "native_id": 114, "name": "Sample"},
       {"id": "other", "native_id": 115, "name": "Other"}]


def fixture():
    return {"id": "sample_case", "cards": [{"id": "sample", "zone": "hand"},
                                          {"id": "other", "zone": "library"}],
            "mana": [{"color": "red", "amount": 4}],
            "actions": [{"kind": "cast", "source": 0, "x": 3, "target_player": 1},
                        {"kind": "pass"}, {"kind": "pass"}],
            "expect": {"life": [20, 15], "zones": [{"slot": 0, "zone": "graveyard"}]}}


class RuntimeCaseTests(unittest.TestCase):
    def generate(self, case, coverage=False):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "case.json"
            path.write_text(json.dumps({"schema_version": 1, "cases": [case]}))
            return generate_cases([path], IDS, ["sample", "other"], require_coverage=coverage)

    def test_explicit_coverage(self):
        code, report = self.generate(fixture())
        self.assertIn("cards::payment_key(0, 3)", code)
        self.assertIn("first_player_target + 1", code)
        self.assertIn("end.life[1] == 15", code)
        self.assertIn("cards_priority_undo", code)
        self.assertEqual(report["exercised_overlay_ids"], ["sample"])
        self.assertEqual(report["unexercised_overlay_ids"], ["other"])
        with self.assertRaisesRegex(ValueError, "do not exercise"):
            self.generate(fixture(), True)

    def test_reject_unsafe_or_ambiguous_values(self):
        for field, value in (("x", 2048), ("target_slot", 1), ("source", 2), ("mode", True)):
            raw = fixture()
            raw["actions"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.generate(raw)
        raw = fixture()
        raw["id"] = "bad);"
        with self.assertRaises(ValueError):
            self.generate(raw)

    def test_require_meaningful_assertions(self):
        raw = fixture()
        raw["expect"] = {"zones": []}
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.generate(raw)
        raw = fixture()
        raw["actions"] = [{"kind": "pass"}]
        with self.assertRaisesRegex(ValueError, "exercise"):
            self.generate(raw)

    def test_library_links(self):
        raw = fixture()
        raw["cards"].append({"id": "other", "zone": "library"})
        code, _ = self.generate(raw)
        self.assertIn("root.library_top[0] = 1;", code)
        self.assertIn("root.cards[1] = {115, 0, static_cast<int>(Zone::library), 0, 1, 0, no_target, 2}", code)

    def test_probe_cases(self):
        path = Path(__file__).parent / "catalog_examples/batch_runtime_cases.json"
        ids = ["catalog_probe_creature", "catalog_probe_program", "catalog_variable_probe", "catalog_modal_probe"]
        identities = [{"id": key, "native_id": i} for i, key in enumerate(ids, 114)]
        _, report = generate_cases([path], identities, ids, require_coverage=True)
        self.assertEqual(len(report["cases"]), 5)
        self.assertEqual(report["unexercised_overlay_ids"], [])


class BatchPolicyTests(unittest.TestCase):
    def report(self, choices, *, projection=False, passed=True):
        return {"status": "passed", "all_rule_candidates": passed, "counts": {"choice_policies": choices},
                "global_stage_flags": ["--allow-subtype-projection"] if projection else []}

    def test_explicit_choice_policy(self):
        report = self.report({"entity_choice_candidate": 2})
        with self.assertRaisesRegex(ValueError, "explicit"):
            policy_flags(report, "fixed", False)
        self.assertEqual(policy_flags(report, "entity", False), ["--allow-entity-choices"])
        self.assertEqual(policy_flags(report, "rules-only", False), ["--allow-rules-only"])
        with self.assertRaisesRegex(ValueError, "outside"):
            policy_flags(self.report({"rules_only_candidate": 1}), "entity", False)

    def test_projection_and_blocked(self):
        report = self.report({"fixed_candidate": 1}, projection=True)
        with self.assertRaisesRegex(ValueError, "projection"):
            policy_flags(report, "fixed", False)
        self.assertEqual(policy_flags(report, "fixed", True), ["--allow-subtype-projection"])
        with self.assertRaisesRegex(ValueError, "blocked"):
            policy_flags(self.report({}, passed=False), "fixed", True)


if __name__ == "__main__":
    unittest.main()
