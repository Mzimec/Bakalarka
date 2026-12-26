from pathlib import Path
import tempfile
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from catalog_capabilities import screen, demands, native_enum
from test_catalog_input import make_rules, ENUMS, creature, spell


class CapabilityTests(unittest.TestCase):
    def setUp(self):
        self.rules = make_rules()
        self.compiler = SimpleNamespace(compile_card=Mock())
        self.construct = Mock()

    def screen(self, rows, *, version=2, **kwargs):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch.json"
            path.write_text(json.dumps({"schema_version": version, "cards": rows}))
            return screen([path], self.rules, ENUMS, self.compiler, self.construct, **kwargs)

    def test_continues_after_bad_cards_and_lowering_errors(self):
        bad_kind = creature()
        bad_kind.update(id="bad_kind", kind="LAND")
        bad_lowering = creature(keywords=["synthetic"])
        bad_lowering.update(id="bad_lowering", name="Bad Lowering")
        good = creature(subtypes=["ELF"])
        self.compiler.compile_card.side_effect = lambda card: (
            None if card.id != "bad_lowering" else (_ for _ in ()).throw(ValueError("Bad Lowering: unsupported keyword")))
        report = self.screen([bad_kind, bad_lowering, good])
        self.assertEqual(report["counts"]["blocked"], 2)
        self.assertEqual(report["counts"]["rule_candidates"], 1)
        self.assertEqual([row.get("blocked_at") for row in report["cards"]],
                         ["authored_decode", "native_rule_lowering", None])
        self.assertEqual(report["cards"][2]["choice_policy"], "fixed_candidate")
        self.construct.assert_called_once()

    def test_duplicate_and_reserved(self):
        first = creature()
        duplicate = creature()
        report = self.screen([first, duplicate])
        self.assertEqual(report["counts"]["blocked"], 1)
        self.assertIn("duplicate", report["cards"][1]["error"])
        report = self.screen([first], reserved_ids=[first["id"]])
        self.assertEqual(report["counts"]["blocked"], 1)

    def test_choices(self):
        variable = spell()
        variable.update(id="variable", name="Variable", mana="{X}{R}",
                        program={"target": "CREATURE", "commands": [{"op": "DAMAGE", "amount": 1, "adds_x": True}]})
        modal = spell()
        del modal["program"]
        modal.update(id="modal", name="Modal", modes=[
            {"label": "a", "program": {"commands": [{"op": "DRAW", "amount": 1}]}},
            {"label": "b", "program": {"commands": [{"op": "DESTROY_ALL_CREATURES"}]}}])
        report = self.screen([variable, modal])
        self.assertEqual(report["counts"]["choice_policies"], {"entity_choice_candidate": 1, "rules_only_candidate": 1})
        self.assertEqual(report["cards"][0]["required_stage_flags"], ["--allow-entity-choices"])
        self.assertEqual(report["cards"][1]["required_stage_flags"], ["--allow-rules-only"])
        self.assertEqual(report["cards"][1]["action_recipes"], "not_run")

    def test_reference_definition_failure(self):
        self.construct.side_effect = ValueError("reference cannot construct")
        report = self.screen([creature()])
        self.assertEqual(report["cards"][0]["blocked_at"], "reference_definition")
        self.assertEqual(report["cards"][0]["native_rule_lowering"], "passed")

    def test_bad_batch_does_not_prevent_later_screen(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "bad.json"
            bad.write_text('{"schema_version":1,"schema_version":2}')
            good = Path(temp) / "good.json"
            good.write_text(json.dumps({"schema_version": 1, "cards": [creature()]}))
            result = screen([bad, good], self.rules, ENUMS, self.compiler, self.construct)
            self.assertEqual(result["counts"]["input_issues"], 1)
            self.assertEqual(result["counts"]["rule_candidates"], 1)

    def test_demand_nontext_and_dedup(self):
        row = spell()
        row["description"] = "CUSTOM text is not interpreted"
        row["program"]["commands"].append({"op": "DAMAGE", "amount": 2})
        features = demands(row)
        self.assertIn("operation_target:DAMAGE/CREATURE", features)
        self.assertEqual(features.count("operation:DAMAGE"), 1)
        self.assertFalse(any("CUSTOM" in feature for feature in features))
        self.assertEqual(demands(None), [])

    def test_native_enum(self):
        self.assertEqual(native_enum("enum class Op : unsigned { none, draw, /* text */ damage };", "Op"),
                         ["none", "draw", "damage"])
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            native_enum("enum class Op : unsigned { none = 1 };", "Op")


if __name__ == "__main__":
    unittest.main()
