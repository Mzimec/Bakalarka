"""Schema 2 choice and readiness tests with synthetic input."""
from pathlib import Path
import unittest

import build_catalogs as build
import catalog_input as loader
from test_catalog_input import ENUMS, make_rules, spell
from test_build_catalogs import make_catalogs


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.rules = make_rules()

    def decode(self, row, version=2):
        return loader.decode_card(row, "test", self.rules, ENUMS, version=version)

    def test_choice_batch(self):
        source = Path(__file__).parent / "catalog_examples/choice_probe.json"
        variable, modal = loader.load_cards((source,), self.rules, ENUMS)
        self.assertEqual(variable.mana, "{X}{R}")
        self.assertTrue(variable.program.commands[0].adds_x)
        self.assertEqual([mode.label for mode in modal.modes], ["Choose a draw", "Choose recovery"])
        self.assertNotEqual(modal.modes[0].program.slot, modal.modes[1].program.slot)

    def test_x_requires_matching_cost(self):
        row = spell()
        row["program"]["commands"][0]["adds_x"] = True
        with self.assertRaisesRegex(loader.InputError, "X requires"):
            self.decode(row)
        row["mana"] = "{X}{U}"
        row["program"]["commands"][0]["adds_x"] = False
        with self.assertRaisesRegex(loader.InputError, "X requires"):
            self.decode(row)

    def test_x_cannot_use_multiple_commands(self):
        row = spell()
        row["mana"] = "{X}{U}"
        row["program"]["commands"][0]["adds_x"] = True
        row["program"]["commands"].append({"op": "DAMAGE", "amount": 1})
        with self.assertRaisesRegex(loader.InputError, "exactly one"):
            self.decode(row)

    def test_modes_reject_scry_and_duplicate_labels(self):
        row = spell()
        del row["program"]
        row["modes"] = [
            {"label": "Draw", "program": {"commands": [{"op": "DRAW", "amount": 1}]}},
            {"label": "Scry", "program": {"commands": [{"op": "SCRY", "amount": 1}]}},
        ]
        with self.assertRaisesRegex(loader.InputError, "do not support SCRY"):
            self.decode(row)
        row["modes"][1] = row["modes"][0]
        with self.assertRaisesRegex(loader.InputError, "unique printable"):
            self.decode(row)
        with self.assertRaisesRegex(loader.InputError, "unsupported fields: modes"):
            self.decode(row, version=1)

    def test_rules_only_gate_and_expected_missing_recipes(self):
        catalogs = make_catalogs((("dynamic_card", "Dynamic Card"),))
        overlay = [{"id": "dynamic_card", "name": "Dynamic Card", "has_activation": False,
                    "requires_dynamic_recipe": True}]
        with self.assertRaisesRegex(ValueError, "not neural-ready"):
            build.check_overlay_recipes(catalogs, overlay)
        build.check_overlay_recipes(catalogs, overlay, allow_rules_only=True)
        catalogs["encoder_catalog.inc"] = catalogs["encoder_catalog.inc"].replace(
            "{}, // Dynamic Card", "{true, 0}, // Dynamic Card")
        with self.assertRaisesRegex(ValueError, "unexpected dynamic recipe"):
            build.check_overlay_recipes(catalogs, overlay, allow_rules_only=True)


if __name__ == "__main__":
    unittest.main()
