"""Schema-3 gates and original batch scenario generation."""
from pathlib import Path
import unittest

import catalog_input as loader
from catalog_capabilities import demands
from catalog_runtime_cases import generate_cases
from test_catalog_input import creature, make_rules, ENUMS

BATCH = Path(__file__).parent / "catalog_batches"


class CoreLabTests(unittest.TestCase):
    def decode(self, characteristic="POWER", event="SELF_DIES", version=3, **updates):
        command = {"op": "GAIN_LIFE", "source_amount": characteristic}
        command.update(updates)
        raw = creature(triggers=[{"event": event, "program": {"commands": [command]}}])
        return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)

    def test_source_amount(self):
        for value in loader.SOURCE_AMOUNTS:
            with self.subTest(value=value):
                command = self.decode(value, version=9 if value == "COUNTERS" else 3).triggers[0].program.commands[0]
                self.assertEqual(command.source_amount.name, value)

    def test_reject_unsupported_context_and_operands(self):
        for kwargs in ({"version": 2}, {"event": "SELF_ENTERS"},
                       {"characteristic": "COUNTERS"}, {"amount": 1},
                       {"adds_x": True}, {"op": "DRAW"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(loader.InputError):
                self.decode(**kwargs)

    def test_reject_activation_and_spell(self):
        program = {"commands": [{"op": "GAIN_LIFE", "source_amount": "POWER"}]}
        for raw in (creature(activations=[{"mana": "{1}", "program": program}]),
                    dict(id="x", name="X", kind="SORCERY", mana="{1}", program=program)):
            with self.assertRaises(loader.InputError):
                loader.decode_card(raw, "test", make_rules(), ENUMS, version=3)

    def test_batch_and_case_coverage(self):
        cards = loader.load_cards([BATCH / "core_lab_01.json"], make_rules(), ENUMS)
        self.assertEqual(len(cards), 8)
        ids = [{"id": card.id, "native_id": 114 + i} for i, card in enumerate(cards)]
        cpp, report = generate_cases([BATCH / "core_lab_01_cases.json"], ids,
                                     [card.id for card in cards], require_coverage=True)
        self.assertEqual(len(report["cases"]), 7)
        self.assertFalse(report["unexercised_overlay_ids"])
        self.assertIn("end.life[0] == 28", cpp)
        self.assertIn("test_echo_toughness_modified_death", cpp)

    def test_capability_demand(self):
        raw = creature(triggers=[{"event": "SELF_DIES", "program": {"commands": [
            {"op": "GAIN_LIFE", "source_amount": "TOUGHNESS"}]}}])
        self.assertIn("source_amount:TOUGHNESS", demands(raw))


if __name__ == "__main__":
    unittest.main()
