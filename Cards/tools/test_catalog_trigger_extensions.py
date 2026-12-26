"""Schema-4 trigger and scenario boundaries; authored examples are original probes."""
from pathlib import Path
import json
import unittest

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from test_catalog_input import ENUMS, make_rules, creature, spell
from test_catalog_runtime_cases import fixture
import tempfile


BATCHES = Path(__file__).parent / "catalog_batches"


class TriggerInputTests(unittest.TestCase):
    def decode(self, raw, version=4):
        return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)

    def test_all_new_events_lower_to_distinct_ir(self):
        for event in loader.EXTENDED_TRIGGER_EVENTS:
            with self.subTest(event=event):
                op = {"op": "DRAW", "amount": 1}
                card = self.decode(creature(triggers=[{"event": event, "program": {"commands": [op]}}]))
                self.assertEqual(card.triggers[0].event.name, event)

    def test_old_schema_does_not_accept_new_events_or_counters(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                with self.assertRaisesRegex(loader.InputError, "unsupported trigger event"):
                    self.decode(creature(triggers=[{"event": "UPKEEP", "program": {
                        "commands": [{"op": "DRAW", "amount": 1}]}}]), version=version)
                with self.assertRaisesRegex(loader.InputError, "requires schema 4"):
                    self.decode(creature(activations=[{"mana": "{1}", "program": {
                        "commands": [{"op": "PLUS_COUNTER", "amount": 1}]}}]), version=version)

    def test_self_counter_and_modifier_trigger(self):
        raw = creature(triggers=[{"event": "ATTACKS", "program": {"commands": [
            {"op": "PLUS_COUNTER", "amount": 2},
            {"op": "ADJUST_STATS", "amount": 1, "toughness": 2, "duration": "UNTIL_CLEANUP"},
        ]}}])
        card = self.decode(raw)
        self.assertEqual([x.op.name for x in card.triggers[0].program.commands], ["PLUS_COUNTER", "ADJUST_STATS"])

    def test_life_gain_self_loop_rejected(self):
        with self.assertRaisesRegex(loader.InputError, "unsupported trigger operation"):
            self.decode(creature(triggers=[{"event": "LIFE_GAINED", "program": {
                "commands": [{"op": "GAIN_LIFE", "amount": 1}]}}]))

    def test_source_modifier_after_death_rejected(self):
        with self.assertRaisesRegex(loader.InputError, "unsupported trigger operation"):
            self.decode(creature(triggers=[{"event": "SELF_DIES", "program": {
                "commands": [{"op": "PLUS_COUNTER", "amount": 1}]}}]))

    def test_counter_bounds_and_spell_rejection(self):
        for amount in (0, 128, True):
            with self.subTest(amount=amount), self.assertRaises(loader.InputError):
                self.decode(creature(activations=[{"mana": "{1}", "program": {
                    "commands": [{"op": "PLUS_COUNTER", "amount": amount}]}}]))
        row = spell()
        row["program"] = {"commands": [{"op": "PLUS_COUNTER", "amount": 2}]}
        with self.assertRaisesRegex(loader.InputError, "permanent activation or trigger"):
            self.decode(row)
        row["program"]["target"] = "CREATURE"
        with self.assertRaisesRegex(loader.InputError, "operation/target"):
            self.decode(row)

    def test_new_examples_schema_and_action_source_coverage(self):
        raw = json.loads((BATCHES / "event_lab_01.json").read_text())
        self.assertEqual(raw["schema_version"], 4)
        ids = [row["id"] for row in raw["cards"]]
        self.assertEqual(len(ids), 10)
        # Decode real structured source against minimal IR test doubles, with
        # HUMAN added only for this batch's original creature fixtures.
        import test_catalog_input as sample
        from types import SimpleNamespace
        from enum import Enum
        enums = SimpleNamespace(CardType=sample.ENUMS.CardType, ManaType=sample.ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "HUMAN"))
        cards = loader.load_cards((BATCHES / "event_lab_01.json",), make_rules(), enums)
        self.assertEqual([card.id for card in cards], ids)
        identities = [{"id": name, "native_id": n} for n, name in enumerate(["nest_robber", *ids], 1)]
        code, report = generate_cases([BATCHES / "event_lab_01_cases.json"], identities, ids,
                                      require_coverage=True)
        self.assertEqual(len(report["cases"]), 21)
        self.assertEqual(report["unexercised_overlay_ids"], [])
        self.assertIn("ActionKind::order_trigger", code)
        self.assertIn("Phase::upkeep", code)
        self.assertIn(".counters == 2", code)


class TriggerScenarioTests(unittest.TestCase):
    def generate(self, case):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "case.json"
            path.write_text(json.dumps({"schema_version": 1, "cases": [case]}))
            return generate_cases([path], [{"id": "sample", "native_id": 114},
                                           {"id": "other", "native_id": 115}], ["sample", "other"])

    def test_explicit_decision_not_counted_as_cast(self):
        raw = fixture()
        raw["initial"] = {"phase": "begin_combat"}
        raw["actions"] = [{"kind": "pass"}, {"kind": "pass"},
                          {"kind": "attack", "source": 0, "target_player": 1}]
        raw["expect"] = {"phase": "declare_attackers", "stack_size": 0}
        code, report = self.generate(raw)
        self.assertIn("ActionKind::attack", code)
        self.assertEqual(report["exercised_overlay_ids"], [])

    def test_invalid_initial_and_pending_index(self):
        raw = fixture()
        raw["initial"] = {"phase": "declare_attackers"}
        with self.assertRaises(ValueError):
            self.generate(raw)
        raw = fixture()
        raw["actions"][0]["pending_index"] = 0
        with self.assertRaisesRegex(ValueError, "only applies"):
            self.generate(raw)


class TriggerManifestTests(unittest.TestCase):
    def test_fixed_cumulative_manifest(self):
        from run_catalog_trigger_batch import stage_manifest
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1, 114)]
        root = BATCHES.parents[1]
        previous, before, manifest, expected = stage_manifest(root, live)
        self.assertEqual(len(before), 237)
        self.assertEqual(len(expected), 247)
        self.assertEqual(expected[:237], before)
        self.assertEqual(manifest["batches"][:3], previous["batches"])
        self.assertEqual(stage_manifest(root, live, previous)[3], expected)
        with self.assertRaisesRegex(ValueError, "reviewed prior batch manifest"):
            stage_manifest(root, live, manifest)
