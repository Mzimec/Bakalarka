"""Schema-5 mechanism and runtime decision checks."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from enum import Enum

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from run_catalog_token_batch import C19_PLAN
from run_catalog_trigger_batch import stage_manifest
from test_catalog_input import creature, spell, make_rules, ENUMS
from test_catalog_trigger_extensions import BATCHES


class TokenInputTests(unittest.TestCase):
    def decode(self, raw, version=5):
        return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)

    def test_tokens_lower_and_gate(self):
        for kind in loader.TOKEN_KINDS:
            raw = spell()
            raw["program"] = {"commands": [{"op": "CREATE_TOKENS", "amount": 2, "token": kind}]}
            self.assertEqual(self.decode(raw).program.commands[0].token.name, kind)
            with self.assertRaises(loader.InputError):
                self.decode(raw, version=4)
            for value in (0, 9, True):
                raw["program"]["commands"][0]["amount"] = value
                with self.assertRaises(loader.InputError):
                    self.decode(raw)

    def test_token_operand_and_loop_fail_closed(self):
        for cmd in ({"op": "DRAW", "amount": 1, "token": "CAT"},
                    {"op": "CREATE_TOKENS", "amount": 1, "token": "UNKNOWN"},
                    {"op": "CREATE_TOKENS", "amount": 1}):
            raw = spell()
            raw["program"] = {"commands": [cmd]}
            with self.assertRaises(loader.InputError):
                self.decode(raw)
        raw = creature(triggers=[{"event": "OTHER_CREATURE_ENTERS", "program": {
            "commands": [{"op": "CREATE_TOKENS", "amount": 1, "token": "CAT"}]}}])
        with self.assertRaisesRegex(loader.InputError, "unsupported trigger operation"):
            self.decode(raw)

    def test_tap_activation_version_and_type(self):
        raw = creature(activations=[{"mana": "{1}", "tap": True,
                                    "program": {"commands": [{"op": "DRAW", "amount": 1}]}}])
        self.assertIs(self.decode(raw).activations[0].tap, True)
        with self.assertRaises(loader.InputError):
            self.decode(raw, version=4)
        raw["activations"][0]["tap"] = 1
        with self.assertRaisesRegex(loader.InputError, "expected boolean"):
            self.decode(raw)

    def test_targeted_trigger_boundaries(self):
        for event, commands, version in (
                ("SELF_ENTERS", [{"op": "DAMAGE", "amount": 1}], 4),
                ("ATTACKS", [{"op": "DAMAGE", "amount": 1}], 5),
                ("SELF_ENTERS", [{"op": "DAMAGE", "amount": 1}] * 2, 5)):
            raw = creature(triggers=[{"event": event, "program": {"target": "CREATURE", "commands": commands}}])
            with self.assertRaisesRegex(loader.InputError, "targeted trigger requires"):
                self.decode(raw, version=version)
        raw["triggers"][0]["program"]["commands"] = [{"op": "DAMAGE", "amount": 1}]
        self.assertEqual(self.decode(raw).triggers[0].program.target.name, "CREATURE")

    def test_actual_lab_cases_and_manifest(self):
        batch = BATCHES / "token_lab_01.json"
        raw = json.loads(batch.read_text())
        enums = SimpleNamespace(CardType=ENUMS.CardType, ManaType=ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "HUMAN"))
        cards = loader.load_cards((batch,), make_rules(), enums)
        ids = [card.id for card in cards]
        self.assertEqual(len(ids), 14)
        self.assertEqual(raw["schema_version"], 5)
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1, 114)]
        previous, before, manifest, expected = stage_manifest(BATCHES.parents[1], live, plan=C19_PLAN)
        self.assertEqual(len(before), 247)
        self.assertEqual(len(expected), 261)
        self.assertEqual(expected[:247], before)
        self.assertEqual(manifest["batches"][:4], previous["batches"])
        self.assertEqual(stage_manifest(BATCHES.parents[1], live, previous, plan=C19_PLAN)[3], expected)
        # Actual new scenario input with stand-in identities for existing cards.
        raw_cases = json.loads((BATCHES / "token_lab_01_cases.json").read_text())
        used = {slot["id"] for case in raw_cases["cases"] for slot in case["cards"]}
        used |= {"goblin_token", "spirit_token", "cat_token"}
        lookup = [{"id": key, "native_id": i} for i, key in enumerate(sorted(set(ids) | used), 1)]
        code, report = generate_cases([BATCHES / "token_lab_01_cases.json"], lookup, ids, require_coverage=True)
        self.assertEqual(len(report["cases"]), 23)
        self.assertEqual(report["unexercised_overlay_ids"], [])
        self.assertIn("ActionKind::target_trigger", code)
        self.assertIn("ActionKind::block", code)
        self.assertIn("count_tokens(end", code)
        self.assertIn("has_activation(position.get()", code)
