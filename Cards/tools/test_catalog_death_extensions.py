"""Schema-6 validation, ordered identities, and native subtype parity gate."""
import json
from enum import Enum
from types import SimpleNamespace
import unittest

import catalog_input as loader
from catalog_runtime_cases import generate_cases, subtype_contract
from run_catalog_death_batch import C20_PLAN
from run_catalog_trigger_batch import stage_manifest
from test_catalog_input import creature, make_rules, ENUMS
from test_catalog_trigger_extensions import BATCHES


class DeathInputTests(unittest.TestCase):
    def decode(self, raw, version=6):
        return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)

    def test_ordered_trigger_keys(self):
        events = ("OTHER_OWN_CREATURE_DIES", "OTHER_CREATURE_DIES",
                  "OPPOSING_CREATURE_DIES", "SELF_ENTERS")
        raw = creature(triggers=[{"event": event, "program": {"commands": [{"op": "DRAW", "amount": 1}]}}
                                 for event in events])
        rules = self.decode(raw).triggers
        self.assertEqual(tuple(t.event.name for t in rules), events)
        self.assertEqual([t.program.key for t in rules], [f"sample_creature_trigger_{i}" for i in range(4)])
        with self.assertRaises(loader.InputError):
            self.decode(raw, version=5)
        raw["triggers"].append(raw["triggers"][0])
        with self.assertRaises(loader.InputError):
            self.decode(raw)
        raw["triggers"] = raw["triggers"][-1:]
        self.assertEqual(self.decode(raw).triggers[0].program.key, "sample_creature_trigger")

    def test_explicit_cost_schema(self):
        raw = creature(activations=[{"mana": "{1}", "sacrifice_subtype": "ELF",
                                     "program": {"commands": [{"op": "DRAW", "amount": 1}]}}])
        self.assertIs(self.decode(raw).activations[0].sacrifice_subtype, ENUMS.CardSubtype.ELF)
        with self.assertRaises(loader.InputError):
            self.decode(raw, version=5)
        raw["activations"][0]["tap"] = True
        with self.assertRaisesRegex(loader.InputError, "combined tap and sacrifice"):
            self.decode(raw)
        raw["activations"][0]["tap"] = False
        raw["activations"][0]["sacrifice_subtype"] = "NO_SUCH_SUBTYPE"
        with self.assertRaises(loader.InputError):
            self.decode(raw)

    def test_lab_and_cost_choices(self):
        path = BATCHES / "death_lab_01.json"
        enums = SimpleNamespace(CardType=ENUMS.CardType, ManaType=ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "HUMAN GOBLIN ELF SPIRIT"))
        ids = [card.id for card in loader.load_cards((path,), make_rules(), enums)]
        self.assertEqual(len(ids), 16)
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1, 114)]
        previous, before, manifest, expected = stage_manifest(BATCHES.parents[1], live, plan=C20_PLAN)
        self.assertEqual((len(before), len(expected)), (261, 277))
        self.assertEqual(expected[:261], before)
        self.assertEqual(manifest["batches"][:5], previous["batches"])
        case_path = BATCHES / "death_lab_01_cases.json"
        raw_cases = json.loads(case_path.read_text())
        used = {slot["id"] for case in raw_cases["cases"] for slot in case["cards"]}
        used |= {"goblin_token", "spirit_token", "cat_token"}
        lookup = [{"id": key, "native_id": i} for i, key in enumerate(sorted(set(ids) | used), 1)]
        code, report = generate_cases([case_path], lookup, ids, require_coverage=True)
        self.assertEqual(len(report["cases"]), 28)
        self.assertEqual(report["unexercised_overlay_ids"], [])
        self.assertIn("cost_card", code)
        self.assertIn("activation_cost_slots", code)

    def test_subtype_contract_is_fail_closed(self):
        table = "constexpr CardEntityTemplate cards_v4[] = {\n    {}, // absent\n    {1ULL, {}, 0, {}, 0}, // Test\n};"
        identity = [{"id": "test", "name": "Test", "native_id": 1}]
        code, count = subtype_contract(table, identity)
        self.assertEqual(count, 1)
        self.assertIn("static_assert(catalog_subtype_matches(1, 1ULL)", code)
        for malformed in (table.replace("Test", "Wrong"), table.replace("1ULL", str(1 << 48) + "ULL"),
                          table.replace("{}, // absent", ""), table.replace("1ULL", "mask")):
            with self.assertRaises(ValueError):
                subtype_contract(malformed, identity)
