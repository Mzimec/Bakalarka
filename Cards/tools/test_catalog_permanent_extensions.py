"""Schema-7 input gates, cumulative identity order and menu checks."""
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from catalog_capabilities import demands
from run_catalog_permanent_batch import C21_PLAN
from run_catalog_trigger_batch import stage_manifest
from test_catalog_input import creature, make_rules, ENUMS
from test_catalog_trigger_extensions import BATCHES


def decode(raw, version=7):
    return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)


def permanent(kind="ARTIFACT", **fields):
    return dict(id="sample_permanent", name="Sample Permanent", kind=kind, mana="{2}", **fields)


class PermanentInputTests(unittest.TestCase):
    def test_permanent_kind_schema_boundary(self):
        for kind in ("ARTIFACT", "ENCHANTMENT"):
            raw = permanent(kind)
            self.assertEqual(decode(raw).kind.name, kind)
            with self.assertRaises(loader.InputError):
                decode(raw, 6)
            for field, value in (("subtypes", ["ELF"]), ("power", 2), ("artifact", True), ("keywords", ["flying"])):
                with self.assertRaises(loader.InputError):
                    decode(permanent(kind, **{field: value}))

    def test_invalid_noncreature_source_effects(self):
        for event in ("SELF_DIES", "ATTACKS", "BECOMES_BLOCKED"):
            with self.assertRaisesRegex(loader.InputError, "creature-only event"):
                decode(permanent(triggers=[{"event": event, "program": {"commands": [{"op": "DRAW", "amount": 1}]}}]))
        with self.assertRaisesRegex(loader.InputError, "creature-only source effect"):
            decode(permanent(activations=[{"mana": "{1}", "program": {"commands": [{"op": "PLUS_COUNTER", "amount": 1}]}}]))

    def test_sacrifice_kinds_and_gates(self):
        raw = creature(activations=[{"mana": "{1}", "sacrifice": "SELF",
                                    "program": {"commands": [{"op": "DRAW", "amount": 1}]}}])
        for kind in loader.SACRIFICE_KINDS:
            raw["activations"][0]["sacrifice"] = kind
            self.assertEqual(decode(raw).activations[0].sacrifice_kind.name, kind)
        with self.assertRaises(loader.InputError):
            decode(raw, 6)
        for extra in ({"tap": True}, {"sacrifice_subtype": "ELF"}, {"sacrifice": "ARBITRARY_PERMANENT"}):
            raw["activations"][0].update(extra)
            with self.assertRaises(loader.InputError):
                decode(raw)
            for field in extra:
                raw["activations"][0].pop(field, None)
            raw["activations"][0]["sacrifice"] = "SELF"

    def test_legacy_damage_schema_does_not_bypass_native_lki_gate(self):
        from catalog_compiler import ir
        from catalog_compiler.vocabulary import native_enums

        raw = creature(activations=[{"mana": "{1}", "sacrifice": "SELF",
            "program": {"target": "CREATURE", "commands": [{"op": "DAMAGE", "amount": 2}]}}])
        self.assertEqual(decode(raw, 7).activations[0].program.commands[0].op.name, "DAMAGE")
        enums = native_enums(Path(__file__).resolve().parents[1] / "native")
        for version in (7, 9):
            with self.subTest(version=version), self.assertRaisesRegex(loader.InputError, "source last-known information"):
                loader.decode_card(raw, "test", ir, enums, version=version)

    def test_controller_scope_and_player(self):
        raw = permanent(activations=[{"mana": "{1}", "program": {
            "target": "PLAYER", "target_relation": "OPPOSING", "commands": [{"op": "DAMAGE", "amount": 2}]}}])
        program = decode(raw).activations[0].program
        self.assertEqual(program.target.name, "PLAYER")
        self.assertEqual(program.target_relation.name, "OPPOSING")
        self.assertIn("target_relation:OPPOSING", demands(raw))
        raw["activations"][0]["program"]["target"] = "ANY_DAMAGEABLE"
        with self.assertRaisesRegex(loader.InputError, "target_relation requires"):
            decode(raw)
        raw["activations"][0]["program"]["target"] = "CREATURE"
        raw["activations"][0]["program"]["target_relation"] = "NEITHER"
        with self.assertRaises(loader.InputError):
            decode(raw)

    def test_new_target_is_not_a_dynamic_recipe(self):
        raw = dict(id="test_spell", name="Test Spell", kind="SORCERY", mana="{X}{R}",
                   program={"target": "PLAYER", "commands": [{"op": "DAMAGE", "amount": 0, "adds_x": True}]})
        with self.assertRaisesRegex(loader.InputError, "scoped/player-only"):
            decode(raw)
        raw["mana"] = "{R}"
        raw["modes"] = [{"label": str(i), "program": {"target": "PLAYER",
                        "commands": [{"op": "DAMAGE", "amount": 1}]}} for i in range(2)]
        del raw["program"]
        with self.assertRaisesRegex(loader.InputError, "scoped/player-only"):
            decode(raw)

    def test_cumulative_batch_and_cases(self):
        path = BATCHES / "permanent_lab_01.json"
        enums = SimpleNamespace(CardType=ENUMS.CardType, ManaType=ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "HUMAN GOBLIN ELF"))
        ids = [card.id for card in loader.load_cards((path,), make_rules(), enums)]
        self.assertEqual(len(ids), 26)
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1, 114)]
        previous, before, manifest, expected = stage_manifest(BATCHES.parents[1], live, plan=C21_PLAN)
        self.assertEqual((len(before), len(expected)), (277, 303))
        self.assertEqual(expected[:277], before)
        self.assertEqual(manifest["batches"][:6], previous["batches"])
        case_path = BATCHES / "permanent_lab_01_cases.json"
        used = {slot["id"] for case in json.loads(case_path.read_text())["cases"] for slot in case["cards"]}
        used |= {"goblin_token", "spirit_token", "cat_token"}
        lookup = [{"id": key, "native_id": i} for i, key in enumerate(sorted(set(ids) | used), 1)]
        code, report = generate_cases([case_path], lookup, ids, require_coverage=True)
        self.assertEqual(len(report["cases"]), 37)
        self.assertEqual(report["unexercised_overlay_ids"], [])
        self.assertIn("target_choices(position.get()", code)
        self.assertIn("permanent_0.types == (artifact_type)", code)


if __name__ == "__main__":
    unittest.main()
