"""Schema-8 admission, lossless ID append and cumulative scenario coverage."""
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from catalog_capabilities import demands
from run_catalog_continuous_batch import C22_PLAN
from run_catalog_trigger_batch import stage_manifest
from test_catalog_input import creature, make_rules, ENUMS
from test_catalog_trigger_extensions import BATCHES


def decode(raw, version=8):
    return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)


def spell(command, **program):
    return dict(id="sample_group", name="Sample Group", kind="SORCERY", mana="{2}{G}",
                program=dict(commands=[command], **program))


def modifier(**updates):
    return dict(op="MODIFY_GROUP", amount=2, toughness=1, duration="UNTIL_CLEANUP",
                group=dict(controller="OWN", **updates))


class ContinuousInputTests(unittest.TestCase):
    def test_static_scope_and_schema_gate(self):
        raw = creature(continuous=[dict(recipient="SELF", power=2, minimum_life=23),
                                   dict(recipient="OTHER_OWN_CREATURES", toughness=1,
                                        subtype="ELF", required_keywords=["reach"])])
        self.assertEqual(decode(raw).continuous[0].minimum_life, 23)
        self.assertEqual(decode(raw).continuous[1].subtype.name, "ELF")
        self.assertIn("static_required_keyword:REACH", demands(raw))
        with self.assertRaises(loader.InputError):
            decode(raw, 7)

    def test_invalid_static_modifiers(self):
        for row in (
            dict(recipient="SELF", power=0, toughness=0),
            dict(recipient="SELF", power=2, subtype="ELF"),
            dict(recipient="SELF", power=1, minimum_life=True),
            dict(recipient="OTHER_OWN_CREATURES", power=128),
            dict(recipient="OTHER_OWN_CREATURES", power=1, minimum_life=22),
            dict(recipient="OTHER_OWN_CREATURES", power=1, required_keywords=["unknown"]),
        ):
            with self.subTest(row=row), self.assertRaises(loader.InputError):
                decode(creature(continuous=[row]))
        with self.assertRaises(loader.InputError):
            decode(dict(id="test", name="Test", kind="ARTIFACT", mana="{2}",
                        continuous=[dict(recipient="SELF", power=1)]))
        with self.assertRaises(loader.InputError):
            decode({**spell(modifier()), "continuous": [dict(recipient="SELF", power=1)]})
        for rows in ([], [dict(recipient="SELF", power=1)] * 5):
            with self.assertRaises(loader.InputError):
                decode(creature(continuous=rows))

    def test_group_scope_and_filters(self):
        raw = spell(modifier(subtype="ELF", excluded_keywords=["flying"], exclude_source=True))
        command = decode(raw).program.commands[0]
        self.assertEqual(command.group.controller.name, "OWN")
        self.assertEqual(command.group.subtype.name, "ELF")
        self.assertEqual(command.group.excluded_keywords, ("flying",))
        self.assertTrue(command.group.exclude_source)
        self.assertIn("group_controller:OWN", demands(raw))
        self.assertIn("group_subtype:ELF", demands(raw))
        self.assertIn("group_excluded_keyword:FLYING", demands(raw))
        with self.assertRaises(loader.InputError):
            decode(raw, 7)
        with self.assertRaises(loader.InputError):
            decode(spell(modifier(), target="CREATURE"))

    def test_group_invalid_fields(self):
        for step in (
            {**modifier(), "duration": "PERMANENT"},
            {**modifier(), "amount": 128},
            {**modifier(), "adds_x": True},
            {**modifier(), "group": {"controller": "NEITHER"}},
            modifier(exclude_source=1),
            modifier(excluded_keywords=["reach", "reach"]),
            modifier(subtype="INVALID"),
            {"op": "DESTROY_GROUP", "group": {"controller": "ANY"}, "amount": 1},
            {"op": "GAIN_LIFE", "amount": 2, "group": {"controller": "ANY"}},
        ):
            with self.subTest(step=step), self.assertRaises(loader.InputError):
                decode(spell(step))
        raw = spell(modifier())
        raw["modes"] = [{"label": str(i), "program": raw["program"]} for i in range(2)]
        del raw["program"]
        with self.assertRaisesRegex(loader.InputError, "modal"):
            decode(raw)

    def test_trigger_and_noncreature_activation(self):
        prog = {"commands": [modifier()]}
        self.assertEqual(decode(creature(triggers=[{"event": "SELF_ENTERS", "program": prog}]))
                         .triggers[0].program.commands[0].op.name, "MODIFY_GROUP")
        with self.assertRaises(loader.InputError):
            decode(creature(triggers=[{"event": "SELF_DIES", "program": prog}]))
        card = decode(dict(id="sample",name="Sample",kind="ARTIFACT",mana="{2}",
                           activations=[dict(mana="{0}",program=prog)]))
        self.assertEqual(card.activations[0].program.commands[0].group.controller.name, "OWN")

    def test_cumulative_batch_and_cases(self):
        enums = SimpleNamespace(CardType=ENUMS.CardType, ManaType=ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "ELF SOLDIER GOBLIN"))
        ids = [card.id for card in loader.load_cards((BATCHES / "continuous_lab_01.json",), make_rules(), enums)]
        self.assertEqual(len(ids), 31)
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1, 114)]
        previous, before, manifest, expected = stage_manifest(BATCHES.parents[1], live, plan=C22_PLAN)
        self.assertEqual((len(before), len(expected)), (303, 334))
        self.assertEqual(expected[:303], before)
        self.assertEqual(manifest["batches"][:7], previous["batches"])
        case_path = BATCHES / "continuous_lab_01_cases.json"
        used = {slot["id"] for case in json.loads(case_path.read_text())["cases"] for slot in case["cards"]}
        lookup = [{"id": key, "native_id": i} for i, key in enumerate(sorted(set(ids) | used), 1)]
        _, report = generate_cases([case_path], lookup, ids, require_coverage=True)
        self.assertEqual(len(report["cases"]), 38)
        self.assertEqual(report["unexercised_overlay_ids"], [])


if __name__ == "__main__":
    unittest.main()
