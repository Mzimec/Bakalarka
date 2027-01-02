"""Fixed token batches may schedule one independent, next-end-step command."""
import copy
import json
from pathlib import Path
import unittest
from catalog_compiler import ir
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE = Path(__file__).resolve().parents[1] / "native"
FIXTURE = NATIVE.parent / "tools/catalog_compiler/probe/c65_primitives.json"

class C65Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
        self.enums=native_enums(NATIVE)

    def decode(self,row):
        return decode_card(row,"C65",ir,self.enums,version=9)

    def test_keyword_is_delayed_creation(self):
        row=copy.deepcopy(self.rows[0])
        canonical=copy.deepcopy(row)
        canonical["triggers"][0]["program"]["commands"][0]["token"]="token_red_warrior_1_1"
        row.pop("triggers")
        row["mobilize"]=2
        self.assertEqual(self.decode(row),self.decode(canonical))

    def test_unsupported_shapes_fail_closed(self):
        for changes in ({"amount":9},{"delay":{"event":"CLEANUP","op":"SACRIFICE"}},
                        {"delay":{"event":"NEXT_END_STEP","op":"DESTROY"}},{"token":""}):
            row=copy.deepcopy(self.rows[0])
            row["triggers"][0]["program"]["commands"][0].update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.decode(row)
        row=copy.deepcopy(self.rows[0])
        row["triggers"][0].pop("binding")
        with self.assertRaises(ValueError): self.decode(row)

    def test_all_tables(self):
        files,summary=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(len(files),5)
        self.assertEqual(len(summary["appended"]),5)
        self.assertIn("DelayedAction::sacrifice",files["rule_definitions.inc"])
        self.assertIn("DelayedAction::exile",files["rule_definitions.inc"])
        self.assertTrue(summary["neural_ready"])
        self.assertTrue(summary["model_dimensions_unchanged"])

    def test_friendly_death_partition(self):
        row=copy.deepcopy(self.rows[0])
        row["triggers"]=[{"event":"CONTROLLER_CREATURE_DIES","program":{"commands":[{"op":"GAIN_LIFE","amount":1}]}}]
        card=self.decode(row)
        self.assertEqual([t.event for t in card.triggers],[ir.Event.SELF_DIES,ir.Event.OTHER_OWN_CREATURE_DIES])
