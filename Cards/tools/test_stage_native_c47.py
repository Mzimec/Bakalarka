"""Shared target kinds, primitive tap/untap, counter groups and zone movement."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/"native"
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/target_primitives.json"
ENUMS=native_enums(NATIVE)

class TargetPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
    def decode(self,row):
        return decode_card(row,"test",ir,ENUMS,version=9)

    def test_type_filter_applies_to_original_target(self):
        p=self.decode(self.rows[0]).program
        self.assertEqual(p.target,ir.Target.BATTLEFIELD_PERMANENT)
        self.assertEqual([k.name for k in p.target_excluded_kinds],["LAND"])
        self.assertIn("event_land",compile_card(self.decode(self.rows[0])))
        p=self.decode(self.rows[1]).program
        self.assertIs(p.target_relation,ir.RecipientController.OWN)
        self.assertEqual([k.name for k in p.target_kinds],["CREATURE"])
        self.assertEqual(p.commands[0].op,ir.Op.RETURN_TO_HAND)

    def test_group_counter_and_untap(self):
        card=self.decode(self.rows[3])
        self.assertEqual([c.op for c in card.program.commands],[ir.Op.COUNTER_GROUP,ir.Op.UNTAP_GROUP])
        self.assertIs(card.program.commands[0].group.controller,ir.RecipientController.OWN)
        self.assertIn("Op::untap_group",compile_card(card))
        self.assertEqual(classify(card)[0],"composed_spell")

    def test_reject_unknown_or_contradictory_types_and_recipients(self):
        for f in ({"kinds":["PLANESWALKER"]},{"kinds":["LAND"],"excluded_kinds":["LAND"]},{"kinds":["CREATURE"],"exclude_self":True}):
            row=deepcopy(self.rows[0]);row["program"]["target_filter"]=f
            with self.subTest(f=f),self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[2]);row["program"]["commands"][0]["recipient"]="SELF"
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[5]);row["triggers"][0]["program"]["commands"][0]["recipient"]={"op":"RESULT"}
        with self.assertRaises(ValueError):self.decode(row)

    def test_fixture_compile(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertEqual(report["staged_count"],119)

if __name__=="__main__":unittest.main()
