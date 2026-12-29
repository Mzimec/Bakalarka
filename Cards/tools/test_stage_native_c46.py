"""Shared predicate normalization, strictness, and native/semantic lowering."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card, decode_predicate
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/"native"
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/predicate_primitives.json"
ENUMS=native_enums(NATIVE)

class PredicateTests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]

    def decode(self,row):
        return decode_card(row,"test",ir,ENUMS,version=9)

    def test_intervening_if_lowered(self):
        card=self.decode(self.rows[0])
        t,=card.triggers
        self.assertIs(t.condition.field,ir.PredicateField.CARD_COUNT)
        self.assertTrue(t.condition.count.exclude_source)
        self.assertIn(".exclude_source = true",compile_card(card))
        self.assertEqual(classify(card)[0],"composed_permanent")

    def test_nested_and_count_command(self):
        for row in self.rows[1:]:
            card=self.decode(row)
            self.assertIn(".condition =",compile_card(card))
            self.assertEqual(classify(card)[0],"composed_spell")
        self.assertIs(self.decode(self.rows[2]).program.commands[0].condition.op,ir.PredicateOp.ALL)

    def test_reject_unsupported_query(self):
        for value in ({"controls":{"kind":"CREATURE","minimum_count":1,"unknown":True}},
                      {"op":"COUNT","zone":"GRAVEYARD","relation":"OWN","filter":{"minimum_power":3},"comparison":"AT_LEAST","value":1},
                      {"controls":{"kind":"CREATURE","minimum_count":1,"exclude_source":True}},
                      {"controls":{"subtype":"CHOSEN_CREATURE_TYPE","minimum_count":1}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode_predicate(value,"test",ir,enums=ENUMS)

    def test_full_fixture(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertEqual(report["staged_count"],116)

if __name__=="__main__":unittest.main()
