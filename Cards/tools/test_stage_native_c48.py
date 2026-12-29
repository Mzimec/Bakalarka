"""Shared library partition, fixed player discard, and shuffle operations."""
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
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/library_primitives.json"
ENUMS=native_enums(NATIVE)

class LibraryPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
    def decode(self,row):
        return decode_card(row,"test",ir,ENUMS,version=9)
    def test_choice_program(self):
        for row in self.rows[1:4]:
            card=self.decode(row)
            self.assertIn("Effect::program",compile_card(card))
            self.assertEqual(classify(card)[0],"composed_spell")
        self.assertIn("Op::surveil",compile_card(self.decode(self.rows[0])))
        self.assertIs(self.decode(self.rows[2]).program.commands[1].player,ir.PlayerRecipient.CONTROLLER)
    def test_reject_unsupported_choice_shapes(self):
        for row,change in ((self.rows[1],{"op":"SURVEIL","amount":5}),(self.rows[3],{"op":"DISCARD","amount":2,"recipient":"ALL_PLAYERS"}),
                           (self.rows[4],{"op":"SHUFFLE_LIBRARY","recipient":"OPPONENT"})):
            r=deepcopy(row);r["program"]["commands"]=[change]
            with self.subTest(change=change),self.assertRaises(ValueError):self.decode(r)
        r=deepcopy(self.rows[0]);r["triggers"][0]["program"]["commands"].append({"op":"DRAW","amount":1})
        with self.assertRaises(ValueError):self.decode(r)
    def test_fixture_compile(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertEqual(report["staged_count"],118)

if __name__=="__main__":unittest.main()
