"""Shared static modifier dialect and recipient selection."""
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
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/static_primitives.json"
ENUMS=native_enums(NATIVE)

class StaticPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
    def decode(self,row):
        return decode_card(row,"test",ir,ENUMS,version=9)
    def test_selectors_and_conditions(self):
        for row in self.rows:
            card=self.decode(row)
            self.assertEqual(classify(card)[0],"composed_permanent")
            self.assertIn("StaticRule",compile_card(card))
        union=self.decode(self.rows[0]).continuous[0]
        self.assertEqual([s.name for s in union.any_subtypes],["CAT","DOG"])
        self.assertIs(union.recipient,ir.StaticRecipient.OWN_CREATURES)
        self.assertIs(self.decode(self.rows[3]).continuous[0].recipient,ir.StaticRecipient.ALL_OTHER_CREATURES)
    def test_no_lossy_decoding(self):
        for bad in ({"stat":"KEYWORDS","remove":["flying"]},{"stat":"POWER","amount":{"op":"COUNT"}},
                    {"stat":"BASE_POWER","value":2}):
            row=deepcopy(self.rows[0]);row["continuous"][0]["modifiers"].append(bad)
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[1]);row["continuous"][0]["condition"]={"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{"minimum_power":2},"comparison":"AT_LEAST","value":1}
        with self.assertRaises(ValueError):self.decode(row)
    def test_fixture_compile(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report["staged_count"],117)
        self.assertTrue(report["model_dimensions_unchanged"])

if __name__=="__main__":unittest.main()
