"""Bounded object results resolve to one checked selection descriptor."""
import copy
import json
from pathlib import Path
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE = Path(__file__).resolve().parents[1] / "native"
FIXTURE = NATIVE.parent / "tools/catalog_compiler/probe/c63_primitives.json"

class C63Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
        self.enums=native_enums(NATIVE)

    def decode(self,row):
        return decode_card(row,"C63",ir,self.enums,version=9)

    def test_composition(self):
        for row in self.rows:
            source=compile_card(self.decode(row))
            self.assertIn(".look_count = 3",source)
        self.assertIn(".destination = Zone::library",compile_card(self.decode(self.rows[1])))
        self.assertIn(".remaining_bottom_random = true",compile_card(self.decode(self.rows[2])))
        self.assertIn(".reveal = true",compile_card(self.decode(self.rows[2])))

    def test_direct_and_named_equal(self):
        original=self.rows[0]
        direct=copy.deepcopy(original)
        direct["program"]["commands"]=[{"op":"SELECT_LIBRARY_PREFIX","look_count":3,"minimum_count":2,"maximum_count":2,
                                         "destination":"HAND","remaining_destination":"GRAVEYARD"}]
        self.assertEqual(self.decode(original),self.decode(direct))

    def test_unsafe_pipeline_fails_closed(self):
        for i,changes in [(0,{"amount":9}),(1,{"source":"OTHER"}),(1,{"store_result":"VIEW"}),
                          (1,{"allow_fewer_if_unavailable":False}),(2,{"recipient":"VIEW"}),
                          (3,{"recipient":{"op":"DIFFERENCE","values":["CHOSEN","VIEW"]}})]:
            row=copy.deepcopy(self.rows[0])
            row["program"]["commands"][i].update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.decode(row)
        row=copy.deepcopy(self.rows[2])
        row["program"]["commands"][-1]["order"]="CONTROLLER_CHOICE"
        with self.assertRaises(ValueError):self.decode(row)

    def test_all_tables(self):
        files,summary=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(len(files),5)
        self.assertEqual(len(summary["appended"]),3)
        self.assertTrue(summary["neural_ready"])
        self.assertTrue(summary["model_dimensions_unchanged"])
