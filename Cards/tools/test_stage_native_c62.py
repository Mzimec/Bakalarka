"""Bounded library selection, strict composition and semantic table generation."""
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
FIXTURE = NATIVE.parent / "tools/catalog_compiler/probe/c62_primitives.json"

class C62Tests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(FIXTURE.read_text())["cards"]
        self.enums = native_enums(NATIVE)

    def decode(self, row):
        return decode_card(row, "C62", ir, self.enums, version=9)

    def test_shared_lowering(self):
        for row in self.rows:
            source = compile_card(self.decode(row))
            self.assertIn("Op::search_library", source)
            self.assertIn("LibrarySearch", source)
        self.assertIn(".maximum = 2", compile_card(self.decode(self.rows[0])))
        self.assertIn(".optional = true", compile_card(self.decode(self.rows[1])))

    def test_reject_unsupported_search(self):
        for changes in ({"shuffle": False}, {"store": "found"}, {"minimum_count": 3},
                        {"filter":{"kind":"CREATURE"}}, {"filter":{"kind":[]}},
                        {"filter":{"kind":[{}]}}, {"maximum_count":9}):
            row=copy.deepcopy(self.rows[0])
            row["program"]["commands"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.decode(row)
        row=copy.deepcopy(self.rows[1])
        row["triggers"][0]["program"]["commands"][1].pop("condition")
        with self.assertRaises(ValueError): self.decode(row)

    def test_all_tables(self):
        files, summary=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(len(files),5)
        self.assertEqual(len(summary["appended"]),3)
        self.assertTrue(summary["neural_ready"])
        self.assertTrue(summary["model_dimensions_unchanged"])
