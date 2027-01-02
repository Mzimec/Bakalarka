"""Shared target filters, exact alias normalization and creature return."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/'native'
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c56_primitives.json'

class C56Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C56',ir,self.enums,version=9)
    def test_return_and_shared_filters(self):
        rule=self.decode(self.rows[0])
        self.assertEqual(rule.program.target_maximum_mana_value,2)
        self.assertEqual([s.name for s in rule.program.target_any_subtypes],['SOLDIER','CAT'])
        native=compile_card(rule)
        self.assertIn('Zone::battlefield',native)
        self.assertIn('CardTargetFilter',native)
        self.assertIn('.maximum_mana_value = 2',native)
        self.assertIn('Subtype::bird',native)
    def test_reject_ambiguous_or_incomplete_filter(self):
        for delta in ({'min_mana_value':3},{'maximum_mana_value':3},{'max_mana_value':{'value':2}},
                      {'permanent':True},{'exclude_self':True}):
            row=deepcopy(self.rows[0]);row['program']['target_filter'].update(delta)
            with self.subTest(delta=delta),self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[0]);row['program']['target_filter']={'kind':'ENCHANTMENT'}
        with self.assertRaises(ValueError):self.decode(row)
    def test_source_and_combat_filters(self):
        a=self.decode(self.rows[1]).triggers[0].program
        self.assertTrue(a.target_exclude_source)
        self.assertTrue(self.decode(self.rows[2]).program.target_attacking_or_blocking)
        self.assertEqual(self.decode(self.rows[3]).program.target_maximum_mana_value,2)
        self.assertEqual(len(self.decode(self.rows[4]).program.target_kinds),3)
    def test_full_catalog(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['neural_ready'])
        self.assertTrue(report['model_dimensions_unchanged'])
