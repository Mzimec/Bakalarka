"""Legendary characteristics are not discarded while normalizing definitions."""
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
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c55_primitives.json'

class C55Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C55',ir,self.enums,version=9)
    def test_explicit_supertype_and_canonical_form(self):
        rule=self.decode(self.rows[0])
        self.assertTrue(rule.legendary)
        self.assertIn('.legendary = true',compile_card(rule))
        row=deepcopy(self.rows[0]);row.pop('supertypes');row['legendary']=True
        self.assertEqual(self.decode(row),rule)
    def test_reject_other_supertypes_and_conflicting_alias(self):
        for extra in ({'supertypes':['LEGENDARY','SNOW']},{'legendary':False},{'supertypes':['SNOW']}):
            row=dict(self.rows[0],**extra)
            with self.subTest(extra=extra),self.assertRaises(ValueError):self.decode(row)
    def test_single_phase_subscription_and_source_move(self):
        r=self.decode(self.rows[3])
        self.assertEqual([t.filter.controller.name for t in r.triggers],["ANY","OPPOSING"])
        self.assertIn("Relation::any",compile_card(r))
        self.assertEqual(self.decode(self.rows[4]).triggers[0].program.commands[0].op.name,"SACRIFICE_SOURCE")
        combined=self.decode(self.rows[5])
        self.assertEqual([t.event.name for t in combined.triggers],["SELF_ENTERS","ATTACKS"])
        row=deepcopy(self.rows[3]);row["triggers"][0]["filter"]["kind"]="CREATURE"
        with self.assertRaises(ValueError):self.decode(row)
    def test_neural_catalog_appends_only(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertTrue(report['neural_ready'])
        self.assertEqual(report['id_order'],'passed')
