"""Hybrid payments, turn history and composable activation regressions."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import mana_forms, compile_card, needs_choice_template
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/'native'
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c52_primitives.json'

class C52Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C52',ir,self.enums,version=9)
    def test_hybrid_cartesian_product(self):
        forms=mana_forms('{W/U}{W/U}',ir.ManaType.WHITE)
        self.assertEqual([f.colored[:2] for f in forms],[(2,0),(1,1),(0,2)])
        forms=mana_forms('{2/W}{U}',ir.ManaType.WHITE)
        self.assertEqual([(f.generic,f.colored[:2]) for f in forms],[(2,(0,1)),(0,(1,1))])
        for bad in ('{W/W}','{W/P}','{W/U}{X}','{W/U}'*6):
            with self.subTest(bad=bad), self.assertRaises(ValueError):mana_forms(bad,ir.ManaType.WHITE)
        self.assertFalse(needs_choice_template(self.decode(self.rows[0])))
    def test_reusable_primitives(self):
        for row in self.rows:
            with self.subTest(id=row['id']):self.assertTrue(compile_card(self.decode(row)))
        a=self.decode(self.rows[3]).activations[0]
        self.assertEqual((a.sorcery,a.tap,a.life_cost,len(a.program.commands)),(True,True,1,3))
        self.assertTrue(self.decode(self.rows[4]).activations[0].exile_self)
        self.assertEqual(self.decode(self.rows[1]).triggers[0].filter.occurrence,2)
    def test_unsupported_compositions_fail_closed(self):
        row=deepcopy(self.rows[3]);row['activations'][0]['program']['commands'].insert(0,{'op':'DAMAGE','amount':2})
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[4]);row['activations'][0].pop('active_zones')
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[1]);row['triggers'][0]['filter']['occurrence_this_turn']=1023
        with self.assertRaises(ValueError):self.decode(row)
    def test_neural_catalog(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertTrue(report['neural_ready'])
        self.assertEqual(report['id_order'],'passed')
