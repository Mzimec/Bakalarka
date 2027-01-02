"""Shared event frequency and terminal ability continuation regression."""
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
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c54_primitives.json'

class C54Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C54',ir,self.enums,version=9)
    def test_frequency_is_per_trigger_not_occurrence_filter(self):
        triggers=self.decode(self.rows[0]).triggers
        self.assertEqual(len(triggers),2)
        self.assertTrue(all(t.once_per_turn and not t.filter.occurrence for t in triggers))
        d=deepcopy(self.rows[0]);d['triggers'][0].pop('frequency')
        d['triggers'][0]['filter']['first_time_each_turn']=True
        self.assertTrue(self.decode(d).triggers[0].once_per_turn)
    def test_reject_frequency_and_nonterminal_choice(self):
        d=deepcopy(self.rows[0]);d['triggers'][0]['frequency']='ONCE_PER_GAME'
        with self.assertRaises(ValueError):self.decode(d)
        d=deepcopy(self.rows[6]);d['triggers'][0]['program']['commands'].append({'op':'DRAW','amount':1})
        with self.assertRaises(ValueError):self.decode(d)
    def test_shared_lowering_and_neural_catalog(self):
        for row in self.rows:
            with self.subTest(id=row['id']):self.assertTrue(compile_card(self.decode(row)))
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertTrue(report['neural_ready'])
        self.assertEqual(report['id_order'],'passed')
