"""Intrinsics reuse count queries, predicates, replacements and existing casts."""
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
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c53_primitives.json'

class C53Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C53',ir,self.enums,version=9)
    def test_ir(self):
        d=self.decode(self.rows[0]).cast_discounts[0]
        self.assertEqual([q.zone.name for q in d.selectors],['GRAVEYARD','EXILE'])
        self.assertTrue(self.decode(self.rows[1]).cast_discounts[0].sum_power)
        e=self.decode(self.rows[2]).entry_rules[0]
        self.assertEqual(e.plus_counters,2)
        self.assertEqual(e.condition.field.name,'OPPONENT_LOST_LIFE')
        self.assertEqual(self.decode(self.rows[3]).entry_rules[0].plus_counters,3)
        self.assertEqual(set(c.name for c in self.decode(self.rows[5]).printed_colors),{'BLUE','RED'})
        self.assertEqual(len(self.decode(self.rows[8]).triggers[0].program.commands),2)
        self.assertEqual(self.decode(self.rows[10]).triggers[0].filter.occurrence,2)
        for row in self.rows:
            if row['id']=='c53_probe_token_spell':continue # linked by registry
            with self.subTest(id=row['id']):self.assertTrue(compile_card(self.decode(row)))
    def test_reject_unsupported(self):
        row=deepcopy(self.rows[0]);row['cost_modifiers'][0]['generic']['value']['filter']['max_power']=3
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[2]);row['replacement_effects'][0]['commands'][0]['counter']='REVIVAL'
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[3]);row['entry_modifiers'][0]['condition']={'attacked_this_turn':True}
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[8]);row['triggers'][0]['program']['commands'].append({'op':'UNTAP'})
        with self.assertRaises(ValueError):self.decode(row)
    def test_neural_catalog(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertTrue(report['neural_ready'])
        self.assertEqual(report['id_order'],'passed')
