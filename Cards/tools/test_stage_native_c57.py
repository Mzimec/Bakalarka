"""Zero-or-one bindings and exact named pair lowering."""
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
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c57_primitives.json'

class C57Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C57',ir,self.enums,version=9)
    def test_optional_spell_trigger_activation(self):
        rules=[self.decode(r) for r in self.rows]
        self.assertTrue(rules[0].triggers[0].program.target_optional)
        self.assertTrue(rules[1].program.target_optional)
        self.assertTrue(rules[2].activations[0].program.target_optional)
        self.assertTrue(rules[3].program.target_optional)
        for rule in rules[:4]: self.assertIn('spec.optional = true',compile_card(rule))
    def test_optional_cardinality_fails_closed(self):
        for delta in ({'target_optional':True},{'min_targets':0,'max_targets':1},
                      {'target_range':[0,1]}, {'target_count':{'min':False,'max':1}},
                      {'target_count':{'min':0,'max':2}}):
            r=deepcopy(self.rows[1]);r['program'].update(delta)
            with self.subTest(delta=delta),self.assertRaises(ValueError):self.decode(r)
        r=deepcopy(self.rows[1]);r['program']['commands']=[{'op':'DRAW','amount':1}]
        with self.assertRaises(ValueError):self.decode(r)
    def test_named_pair_no_ignored_operands(self):
        rule=self.decode(self.rows[4])
        self.assertEqual(rule.program.commands[0].op,ir.Op.CREATURE_DEALS_DAMAGE)
        self.assertEqual(rule.program.second_target,ir.Target.CREATURE)
        for change in ({'source':'victim'},{'amount':2},{'condition':{'op':'RESULT_TRUE','result':'foo'}}):
            r=deepcopy(self.rows[4]);r['program']['commands'][0].update(change)
            with self.assertRaises(ValueError):self.decode(r)
    def test_full_catalog(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report['staged_count'],report['existing_count']+len(self.rows))
        self.assertTrue(report['neural_ready'])
        self.assertTrue(report['model_dimensions_unchanged'])
