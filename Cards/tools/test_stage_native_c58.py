"""Pure scalar operands share count queries and preserve fail-closed decoding."""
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
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c58_primitives.json'

class C58Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C58',ir,self.enums,version=9)
    def test_scalars_lower(self):
        for row in self.rows:
            rule=self.decode(row)
            self.assertIn('inline constexpr ScalarExpr',compile_card(rule))
        self.assertIn('.multiplier = 2',compile_card(self.decode(self.rows[0])))
        self.assertIn('.excluded_types = event_land',compile_card(self.decode(self.rows[1])))
        self.assertIn('.attacking = true',compile_card(self.decode(self.rows[4])))
    def test_bad_scalars(self):
        for operand in ({'count':{'zone':'HAND'}},{'count':{'zone':'EXILE','combat_status':['ATTACKING']}},
                        {'multiply':[17,{'count':{}}]},{'count':{'not_a_filter':True}},
                        {'count':{'controller':'OWN','relation':'ANY'}},{'target_stat':'POWER'},
                        {'source_stat':'POWER'},{'if':{'creature_died_this_turn':True},'then':-1,'else':1},
                        {'counter_count':{'recipient':'SELF','counter_type':'CHARGE'}}):
            r=deepcopy(self.rows[0]);r['program']['commands'][0]['amount']=operand
            with self.subTest(operand=operand),self.assertRaises(ValueError):self.decode(r)
    def test_no_choice_or_optional_binding(self):
        r=deepcopy(self.rows[3]);r['program']['target_optional']=True
        with self.assertRaises(ValueError):self.decode(r)
    def test_neural_catalog(self):
        generated, summary=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(summary['id_order']=='passed')
        self.assertEqual(len(summary['appended']),len(self.rows))
        self.assertIn('ScalarExpr',generated['rule_definitions.inc'])
