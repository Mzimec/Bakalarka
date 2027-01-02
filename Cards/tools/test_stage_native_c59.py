"""Named scalar captures are lexical, sequential, and synchronous."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from dataclasses import replace
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/'native'
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c59_primitives.json'

class C59Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C59',ir,self.enums,version=9)
    def test_lowering(self):
        for row in (*self.rows[:3],self.rows[4]):
            cpp=compile_card(self.decode(row))
            self.assertIn('Op::store_scalar',cpp)
            self.assertIn('.result_slot = 0',cpp)
            self.assertIn('ScalarKind::result',cpp)
        self.assertIn('Op::creature_deals_damage, 2',compile_card(self.decode(self.rows[3])))
    def test_invalid_result(self):
        for change in ('before','duplicate','unused','choice','target','unknown','conditional_store','unsupported_store'):
            row=deepcopy(self.rows[0])
            p=row['program'];c=p['commands']
            if change=='before': c[0],c[2]=c[2],c[0]
            if change=='duplicate': c.insert(1,deepcopy(c[0]))
            if change=='unused': c[2]['amount']=1
            if change=='choice': c.insert(1,{'op':'SCRY','amount':1})
            if change=='target':p['target']='CREATURE';p['target_optional']=True
            if change=='unknown':c[2]['amount']={'op':'RESULT','result':'MISSING'}
            if change=='conditional_store':c[0]['condition']={'op':'COUNT','zone':'BATTLEFIELD','relation':'OWN','comparison':'AT_LEAST','value':1}
            if change=='unsupported_store':c[0]['op']='DRAW'
            with self.subTest(change=change),self.assertRaises(ValueError):self.decode(row)
    def test_lowering_checks_direct_ir(self):
        r=self.decode(self.rows[0])
        with self.assertRaises(ValueError):compile_card(replace(r,program=replace(r.program,commands=tuple(reversed(r.program.commands)))))
    def test_event_and_implicit_opponent_aliases(self):
        for set_name,key,recipient in (("fdn","scrawling_crawler",ir.PlayerRecipient.OPPONENT),("fdn","massacre_wurm",ir.PlayerRecipient.OPPONENT)):
            rows=json.loads((NATIVE.parent/'tools/catalog_batches/set_catalogs'/f'{set_name}.json').read_text(encoding="utf-8-sig"))["cards"]
            rule=self.decode(next(r for r in rows if r["id"]==key))
            self.assertIs(rule.triggers[-1].program.commands[0].player,recipient)
        rows=json.loads((NATIVE.parent/'tools/catalog_batches/set_catalogs/blb.json').read_text(encoding="utf-8-sig"))["cards"]
        rule=self.decode(next(r for r in rows if r["id"]=="kindlespark_duo"))
        self.assertIs(rule.activations[0].program.target,ir.Target.PLAYER)
        self.assertIs(rule.activations[0].program.target_relation,ir.RecipientController.OPPOSING)
    def test_neural_catalog(self):
        generated, summary=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(len(summary['appended']),len(self.rows))
        self.assertEqual(summary['id_order'],'passed')
        self.assertIn('ScalarKind::result',generated['rule_definitions.inc'])
