"""Fixed consumable mana sources and their per-choice neural recipes."""
import json
from copy import deepcopy
from pathlib import Path
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.neural_tables import table
from catalog_input import decode_card, normalize_card_syntax
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/'native'
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c61_primitives.json'

class C61Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,'C61',ir,self.enums,version=9)
    def test_consumable_alternatives(self):
        row=deepcopy(self.rows[0]);del row['mana_abilities']
        for cost in ({'tap':True,'sacrifice_self':True},{'tap':True,'sacrifice':True}):
            row['activations']=[{'cost':cost,'mana_ability':True,'program':{'commands':[{
                'op':'ADD_MANA','amount':1,'colors':['U','R'],'choose_color':True}]}}]
            self.assertEqual(self.decode(row),self.decode(self.rows[0]))
        bad=deepcopy(row);del bad['activations'][0]['program']['commands'][0]['choose_color']
        self.assertEqual(normalize_card_syntax(bad)[0],bad)
        cpp=compile_card(self.decode(row))
        self.assertEqual(cpp.count('SacrificeKind::self'),2)
    def test_fixed_multiunit(self):
        row=deepcopy(self.rows[3]);del row['mana_abilities']
        row['activations']=[{'cost':{'tap':True},'mana_ability':True,'program':{'commands':[
            {'op':'ADD_MANA','amount':2,'color':'RED'}]}}]
        self.assertEqual(self.decode(row),self.decode(self.rows[3]))
        self.assertIn('Color::red, 2',compile_card(self.decode(row)))
    def test_neural_recipe(self):
        generated,summary=compile_catalog(NATIVE,[FIXTURE])
        ids={r['id']:r['native_id'] for r in summary['appended']}
        token=ids['c61_probe_mana_token']
        for schema in (2,3,4):
            recipes=table(generated['entity_catalog.inc'],f'mana_v{schema}')[token]
            self.assertEqual(len(recipes),2)
            self.assertNotEqual(recipes[0][1],recipes[1][1])
            self.assertTrue(all(r[2][1]>r[2][0] for r in recipes))
            self.assertFalse(table(generated['entity_catalog.inc'],f'spell_v{schema}')[token])
            self.assertEqual(len(table(generated['entity_catalog.inc'],f'mana_v{schema}')[ids['c61_probe_double_mana']]),1)
