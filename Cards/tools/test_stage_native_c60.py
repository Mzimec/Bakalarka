"""Repeatable ordinary ability indexing and noncreature tokens."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.neural_tables import table
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/'native'
FIXTURE=NATIVE.parent/'tools/catalog_compiler/probe/c60_primitives.json'

class C60Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())['cards']
        self.enums=native_enums(NATIVE)
    def decode(self,row,version=9):
        return decode_card(row,'C60',ir,self.enums,version=version)
    def test_multiple_abilities(self):
        card=self.decode(self.rows[0])
        self.assertEqual(len(card.activations),2)
        self.assertNotEqual(card.activations[0].program.key,card.activations[1].program.key)
        cpp=compile_card(card)
        self.assertIn('Op::gain_life',cpp)
        self.assertIn('Op::draw',cpp)
        with self.assertRaises(ValueError):self.decode(self.rows[0],8)
        row=deepcopy(self.rows[0]);row['activations']*=5
        with self.assertRaises(ValueError):self.decode(row)
    def test_artifact_token(self):
        row=self.rows[1]
        cpp=compile_card(self.decode(row))
        for expected in ('Effect::permanent','.artifact = true','.token = true','SacrificeKind::self','Subtype::food','.printed_color_mask = 32'):
            self.assertIn(expected,cpp)
        row=deepcopy(row);row['power']=1
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[1]);row['activations'][0]['program']['commands']=[{'op':'SCRY','amount':1}]
        with self.assertRaisesRegex(ValueError,'synchronous'):compile_card(self.decode(row))
    def test_neural_recipe_indices(self):
        generated,summary=compile_catalog(NATIVE,[FIXTURE])
        ids={r['id']:r['native_id'] for r in summary['appended']}
        expected={(ids['c60_probe_multi'],1),(ids['c60_probe_multi_artifact'],1),(ids['c60_probe_multi_artifact'],2)}
        for schema in (2,3,4):
            rows=table(generated['entity_catalog.inc'],f'extra_activation_v{schema}')
            self.assertTrue(expected.issubset({tuple(r[:2]) for r in rows}))
            extra=next(r[2] for r in rows if r[:2]==[ids['c60_probe_multi'],1])
            first=table(generated['entity_catalog.inc'],f'activation_v{schema}')[ids['c60_probe_multi']]
            self.assertNotEqual(first[1],extra[1])
            self.assertNotEqual(first[4],extra[4])
            self.assertFalse(table(generated['entity_catalog.inc'],f'spell_v{schema}')[ids['c60_probe_supply']])
        rows=table(generated['encoder_catalog.inc'],'extra_activation_pooled')
        self.assertTrue(expected.issubset({tuple(r[:2]) for r in rows}))
