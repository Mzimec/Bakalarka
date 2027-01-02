"""One native activation index space, with separate semantic mana recipes."""
import json
from pathlib import Path
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import NeuralCompiler, SCHEMAS, kind
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

TOOLS = Path(__file__).resolve().parent
NATIVE = TOOLS.parent / 'native'
FIXTURE = TOOLS / 'rules_ir/fixtures/r1j_events.json'


class MixedAbilitiesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums = native_enums(NATIVE)
        cls.raw = [c for c in json.loads(FIXTURE.read_text())['cards'] if c['id'].startswith('r1r_')]
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / 'mixed.json'
        path.write_text(json.dumps({'schema_version': 9, 'cards': cls.raw}))
        cls.generated, cls.report = compile_catalog(NATIVE, [path])
        cls.compiler = NeuralCompiler(cls.generated)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def decode(self, raw):
        return decode_card(raw, 'mixed', ir, self.enums, version=9)

    def test_native_ordinary_first_and_explicit_nonproducer(self):
        for raw in self.raw:
            with self.subTest(id=raw['id']):
                card = self.decode(raw)
                code = compile_card(card)
                self.assertEqual(len(card.activations), 1)
                self.assertEqual(len(card.mana_abilities), len(raw.get('mana_abilities', ())))
                self.assertEqual('.no_intrinsic_land_mana = true' in code,
                                 raw['kind']=='LAND' and not card.mana_abilities)

    def test_mana_recipes_are_compact_and_ordinary_present(self):
        for raw in self.raw:
            identity = self.compiler.ids[raw['name']]
            for schema in SCHEMAS:
                recipes = self.compiler.base[f'mana_v{schema}'][identity]
                self.assertEqual(len(recipes), len(raw.get('mana_abilities', ())))
                self.assertTrue(all(r[0] for r in recipes))
                self.assertTrue(self.compiler.base[f'activation_v{schema}'][identity][0])
                printed = self.compiler.pool.decode(self.compiler.base[f'cards_v{schema}'][identity][1][0])
                self.assertEqual(sum(kind(row)=='add_mana' for row in printed), len(recipes))
                self.assertTrue(any(kind(row)=='gain_life' for row in printed))
            for schema in (3,4):
                for profile in self.compiler.base[f'profiles_{schema}'][identity]:
                    a,b=profile[0]
                    abilities=self.compiler.base['live_abilities'][a:b]
                    first=1 if raw["kind"]=="LAND" else 2
                    flags=[r[3] for r in abilities if r[3]>=first]
                    self.assertEqual(len(flags),len(set(flags)))
                    self.assertIn(first,flags)
                    self.assertEqual([r[3] for r in abilities if r[4]==16 and r[7]],
                                     [first<<(i+1) for i in range(len(raw.get("mana_abilities",())))])

    def test_basic_alias_exact_not_a_new_implicit_mana_source(self):
        raw=dict(id='basic_test',name='Basic Test',kind='LAND',mana='',
                 supertypes=['BASIC'],subtypes=['ISLAND'],mana_abilities=[dict(color='BLUE',amount=1)])
        self.assertTrue(self.decode(raw).basic_land)
        self.assertRaises(ValueError,self.decode,dict(raw,mana_abilities=[dict(color='RED',amount=1)]))
        self.assertRaises(ValueError,self.decode,dict(raw,activations=self.raw[0]['activations']))

    def test_marked_mana_and_ordinary_partition_without_dropping_cost(self):
        marked = dict(mana_ability=True,cost=dict(tap=True),
                      program=dict(commands=[dict(op='ADD_MANA',color='U',amount=1)]))
        raw=dict(self.raw[0],activations=[marked,*self.raw[0]['activations']])
        card=self.decode(raw)
        self.assertEqual(len(card.activations),1)
        self.assertEqual([m.color.name for m in card.mana_abilities],['BLUE'])
        invalid=dict(marked,cost=dict(tap=True,mana='{1}'))
        self.assertRaises(ValueError,self.decode,dict(raw,activations=[invalid,*self.raw[0]['activations']]))


if __name__ == '__main__':
    unittest.main()
