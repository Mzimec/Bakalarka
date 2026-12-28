"""C37 regression checks for composed native mana and land recipes."""
import json
from pathlib import Path
import tempfile
import unittest
from math import log1p
from copy import deepcopy
from build_catalogs import read_catalogs, NAMED_ARRAYS, array_body
from catalog_compiler.neural_tables import NeuralCompiler,kind,SCHEMAS
from catalog_compiler.mana_projection import AMOUNT, ATTR_COLOR
from catalog_compiler.semantic_rows import CATEGORIES, DEPTH
from stage_native_catalog import compile_catalog, merge_screened, screen

TOOLS=Path(__file__).resolve().parent
NATIVE=TOOLS.parent/'native'
FIXTURE=TOOLS/'catalog_examples/c37_mana_neural.json'


class NativeManaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=read_catalogs(NATIVE/'generated')
        cls.generated,cls.report=compile_catalog(NATIVE,[FIXTURE])
        cls.p=NeuralCompiler(cls.generated)
        cls.first=cls.report['existing_count']+1
        cls.probes=json.loads(FIXTURE.read_text())['cards']

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def batch(self, entries,folder='source'):
        directory=self.root/folder
        directory.mkdir(exist_ok=True)
        path=directory/'batch.json'
        path.write_text(json.dumps({'schema_version':9,'cards':entries}))
        return path

    def test_exact_mana_action_order_and_amount(self):
        for index,card in enumerate(self.probes):
            identity=self.first+index
            for schema in SCHEMAS:
                recipes=self.p.base[f'mana_v{schema}'][identity]
                self.assertEqual(len(recipes),len(card['mana_abilities']))
                for recipe,mana in zip(recipes,card['mana_abilities']):
                    self.assertTrue(recipe[0])
                    for bundle in (recipe[1],recipe[4]):
                        data=[r for r in self.p.pool.decode(bundle) if kind(r)=='add_mana']
                        self.assertTrue(data)
                        for row in data:
                            self.assertEqual(row[AMOUNT],log1p(1))
                            self.assertEqual(row[ATTR_COLOR+CATEGORIES['color'].index(mana['color'])],log1p(1))

    def test_entry_amount_and_land_no_cast(self):
        for index in (0,1,2):
            identity=self.first+index
            for schema in SCHEMAS:
                self.assertEqual(self.p.base[f'spell_v{schema}'][identity],[])
                self.assertEqual(self.p.base[f'activation_v{schema}'][identity],[])
                triggers=self.p.base[f'cards_v{schema}'][identity][3]
                if index:
                    command,=self.p.pool.decode(triggers[0])
                    self.assertEqual(kind(command),'gain_life' if index==1 else 'draw')
                    self.assertEqual(command[AMOUNT],log1p(2))
                else:
                    self.assertEqual(triggers,[])
        gate=self.report['appended'][0]
        self.assertEqual(gate['projected_subtypes'],['GATE'])
        self.assertEqual(self.p.base['cards_v4'][self.first][0],0)
        self.assertEqual(self.p.base['card_templates'][self.first][0][28],1)

    def test_ability_groups_and_printed_mana(self):
        for index,card in enumerate(self.probes):
            i=self.first+index
            for schema in (0,1):
                printed=self.p.pool.decode(self.p.printed[schema][i])
                self.assertEqual(sum(kind(row)=='add_mana' for row in printed),len(card['mana_abilities']))
                if card.get('triggers'):
                    op='gain_life' if index==1 else 'draw'
                    amount,=[r[AMOUNT] for r in printed if kind(r)==op]
                    self.assertEqual(amount,log1p(2))
            for a,b in self.p.base['ability_groups'][i]:
                groups=[self.p.ability_pool.decode(m) for m in self.p.members[a:b]]
                self.assertEqual(sum(any(kind(r)=='add_mana' for r in group) for group in groups),len(card['mana_abilities']))
                if card.get('triggers'):
                    op='gain_life' if index==1 else 'draw'
                    amount,=[r[AMOUNT] for group in groups for r in group if kind(r)==op]
                    self.assertEqual(amount,log1p(2))

    def test_live_masks_and_existing_prefix(self):
        for index,card in enumerate(self.probes):
            identity=self.first+index
            for schema in (3,4):
                for profile in self.p.base[f'profiles_{schema}'][identity]:
                    a,b=profile[0]
                    abilities=self.p.base['live_abilities'][a:b]
                    mana=[r for r in abilities if r[4]==16 and r[7]]
                    mask0=1 if index!=3 else 2
                    self.assertEqual([r[3] for r in mana],[mask0<<j for j in range(len(card['mana_abilities']))])
                    printed=[r[3] for r in abilities if r[3]]
                    self.assertEqual(len(set(printed)),len(printed))
                    self.assertEqual(profile[1][0],len(card['mana_abilities']))
        for filename,arrays in NAMED_ARRAYS.items():
            for name in arrays:
                self.assertTrue(array_body(self.generated[filename],name).startswith(array_body(self.base[filename],name)),name)
        for name in ('semantic_entries','semantic_rows','semantic_bundles','semantic_members','live_abilities','profiles_3','profiles_4'):
            self.assertTrue(array_body(self.generated['entity_catalog.inc'],name).startswith(array_body(self.base['entity_catalog.inc'],name)),name)
        for name in ('ability_group_members','ability_semantic_entries','ability_semantic_rows','ability_semantic_bundles','ability_semantic_members'):
            self.assertTrue(array_body(self.generated['ability_bundles.inc'],name).startswith(array_body(self.base['ability_bundles.inc'],name)))

    def test_screened_reprints_retain_memberships(self):
        first=deepcopy(self.probes[1])
        alternate=deepcopy(first)
        alternate['mana']=''
        del alternate['enters_tapped']
        alternate['entry_modifiers']=[{'enters_tapped':True}]
        sources=[]
        for name,card in [('a',first),('b',alternate)]:
            out=self.root/name
            screen(NATIVE,self.batch([card],name+'-source'),out)
            sources.append(out/'selected_definitions.json')
        result=merge_screened(NATIVE,sources,self.root/'merged')
        self.assertEqual(result['unique_count'],1)
        self.assertEqual(result['membership_count'],2)
        self.assertEqual(result['cards'][0]['sets'],['a','b'])
        self.assertEqual(compile_catalog(NATIVE,[self.root/'merged'/'selected_definitions.json'])[1]['generated_count'],self.first)

    def test_divergent_reprint_rejected(self):
        first=deepcopy(self.probes[1]); second=deepcopy(first)
        second['triggers'][0]['program']['commands'][0]['amount']=3
        with self.assertRaisesRegex(ValueError,'divergent'):
            merge_screened(NATIVE,[self.batch([first],'a'),self.batch([second],'b')],self.root/'merged')
        self.assertFalse((self.root/'merged').exists())

    def test_reject_unsupported_cost_and_chosen_color(self):
        for mutation in ({'mana_abilities':[{'color':'COLORLESS'}]},
                         {'mana_abilities':[{'color':'RED','amount':2}]},
                         {'subtypes':['CHOSEN_CREATURE_TYPE']},
                         {'replacement_effects':[{'event':'SELF_ENTERS'}]}):
            raw=dict(self.probes[0],**mutation)
            with self.assertRaises(ValueError):
                compile_catalog(NATIVE,[self.batch([raw])])
        self.assertEqual(read_catalogs(NATIVE/'generated'),self.base)


if __name__=='__main__':
    unittest.main()
