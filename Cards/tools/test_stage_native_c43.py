"""Token dependency linking and compiler recipes independent of card names."""
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.neural_tables import NeuralCompiler, SCHEMAS, kind
from catalog_compiler.token_registry import library, token_shape, screen_registry
from stage_native_catalog import compile_catalog, screen, merge_screened

NATIVE=Path(__file__).resolve().parents[1]/'native'


def token(identity='c43_probe_token',keywords=()):
    return dict(id=identity,name='C43 Probe Token '+identity,kind='CREATURE',mana='{0}',token=True,
                token_color='BLUE',power=2,toughness=3,subtypes=['FISH'],keywords=list(keywords))


def creator(ref='c43_probe_token',identity='c43_probe_spell'):
    return dict(id=identity,name='C43 Probe Spell '+identity,kind='SORCERY',mana='{1}{U}',
                program={'commands':[{'op':'CREATE_TOKENS','token':ref,'amount':2}]})


class TokenTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def batch(self,cards,name='source'):
        p=self.root/(name+'.json')
        p.write_text(json.dumps({'schema_version':9,'cards':cards}))
        return p

    def test_exact_link_and_entity_recipe(self):
        # Forward references are allowed, but the referenced definition is
        # required in the batch (or verified installed).
        generated,report=compile_catalog(NATIVE,[self.batch([creator(),token()])])
        self.assertIn('Op::create_tokens, 2, CardKind::c43_probe_token',generated['rule_definitions.inc'])
        p=NeuralCompiler(generated)
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertEqual(p.base['card_templates'][115][0][5],1)
        self.assertEqual(p.base['card_templates'][115][0][9:13],[2,1,3,1])
        for schema in SCHEMAS:
            self.assertEqual(p.base[f'spell_v{schema}'][115],[])
            self.assertEqual(p.base[f'activation_v{schema}'][115],[])
            stack=p.pool.decode(p.base[f'spell_v{schema}'][114][4])
            self.assertIn('create_token',[kind(r) for r in stack])
            self.assertIn('subtypes',[kind(r) for r in stack])
            self.assertIn('colors',[kind(r) for r in stack])

    def test_unknown_reference_and_nontoken_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'unresolved token reference'):
            compile_catalog(NATIVE,[self.batch([creator()])])
        bad=token()
        bad.pop('token')
        bad.pop('token_color')
        with self.assertRaisesRegex(ValueError,'unresolved token reference'):
            compile_catalog(NATIVE,[self.batch([creator(),bad])])
        with self.assertRaisesRegex(ValueError,'unresolved token reference'):
            compile_catalog(NATIVE,[self.batch([creator('token_white_dog_1_1')])])

    def test_token_variants_and_reprints(self):
        a,b=creator(identity='c43_probe_a'),creator(identity='c43_probe_b')
        paths=[]
        for i,row in enumerate((a,b)):
            source=self.batch([row,token()],str(i))
            out=self.root/('screen'+str(i))
            report=screen(NATIVE,source,out)
            self.assertEqual(report['selected_count'],1)
            self.assertEqual(report['token_dependency_count'],1)
            self.assertEqual(report['counts']['declared_token'],1)
            paths.append(out/'selected_definitions.json')
        result=merge_screened(NATIVE,paths,self.root/'combined')
        self.assertEqual((result['playable_count'],result['token_count'],result['membership_count']),(2,1,2))
        compile_catalog(NATIVE,[self.root/'combined/selected_definitions.json'])

    def test_plain_cat_does_not_alias_lifelink(self):
        c=dict(id='CAT',name='Cat Token',kind='CREATURE',colors=['W'],power=1,toughness=1,subtypes=['CAT'])
        registry,_,status=screen_registry(NATIVE,[c],9,{'cat_token'})
        self.assertEqual(status[0],('declared_token','token_white_cat_1_1'))
        self.assertEqual(registry.canonicalize(creator('CAT'))['program']['commands'][0]['token'],'token_white_cat_1_1')
        self.assertEqual(library(NATIVE).identity('cat'),'cat_token')

    def test_prowess_token_is_not_castable(self):
        generated,report=compile_catalog(NATIVE,[self.batch([creator(),token(keywords=['prowess'])])])
        p=NeuralCompiler(generated)
        self.assertEqual(p.base['spell_v4'][115],[])
        self.assertEqual(len(p.base['cards_v4'][115][3]),1)
        self.assertTrue(p.prowess_stack)
        for profile in p.base['profiles_4'][115]:
            a,b=profile[0]
            masks=[r[3] for r in p.base['live_abilities'][a:b] if r[3]]
            self.assertEqual(len(masks),len(set(masks)))
            self.assertIn(1,masks)


if __name__=='__main__':
    unittest.main()
