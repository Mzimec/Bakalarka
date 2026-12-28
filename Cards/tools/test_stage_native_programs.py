"""Regression tests for composition of schema-9 primitives, independent of set names."""
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
from math import log1p

from catalog_compiler.neural_tables import NeuralCompiler, SCHEMAS, kind
from catalog_compiler.mana_projection import AMOUNT
from stage_native_catalog import compile_catalog, screen

NATIVE = Path(__file__).resolve().parents[1] / 'native'


def spell():
    return dict(id='c38_probe_program',name='C38 Probe Program',kind='INSTANT',mana='{1}{G}',
        program={'target':'PERMANENT','target_filter':{'kind':'CREATURE','max_power':3},
                 'target_relation':'OWN','commands':[
                     {'op':'ADJUST_STATS','amount':2,'toughness':1,'duration':'UNTIL_CLEANUP'},
                     {'op':'DRAW','amount':2}]})


def creature():
    return dict(id='c38_probe_permanent',name='C38 Probe Permanent',kind='CREATURE',mana='{2}{W}',
        power=2,toughness=3,subtypes=['WIZARD'],
        activations=[{'cost':{'mana':'{1}','tap':True},'program':{'commands':[{'op':'DRAW','amount':1}]}}],
        triggers=[{'event':'SELF_ENTERS','program':{'commands':[{'op':'GAIN_LIFE','amount':2},{'op':'DRAW','amount':1}]}},
                  {'event':'SELF_ATTACKS','program':{'commands':[{'op':'PLUS_COUNTER','amount':1}]}}],
        continuous=[{'recipient':'OTHER_OWN_CREATURES','power':1,'subtype':'WIZARD'}])


class NativeProgramTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def batch(self, entries):
        path=self.root/'batch.json'
        path.write_text(json.dumps({'schema_version':9,'cards':entries}))
        return path

    def test_composed_spell_recipes(self):
        generated,report=compile_catalog(NATIVE,[self.batch([spell()])])
        p=NeuralCompiler(generated)
        identity=report['existing_count']+1
        self.assertEqual(report['appended'][0]['recipe_family'],'composed_spell')
        self.assertEqual(report['tactical_projection_count'],1)
        self.assertTrue(report['model_dimensions_unchanged'])
        for schema in SCHEMAS:
            recipe=p.base[f'spell_v{schema}'][identity]
            self.assertTrue(recipe[0])
            self.assertEqual(recipe[2][1]-recipe[2][0],1)
            stack=p.pool.decode(recipe[4])
            roots=[kind(r) for r in stack]
            self.assertLess(roots.index('modify_stat'),roots.index('draw'))
            draw,=[r for r in stack if kind(r)=='draw']
            self.assertEqual(draw[AMOUNT],log1p(2))
        self.assertEqual(p.base['card_templates'][identity][0][9:13],[0,0,0,0])

    def test_composed_permanent_recipes(self):
        generated,report=compile_catalog(NATIVE,[self.batch([creature()])])
        p=NeuralCompiler(generated)
        identity=report['existing_count']+1
        self.assertEqual(report['appended'][0]['recipe_family'],'composed_permanent')
        for schema in SCHEMAS:
            self.assertTrue(p.base[f'activation_v{schema}'][identity][0])
            first,second=p.base[f'cards_v{schema}'][identity][3]
            self.assertEqual([kind(r) for r in p.pool.decode(first)],['gain_life','draw'])
            self.assertIn('put_counter',[kind(r) for r in p.pool.decode(second)])
        for schema in (3,4):
            for variant in p.base[f'profiles_{schema}'][identity]:
                a,b=variant[0]
                masks=[r[3] for r in p.base['live_abilities'][a:b] if r[3]]
                self.assertEqual(len(masks),len(set(masks)))

    def test_fail_closed_and_report_stage(self):
        bad=spell()
        bad['program']['commands']=[{'op':'DRAW','amount':1}]
        result=screen(NATIVE,self.batch([bad,creature()]),self.root/'screen')
        self.assertEqual(result['counts'],{'selected':1,'unresolved':1})
        for mutation in ({'target':'CREATURE','target_filter':{}},
                         {'target':'CREATURE','target_filter':{'bogus':True}}):
            bad=spell()
            bad['program'].update(mutation)
            with self.assertRaises(ValueError):
                compile_catalog(NATIVE,[self.batch([bad])])


if __name__=='__main__':
    unittest.main()
