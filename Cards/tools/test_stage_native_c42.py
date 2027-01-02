"""Schema-9 alias and composition regressions; no per-card decoder cases."""
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.neural_tables import NeuralCompiler, SCHEMAS, kind
from catalog_compiler.program_projection import trigger_trees
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card, normalize_card_syntax
from stage_native_catalog import compile_catalog

NATIVE = Path(__file__).resolve().parents[1] / 'native'


def creature():
    return dict(id='c42_probe_creature', name='C42 Probe Creature', kind='CREATURE',
                mana='{1}{G}', power=1, toughness=2, subtypes=['WIZARD'])


def activation(**command):
    return {'cost':{'tap':True}, 'mana_ability':True,
            'program':{'commands':[{'op':'ADD_MANA','amount':1,**command}]}}


def trigger(event, commands, **other):
    return {'event':event, 'program':{'commands':commands}, **other}


class ReusablePrimitiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums=native_enums(NATIVE)

    def decode(self, raw):
        return decode_card(raw,'probe',ir,self.enums,version=9)

    def test_tap_alternatives_are_the_same_ir(self):
        raw=creature()
        raw['activations']=[activation(colors=['R','U'],choose_color=True)]
        expected=creature()
        expected['mana_abilities']=[{'color':'RED','amount':1},{'color':'BLUE','amount':1}]
        self.assertEqual(self.decode(raw),self.decode(expected))
        raw['activations']=[activation(color='ANY')]
        self.assertEqual([x.color.name for x in self.decode(raw).mana_abilities],
                         ['WHITE','BLUE','BLACK','RED','GREEN'])
        raw['activations']=[activation(color='RED'),activation(color='BLUE')]
        self.assertEqual(self.decode(raw),self.decode(expected))

    def test_mana_non_equivalent_never_normalizes(self):
        for cmd in (activation(colors=['RED','BLUE']),activation(color='RED',restriction='CREATURE'),
                    activation(color='RED',amount=9),activation(colors=['RED','RED'],choose_color=True)):
            raw=creature()
            raw['activations']=[cmd]
            canonical,_=normalize_card_syntax(raw)
            self.assertEqual(canonical,raw)
        raw=creature(); raw['activations']=[activation(color='RED')]
        raw['activations'][0]['cost']['mana']='{1}'
        self.assertEqual(normalize_card_syntax(raw)[0],raw)

    def test_exact_event_filter_equivalence(self):
        raw=creature()
        raw['triggers']=[trigger('SPELL_CAST',[{'op':'ADD_COUNTERS','counter':'+1/+1','amount':1}],
                                filter={'controller':'OWN','excluded_kinds':['CREATURE']})]
        canonical=deepcopy(raw)
        canonical['triggers'][0]['event']='NONCREATURE_CAST'
        del canonical['triggers'][0]['filter']
        self.assertEqual(self.decode(raw),self.decode(canonical))
        raw['triggers'][0]['filter']['controller']='OPPOSING'
        t,=self.decode(raw).triggers
        self.assertIs(t.event,ir.Event.SPELL_CAST)
        self.assertIs(t.filter.controller,ir.RecipientController.OPPOSING)
        raw['triggers']=[trigger('CONTROLLER_CREATURE_ENTERS',[{'op':'GAIN_LIFE','amount':1}],
                                filter={'controller':'OWN','maximum_power':2})]
        t,=self.decode(raw).triggers
        self.assertTrue(t.allow_own_entry)
        self.assertEqual(t.maximum_event_power,2)
        raw['triggers'][0]['filter']['exclude_self']=True
        t,=self.decode(raw).triggers
        self.assertFalse(t.allow_own_entry)
        raw['triggers'][0]['allow_own_entry']=True
        with self.assertRaises(ValueError): self.decode(raw)

    def test_targeted_entry_ir_and_tree(self):
        raw=creature()
        raw['triggers']=[{'event':'SELF_ENTERS','program':{
            'target':'PERMANENT','target_relation':'OPPOSING',
            'target_filter':{'kind':'CREATURE','power_max':3},
            'commands':[{'op':'ADJUST_STATS','recipient':'TARGET','amount':-1,
                         'toughness':0,'duration':'UNTIL_CLEANUP'}]}}]
        t,=self.decode(raw).triggers
        self.assertEqual(t.program.target,ir.Target.CREATURE)
        self.assertEqual(t.program.target_filter.maximum_power,3)
        tree,commands=trigger_trees(t)
        self.assertEqual(dict(commands[0].attributes)['recipient'],'target')
        def walk(node):
            yield node.kind
            for child in node.children:
                yield from walk(child)
        self.assertIn('slot',list(walk(tree)))
        self.assertIn('slot_reference',list(walk(tree)))

    def test_full_stage_primitives(self):
        c=creature()
        c['triggers']=[trigger('SELF_ENTERS',[{'op':'MILL','recipient':'CONTROLLER','amount':2}])]
        land=dict(id='c42_probe_land',name='C42 Probe Land',kind='LAND',
                  enters_tapped=True,mana_abilities=[{'color':'RED','amount':1}],
                  triggers=[trigger('SELF_ENTERS',[{'op':'SCRY','amount':1}])])
        spell=dict(id='c42_probe_spell',name='C42 Probe Spell',kind='INSTANT',mana='{2}{W}',
                   program={'target':'PERMANENT','target_relation':'OPPOSING',
                            'commands':[{'op':'EXILE','recipient':'TARGET'}]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'batch.json'
            path.write_text(json.dumps({'schema_version':9,'cards':[c,land,spell]}))
            generated,report=compile_catalog(NATIVE,[path])
        self.assertTrue(report['model_dimensions_unchanged'])
        self.assertEqual(report['existing_count'],113)
        self.assertEqual(report['id_order'],'passed')
        self.assertIn('TargetSpec{Target::card, Relation::opposing}',generated['rule_definitions.inc'])
        self.assertIn('.op = Op::move_target, .destination = Zone::exile',generated['rule_definitions.inc'])
        p=NeuralCompiler(generated)
        for schema in SCHEMAS:
            mill=p.pool.decode(p.base[f'cards_v{schema}'][114][3][0])
            self.assertEqual([kind(row) for row in mill],['move_zone','unknown'])
            scry=p.pool.decode(p.base[f'cards_v{schema}'][115][3][0])
            self.assertEqual([kind(row) for row in scry],['unknown'])
            self.assertTrue(all(len(row)==336 for row in [*mill,*scry]))


if __name__=='__main__':
    unittest.main()
