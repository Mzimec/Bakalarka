"""Strict event-scope normalization for both native and linked projections."""
import unittest
from pathlib import Path
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.program_projection import trigger_trees
from catalog_input import decode_card

class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums=native_enums(Path(__file__).resolve().parents[1]/'native')

    def make(self,event,filter=None,**extra):
        row={'event':event,'program':{'commands':[{'op':'GAIN_LIFE','amount':1}]},**extra}
        if filter is not None:row['filter']=filter
        return decode_card(dict(id='r1j_test',name='R1J Test',kind='CREATURE',mana='{G}',power=2,toughness=2,
                                triggers=[row]),'fixture',ir,self.enums,version=9)

    def test_partition(self):
        card=self.make('OWN_CREATURE_DIES',{'token':False})
        self.assertEqual([t.event for t in card.triggers],[ir.Event.SELF_DIES,ir.Event.OTHER_OWN_CREATURE_DIES])
        self.assertTrue(all(t.filter.nontoken for t in card.triggers))
        self.assertIn('.nontoken = true',compile_card(card))
        with self.assertRaises(ValueError):
            self.make('OWN_CREATURE_DIES',{'token':False},once_per_turn=True)

    def test_attack_scope_and_count(self):
        card=self.make('CONTROLLER_CREATURE_ATTACKS',{'controller':'OWN','colors':['W','BLUE']})
        self.assertEqual(card.triggers[0].event,ir.Event.OWN_CREATURE_ATTACKS)
        self.assertIn('.any_colors = 3',compile_card(card))
        self.assertIn('colors',str(trigger_trees(card.triggers[0])))
        self.assertIn('.minimum_count = 3',compile_card(self.make('OWN_ATTACK_GROUP',{'minimum_count':3})))
        for event,filter in [('OWN_ATTACK_GROUP',{'minimum_count':0}),('OWN_ATTACK_GROUP',{'minimum_count':3,'colors':['WHITE']}),('OWN_CREATURE_ATTACKS',{'controller':'OPPOSING'}),('SELF_DIES',{'token':True})]:
            with self.subTest(event=event,filter=filter),self.assertRaises(ValueError):self.make(event,filter)

    def test_tap_and_damage(self):
        self.assertIn('Event::self_tapped',compile_card(self.make('SELF_BECOMES_TAPPED')))
        card=self.make('CREATURE_DIES',{'damaged_by_source_this_turn':True})
        self.assertIn('Event::damaged_creature_dies',compile_card(card))
        self.assertIn('DAMAGED_BY_SOURCE_THIS_TURN',str(trigger_trees(card.triggers[0])))
        with self.assertRaises(ValueError):self.make('SELF_TAPPED',{'minimum_power':2})
