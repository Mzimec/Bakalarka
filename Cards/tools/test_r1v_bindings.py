"""Composed independent target bindings and paid scalar operands."""
from copy import deepcopy
from dataclasses import replace
import unittest

import test_r1u_targets as fixtures
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.runtime_admission import verify_semantic
from catalog_compiler.neural_tables import classify


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TargetPredicateTests.setUpClass()
        cls.fixture=fixtures.TargetPredicateTests()

    def decode(self, name):
        return self.fixture.decode(deepcopy(self.fixture.cards[name]))

    def test_composable_pairs(self):
        for name in ('felling_blow','rabid_gnaw','knockout_maneuver','dragonclaw_strike','mabels_mettle','primal_might'):
            raw=deepcopy(self.fixture.cards[name])
            raw.update(id='unrelated_test',name='Unrelated test')
            card=self.fixture.decode(raw)
            self.assertIs(card.program.second_target,ir.Target.CREATURE)
            self.assertGreater(len(card.program.commands),1)
            verify_semantic(card,self.fixture.enums,known_tokens=self.fixture.registry.by_id)
            self.assertIn('Effect::program',compile_card(card))
            with self.assertRaises(ValueError):
                classify(card)
        card=self.decode('mabels_mettle')
        self.assertTrue(card.program.second_target_optional)
        self.assertTrue(card.program.distinct_targets)
        self.assertTrue(card.program.commands[1].use_second_target)
        self.assertFalse(card.program.commands[0].use_second_target)
        self.assertIn('.distinct_fixed_targets = true',compile_card(card))

    def test_payment_and_result(self):
        card=self.decode('primal_might')
        for expr in (card.program.commands[0].amount_expr,card.program.commands[0].toughness_expr):
            self.assertEqual(expr.kind,'payment_x')
        card=self.decode('exsanguinate')
        self.assertEqual(card.program.commands[0].amount_expr.kind,'payment_x')
        self.assertEqual(card.program.commands[0].result_slot,0)
        self.assertEqual(card.program.commands[1].amount_expr.slot,0)
        verify_semantic(card,self.fixture.enums,known_tokens=self.fixture.registry.by_id)
        self.assertIn('ScalarKind::payment_x',compile_card(card))
        raw=deepcopy(self.fixture.cards['exsanguinate'])
        raw['mana']='{B}{B}'
        with self.assertRaises(ValueError):self.fixture.decode(raw)
        raw=deepcopy(self.fixture.cards['exsanguinate'])
        raw['program']['commands'].append({'op':'SCRY','amount':1})
        with self.assertRaises(ValueError):self.fixture.decode(raw)

    def test_invalid_pair_constraints(self):
        for change in ({'optional':True},{'optional':1},{'distinct_from':['unknown']},{'id':'secondary'}):
            raw=deepcopy(self.fixture.cards['mabels_mettle'])
            raw['program']['targets'][0].update(change)
            with self.assertRaises(ValueError):self.fixture.decode(raw)
        raw=deepcopy(self.fixture.cards['mabels_mettle'])
        raw['program']['commands'][1]['recipient']='missing'
        with self.assertRaises(ValueError):self.fixture.decode(raw)
        card=self.decode('mabels_mettle')
        invalid=replace(card,program=replace(card.program,second_target=None))
        with self.assertRaises(ValueError):compile_card(invalid)
