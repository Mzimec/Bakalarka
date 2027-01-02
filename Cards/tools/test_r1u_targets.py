"""Schema-9 reusable target predicates and already implemented costs."""
import json
from copy import deepcopy
from pathlib import Path
import unittest

from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.runtime_admission import verify_semantic
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.token_registry import library
from catalog_input import decode_card

TOOLS = Path(__file__).resolve().parent


class TargetPredicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums = native_enums(TOOLS.parent / "native")
        cls.registry = library(TOOLS.parent / "native", require_neural=False)
        cls.cards = {c['id']: c for code in ('fdn','blb','tdm')
                     for c in json.loads((TOOLS / f'catalog_batches/set_catalogs/{code}.json').read_text(encoding='utf-8-sig'))['cards']}

    def decode(self, row):
        return self.registry.bind(decode_card(self.registry.canonicalize(row), 'fixture', ir, self.enums, version=9))

    def test_disjunction_is_compiled_independently_of_card_identity(self):
        for name in ('make_your_move', 'broken_wings'):
            raw = deepcopy(self.cards[name])
            raw.update(id='unrelated_test', name='Unrelated test')
            card = self.decode(raw)
            self.assertEqual(len(card.program.target_alternatives), 3)
            self.assertIsNone(card.program.target_alternatives[0].creature_filter)
            self.assertIsNotNone(card.program.target_alternatives[2].creature_filter)
            verify_semantic(card, self.enums, known_tokens=self.registry.by_id)
            native = compile_card(card)
            self.assertEqual(native.count('inline constexpr TargetAlternative '), 1)
            self.assertIn('.alternatives = ', native)
            with self.assertRaisesRegex(ValueError, 'legacy neural projection'):
                classify(card)

    def test_modal_filters_emit_one_definition_per_mode(self):
        for name in ('valorous_stance','pawpatch_formation','sarkhans_resolve'):
            card = self.decode(self.cards[name])
            self.assertTrue(any(m.program.target_filter for m in card.modes))
            verify_semantic(card, self.enums, known_tokens=self.registry.by_id)
            native = compile_card(card)
            self.assertEqual(native.count('inline constexpr CreatureFilter '), 1)
            with self.assertRaisesRegex(ValueError, 'filtered modal'):
                classify(card)

    def test_spell_color_and_costs(self):
        card = self.decode(self.cards['flashfreeze'])
        self.assertEqual(tuple(c.name for c in card.program.target_any_colors), ('RED','GREEN'))
        self.assertIn('.any_colors = 24', compile_card(card))
        for name in ('thrill_of_possibility','seize_the_spoils'):
            card = self.decode(self.cards[name])
            self.assertTrue(card.discard_cost)
            self.assertIn('.discard_cost = true',compile_card(card))
        card = self.decode(self.cards['wingspan_stride'])
        self.assertIsNotNone(card.aura)
        self.assertEqual(card.activations[0].program.commands[0].op,ir.Op.RETURN_BATTLEFIELD_SOURCE)
        self.assertIn('Op::return_battlefield_source',compile_card(card))

    def test_already_supported_cost_and_replacement_aliases(self):
        card = self.decode(self.cards['burst_lightning'])
        self.assertEqual(card.program.commands[0].amount, 2)
        self.assertEqual(card.payment_options[1].effect_bonus, 2)
        self.assertIn('PaymentForm', compile_card(card))
        card = self.decode(self.cards['angel_of_vitality'])
        self.assertEqual(card.gain_replacement_bonus, 1)
        self.assertIn('.gain_replacement_bonus = 1', compile_card(card))
        raw = deepcopy(self.cards['angel_of_vitality'])
        raw['replacement_effects'][0]['filter']['minimum_amount'] = 2
        with self.assertRaises(ValueError):
            self.decode(raw)

    def test_incomplete_or_impossible_predicates_fail(self):
        for clause in ({'kind':'ARTIFACT','minimum_power':4}, {'kind':'PLANESWALKER'},
                       {'kind':'CREATURE','unknown':True}, {'kinds':[]}, {'kind':'CREATURE','kinds':['CREATURE']}):
            raw=deepcopy(self.cards['make_your_move'])
            raw['program']['target_filter']={'any_of':[clause]}
            with self.subTest(clause=clause), self.assertRaises(ValueError):
                self.decode(raw)
        for colors in (['COLORLESS'],['RED','RED'],[]):
            raw=deepcopy(self.cards['flashfreeze'])
            raw['program']['target_filter']['any_colors']=colors
            with self.subTest(colors=colors), self.assertRaises(ValueError):
                self.decode(raw)

    def test_additional_cost_does_not_drop_unhandled_costs(self):
        for change in ([{'op':'DISCARD','amount':2}],
                       [{'op':'DISCARD','amount':True}],
                       [{'op':'DISCARD','amount':1,'optional':True}]):
            raw=deepcopy(self.cards['thrill_of_possibility'])
            raw['additional_costs']=change
            with self.assertRaises(ValueError): self.decode(raw)
