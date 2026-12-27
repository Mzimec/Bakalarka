"""Group predicates and model facts on independent synthetic subjects."""
from types import SimpleNamespace
import unittest

from game.cards.control_cards import CreatureGroupEffect, _group_members
from game.cards.rule_catalog import Command, CreatureGroup, Op, RecipientController
from game.ai.evaluation.semantic_encoding import CardSemanticEncoder
from game.ai.training.entity_features import SEMANTIC_SIZE, semantic_rows
from native.tools.catalog.generate_rule_catalog import group_literal


class Subject:
    def __init__(self, power, toughness, keywords=()):
        self.power, self.toughness, self.keywords = power, toughness, set(keywords)

    def has_keyword(self, state, keyword):
        return keyword in self.keywords

    def get_power(self, state):
        return self.power

    def get_toughness(self, state):
        return self.toughness


class GroupFilterTests(unittest.TestCase):
    def group(self, **kw):
        return CreatureGroup(RecipientController.ANY, **kw)

    def test_live_conjunctive_group(self):
        low = Subject(-1, 2, ("flying", "reach"))
        high = Subject(0, 3, ("flying", "reach"))
        source = Subject(0, 3, ("flying", "reach"))
        outside = Subject(1, 2, ("flying", "reach"))
        wrong_toughness = Subject(-1, 4, ("flying", "reach"))
        missing_keyword = Subject(0, 3, ("flying",))
        excluded = Subject(0, 3, ("flying", "reach", "haste"))
        cards = [low, high, source, outside, wrong_toughness, missing_keyword, excluded]
        state = SimpleNamespace(query_cards=lambda query: cards)
        ctx = SimpleNamespace(source=source)
        group = self.group(required_keywords=("flying", "reach"), excluded_keywords=("haste",),
                           minimum_power=-1, maximum_power=0, minimum_toughness=2, maximum_toughness=3,
                           exclude_source=True)
        selected = _group_members(state, ctx, group)
        self.assertEqual(selected, (low, high))
        outside.power = 0
        self.assertEqual(selected, (low, high))  # frozen membership
        self.assertEqual(_group_members(state, ctx, group), (low, high, outside))

    def test_rule_lowering(self):
        self.assertEqual(group_literal(self.group()), "{.player = PlayerSelector::both}")
        literal = group_literal(self.group(required_keywords=("flying", "reach"),
                                           excluded_keywords=("haste",), maximum_power=0, minimum_toughness=-1))
        self.assertIn(".required_keywords = flying | reach", literal)
        self.assertIn(".excluded_keywords = haste", literal)
        self.assertIn(".maximum_power = 0", literal)
        self.assertIn(".minimum_toughness = -1", literal)

    def test_invalid_ir(self):
        for kwargs in (dict(minimum_power=1, maximum_power=0),
                       dict(maximum_power=True), dict(maximum_toughness=32768),
                       dict(required_keywords=("flying",), excluded_keywords=("flying",))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.group(**kwargs)

    def test_semantic_width_and_distinctions(self):
        def encode(**kw):
            effect = CreatureGroupEffect("fixture", Command(Op.DESTROY_GROUP, group=self.group(**kw)))
            node = CardSemanticEncoder().effect(effect)
            self.assertFalse(node.unknowns)
            rows = semantic_rows(node.to_dict())
            self.assertTrue(all(len(row) == SEMANTIC_SIZE for row in rows))
            return rows

        baseline = encode()
        variants = [encode(maximum_power=0), encode(minimum_power=0), encode(maximum_power=1),
                    encode(maximum_toughness=0), encode(required_keywords=("flying",)),
                    encode(excluded_keywords=("flying",)), encode(required_keywords=("reach",))]
        self.assertEqual(len(set([baseline, *variants])), len(variants) + 1)


if __name__ == "__main__":
    unittest.main()
