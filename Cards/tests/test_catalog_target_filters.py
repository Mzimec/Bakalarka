"""Target-filter tests over independent synthetic subjects."""
from types import SimpleNamespace
import unittest

from game.cards.control_cards import ScopedTargetSpec
from game.cards.rule_catalog import Command, CreatureTargetFilter, Op, Program, RecipientController, Target
from game.enums import CardSubtype, ZoneType
from game.target.target_resolver import TargetResolver
from game.target.target_selector import SingleTargetSelector
from game.ai.evaluation.semantic_encoding import CardSemanticEncoder
from game.ai.training.entity_features import SEMANTIC_SIZE, semantic_rows
from native.tools.catalog.generate_rule_catalog import target_literal


class Subject:
    def __init__(self, controller, power, toughness, keywords=()):
        self.controller, self.power, self.toughness = controller, power, toughness
        self.keywords = set(keywords)

    def has_keyword(self, state, keyword):
        return keyword in self.keywords

    def get_zone(self):
        return ZoneType.BATTLEFIELD

    def get_controller(self, state):
        return self.controller

    def get_power(self, state):
        return self.power

    def get_toughness(self, state):
        return self.toughness


class TargetFilterTests(unittest.TestCase):
    def spec(self, relation=RecipientController.ANY, **kw):
        return ScopedTargetSpec(Target.CREATURE, relation, CreatureTargetFilter(**kw))

    def test_candidate_and_live_target_legality(self):
        own, opponent = object(), object()
        good = Subject(opponent, 0, 3, ("flying", "reach"))
        low = Subject(opponent, -1, 2, ("flying", "reach"))
        friendly = Subject(own, 0, 3, ("flying", "reach"))
        high = Subject(opponent, 1, 3, ("flying", "reach"))
        wrong_toughness = Subject(opponent, 0, 4, ("flying", "reach"))
        missing_keyword = Subject(opponent, 0, 3, ("flying",))
        excluded = Subject(opponent, 0, 3, ("flying", "reach", "haste"))
        protected = Subject(opponent, 0, 3, ("flying", "reach", "hexproof"))
        cards = [good, low, friendly, high, wrong_toughness, missing_keyword, excluded, protected]
        state = SimpleNamespace(query_cards=lambda query: cards,
                                card_register=SimpleNamespace(contains=lambda query, card: card in cards))
        spec = self.spec(RecipientController.OPPOSING, minimum_power=-1, maximum_power=0,
                         minimum_toughness=2, maximum_toughness=3,
                         required_keywords=("flying", "reach"), excluded_keywords=("haste",))
        resolver = TargetResolver(spec, SingleTargetSelector())
        self.assertEqual(list(resolver.candidates(None, own, state)), [good, low])
        self.assertFalse(resolver.is_valid_target(protected, None, own, state))
        self.assertFalse(resolver.is_valid_target(good, None, own, state, {good}))
        self.assertTrue(resolver.is_valid_target(good, None, own, state))
        good.power = 1
        self.assertFalse(resolver.is_valid_target(good, None, own, state))
        self.assertEqual(list(resolver.candidates(None, own, state)), [low])
        good.power = 0
        cards.remove(good)
        self.assertFalse(resolver.is_valid_target(good, None, own, state))

    def test_rule_lowering(self):
        program = Program("fixture", (Command(Op.DAMAGE, 1),), Target.CREATURE,
                          target_relation=RecipientController.OPPOSING,
                          target_filter=CreatureTargetFilter(subtype=CardSubtype.ELF,
                                                             required_keywords=("flying",), maximum_power=0))
        declarations = []
        literal = target_literal(program, "fixture", declarations)
        self.assertIn("Relation::opposing", literal)
        self.assertIn("&fixture_target_filter", literal)
        self.assertEqual(len(declarations), 1)
        self.assertIn(".subtype = Subtype::elf", declarations[0])
        self.assertIn(".maximum_power = 0", declarations[0])
        self.assertIn(".required_keywords = flying", declarations[0])
        self.assertEqual(target_literal(Program("old", (Command(Op.DAMAGE, 1),), Target.CREATURE)), "Target::creature")

    def test_invalid_ir(self):
        for kwargs in ({}, dict(minimum_power=2, maximum_power=1),
                       dict(required_keywords=("flying",), excluded_keywords=("flying",)),
                       dict(subtype=CardSubtype.CHOSEN_CREATURE_TYPE)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CreatureTargetFilter(**kwargs)
        with self.assertRaises(ValueError):
            Program("invalid", (Command(Op.DAMAGE, 1),), Target.PLAYER,
                    target_filter=CreatureTargetFilter(maximum_power=0))

    def test_neural_distinctions(self):
        def encode(spec):
            value = CardSemanticEncoder().predicate(spec)
            self.assertFalse(value.unknowns)
            rows = semantic_rows(value.to_dict())
            self.assertTrue(all(len(row) == SEMANTIC_SIZE for row in rows))
            return rows

        specs = [
            ScopedTargetSpec(Target.CREATURE, RecipientController.ANY),
            self.spec(maximum_power=0), self.spec(minimum_power=0),
            self.spec(maximum_power=1), self.spec(maximum_toughness=0),
            self.spec(required_keywords=("flying",)), self.spec(excluded_keywords=("flying",)),
            self.spec(RecipientController.OWN, maximum_power=0),
            self.spec(RecipientController.OPPOSING, maximum_power=0),
            self.spec(subtype=CardSubtype.ELF),
        ]
        rows = [encode(spec) for spec in specs]
        self.assertEqual(len(set(rows)), len(rows))


if __name__ == "__main__":
    unittest.main()
