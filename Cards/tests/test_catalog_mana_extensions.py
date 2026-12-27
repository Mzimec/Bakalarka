"""Schema-9 lowering, live selectors, pure production and semantic witnesses."""
from types import SimpleNamespace
import unittest

from game.ai.evaluation.semantic_encoding import CardSemanticEncoder, TacticalSemanticEncoder
from game.cards.control_cards import _build_card, build_mana_ability, SpellDiscountSpec
from game.cards.rule_catalog import RuleCard, ManaProduction, StaticModifier, StaticRecipient
from game.enums import CardSubtype, CardType, ManaType, TurnPhase, ZoneType
from game.game_actions.data_structs.ability import ManaAbilityDefinition
from game.game_state import Card
from native.tools.catalog.generate_encoder_catalog import fixture
from native.tools.catalog.generate_rule_catalog import compile_card


class ManaExtensionsTest(unittest.TestCase):
    def creature(self, **kw):
        base = dict(power=1, toughness=3)
        base.update(kw)
        return RuleCard("catalog_mana_adapter_probe", "Catalog Mana Adapter Probe", "{2}{W}",
                        CardType.CREATURE, ManaType.WHITE, "", **base)

    def test_ordered_mana_lowering_and_semantics(self):
        productions = (ManaProduction(ManaType.GREEN, 2), ManaProduction(ManaType.BLUE, 1, 4, 3))
        rule = self.creature(mana_abilities=productions)
        cpp = compile_card(rule)
        green = "Color::green, 2"
        blue = "Color::blue, 1, 4, 3"
        self.assertIn(green, cpp)
        self.assertIn(blue, cpp)
        self.assertLess(cpp.index(green), cpp.index(blue))
        definition = _build_card(rule)
        abilities = {a.key: a for a in definition.abilities if isinstance(a, ManaAbilityDefinition)}
        self.assertEqual(set(abilities), {"mana_green", "mana_blue"})
        action, = abilities["mana_blue"].action_subdefs
        effect, = action.effects
        for encoder in (CardSemanticEncoder(), TacticalSemanticEncoder()):
            node = encoder.effect(effect)
            self.assertEqual(node.kind, "add_mana")
            self.assertEqual(dict(node.attributes)["power_threshold"], 4)
            self.assertEqual(dict(node.attributes)["enhanced_amount"], 3)

    def test_conditional_amount_uses_current_own_power(self):
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        ability = build_mana_ability(ManaProduction(ManaType.BLUE, 1, 4, 3))
        effect, = ability.action_subdefs[0].effects
        context = SimpleNamespace(controller=own)
        self.assertEqual(effect.get_amount(state, context), 1)
        definition = _build_card(self.creature(power=4))
        enemy = Card(definition, state.players[1], is_token=False)
        state.players[1].add_card(enemy, ZoneType.BATTLEFIELD)
        self.assertEqual(effect.get_amount(state, context), 1)
        ally = Card(definition, own, is_token=False)
        own.add_card(ally, ZoneType.BATTLEFIELD)
        self.assertEqual(effect.get_amount(state, context), 3)

    def test_creature_reduction_uses_printed_filters_and_own_hand(self):
        modifier = StaticModifier(StaticRecipient.OWN_CREATURE_SPELLS, subtype=CardSubtype.ELF,
                                  required_keywords=("flying",), generic_discount=2)
        rule = self.creature(continuous=(modifier,))
        cpp = compile_card(rule)
        self.assertIn(".generic_discount = 2", cpp)
        self.assertIn(".required_subtype = Subtype::elf", cpp)
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        source = Card(_build_card(rule), own, is_token=False)
        own.add_card(source, ZoneType.BATTLEFIELD)
        binding, = source.definition.continuous_effects
        self.assertIsInstance(binding.target_spec, SpellDiscountSpec)
        flyer = _build_card(self.creature(subtypes=(CardSubtype.ELF,), keywords=("flying",)))
        matching = Card(flyer, own, is_token=False)
        own.add_card(matching, ZoneType.HAND)
        for definition, owner, zone in (
            (flyer, state.players[1], ZoneType.HAND),
            (flyer, own, ZoneType.BATTLEFIELD),
            (_build_card(self.creature(subtypes=(CardSubtype.ELF,))), own, ZoneType.HAND),
            (_build_card(self.creature(keywords=("flying",))), own, ZoneType.HAND),
        ):
            owner.add_card(Card(definition, owner, is_token=False), zone)
        self.assertEqual(set(binding.target_spec.generate_candidates(source, own, state)), {matching})
        for encoder in (CardSemanticEncoder(), TacticalSemanticEncoder()):
            tree = encoder.encode(source.definition)
            self.assertNotIn("unsupported_continuous_effects", tree.unknowns)
            node, = [child for child in tree.children if child.kind == "modifier"]
            self.assertEqual(dict(node.attributes)["amount"], 2)

    def test_invalid_direct_ir(self):
        for production in (ManaProduction(ManaType.COLORLESS), ManaProduction(ManaType.BLUE, 0),
                           ManaProduction(ManaType.BLUE, 1, 4, 0), ManaProduction(ManaType.BLUE, 2, 4, 2)):
            with self.subTest(production=production), self.assertRaises(ValueError):
                compile_card(self.creature(mana_abilities=(production,)))
        with self.assertRaises(ValueError):
            compile_card(self.creature(mana_abilities=(ManaProduction(ManaType.BLUE),)*2))
        with self.assertRaises(ValueError):
            compile_card(self.creature(continuous=(StaticModifier(StaticRecipient.SELF,
                                                                   power=1,generic_discount=1),)))


if __name__ == "__main__":
    unittest.main()
