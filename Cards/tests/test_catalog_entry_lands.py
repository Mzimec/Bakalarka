"""Independent land and intrinsic entry tests against the reference engine."""
import unittest
from dataclasses import replace
from game.cards.control_cards import _build_card
from game.cards.rule_catalog import RuleCard, ManaProduction
from game.enums import CardType, ManaType, ZoneType, TurnPhase
from game.game_actions.data_structs.game_action import ResolutionContext
from game.game_actions.resolution.operation_executor import OperationExecutor
from game.game_actions.resolution.replacement_effects import ReplacementResolver
from game.game_state import Card, State, Player
from game.operations.card_operations import MoveCardOperation
from game.rules.lands import LandPlayAction
from native.tools.catalog.generate_rule_catalog import compile_card, needs_choice_template


class EntryLandTests(unittest.TestCase):
    def rule(self):
        return RuleCard("fixture_land", "Fixture Land", None, CardType.LAND, ManaType.COLORLESS, "",
                        colors=(), mana_abilities=(ManaProduction(ManaType.BLUE), ManaProduction(ManaType.RED)),
                        enters_tapped=True)

    def test_explicit_mana_and_land_permission(self):
        definition = _build_card(self.rule())
        self.assertIsNone(definition.mana_cost)
        self.assertEqual(definition.types, frozenset({CardType.LAND}))
        self.assertEqual(definition.colors, frozenset())
        self.assertEqual(definition.color_identity, frozenset({ManaType.BLUE, ManaType.RED}))
        self.assertEqual({ability.key for ability in definition.abilities}, {"mana_blue", "mana_red"})
        self.assertFalse(any(ability.is_spell for ability in definition.abilities))
        self.assertTrue(definition.enters_tapped)
        self.assertFalse(needs_choice_template(self.rule()))
        self.assertIn(".enters_tapped = true", compile_card(self.rule()))
        self.assertIn("Color::blue", compile_card(self.rule()))
        self.assertIn("Color::red", compile_card(self.rule()))

    def test_native_lowering_rejects_non_land_price_and_conditional_mana(self):
        for bad in (replace(self.rule(), mana="{0}"),
                    replace(self.rule(), mana_abilities=(ManaProduction(ManaType.BLUE, amount=2),))):
            with self.assertRaises(ValueError):
                compile_card(bad)

    def test_intrinsic_replacement_applies_on_non_play_entry(self):
        state = State([Player([], None, idx=i) for i in range(2)], 0)
        state.turn.number = 5
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        owner = state.players[0]
        state.priority.current_player = owner
        card = Card(_build_card(self.rule()), owner)
        owner.add_card(card, ZoneType.HAND)
        self.assertTrue(card.get_land_play_ability_defs(state))
        context = ResolutionContext(controller=owner, source=card, action_key="entry_test")
        operation = MoveCardOperation(context, card, ZoneType.BATTLEFIELD)
        operations = ReplacementResolver().replace(state, (operation,))
        OperationExecutor().execute_batch(state, operations)
        self.assertEqual(card.get_zone(), ZoneType.BATTLEFIELD)
        self.assertTrue(card.is_tapped)
        self.assertEqual(owner.lands_played_this_turn, 0)
        self.assertIsNotNone(LandPlayAction(card, owner).validation_error(state))

if __name__ == "__main__":
    unittest.main()
