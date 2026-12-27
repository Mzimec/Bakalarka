"""Reference IR contracts for ordered death triggers and explicit cost slots."""
from types import SimpleNamespace
import unittest

from game.ai.evaluation.semantic_encoding import TacticalSemanticEncoder
from game.cards.control_cards import _build_card, _trigger_condition, SacrificeCreatureSpec
from game.cards.rule_catalog import Activation, Command, Event, Op, Program, RuleCard, Trigger
from game.enums import CardSubtype, CardType, ManaType
from game.game_actions.advanced_effects import SacrificeEffect
from native.tools.catalog.generate_rule_catalog import compile_card


class DeathExtensionsTest(unittest.TestCase):
    def creature(self, **kw):
        return RuleCard("catalog_death_adapter_probe", "Catalog Death Adapter Probe", "{2}{W}",
                        CardType.CREATURE, ManaType.WHITE, "", power=2, toughness=4, **kw)

    def test_death_scopes_use_last_known_controller(self):
        own, other, source = object(), object(), object()
        victim = SimpleNamespace(get_controller=lambda _: own)
        event = SimpleNamespace(key="card_moved", source=victim, payload={
            "from": "BATTLEFIELD", "to": "GRAVEYARD",
            "last_known": SimpleNamespace(controller=other, types={CardType.CREATURE})})
        trigger = SimpleNamespace(source=source, event=event, controller=own)
        mine = _trigger_condition(Event.OTHER_OWN_CREATURE_DIES)
        either = _trigger_condition(Event.OTHER_CREATURE_DIES)
        opposing = _trigger_condition(Event.OPPOSING_CREATURE_DIES)
        self.assertFalse(mine.matches_trigger(trigger, None))
        self.assertTrue(either.matches_trigger(trigger, None))
        self.assertTrue(opposing.matches_trigger(trigger, None))
        event.payload["last_known"].controller = own
        self.assertTrue(mine.matches_trigger(trigger, None))
        self.assertFalse(opposing.matches_trigger(trigger, None))
        event.source = source
        self.assertFalse(mine.matches_trigger(trigger, None))
        self.assertFalse(either.matches_trigger(trigger, None))
        self.assertTrue(dict(TacticalSemanticEncoder().condition(opposing).attributes)["opposing_only"])

    def test_ordered_rule_triggers_and_cost(self):
        events = (Event.OTHER_OWN_CREATURE_DIES, Event.OTHER_CREATURE_DIES,
                  Event.OPPOSING_CREATURE_DIES, Event.SELF_ENTERS)
        activation = Activation("{1}", Program("death_cost", (Command(Op.DRAW, 1),)),
                                sacrifice_subtype=CardSubtype.GOBLIN)
        rule = self.creature(activations=(activation,), triggers=tuple(
            Trigger(event, Program(f"death_{i}", (Command(Op.DRAW, 1),)))
            for i, event in enumerate(events)))
        cpp = compile_card(rule)
        self.assertIn(".sacrifice_subtype = Subtype::goblin", cpp)
        order = [cpp.index("Event::" + event.name.lower()) for event in events]
        self.assertEqual(order, sorted(order))
        card = _build_card(rule)
        self.assertEqual({t.key for t in card.triggers}, {f"death_{i}" for i in range(4)})
        ability, = [a for a in card.abilities if not a.is_spell]
        cost, = ability.cost_subdefs
        slot, = cost.slots
        self.assertEqual(slot.key, "sacrifice")
        effect, = cost.effects
        self.assertIsInstance(effect, SacrificeEffect)
        spec = SacrificeCreatureSpec(CardSubtype.GOBLIN)
        self.assertEqual(TacticalSemanticEncoder().predicate(spec).kind, "card_target")

    def test_combined_cost_rejected(self):
        rule = self.creature(activations=(Activation("{1}", Program("bad", (Command(Op.DRAW, 1),)),
                                      tap=True, sacrifice_subtype=CardSubtype.GOBLIN),))
        with self.assertRaises(ValueError):
            compile_card(rule)
