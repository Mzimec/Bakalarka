"""Native/reference lowering contracts for standalone permanents and cost scopes."""
import unittest

from game.ai.evaluation.semantic_encoding import CardSemanticEncoder, TacticalSemanticEncoder
from game.cards.control_cards import _build_card, ScopedTargetSpec, SacrificeKindSpec
from game.cards.rule_catalog import Activation, Command, Event, Op, Program, RuleCard, RecipientController, SacrificeKind, Target, Trigger
from game.enums import CardType, ManaType, TurnPhase, ZoneType
from game.game_state import Card
from native.tools.catalog.generate_encoder_catalog import fixture, add, POLICY, COLORS, PriorityDecisionRequest, PlayerActionBuilder, template
from native.tools.catalog.generate_rule_catalog import compile_card


class PermanentExtensionsTest(unittest.TestCase):
    def permanent(self, kind, **kw):
        return RuleCard("catalog_permanent_adapter_probe", "Catalog Permanent Adapter Probe",
                        "{2}", kind, ManaType.COLORLESS, "", **kw)

    def test_standalone_permanent_types(self):
        for kind, field in ((CardType.ARTIFACT, "artifact"), (CardType.ENCHANTMENT, "non_aura_enchantment")):
            rule = self.permanent(kind, triggers=(
                Trigger(Event.SELF_ENTERS, Program("permanent_enter", (Command(Op.DRAW, 1),))),))
            cpp = compile_card(rule)
            self.assertIn(".effect = Effect::permanent", cpp)
            self.assertIn(f".{field} = true", cpp)
            definition = _build_card(rule)
            self.assertEqual(definition.types, frozenset({kind}))
            self.assertEqual(len(definition.triggers), 1)
            self.assertEqual(len([ability for ability in definition.abilities if ability.is_spell]), 1)

    def test_scoped_target_candidates_and_semantics(self):
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        ally = add(state, "Nest Robber", ZoneType.BATTLEFIELD)
        enemy = add(state, "Sworn Guardian", ZoneType.BATTLEFIELD, 1)
        for relation, expected in ((RecipientController.OWN, {ally}), (RecipientController.OPPOSING, {enemy})):
            spec = ScopedTargetSpec(Target.CREATURE, relation)
            self.assertEqual(set(spec.generate_candidates(ally, own, state)), expected)
            self.assertFalse(set(spec.generate_candidates(ally, own, state, expected)))
            for encoder in (CardSemanticEncoder(), TacticalSemanticEncoder()):
                self.assertEqual(encoder.predicate(spec).kind, "card_target")
        self.assertEqual(set(ScopedTargetSpec(Target.PLAYER, RecipientController.OPPOSING)
                             .generate_candidates(ally, own, state)), {state.players[1]})
        rule = self.permanent(CardType.ARTIFACT, activations=(Activation("{0}", Program(
            "directed", (Command(Op.DAMAGE, 1),), Target.PLAYER,
            target_relation=RecipientController.OPPOSING)),))
        self.assertIn("TargetSpec{Target::player, Relation::opposing}", compile_card(rule))

    def test_self_and_creature_sacrifice_binding(self):
        for kind in (SacrificeKind.SELF, SacrificeKind.CREATURE, SacrificeKind.OTHER_CREATURE):
            rule = self.permanent(CardType.ARTIFACT, activations=(Activation("{1}", Program(
                "sacrifice_it", (Command(Op.DRAW, 1),)), sacrifice_kind=kind),))
            self.assertIn(f".sacrifice_kind = SacrificeKind::{kind.name.lower()}", compile_card(rule))
            state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
            source = Card(_build_card(rule), own, is_token=False)
            own.add_card(source, ZoneType.BATTLEFIELD)
            ally = add(state, "Nest Robber", ZoneType.BATTLEFIELD)
            add(state, "Sworn Guardian", ZoneType.BATTLEFIELD, 1)
            own.mana_pool.add({color: 12 for color in COLORS})
            expected = {source} if kind is SacrificeKind.SELF else {ally}
            spec = SacrificeKindSpec(kind)
            self.assertEqual(set(spec.generate_candidates(source, own, state)), expected)
            request = PriorityDecisionRequest(state, own)
            offered = [option for option in request.option_space(POLICY) if getattr(option, "source", None) is source]
            self.assertTrue(offered)
            builder = PlayerActionBuilder(request)
            for option in offered:
                self.assertEqual(template(builder.action(option).describe()).bindings[2], 1)

    def test_noncreature_creature_event_rejected(self):
        rule = self.permanent(CardType.ENCHANTMENT, triggers=(Trigger(
            Event.SELF_DIES, Program("invalid", (Command(Op.DRAW, 1),))),))
        with self.assertRaisesRegex(ValueError, "creature-only event"):
            compile_card(rule)


if __name__ == "__main__":
    unittest.main()
