"""Schema-8 source rule, selection and semantic contracts in the reference runtime."""
from types import SimpleNamespace
import unittest

from game.ai.evaluation.semantic_encoding import CardSemanticEncoder, TacticalSemanticEncoder
from game.cards.control_cards import _build_card, _command, _group_members, StaticStatSpec
from game.cards.rule_catalog import (Command, CreatureGroup, Duration, Op, Program, RecipientController,
                                    RuleCard, StaticModifier, StaticRecipient, Target)
from game.enums import CardSubtype, CardType, ManaType, TurnPhase, ZoneType
from game.game_state import Card
from native.tools.catalog.generate_encoder_catalog import fixture, add
from native.tools.catalog.generate_rule_catalog import compile_card


class ContinuousExtensionsTest(unittest.TestCase):
    def creature(self, **kw):
        return RuleCard("catalog_continuous_adapter_probe", "Catalog Continuous Adapter Probe",
                        "{2}{W}", CardType.CREATURE, ManaType.WHITE, "", power=2, toughness=4, **kw)

    def test_static_lowering_and_live_selection(self):
        modifier = StaticModifier(StaticRecipient.OTHER_OWN_CREATURES, power=2, toughness=1,
                                  required_keywords=("flying",))
        rule = self.creature(continuous=(modifier,))
        cpp = compile_card(rule)
        self.assertIn(".recipient = StaticRecipient::other_own_creatures", cpp)
        self.assertIn(".required_keywords = flying", cpp)
        self.assertIn(".continuous = catalog_continuous_adapter_probe_continuous", cpp)
        definition = _build_card(rule)
        binding, = definition.continuous_effects
        self.assertIsInstance(binding.target_spec, StaticStatSpec)
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        source = Card(definition, own, is_token=False)
        own.add_card(source, ZoneType.BATTLEFIELD)
        # Existing fixtures supply known nonflying creatures; use a local
        # definition for the positive case rather than relying on card names.
        flyer_definition = _build_card(self.creature(keywords=("flying",)))
        flyer = Card(flyer_definition, own, is_token=False)
        own.add_card(flyer, ZoneType.BATTLEFIELD)
        enemy = Card(flyer_definition, state.players[1], is_token=False)
        state.players[1].add_card(enemy, ZoneType.BATTLEFIELD)
        add(state, "Nest Robber", ZoneType.BATTLEFIELD)
        self.assertEqual(set(binding.target_spec.generate_candidates(source, own, state)), {flyer})
        for encoder in (CardSemanticEncoder(), TacticalSemanticEncoder()):
            tree = encoder.encode(definition)
            self.assertNotIn("unsupported_continuous_effects", tree.unknowns)
            node, = [child for child in tree.children if child.kind == "modify_stat"]
            self.assertEqual(dict(node.attributes)["power"], 2)

    def test_self_life_threshold(self):
        rule = self.creature(continuous=(StaticModifier(StaticRecipient.SELF, power=1, minimum_life=21),))
        self.assertIn(".minimum_life = 21", compile_card(rule))
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        source = Card(_build_card(rule), own, is_token=False)
        own.add_card(source, ZoneType.BATTLEFIELD)
        spec, = source.definition.continuous_effects
        own.health = 20
        self.assertEqual(tuple(spec.target_spec.generate_candidates(source, own, state)), ())
        own.health = 21
        self.assertEqual(tuple(spec.target_spec.generate_candidates(source, own, state)), (source,))

    def test_group_is_nontargeted_and_fixes_incarnations_at_resolution(self):
        group = CreatureGroup(RecipientController.OPPOSING, excluded_keywords=("flying",))
        command = Command(Op.MODIFY_GROUP, amount=2, toughness=1, duration=Duration.UNTIL_CLEANUP, group=group)
        rule = RuleCard("catalog_group_adapter_probe", "Catalog Group Adapter Probe", "{1}{G}",
                        CardType.INSTANT, ManaType.GREEN, "", program=Program("group_test", (command,)))
        cpp = compile_card(rule)
        self.assertIn("Op::modify_group", cpp)
        self.assertIn("PlayerSelector::opponent", cpp)
        self.assertIn(".excluded_keywords = flying", cpp)
        state, own = fixture(TurnPhase.PRECOMBAT_MAIN)
        source = add(state, "Nest Robber", ZoneType.BATTLEFIELD)
        enemy = add(state, "Sworn Guardian", ZoneType.BATTLEFIELD, 1)
        context = SimpleNamespace(source=source, controller=own)
        self.assertEqual(_group_members(state, context, group), (enemy,))
        effect = _command(command, "group_test", None)
        operation, = effect.to_operations(state, context)
        self.assertEqual(operation.targets, (enemy,))
        add(state, "Nest Robber", ZoneType.BATTLEFIELD, 1)
        self.assertEqual(operation.targets, (enemy,))
        semantic = TacticalSemanticEncoder().effect(effect)
        self.assertEqual(semantic.kind, "modify_stat")
        self.assertTrue(dict(semantic.attributes)["opposing_only"])
        self.assertEqual(dict(semantic.attributes)["scope"], "query_at_resolution")

    def test_invalid_direct_ir(self):
        group = CreatureGroup(RecipientController.OWN)
        for command, target in (
            (Command(Op.MODIFY_GROUP, 1, duration=Duration.UNTIL_CLEANUP, group=group), Target.CREATURE),
            (Command(Op.DESTROY_GROUP, amount=1, group=group), None),
            (Command(Op.DRAW, amount=1, group=group), None),
        ):
            rule = RuleCard("catalog_bad_group", "Catalog Bad Group", "{1}{G}", CardType.SORCERY,
                            ManaType.GREEN, "", program=Program("bad_group", (command,), target))
            with self.assertRaises(ValueError):
                compile_card(rule)
        rule = self.creature(continuous=(StaticModifier(StaticRecipient.SELF, power=1, subtype=CardSubtype.ELF),))
        with self.assertRaises(ValueError):
            compile_card(rule)


if __name__ == "__main__":
    unittest.main()
