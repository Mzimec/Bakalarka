"""Independent executable command fixtures, semantic rows and native lowering."""
import unittest
from types import SimpleNamespace
from game.cards.control_cards import _command, _SequenceEffect
from game.cards.rule_catalog import Command, Duration, Op, Target, CreatureGroup, RecipientController, Program, RuleCard
from game.enums import CardType, ManaType, CounterType, ZoneType
from game.stat_type import STAT_KEYWORDS, STAT_POWER
from game.ai.evaluation.semantic_encoding import CardSemanticEncoder
from game.ai.training.entity_features import SEMANTIC_SIZE, semantic_rows
from native.tools.catalog.generate_rule_catalog import command_literal, compile_card


class CommandTests(unittest.TestCase):
    def effect(self, spec, slot="target"):
        effect = _command(spec, "fixture", slot)
        return effect

    def rows(self, effect):
        encoded = CardSemanticEncoder().effect(effect)
        self.assertFalse(encoded.unknowns)
        rows = semantic_rows(encoded.to_dict())
        self.assertTrue(all(len(row) == SEMANTIC_SIZE for row in rows))
        return rows

    def test_target_grant_runtime_operation(self):
        spec = Command(Op.ADJUST_STATS, 2, duration=Duration.UNTIL_CLEANUP,
                       grant_keywords=("lifelink", "haste"))
        effect = self.effect(spec)
        subject = object()
        source = object()
        ctx = SimpleNamespace(source=source, targets={"target": {"slot": {subject: 1}}})
        op, = effect.to_operations(None, ctx)
        self.assertEqual(op.targets, (subject,))
        self.assertEqual(op.modifiers[STAT_KEYWORDS][0].value, frozenset({"haste", "lifelink"}))
        self.assertEqual(op.modifiers[STAT_POWER][0].value, 2)
        self.assertIn(".granted_keywords = lifelink | haste", command_literal(spec, Target.CREATURE))
        self.assertNotEqual(self.rows(effect),
                            self.rows(self.effect(Command(Op.ADJUST_STATS, 2, duration=Duration.UNTIL_CLEANUP))))

    def test_group_keyword_neural_distinction(self):
        def effect(grant):
            return self.effect(Command(Op.MODIFY_GROUP, duration=Duration.UNTIL_CLEANUP,
                group=CreatureGroup(RecipientController.OWN, maximum_power=4), grant_keywords=(grant,)), None)
        self.assertNotEqual(self.rows(effect("haste")), self.rows(effect("lifelink")))
        self.assertIn(".granted_keywords = haste", command_literal(effect("haste").spec, None))

    def test_counters_and_return(self):
        counter = self.effect(Command(Op.PLUS_COUNTER, 2))
        returned = self.effect(Command(Op.RETURN_TO_HAND))
        subject = object()
        ctx = SimpleNamespace(source=object(), targets={"target": {"slot": {subject: 1}}})
        op, = counter.to_operations(None, ctx)
        self.assertIs(op.card, subject)
        self.assertIs(op.counter, CounterType.PLUS_ONE)
        self.assertEqual(op.amount, 2)
        moved, = returned.to_operations(None, ctx)
        self.assertIs(moved.card, subject)
        self.assertIs(moved.destination, ZoneType.HAND)
        # Ordered effects retain distinct semantic nodes and generate executable commands.
        self.assertNotEqual(self.rows(counter), self.rows(returned))
        forward = _SequenceEffect("sequence", (counter, returned), "target", "")
        self.assertEqual(len(CardSemanticEncoder().effect(forward).children), 2)
        self.assertIn("Op::plus_counter_target", command_literal(Command(Op.PLUS_COUNTER, 2), Target.CREATURE))
        self.assertIn("Zone::hand", command_literal(Command(Op.RETURN_TO_HAND), Target.CREATURE))
        program = Program("fixture_cmd", (Command(Op.PLUS_COUNTER, 2),), Target.CREATURE)
        card = RuleCard("fixture_counter_test", "Fixture Counter Test", "{1}", CardType.INSTANT,
                        ManaType.COLORLESS, "", colors=(), program=program)
        self.assertIn("Op::plus_counter_target", compile_card(card))

    def test_invalid_native_grants(self):
        for cmd in (Command(Op.DAMAGE, 1, grant_keywords=("haste",)),
                    Command(Op.ADJUST_STATS, duration=Duration.UNTIL_CLEANUP, grant_keywords=("menace",)),
                    Command(Op.ADJUST_STATS, duration=Duration.UNTIL_CLEANUP, grant_keywords=("haste", "haste"))):
            with self.assertRaises(ValueError):
                command_literal(cmd, Target.CREATURE)


if __name__ == "__main__":
    unittest.main()
