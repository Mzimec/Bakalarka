"""Schema-9 command normalization is strict; it never drops unknown operands."""
import unittest
from enum import Enum
from types import SimpleNamespace
import catalog_input as loader

RULES = SimpleNamespace(
    Op=Enum("Op", " ".join(loader.OPS)),
    Duration=Enum("Duration", "UNTIL_CLEANUP"),
    Target=Enum("Target", "CREATURE PLAYER ARTIFACT ENCHANTMENT"),
    RecipientController=Enum("RecipientController", "ANY OWN OPPOSING"),
    Command=lambda op, **kw: SimpleNamespace(op=op, **kw),
    Program=lambda key, commands, **kw: SimpleNamespace(key=key, commands=commands, **kw),
    CreatureGroup=lambda controller, **kw: SimpleNamespace(controller=controller, **kw),
)

def decode(command, target="CREATURE", version=9, role="spell"):
    return loader.decode_program({"target": target, "commands": [command]}, "fixture", "fixture",
                                 RULES, role=role, version=version,
                                 trigger_event="SELF_ENTERS" if role == "trigger" else None).commands[0]


class CommandTests(unittest.TestCase):
    def test_keyword_spell_alias(self):
        cmd = decode({"op": "GRANT_KEYWORD", "keyword": "first_strike", "duration": "END_OF_TURN"})
        self.assertEqual((cmd.op.name, cmd.amount, cmd.toughness, cmd.grant_keywords),
                         ("ADJUST_STATS", 0, 0, ("first strike",)))

    def test_group_keyword_and_stats(self):
        group = {"op": "GRANT_KEYWORDS", "keywords": ["haste", "lifelink"],
                 "duration": "UNTIL_CLEANUP", "group": {"controller": "OWN", "minimum_power": 0}}
        cmd = decode(group, target=None)
        self.assertEqual(cmd.op.name, "MODIFY_GROUP")
        self.assertEqual(cmd.group.minimum_power, 0)
        self.assertEqual(cmd.grant_keywords, ("haste", "lifelink"))
        cmd = decode({"op": "MODIFY_STATS", "power": 2, "toughness": 1,
                      "duration": "END_OF_TURN", "recipient": "FRIENDLY_CREATURES"}, target=None)
        self.assertEqual((cmd.op.name, cmd.group.controller.name, cmd.amount, cmd.toughness),
                         ("MODIFY_GROUP", "OWN", 2, 1))
        cmd = decode({"op": "MODIFY_GROUP", "amount": 1, "toughness": 0,
                      "duration": "UNTIL_CLEANUP", "group": {"controller": "OWN"},
                      "grant_keywords": ["haste"]}, target=None)
        self.assertEqual(cmd.grant_keywords, ("haste",))

    def test_self_grant(self):
        raw = {"op": "GRANT_KEYWORD", "keyword": "haste",
               "recipient": "SELF", "duration": "END_OF_TURN"}
        self.assertEqual(decode(raw, target=None, role="activation").op.name, "ADJUST_STATS")
        with self.assertRaises(loader.InputError):
            decode(raw)
        with self.assertRaises(loader.InputError):
            decode(raw, target=None)

    def test_counter_and_return(self):
        raw = {"op": "ADD_COUNTERS", "counter": "+1/+1", "amount": 2}
        for role in ("spell", "activation", "trigger"):
            self.assertEqual(decode(raw, role=role).op.name, "PLUS_COUNTER")
            self.assertEqual(decode({"op": "RETURN_TO_HAND"}, role=role).op.name, "RETURN_TO_HAND")
        self.assertEqual(decode({**raw, "recipient": "SELF"}, target=None, role="activation").amount, 2)
        self.assertEqual(decode({"op": "DEAL_DAMAGE", "amount": 2}).op.name, "DAMAGE")

    def test_reject_unsupported(self):
        base = {"op": "GRANT_KEYWORDS", "keywords": ["haste"], "duration": "END_OF_TURN"}
        for bad in ({**base, "duration": "FOREVER"}, {**base, "keywords": []},
                    {**base, "keywords": ["first strike", "first_strike"]},
                    {**base, "keywords": ["menace"]}, {**base, "condition": {}},
                    {**base, "recipient": "CREATED_TOKENS"},
                    {**base, "group": {"controller": "OWN"}}, {**base, "group": None},
                    {"op": "DRAW", "amount": 1, "grant_keywords": ["haste"]},
                    {"op": "ADD_COUNTERS", "amount": 1, "counter": "stun"},
                    {"op": "ADD_COUNTERS", "amount": 1, "counter": "+1/+1", "recipient": "SELF"},
                    {"op": "ADD_COUNTERS", "amount": 1, "counter": "+1/+1", "counter_type": "+1/+1"},
                    {"op": "ADJUST_STATS", "amount": 0, "toughness": 0, "duration": "UNTIL_CLEANUP"}):
            with self.subTest(bad=bad), self.assertRaises(loader.InputError):
                decode(bad)
        for raw in (base, {"op": "RETURN_TO_HAND"}, {"op": "PLUS_COUNTER", "amount": 1}):
            with self.assertRaises(loader.InputError):
                decode(raw, version=8)
        with self.assertRaises(loader.InputError):
            decode({"op": "RETURN_TO_HAND"}, target="PLAYER")
        with self.assertRaises(loader.InputError):
            loader.decode_program({"target": "CREATURE", "commands": [
                {"op": "DESTROY"}, {"op": "RETURN_TO_HAND"}]}, "fixture", "fixture",
                RULES, role="spell", version=9)


if __name__ == "__main__":
    unittest.main()
