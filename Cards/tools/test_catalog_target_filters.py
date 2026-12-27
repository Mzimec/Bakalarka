"""Decode independent schema 9 target programs without a Python checkout."""
import unittest
from enum import Enum
from types import SimpleNamespace
import catalog_input as loader

RULES = SimpleNamespace(
    RecipientController=Enum("RecipientController", "ANY OWN OPPOSING"),
    Target=Enum("Target", "CREATURE PLAYER ARTIFACT ENCHANTMENT SPELL"),
    Op=Enum("Op", " ".join(loader.OPS)),
    CreatureGroup=lambda controller, **kw: SimpleNamespace(controller=controller, **kw),
    CreatureTargetFilter=lambda **kw: SimpleNamespace(**kw),
    Command=lambda op, **kw: SimpleNamespace(op=op, **kw),
    Program=lambda key, commands, **kw: SimpleNamespace(key=key, commands=commands, **kw),
)
ENUMS = SimpleNamespace(CardSubtype=Enum("CardSubtype", "ELF CHOSEN_CREATURE_TYPE"))


class TargetFilterDecodeTests(unittest.TestCase):
    def decode(self, *, role="spell", version=9, target="CREATURE", commands=None, **kw):
        raw = dict(target=target, commands=commands or [{"op": "DAMAGE", "amount": 1}], **kw)
        return loader.decode_program(raw, "fixture", "fixture", RULES, role=role, version=version,
                                     enums=ENUMS, allow_x=True,
                                     trigger_event="SELF_ENTERS" if role == "trigger" else None)

    def test_supported_fixed_program_roles(self):
        for role in ("spell", "activation", "trigger"):
            with self.subTest(role=role):
                program = self.decode(role=role, target_relation="OPPOSING",
                                      target_filter={"subtype": "ELF", "minimum_power": -1, "maximum_power": 0,
                                                     "required_keywords": ["Reach"], "excluded_keywords": ["haste"]})
                self.assertEqual(program.target_relation.name, "OPPOSING")
                f = program.target_filter
                self.assertEqual(f.subtype.name, "ELF")
                self.assertEqual((f.minimum_power, f.maximum_power), (-1, 0))
                self.assertEqual(f.required_keywords, ("reach",))
                self.assertEqual(f.excluded_keywords, ("haste",))

    def test_reject_unsupported_contexts(self):
        for options in (dict(version=8), dict(role="mode"), dict(target="PLAYER"),
                        dict(commands=[{"op": "DAMAGE", "amount": 1, "adds_x": True}])):
            with self.subTest(options=options), self.assertRaises(loader.InputError):
                self.decode(target_filter={"maximum_power": 0}, **options)

    def test_reject_contradictory_or_unbound_filter(self):
        for f in ({}, {"required_keywords": []}, {"minimum_power": True},
                  {"minimum_power": 1, "maximum_power": 0}, {"maximum_toughness": 32768},
                  {"required_keywords": ["flying"], "excluded_keywords": ["Flying"]},
                  {"subtype": "CHOSEN_CREATURE_TYPE"}, {"exclude_source": True}, {"controller": "OWN"}):
            with self.subTest(f=f), self.assertRaises(loader.InputError):
                self.decode(target_filter=f)

    def test_old_program(self):
        self.assertFalse(hasattr(self.decode(), "target_filter"))


if __name__ == "__main__":
    unittest.main()
