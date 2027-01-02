"""C34: strict schema-9 decoding for land and permanent entry replacements."""
import unittest
from enum import Enum
from types import SimpleNamespace
import catalog_input as loader

ENUMS = SimpleNamespace(CardType=Enum("CardType", "LAND CREATURE INSTANT SORCERY ARTIFACT ENCHANTMENT"),
                        ManaType=Enum("ManaType", "WHITE BLUE BLACK RED GREEN COLORLESS"),
                        CardSubtype=Enum("CardSubtype", "GATE FOREST"))
RULES = SimpleNamespace(RuleCard=lambda **kw: SimpleNamespace(**kw),
                       ManaProduction=lambda color, **kw: SimpleNamespace(color=color, **kw))

LAND = {"id":"fixture_land", "name":"Fixture Land", "kind":"LAND",
        "mana_abilities":[{"color":"BLUE"}, {"color":"RED"}]}

class LandEntryTests(unittest.TestCase):
    def decode(self, raw):
        return loader.decode_card(raw, "fixture", RULES, ENUMS, version=9)
    def test_explicit_mana_is_not_a_cast(self):
        card = self.decode(LAND)
        self.assertIsNone(card.mana)
        self.assertEqual(card.colors, ())
        self.assertEqual([p.color.name for p in card.mana_abilities], ["BLUE","RED"])
        self.assertFalse(card.enters_tapped)
    def test_entry_aliases(self):
        for fields in ({"enters_tapped":True}, {"entry_modifiers":[{"enters_tapped":True}]}):
            self.assertTrue(self.decode({**LAND, **fields}).enters_tapped)
            creature = {"id":"fixture_creature", "name":"Fixture Creature", "kind":"CREATURE",
                        "mana":"{1}", "power":2, "toughness":2}
            self.assertTrue(self.decode({**creature, **fields}).enters_tapped)
    def test_reject_unsupported_entry(self):
        for fields in ({"enters_tapped":1}, {"entry_modifiers":[]},
                       {"entry_modifiers":[{"enters_tapped":True,"condition":{}}]},
                       {"entry_modifiers":[{"enters_tapped":True},{"enters_tapped":True}]},
                       {"enters_tapped":True,"entry_modifiers":[{"enters_tapped":True}]},
                       {"entry_modifiers":[{"counters":[{"type":"PLUS_ONE_PLUS_ONE","amount":2}]}]}):
            with self.subTest(fields=fields), self.assertRaises(loader.InputError):
                self.decode({**LAND, **fields})
    def test_gate_subtype(self):
        self.assertEqual(self.decode({**LAND, "subtypes": ["GATE"]}).subtypes, (ENUMS.CardSubtype.GATE,))
    def test_reject_unsupported_land(self):
        for fields in ({"mana":"{0}"}, {"subtypes":["FOREST"]}, {"mana_abilities":[{"color":"COLORLESS"}]},
                       {"mana_abilities":[{"color":"BLUE","amount":2}]}):
            with self.subTest(fields=fields), self.assertRaises(loader.InputError):
                self.decode({**LAND, **fields})

if __name__ == "__main__":
    unittest.main()
