"""Schema 9 group characteristic decoding (no installed cards required)."""
import unittest
from types import SimpleNamespace
from enum import Enum
import catalog_input as loader

RULES = SimpleNamespace(RecipientController=Enum("RecipientController", "ANY OWN OPPOSING"),
                        CreatureGroup=lambda controller, **kw: SimpleNamespace(controller=controller, **kw))
ENUMS = SimpleNamespace(CardSubtype=Enum("CardSubtype", "ELF CHOSEN_CREATURE_TYPE"))


class GroupFilterTests(unittest.TestCase):
    def decode(self, version=9, **kw):
        return loader.decode_group(dict(controller="OWN", **kw), "group", RULES, ENUMS, version=version)

    def test_bounds_and_keywords(self):
        group = self.decode(required_keywords=["Flying", "Reach"], excluded_keywords=["haste"],
                            minimum_power=-1, maximum_power=0, minimum_toughness=2, maximum_toughness=3)
        self.assertEqual(group.required_keywords, ("flying", "reach"))
        self.assertEqual(group.excluded_keywords, ("haste",))
        self.assertEqual((group.minimum_power, group.maximum_power), (-1, 0))
        self.assertEqual((group.minimum_toughness, group.maximum_toughness), (2, 3))

    def test_reject_invalid(self):
        for fields in (dict(minimum_power=2, maximum_power=1), dict(maximum_toughness=True),
                       dict(minimum_power=-32769), dict(maximum_power=32768), dict(minimum_power=None),
                       dict(required_keywords=["flying", "FLYING"]), dict(required_keywords=["unknown"]),
                       dict(required_keywords=["reach"], excluded_keywords=["Reach"]),
                       dict(subtype="CHOSEN_CREATURE_TYPE"), dict(subtype={"chosen_value": "type"})):
            with self.subTest(fields=fields), self.assertRaises(loader.InputError):
                self.decode(**fields)

    def test_schema8_unchanged(self):
        self.assertEqual(self.decode(version=8, subtype="ELF").subtype.name, "ELF")
        with self.assertRaises(loader.InputError):
            self.decode(version=8, maximum_power=0)


if __name__ == "__main__":
    unittest.main()
