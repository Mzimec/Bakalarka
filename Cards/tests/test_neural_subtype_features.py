from enum import Enum
import unittest

from game.enums import CardSubtype
from game.ai.training.subtype_features import (
    NEURAL_SUBTYPE_COLUMNS, NEURAL_SUBTYPE_MEMBERS, neural_subtype_members, neural_subtype_mask,
)


class NeuralSubtypeTests(unittest.TestCase):
    def test_current_members_match_frozen_prefix(self):
        self.assertEqual(len(NEURAL_SUBTYPE_COLUMNS), 48)
        self.assertEqual(tuple(member.name for member in NEURAL_SUBTYPE_MEMBERS), NEURAL_SUBTYPE_COLUMNS)
        self.assertEqual(tuple(member.name for member in CardSubtype)[:48], NEURAL_SUBTYPE_COLUMNS)
        self.assertEqual(neural_subtype_mask(NEURAL_SUBTYPE_COLUMNS), (1 << 48) - 1)

    def test_appended_rule_members_do_not_shift_features(self):
        extended = Enum("Extended", NEURAL_SUBTYPE_COLUMNS + ("SYNTHETIC_01", "SYNTHETIC_02"))
        self.assertEqual(tuple(item.name for item in neural_subtype_members(extended)), NEURAL_SUBTYPE_COLUMNS)
        self.assertEqual(neural_subtype_mask(("ARCHER", "GRIFFIN", "SYNTHETIC_02"), enum_type=extended),
                         (1 << 47) | 1)
        self.assertEqual(neural_subtype_mask(("SYNTHETIC_01",), enum_type=extended), 0)

    def test_reordered_or_missing_members_fail(self):
        for names in (tuple(reversed(NEURAL_SUBTYPE_COLUMNS)), NEURAL_SUBTYPE_COLUMNS[:-1]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                neural_subtype_members(Enum("Bad", names))

    def test_undeclared_members_are_not_silently_projected(self):
        with self.assertRaisesRegex(ValueError, "undeclared"):
            neural_subtype_mask(("NOT_DECLARED",))
        self.assertEqual(neural_subtype_mask(("ARCHER", "ARCHER")), 1)


if __name__ == "__main__":
    unittest.main()
