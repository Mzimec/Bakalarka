import json
from pathlib import Path
import tempfile
import unittest

from build_catalogs import (NEURAL_SUBTYPE_COLUMNS, native_subtype_names,
                            native_subtype_identifier, reference_subtypes, require_neural_subtype_abi)
from stage_catalog_subtypes import declared_labels, normalized_label, plan_extension, unified_patch


class SubtypeExtensionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ref = self.root / "ref"
        self.native = self.root / "native"
        (self.ref / "game/ai/training").mkdir(parents=True)
        (self.native / "rules").mkdir(parents=True)
        self.py = self.ref / "game/enums.py"
        self.cpp = self.native / "rules/card_rules.hpp"
        self.py.write_text("from enum import Enum, auto\nclass CardSubtype(Enum):\n"
                           + "".join(f"    {label} = auto()\n" for label in NEURAL_SUBTYPE_COLUMNS)
                           + "\nclass CardType(Enum):\n    RESERVED_CATEGORY = auto()\n")
        # Native ordering is deliberately different.
        self.cpp.write_text("enum class Subtype : unsigned { none, "
                            + ", ".join(label.lower() for label in reversed(NEURAL_SUBTYPE_COLUMNS))
                            + ", count }; constexpr unsigned subtype_capacity = 512;")
        (self.ref / "game/ai/training/subtype_features.py").write_text(
            "NEURAL_SUBTYPE_COLUMNS = " + repr(NEURAL_SUBTYPE_COLUMNS) + "\n")

    def test_append_order_and_source_untouched(self):
        old_py, old_cpp, new_py, new_cpp, names, count, capacity = plan_extension(
            self.ref, self.native, ["SYNTH_Z", "synth_a", "SYNTH_Z", "ARCHER"])
        self.assertEqual(names, ["SYNTH_A", "SYNTH_Z"])
        self.assertEqual((count, capacity), (48, 512))
        self.assertEqual(self.py.read_text(), old_py)
        self.assertEqual(self.cpp.read_text(), old_cpp)
        self.py.write_text(new_py)
        self.cpp.write_text(new_cpp)
        self.assertEqual(reference_subtypes(self.ref), list(NEURAL_SUBTYPE_COLUMNS) + names)
        self.assertEqual(native_subtype_names(self.native),
                         [label.lower() for label in reversed(NEURAL_SUBTYPE_COLUMNS)] + ["synth_a", "synth_z"])
        repeat = plan_extension(self.ref, self.native, names)
        self.assertEqual(repeat[4], [])
        self.assertEqual(unified_patch(repeat[0], repeat[2], "Cards/game/enums.py"), "")

    def test_projection_collision_and_reserved_names_fail(self):
        with self.assertRaisesRegex(ValueError, "modeled category"):
            plan_extension(self.ref, self.native, ["RESERVED_CATEGORY"])
        for bad in ("count", "NONE", "TWO WORDS", "1BAD", "Å"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalized_label(bad)

    def test_cpp_keyword_mapping_keeps_logical_identity(self):
        _, _, new_py, new_cpp, names, _, _ = plan_extension(self.ref, self.native, ["CLASS", "AND"])
        self.assertEqual(names, ["AND", "CLASS"])
        self.assertIn("catalog_kw_class,", new_cpp)
        self.assertEqual(native_subtype_identifier("CLASS"), "catalog_kw_class")
        self.py.write_text(new_py)
        self.cpp.write_text(new_cpp)
        self.assertEqual(reference_subtypes(self.ref)[-2:], names)
        self.assertEqual(native_subtype_names(self.native)[-2:], ["and", "class"])
        with self.assertRaises(ValueError):
            plan_extension(self.ref, self.native, ["CATALOG_KW_CLASS"])
        self.cpp.write_text(new_cpp.replace("catalog_kw_class", "class"))
        with self.assertRaisesRegex(ValueError, "unescaped"):
            native_subtype_names(self.native)

    def test_vocabulary_drift_fails(self):
        self.cpp.write_text(self.cpp.read_text().replace("archer", "other"))
        with self.assertRaisesRegex(ValueError, "vocabularies differ"):
            plan_extension(self.ref, self.native, ["SYNTH"])

    def test_neural_vocabulary_drift_fails(self):
        (self.ref / "game/ai/training/subtype_features.py").write_text("NEURAL_SUBTYPE_COLUMNS = ()\n")
        with self.assertRaisesRegex(ValueError, "frozen subtype"):
            plan_extension(self.ref, self.native, ["SYNTH"])
        with self.assertRaisesRegex(ValueError, "frozen neural subtype"):
            require_neural_subtype_abi(self.ref)

    def test_capacity_boundary(self):
        additions = [f"RESEARCH_{i}" for i in range(463)]
        self.assertEqual(len(plan_extension(self.ref, self.native, additions)[4]), 463)
        with self.assertRaisesRegex(ValueError, "capacity exceeded"):
            plan_extension(self.ref, self.native, additions + ["EXTRA"])

    def test_inventory_uses_only_declared_metadata(self):
        source = self.root / "source.json"
        source.write_text(json.dumps({"cards": [
            {"subtypes": ["TEST_A", "Test_B", "bad label"],
             "description": "TEST_Z", "program": {"group": {"subtype": "TEST_A", "any_subtypes": ["TEST_C"]}}},
            {"activations": [{"sacrifice_subtype": "TEST_B"}]},
        ]}))
        labels, invalid = declared_labels([source])
        self.assertEqual(dict(labels), {"TEST_A": 2, "TEST_B": 2, "TEST_C": 1})
        self.assertEqual(sum(invalid.values()), 1)
        self.assertNotIn("TEST_Z", labels)


if __name__ == "__main__":
    unittest.main()
