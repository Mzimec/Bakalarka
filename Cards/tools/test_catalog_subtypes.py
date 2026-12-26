from pathlib import Path
import tempfile
import unittest

from build_catalogs import native_subtype_names
from run_catalog_subtype_probe import check_subtype_rows, reference_subtypes


class SubtypeTests(unittest.TestCase):
    def test_native_capability_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "rules").mkdir()
            header = root / "rules/card_rules.hpp"
            header.write_text("enum class Subtype : unsigned { none, wall, elf, count };")
            self.assertEqual(native_subtype_names(root), ["wall", "elf"])
            header.write_text("enum class Subtype : unsigned { none, wall, wall, count };")
            with self.assertRaisesRegex(ValueError, "invalid native Subtype"):
                native_subtype_names(root)

    def test_reference_column_order_and_high_bit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "game").mkdir()
            vocab = [f"TYPE_{i}" for i in range(40)]
            (root / "game/enums.py").write_text("class CardSubtype(Enum):\n" +
                "".join(f"    {name} = auto()\n" for name in vocab))
            self.assertEqual(reference_subtypes(root), vocab)
            card = {"name": "Synthetic", "subtypes": ["TYPE_1", "TYPE_39"]}
            mask = (1 << 1) | (1 << 39)
            source = "".join(
                f"constexpr CardEntityTemplate cards_v{v}[] = {{\n"
                f"    {{{mask}ULL, {{}}}}, // Synthetic\n}};\n" for v in (2, 3, 4))
            (root / "entity_catalog.inc").write_text(source)
            self.assertEqual(check_subtype_rows(root, vocab, card)["reference_mask"], mask)
            (root / "entity_catalog.inc").write_text(source.replace(f"{mask}ULL", "2ULL", 1))
            with self.assertRaisesRegex(ValueError, "differs from reference ordering"):
                check_subtype_rows(root, vocab, card)


if __name__ == "__main__":
    unittest.main()
