"""Legacy authoring paths accept both layouts and reject ambiguity."""
from pathlib import Path
import tempfile
import unittest

from catalog_compiler.paths import legacy_definitions_path


class LegacyPathTests(unittest.TestCase):
    def test_root_and_set_layouts(self):
        for relative in (
            "catalog_batches/legacy.json",
            "catalog_batches/set_catalogs/legacy.json",
            "catalog_batches/set_batches/legacy.json",
            "set_batches/legacy.json",
        ):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / relative
                path.parent.mkdir(parents=True)
                path.write_text("{}")
                self.assertEqual(legacy_definitions_path(root), path.resolve())

    def test_missing_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "exactly one"):
                legacy_definitions_path(root)
            for relative in ("catalog_batches/legacy.json",
                             "catalog_batches/set_catalogs/legacy.json"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                legacy_definitions_path(root)
