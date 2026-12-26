"""Regression tests for staging and checking authored catalog releases."""
import unittest
from pathlib import Path
import tempfile

import build_catalogs as build


def make_catalogs(extra=()):
    # Synthetic authored labels; none of these are existing game cards.
    labels = ["Sample One", *[name for _, name in extra]]
    rows = ["absent", *labels]

    def array(name, labels=None, dims="[]"):
        labels = rows if labels is None else labels
        return f"constexpr int {name}{dims} = {{\n" + "".join(
            f"    {{}}, // {label}\n" for label in labels
        ) + "};\n"

    encoder = 'constexpr std::string_view template_names[] = {\n' + "".join(
        f'    "{name}",\n' for name in labels
    ) + "};\n"
    encoder += "".join(array(name) for name in build.NAMED_ARRAYS["encoder_catalog.inc"])
    entity = "constexpr int entity_semantic_width = 100;\n"
    entity += "".join(array(name) for name in build.NAMED_ARRAYS["entity_catalog.inc"])
    entity += "".join(
        f"constexpr LiveProfile profiles_{v}[][2] = {{\n" + "    {},\n" * len(rows) + "};\n"
        for v in (3, 4)
    )
    return {
        "rule_definitions.inc": "".join(
            f'inline constexpr std::string_view rule_{key}_name = "{name}";\n'
            f'inline constexpr Definition rule_{key}{{}};\n'
            for key, name in extra
        ),
        "rule_card_order.inc": "".join(f"CARDS_SHARED_CARD({key})\n" for key, _ in extra),
        "encoder_catalog.inc": encoder,
        "entity_catalog.inc": entity,
        "ability_bundles.inc": array("ability_groups", dims="[][7]"),
    }


class CatalogAuditTests(unittest.TestCase):
    def setUp(self):
        self.base = make_catalogs()
        self.expanded = make_catalogs((("sample_two", "Sample Two"),))

    def test_baseline(self):
        result = build.audit(self.base, self.base)
        self.assertEqual(result["appended"], [])
        self.assertEqual(result["existing_count"], 1)
        self.assertTrue(all(not item["changed"] for item in result["files"].values()))

    def test_append(self):
        result = build.audit(self.base, self.expanded)
        self.assertEqual(result["appended"], [
            {"id": "sample_two", "name": "Sample Two", "native_id": 2},
        ])

    def test_renamed_id(self):
        self.expanded["encoder_catalog.inc"] = self.expanded["encoder_catalog.inc"].replace(
            '"Sample One"', '"Changed One"', 1)
        with self.assertRaisesRegex(ValueError, "changed existing order"):
            build.audit(self.base, self.expanded)

    def test_missing_model_row(self):
        self.expanded["entity_catalog.inc"] = self.expanded["entity_catalog.inc"].replace(
            "    {}, // Sample Two\n", "", 1)
        with self.assertRaisesRegex(ValueError, "does not match card ID order"):
            build.audit(self.base, self.expanded)

    def test_duplicate_shared_id(self):
        self.expanded["rule_card_order.inc"] += "CARDS_SHARED_CARD(sample_two)\n"
        with self.assertRaisesRegex(ValueError, "duplicate shared card IDs"):
            build.audit(self.base, self.expanded)

    def test_missing_rule_definition(self):
        self.expanded["rule_definitions.inc"] = self.expanded["rule_definitions.inc"].replace(
            "inline constexpr Definition rule_sample_two{};\n", "")
        with self.assertRaisesRegex(ValueError, "lacks its definition"):
            build.audit(self.base, self.expanded)

    def test_reordered_shared_ids(self):
        old = make_catalogs((("sample_two", "Sample Two"), ("sample_three", "Sample Three")))
        new = dict(old)
        new["rule_card_order.inc"] = "CARDS_SHARED_CARD(sample_three)\nCARDS_SHARED_CARD(sample_two)\n"
        with self.assertRaisesRegex(ValueError, "shared rule IDs changed"):
            build.audit(old, new)

    def test_missing_profile(self):
        self.expanded["entity_catalog.inc"] = self.expanded["entity_catalog.inc"].replace(
            "constexpr LiveProfile profiles_3[][2] = {\n    {},\n",
            "constexpr LiveProfile profiles_3[][2] = {\n")
        with self.assertRaisesRegex(ValueError, "profiles_3 has"):
            build.audit(self.base, self.expanded)

    def test_identity_width(self):
        self.expanded["entity_catalog.inc"] = self.expanded["entity_catalog.inc"].replace(
            "entity_semantic_width = 100", "entity_semantic_width = 1")
        result = build.audit(self.base, self.expanded)
        self.assertFalse(result["identity_supported"])
        self.assertEqual(result["identity_overflow"], 1)
        self.assertEqual(result["identity_capacity_remaining"], 0)

    def test_reference_worker(self):
        # Exercise the isolated import path and all five generator functions
        # without requiring the separately maintained reference worktree.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "reference"
            modules = reference / "native/tools/catalog"
            modules.mkdir(parents=True)
            out = root / "generated"
            out.mkdir()
            files = self.expanded
            (modules / "generate_rule_catalog.py").write_text(
                "def generated_files():\n    return " + repr({name: files[name] for name in (
                    "rule_definitions.inc", "rule_card_order.inc")}) + "\n", encoding="utf-8")
            (modules / "generate_encoder_catalog.py").write_text(
                "def catalog():\n    return " + repr(files["encoder_catalog.inc"].splitlines()) + "\n",
                encoding="utf-8")
            (modules / "generate_entity_catalog.py").write_text(
                "def catalogue():\n    return " + repr(files["entity_catalog.inc"].splitlines()) + "\n",
                encoding="utf-8")
            bundle = root / "generate_ability_bundles.py"
            bundle.write_text(
                "def catalogue():\n    return " + repr(files["ability_bundles.inc"].splitlines()) + "\n",
                encoding="utf-8")
            build.compile_reference(reference, bundle, out)
            actual = build.read_catalogs(out)
            self.assertEqual(actual, self.expanded)
            self.assertEqual(build.audit(self.base, actual)["generated_count"], 2)


if __name__ == "__main__":
    unittest.main()
