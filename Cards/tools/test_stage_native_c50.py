"""Catalog size and schema-5 semantic model compatibility are separate contracts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_catalogs import FILES, check_definition_capacity, read_catalogs
from stage_catalog_capacity import stage_capacity
from stage_native_catalog import compile_catalog, require_model_family, stage

NATIVE = Path(__file__).resolve().parents[1] / "native"


class CapacityTests(unittest.TestCase):
    def test_native_id_storage(self):
        check_definition_capacity(65535)
        for bad in (0, 65536, -1, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_definition_capacity(bad)

    def test_semantic_capacity_and_identity_only_guard(self):
        baseline = read_catalogs(NATIVE / "generated")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "capacity"
            report = stage_capacity(NATIVE, [], out, 512)
            self.assertEqual(report["generated_count"], 512)
            self.assertEqual(report["semantic_input_width"], 336)
            self.assertFalse(report["semantic_catalog_has_identity_column_limit"])
            self.assertFalse(report["identity_only_supported"])
            self.assertEqual(report["catalog_model_families"], ["semantic"])
            self.assertEqual(report["identity_only_overflow"], 176)
            self.assertTrue(report["model_dimensions_unchanged"])
            self.assertEqual(report["id_order"], "passed")
            self.assertEqual(report["appended"][-1]["native_id"], 512)
            self.assertFalse(report["installable"])
            self.assertEqual(report["mode"], "synthetic_capacity_fixture_only")
            self.assertEqual(set(read_catalogs(out / "generated")), set(FILES))
            self.assertEqual(len(report["catalog_fingerprint_sha256"]), 64)
            require_model_family(report, "semantic")
            with self.assertRaisesRegex(ValueError, "identity-only model requires 512"):
                stage(NATIVE, [out / "capacity_definitions.json"], root / "rejected",
                      model_family="identity_only")
            self.assertFalse((root / "rejected").exists())
            generated, repeated = compile_catalog(NATIVE, [out / "capacity_definitions.json"])
            self.assertEqual(repeated["catalog_fingerprint_sha256"], report["catalog_fingerprint_sha256"])
            self.assertEqual(generated, read_catalogs(out / "generated"))
            self.assertEqual(read_catalogs(NATIVE / "generated"), baseline)

    def test_identity_only_supported_below_width(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "stage"
            p = Path(temp) / "one.json"
            p.write_text(json.dumps({"schema_version":9,"cards":[
                {"id":"c50_small", "name":"C50 Small", "kind":"CREATURE",
                 "mana":"{G}", "power":1, "toughness":1}]}), encoding="utf-8")
            report = stage(NATIVE,[p],out,model_family="identity_only")
            self.assertTrue(report["identity_only_supported"])
            self.assertEqual(report["requested_model_family"], "identity_only")


if __name__ == "__main__":
    unittest.main()
