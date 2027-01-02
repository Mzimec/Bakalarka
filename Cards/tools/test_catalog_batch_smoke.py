"""Full-batch validation using existing synthetic catalog fixtures.

No published set is authored, generated or installed by these tests.
"""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from build_catalogs import read_catalogs
from stage_native_catalog import compile_catalog
import test_typed_result_frame as native_tests

TOOLS = Path(__file__).resolve().parent
NATIVE = TOOLS.parent / "native"
FIXTURES = (
    TOOLS / "catalog_examples/c36_native_neural.json",
    TOOLS / "catalog_examples/c37_mana_neural.json",
    *(TOOLS / f"catalog_compiler/probe/c{n}_primitives.json" for n in (52, 53, 54)),
)


class ReviewedBatchSmokeTests(unittest.TestCase):
    compiler = native_tests.NativeFrameTests.compiler

    @classmethod
    def setUpClass(cls):
        cls.baseline = read_catalogs(NATIVE / "generated")
        cls.tables, cls.report = compile_catalog(NATIVE, FIXTURES)
        cls.expected_ids = [r["id"] for source in FIXTURES
                            for r in json.loads(source.read_text(encoding="utf-8"))["cards"]]

    def test_append_order_and_complete_tables(self):
        self.assertEqual(len(self.expected_ids), 37)
        self.assertEqual(len(set(self.expected_ids)), 37)
        self.assertEqual(set(self.tables), set(self.baseline))
        report = self.report
        start = report["existing_count"] + 1
        self.assertEqual(report["generated_count"], report["existing_count"] + 37)
        self.assertEqual([x["id"] for x in report["appended"]], self.expected_ids)
        self.assertEqual([x["native_id"] for x in report["appended"]], list(range(start, start + 37)))
        self.assertTrue(report["neural_ready"])
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertFalse(report["installable"])
        self.assertEqual(read_catalogs(NATIVE / "generated"), self.baseline)

    def test_staged_rule_and_encoder_translation_units(self):
        compiler, msvc = self.compiler()
        with tempfile.TemporaryDirectory() as directory:
            native = Path(directory) / "native"
            shutil.copytree(NATIVE, native)
            for name, content in self.tables.items():
                (native / "generated" / name).write_text(content, encoding="utf-8", newline="\n")
            includes = [native, native / "api", native / "rules", native / "engine"]
            if msvc:
                flags = ["/nologo", "/std:c++20", "/EHsc", "/Zs", "/DCARDS_BUILD_DLL",
                         *(f"/I{p}" for p in includes)]
            else:
                flags = ["-std=c++20", "-fsyntax-only", "-DCARDS_BUILD_DLL",
                         *(f"-I{p}" for p in includes)]
            # These two compile independently in the source checkout. This
            # is not an engine link, an entity encoder test or runtime parity.
            for relative in ("rules/card_rules.cpp", "model/encoder.cpp"):
                with self.subTest(source=relative):
                    run = subprocess.run([*compiler, *flags, str(native / relative)], cwd=native,
                                         capture_output=True, text=True, timeout=120)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(read_catalogs(NATIVE / "generated"), self.baseline)


if __name__ == "__main__":
    unittest.main()
