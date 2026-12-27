"""Regression tests for the standalone catalog compiler; stdlib only."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from build_catalogs import read_catalogs, shared_ids
from catalog_compiler.lower import mana_forms
from catalog_compiler.vocabulary import ManaType
from catalog_manifest import identity_rows
from stage_native_rules import RULE_FILES, compile_rules, stage

TOOLS = Path(__file__).resolve().parent
NATIVE = TOOLS.parent / "native"
FIXTURE = TOOLS / "catalog_examples/c35_native_rules.json"


class NativeRulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = read_catalogs(NATIVE / "generated")
        cls.installed = identity_rows(NATIVE, cls.baseline)
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "stage"

    def batch(self, cards, version=9, name="batch.json"):
        path = self.root / name
        path.write_text(json.dumps({"schema_version": version, "cards": cards}), encoding="utf-8")
        return path

    def card(self, index=0, **updates):
        row = copy.deepcopy(self.fixture["cards"][index])
        row.update(updates)
        return row

    def test_exact_prefix_and_append_order(self):
        generated, summary = compile_rules(NATIVE, [FIXTURE])
        for filename in RULE_FILES:
            self.assertTrue(generated[filename].startswith(self.baseline[filename]))
        self.assertEqual(shared_ids(generated[RULE_FILES[1]]),
                         shared_ids(self.baseline[RULE_FILES[1]]) + [c["id"] for c in self.fixture["cards"]])
        self.assertEqual([row["native_id"] for row in summary["appended"]],
                         list(range(len(self.installed) + 1, len(self.installed) + 8)))

    def test_rule_mechanisms_and_escaped_subtype(self):
        generated, summary = compile_rules(NATIVE, [FIXTURE])
        code = generated[RULE_FILES[0]][len(self.baseline[RULE_FILES[0]]):]
        for literal in (".enters_tapped = true", "Event::self_enters", "Relation::opposing",
                        ".maximum_power = 2", "Subtype::rabbit", "Subtype::catalog_kw_class",
                        "StaticRecipient::other_own_creatures", "Op::modify_group",
                        ".granted_keywords = trample", ".add_x_to_immediate = true",
                        "SpellMode c35_probe_modes_modes"):
            self.assertIn(literal, code)
        self.assertEqual([row["id"] for row in summary["appended"] if row["requires_dynamic_recipe"]],
                         ["c35_probe_x", "c35_probe_modes"])

    def test_output_is_rules_only_and_live_unchanged(self):
        summary = stage(NATIVE, [FIXTURE], self.output)
        self.assertFalse(summary["installable"])
        self.assertFalse(summary["neural_ready"])
        self.assertEqual(set(p.name for p in self.output.iterdir()), {*RULE_FILES, "summary.json"})
        self.assertEqual(read_catalogs(NATIVE / "generated"), self.baseline)

    def test_multiple_batch_order(self):
        first = self.batch([self.card(1)], name="first.json")
        second = self.batch([self.card(0)], name="second.json")
        _, summary = compile_rules(NATIVE, [first, second])
        self.assertEqual([r["id"] for r in summary["appended"]],
                         [self.card(1)["id"], self.card(0)["id"]])

    def test_installed_id_and_casefolded_name_rejected(self):
        for updates in ({"id": self.installed[0]["id"]},
                        {"name": self.installed[0]["name"].upper()}, {"id": "count"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                compile_rules(NATIVE, [self.batch([self.card(**updates)])])

    def test_duplicate_batch_and_cpp_keyword_rejected(self):
        batch = self.batch([self.card()])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compile_rules(NATIVE, [batch, batch])
        with self.assertRaisesRegex(ValueError, r"reserved C\+\+ identifier"):
            compile_rules(NATIVE, [self.batch([self.card(id="class")])])

    def test_generated_declaration_collision_rejected(self):
        first = self.card(id="c35_collision")
        second = self.card(id="c35_collision_name", name="C35 Collision Two")
        with self.assertRaisesRegex(ValueError, "colliding generated declarations"):
            compile_rules(NATIVE, [self.batch([first, second])])

    def test_unknown_dynamic_subtype_and_unsupported_effect_rejected(self):
        for subtype in ("UNAVAILABLE_SUBTYPE_C35", "CHOSEN_CREATURE_TYPE"):
            with self.subTest(subtype=subtype), self.assertRaises(ValueError):
                compile_rules(NATIVE, [self.batch([self.card(1, subtypes=[subtype])])])
        bad = self.card(0, triggers=[{"event": "SELF_ENTERS", "program": {
            "commands": [{"op": "UNSUPPORTED_EFFECT"}]}}])
        with self.assertRaises(ValueError):
            stage(NATIVE, [self.batch([bad])], self.output)
        self.assertFalse(self.output.exists())

    def test_schema_version_and_duplicate_json_key_rejected(self):
        with self.assertRaises(ValueError):
            compile_rules(NATIVE, [self.batch([self.card()], version=10)])
        path = self.root / "duplicate.json"
        path.write_text('{"schema_version":9,"schema_version":8,"cards":[]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            compile_rules(NATIVE, [path])

    def test_output_protection(self):
        with self.assertRaisesRegex(ValueError, "outside the live native"):
            stage(NATIVE, [FIXTURE], NATIVE / "generated" / "c35")
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "fresh output"):
            stage(NATIVE, [FIXTURE], self.output)

    def test_parity_gate(self):
        staged, _ = compile_rules(NATIVE, [FIXTURE])
        reference = self.root / "reference"
        reference.mkdir()
        for name, value in staged.items():
            (reference / name).write_text(value, encoding="utf-8")
        self.assertEqual(stage(NATIVE, [FIXTURE], self.output,
                               verify_against=reference)["legacy_parity"], "passed")
        (reference / RULE_FILES[0]).write_text("different", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "parity mismatch"):
            stage(NATIVE, [FIXTURE], self.root / "second", verify_against=reference)
        self.assertFalse((self.root / "second").exists())

    def test_mana_is_fixed_or_x_without_gameplay(self):
        form, = mana_forms("{3}{U}{G}{X}", ManaType.BLUE)
        self.assertEqual((form.colored, form.generic, form.life, form.per_x),
                         ((0, 1, 0, 0, 1), 3, 0, 1))
        for cost in ("{U/B}", "{W/P}", "{C}", "{256}", "{X}{X}", "WU"):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                mana_forms(cost, ManaType.WHITE)

    def test_cli_with_gameplay_imports_forbidden(self):
        # Isolated interpreter: prohibit gameplay imports even if a checkout
        # happens to be present in the caller's environment.
        code = """
import builtins, runpy, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split(".")[0] in ("game", "native", "helper", "immutabledict"):
        raise AssertionError("unexpected gameplay import: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
sys.path.insert(0, sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        result = subprocess.run([sys.executable, "-I", "-S", "-c", code,
                                 str(TOOLS), str(TOOLS / "stage_native_rules.py"),
                                 "--definitions", str(FIXTURE), "--output", str(self.output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.output / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
