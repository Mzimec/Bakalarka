"""A mandatory resolution choice can reuse synchronous commands and token references."""
import copy
import json
from pathlib import Path
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE = Path(__file__).resolve().parents[1] / "native"
FIXTURE = NATIVE.parent / "tools/catalog_compiler/probe/c64_primitives.json"

class C64Tests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(FIXTURE.read_text())["cards"]
        self.enums = native_enums(NATIVE)

    def decode(self, row):
        return decode_card(row,"C64",ir,self.enums,version=9)

    def test_keyword_is_generic_branch(self):
        row = copy.deepcopy(self.rows[0])
        row["triggers"][0]["program"]["commands"] = [
            {"op":"COUNTER_OR_TOKEN","amount":2,"token":"token_white_spirit_2_2"}]
        keyword = copy.deepcopy(row)
        keyword["triggers"][0]["program"]["commands"] = [{"op":"ENDURE","recipient":"SELF","amount":2}]
        self.assertEqual(self.decode(row), self.decode(keyword))

    def test_invalid_compositions(self):
        for change in ("optional", "nonterminal", "target", "duplicate", "interrupt", "invalid_endure", "not_creature"):
            row = copy.deepcopy(self.rows[0])
            trigger = row["triggers"][0]
            program = trigger["program"]
            if change == "optional":
                trigger["optional"] = True
            elif change == "nonterminal":
                program["commands"].append({"op":"DRAW","amount":1})
            elif change == "target":
                program["target"] = "CREATURE"
            elif change == "duplicate":
                program["commands"] *= 2
            elif change == "interrupt":
                program["commands"].insert(0,{"op":"SCRY","amount":1})
            elif change == "invalid_endure":
                program["commands"][0] = {"op":"ENDURE","recipient":"SELF","amount":4}
            else:
                row["kind"] = "ENCHANTMENT"
                row.pop("power"); row.pop("toughness")
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decode(row)

    def test_all_tables(self):
        files,summary = compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(len(files),5)
        ids = {row["id"] for row in summary["appended"]}
        self.assertTrue({"c64_probe_choice","c64_probe_prefix",
                         "c64_probe_token"} <= ids)
        self.assertIn("Op::counter_or_token",files["rule_definitions.inc"])
        self.assertTrue(summary["neural_ready"])
        self.assertTrue(summary["model_dimensions_unchanged"])
