"""Contract tests for the original schema-9 definitions and reusable decoder."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from build_catalogs import read_catalogs
from catalog_compiler import ir
from catalog_compiler.paths import legacy_definitions_path
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from catalog_manifest import identity_rows, identity_sha256
from legacy_catalog import LIMIT, prepare

TOOLS = Path(__file__).resolve().parent
NATIVE = TOOLS.parent / "native"


class LegacyDefinitionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = json.loads(legacy_definitions_path(TOOLS).read_text(encoding="utf-8-sig"))
        cls.cards = cls.batch["cards"]
        cls.enums = native_enums(NATIVE)
        cls.ids = identity_rows(NATIVE, read_catalogs(NATIVE / "generated"))[:LIMIT]

    def card(self, predicate):
        return deepcopy(next(c for c in self.cards if predicate(c)))

    def decode(self, row):
        return decode_card(row, row["id"], ir, self.enums, version=9)

    def test_exact_identity_prefix(self):
        self.assertEqual(self.batch["schema_version"], 9)
        self.assertEqual(len(self.cards), LIMIT)
        actual = [{"id": c["id"], "name": c["name"], "native_id": n}
                  for n, c in enumerate(self.cards, 1)]
        self.assertEqual(actual, self.ids)
        self.assertEqual(identity_sha256(actual),
                         "4389bbfdbbce58f1a60d6dcca58797a2e2bfe504d55fbca431b86735131bdbfd")

    def test_every_definition_decodes_and_lowers(self):
        for row in self.cards:
            with self.subTest(id=row["id"]):
                result = compile_card(self.decode(row))
                self.assertIn("rule_" + row["id"], result)

    def test_verifier_rejects_reordered_input(self):
        bad = deepcopy(self.batch)
        bad["cards"][0], bad["cards"][1] = bad["cards"][1], bad["cards"][0]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original native ID order"):
                prepare(NATIVE, self.ids, Path(directory) / "out.inc", p)

    def test_attack_binding_and_event_required(self):
        row = self.card(lambda c: any(t["program"]["commands"][0]["op"] ==
                         "CREATE_ATTACKING_TOKENS" for t in c.get("triggers", [])))
        original = deepcopy(row)
        del row["triggers"][0]["binding"]
        with self.assertRaisesRegex(ValueError, "captured player"):
            self.decode(row)
        original["triggers"][0]["event"] = "COMBAT_DAMAGE_PLAYER"
        with self.assertRaisesRegex(ValueError, "attack event"):
            self.decode(original)

    def test_sacrifice_suspension_standalone(self):
        row = self.card(lambda c: any(t["program"]["commands"][0]["op"] ==
                         "FORCE_SACRIFICE" for t in c.get("triggers", [])))
        row["triggers"][0]["program"]["commands"].append({"op":"DRAW","amount":1})
        with self.assertRaisesRegex(ValueError, "standalone"):
            self.decode(row)

    def test_payment_first_option_must_match_printed_cost(self):
        row = self.card(lambda c: bool(c.get("payment_options")))
        row["payment_options"][0]["mana"] = "{99}"
        with self.assertRaises(ValueError):
            compile_card(self.decode(row))

    def test_layer_malformed_keyword_operand(self):
        row = self.card(lambda c: c.get("program", {}).get("commands", [{}])[0].get("op") == "APPLY_LAYERS")
        row["program"]["commands"][0]["layers"][0]["grant"] = False
        with self.assertRaises(ValueError):
            self.decode(row)

    def test_new_native_roles_do_not_bypass_neural_gate(self):
        self.assertEqual(classify(self.decode(self.card(lambda c: c.get("token"))))[0],"token_creature")
        optional=self.card(lambda c: any(t.get("optional") for t in c.get("triggers", [])))
        compile_card(self.decode(optional))
        self.assertEqual(classify(self.decode(optional))[0],"composed_permanent")
        row=self.card(lambda c: bool(c.get("payment_options")))
        compile_card(self.decode(row))
        with self.assertRaisesRegex(ValueError, "neural projection"):
            classify(self.decode(row))

    def test_unknown_field_is_not_ignored(self):
        row = deepcopy(self.cards[0])
        row["not_an_engine_field"] = True
        with self.assertRaises(ValueError):
            self.decode(row)


if __name__ == "__main__":
    unittest.main()
