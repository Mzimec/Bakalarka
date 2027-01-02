"""Schema 9 admission, ordered action recipes and cumulative identity checks."""
from enum import Enum
from types import SimpleNamespace
import json
import unittest

import catalog_input as loader
from catalog_capabilities import demands
from catalog_runtime_cases import generate_cases
from run_catalog_mana_batch import C23_PLAN
from run_catalog_trigger_batch import stage_manifest
from test_catalog_input import creature, make_rules, ENUMS
from test_catalog_trigger_extensions import BATCHES
from build_catalogs import check_overlay_recipes
from test_build_catalogs import make_catalogs


def decode(raw, version=9):
    return loader.decode_card(raw, "test", make_rules(), ENUMS, version=version)


class ManaExtensionsTest(unittest.TestCase):
    def test_order_and_schema_gate(self):
        raw = creature(mana_abilities=[dict(color="GREEN", amount=2),
                    dict(color="BLUE", power_threshold=3, enhanced_amount=4)])
        card = decode(raw)
        self.assertEqual([p.color.name for p in card.mana_abilities], ["GREEN", "BLUE"])
        self.assertEqual(card.mana_abilities[1].enhanced_amount, 4)
        self.assertIn("mana_condition:OWN_CREATURE_POWER", demands(raw))
        with self.assertRaises(loader.InputError):
            decode(raw, 8)

    def test_invalid_mana_productions(self):
        for rows in ([], [dict(color="GREEN"), dict(color="GREEN")],
                     [dict(color="COLORLESS")], [dict(color="BLUE", amount=0)],
                     [dict(color="BLUE", amount=True)], [dict(color="BLUE", power_threshold=4)],
                     [dict(color="BLUE", enhanced_amount=4)], [dict(color="BLUE", power_threshold=4, enhanced_amount=1)],
                     [dict(color="BLUE", power_threshold=0, enhanced_amount=2)]):
            with self.subTest(rows=rows), self.assertRaises(loader.InputError):
                decode(creature(mana_abilities=rows))
        mixed = decode(creature(mana_abilities=[dict(color="BLUE")],
            activations=[dict(mana="{0}", program=dict(commands=[dict(op="DRAW",amount=1)]))]))
        self.assertEqual(len(mixed.activations), 1)
        self.assertEqual(len(mixed.mana_abilities), 1)
        with self.assertRaises(loader.InputError):
            decode(dict(id="probe",name="Probe",kind="SORCERY",mana="{U}",
                program=dict(commands=[dict(op="DRAW",amount=1)]),mana_abilities=[dict(color="BLUE")]))

    def test_discount_filters_and_gate(self):
        raw = creature(continuous=[dict(recipient="OWN_CREATURE_SPELLS",generic_discount=2,
                                         subtype="ELF",required_keywords=["flying"])])
        self.assertEqual(decode(raw).continuous[0].generic_discount,2)
        self.assertEqual(decode(raw).continuous[0].subtype.name,"ELF")
        self.assertIn("static_recipient:OWN_CREATURE_SPELLS",demands(raw))
        with self.assertRaises(loader.InputError):
            decode(raw,8)
        with self.assertRaises(loader.InputError):
            decode(creature(continuous=[dict(recipient="OWN_SPELLS",power=1)]),8)

    def test_invalid_discounts(self):
        for row in (dict(recipient="OWN_SPELLS"),dict(recipient="OWN_SPELLS",generic_discount=0),
                    dict(recipient="OWN_SPELLS",generic_discount=9),
                    dict(recipient="OWN_SPELLS",generic_discount=1,power=0),
                    dict(recipient="OWN_ARTIFACT_SPELLS",generic_discount=1,subtype="ELF"),
                    dict(recipient="OWN_INSTANT_SORCERY_SPELLS",generic_discount=1,required_keywords=["flying"]),
                    dict(recipient="SELF",power=1,generic_discount=1)):
            with self.subTest(row=row), self.assertRaises(loader.InputError):
                decode(creature(continuous=[row]))

    def test_missing_mana_recipe_is_rejected(self):
        tables = make_catalogs((("sample_two", "Sample Two"),))
        overlay = [{"id": "sample_two", "name": "Sample Two", "has_activation": False,
                    "mana_abilities": ["GREEN", "BLUE"]}]
        def fill(source, table, row):
            marker = f"constexpr int {table}[] = {{\n"
            start = source.index(marker)
            end = source.index("};", start)
            return source[:start] + source[start:end].replace("{}, // Sample Two", row + ", // Sample Two") + source[end:]
        tables["encoder_catalog.inc"] = fill(tables["encoder_catalog.inc"], "spell_templates", "{true, 0}")
        for schema in (2, 3, 4):
            entity = fill(tables["entity_catalog.inc"], f"spell_v{schema}", "{true, 0}")
            tables["entity_catalog.inc"] = fill(entity, f"mana_v{schema}", "{{true, 0}, {true, 0}}")
        check_overlay_recipes(tables, overlay)
        tables["entity_catalog.inc"] = tables["entity_catalog.inc"].replace(
            "{{true, 0}, {true, 0}}, // Sample Two", "{{true, 0}}, // Sample Two", 1)
        with self.assertRaisesRegex(ValueError, "incomplete mana action recipes"):
            check_overlay_recipes(tables, overlay)

    def test_cumulative_manifest_and_tests(self):
        enums = SimpleNamespace(CardType=ENUMS.CardType, ManaType=ENUMS.ManaType,
                                CardSubtype=Enum("CardSubtype", "SCOUT ELF THOPTER"))
        ids = [card.id for card in loader.load_cards((BATCHES / "mana_lab_01.json",), make_rules(), enums)]
        self.assertEqual(len(ids),31)
        live = [{"id": f"base_{i}", "name": f"Base {i}", "native_id": i} for i in range(1,114)]
        previous,before,manifest,expected = stage_manifest(BATCHES.parents[1],live,plan=C23_PLAN)
        self.assertEqual((len(before),len(expected)),(334,365))
        self.assertEqual(expected[:334],before)
        self.assertEqual(manifest["batches"][:8],previous["batches"])
        case_path=BATCHES/"mana_lab_01_cases.json"
        used={slot["id"] for case in json.loads(case_path.read_text())["cases"] for slot in case["cards"]}
        lookup=[{"id":key,"native_id":i} for i,key in enumerate(sorted(set(ids)|used),1)]
        source,report=generate_cases([case_path],lookup,ids,require_coverage=True)
        self.assertEqual(len(report["cases"]),77)
        self.assertEqual(report["unexercised_overlay_ids"],[])
        self.assertIn("cards::activation_key(4, 0)",source)
        self.assertIn("controlled_since = 2",source)


if __name__ == "__main__":
    unittest.main()
