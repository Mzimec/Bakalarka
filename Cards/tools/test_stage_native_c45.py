"""Event filters, optional triggers, and damage reuse existing primitives."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.program_projection import trigger_trees, command_node, consumes_target
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/"native"
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/event_primitives.json"

def decode(row):
    return decode_card(row,"test",ir,native_enums(NATIVE),version=9)

class EventTests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]

    def test_captured_objects_and_relation(self):
        t,=decode(self.rows[0]).triggers
        self.assertIs(t.filter.controller,ir.RecipientController.OPPOSING)
        self.assertEqual(t.filter.subtype.name,"CAT")
        self.assertEqual(t.filter.minimum_power,2)
        self.assertTrue(t.filter.nontoken)
        cpp=compile_card(decode(self.rows[0]))
        for fragment in ("Relation::opposing","Subtype::cat",".minimum_power = 2",".nontoken = true"):
            self.assertIn(fragment,cpp)
        ability,_=trigger_trees(t)
        self.assertTrue(ability.children)

    def test_unknown_filters_rejected(self):
        for f in ({"controller":"UNKNOWN"},{"mana_value":"X"},{"subtypes":["CAT","DOG"]},{"token":True}):
            row=deepcopy(self.rows[0]);row["triggers"][0]["filter"]=f
            with self.subTest(f=f),self.assertRaises(ValueError):decode(row)
        row=deepcopy(self.rows[2]);row["triggers"][0]["filter"]["minimum_power"]=1
        with self.assertRaises(ValueError):decode(row)
        row=deepcopy(self.rows[0]);row["triggers"][0]["program"]["commands"]=[{"op":"CREATE_TOKENS","token":"GOBLIN","amount":1}]
        row["triggers"][0]["filter"].pop("token")
        with self.assertRaises(ValueError):decode(row)

    def test_optional_one_instruction_only(self):
        row=deepcopy(self.rows[0]);row["triggers"][0]["program"]["commands"][0]["optional"]=True
        t,=decode(row).triggers
        self.assertTrue(t.optional)
        self.assertEqual(classify(decode(row))[0],"composed_permanent")
        row["triggers"][0]["program"]["commands"].append({"op":"DRAW","amount":1})
        with self.assertRaises(ValueError):decode(row)

    def test_damage_is_not_target_or_life_loss(self):
        p=decode(self.rows[-1]).program
        c,=p.commands
        self.assertIs(c.op,ir.Op.DAMAGE)
        self.assertIs(c.player,ir.PlayerRecipient.OPPONENT)
        self.assertFalse(consumes_target(c,p.target))
        self.assertEqual(command_node(c,p.target).kind,"damage")
        row=deepcopy(self.rows[-1]);row["program"]["commands"][0]["recipient"]="ALL_PLAYERS"
        with self.assertRaises(ValueError):decode(row)

    def test_fixture_compile(self):
        generated,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertEqual(report["staged_count"],118)
        self.assertIn("Event::spell_cast",generated["rule_definitions.inc"])
        self.assertIn("Event::land_enters",generated["rule_definitions.inc"])
        self.assertIn("Op::damage",generated["rule_definitions.inc"])

if __name__=="__main__":unittest.main()
