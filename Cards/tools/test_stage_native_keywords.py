"""Reusable triggered-keyword and flash compiler contracts."""
from copy import deepcopy
from math import log1p
import json
from pathlib import Path
import re
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.keywords import projected_card
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import NeuralCompiler, kind
from catalog_compiler.semantic_rows import KINDS, NUMBERS, WIDTH, rows
from catalog_compiler.program_projection import trigger_trees
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog


NATIVE = Path(__file__).resolve().parents[1] / "native"


def creature(key, keywords):
    return {"id":key,"name":key.replace("_"," ").title(),"kind":"CREATURE",
            "mana":"{1}{U}","power":2,"toughness":2,"subtypes":["WIZARD"],"keywords":keywords}


class KeywordCompilerTests(unittest.TestCase):
    def decode(self, row):
        return decode_card(row,row["id"],ir,native_enums(NATIVE),version=9)

    def test_native_registry_not_double_trigger(self):
        card=self.decode(creature("kw_probe",["prowess"]))
        self.assertEqual(card.triggers,())
        cpp=compile_card(card)
        self.assertIn(".keywords = prowess",cpp)
        self.assertNotIn(".triggers = ",cpp)
        p=projected_card(card)
        self.assertEqual(len(p.triggers),1)
        self.assertEqual(p.triggers[0].event,ir.Event.NONCREATURE_CAST)
        self.assertEqual(p.triggers[0].program.commands,(ir.Command(
            ir.Op.ADJUST_STATS,amount=1,toughness=1,duration=ir.Duration.UNTIL_CLEANUP),))
        tree,commands=trigger_trees(p.triggers[0])
        self.assertEqual(commands[0].kind,"modify_stat")
        self.assertIn("NONCREATURE_SPELL",repr(tree))
        self.assertTrue(all(len(r)==WIDTH for r in rows(tree)))

    def test_flash_permanent_timing(self):
        row=creature("kw_flash",["flash","prowess"])
        card=self.decode(row)
        self.assertTrue(card.flash)
        self.assertIn(".instant = true",compile_card(card))
        self.assertEqual(card.keywords,("prowess",))
        row["flash"]=False
        with self.assertRaises(ValueError):self.decode(row)

    def test_native_layer_grant_and_removal(self):
        row={"id":"kw_layer","name":"Keyword Layer","kind":"INSTANT","mana":"{U}",
             "program":{"target":"CREATURE","commands":[{"op":"APPLY_LAYERS","duration":"UNTIL_CLEANUP",
             "layers":[{"layer":"KEYWORD","grant":["prowess"]}]}]}}
        cpp=compile_card(self.decode(row))
        self.assertIn("CharacteristicLayer::keyword, 0, 0, prowess, 0",cpp)
        row["program"]["commands"][0]["layers"]=[{"layer":"KEYWORD","remove":["prowess"]}]
        self.assertIn("CharacteristicLayer::keyword, 0, 0, 0, prowess",compile_card(self.decode(row)))

    def test_mobilize_not_silently_ignored(self):
        row=creature("kw_delayed",[])
        row["mobilize"]=2
        real=self.decode(row)
        self.assertEqual(len(real.triggers),1)
        self.assertEqual(real.triggers[0].program.commands[0].delay,"SACRIFICE")
        self.assertEqual(real.triggers[0].program.commands[0].amount,2)
        row["mobilize"]={"op":"COUNT","zone":"GRAVEYARD"}
        with self.assertRaises(ValueError):self.decode(row)

    def test_stage_semantic_and_abi(self):
        cards=[creature("kw_prowess",["prowess"]),creature("kw_flash",["flash","prowess"])]
        with tempfile.TemporaryDirectory() as d:
            batch=Path(d)/"batch.json"
            batch.write_text(json.dumps({"schema_version":9,"cards":cards}),encoding="utf-8")
            generated,report=compile_catalog(NATIVE,[batch])
            self.assertTrue(report["model_dimensions_unchanged"])
            self.assertEqual(report["existing_count"]+2,report["generated_count"])
            self.assertEqual(report["id_order"],"passed")
            p=NeuralCompiler(generated)
            match=re.search(r"#define CARDS_PROWESS_STACK_BUNDLE (\d+)",generated["entity_catalog.inc"])
            self.assertIsNotNone(match)
            bundle=int(match[1])
            command, *children=p.pool.decode(bundle)
            self.assertEqual(kind(command),"modify_stat")
            self.assertEqual([kind(c) for c in children],["modifier","modifier"])
            for i,c in zip((p.ids["Kw Prowess"],p.ids["Kw Flash"]),cards):
                self.assertEqual(p.base["card_templates"][i][0][17],1)
                self.assertEqual(p.base["card_templates"][i][0][19],len(c["keywords"]))
                for schema in (2,3,4):
                    self.assertEqual(p.base[f"cards_v{schema}"][i][3],[bundle])
            flash=p.ids["Kw Flash"]
            timing=2*len(KINDS)+3+2*NUMBERS.index("sorcery_speed")
            spell=2*len(KINDS)+3+2*NUMBERS.index("spell")
            action=p.base["spell_v4"][flash][1]
            self.assertTrue(any(kind(r)=="ability" and r[spell]==log1p(1) and r[timing]==0
                                and r[timing+1]==log1p(1) for r in p.pool.decode(action)))


if __name__=="__main__":
    unittest.main()
