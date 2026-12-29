"""Regression cases for reusable static keywords, auras and sacrifice costs."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog, merge_screened

NATIVE=Path(__file__).resolve().parents[1]/"native"
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/keyword_static_primitives.json"

class C51Tests(unittest.TestCase):
    def setUp(self):
        self.rows=json.loads(FIXTURE.read_text())["cards"]
        self.enums=native_enums(NATIVE)
    def decode(self,row):
        return decode_card(row,"C51",ir,self.enums,version=9)
    def test_generic_permanents(self):
        for row in self.rows:
            with self.subTest(id=row["id"]):
                card=self.decode(row)
                self.assertEqual(classify(card)[0],"composed_permanent")
                self.assertTrue(compile_card(card))
        self.assertEqual(self.decode(self.rows[0]).continuous[0].grant_keywords,("trample",))
        self.assertEqual(self.decode(self.rows[1]).continuous[0].condition.field.name,"SOURCE_COUNTERS")
        self.assertEqual(self.decode(self.rows[2]).aura.grant_keywords,("flying",))
        self.assertIs(self.decode(self.rows[3]).activations[0].sacrifice_kind,ir.SacrificeKind.SELF)
    def test_fail_closed(self):
        for bad in ({"stat":"KEYWORDS","remove":["flying"]},{"stat":"KEYWORDS","add":["prowess"]}):
            row=deepcopy(self.rows[0]);row["continuous"][0]["modifiers"][1]=bad
            with self.assertRaises(ValueError):compile_card(self.decode(row))
        row=deepcopy(self.rows[2]);row["continuous"][0].update(prohibit=["ATTACK","BLOCK"],restrict_combat=False)
        with self.assertRaises(ValueError):self.decode(row)
        row=deepcopy(self.rows[0]);row["continuous"][0]["required_keywords"]=["flying"]
        with self.assertRaises(ValueError):compile_card(self.decode(row))
    def test_projection(self):
        _,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertEqual(report["staged_count"],report["existing_count"]+4)
        self.assertTrue(report["model_dimensions_unchanged"])
        self.assertEqual(report["id_order"],"passed")
    def test_prior_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=root/"order.json"
            ids=[self.rows[3]["id"],self.rows[0]["id"]]
            manifest.write_text(json.dumps({"schema_version":9,"ids":ids}))
            report=merge_screened(NATIVE,[FIXTURE],root/"merged",prior_order=manifest)
            self.assertEqual([r["id"] for r in report["cards"][:2]],ids)
            manifest.write_text(json.dumps({"schema_version":9,"ids":ids+ids}))
            with self.assertRaises(ValueError):merge_screened(NATIVE,[FIXTURE],root/"bad",prior_order=manifest)

if __name__=="__main__":unittest.main()
