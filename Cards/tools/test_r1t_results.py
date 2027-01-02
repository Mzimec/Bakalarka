"""Regression tests for synchronous effect results and selected library objects."""
import json
from pathlib import Path
from copy import deepcopy
import unittest

from catalog_compiler import ir
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.runtime_admission import verify_semantic
from catalog_input import decode_card

TOOLS=Path(__file__).resolve().parent
FIXTURE=TOOLS/'rules_ir/fixtures/r1t_results.json'


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums=native_enums(TOOLS.parent/'native')
        cls.raw=json.loads(FIXTURE.read_text())['cards']

    def decode(self, raw):
        return decode_card(raw,'fixture',ir,self.enums,version=9)

    def test_effect_results_are_lexical_and_not_neural_witnesses(self):
        for raw in self.raw:
            card=self.decode(raw)
            verify_semantic(card,self.enums)
            plan=ir.validate_scalar_frame(card.program.commands,None,'spell')
            self.assertEqual(len(plan),1)
            self.assertEqual(plan[0].producer_index,0)
            self.assertEqual(plan[0].readers[0].command_index,1)
            with self.assertRaisesRegex(ValueError,'legacy neural projection'):
                classify(card)

    def test_invalid_result_def_use(self):
        for change in ('before','unused','duplicate','unsupported'):
            raw=deepcopy(self.raw[0])
            rows=raw['program']['commands']
            if change=='before': rows.reverse()
            elif change=='unused': rows.pop()
            elif change=='duplicate': rows.insert(1,deepcopy(rows[0]))
            else: rows[0]['op']='GAIN_LIFE'
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decode(raw)

    def test_conditional_and_selected_object_cards(self):
        for set_code, key in [('tdm','trade_route_envoy'),('blb','fabled_passage')]:
            data=json.loads((TOOLS/f'catalog_batches/set_catalogs/{set_code}.json').read_text(encoding='utf-8-sig'))
            raw=next(c for c in data['cards'] if c['id']==key)
            c=self.decode(raw)
            verify_semantic(c,self.enums)
            with self.assertRaisesRegex(ValueError,'legacy neural projection'):
                classify(c)
            if set_code=='tdm':
                self.assertEqual(c.triggers[0].program.commands[1].condition.field,ir.PredicateField.SCALAR_RESULT)
            else:
                self.assertEqual(c.activations[0].program.commands[0].search.post_untap_minimum_lands,4)
                bad=deepcopy(raw)
                bad['activations'][0]['program']['commands'][-1]['recipient']='OTHER_OBJECT'
                with self.assertRaises(ValueError):
                    self.decode(bad)

if __name__=='__main__':
    unittest.main()
