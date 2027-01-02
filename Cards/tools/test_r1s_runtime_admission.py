"""Runtime catalog admission does not depend on a legacy neural witness."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_catalogs import read_catalogs
from catalog_compiler import ir
from catalog_compiler.neural_tables import classify
from catalog_compiler.runtime_admission import MARKER, verify_semantic
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.paths import legacy_definitions_path
from catalog_input import decode_card
from rules_ir.legacy_adapter import audit
from stage_native_catalog import screen, merge_screened
from stage_r1_catalog import stage

TOOLS=Path(__file__).resolve().parent
NATIVE=TOOLS.parent/'native'
FIXTURE=TOOLS/'rules_ir/fixtures/r1s_runtime.json'


class RuntimeAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enums=native_enums(NATIVE)
        cls.raw=json.loads(FIXTURE.read_text())['cards']

    def test_decouple_screen_merge_and_stage(self):
        token={'id':'r1s_probe_token','name':'R1S Probe Token','kind':'CREATURE',
               'mana':'{0}','power':1,'toughness':1,'token':True,'token_color':'GREEN',
               'triggers':[{'event':'SELF_ENTERS','program':{'commands':[{'op':'GAIN_LIFE','amount':1}]}}]}
        producer={'id':'r1s_probe_creator','name':'R1S Probe Creator','kind':'SORCERY',
                  'mana':'{G}','program':{'commands':[{'op':'CREATE_TOKENS','amount':1,'token':token['id']}]}}
        creature=self.raw[-1]
        with self.assertRaises(ValueError):
            classify(decode_card(creature,'fixture',ir,self.enums,version=9))
        # Neither the main classifier nor its token registry alias may be
        # invoked on this path, even if they fail for every card.
        with tempfile.TemporaryDirectory() as temp, \
             patch('stage_native_catalog.classify',side_effect=AssertionError('legacy classification')), \
             patch('catalog_compiler.token_registry.classify',side_effect=AssertionError('legacy token classification')), \
             patch('stage_r1_catalog.compile_catalog',side_effect=AssertionError('legacy neural compilation')):
            root=Path(temp)
            source=root/'draft.json'
            source.write_text(json.dumps({'schema_version':9,'cards':[creature,token,producer]}))
            s=screen(NATIVE,source,root/'screened',runtime_only=True)
            self.assertEqual(s['selected_count'],2)
            self.assertEqual(s['token_dependency_count'],1)
            merge=merge_screened(NATIVE,[root/'screened/selected_definitions.json'],root/'merged',runtime_only=True)
            self.assertEqual(merge['unique_count'],3)
            summary=stage(NATIVE,legacy_definitions_path(TOOLS),[root/'merged/selected_definitions.json'],root/'stage',runtime_only=True)
            self.assertTrue(summary['runtime_only'])
            self.assertFalse(summary['neural_ready'])
            self.assertFalse(summary['installable'])
            self.assertEqual(summary['staged_count'],116)
            self.assertEqual(summary['blocked_bodies'],0)
            rules=(root/'stage/generated/rule_definitions.inc').read_text()
            self.assertIn(MARKER,rules)
            self.assertIn('{}, // R1S Mana Trigger',(root/'stage/generated/encoder_catalog.inc').read_text())
            self.assertNotIn(MARKER,read_catalogs(NATIVE/'generated')['rule_definitions.inc'])

    def test_typed_predicates(self):
        for raw in self.raw:
            card=decode_card(raw,'fixture',ir,self.enums,version=9)
            verify_semantic(card,self.enums)
        target=self.raw[0]
        bad=dict(target,program=dict(target['program'],target='CREATURE'))
        with self.assertRaisesRegex(ValueError,'TARGET_LIFE requires a player target'):
            decode_card(bad,'fixture',ir,self.enums,version=9)
        aggregate=self.raw[3]
        command=aggregate['program']['commands'][0]
        query=dict(command['condition'],zone='GRAVEYARD')
        bad=dict(aggregate,program={'commands':[dict(command,condition=query)]})
        with self.assertRaisesRegex(ValueError,'power sum requires battlefield creature'):
            decode_card(bad,'fixture',ir,self.enums,version=9)


if __name__=='__main__':
    unittest.main()
