"""Append-only standalone neural catalog regression tests (stdlib only)."""
import copy
import json
from math import isclose
from pathlib import Path
import tempfile
import unittest

from build_catalogs import NAMED_ARRAYS, NEURAL_SUBTYPE_COLUMNS, array_body, read_catalogs
from catalog_compiler import ir
from catalog_compiler.neural_tables import (NeuralCompiler, PRINTED,
    aggregate, kind, PASSIVE, DRAW_ONE, GAIN_FOUR, SCHEMAS)
from catalog_compiler.semantic_rows import DEPTH, KINDS, NUMBERS, CATEGORIES
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog, normalize_reviewable, screen, stage

TOOLS = Path(__file__).resolve().parent
NATIVE = TOOLS.parent / "native"
FIXTURE = TOOLS / "catalog_examples/c36_native_neural.json"


class NativeCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = read_catalogs(NATIVE / "generated")
        cls.generated, cls.summary = compile_catalog(NATIVE, [FIXTURE])
        cls.n = cls.summary['existing_count'] + 1
        cls.probes = json.loads(FIXTURE.read_text())['cards']
        cls.compiler = NeuralCompiler(cls.generated)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def batch(self, entries):
        path = self.root / 'batch.json'
        path.write_text(json.dumps({'schema_version':9,'cards':entries}))
        return path

    def test_all_five_and_append_only(self):
        self.assertEqual(len(self.generated), 5)
        self.assertEqual(self.summary['generated_count'], self.n+4)
        self.assertTrue(self.summary['neural_ready'])
        self.assertFalse(self.summary['installable'])
        self.assertTrue(self.summary['model_dimensions_unchanged'])
        self.assertEqual([x['native_id'] for x in self.summary['appended']], list(range(self.n, self.n+5)))
        for filename, arrays in NAMED_ARRAYS.items():
            for array in arrays:
                self.assertTrue(array_body(self.generated[filename],array).startswith(array_body(self.base[filename],array)), array)
        for array in ('profiles_3','profiles_4','live_abilities','semantic_entries','semantic_rows','semantic_bundles','semantic_members','mechanic_signals','event_guards'):
            self.assertTrue(array_body(self.generated['entity_catalog.inc'],array).startswith(array_body(self.base['entity_catalog.inc'],array)),array)
        old = aggregate(PRINTED.search(self.base['entity_catalog.inc']).group(1))
        new = self.compiler.printed
        self.assertEqual([row[:self.n] for row in new], old)
        self.assertEqual(read_catalogs(NATIVE/'generated'),self.base)

    def test_projected_subtype_and_printed_fields(self):
        i = self.n
        for schema in SCHEMAS:
            self.assertEqual(self.compiler.base[f'cards_v{schema}'][i][0], 1 << NEURAL_SUBTYPE_COLUMNS.index('WIZARD'))
        self.assertEqual(self.summary['appended'][0]['projected_subtypes'], ['RABBIT'])
        fields = self.compiler.base['card_templates'][i][0]
        self.assertEqual(fields[9:14],[3,1,4,1,3])
        self.assertEqual(fields[32:38],[1,1,0,0,0,0])
        self.assertEqual(fields[38:52],[1,0,0,0,0,0,0,1,0,0,0,0,0,0])
        row, = [r for r in self.compiler.pool.decode(self.compiler.printed[0][i]) if kind(r)=='subtypes' and r[2*len(KINDS)+3+2*len(NUMBERS)+len(CATEGORIES['value'])] != 0]
        self.assertEqual(kind(row),'subtypes')
        self.assertEqual(fields[25],0)
        self.assertEqual(self.compiler.base['card_templates'][i+2][0][25],1)

    def test_trigger_rows_and_groups(self):
        for index,witness in ((3,DRAW_ONE),(4,GAIN_FOUR)):
            i, w = self.n+index, self.compiler.ids[witness]
            for schema in SCHEMAS:
                self.assertEqual(self.compiler.base[f'cards_v{schema}'][i][3], self.compiler.base[f'cards_v{schema}'][w][3])
                self.assertEqual(self.compiler.base[f'spell_v{schema}'][i], self.compiler.base[f'spell_v{schema}'][w])
            self.assertEqual(self.compiler.base['ability_groups'][i], self.compiler.base['ability_groups'][w])

    def test_lifelink_profiles_do_not_drop_trigger(self):
        for schema in (3,4):
            for index,bit in ((1,2),(4,4)):
                for profile in self.compiler.base[f'profiles_{schema}'][self.n+index]:
                    a,b = profile[0]
                    abilities = self.compiler.base['live_abilities'][a:b]
                    lifelink, = [row for row in abilities if row[4]==32 and self.compiler.base['mechanic_signals'][row[0][0]:row[0][1]] == [[0,6,-1,-1,-1,-1]]]
                    self.assertEqual(lifelink[3],bit)
                    if index == 4:
                        self.assertTrue(any(row[3]==2 for row in abilities))
                    printed = [row[3] for row in abilities if row[3]]
                    self.assertEqual(len(set(printed)),len(printed))

    def test_reference_printed_facts_match_witness(self):
        # A synthetic identity with the installed witness's printed facts:
        # only the numeric representation matters, not its name or ID.
        raw = dict(self.probes[0], mana='{1}{U}',power=1,toughness=3,
                   subtypes=['MERFOLK','WARRIOR'],keywords=[])
        compiler = NeuralCompiler(self.base)
        compiler.add(decode_card(raw,'probe',ir,native_enums(NATIVE),version=9))
        for schema in (0,1):
            actual = compiler.pool.decode(compiler.printed[schema][-1])
            expected = compiler.pool.decode(compiler.printed[schema][compiler.ids[PASSIVE]])
            self.assertEqual(len(actual),len(expected))
            for a,b in zip(actual,expected):
                self.assertTrue(all(isclose(x,y,abs_tol=1e-12) for x,y in zip(a,b)))

    def test_unsupported_fails_closed(self):
        bad = copy.deepcopy(self.probes[3])
        bad['triggers'][0]['program']['commands'][0]['op']='UNSUPPORTED_OPERATION'
        with self.assertRaises(ValueError):
            stage(NATIVE,[self.batch([bad])],self.root/'stage')
        self.assertFalse((self.root/'stage').exists())
        with self.assertRaises(ValueError):
            stage(NATIVE,[TOOLS/'catalog_examples/c35_native_rules.json'],self.root/'other')
        self.assertFalse((self.root/'other').exists())

    def test_screen_is_non_destructive_and_rejects_ambiguous(self):
        duplicate = dict(self.probes[1])
        bad = dict(self.probes[2],artifact=True,keywords=['unimplemented'])
        valid = dict(self.probes[0],colors=['W','U'],keywords=['first_strike'])
        reserved = dict(self.probes[3],id='class')
        source = self.batch([valid,duplicate,duplicate,bad,reserved])
        before = source.read_bytes()
        result = screen(NATIVE,source,self.root/'screen')
        self.assertEqual(source.read_bytes(),before)
        self.assertEqual(result['counts'],{'selected':1,'unresolved':4})
        selected = self.root/'screen'/'selected_definitions.json'
        item, = json.loads(selected.read_text())['cards']
        self.assertEqual(item['keywords'],['first strike'])
        self.assertNotIn('colors',item)
        self.assertEqual(compile_catalog(NATIVE,[selected])[1]['generated_count'], self.n)

    def test_explicit_color_disagreement(self):
        with self.assertRaises(ValueError):
            normalize_reviewable(dict(self.probes[0],colors=['B']),'probe')

    def test_stage_protection_and_live_unchanged(self):
        output=self.root/'stage'
        stage(NATIVE,[FIXTURE],output)
        self.assertEqual(set(p.name for p in (output/'generated').iterdir()),set(self.base))
        with self.assertRaises(ValueError):
            stage(NATIVE,[FIXTURE],output)
        with self.assertRaises(ValueError):
            stage(NATIVE,[FIXTURE],NATIVE/'generated'/'c36')
        self.assertEqual(read_catalogs(NATIVE/'generated'),self.base)


if __name__ == '__main__':
    unittest.main()
