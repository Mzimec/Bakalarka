"""Corpus audit must not turn a partial probe into a playable card."""
import json
from pathlib import Path
import tempfile
import unittest

from audit_native_catalog import audit, candidate_readiness, inspect_row, summarize
from catalog_compiler.vocabulary import native_enums

NATIVE = Path(__file__).resolve().parents[1] / 'native'


def creature(key, **extra):
    return dict(id=key, name=key.replace('_',' ').title(), kind='CREATURE',
                mana='{1}{U}', power=1, toughness=2, **extra)


class CorpusAuditTests(unittest.TestCase):
    def row(self, card):
        return inspect_row(card, 0, 'test', 9, native_enums(NATIVE))

    def test_strict_failure_does_not_hide_sibling_programs_or_commands(self):
        card = creature('audit_multi', supertypes=['UNSUPPORTED_SUPERTYPE'], triggers=[
            {'event':'UNKNOWN_EVENT', 'filter':{'controller':'OWN'}, 'program':{
                'commands':[{'op':'DRAW','amount':1}, {'op':'UNKNOWN_OP'},
                            {'op':'GAIN_LIFE','amount':2}]}},
            {'event':'SELF_ENTERS','program':{'commands':[{'op':'SCRY','amount':1}]}},
        ])
        result = self.row(card)
        self.assertEqual(result['strict_stage'],'decode_blocked')
        self.assertIn('supertypes',result['first_error'])
        commands = [(r['family'],r['status']) for r in result['checks'] if r['check']=='command']
        self.assertEqual(commands,[('DRAW','passed'),('UNKNOWN_OP','blocked'),
                                   ('GAIN_LIFE','passed'),('SCRY','passed')])
        self.assertIn(('UNKNOWN_EVENT','blocked'), [(r['family'],r['status'])
                     for r in result['checks'] if r['check']=='trigger_event'])
        self.assertEqual(result['features']['event'],['SELF_ENTERS','UNKNOWN_EVENT'])
        self.assertEqual(result['features']['command_op'],['DRAW','GAIN_LIFE','SCRY','UNKNOWN_OP'])

    def test_unknown_program_role_and_nested_operation_inventory(self):
        card = creature('nested_program', replacement_effects=[
            {'event':'ZONE_CHANGE','program':{'commands':[
                {'op':'DRAW','amount':1,'condition':{'op':'BOGUS_PREDICATE'}},
                {'op':'NEW_OP','commands':[{'op':'SCRY','amount':1}]},
            ]}},
        ])
        result = self.row(card)
        self.assertEqual(result['strict_stage'],'decode_blocked')
        self.assertTrue(any(r['status']=='not_probed' and r['check']=='program' for r in result['checks']))
        self.assertTrue(any(r['context']=='isolated_unclassified' and r['family']=='SCRY'
                            for r in result['checks'] if r['check']=='command'))
        self.assertTrue(any(r['family']=='BOGUS_PREDICATE' and r['status']=='blocked'
                            for r in result['checks'] if r['check']=='predicate'))

    def test_program_target_normalization_and_trigger_alias_shared(self):
        card = creature('audit_alias', triggers=[{'event':'SELF_ATTACKS','program':{
            'commands':[{'op':'PLUS_COUNTER','amount':1}]}}])
        result = self.row(card)
        self.assertTrue(any(r['check']=='trigger_event' and r['status']=='passed' for r in result['checks']))
        spell=dict(id='probe_spell',name='Probe Spell',kind='INSTANT', mana='{W}',program={
            'target':'PERMANENT','target_filter':{'kind':'CREATURE'},
            'commands':[{'op':'DESTROY'}]})
        checks=self.row(spell)['checks']
        self.assertTrue(any(r['check']=='command' and r['target']=='CREATURE' and r['status']=='passed' for r in checks))

    def test_repeated_card_records_remain_distinct_no_source_changes(self):
        rows = [creature('audit_dup'), creature('audit_dup'), 3,
                {'id':'mountain','name':'Mountain','kind':'LAND','basic_land':'RED'}]
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            source=base/'set.json'
            source.write_text(json.dumps({'schema_version':9,'cards':rows}))
            before=source.read_bytes()
            report=audit(NATIVE,{'test':source},base/'output')
            result=json.loads((base/'output'/'records.json').read_text())
            missing=json.loads((base/'output'/'missing_decodings.json').read_text())
            self.assertEqual(missing['blocked_record_count'],sum(r['strict_stage']!='classification_passed' for r in result))
            self.assertIn(2,[r['index'] for r in missing['records']])
            self.assertTrue((base/'output'/'missing_decodings.csv').read_text().startswith('set,index,id,name'))
            self.assertEqual(report['record_count'],4)
            self.assertIn('candidate_readiness',report)
            self.assertEqual(report['candidate_readiness']['candidate_records'],0)
            self.assertEqual(sum(report['strict_outcomes'].values()),4)
            self.assertEqual(result[0]['identity_status'],'same_set_duplicate')
            self.assertEqual(result[1]['identity_status'],'same_set_duplicate')
            self.assertEqual(result[2]['strict_stage'],'decode_blocked')
            self.assertEqual(result[3]['identity_status'],'matches_installed_identity')
            self.assertFalse(report['installable'])
            self.assertFalse((base/'output'/'generated').exists())
            self.assertEqual(source.read_bytes(),before)
            with self.assertRaises(ValueError):audit(NATIVE,{'test':source},base/'output')

    def test_candidate_readiness_excludes_existing_duplicates_and_auxiliary(self):
        def row(source, key, *, identity='uninstalled_identity',
                strict='classification_passed', auxiliary=False):
            return dict(set=source, id=key, identity_status=identity,
                        strict_stage=strict, auxiliary=auxiliary)
        rows = [
            row('alpha', 'a'), row('beta', 'a'), row('beta', 'b'),
            row('alpha', 'installed', identity='matches_installed_identity'),
            row('alpha', 'duplicate', identity='same_set_duplicate'),
            row('beta', 'reserved', identity='reserved_or_identity_collision'),
            row('beta', 'aux', auxiliary=True),
            row('beta', 'blocked', strict='rules_blocked'),
        ]
        report = candidate_readiness(rows)
        self.assertEqual(report['candidate_records'], 3)
        self.assertEqual(report['distinct_candidate_ids'], 2)
        self.assertEqual(report['by_source']['alpha'],
                         {'records': 3, 'classification_passed': 3, 'candidate_records': 1})
        self.assertEqual(report['by_source']['beta'],
                         {'records': 5, 'classification_passed': 4, 'candidate_records': 2})
        self.assertFalse(report['installable'])

    def test_blocker_occurrences_and_affected_record_counts(self):
        card=creature('audit_many', triggers=[
            {'event':'SELF_ENTERS','program':{'commands':[{'op':'BOGUS'},{'op':'BOGUS'}]}}])
        r=self.row(card)
        report=summarize([r])
        family=next(f for f in report['backlog_families'] if f['check']=='command' and f['family']=='BOGUS')
        self.assertEqual(family['records_blocked'],1)
        self.assertEqual(family['counts']['blocked'],2)


if __name__ == '__main__':
    unittest.main()
