"""Lossless corpus diagnostics. A successful fragment probe is NOT card acceptance.

Run the real decoder and lowerer on every authored row, then probe independent
programs and commands even when the enclosing card fails at its first field.
Never emits executable definitions or edits a source. Strict staging remains
the only admission gate.
"""
from __future__ import annotations

import argparse
import csv
import io
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import classify
from catalog_compiler.vocabulary import native_enums
from catalog_input import (SCHEMA_VERSION, decode_card, decode_command,
                           decode_program, decode_static, decode_mana_abilities,
                           normalize_program, normalize_trigger_event,
                           reject_duplicate_keys, mana, decode_predicate,
                           trigger_fields, accepted_trigger_events)
from stage_native_catalog import fresh, normalize_reviewable, publish, encode_json
from build_catalogs import read_catalogs
from catalog_manifest import identity_rows
from catalog_compiler.token_registry import screen_registry


TOOLS = Path(__file__).resolve().parent
DEFAULT_SETS = {s: TOOLS / 'catalog_batches' / 'set_catalogs' / (s + '.json')
                for s in ('fdn', 'blb', 'tdm')}
EXPECTED_ERRORS = (ValueError, KeyError, TypeError)
ROLE_SECTIONS = {'triggers': 'trigger', 'activations': 'activation',
                 'activated': 'activation', 'modes': 'mode'}


def path_text(path):
    return ''.join(f'[{p}]' if isinstance(p, int) else '.' + p for p in path)


def walk(value, path=(), parents=()):
    """Preserve paths and context even in unknown sections."""
    yield value, path, parents
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk(child, (*path, key), (*parents, value))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk(child, (*path, index), (*parents, value))


def name(value, fallback='<invalid>'):
    return value.upper() if isinstance(value, str) and value else fallback


def role_at(path, parents, kind, version):
    # Only use a known enclosing role, never assume a nested delayed or
    # replacement program is an ordinary spell. A nested copied/created
    # program has no proven inherited role.
    if path == ('program',):
        return ('spell', None) if kind in ('INSTANT', 'SORCERY') else (None, None)
    if len(path) >= 3 and path[-1] == 'program' and isinstance(path[-2], int):
        role = ROLE_SECTIONS.get(path[-3])
        if role:
            event = None
            if role == 'trigger':
                event = normalize_trigger_event(name(parents[-1].get('event')), version)
            return role, event
    return None, None


def reason(error, where):
    # Strip only the exact leading source location. Keep nested suffixes
    # separately in the detailed result and retain the actual error message.
    text = str(error)
    if text.startswith(where):
        _, sep, message = text.partition(': ')
        if sep:
            return message
    return text


def run_check(check, family, where, call):
    result = {'check': check, 'family': family, 'path': where}
    try:
        call()
        result['status'] = 'passed'
    except EXPECTED_ERRORS as error:
        result.update(status='blocked', reason=reason(error, where), diagnostic=str(error))
    return result


def event_check(event, *, version, kind):
    if not isinstance(event, str):
        raise ValueError('expected a trigger event string')
    # Land decoder currently requires the exact literal. Permanent aliases
    # match catalog_input.decode_card.
    if kind == 'LAND':
        if event != 'SELF_ENTERS':
            raise ValueError('only SELF_ENTERS land triggers supported')
        return
    event = normalize_trigger_event(event.upper(), version)
    if event not in accepted_trigger_events(version):
        raise ValueError('unsupported trigger event')
    if kind != 'CREATURE' and event in ('SELF_DIES','ATTACKS','BECOMES_BLOCKED'):
        raise ValueError('creature-only event on a noncreature permanent')


def inspect_row(original, index, set_name, version, enums, registry=None, token_status=None, *, runtime_only=False):
    where = f'{set_name}:cards[{index}]'
    result = {'set': set_name, 'index': index, 'checks': [], 'features': {}}
    checks = result['checks']
    if not isinstance(original, dict):
        result.update(strict_stage='decode_blocked', first_error='expected an object')
        return result
    result.update(id=original.get('id'), name=original.get('name'),
                  kind=original.get('kind'))
    raw_kind = name(original.get('kind'))
    context = {'version': version, 'enums': enums}
    card = original
    try:
        if token_status:
            status,detail=token_status
            if status=='unresolved':raise ValueError(detail)
            decoded=registry.by_id[detail]
            card=registry.raw[detail]
            result['normalizations']=['auxiliary token declaration linked']
            result['auxiliary']=True
        else:
            card, changes = normalize_reviewable(original, where, version)
            result['normalizations'] = changes
            if registry is not None:card=registry.canonicalize(card)
            decoded = decode_card(card, where, ir, enums, version=version)
    except EXPECTED_ERRORS as error:
        result.update(strict_stage='decode_blocked', first_error=reason(error, where),
                      strict_diagnostic=str(error))
    else:
        try:
            if registry is not None:decoded=registry.bind(decoded)
            compile_card(decoded)
        except EXPECTED_ERRORS as error:
            result.update(strict_stage='rules_blocked', first_error=reason(error, where),
                          strict_diagnostic=str(error))
        else:
            try:
                if runtime_only:
                    from catalog_compiler.runtime_admission import verify_semantic
                    verify_semantic(decoded,enums,known_tokens=registry.by_id if registry else ())
                else:
                    classify(decoded)
            except EXPECTED_ERRORS as error:
                result.update(strict_stage='semantic_translation_blocked' if runtime_only else 'neural_classification_blocked',
                              first_error=reason(error, where), strict_diagnostic=str(error))
            else:
                result['strict_stage'] = 'classification_passed'

    # Inventory the ORIGINAL authored tree, not the normalized copy.
    # No field can disappear merely because a surrounding definition failed.
    features = defaultdict(set)
    features['card_kind'].add(raw_kind)
    features['top_level_field'].update(original)
    for value, path, parents in walk(original):
        if not isinstance(value, dict):
            continue
        if 'event' in value:
            features['event'].add(name(value['event']))
        if 'op' in value:
            features['all_op_symbols'].add(name(value['op']))
        if 'token' in value and isinstance(value['token'], str):
            features['token_reference'].add(value['token'])
        for key in ('keywords', 'grant_keywords', 'supertypes'):
            if isinstance(value.get(key), list):
                features[key].update(name(item) for item in value[key])
        if 'commands' in value and isinstance(value['commands'], list):
            features['command_op'].update(name(c.get('op')) if isinstance(c, dict)
                                          else '<invalid>' for c in value['commands'])
    result['features'] = {key: sorted(values) for key, values in sorted(features.items())}

    raw_kind=name(card.get("kind"))
    # Probe every program and command in the normalized tree, even when the
    # program shell is invalid. No stub cards are generated and no effects are
    # silently dropped. Isolated checks intentionally cannot establish runtime
    # role semantics or whole-card compatibility.
    for value, path, parents in walk(card):
        location = where + path_text(path)
        if path and path[-1] == 'program':
            role, event = role_at(path, parents, raw_kind, version)
            if role is not None:
                checks.append(run_check('program', role, location, lambda:
                    decode_program(value, location, 'audit_probe', ir, role=role,
                        trigger_event=event, allow_x=version >= 2 and role == 'spell',
                        allow_source_amount=version >= 3 and event == 'SELF_DIES', **context)))
            else:
                checks.append(dict(check='program', family='unclassified_role',
                    path=location, status='not_probed', reason='no recognized program context'))
        if isinstance(value, dict) and 'commands' in value:
            try:
                normalized = normalize_program(value, version)
            except ValueError:
                normalized = value
            target = normalized.get('target')
            target = name(target) if target is not None else None
            role, event = role_at(path, parents, raw_kind, version)
            commands = normalized['commands']
            if not isinstance(commands, list):
                checks.append(dict(check='command_list', family='invalid', path=location+'.commands',
                    status='blocked', reason='expected an array'))
            else:
                for ci, command in enumerate(commands):
                    command_location = location + f'.commands[{ci}]'
                    op = name(command.get('op')) if isinstance(command, dict) else '<invalid>'
                    check = run_check('command', op, command_location, lambda:
                        decode_command(command, command_location, target, ir,
                            allow_x=version >= 2 and role == 'spell',
                            allow_source_amount=version >= 3 and event == 'SELF_DIES', **context))
                    check.update(context=role or 'isolated_unclassified', target=target)
                    checks.append(check)
        if len(path) == 2 and path[0] == 'triggers' and isinstance(path[1], int):
            checks.append(run_check('trigger_header', 'fields', location, lambda:
                trigger_fields(value, location, version, land=raw_kind=='LAND')))
            if isinstance(value, dict):
                event = value.get('event')
                checks.append(run_check('trigger_event', name(event), location+'.event', lambda:
                    event_check(event, version=version, kind=raw_kind)))
        if path and path[-1] == 'condition':
            if value == {"search_performed":True} and len(parents)>=3:
                program=parents[-3]
                if isinstance(program,dict) and isinstance(program.get("commands"),list):
                    try:normalized=normalize_program(program,version)
                    except ValueError:normalized=program
                    commands=normalized.get("commands")
                    if (len(program["commands"])==2 and isinstance(commands,list) and len(commands)==1
                            and isinstance(commands[0],dict) and commands[0].get("op")=="SEARCH_LIBRARY"
                            and commands[0].get("shuffle") is True):
                        checks.append(dict(check='predicate',family='SEARCH_PERFORMED',path=location,
                                           status='passed',reason='absorbed into bounded search and shuffle'))
                        continue
            op = name(value.get('op')) if isinstance(value, dict) else '<invalid>'
            checks.append(run_check('predicate', op, location, lambda:
                decode_predicate(value, location, ir, enums=enums, allow_source=True)))
        if len(path) == 2 and path[0] == 'continuous' and isinstance(path[1], int):
            checks.append(run_check('continuous', 'static_modifier', location, lambda:
                decode_static(value, location, raw_kind, ir, enums, version)))
        if len(path) == 2 and path[0] == 'mana_abilities' and isinstance(path[1], int):
            checks.append(run_check('mana_ability', 'production', location, lambda:
                decode_mana_abilities([value], location, ir, enums)))
        if path == ('mana',) and raw_kind != 'LAND':
            checks.append(run_check('mana', 'cast_cost', location, lambda:
                mana(value, location, allow_x=version >= 2 and raw_kind in ('INSTANT','SORCERY'))))
    return result


def summarize(records):
    strict = Counter(r['strict_stage'] for r in records)
    issues, families, inventory = {}, {}, Counter()
    checks = Counter()
    for r in records:
        identity = (r['set'], r['index'])
        for kind, values in r['features'].items():
            for value in values:
                inventory[kind, value] += 1
        items = list(r['checks'])
        if r['strict_stage'] != 'classification_passed':
            items.append({'check':'strict_card', 'family':r['strict_stage'],
                          'status':'blocked', 'reason':r['first_error']})
        for check in items:
            checks[check['check'], check['status']] += 1
            family = families.setdefault((check['check'], check['family']),
                {'counts': Counter(), 'records': set(), 'blocked': set()})
            family['counts'][check['status']] += 1
            family['records'].add(identity)
            if check['status'] == 'blocked':
                family['blocked'].add(identity)
                issue = issues.setdefault((check['check'], check['family'], check['reason']),
                                          {'occurrences': 0, 'records': set()})
                issue['occurrences'] += 1
                issue['records'].add(identity)
    first = Counter((r['strict_stage'],r['first_error']) for r in records
                    if r['strict_stage'] != 'classification_passed')
    return {
        'strict_outcomes': dict(strict),
        'primary_blockers': [
            {'stage':stage,'reason':reason,'records':count}
            for (stage,reason),count in sorted(first.items(),key=lambda entry:(-entry[1],entry[0]))],
        'component_checks': [{'check':k[0], 'status':k[1], 'count':n} for k,n in sorted(checks.items())],
        'backlog_families': [
            {'check':k[0], 'family':k[1], 'counts':dict(v['counts']),
             'records_seen':len(v['records']), 'records_blocked':len(v['blocked'])}
            for k,v in sorted(families.items(),key=lambda kv:(-len(kv[1]['blocked']),kv[0]))],
        'blocker_details': [
            {'check':k[0], 'family':k[1], 'reason':k[2],
             'occurrences':v['occurrences'], 'records_affected':len(v['records'])}
            for k,v in sorted(issues.items(), key=lambda kv:(-len(kv[1]['records']),kv[0]))],
        'feature_inventory': [{'kind':k[0], 'value':k[1], 'records':n}
                              for k,n in sorted(inventory.items(),key=lambda kv:(kv[0][0],-kv[1],kv[0][1]))],
    }



def candidate_readiness(records):
    """Report the intersection of technical classification and identity status.

    Counts are draft records, not validated playable cards. Distinct IDs may
    represent divergent drafts across sources; this is not merge admission.
    Auxiliary declarations are excluded from the candidate count.
    """
    by_source = defaultdict(list)
    for row in records:
        by_source[row['set']].append(row)

    def candidates(rows):
        return [r for r in rows if r['strict_stage'] == 'classification_passed'
                and r['identity_status'] == 'uninstalled_identity'
                and not r.get('auxiliary')]

    selected = candidates(records)
    return {
        'candidate_records': len(selected),
        'distinct_candidate_ids': len({r['id'] for r in selected}),
        'by_source': {
            source: {
                'records': len(rows),
                'classification_passed': sum(r['strict_stage'] == 'classification_passed'
                                              for r in rows),
                'candidate_records': len(candidates(rows)),
            }
            for source, rows in sorted(by_source.items())
        },
        'meaning': ('Individual classification and uninstalled identity only; '
                    'cross-source identity agreement, all-table generation, '
                    'native build and runtime semantics are not established.'),
        'installable': False,
    }


def audit(native, sets, output, *, runtime_only=False):
    native, output = fresh(native, output)
    enums = native_enums(native)
    records, sources = [], {}
    existing = identity_rows(native, read_catalogs(native/'generated'))
    installed_ids = {row['id']: row['name'].casefold() for row in existing}
    installed_labels = set(installed_ids.values())
    for set_name, filename in sets.items():
        filename = Path(filename)
        content = filename.read_bytes()
        batch = json.loads(content.decode('utf-8-sig'), object_pairs_hook=reject_duplicate_keys)
        if (not isinstance(batch, dict) or set(batch)-{'schema_version','cards','batch'}
            or type(batch.get('schema_version')) is not int
            or not 1<=batch['schema_version']<=SCHEMA_VERSION or not isinstance(batch.get('cards'),list)):
            raise ValueError(f'{filename}: invalid authored set batch')
        registry,_,token_status = screen_registry(native,batch['cards'],batch['schema_version'],installed_ids,require_neural=not runtime_only)
        rows = [inspect_row(row,i,set_name,batch['schema_version'],enums,registry,token_status.get(i),runtime_only=runtime_only) for i,row in enumerate(batch['cards'])]
        repeated_ids = Counter(r['id'] for r in rows if isinstance(r.get('id'),str))
        repeated_names = Counter(r['name'].casefold() for r in rows if isinstance(r.get('name'),str))
        for row in rows:
            key, label = row.get('id'), row.get('name')
            if not isinstance(key,str) or not isinstance(label,str):
                status = 'invalid_identity'
            elif key in installed_ids and installed_ids[key] == label.casefold():
                status = 'matches_installed_identity'
            elif key in installed_ids or label.casefold() in installed_labels or key == 'count':
                status = 'reserved_or_identity_collision'
            elif repeated_ids[key] > 1 or repeated_names[label.casefold()] > 1:
                status = 'same_set_duplicate'
            else:
                status = 'uninstalled_identity'
            row['identity_status'] = status
        records.extend(rows)
        sources[set_name] = {'source':str(filename), 'sha256':sha256(content).hexdigest(),
                             'records':len(rows), 'strict_outcomes':dict(Counter(r['strict_stage'] for r in rows))}
        if filename.read_bytes()!=content:
            raise ValueError(f'{filename}: source changed during audit')
    report = {'status':'passed', 'mode':'all_card_diagnostics', 'runtime_only':runtime_only, 'record_count':len(records),
              'source_sets':sources, 'identity_outcomes':dict(Counter(r['identity_status'] for r in records)),
              **summarize(records),
              'candidate_readiness':candidate_readiness(records),
              'meaning':('Runtime-only strict classification means native lowering and semantic translation, without a neural classifier. ' if runtime_only else '')+'Fragment checks are independent diagnostics, not acceptance. Strict classification is not full neural generation, identity admission, runtime behavior or official mechanics validation.',
              'source_changed':False, 'runtime_semantics':'not_validated', 'installable':False}
    missing = missing_report(report, records)
    publish(output, {'summary.json':encode_json(report), 'records.json':encode_json(records),
                     'missing_decodings.json':encode_json(missing),
                     'missing_decodings.csv':missing_csv(missing['records'])})
    return report


def missing_report(report, records):
    """Report one row per blocked authored record, not per unique identity.
    Retain strict failures, independent blocked/not-probed components and
    identity status. Successful fragment probes are deliberately not blockers.
    """
    blocked = []
    for row in records:
        if row['strict_stage'] == 'classification_passed':
            continue
        reduced = {key:value for key,value in row.items()
                   if key not in ('checks','features')}
        reduced['blocked_components'] = [c for c in row['checks'] if c['status']!='passed']
        blocked.append(reduced)
    return {
        'status':'passed', 'mode':'missing_decodings', 'record_count':len(records),
        'blocked_record_count':len(blocked), 'runtime_only':report.get('runtime_only',False), 'source_sets':report['source_sets'],
        'strict_outcomes':report['strict_outcomes'],
        'primary_blockers':report['primary_blockers'],
        'backlog_families':report['backlog_families'],
        'blocker_details':report['blocker_details'],
        'meaning':report['meaning'] + ' Records that classify successfully can still be excluded by set membership, identity or full catalog staging.',
        'records':blocked,
    }


def missing_csv(records):
    output=io.StringIO(newline='')
    fields=['set','index','id','name','kind','identity_status','strict_stage','first_error','strict_diagnostic','blocked_components']
    writer=csv.DictWriter(output,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    writer.writeheader()
    for row in records:
        # Keep machine-readable diagnostic paths in a single quoted cell.
        writer.writerow(dict(row,blocked_components=json.dumps(row['blocked_components'],ensure_ascii=False)))
    return output.getvalue()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=TOOLS.parent/'native')
    parser.add_argument('--set', action='append', metavar='SET=PATH',
                        help='Repeat for explicit set inputs; default: fdn, blb, tdm')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime-only',action='store_true',help='audit native and semantic admission without legacy neural classification')
    args = parser.parse_args()
    sets = {}
    try:
        for item in args.set or ():
            label, sep, path = item.partition('=')
            if not sep or not label or not path or label in sets:
                raise ValueError('each --set must be a unique SET=PATH')
            sets[label] = Path(path)
        result = audit(args.native, sets or DEFAULT_SETS, args.output,runtime_only=args.runtime_only)
    except (OSError,ValueError,TypeError,KeyError) as error:
        parser.exit(1,f'Catalog audit error: {error}\n')
    print(f"{result['record_count']} records inspected; {args.output/'summary.json'}")


if __name__ == '__main__':
    main()
