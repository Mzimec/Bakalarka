"""Native rule + semantic-body admission independent of legacy neural witnesses.

The runtime-only artifact is intentionally incompatible with neural training.
Rows in legacy encoder tables are alignment sentinels, never features.
"""
import json

from build_catalogs import NAMED_ARRAYS, audit, names
from .lower import compile_card
from .neural_tables import append, aggregate, cpp, PRINTED
from rules_ir.legacy_adapter import audit as audit_bodies

MARKER = '#define CARDS_RUNTIME_ONLY_CATALOG 1'


def verify_semantic(card, enums, *, known_tokens=()):
    migration, _ = audit_bodies([card], [s.name for s in enums.CardSubtype],
                                 known_tokens=known_tokens)
    if migration['blocked']:
        row = next(r for r in migration['rows'] if r['status']=='blocked')
        raise ValueError(f"{card.id}: {row['role']}: {row['reason']}")


def pad_disabled_tables(baseline, rules, appended):
    """Align the ABI without compiling or borrowing any neural recipe.

    Marker is in the rule definitions so every native translation unit can
    reject feature/model calls, even if built outside the provided CMake script.
    Keep the installed table prefix byte-identical.
    """
    if MARKER in baseline['rule_definitions.inc']:
        raise ValueError('runtime-only artifact is not an authoritative catalog baseline')
    labels = [r['name'] for r in appended]
    tables = dict(baseline)
    tables.update(rules)
    tables['rule_definitions.inc'] += '\n'+MARKER+'\n'
    encoder = append(baseline['encoder_catalog.inc'], 'template_names',
                     ['    '+json.dumps(label)+',' for label in labels])
    tables['encoder_catalog.inc'] = encoder
    for filename, arrays in NAMED_ARRAYS.items():
        for array in arrays:
            tables[filename] = append(tables[filename],array,
                                     ['    {}, // '+label for label in labels])
    entity = tables['entity_catalog.inc']
    for array in ('profiles_3','profiles_4'):
        entity = append(entity,array,['    {},' for _ in labels])
    match = PRINTED.search(entity)
    if not match:
        raise ValueError('missing installed printed semantic alignment table')
    rows = aggregate(match.group(1))
    if len(rows)!=2 or any(len(row)!=len(names(baseline['encoder_catalog.inc']))+1 for row in rows):
        raise ValueError('misaligned installed printed rows')
    rows = [row+[0]*len(labels) for row in rows]
    entity = entity[:match.start(1)]+cpp(rows)+entity[match.end(1):]
    tables['entity_catalog.inc']=entity
    checked=audit(baseline,tables)
    if checked['appended'] != [{'id':r['id'],'name':r['name'],'native_id':r['native_id']} for r in appended]:
        raise ValueError('runtime-only alignment disagrees with rule identity order')
    return tables
