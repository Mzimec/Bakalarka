"""Generate all five native catalog tables for reviewed authored rule families.

No reference checkout or gameplay imports. No changes to the live catalog.
Use --screen-set to produce an independently reviewable batch from an authored
set draft; unsupported mechanics are not approximated or silently installed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from build_catalogs import (CPP_SUBTYPE_KEYWORDS, audit, check_overlay_recipes, feature_width_contract,
                            inside, read_catalogs)
from catalog_manifest import identity_rows
from catalog_input import (SCHEMA_VERSION, decode_card, load_cards, reject_duplicate_keys, mana,
                           COLOR_NAMES)
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import NeuralCompiler, classify
from catalog_compiler.vocabulary import native_enums
from stage_native_rules import compile_rules

KEYWORD_ALIASES = {'first_strike':'first strike','double_strike':'double strike','cant_block':"can't block"}


def fresh(native, output):
    native, output = Path(native).resolve(), Path(output).resolve()
    if inside(output,native) or inside(native,output) or output.exists():
        raise ValueError("use a fresh output directory outside the native source tree")
    return native, output


def publish(output, files):
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.native-catalog-',dir=output.parent) as temp:
        prepared = Path(temp)/'stage'
        prepared.mkdir()
        for path, text in files.items():
            dest = prepared/path
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(text,encoding='utf-8',newline='\n')
        if output.exists():
            raise ValueError("output appeared during compilation")
        prepared.rename(output)


def encode_json(value):
    return json.dumps(value,ensure_ascii=True,indent=2)+'\n'


def compile_catalog(native, paths):
    native, paths = Path(native).resolve(), tuple(paths)
    baseline = read_catalogs(native/'generated')
    rules, report = compile_rules(native,paths)
    existing = identity_rows(native,baseline)
    cards = load_cards(paths,ir,native_enums(native),
                       reserved_ids=[r['id'] for r in existing]+['count'],
                       reserved_names=[r['name'] for r in existing])
    compiler = NeuralCompiler(baseline)
    families = [compiler.add(card) for card in cards]
    generated = {**rules,**compiler.export()}
    checked = audit(baseline,generated)
    if feature_width_contract(baseline['entity_catalog.inc']) != feature_width_contract(generated['entity_catalog.inc']):
        raise ValueError('neural feature ABI changed')
    check_overlay_recipes(generated,[{'id':card.id,'name':card.name,'kind':card.kind.name,
                                      'has_activation':False,'requires_dynamic_recipe':False,
                                      'mana_abilities':[]} for card in cards])
    report.update(checked)
    report.update({
        'mode':'native_full_stage','neural_ready':True,'installable':False,
        'native_build':'not_run','runtime_semantics':'not_validated',
        'model_dimensions_unchanged':True,
        'neural_subtype_projection':'explicit_lossy',
        'appended':[{**row,**family} for row,family in zip(checked['appended'],families)],
        'overlay_neural_recipe_check':'passed',
        'source_changed':False,
        'installation_note':'All five tables staged. Native build and behavioral checks required before installation.',
    })
    return generated,report


def stage(native, paths, output):
    native, output = fresh(native,output)
    generated, report = compile_catalog(native,paths)
    publish(output,{**{'generated/'+key:text for key,text in generated.items()},'summary.json':encode_json(report)})
    return report


def normalize_reviewable(raw, where):
    """Only unambiguous schema aliases; never erase an unrecognized ability."""
    card = dict(raw)
    changes = []
    if isinstance(card.get('keywords'),list):
        keywords = [KEYWORD_ALIASES.get(k,k) if isinstance(k,str) else k for k in card['keywords']]
        if keywords != card['keywords']:
            card['keywords'] = keywords
            changes.append('keyword spelling')
    if 'colors' in card and card.get('kind') == 'CREATURE':
        _, inferred = mana(card.get('mana'),where+'.mana')
        explicit = card['colors']
        if not isinstance(explicit,list) or any(not isinstance(c,str) for c in explicit):
            raise ValueError('invalid explicit colors')
        declared = [COLOR_NAMES.get(c.upper(),c.upper()) for c in explicit]
        if len(set(declared)) != len(declared) or set(declared) != set(inferred):
            raise ValueError('explicit colors disagree with fixed mana cost')
        del card['colors']
        changes.append('redundant explicit colors')
    return card,changes


def screen(native, source, output):
    native, output = fresh(native,output)
    source = Path(source)
    raw = json.loads(source.read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
    if (not isinstance(raw,dict) or set(raw)-{'schema_version','cards','batch'}
            or type(raw.get('schema_version')) is not int or not 1<=raw['schema_version']<=SCHEMA_VERSION
            or not isinstance(raw.get('cards'),list)):
        raise ValueError('invalid authored set batch')
    baseline = read_catalogs(native/'generated')
    existing = identity_rows(native,baseline)
    compiler = NeuralCompiler(baseline)
    enums = native_enums(native)
    ids = {r['id'] for r in existing}|{'count'}
    labels = {r['name'].casefold() for r in existing}
    # Refuse every ambiguous same-set identity even if one of its rows is
    # individually valid. Cross-set membership is still owned by the set index.
    from collections import Counter
    key_counts = Counter(r.get('id') for r in raw['cards'] if isinstance(r,dict) and isinstance(r.get('id'),str))
    name_counts = Counter(r['name'].casefold() for r in raw['cards'] if isinstance(r,dict) and isinstance(r.get('name'),str))
    selected, records = [],[]
    for i, original in enumerate(raw['cards']):
        where = f'{source}:cards[{i}]'
        row = {'index':i}
        if isinstance(original,dict):
            row.update(id=original.get('id'),name=original.get('name'))
        try:
            if not isinstance(original,dict):
                raise ValueError('not an object')
            card, changes = normalize_reviewable(original,where)
            decoded = decode_card(card,where,ir,enums,version=raw['schema_version'])
            if decoded.id in ids or decoded.name.casefold() in labels:
                row.update(status='installed_or_reserved')
            elif key_counts[decoded.id]>1 or name_counts[decoded.name.casefold()]>1:
                raise ValueError('ambiguous duplicate identity within set')
            else:
                if decoded.id in CPP_SUBTYPE_KEYWORDS:
                    raise ValueError('reserved C++ identifier')
                compile_card(decoded)
                classify(decoded)
                row.update(status='candidate',normalizations=changes)
        except (ValueError,TypeError,KeyError) as error:
            row.update(status='unresolved',reason=str(error))
        if row.get('status') == 'candidate':
            # Projection errors are fatal here: a failed append may have
            # mutated the staging pool. Never continue with a partial pool.
            details = compiler.add(decoded)
            selected.append(card)
            ids.add(decoded.id)
            labels.add(decoded.name.casefold())
            row.update(status='selected',**details)
        records.append(row)
    counts = dict(Counter(r['status'] for r in records))
    result = {'status':'passed','mode':'screen_only','source':str(source),'counts':counts,
              'selected_count':len(selected),'source_changed':False,'mechanics_verified_against_oracle':False,
              'records':records}
    files={'summary.json':encode_json(result)}
    if selected:
        # Keep the draft schema; do not silently bump its semantics.
        files['selected_definitions.json']=encode_json({'schema_version':raw['schema_version'],
                                                        'batch':'c36_screened','cards':selected})
    publish(output,files)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path(__file__).resolve().parents[1]/'native')
    parser.add_argument('--output',type=Path,required=True)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--definitions',action='append',type=Path)
    options.add_argument('--screen-set',type=Path)
    args = parser.parse_args()
    try:
        if args.screen_set:
            result = screen(args.native,args.screen_set,args.output)
        else:
            result = stage(args.native,args.definitions,args.output)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,f'Native catalog error: {error}\n')
    print(args.output/'summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
