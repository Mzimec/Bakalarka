"""Generate all five native catalog tables for reviewed authored rule families.

No reference checkout or gameplay imports. No changes to the live catalog.
Use --screen-set to produce an independently reviewable batch from an authored
set draft; unsupported mechanics are not approximated or silently installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import tempfile

from build_catalogs import (CPP_SUBTYPE_KEYWORDS, audit, check_overlay_recipes, feature_width_contract,
                            inside, read_catalogs)
from catalog_manifest import identity_rows
from catalog_input import (SCHEMA_VERSION, decode_card, load_cards, reject_duplicate_keys, mana, normalize_card_syntax,
                           COLOR_NAMES)
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.neural_tables import NeuralCompiler, classify
from catalog_compiler.vocabulary import native_enums
from stage_native_rules import compile_rules
from catalog_compiler.token_registry import link_batch, screen_registry, dependencies, TokenRegistry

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
    cards=link_batch(native,cards,[row['id'] for row in existing])
    compiler = NeuralCompiler(baseline)
    families = [compiler.add(card) for card in cards]
    generated = {**rules,**compiler.export()}
    checked = audit(baseline,generated)
    if feature_width_contract(baseline['entity_catalog.inc']) != feature_width_contract(generated['entity_catalog.inc']):
        raise ValueError('neural feature ABI changed')
    check_overlay_recipes(generated,[{'id':card.id,'name':card.name,'kind':card.kind.name,
                                      'has_activation':bool(card.activations),'requires_dynamic_recipe':False,'token':card.token,
                                      'mana_abilities':[m.color.name for m in card.mana_abilities]} for card in cards])
    report.update(checked)
    report.update({
        'mode':'native_full_stage','neural_ready':True,'installable':False,
        'native_build':'not_run','runtime_semantics':'not_validated',
        'model_dimensions_unchanged':True,
        'neural_subtype_projection':'explicit_lossy',
        'appended':[{**row,**family} for row,family in zip(checked['appended'],families)],
        'overlay_neural_recipe_check':'passed',
        'tactical_projection': 'explicit_lossy' if any(f.get('tactical_projection') for f in families) else 'existing_recipes',
        'tactical_projection_count':sum(bool(f.get('tactical_projection')) for f in families),
        'source_changed':False,
        'installation_note':'All five tables staged. Native build and behavioral checks required before installation.',
    })
    # Use this digest with training shards/checkpoints; dimensions alone do
    # not identify the rule and semantic bundle contents of a catalog.
    report['catalog_fingerprint_sha256'] = hashlib.sha256(
        encode_json({key: checked['files'][key]['generated_sha256']
                     for key in sorted(checked['files'])}).encode('utf-8')
    ).hexdigest()
    report['feature_width_contract'] = feature_width_contract(generated['entity_catalog.inc'])
    return generated,report


def require_model_family(report, family):
    if family not in ('semantic', 'identity_only'):
        raise ValueError('unknown model family')
    if family == 'identity_only' and not report['identity_only_supported']:
        raise ValueError(f"identity-only model requires {report['generated_count']} columns; "
                         f"legacy width is {report['identity_only_input_width']}; use semantic evaluation")
    report['requested_model_family'] = family


def stage(native, paths, output, *, model_family='semantic'):
    native, output = fresh(native,output)
    generated, report = compile_catalog(native,paths)
    require_model_family(report,model_family)
    publish(output,{**{'generated/'+key:text for key,text in generated.items()},'summary.json':encode_json(report)})
    return report


def normalize_reviewable(raw, where, version=SCHEMA_VERSION):
    """Only unambiguous schema aliases; never erase an unrecognized ability."""
    card, changes = normalize_card_syntax(raw, version)
    card = dict(card)
    if card.get('kind')=='LAND':
        if card.get('mana')=='':
            del card['mana']
            changes.append('absent land mana cost')
        if card.get('entry_modifiers')==[{'enters_tapped':True}] and 'enters_tapped' not in card:
            del card['entry_modifiers']
            card['enters_tapped']=True
            changes.append('canonical tapped entry')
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


def screen(native, source, output, *, runtime_only=False):
    native, output = fresh(native,output)
    source = Path(source)
    raw = json.loads(source.read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
    if (not isinstance(raw,dict) or set(raw)-{'schema_version','cards','batch'}
            or type(raw.get('schema_version')) is not int or not 1<=raw['schema_version']<=SCHEMA_VERSION
            or not isinstance(raw.get('cards'),list)):
        raise ValueError('invalid authored set batch')
    baseline = read_catalogs(native/'generated')
    existing = identity_rows(native,baseline)
    compiler = None if runtime_only else NeuralCompiler(baseline)
    enums = native_enums(native)
    ids = {r['id'] for r in existing}|{'count'}
    labels = {r['name'].casefold() for r in existing}
    # Refuse every ambiguous same-set identity even if one of its rows is
    # individually valid. Cross-set membership is still owned by the set index.
    from collections import Counter
    key_counts = Counter(r.get('id') for r in raw['cards'] if isinstance(r,dict) and isinstance(r.get('id'),str))
    name_counts = Counter(r['name'].casefold() for r in raw['cards'] if isinstance(r,dict) and isinstance(r.get('name'),str))
    selected, records = [],[]
    registry,installed_tokens,token_status=screen_registry(native,raw['cards'],raw['schema_version'],ids,require_neural=not runtime_only)
    needed={}
    for i, original in enumerate(raw['cards']):
        where = f'{source}:cards[{i}]'
        row = {'index':i}
        if isinstance(original,dict):
            row.update(id=original.get('id'),name=original.get('name'))
        if i in token_status:
            status,detail=token_status[i]
            row.update(status=status)
            if status=='unresolved':row.update(reason=detail,blocked_stage='decode')
            else:row.update(token_id=detail,auxiliary=True)
            records.append(row)
            continue
        blocked_stage='decode'
        try:
            if not isinstance(original,dict):
                raise ValueError('not an object')
            card, changes = normalize_reviewable(original,where,raw["schema_version"])
            card=registry.canonicalize(card)
            decoded = decode_card(card,where,ir,enums,version=raw['schema_version'])
            if decoded.id in ids or decoded.name.casefold() in labels:
                row.update(status='installed_or_reserved')
            elif key_counts[decoded.id]>1 or name_counts[decoded.name.casefold()]>1:
                raise ValueError('ambiguous duplicate identity within set')
            else:
                if decoded.id in CPP_SUBTYPE_KEYWORDS:
                    raise ValueError('reserved C++ identifier')
                blocked_stage='rules'
                decoded=registry.bind(decoded)
                compile_card(decoded)
                if runtime_only:
                    from catalog_compiler.runtime_admission import verify_semantic
                    blocked_stage='semantic'
                    verify_semantic(decoded,enums,known_tokens=registry.by_id)
                    # Ensure every transitively required token can migrate too.
                    pending=list(dependencies(decoded)); checked=set()
                    while pending:
                        identity=pending.pop()
                        if identity in checked or identity in installed_tokens: continue
                        checked.add(identity)
                        token=registry.bind(registry.by_id[identity])
                        compile_card(token)
                        verify_semantic(token,enums,known_tokens=registry.by_id)
                        pending.extend(dependencies(token))
                else:
                    blocked_stage='neural'
                    classify(decoded)
                row.update(status='candidate',normalizations=changes)
        except (ValueError,TypeError,KeyError) as error:
            row.update(status='unresolved',reason=str(error),blocked_stage=blocked_stage)
        if row.get('status') == 'candidate':
            # Projection errors are fatal here: a failed append may have
            # mutated the staging pool. Never continue with a partial pool.
            details = {'recipe_family':'runtime_only','neural_ready':False} if runtime_only else compiler.add(decoded)
            selected.append(registry.canonicalize(card))
            pending=list(dependencies(decoded)); checked=set()
            while pending:
                identity=pending.pop()
                if identity in checked or identity in installed_tokens: continue
                checked.add(identity)
                needed[identity]=registry.canonicalize(registry.raw[identity])
                if runtime_only:pending.extend(dependencies(registry.bind(registry.by_id[identity])))
            ids.add(decoded.id)
            labels.add(decoded.name.casefold())
            row.update(status='selected',**details)
        records.append(row)
    for identity,token in needed.items():
        decoded=registry.by_id[identity]
        if identity in ids or decoded.name.casefold() in labels:
            raise ValueError('token dependency collides with admitted identity: '+identity)
        if compiler is not None: compiler.add(decoded)
        ids.add(identity)
        labels.add(decoded.name.casefold())
    counts = dict(Counter(r['status'] for r in records))
    result = {'status':'passed','mode':'runtime_screen' if runtime_only else 'screen_only','source':str(source),'counts':counts,
              'selected_count':len(selected),'token_dependency_count':len(needed),'token_dependencies':list(needed),'blocker_stages':dict(Counter(r['blocked_stage'] for r in records if r.get('status')=='unresolved')),
              'source_changed':False,'mechanics_verified_against_oracle':False,
              'records':records}
    files={'summary.json':encode_json(result)}
    if selected:
        # Keep the draft schema; do not silently bump its semantics.
        files['selected_definitions.json']=encode_json({'schema_version':raw['schema_version'],
                                                        'batch':'runtime_screened' if runtime_only else 'c36_screened','cards':selected+list(needed.values())})
    publish(output,files)
    return result


def merge_screened(native, sources, output, *, prior_order=None, runtime_only=False):
    """Deduplicate mechanically identical reviewed rows, never divergent drafts.

    Every selected card retains its source-set memberships in the manifest.
    The original C36 candidate order precedes new C37 families.
    """
    native, output = fresh(native, output)
    enums = native_enums(native)
    seen, name_ids, records = {}, {}, []
    registry=TokenRegistry(require_neural=not runtime_only)
    for path in sources:
        batch=json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
        for row in batch['cards']:
            if isinstance(row,dict) and row.get('token') is True:
                registry.add(row,enums)
    # References to previously installed catalog tokens are also legal.
    from catalog_compiler.token_registry import library, installed_tokens
    installed=library(native,require_neural=not runtime_only)
    installed_ids={row['id'] for row in identity_rows(native,read_catalogs(native/'generated'))}
    for identity in installed_tokens(native,installed,installed_ids):
        registry.add(installed.raw[identity],enums)
    for path in sources:
        path=Path(path)
        # Input paths are screen output files, each representing one set.
        source_set=path.parent.name
        batch=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
        if batch.get('schema_version')!=SCHEMA_VERSION or not isinstance(batch.get('cards'),list):
            raise ValueError(f'{path}: expected screened schema-9 batch')
        for index,raw in enumerate(batch['cards']):
            where=f'{path}:cards[{index}]'
            card,changes=normalize_reviewable(raw,where)
            decoded=decode_card(card,where,ir,enums,version=SCHEMA_VERSION)
            decoded=registry.bind(decoded)
            compile_card(decoded)
            if runtime_only:
                from catalog_compiler.runtime_admission import verify_semantic
                verify_semantic(decoded,enums,known_tokens=registry.by_id)
                family='runtime_only'
            else:
                family,_=classify(decoded)
            key=decoded.id
            label=decoded.name.casefold()
            if label in name_ids and name_ids[label]!=key:
                raise ValueError('same name with conflicting IDs: '+decoded.name)
            name_ids[label]=key
            # Description is display metadata, not execution data. All IR
            # including mana order, targets, triggers and costs must agree.
            mechanical=replace(decoded,oracle='')
            if key in seen:
                prior, row, detail=seen[key]
                if prior!=mechanical or source_set in detail['sets']:
                    raise ValueError('ambiguous or divergent reprint: '+key)
                detail['sets'].append(source_set)
            else:
                detail={'id':key,'name':decoded.name,'sets':[source_set],'new_c37_family':family in ('explicit_land','mana_creature'),'auxiliary':decoded.token}
                seen[key]=(mechanical,card,detail)
                records.append(detail)
    if not records:
        raise ValueError('no selected cards to merge')
    records.sort(key=lambda row:(row['auxiliary'],row['new_c37_family']))
    missing_prior_ids=[]
    if prior_order is not None:
        manifest=json.loads(Path(prior_order).read_text(encoding="utf-8-sig"),object_pairs_hook=reject_duplicate_keys)
        ids=manifest.get("ids")
        if (manifest.get("schema_version")!=SCHEMA_VERSION or not isinstance(ids,list)
                or any(not isinstance(key,str) or not key for key in ids) or len(set(ids))!=len(ids)):
            raise ValueError("invalid prior identity order")
        rank={key:index for index,key in enumerate(ids)}
        missing_prior_ids=[key for key in ids if key not in seen and key not in installed_ids]
        # Stable ordering: previous candidates first; new ones retain screen order.
        # Missing entries are allowed for smaller pools; only installed IDs are absolute.
        records.sort(key=lambda row:rank.get(row["id"],len(rank)))
    cards=[seen[row['id']][1] for row in records]
    result={'status':'passed','mode':'merge_runtime_screened' if runtime_only else 'merge_screened','unique_count':len(cards),
            'membership_count':sum(len(row['sets']) for row in records if not row['auxiliary']),
            'playable_count':sum(not row['auxiliary'] for row in records),'token_count':sum(row['auxiliary'] for row in records),'missing_prior_ids':missing_prior_ids,'cards':records}
    publish(output,{'summary.json':encode_json(result),
                    'selected_definitions.json':encode_json({'schema_version':SCHEMA_VERSION,'batch':'runtime_combined' if runtime_only else 'c37_combined','cards':cards})})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path(__file__).resolve().parents[1]/'native')
    parser.add_argument('--output',type=Path,required=True)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--definitions',action='append',type=Path)
    options.add_argument('--screen-set',type=Path)
    options.add_argument('--merge-screened',action='append',type=Path)
    parser.add_argument('--model-family',choices=('semantic','identity_only'),default='semantic',
                        help='fail closed when staging for an incompatible identity-only model')
    parser.add_argument('--runtime-only',action='store_true',help='screen/merge executable semantic bodies without neural projection')
    parser.add_argument('--prior-order',type=Path,help='preserve relative order of previous staged identities when merging')
    args = parser.parse_args()
    try:
        if args.runtime_only and args.definitions:
            raise ValueError('--runtime-only definitions must use stage_r1_catalog.py')
        if args.prior_order and not args.merge_screened:
            raise ValueError('--prior-order requires --merge-screened')
        if args.model_family!='semantic' and not args.definitions:
            raise ValueError('--model-family requires --definitions')
        if args.screen_set:
            result = screen(args.native,args.screen_set,args.output,runtime_only=args.runtime_only)
        elif args.merge_screened:
            result = merge_screened(args.native,args.merge_screened,args.output,prior_order=args.prior_order,runtime_only=args.runtime_only)
        else:
            result = stage(args.native,args.definitions,args.output,model_family=args.model_family)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,f'Native catalog error: {error}\n')
    print(args.output/'summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
