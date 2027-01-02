"""Stage the entire decoded catalog using schema-10 semantic bodies.

The schema-9 loader is the migration front end; the owning cost, targeting,
trigger, static and replacement wrappers remain native typed structures.
A distinct generated overlay links the immutable bytecode by card ID + role.
It is not a production installer or a neural graph-to-tensor compiler.
"""
from collections import defaultdict, Counter
import argparse
import hashlib
import json
from pathlib import Path
import re

from build_catalogs import read_catalogs, native_subtype_identifier
from catalog_compiler import ir
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.paths import legacy_definitions_path
from catalog_input import load_cards
from catalog_manifest import identity_rows
from rules_ir.legacy_adapter import audit
from rules_ir import decode_module, compile_program, emit_cpp, semantic_graph
from stage_native_catalog import compile_catalog, fresh, publish, encode_json


def generate_overlay(cards, module, migration, subtypes):
    """Compile and link every explicitly decoded body, or reject the batch."""
    if migration["blocked"]:
        raise ValueError(f'{migration["blocked"]} untranslatable bodies; no partial silent fallback')
    programs=decode_module(module,subtypes=subtypes,tokens=[c.id for c in cards if c.token])
    codes={p.id:compile_program(p) for p in programs}
    roles=defaultdict(dict)
    assigned=set()
    if len({c.id for c in cards})!=len(cards):
        raise ValueError("duplicate card identity")
    for row in migration["rows"]:
        card_id,role,program=row["card_id"],row["role"],row["module_id"]
        if role in roles[card_id] or program not in codes or program in assigned:
            raise ValueError("ambiguous body association")
        roles[card_id][role]=program
        assigned.add(program)
    if assigned!=set(codes):
        raise ValueError("incomplete or aliased body association")
    lines=["// Generated from typed schema-10 programs and checked native wrappers.",
           "namespace r1_linked {"]
    lines += [emit_cpp(c,subtype_identifier=native_subtype_identifier) for c in codes.values()]
    link=[]
    entries=[]
    for card in cards:
        mapping=roles.pop(card.id,{})
        expected=({"spell"} if card.program is not None else set()) | {
            f"{role}_{i}" for role,seq in (("trigger",card.triggers),("activation",card.activations),("mode",card.modes))
            for i in range(len(seq))}
        if set(mapping)!=expected or not re.fullmatch(r"[a-z][a-z0-9_]*",card.id):
            raise ValueError(f"{card.id}: incomplete role mapping")
        index=f"static_cast<int>(CardKind::{card.id})-1"
        ref=f"unlinked_catalog[{index}]"
        if 'spell' in mapping:
            link.append(f"    spell(rows[{index}], r1_program_{mapping['spell']});")
        for role, seq, typ, field in (
            ("trigger",card.triggers,"Trigger","triggers"),
            ("activation",card.activations,"Activation","activations"),
            ("mode",card.modes,"SpellMode","modes"),
        ):
            if not seq:
                continue
            name=f"r1_{card.id}_{field}"
            if role=="mode":
                for i in range(len(seq)):
                    lines.append(f"inline constexpr Command {name}_{i}_commands[]{{body(r1_program_{mapping[f'{role}_{i}']})}};")
            lines.append(f"inline constexpr auto {name} = [] {{")
            count=len(seq)+(len(card.mana_abilities) if role=="activation" else 0)
            lines.append(f"    auto rows=copy<{typ},{count}>({ref}.{field});")
            for i in range(len(seq)):
                program=f"r1_program_{mapping[f'{role}_{i}']}"
                extra=f"{name}_{i}_commands, " if role=="mode" else ""
                lines.append(f"    {role}(rows[{i}], {extra}{program});")
            lines.append("    return rows;\n}();")
            link.append(f"    rows[{index}].{field} = {name};")
        entries.append({"id":card.id,"bodies":mapping,"wrapper":"checked_original_native"})
    if roles:
        raise ValueError("unmatched card bodies")
    lines.extend(["constexpr auto make_catalog() {","    auto rows=unlinked_catalog;",*link,
                  "    return rows;","}","} // namespace r1_linked",""])
    graph={"graph_version":3,"cards":entries,
           "abilities":{p.id:semantic_graph(p) for p in programs}}
    return "\n".join(lines),graph


def stage(native, legacy, definitions, output, *, runtime_only=False):
    native,output=fresh(native,output)
    enums=native_enums(native)
    baseline=read_catalogs(native/"generated")
    installed=identity_rows(native,baseline)
    cards=load_cards([legacy,*definitions],ir,enums)
    if len(cards)<len(installed):
        raise ValueError("missing installed definitions")
    # The legacy definitions are the verified authored reference, in native
    # order; no name or ID may silently remap a body.
    if [(c.id,c.name) for c in cards[:len(installed)]] != [(x["id"],x["name"]) for x in installed]:
        raise ValueError("legacy identities/order disagree with installed catalog")
    if runtime_only:
        from stage_native_rules import compile_rules
        from catalog_compiler.runtime_admission import pad_disabled_tables
        rules, reference = compile_rules(native,definitions,require_neural=False)
        tables = pad_disabled_tables(baseline,rules,reference['appended'])
    else:
        tables,reference=compile_catalog(native,definitions)
    appended=reference["appended"]
    if [(c.id,c.name) for c in cards[len(installed):]] != [(x["id"],x["name"]) for x in appended]:
        raise ValueError("appended identities/order disagree with staged catalog")
    subtypes=[x.name for x in enums.CardSubtype]
    migration,module=audit(cards,subtypes)
    overlay,graph=generate_overlay(cards,module,migration,subtypes)
    for index,entry in enumerate(graph["cards"],1):
        entry["native_id"]=index
    tables["r1_linked_catalog.inc"]=overlay
    report={"status":"staged","mode":"runtime_only_semantic_link" if runtime_only else "whole_card_semantic_link","schema_version":10,
            "existing_count":len(installed),"staged_count":len(cards),
            "deck_eligible_count":sum(not c.token for c in cards),
            "token_count":sum(c.token for c in cards),
            "complete_body_definitions":sum(bool(x["bodies"]) for x in graph["cards"]),
            "linked_bodies":migration["translated"],"blocked_bodies":migration["blocked"],
            "role_counts":dict(Counter(r["role"].split("_")[0] for r in migration["rows"])),
            "identity_order":"passed","native_build":"not_run","runtime_parity":"not_run",
            "source_changed":False,"installable":False,"neural_ready":False,
            "neural_tables":"disabled_alignment_only" if runtime_only else "legacy_reference_only; graph compilation is separate",
            "runtime_only":runtime_only,
            "graph_version":3,"files":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in tables.items()},
            "cards":graph["cards"]}
    publish(output,{**{"generated/"+k:v for k,v in tables.items()},
                    "semantic_graphs.json":encode_json(graph),"translated_abilities.json":encode_json(module),
                    "migration.json":encode_json(migration),"summary.json":encode_json(report)})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path,default=Path(__file__).resolve().parents[1]/"native")
    parser.add_argument("--legacy",type=Path)
    parser.add_argument("--definitions",type=Path,action="append",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--runtime-only",action="store_true",help="stage executable rules without legacy neural features")
    args=parser.parse_args()
    try:
        stage(args.native,args.legacy or legacy_definitions_path(Path(__file__).resolve().parent),args.definitions,args.output,runtime_only=args.runtime_only)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.exit(1,f"R1 full-card staging error: {exc}\n")
    print(args.output/"summary.json")


if __name__=="__main__":
    main()
