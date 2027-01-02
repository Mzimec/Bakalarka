"""Compile a schema-10 ability module to native code and lossless neural graph IR.

This is not yet a full card catalog compiler. It neither installs tables nor
claims compatibility with existing trained models.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import tempfile

from build_catalogs import native_subtype_names, native_subtype_identifier, shared_ids
from catalog_input import reject_duplicate_keys
from rules_ir import decode_module, compile_program, emit_cpp, semantic_graph


def native_token_ids(native):
    native = Path(native)
    order = set(shared_ids((native/"generated/rule_card_order.inc").read_text(encoding="utf-8")))
    source = (native/"generated/rule_definitions.inc").read_text(encoding="utf-8")
    # The three original token definitions live in the native static prefix.
    result = {"goblin_token", "spirit_token", "cat_token"}
    for key, definition in re.findall(r"(?ms)^inline constexpr Definition rule_(\w+)\{(.*?)^\};", source):
        if key in order and re.search(r"(?m)^\s*\.token = true,", definition):
            result.add(key)
    return result


def compile_module(path, native):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicate_keys)
    programs = decode_module(raw, subtypes=[x.upper() for x in native_subtype_names(Path(native))
                                           if not x.startswith("chosen_")], tokens=native_token_ids(native))
    bytecode = [compile_program(p) for p in programs]
    cpp = "\n".join(emit_cpp(c, subtype_identifier=native_subtype_identifier) for c in bytecode)
    graph = {"graph_version": 3, "abilities": {p.id: semantic_graph(p) for p in programs}}
    summary = {"schema_version": 10, "ability_count": len(programs), "installable": False,
               "model_ready": False, "runtime": "experimental_resumable_program",
               "programs": [{"id": c.id, "instructions": len(c.instructions), "queries": len(c.queries),
                             "locals": c.locals, "reads_library": c.reads_library, "reads_history": c.reads_history, "target": c.target, "event":c.event, "reads_source_facts":c.reads_source_facts, "creates_tokens": c.creates_tokens,
                             "modifies_toughness": c.modifies_toughness, "grants_keywords": c.grants_keywords, "can_suspend": c.can_suspend, "second_target": c.second_target,
                             "reads_payment": c.reads_payment, "layer_programs": len(c.layers)}
                            for c in bytecode]}
    return cpp, graph, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--definitions", type=Path, required=True)
    parser.add_argument("--native", type=Path, default=Path(__file__).resolve().parents[1]/"native")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out, native = args.output.resolve(), args.native.resolve()
    try:
        if out.exists() or native == out or native in out.parents or out in native.parents:
            raise ValueError("use fresh output directory outside native")
        cpp, graph, summary = compile_module(args.definitions, native)
        payload = {"programs.inc": cpp, "semantic_graphs.json": json.dumps(graph, indent=2)+"\n"}
        summary["sha256"] = {name: hashlib.sha256(text.encode()).hexdigest() for name,text in payload.items()}
        payload["summary.json"] = json.dumps(summary, indent=2)+"\n"
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)/"stage"
            stage.mkdir()
            for name,text in payload.items():
                (stage/name).write_text(text, encoding="utf-8", newline="\n")
            stage.rename(out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"R1 compile error: {exc}\n")
    print(out/"summary.json")


if __name__ == "__main__":
    main()
