"""Stage rules-only C++ declarations from authored JSON, without a Python engine checkout.

The rules-only output is deliberately incomplete: do not copy it into the
live native generated directory. The neural tables must be compiled and
validated together with the rules before installing a catalog.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tempfile

from build_catalogs import (CPP_SUBTYPE_KEYWORDS, check_definition_capacity, digest, inside, native_subtype_names,
                            read_catalogs, shared_ids)
from catalog_manifest import identity_rows, identity_sha256
from catalog_input import SCHEMA_VERSION, load_cards
from catalog_compiler import ir
from catalog_compiler.lower import compile_card, needs_choice_template
from catalog_compiler.vocabulary import native_enums
from catalog_compiler.token_registry import link_batch

RULE_FILES = ("rule_definitions.inc", "rule_card_order.inc")
DECLARATION = re.compile(r"(?m)^inline constexpr [\w:]+ (\w+)\s*(?:\[|\{|=)")


def compile_rules(native, paths, *, require_neural=True):
    native = Path(native).resolve()
    paths = tuple(paths)
    baseline = read_catalogs(native / "generated")
    if "#define CARDS_RUNTIME_ONLY_CATALOG 1" in baseline["rule_definitions.inc"]:
        raise ValueError("runtime-only artifacts cannot become authoritative catalog baselines")
    installed = identity_rows(native, baseline)
    cards = load_cards(paths, ir, native_enums(native),
                       reserved_ids=[row["id"] for row in installed] + ["count"],
                       reserved_names=[row["name"] for row in installed])
    check_definition_capacity(len(installed) + len(cards))
    cards=link_batch(native,cards,[row["id"] for row in installed],require_neural=require_neural)
    for card in cards:
        if card.id in CPP_SUBTYPE_KEYWORDS:
            raise ValueError(f"{card.id}: reserved C++ identifier")
    declarations = [compile_card(card) for card in cards]
    staged = {
        RULE_FILES[0]: baseline[RULE_FILES[0]].rstrip("\n") + "\n\n"
                       + "\n\n".join(declarations) + "\n",
        RULE_FILES[1]: baseline[RULE_FILES[1]].rstrip("\n") + "\n"
                       + "".join(f"CARDS_SHARED_CARD({card.id})\n" for card in cards),
    }
    duplicates = sorted(name for name, count in Counter(
        DECLARATION.findall((native / "rules/card_rules.hpp").read_text(encoding="utf-8")
                            + "\n" + staged[RULE_FILES[0]])).items() if count > 1)
    if duplicates:
        raise ValueError("colliding generated declarations: " + ", ".join(duplicates))
    old_ids = shared_ids(baseline[RULE_FILES[1]])
    if shared_ids(staged[RULE_FILES[1]]) != old_ids + [card.id for card in cards]:
        raise ValueError("staged native ID order mismatch")
    if any(not staged[name].startswith(baseline[name]) for name in RULE_FILES):
        raise ValueError("installed rule table is not an exact prefix")
    appended = [
        {"id": card.id, "name": card.name, "native_id": index,
         "requires_dynamic_recipe": needs_choice_template(card)}
        for index, card in enumerate(cards, len(installed) + 1)
    ]
    summary = {
        "status": "passed",
        "mode": "native_rules_only",
        "schema_version": SCHEMA_VERSION,
        "definition_inputs": [str(path) for path in paths],
        "existing_count": len(installed),
        "staged_count": len(installed) + len(cards),
        "existing_identity_sha256": identity_sha256(installed),
        "appended": appended,
        "id_order": "passed",
        "existing_rule_prefix": "passed",
        "baseline_table_alignment": "passed",
        "native_subtype_count": len(native_subtype_names(native)),
        "reference_gameplay_imported": False,
        "legacy_parity": "not_requested",
        "native_build": "not_run",
        "runtime_semantics": "not_validated",
        "neural_ready": False,
        "installable": False,
        "baseline_neural_tables": {name: digest(value) for name, value in baseline.items()
                                   if name not in RULE_FILES},
        "files": {name: {"baseline_sha256": digest(baseline[name]),
                         "staged_sha256": digest(staged[name])} for name in RULE_FILES},
    }
    return staged, summary


def stage(native, paths, output, *, verify_against=None):
    native, output = Path(native).resolve(), Path(output).resolve()
    if inside(output, native) or inside(native, output):
        raise ValueError("rules-only output must be outside the live native tree")
    if output.exists():
        raise ValueError("choose a fresh output directory")
    staged, summary = compile_rules(native, list(paths))
    if verify_against is not None:
        for name in RULE_FILES:
            expected = (Path(verify_against) / name).read_text(encoding="utf-8")
            if expected != staged[name]:
                raise ValueError(f"legacy rule compiler parity mismatch: {name}")
        summary["legacy_parity"] = "passed"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete output; failure during compilation creates no
    # artifacts, and the staging directory never touches live generated files.
    with tempfile.TemporaryDirectory(prefix=".native-rules-", dir=output.parent) as temp:
        prepared = Path(temp) / "stage"
        prepared.mkdir()
        for name, value in staged.items():
            (prepared / name).write_text(value, encoding="utf-8", newline="\n")
        (prepared / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                               encoding="utf-8", newline="\n")
        if output.exists():
            raise ValueError("output directory appeared during compilation")
        prepared.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--definitions", action="append", type=Path, required=True,
                        help="Ordered authored batch path (repeat for multiple batches)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-against", type=Path,
                        help="Optional directory containing the legacy staged rule tables")
    args = parser.parse_args()
    try:
        stage(args.native, args.definitions, args.output, verify_against=args.verify_against)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Native rules staging error: {error}\n")
    print(args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
