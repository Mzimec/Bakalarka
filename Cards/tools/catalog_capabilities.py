"""Inventory and screen explicitly authored catalog inputs without installing them.

Passing this screen proves input decoding and rule lowering only. It does not
prove action recipes, native execution, semantic completeness or model strength.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import catalog_input as loader
from build_catalogs import (NEURAL_SUBTYPE_COLUMNS, native_subtype_names, native_subtype_capacity, native_subtype_identifier,
                            reference_subtypes, read_catalogs, reserved_native_ids, names)
from catalog_choice_recipes import supports_entity_choices


def native_enum(source, name):
    match = re.search(rf"enum class {name}\b[^{{]*\{{(.*?)\}};", source, re.S)
    if not match:
        raise ValueError(f"native enum {name} missing")
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", match.group(1), flags=re.S)
    values = [part.strip() for part in body.split(",") if part.strip()]
    if not values or any(not re.fullmatch(r"[a-z][a-z0-9_]*", value) for value in values):
        raise ValueError(f"unrecognized native enum {name}")
    return values


def vocabulary(rules, enums, compiler, native):
    header = (native / "rules/card_rules.hpp").read_text(encoding="utf-8")
    return {
        "authored": {
            "schema_versions": list(range(1, loader.SCHEMA_VERSION + 1)),
            "kinds": ["CREATURE", "INSTANT", "SORCERY", "ARTIFACT", "ENCHANTMENT"],
            "schema_9_additional_kinds": ["LAND"],
            "schema_7_sacrifice_kinds": list(loader.SACRIFICE_KINDS),
            "schema_8_static_recipients": list(loader.STAT_RECIPIENTS),
            "schema_9_spell_reductions": list(loader.SPELL_REDUCTION_RECIPIENTS),
            "schema_9_mana_colors": list(loader.COLOR_NAMES.values()),
            "schema_9_land": "untyped explicit WUBRG tap abilities, untargeted self-entry draw/life",
            "schema_9_entry_replacements": ["enters_tapped"],
            "schema_8_group_operations": list(loader.GROUP_OPS),
            "schema_8_group_filters": ["controller", "subtype", "excluded_keywords", "exclude_source"],
            "schema_9_group_filters": list(loader.GROUP_EXTENDED_FIELDS),
            "schema_7_scoped_targets": list(loader.SCOPED_TARGETS),
            "schema_9_creature_target_filters": list(loader.TARGET_FILTER_FIELDS),
            "schema_9_temporary_keyword_grants": list(loader.GRANT_KEYWORDS),
            "schema_9_instruction_aliases": list(loader.GRANT_ALIASES),
            "schema_9_target_counters": "positive power/toughness counters on a single bound creature",
            "schema_9_return_to_hand": "one bound battlefield creature, artifact or enchantment",
            "operation_targets": {op: sorted("UNTARGETED" if t is None else t for t in targets)
                                  for op, targets in sorted(loader.OPS.items())},
            "trigger_events": list(loader.DEATH_TRIGGER_EVENTS),
            "schema_6_sacrifice_cost": "one controlled creature of an explicit subtype",
            "schema_6_max_triggers": 4,
            "schema_5_token_kinds": list(loader.TOKEN_KINDS),
            "schema_5_tap_cost": True,
            "schema_5_targeted_triggers": "single mandatory SELF_ENTERS instruction",
            "schema_4_trigger_events": {
                "other_creatures": "controller-scoped and excludes source",
                "attack": "source, each own creature, or nonempty own declaration",
                "phase": "controller upkeep/end step",
                "life_gained": "controller positive life gain; no direct life-gain loop",
            },
            "schema_4_source_effects": ["ADJUST_STATS", "PLUS_COUNTER"],
            "source_amount": {"schema": 3, "operation": "GAIN_LIFE", "event": "SELF_DIES",
                              "characteristics": list(loader.SOURCE_AMOUNTS)},
            "max_activations_per_card": 1, "max_triggers_per_card": 4,
            "mana": "fixed generic and single-color WUBRG; one X for schema-2 spells",
            "choice_subset": "one X damage or 2–8 choose-one modes; entity choices require single draw/life/damage modes",
        },
        "reference_ir": {
            "card_types": [item.name for item in enums.CardType],
            "operations": [item.name for item in rules.Op],
            "targets": [item.name for item in rules.Target],
            "events": [item.name for item in rules.Event],
            "subtypes": [item.name for item in enums.CardSubtype],
        },
        "native_rules": {
            "operations": native_enum(header, "Op"),
            "targets": native_enum(header, "Target"),
            "events": native_enum(header, "Event"),
            "keyword_map": dict(sorted(compiler.KEYWORDS.items())),
            "subtypes": native_subtype_names(native),
            "subtype_capacity": native_subtype_capacity(native),
        },
        "neural": {
            "subtype_columns": list(NEURAL_SUBTYPE_COLUMNS),
            "new_subtype_names": sorted(set(item.name for item in enums.CardSubtype)
                                        - set(NEURAL_SUBTYPE_COLUMNS)),
        },
    }


def demands(raw):
    """Count explicitly structured inputs, including blocked requests; never parse text."""
    result = set()
    if not isinstance(raw, dict):
        return []
    def add(prefix, value):
        if isinstance(value, str) and value.strip():
            result.add(prefix + ":" + value.upper())
    def array(value):
        return value if isinstance(value, list) else []
    def program(value, role):
        if not isinstance(value, dict):
            return
        target = value.get("target", "UNTARGETED")
        if target is None:
            target = "UNTARGETED"
        add("target", target)
        add("target_relation", value.get("target_relation"))
        target_filter = value.get("target_filter")
        if isinstance(target_filter, dict):
            add("target_filter_subtype", target_filter.get("subtype"))
            for keyword in array(target_filter.get("required_keywords")):
                add("target_filter_required_keyword", keyword)
            for keyword in array(target_filter.get("excluded_keywords")):
                add("target_filter_excluded_keyword", keyword)
            for field in loader.GROUP_BOUND_FIELDS:
                if field in target_filter:
                    add("target_filter_bound", field)
        for command in array(value.get("commands")):
            if isinstance(command, dict):
                add("operation", command.get("op"))
                op = command.get("op")
                if isinstance(op, str) and isinstance(target, str):
                    add("operation_target", op + "/" + target)
                add("source_amount", command.get("source_amount"))
                add("token", command.get("token"))
                group = command.get("group")
                if isinstance(group, dict):
                    add("group_controller", group.get("controller"))
                    add("group_subtype", group.get("subtype"))
                    for keyword in array(group.get("excluded_keywords")):
                        add("group_excluded_keyword", keyword)
                    for keyword in array(group.get("required_keywords")):
                        add("group_required_keyword", keyword)
                    for field in loader.GROUP_BOUND_FIELDS:
                        if field in group:
                            add("group_bound", field)
                    if group.get("exclude_source") is True:
                        add("group", "EXCLUDE_SOURCE")
                if command.get("adds_x") is True:
                    add("choice", "X")
        add("program_role", role)
    add("kind", raw.get("kind"))
    if isinstance(raw.get("mana"), str):
        for token in re.findall(r"\{([^{}]+)\}", raw["mana"]):
            add("mana_symbol", "GENERIC" if token.isdigit() else token)
    for field in ("subtypes", "keywords"):
        for value in array(raw.get(field)):
            add(field, value)
    if raw.get("artifact") is True:
        add("flag", "ARTIFACT")
    for modifier in array(raw.get("continuous")):
        if isinstance(modifier, dict):
            add("static_recipient", modifier.get("recipient"))
            add("static_subtype", modifier.get("subtype"))
            for keyword in array(modifier.get("required_keywords")):
                add("static_required_keyword", keyword)
            if "minimum_life" in modifier:
                add("static_condition", "MINIMUM_LIFE")
    for ability in array(raw.get("mana_abilities")):
        if isinstance(ability, dict):
            add("mana_ability", ability.get("color"))
            if "power_threshold" in ability:
                add("mana_condition", "OWN_CREATURE_POWER")
    program(raw.get("program"), "spell")
    for row in array(raw.get("activations")):
        if isinstance(row, dict):
            program(row.get("program"), "activation")
            if row.get("tap") is True:
                add("cost", "TAP_SOURCE")
            add("sacrifice_subtype", row.get("sacrifice_subtype"))
            add("sacrifice", row.get("sacrifice"))
    for row in array(raw.get("triggers")):
        if isinstance(row, dict):
            add("trigger", row.get("event"))
            program(row.get("program"), "trigger")
    for row in array(raw.get("modes")):
        if isinstance(row, dict):
            add("choice", "MODAL")
            program(row.get("program"), "mode")
    return sorted(result)


def line_record_diagnostics(source):
    """Report likely one-record-per-line syntax problems without recovering data.

    This is only a diagnostic for malformed input in the compact authoring
    format. It is not a JSON parser or an alternative admission path.
    """
    candidates = [(number, line.strip()) for number, line in enumerate(source.splitlines(), 1)
                  if re.match(r'^\s*\{\s*"id"\s*:', line)]
    if not candidates:
        return None
    invalid_rows, missing_separators = [], []
    for index, (number, line) in enumerate(candidates):
        try:
            raw = json.loads(line.removesuffix(","), object_pairs_hook=loader.reject_duplicate_keys)
            if not isinstance(raw, dict):
                raise ValueError("expected an object")
        except ValueError as error:
            invalid_rows.append({"line": number, "error": str(error)})
            continue
        if index + 1 < len(candidates) and candidates[index + 1][0] == number + 1 and not line.endswith(","):
            missing_separators.append({"after_line": number, "before_line": number + 1})
    return {"heuristic": "one object per line, with id as first key",
            "candidate_lines": len(candidates),
            "individually_parseable": len(candidates) - len(invalid_rows),
            "invalid_rows": invalid_rows, "missing_separators": missing_separators}


def screen(paths, rules, enums, compiler, construct, *, reserved_ids=(), reserved_names=()):
    ids = {key: "existing catalog" for key in set(reserved_ids) | {rule.id for rule in rules.RULE_CARDS}}
    labels = {key: "existing catalog" for key in
              {name.casefold() for name in reserved_names} | {rule.name.casefold() for rule in rules.RULE_CARDS}}
    rows, input_issues = [], []
    for path in paths:
        path = Path(path)
        source = None
        try:
            source = path.read_text(encoding="utf-8-sig")
            data = json.loads(source, object_pairs_hook=loader.reject_duplicate_keys)
            fields = loader.obj(data, "batch", required=("schema_version", "cards"), optional=("batch",))
            version = fields["schema_version"]
            if type(version) is not int or not 1 <= version <= loader.SCHEMA_VERSION:
                raise loader.InputError("unsupported schema version")
            if "batch" in fields:
                loader.string(fields["batch"], "batch.batch")
            cards = loader.sequence(fields["cards"], "batch.cards")
            if not cards:
                raise loader.InputError("empty batch")
        except (OSError, ValueError) as error:
            issue = {"path": str(path), "error": str(error)}
            if isinstance(error, json.JSONDecodeError):
                issue.update(line=error.lineno, column=error.colno)
                if (diagnostics := line_record_diagnostics(source)) is not None:
                    issue["line_record_diagnostics"] = diagnostics
            input_issues.append(issue)
            continue
        for index, raw in enumerate(cards):
            row = {"path": str(path), "index": index,
                   "id": raw.get("id") if isinstance(raw, dict) else None,
                   "name": raw.get("name") if isinstance(raw, dict) else None,
                   "demands": demands(raw), "status": "blocked",
                   "authored_decode": "not_run", "native_rule_lowering": "not_run",
                   "reference_definition": "not_run",
                   "action_recipes": "not_run", "runtime_semantics": "not_validated"}
            rows.append(row)
            # Inventory identities even if the row fails schema decoding later.
            # Otherwise a malformed first record can hide a duplicate in a
            # later batch. Keep the first occurrence and never renumber IDs.
            location = f"{path}:cards[{index}]"
            identity_issues = []
            for field, value, seen in (("id", row["id"], ids),
                                       ("name", row["name"], labels)):
                if not isinstance(value, str) or not value.strip():
                    continue
                key = value.casefold() if field == "name" else value
                if key in seen:
                    identity_issues.append({"field": field, "first_occurrence": seen[key]})
                else:
                    seen[key] = location
            row["identity_issues"] = identity_issues
            step = "authored_decode"
            try:
                card = loader.decode_card(raw, "card", rules, enums, version=version)
                if identity_issues:
                    fields = ", ".join(item["field"] for item in identity_issues)
                    raise loader.InputError("duplicate or reserved card identity: " + fields)
                row[step] = "passed"
                step = "native_rule_lowering"
                compiler.compile_card(card)
                row[step] = "passed"
                step = "reference_definition"
                construct(card)
                row[step] = "passed"
            except (ValueError, KeyError) as error:
                row[step] = "failed"
                row["blocked_at"] = step
                message = str(error)
                for prefix in (f"{row['name']} ({row['id']}): ", f"{row['name']}: "):
                    if message.startswith(prefix):
                        message = message[len(prefix):]
                        break
                row["error"] = message
                continue
            row["projected_subtypes"] = sorted(s.name for s in getattr(card, "subtypes", ())
                                                if s.name not in NEURAL_SUBTYPE_COLUMNS)
            dynamic = "{X}" in (card.mana or "") or bool(getattr(card, "modes", ()))
            # The compiler can lower rule programs outside the neural subset.
            row["choice_policy"] = ("entity_choice_candidate" if supports_entity_choices(card)
                                    else "rules_only_candidate") if dynamic else "fixed_candidate"
            row["required_stage_flags"] = (
                (["--allow-entity-choices"] if row["choice_policy"] == "entity_choice_candidate"
                 else ["--allow-rules-only"] if dynamic else [])
                + (["--allow-subtype-projection"] if row["projected_subtypes"] else []))
            row["status"] = "rule_candidate"
    statuses = Counter(row["status"] for row in rows)
    choices = Counter(row["choice_policy"] for row in rows if row["status"] == "rule_candidate")
    blocked = Counter((row["blocked_at"], row["error"]) for row in rows if row["status"] == "blocked")
    features = Counter(feature for row in rows for feature in row["demands"])
    blocked_features = Counter(feature for row in rows if row["status"] == "blocked" for feature in row["demands"])
    return {
        "cards": rows, "input_issues": input_issues,
        "counts": {"total": len(rows), "rule_candidates": statuses["rule_candidate"], "blocked": statuses["blocked"],
                   "input_issues": len(input_issues),
                   "identity_conflict_rows": sum(bool(row["identity_issues"]) for row in rows),
                   "choice_policies": dict(sorted(choices.items())),
                   "lossy_subtype_candidates": sum(bool(row.get("projected_subtypes")) for row in rows)},
        "blockers": [{"stage": stage, "error": error, "count": count}
                     for (stage, error), count in sorted(blocked.items(), key=lambda item: (-item[1], item[0]))],
        "demand": [{"feature": feature, "cards": count, "blocked_cards": blocked_features[feature]}
                   for feature, count in sorted(features.items())],
    }


def worker(reference, native, paths):
    # The parent runs this in a fresh interpreter. No global imports or
    # reference state are reused; the actual published compiler is consulted.
    sys.path.insert(0, str(reference))
    from game.cards import rule_catalog as rules, control_cards
    from game import enums
    from native.tools.catalog import generate_rule_catalog as compiler

    vocab = vocabulary(rules, enums, compiler, native)
    ref_names = reference_subtypes(reference)
    if tuple(ref_names[:len(NEURAL_SUBTYPE_COLUMNS)]) != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("reference subtype ABI requires migration")
    if set(vocab["native_rules"]["subtypes"]) != {name.lower() for name in ref_names}:
        raise ValueError("native and reference subtype vocabularies differ")
    # Same subtype mapping as build_catalogs' isolated authored worker.
    allowed = set(vocab["native_rules"]["subtypes"])
    compiler.SUBTYPES = {s: native_subtype_identifier(s.name) for s in enums.CardSubtype if s.name.lower() in allowed}
    baseline = read_catalogs(native / "generated")
    ids, labels = reserved_native_ids(native, baseline)
    result = screen(paths, rules, enums, compiler, control_cards._build_card,
                    reserved_ids=ids, reserved_names=labels)
    result["capabilities"] = vocab
    result["existing_catalog_count"] = len(names(baseline["encoder_catalog.inc"]))
    result["global_stage_flags"] = ["--allow-subtype-projection"] if vocab["neural"]["new_subtype_names"] else []
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--definitions", type=Path, action="append", default=[])
    inputs.add_argument("--manifest", type=Path, help="Screen a verified ordered catalog manifest")
    parser.add_argument("--fail-on-blocked", action="store_true", help="Exit 1 when any card or input batch is blocked")
    args = parser.parse_args()
    output, reference, native = (p.resolve() for p in (args.output, args.reference, args.native_root))
    if output.exists() or output == reference or reference in output.parents or output == native or native in output.parents:
        parser.error("output must be fresh and outside the reference/native trees")
    output.mkdir(parents=True)
    report = {"status": "failed", "action_recipes": "not_run", "native_build": "not_run",
              "runtime_semantics": "not_validated", "definition_inputs": []}
    try:
        paths = [p.resolve() for p in args.definitions]
        if args.manifest:
            from catalog_manifest import load_manifest, text_sha256
            manifest_path = args.manifest.resolve()
            manifest_hash = text_sha256(manifest_path)
            baseline = read_catalogs(native / "generated")
            paths, expected = load_manifest(manifest_path, native, baseline)
            report["manifest"] = {"path": str(manifest_path), "normalized_sha256": manifest_hash,
                                  "expected_count": len(expected)}
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate --definitions path")
        for path in paths:
            report["definition_inputs"].append({"path": str(path), "sha256":
                hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None})
        command = [sys.executable, "-I", "-B", "-c",
                   "import sys,json; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
                   "from catalog_capabilities import worker; "
                   "print(json.dumps(worker(Path(sys.argv[2]),Path(sys.argv[3]),list(map(Path,sys.argv[4:])))))",
                   str(Path(__file__).resolve().parent), str(reference), str(native), *(str(p) for p in paths)]
        process = subprocess.run(command, cwd=reference, capture_output=True, encoding="utf-8", errors="replace")
        (output / "worker.log").write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
        if process.returncode:
            raise ValueError("capability worker failed; see worker.log")
        # Reference import diagnostics can precede the final structured line.
        report.update(json.loads(process.stdout.splitlines()[-1]))
        if args.manifest:
            if text_sha256(manifest_path) != manifest_hash:
                raise ValueError("manifest changed during screening")
            load_manifest(manifest_path, native, baseline)
            report["manifest_verified"] = True
        counts = report["counts"]
        report["all_rule_candidates"] = not (counts["blocked"] or counts["input_issues"])
        report["status"] = "passed"
    except (OSError, ValueError, IndexError) as error:
        report["error"] = str(error)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(output / "summary.json")
    return int(report["status"] != "passed" or (args.fail_on_blocked and not report.get("all_rule_candidates")))


if __name__ == "__main__":
    raise SystemExit(main())
