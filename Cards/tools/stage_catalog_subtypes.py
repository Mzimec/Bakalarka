"""Stage append-only subtype labels for the two engine worktrees.

Consumes declared subtype metadata only; never installs card definitions or
interprets rule text. The 48 learned subtype columns remain separate.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import difflib
import json
from pathlib import Path
import re
import tempfile

from build_catalogs import (NEURAL_SUBTYPE_COLUMNS, native_subtype_capacity,
                            native_subtype_names, native_subtype_identifier, reference_subtypes)
from catalog_input import reject_duplicate_keys


LABEL = re.compile(r"[A-Z][A-Z0-9_]*\Z")
RESERVED = {"NONE", "COUNT"}
CATEGORICAL_ENUMS = {"CardType", "ManaType", "ZoneType", "CounterType"}
# Literal labels only. Recognize authoring metadata spellings without claiming
# that the corresponding filter or mutation is executable.
SCALAR_FIELDS = {"subtype", "sacrifice_subtype", "required_subtype",
                 "has_subtype", "source_subtype", "target_has_subtype"}
LIST_FIELDS = {"subtypes", "any_subtypes", "all_subtypes", "subtypes_any",
               "excluded_subtypes", "required_subtypes", "source_any_subtypes",
               "add_subtypes", "set_subtypes"}


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def normalized_label(value):
    if not isinstance(value, str) or not LABEL.fullmatch(value.upper()) or not value.isascii():
        raise ValueError(f"invalid subtype identifier: {value!r}")
    label = value.upper()
    if label in RESERVED:
        raise ValueError(f"reserved subtype identifier: {label}")
    native_subtype_identifier(label)
    return label


def declared_labels(paths):
    """Report only explicit typed metadata fields, never infer from prose."""
    labels, invalid = Counter(), Counter()
    def add(value):
        try:
            labels[normalized_label(value)] += 1
        except ValueError:
            invalid[repr(value)] += 1
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in SCALAR_FIELDS:
                    add(child)
                elif key in LIST_FIELDS:
                    if isinstance(child, list):
                        for item in child:
                            add(item)
                    else:
                        invalid[repr(child)] += 1
                else:
                    visit(child)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    for path in paths:
        data = json.loads(read(path), object_pairs_hook=reject_duplicate_keys)
        if not isinstance(data, dict) or not isinstance(data.get("cards"), list):
            raise ValueError(f"{path}: expected an authored cards array")
        visit(data["cards"])
    return labels, invalid


def frozen_reference_columns(reference):
    path = reference / "game/ai/training/subtype_features.py"
    tree = ast.parse(read(path))
    found = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == "NEURAL_SUBTYPE_COLUMNS"
                     for target in node.targets)]
    if len(found) != 1 or ast.literal_eval(found[0]) != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("Python runtime does not have the reviewed frozen subtype vocabulary")
    return NEURAL_SUBTYPE_COLUMNS


def category_collisions(source):
    tree = ast.parse(source)
    result = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in CATEGORICAL_ENUMS:
            result.update(target.id for statement in node.body if isinstance(statement, ast.Assign)
                          for target in statement.targets if isinstance(target, ast.Name))
    return result


def plan_extension(reference, native, requested):
    reference, native = Path(reference), Path(native)
    frozen_reference_columns(reference)
    py_path, cpp_path = reference / "game/enums.py", native / "rules/card_rules.hpp"
    py, cpp = read(py_path), read(cpp_path)
    old_py, old_cpp = reference_subtypes(reference), native_subtype_names(native)
    if tuple(old_py[:len(NEURAL_SUBTYPE_COLUMNS)]) != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("existing Python subtype order changed")
    if set(old_py) != {name.upper() for name in old_cpp}:
        raise ValueError("native and Python subtype vocabularies differ")
    new = sorted({normalized_label(label) for label in requested} - set(old_py))
    conflicts = sorted(set(new) & category_collisions(py))
    if conflicts:
        raise ValueError("new subtype aliases a modeled category: " + ", ".join(conflicts))
    capacity = native_subtype_capacity(native)
    if len(old_cpp) + len(new) >= capacity:
        raise ValueError("native subtype capacity exceeded (zero is reserved)")
    if not new:
        return py, cpp, py, cpp, [], len(old_py), capacity
    enum, = [node for node in ast.parse(py).body
             if isinstance(node, ast.ClassDef) and node.name == "CardSubtype"]
    lines = py.splitlines(keepends=True)
    lines[enum.end_lineno:enum.end_lineno] = [f"    {label} = auto()\n" for label in new]
    updated_py = "".join(lines)
    match = re.search(r"(enum class Subtype[^\n]*\{)(.*?)(\bcount\s*\};)", cpp, re.S)
    if not match:
        raise ValueError("cannot locate native subtype sentinel")
    insert = "".join(f"{native_subtype_identifier(label)},\n    " for label in new)
    updated_cpp = cpp[:match.start(3)] + insert + cpp[match.start(3):]
    # Validate exactly the edited source with the existing independent readers.
    with tempfile.TemporaryDirectory() as temp:
        probe = Path(temp)
        (probe / "game").mkdir()
        (probe / "rules").mkdir()
        (probe / "game/enums.py").write_text(updated_py, encoding="utf-8")
        (probe / "rules/card_rules.hpp").write_text(updated_cpp, encoding="utf-8")
        if reference_subtypes(probe) != old_py + new:
            raise ValueError("Python subtype extension did not preserve order")
        if native_subtype_names(probe) != old_cpp + [label.lower() for label in new]:
            raise ValueError("native subtype extension did not preserve order")
    return py, cpp, updated_py, updated_cpp, new, len(old_py), capacity


def unified_patch(old, new, path):
    if old == new:
        return ""
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                         fromfile="a/" + path, tofile="b/" + path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Python branch Cards root")
    parser.add_argument("--native-root", type=Path, default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--definitions", type=Path, action="append", default=[], help="inventory explicit subtype labels")
    parser.add_argument("--subtype", action="append", default=[], help="reviewed subtype to append")
    parser.add_argument("--stage-declared", action="store_true", help="explicitly stage all valid declared missing labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference, native, output = (path.resolve() for path in (args.reference, args.native_root, args.output))
    if output.exists() or output == reference or reference in output.parents or output == native or native in output.parents:
        parser.error("output must be fresh and outside the reference/native trees")
    if not args.definitions and not args.subtype:
        parser.error("provide authored definitions for inventory or explicit subtype labels")
    if args.stage_declared and not args.definitions:
        parser.error("--stage-declared requires --definitions")
    try:
        labels, invalid = declared_labels(args.definitions)
        existing = set(reference_subtypes(reference))
        collisions = category_collisions(read(reference / "game/enums.py"))
        requested = list(args.subtype)
        if args.stage_declared:
            requested.extend(set(labels) - existing - collisions)
        old_py, old_cpp, new_py, new_cpp, new, count, capacity = plan_extension(reference, native, requested)
        output.mkdir(parents=True)
        for name, patch in (
            ("native-subtypes.patch", unified_patch(old_cpp, new_cpp, "Cards/native/rules/card_rules.hpp")),
            ("python-subtypes.patch", unified_patch(old_py, new_py, "Cards/game/enums.py")),
        ):
            if patch:
                (output / name).write_bytes(patch.encode("utf-8"))
        report = {"status": "passed", "existing_subtype_count": count,
                  "native_capacity": capacity, "new_subtype_count": len(new), "appended": new,
                  "declared_missing": dict(sorted((key, value) for key, value in labels.items() if key not in existing)),
                  "declared_category_collisions": sorted((set(labels) - existing) & collisions),
                  "invalid_declared_values": dict(sorted(invalid.items())),
                  "neural_columns": len(NEURAL_SUBTYPE_COLUMNS), "old_ids_preserved": True,
                  "source_changed": False, "runtime_semantics": "not_validated",
                  "neural_projection": "explicit_lossy" if new or count > len(NEURAL_SUBTYPE_COLUMNS) else "not_needed"}
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(output / "summary.json")
        return 0
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(2, f"subtype extension error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
