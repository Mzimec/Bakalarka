"""Compile the authored reference catalog into a *staged* native catalog release.

This wraps the existing Python reference generators. It does not import card
text from the network, infer rules, change card definitions or edit live files.
Run with the same Python environment that can import the reference engine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

FILES = (
    "rule_definitions.inc",
    "rule_card_order.inc",
    "encoder_catalog.inc",
    "entity_catalog.inc",
    "ability_bundles.inc",
)
NAME_ARRAY = "template_names"
RULE_ID = re.compile(r"^\s*CARDS_SHARED_CARD\((\w+)\)\s*$", re.M)
RULE_NAME = re.compile(
    r'\brule_(\w+)_name\s*=\s*("(?:\\.|[^"\\])*")\s*;'
)
NAMED_ARRAYS = {
    "encoder_catalog.inc": ("card_templates", "spell_templates", "activation_templates"),
    "entity_catalog.inc": tuple(
        f"{family}_v{version}"
        for version in (2, 3, 4)
        for family in ("cards", "spell", "activation", "mana")
    ),
    "ability_bundles.inc": ("ability_groups",),
}


def array_body(source: str, name: str) -> str:
    """Extract the generator's line-formatted outer array (not nested braces)."""
    match = re.search(
        rf"(?m)^constexpr[^\n]*\b{re.escape(name)}\s*"
        r"(?:\[[^\]\n]*\])+\s*=\s*\{\s*\n(.*?)^\};",
        source, re.S | re.M,
    )
    if not match:
        raise ValueError(f"catalog array {name!r} missing or not line-formatted")
    return match.group(1)


def names(source: str) -> list[str]:
    rows = array_body(source, NAME_ARRAY).splitlines()
    result = []
    for line in rows:
        if not line.strip():
            continue
        if not line.strip().endswith(","):
            raise ValueError(f"invalid {NAME_ARRAY} row: {line!r}")
        result.append(json.loads(line.strip()[:-1]))
    if not result or len({name.casefold() for name in result}) != len(result):
        raise ValueError("empty or duplicate card names")
    return result


def shared_ids(source: str) -> list[str]:
    result = RULE_ID.findall(source)
    rows = [line for line in source.splitlines()
            if line.strip() and not line.lstrip().startswith("//")]
    if len(result) != len(rows) or len(set(result)) != len(result):
        raise ValueError("invalid or duplicate shared card IDs")
    return result


def require_prefix(old: list[str], new: list[str], what: str) -> None:
    if new[:len(old)] != old:
        raise ValueError(f"{what} changed existing order or removed entries")


def check_tables(catalogs: dict[str, str], expected: list[str]) -> None:
    # Each source generator emits a row per ID and a trailing name comment.
    # This catches a silent omission, extra row or table-specific reordering.
    target = ["absent", *expected]
    for filename, tables in NAMED_ARRAYS.items():
        for table in tables:
            rows = [line.strip() for line in array_body(catalogs[filename], table).splitlines()
                    if line.strip()]
            actual = []
            for line in rows:
                _, separator, label = line.rpartition("//")
                if not separator:
                    raise ValueError(f"{filename}:{table} row lacks its card label")
                actual.append(label.strip())
            if actual != target:
                raise ValueError(f"{filename}:{table} does not match card ID order")
    # These profile arrays are ordered, but their existing generator doesn't
    # emit labels. Count them; order itself is supplied by the common KIND loop.
    for table in ("profiles_3", "profiles_4"):
        rows = [line for line in array_body(catalogs["entity_catalog.inc"], table).splitlines()
                if line.strip()]
        if len(rows) != len(target):
            raise ValueError(f"{table} has {len(rows)} rows; expected {len(target)}")


def audit(old: dict[str, str], new: dict[str, str]) -> dict:
    old_names = names(old["encoder_catalog.inc"])
    new_names = names(new["encoder_catalog.inc"])
    old_ids = shared_ids(old["rule_card_order.inc"])
    new_ids = shared_ids(new["rule_card_order.inc"])
    require_prefix(old_names, new_names, "card names")
    require_prefix(old_ids, new_ids, "shared rule IDs")
    if len(new_names) - len(old_names) != len(new_ids) - len(old_ids):
        raise ValueError("appended card names and shared rule IDs have different counts")
    mappings = {}
    for key, quoted in RULE_NAME.findall(new["rule_definitions.inc"]):
        if key in mappings:
            raise ValueError(f"duplicate rule name declaration: {key}")
        mappings[key] = json.loads(quoted)
    if any(key not in mappings for key in new_ids):
        raise ValueError("shared rule ID lacks a rule name declaration")
    if new_ids and [mappings[key] for key in new_ids] != new_names[-len(new_ids):]:
        raise ValueError("shared rule order disagrees with encoder names")
    for key in new_ids:
        if not re.search(rf"\bDefinition\s+rule_{re.escape(key)}\s*\{{",
                         new["rule_definitions.inc"]):
            raise ValueError(f"shared rule ID lacks its definition: {key}")
    check_tables(old, old_names)
    check_tables(new, new_names)
    width = re.search(r"\bentity_semantic_width\s*=\s*(\d+)",
                      new["entity_catalog.inc"])
    if width and len(new_names) > int(width.group(1)):
        raise ValueError("card count exceeds the identity semantic feature width")
    return {
        "existing_count": len(old_names),
        "generated_count": len(new_names),
        "appended": [
            {"id": key, "name": label, "native_id": index}
            for index, (key, label) in enumerate(
                zip(new_ids[len(old_ids):], new_names[len(old_names):]),
                start=len(old_names) + 1,
            )
        ],
        "id_order": "passed",
        "table_alignment": "passed",
        "files": {
            name: {
                "changed": old[name] != new[name],
                "baseline_sha256": digest(old[name]),
                "generated_sha256": digest(new[name]),
            }
            for name in FILES
        },
    }


def digest(source: str) -> str:
    # Normalized newlines make checks reproducible on Windows worktrees.
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def read_catalogs(directory: Path) -> dict[str, str]:
    return {name: (directory / name).read_text(encoding="utf-8") for name in FILES}


def inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


# Start a fresh interpreter to avoid importing native modules from this branch
# and to keep the reference's mutable module globals out of the parent process.
WORKER = r'''
import os
from pathlib import Path
import runpy
import sys

reference, bundles, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(reference))
os.environ["CARDS_PYTHON_REFERENCE"] = str(reference)

from native.tools.catalog.generate_rule_catalog import generated_files
from native.tools.catalog.generate_encoder_catalog import catalog
from native.tools.catalog.generate_entity_catalog import catalogue

def write(name, content):
    (output / name).write_text(content, encoding="utf-8", newline="\n")

for name, content in generated_files().items():
    if name not in ("rule_definitions.inc", "rule_card_order.inc"):
        raise ValueError("unexpected rule generator output: " + name)
    write(name, content)
write("encoder_catalog.inc", "\n".join(catalog()) + "\n")
write("entity_catalog.inc", "\n".join(catalogue()) + "\n")
module = runpy.run_path(str(bundles), run_name="catalog_build_bundles")
write("ability_bundles.inc", "\n".join(module["catalogue"]()) + "\n")
'''


def compile_reference(reference: Path, bundles: Path, output: Path) -> None:
    for name in ("generate_rule_catalog.py", "generate_encoder_catalog.py",
                 "generate_entity_catalog.py"):
        if not (reference / "native/tools/catalog" / name).is_file():
            raise ValueError(f"missing reference generator: {name}")
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", WORKER, str(reference), str(bundles), str(output)],
        cwd=reference, check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Path to Cards/ in the authored Python reference worktree")
    parser.add_argument("--native-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--output", type=Path, required=True,
                        help="New artifact directory; live catalogs are never changed")
    parser.add_argument("--check", action="store_true",
                        help="Require all five regenerated files to equal the baseline")
    args = parser.parse_args()
    reference, native, output = (p.resolve() for p in
                                 (args.reference, args.native_root, args.output))
    baseline = native / "generated"
    if inside(output, baseline) or inside(output, reference):
        parser.error("output must be outside the live generated directory and reference worktree")
    if output.exists():
        parser.error("output directory already exists; choose a fresh path")
    output.mkdir(parents=True)
    report = {
        "reference": str(reference),
        "baseline": str(baseline),
        "mode": "check" if args.check else "stage",
        "status": "failed",
        "native_build": "not_run",
        "runtime_semantics": "not_validated",
    }
    try:
        old = read_catalogs(baseline)
        bundles = native.parent / "tools/generate_ability_bundles.py"
        with tempfile.TemporaryDirectory(prefix="catalog-build-", dir=output) as temp:
            temporary = Path(temp)
            compile_reference(reference, bundles, temporary)
            new = read_catalogs(temporary)
            report.update(audit(old, new))
            changed = [name for name in FILES if report["files"][name]["changed"]]
            if args.check and changed:
                raise ValueError("baseline differs: " + ", ".join(changed))
            staged = output / "generated"
            staged.mkdir()
            for name, source in new.items():
                (staged / name).write_text(source, encoding="utf-8", newline="\n")
        report["status"] = "passed"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        report["error"] = str(error)
        print(f"Catalog build failed: {error}", file=sys.stderr)
    finally:
        (output / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output / "summary.json")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
