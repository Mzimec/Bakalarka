"""Validate opt-in subtype projection using isolated synthetic enum extensions."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from build_catalogs import NEURAL_SUBTYPE_COLUMNS, native_subtype_names, reference_subtypes
from run_catalog_subtype_probe import check_subtype_rows
from validate_catalog_stage import copy_native

EXTENSIONS = tuple(f"CATALOG_EXTENSION_{i:02d}" for i in range(1, 18))


def extend_reference(root):
    path = root / "game/enums.py"
    source = path.read_text(encoding="utf-8-sig")
    if tuple(reference_subtypes(root)) != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("C09 fixture expects the original reference vocabulary")
    enum, = [node for node in ast.parse(source).body
             if isinstance(node, ast.ClassDef) and node.name == "CardSubtype"]
    lines = source.splitlines(keepends=True)
    lines[enum.end_lineno:enum.end_lineno] = [f"    {name} = auto()\n" for name in EXTENSIONS]
    path.write_text("".join(lines), encoding="utf-8")
    if tuple(reference_subtypes(root)) != NEURAL_SUBTYPE_COLUMNS + EXTENSIONS:
        raise ValueError("fixture reference subtype extension failed")


def extend_native(root):
    path = root / "rules/card_rules.hpp"
    names = native_subtype_names(root)
    if len(names) != 48:
        raise ValueError("C09 fixture expects the original native vocabulary")
    source = path.read_text(encoding="utf-8")
    match = re.search(r"(enum class Subtype[^\n]*\{)(.*?)(\bcount\s*\};)", source, re.S)
    if not match:
        raise ValueError("cannot locate native subtype sentinel")
    extra = "".join(f"{name.lower()},\n    " for name in EXTENSIONS)
    path.write_text(source[:match.start(3)] + extra + source[match.start(3):], encoding="utf-8")
    if native_subtype_names(root) != names + [name.lower() for name in EXTENSIONS]:
        raise ValueError("fixture native subtype extension failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists() or output == reference or reference in output.parents:
        parser.error("output must be fresh and outside the reference")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}}
    try:
        # Keep the original reference and native worktrees untouched.
        fixture_reference = output / "ref"
        fixture_native = output / "fixture/native"
        ignore = shutil.ignore_patterns(".git", ".venv", "venv", "__pycache__", "*.pyc",
                                        "artifacts", "build", "dist", ".pytest_cache")
        shutil.copytree(reference, fixture_reference, ignore=ignore)
        fixture_native.parent.mkdir()
        copy_native(native, native, fixture_native)
        shutil.copytree(tools, fixture_native.parent / "tools", ignore=ignore)
        extend_reference(fixture_reference)
        extend_native(fixture_native)
        report["synthetic_subtypes"] = list(EXTENSIONS)

        definitions = output / "projection-probe.json"
        batch = json.loads((tools / "catalog_examples/subtype_probe.json").read_text(encoding="utf-8"))
        card, = batch["cards"]
        card["subtypes"].append(EXTENSIONS[-1])
        definitions.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
        stage = output / "stage"
        def run(label, command, summary, expected=0):
            log = output / (label + ".log")
            print(f"{label}: {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(log)}
            if summary.is_file():
                report[label] = json.loads(summary.read_text(encoding="utf-8-sig"))
            if result.returncode != expected:
                raise ValueError(f"{label} exited {result.returncode}; see {log}")
            return report.get(label, {})

        common = [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(fixture_reference),
                  "--native-root", str(fixture_native)]
        strict = run("strict", common + ["--output", str(output / "strict"), "--check"],
                     output / "strict/summary.json", expected=1)
        if "explicitly allow subtype projection" not in strict.get("error", ""):
            raise ValueError("strict rejection did not identify subtype projection")
        report["strict_gate"] = "passed"
        baseline = run("baseline", common + ["--output", str(output / "baseline"), "--check",
                                              "--allow-subtype-projection"], output / "baseline/summary.json")
        if baseline.get("projected_subtype_memberships") != {}:
            raise ValueError("baseline unexpectedly lost subtype information")
        staged = run("catalog_stage", common + ["--output", str(stage), "--definitions", str(definitions),
                                               "--allow-subtype-projection"], stage / "summary.json")
        if (staged.get("projected_subtype_memberships") != {card["name"]: [EXTENSIONS[-1]]}
                or staged.get("overlay_neural_ready") is not False
                or staged.get("overlay_entity_ready") is not False
                or staged.get("model_dimensions_unchanged") is not True
                or staged.get("semantic_unknown_subtype_marker") != "passed"
                or staged.get("tactical_unknown_subtype_marker") != "passed"):
            raise ValueError("projection readiness or loss report inconsistent")
        known_card = dict(card, subtypes=[s for s in card["subtypes"] if s in NEURAL_SUBTYPE_COLUMNS])
        report["projected_subtype_rows"] = check_subtype_rows(stage / "generated", list(NEURAL_SUBTYPE_COLUMNS),
                                                               known_card)
        run("native_validation", [sys.executable, str(tools / "validate_catalog_stage.py"),
                  "--stage", str(stage), "--native-root", str(fixture_native),
                  "--jobs", str(args.jobs), "--projected-subtype-probe"],
            stage / "validation/summary.json")
        report["status"] = "passed"
    except (OSError, ValueError, KeyError) as error:
        report["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(output / "summary.json")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
