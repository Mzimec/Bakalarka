"""Verify native subtype support without changing the model feature vocabulary."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

from build_catalogs import array_body, native_subtype_names
from run_catalog_capacity_probe import width_contract


def reference_subtypes(reference: Path) -> list[str]:
    module = ast.parse((reference / "game/enums.py").read_text(encoding="utf-8"))
    cls, = (node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "CardSubtype")
    result = []
    for node in cls.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # class docstring or description
        if (not isinstance(node, ast.Assign) or len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or not isinstance(node.value, ast.Call)
                or not isinstance(node.value.func, ast.Name) or node.value.func.id != "auto"):
            raise ValueError("unexpected reference CardSubtype enum layout")
        result.append(node.targets[0].id)
    if not result or len(result) != len(set(result)):
        raise ValueError("empty or duplicate reference subtypes")
    return result


def check_subtype_rows(generated: Path, vocabulary: list[str], card: dict) -> dict:
    expected_mask = sum(1 << vocabulary.index(subtype) for subtype in card["subtypes"])
    source = (generated / "entity_catalog.inc").read_text(encoding="utf-8")
    masks = {}
    for version in (2, 3, 4):
        table = f"cards_v{version}"
        lines = [line for line in array_body(source, table).splitlines()
                 if line.rpartition("//")[2].strip() == card["name"]]
        if len(lines) != 1:
            raise ValueError(f"{table}: expected one subtype probe row")
        match = re.match(r"\s*\{\s*(\d+)ULL\s*,", lines[0])
        if not match or int(match.group(1)) != expected_mask:
            raise ValueError(f"{table}: generated subtype mask differs from reference ordering")
        masks[table] = int(match.group(1))
    return {"reference_mask": expected_mask, "reference_indices": [
        vocabulary.index(subtype) for subtype in card["subtypes"]], "generated_masks": masks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists():
        parser.error("output already exists")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}}
    try:
        vocab = reference_subtypes(reference)
        native_vocab = native_subtype_names(native)
        if set(native_vocab) != {name.lower() for name in vocab}:
            raise ValueError("native subtype vocabulary does not match the reference")
        report.update(native_subtype_count=len(native_vocab), reference_subtype_count=len(vocab))
        definitions = tools / "catalog_examples/subtype_probe.json"
        card, = json.loads(definitions.read_text(encoding="utf-8"))["cards"]
        stage = output / "stage"

        def run(label, command):
            path = output / (label + ".log")
            print(f"{label}: {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(path)}
            if result.returncode:
                raise ValueError(f"{label} failed; see {path}")

        run("baseline", [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(reference),
                         "--output", str(output / "baseline"), "--check"])
        report["baseline"] = json.loads((output / "baseline/summary.json").read_text(encoding="utf-8"))
        run("stage", [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(reference),
                      "--definitions", str(definitions), "--output", str(stage)])
        report["catalog_stage"] = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
        if width_contract(native, stage / "generated") != width_contract(native, native / "generated"):
            raise ValueError("subtype expansion changed model dimensions")
        report["model_dimensions_unchanged"] = True
        report["subtype_rows"] = check_subtype_rows(stage / "generated", vocab, card)
        run("native", [sys.executable, str(tools / "validate_catalog_stage.py"), "--stage", str(stage),
                       "--jobs", str(args.jobs), "--subtype-probe"])
        report["native_validation"] = json.loads((stage / "validation/summary.json").read_text(encoding="utf-8"))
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
