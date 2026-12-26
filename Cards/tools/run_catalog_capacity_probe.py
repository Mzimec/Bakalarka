"""Cross the identity-only capacity with synthetic cards, then build and load models."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

from build_catalogs import names


def constant(source, name):
    match = re.search(rf"\b{re.escape(name)}\s*=\s*(\d+)", source)
    if not match:
        raise ValueError(f"cannot find numeric constant {name}")
    return int(match.group(1))


def width_contract(native, generated):
    entity = (generated / "entity_catalog.inc").read_text(encoding="utf-8")
    match = re.search(r"EntityWidths entity_widths\[\]\s*=\s*\{(.*?)\};", entity, re.S)
    if not match:
        raise ValueError("unrecognized entity width table")
    rows = re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", match.group(1))
    if len(rows) != 3:
        raise ValueError("expected schema 2/3/4 entity widths")
    globals_, entity_, relation, argument = map(int, rows[-1])
    semantic = constant(entity, "entity_semantic_width")
    groups = constant((native / "model/encoder.hpp").read_text(encoding="utf-8"), "entity_group_count")
    actions = constant((native / "model/entity_encoder.cpp").read_text(encoding="utf-8"), "action_width")
    return globals_, entity_, relation, argument, semantic, groups, actions


def write_model(path, contract, flags):
    # Minimal finite zero-weight schema-7 file, which maps to the native
    # factorized (schema-5) encoder. H=1 keeps loading inexpensive.
    g, e, r, a, semantic, groups, actions = contract
    hidden = 1
    widths = (g + groups * (hidden + 1) + hidden + 1, actions + 3 * hidden,
              semantic, e + hidden, r + 2 * hidden, a + 3 * hidden)
    count = 2 * hidden + 1 + sum((width + 1) * hidden for width in widths) + hidden * hidden
    path.write_bytes(b"CARDPV07" + struct.pack("<II", hidden, flags) + bytes(count * 8))


def lookup_library(build):
    files = [path for path in build.rglob("*") if path.is_file() and
             path.name in ("cards_priority.dll", "libcards_priority.so", "libcards_priority.dylib")]
    if len(files) != 1:
        raise ValueError(f"expected exactly one native library; found {files}")
    return files[0]


def check_models(library, output, contract, expected_count, last_name):
    lib = ctypes.CDLL(str(library))
    lib.cards_entity_identity_count.restype = ctypes.c_size_t
    lib.cards_entity_identity_supported.restype = ctypes.c_int
    lib.cards_definition_id.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.cards_definition_id.restype = ctypes.c_int
    lib.cards_pooled_model_load.argtypes = [ctypes.c_char_p]
    lib.cards_pooled_model_load.restype = ctypes.c_void_p
    lib.cards_pooled_model_destroy.argtypes = [ctypes.c_void_p]
    lib.cards_pooled_model_destroy.restype = None
    actual = lib.cards_entity_identity_count()
    supported = bool(lib.cards_entity_identity_supported())
    encoded_name = last_name.encode("ascii")
    final_id = lib.cards_definition_id(encoded_name, len(encoded_name))
    semantic, identity = output / "semantic-zero.bin", output / "identity-zero.bin"
    write_model(semantic, contract, 6)
    write_model(identity, contract, 6 | 128)

    def loads(path):
        model = lib.cards_pooled_model_load(str(path).encode("utf-8"))
        if model:
            lib.cards_pooled_model_destroy(model)
        return bool(model)

    result = {"definition_count": actual, "identity_supported": supported,
              "last_definition_id": final_id, "semantic_model_loaded": loads(semantic),
              "identity_model_loaded": loads(identity)}
    expected_supported = expected_count <= contract[4]
    result["passed"] = (actual == final_id == expected_count and supported == expected_supported
                        and result["semantic_model_loaded"]
                        and result["identity_model_loaded"] == expected_supported)
    return result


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
        baseline = native / "generated"
        existing = len(names((baseline / "encoder_catalog.inc").read_text(encoding="utf-8")))
        contract = width_contract(native, baseline)
        if existing > contract[4]:
            raise ValueError("baseline already exceeds identity capacity; use a pre-expansion baseline")
        count = contract[4] + 1 - existing
        cards = [{"id": f"catalog_capacity_probe_{i:04d}", "name": f"Catalog Capacity Probe {i:04d}",
                  "kind": "CREATURE", "mana": "{2}{G}", "power": 2, "toughness": 3}
                 for i in range(count)]
        definitions = output / "capacity-definitions.json"
        definitions.write_text(json.dumps({"schema_version": 1, "cards": cards}, indent=2) + "\n",
                               encoding="utf-8")
        stage = output / "stage"
        report.update(existing_count=existing, added_synthetic=count,
                      expected_count=existing + count, semantic_width=contract[4])

        def run(label, command):
            path = output / (label + ".log")
            print(f"{label}: {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(path)}
            if result.returncode:
                raise ValueError(f"{label} failed; see {path}")

        run("stage", [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(reference),
                      "--definitions", str(definitions), "--output", str(stage)])
        report["catalog_stage"] = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
        if width_contract(native, stage / "generated") != contract:
            raise ValueError("semantic model dimensions changed during expansion")
        run("native", [sys.executable, str(tools / "validate_catalog_stage.py"), "--stage", str(stage),
                       "--jobs", str(args.jobs)])
        report["native_validation"] = json.loads((stage / "validation/summary.json").read_text(encoding="utf-8"))
        library = lookup_library(stage / "validation/build")
        report["model_compatibility"] = check_models(
            library, output, contract, existing + count, cards[-1]["name"])
        if not report["model_compatibility"]["passed"]:
            raise ValueError("model compatibility checks failed")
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
