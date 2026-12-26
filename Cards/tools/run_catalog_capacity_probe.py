"""Cross the identity-only capacity, optionally retaining an authored manifest."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

from build_catalogs import names, read_catalogs, feature_width_contract
from catalog_manifest import load_manifest, identity_rows, extend_manifest, json_file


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


def write_model(path, contract, flags, *, nonzero=False):
    # Minimal schema-7 file, which maps to the native factorized (schema-5)
    # encoder. H=1 keeps loading inexpensive; nonzero is deterministic.
    g, e, r, a, semantic, groups, actions = contract
    hidden = 1
    widths = (g + groups * (hidden + 1) + hidden + 1, actions + 3 * hidden,
              semantic, e + hidden, r + 2 * hidden, a + 3 * hidden)
    count = 2 * hidden + 1 + sum((width + 1) * hidden for width in widths) + hidden * hidden
    payload = (struct.pack(f"<{count}d", *((i % 17 - 8) * 0.0005 for i in range(count)))
               if nonzero else bytes(count * 8))
    path.write_bytes(b"CARDPV07" + struct.pack("<II", hidden, flags) + payload)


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


def padding_count(prior_count, semantic_width):
    if not 0 < prior_count < semantic_width:
        raise ValueError("previous catalog must leave room for both boundary fixtures")
    return semantic_width + 1 - prior_count


def previous_coverage(before, previous, native_validation):
    required = {row["id"] for row in before[previous["base_count"]:]}
    covered = set(native_validation.get("semantic_cases", {}).get("exercised_overlay_ids", []))
    missing = sorted(required - covered)
    return {"required": len(required), "covered": len(required & covered), "missing": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--previous", type=Path,
                        help="Extend a verified authored manifest with temporary capacity fixtures")
    parser.add_argument("--semantic-cases", type=Path, action="append", default=[],
                        help="Optionally rerun authored runtime cases (repeatable)")
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists() or output == native or native in output.parents or output == reference or reference in output.parents:
        parser.error("output must be fresh and outside the native/reference trees")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.previous and native.parent.resolve() not in output.parents:
        parser.error("--previous requires output inside Cards, for the temporary manifest")
    if args.semantic_cases and not args.previous:
        parser.error("--semantic-cases requires --previous")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}}
    try:
        baseline = native / "generated"
        live = read_catalogs(baseline)
        existing = len(names(live["encoder_catalog.inc"]))
        old_identities = identity_rows(native, live)
        previous = None
        before = old_identities
        if args.previous:
            _, before = load_manifest(args.previous.resolve(), native, live)
            previous = json_file(args.previous.resolve())
        prior_count = len(before)
        contract = width_contract(native, baseline)
        count = padding_count(prior_count, contract[4])
        cards = [{"id": f"catalog_capacity_probe_{i:04d}", "name": f"Catalog Capacity Probe {i:04d}",
                  "kind": "CREATURE", "mana": "{2}{G}", "power": 2, "toughness": 3}
                 for i in range(count)]
        definitions = output / "capacity-definitions.json"
        definitions.write_text(json.dumps({"schema_version": 1, "cards": cards}, indent=2) + "\n",
                               encoding="utf-8")
        stage = output / "stage"
        report.update(existing_count=existing, previous_count=prior_count, added_synthetic=count,
                      expected_count=prior_count + count, semantic_width=contract[4],
                      temporary_padding=True, installed=False,
                      identity_policy="strict_one_hot_ablation")
        if previous is not None:
            manifest = extend_manifest(native.parent, old_identities, [definitions], previous)
            manifest_path = output / "capacity-manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _, expected = load_manifest(manifest_path, native, live)
            if expected[:prior_count] != before:
                raise ValueError("capacity manifest changed earlier identities")
            report["manifest"] = str(manifest_path)

        def run(label, command, summary, report_key):
            path = output / (label + ".log")
            print(f"{label}: {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(path)}
            # Keep diagnostics even if the child exits nonzero.
            if summary.is_file():
                report[report_key] = json_file(summary)
            if result.returncode:
                report["steps"][label]["log_tail"] = path.read_text(
                    encoding="utf-8", errors="replace").splitlines()[-80:]
                raise ValueError(f"{label} failed; see {path}")
            if report_key not in report:
                raise ValueError(f"{label} did not write its summary")

        stage_command = [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(reference),
                         "--output", str(stage)]
        if previous is None:
            stage_command += ["--definitions", str(definitions)]
        else:
            stage_command += ["--manifest", str(manifest_path), "--allow-entity-choices"]
        run("stage", stage_command, stage / "summary.json", "catalog_stage")
        staged = read_catalogs(stage / "generated")
        if (width_contract(native, stage / "generated") != contract
                or feature_width_contract(staged["entity_catalog.inc"]) != feature_width_contract(live["entity_catalog.inc"])):
            raise ValueError("semantic model dimensions changed during expansion")
        report["model_dimensions_unchanged"] = True
        staged_ids = identity_rows(native, staged)
        if staged_ids[:prior_count] != before:
            raise ValueError("capacity stage changed earlier identities")
        if len(staged_ids) != prior_count + count:
            raise ValueError("unexpected expanded definition count")
        report["previous_identity_order"] = "passed"
        if report["catalog_stage"].get("overlay_entity_ready") is not True:
            raise ValueError("capacity stage not entity-ready")
        native_command = [sys.executable, str(tools / "validate_catalog_stage.py"), "--stage", str(stage),
                          "--jobs", str(args.jobs), "--identity-boundary-probe"]
        for path in args.semantic_cases:
            native_command += ["--semantic-cases", str(path.resolve())]
        run("native", native_command, stage / "validation/summary.json", "native_validation")
        if args.semantic_cases:
            coverage = previous_coverage(before, previous, report["native_validation"])
            report["previous_case_coverage"] = coverage
            if coverage["missing"]:
                raise ValueError("runtime cases did not exercise all previous overlay IDs")
        library = lookup_library(stage / "validation/build")
        report["model_compatibility"] = check_models(
            library, output, contract, prior_count + count, cards[-1]["name"])
        if not report["model_compatibility"]["passed"]:
            raise ValueError("model compatibility checks failed")
        if report["native_validation"].get("identity_boundary_inference") != "passed":
            raise ValueError("missing high-ID inference validation")
        report["identity_boundary_inference"] = "passed"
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
