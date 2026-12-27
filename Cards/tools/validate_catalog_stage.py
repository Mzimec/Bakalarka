"""Build and test a staged catalog without changing the live native sources."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

from build_catalogs import FILES, digest, read_catalogs, native_subtype_names, native_subtype_capacity


PROBE_IDS = ("catalog_probe_creature", "catalog_probe_program")


def verify_stage(stage: Path, native: Path) -> dict:
    report = json.loads((stage / "summary.json").read_text(encoding="utf-8-sig"))
    if report.get("status") != "passed":
        raise ValueError("catalog staging did not pass")
    staged = read_catalogs(stage / "generated")
    baseline = read_catalogs(native / "generated")
    for filename in FILES:
        item = report["files"][filename]
        if digest(staged[filename]) != item["generated_sha256"]:
            raise ValueError(f"staged hash mismatch: {filename}")
        if digest(baseline[filename]) != item["baseline_sha256"]:
            raise ValueError(f"live baseline changed: {filename}")
    return report


def copy_native(native: Path, stage: Path, target: Path) -> None:
    target.mkdir()
    shutil.copy2(native / "CMakeLists.txt", target / "CMakeLists.txt")
    for name in ("api", "engine", "rules", "ai", "model", "checks", "cli"):
        shutil.copytree(native / name, target / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "generated").mkdir()
    for name in FILES:
        shutil.copy2(stage / "generated" / name, target / "generated" / name)


def widen_subtype_fixture(source: Path) -> None:
    """Append synthetic IDs only in the copied native fixture header."""
    header = source / "rules/card_rules.hpp"
    names = native_subtype_names(source)
    capacity = native_subtype_capacity(source)
    first = len(names) + 1  # none has ID 0
    if first >= 63 or capacity < 512:
        raise ValueError("wide subtype fixture expects the pre-expansion native vocabulary")
    text = header.read_text(encoding="utf-8")
    match = re.search(r"(enum class Subtype[^\n]*\{)(.*?)(\bcount\s*\};)", text, re.S)
    if not match:
        raise ValueError("cannot locate the native subtype sentinel")
    extra = "".join(f"catalog_wide_probe_{i},\n    " for i in range(first, capacity))
    header.write_text(text[:match.start(3)] + extra + text[match.start(3):], encoding="utf-8")
    if len(native_subtype_names(source)) != capacity - 1:
        raise ValueError("wide subtype fixture capacity mismatch")


def run(command: list[str], output: Path, steps: dict, label: str) -> None:
    log = output / (label + ".log")
    start = time.perf_counter()
    print(f"{label}: {' '.join(command)}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    steps[label] = {"exit_code": result.returncode, "seconds": time.perf_counter() - start,
                    "log": str(log)}
    if result.returncode:
        steps[label]["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise ValueError(f"{label} failed; see {log}")


def boundary_probe_ids(staged, width):
    """Only choose IDs that are known temporary creatures with the probe cost."""
    synthetic = {row["native_id"] for row in staged.get("appended", [])
                 if row["id"].startswith("catalog_capacity_probe_")}
    required = {width, width + 1}
    if not required <= synthetic:
        raise ValueError("boundary fixture needs the final two temporary capacity cards")
    return sorted(required | ({255, 256} & synthetic))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--native-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--generator", help="Optional CMake generator name")
    fixtures = parser.add_mutually_exclusive_group()
    fixtures.add_argument("--probe", action="store_true", help="Run the C02 synthetic behavior fixture")
    fixtures.add_argument("--subtype-probe", action="store_true", help="Run the C05 synthetic subtype fixture")
    fixtures.add_argument("--choice-probe", action="store_true", help="Run C06 variable/modal rules-only fixture")
    fixtures.add_argument("--entity-choice-probe", action="store_true", help="Run C07 semantic choice fixture")
    fixtures.add_argument("--wide-subtype-probe", action="store_true", help="Run C05 and synthetic high-ID subtype tests")
    fixtures.add_argument("--projected-subtype-probe", action="store_true", help="Run C09 extension membership fixture")
    fixtures.add_argument("--combined-probe", action="store_true", help="Run the combined C02/C07 synthetic overlay")
    parser.add_argument("--identity-boundary-probe", action="store_true",
                        help="Test actual entity inference at the first one-hot overflow boundary")
    parser.add_argument("--semantic-cases", type=Path, action="append", default=[],
                        help="Authored runtime scenario JSON (repeatable)")
    parser.add_argument("--require-case-coverage", action="store_true",
                        help="Require every authored overlay ID as a scenario action source")
    parser.add_argument("--require-subtype-parity", action="store_true",
                        help="Compile-time parity of every native definition and schema-4 subtype mask")
    args = parser.parse_args()
    stage, native = args.stage.resolve(), args.native_root.resolve()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not stage.is_dir() or stage == native or native in stage.parents:
        parser.error("stage must be a separate existing artifact directory")
    output = stage / "validation"
    if output.exists():
        parser.error("validation directory exists; rename it before retrying")
    output.mkdir()
    report = {"status": "failed", "stage": str(stage), "config": args.config,
              "native_build": "not_run", "ctest": "not_run",
              "runtime_semantics": "not_validated", "steps": {}}
    try:
        staged = verify_stage(stage, native)
        report["catalog_stage"] = staged
        source, build = output / "native", output / "build"
        copy_native(native, stage, source)
        if args.require_case_coverage and not args.semantic_cases:
            raise ValueError("--require-case-coverage requires --semantic-cases")
        if args.require_subtype_parity and not args.semantic_cases:
            raise ValueError("--require-subtype-parity requires --semantic-cases")
        if args.semantic_cases:
            from catalog_runtime_cases import generate_cases, subtype_contract
            from catalog_manifest import identity_rows, text_sha256
            identities = identity_rows(native, read_catalogs(stage / "generated"))
            paths = [path.resolve() for path in args.semantic_cases]
            hashes = [text_sha256(path) for path in paths]
            code, coverage = generate_cases(paths, identities, [row["id"] for row in staged["overlay"]],
                                            require_coverage=args.require_case_coverage)
            report["semantic_cases"] = dict(coverage, status="not_run",
                inputs=[{"path": str(path), "normalized_sha256": digest} for path, digest in zip(paths, hashes)])
            if args.require_subtype_parity:
                contract, count = subtype_contract(read_catalogs(stage / "generated")["entity_catalog.inc"], identities)
                code += contract
                report.update(subtype_parity="not_run", subtype_parity_rows=count)
            (source / "checks/catalog_runtime_cases.cpp").write_text(code, encoding="utf-8")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                stream.write("""
add_executable(cards_catalog_runtime_cases checks/catalog_runtime_cases.cpp)
target_include_directories(cards_catalog_runtime_cases PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_runtime_cases PRIVATE cards_priority)
if(MSVC)
    target_link_options(cards_catalog_runtime_cases PRIVATE /STACK:33554432)
endif()
add_test(NAME cards_catalog_runtime_cases COMMAND cards_catalog_runtime_cases)
""")
        combined_ids = PROBE_IDS + ("catalog_variable_probe", "catalog_modal_probe")
        if args.probe or args.combined_probe:
            if tuple(row["id"] for row in staged["overlay"]) != (combined_ids if args.combined_probe else PROBE_IDS):
                raise ValueError("--probe requires exactly the C02 synthetic overlay")
            shutil.copy2(Path(__file__).with_name("catalog_examples") / "probe_test.cpp",
                         source / "checks/catalog_probe_test.cpp")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                stream.write("""
add_executable(cards_catalog_probe_test checks/catalog_probe_test.cpp)
target_link_libraries(cards_catalog_probe_test PRIVATE cards_priority)
if(MSVC)
    target_link_options(cards_catalog_probe_test PRIVATE /STACK:33554432)
endif()
add_test(NAME cards_catalog_probe_test COMMAND cards_catalog_probe_test)
""")
        if args.subtype_probe or args.wide_subtype_probe:
            if tuple(row["id"] for row in staged["overlay"]) != ("catalog_subtype_probe",):
                raise ValueError("--subtype-probe requires exactly the C05 synthetic overlay")
            shutil.copy2(Path(__file__).with_name("catalog_examples") / "subtype_probe_test.cpp",
                         source / "checks/catalog_subtype_probe_test.cpp")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                stream.write("""
add_executable(cards_catalog_subtype_probe_test checks/catalog_subtype_probe_test.cpp)
target_include_directories(cards_catalog_subtype_probe_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_subtype_probe_test PRIVATE cards_priority)
add_test(NAME cards_catalog_subtype_probe_test COMMAND cards_catalog_subtype_probe_test)
""")
            if args.wide_subtype_probe:
                widen_subtype_fixture(source)
                shutil.copy2(Path(__file__).with_name("catalog_examples") / "wide_subtype_probe_test.cpp",
                             source / "checks/catalog_wide_subtype_probe_test.cpp")
                with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                    stream.write("""
add_executable(cards_catalog_wide_subtype_probe_test checks/catalog_wide_subtype_probe_test.cpp)
target_include_directories(cards_catalog_wide_subtype_probe_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_wide_subtype_probe_test PRIVATE cards_priority)
add_test(NAME cards_catalog_wide_subtype_probe_test COMMAND cards_catalog_wide_subtype_probe_test)
""")

        if args.projected_subtype_probe:
            if staged.get("projected_subtype_memberships") != {
                    "Catalog Subtype Probe": ["CATALOG_EXTENSION_17"]}:
                raise ValueError("projected subtype fixture requires the C09 synthetic extension")
            shutil.copy2(Path(__file__).with_name("catalog_examples") / "projected_subtype_probe_test.cpp",
                         source / "checks/catalog_projected_subtype_probe_test.cpp")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                stream.write("""
add_executable(cards_catalog_projected_subtype_probe_test checks/catalog_projected_subtype_probe_test.cpp)
target_include_directories(cards_catalog_projected_subtype_probe_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_projected_subtype_probe_test PRIVATE cards_priority)
add_test(NAME cards_catalog_projected_subtype_probe_test COMMAND cards_catalog_projected_subtype_probe_test)
""")

        if args.choice_probe or args.entity_choice_probe or args.combined_probe:
            if tuple(row["id"] for row in staged["overlay"]) != (combined_ids if args.combined_probe else ("catalog_variable_probe", "catalog_modal_probe")):
                raise ValueError("--choice-probe requires exactly the C06 synthetic overlay")
            if staged.get("overlay_neural_ready") is not False:
                raise ValueError("choice stage must not claim pooled encoder compatibility")
            if (args.entity_choice_probe or args.combined_probe) and staged.get("overlay_entity_ready") is not True:
                raise ValueError("C07 requires authored entity choice recipes")
            if args.choice_probe and staged.get("overlay_entity_ready") is True:
                raise ValueError("C06 requires rules-only recipes")
            from run_catalog_capacity_probe import width_contract, write_model
            write_model(source / "checks/choice-probe-model.bin", width_contract(native, stage / "generated"), 6)
            shutil.copy2(Path(__file__).with_name("catalog_examples") / "choice_probe_test.cpp",
                         source / "checks/catalog_choice_probe_test.cpp")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                extra = " entity" if args.entity_choice_probe or args.combined_probe else ""
                stream.write("""
add_executable(cards_catalog_choice_probe_test checks/catalog_choice_probe_test.cpp)
target_include_directories(cards_catalog_choice_probe_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_choice_probe_test PRIVATE cards_priority)
if(MSVC)
    target_link_options(cards_catalog_choice_probe_test PRIVATE /STACK:33554432)
endif()
add_test(NAME cards_catalog_choice_probe_test COMMAND cards_catalog_choice_probe_test
    "${CMAKE_CURRENT_SOURCE_DIR}/checks/choice-probe-model.bin"@EXTRA@)
""".replace("@EXTRA@", extra))
        if args.identity_boundary_probe:
            from run_catalog_capacity_probe import width_contract, write_model
            contract = width_contract(native, stage / "generated")
            if (staged.get("identity_supported") is not False
                    or staged.get("generated_count") != contract[4] + 1
                    or staged.get("overlay_entity_ready") is not True):
                raise ValueError("boundary fixture needs an entity-ready catalog just above identity width")
            # Exercise both native roster and neural capacity boundaries where
            # those IDs are temporary creatures with known costs/effects.
            probe_ids = boundary_probe_ids(staged, contract[4])
            report["identity_boundary_ids"] = probe_ids
            write_model(source / "checks/boundary-semantic.bin", contract, 6, nonzero=True)
            write_model(source / "checks/boundary-identity.bin", contract, 6 | 128, nonzero=True)
            shutil.copy2(Path(__file__).with_name("catalog_examples") / "identity_boundary_probe_test.cpp",
                         source / "checks/catalog_identity_boundary_test.cpp")
            with (source / "CMakeLists.txt").open("a", encoding="utf-8") as stream:
                stream.write("""
add_executable(cards_catalog_identity_boundary_test checks/catalog_identity_boundary_test.cpp)
target_include_directories(cards_catalog_identity_boundary_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cards_catalog_identity_boundary_test PRIVATE cards_priority)
if(MSVC)
    target_link_options(cards_catalog_identity_boundary_test PRIVATE /STACK:33554432)
endif()
add_test(NAME cards_catalog_identity_boundary_test COMMAND cards_catalog_identity_boundary_test
    "${CMAKE_CURRENT_SOURCE_DIR}/checks/boundary-semantic.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/checks/boundary-identity.bin" @WIDTH@ @IDS@)
""".replace("@WIDTH@", str(contract[4])).replace("@IDS@", " ".join(map(str, probe_ids))))
        configure = ["cmake", "-S", str(source), "-B", str(build),
                     "-DBUILD_TESTING=ON", f"-DCMAKE_BUILD_TYPE={args.config}"]
        if args.generator:
            configure += ["-G", args.generator]
        run(configure, output, report["steps"], "configure")
        run(["cmake", "--build", str(build), "--config", args.config,
             "--parallel", str(args.jobs)], output, report["steps"], "build")
        report["native_build"] = "passed"
        run(["ctest", "--test-dir", str(build), "-C", args.config, "--output-on-failure"],
            output, report["steps"], "ctest")
        report["ctest"] = "passed"
        if args.require_subtype_parity:
            report["subtype_parity"] = "passed"
        if args.probe:
            report["runtime_semantics"] = "synthetic_probe_passed"
        if args.subtype_probe or args.wide_subtype_probe:
            report["subtype_membership"] = "synthetic_probe_passed"
        if args.wide_subtype_probe:
            report["wide_subtype_membership"] = "passed"
            report["wide_subtype_max_tested_id"] = native_subtype_capacity(source) - 1
        if args.projected_subtype_probe:
            report["projected_subtype_membership"] = "passed"
        if args.choice_probe:
            report["runtime_semantics"] = "synthetic_choice_probe_passed"
            report["dynamic_neural_rejection"] = "passed"
        if args.entity_choice_probe:
            report["runtime_semantics"] = "synthetic_choice_probe_passed"
            report["entity_choice_features"] = "passed"
            report["full_legal_menu_inference"] = "passed"
        if args.combined_probe:
            report["runtime_semantics"] = "combined_synthetic_probes_passed"
            report["entity_choice_features"] = "passed"
            report["full_legal_menu_inference"] = "passed"
        if args.semantic_cases:
            if [text_sha256(path) for path in paths] != hashes:
                raise ValueError("semantic case inputs changed during validation")
            report["semantic_cases"]["status"] = "passed"
            if not args.combined_probe:
                report["runtime_semantics"] = "authored_cases_passed"
        if args.identity_boundary_probe:
            report["identity_boundary_inference"] = "passed"
        # Ensure nothing overwrote the staged or live generated files.
        verify_stage(stage, native)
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
