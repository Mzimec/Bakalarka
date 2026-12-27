"""Stage the cumulative C13–C18 authored mechanism lab without installing it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import dataclass
import subprocess
import sys

from build_catalogs import read_catalogs, feature_width_contract
from catalog_manifest import identity_rows, extend_manifest, verify_manifest, json_file
from run_catalog_capacity_probe import width_contract, previous_coverage, lookup_library, check_models

PRIOR_BATCHES = ("core_lab_01", "core_lab_02", "core_lab_03")
NEW_BATCH = "event_lab_01"
BASE_COUNT = 113
PRIOR_COUNT = 237
EXPECTED_COUNT = 247
EXPECTED_CASES = 165


@dataclass(frozen=True)
class BatchPlan:
    label: str
    prior_batches: tuple[str, ...]
    new_batch: str
    prior_count: int
    expected_count: int
    expected_cases: int
    previous_manifest: str
    require_subtype_parity: bool = False
    require_model_compatibility: bool = False


C18_PLAN = BatchPlan("C18", PRIOR_BATCHES, NEW_BATCH, PRIOR_COUNT, EXPECTED_COUNT,
                     EXPECTED_CASES, "artifacts/catalog-15/manifest/manifest.json")


def stage_manifest(root, live, previous=None, *, plan=C18_PLAN):
    batches = root / "tools/catalog_batches"
    prior_paths = [batches / (name + ".json") for name in plan.prior_batches]
    if previous is None:
        previous = extend_manifest(root, live, prior_paths)
    paths, before = verify_manifest(previous, root, live)
    if (previous["base_count"] != BASE_COUNT or len(before) != plan.prior_count
            or paths != [p.resolve() for p in prior_paths]):
        raise ValueError(f"{plan.label}: expected the reviewed prior batch manifest, not temporary capacity padding")
    manifest = extend_manifest(root, live, [batches / (plan.new_batch + ".json")], previous)
    _, expected = verify_manifest(manifest, root, live)
    if len(expected) != plan.expected_count or expected[:len(before)] != before:
        raise ValueError(f"unexpected {plan.label} identity sequence")
    return previous, before, manifest, expected


def main(plan=C18_PLAN):
    parser = argparse.ArgumentParser(description=f"Stage the cumulative {plan.label} authored lab without installing it.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Reviewed prior manifest; default uses the previous artifact or reconstructs the fixed input order")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists() or output == native or native in output.parents or output == reference or reference in output.parents:
        parser.error("output must be fresh and outside the native/reference trees")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}, "installed": False, "expected_count": plan.expected_count,
              "native_build": "not_run", "ctest": "not_run", "runtime_semantics": "not_validated"}
    try:
        def run(label, command, summary):
            log = output / (label + ".log")
            print(f"{label}: {log}", flush=True)
            with log.open("w", encoding="utf-8") as file:
                result = subprocess.run([sys.executable, *map(str, command)], stdout=file, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(log)}
            if summary.is_file():
                report[label] = json_file(summary)
            if result.returncode or report.get(label, {}).get("status") != "passed":
                report["steps"][label]["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                raise ValueError(f"{label} failed; see {log}")
            return report[label]

        baseline = output / "baseline"
        run("baseline", [tools / "build_catalogs.py", "--reference", reference, "--check", "--output", baseline],
            baseline / "summary.json")
        current = read_catalogs(native / "generated")
        live = identity_rows(native, current)
        if len(live) != BASE_COUNT:
            raise ValueError(f"{plan.label} expects the original 113-card live catalog; do not install staged tables")
        previous_path = args.previous
        if previous_path is None:
            candidate = tools.parent / plan.previous_manifest
            if candidate.is_file():
                previous_path = candidate
        report["previous_manifest_source"] = str(previous_path.resolve()) if previous_path else "reconstructed_" + "_".join(plan.prior_batches)
        previous, before, manifest, expected = stage_manifest(tools.parent, live,
                                                              json_file(previous_path) if previous_path else None, plan=plan)
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        command = [tools / "run_catalog_batch.py", "--reference", reference, "--output", output / "batch",
                   "--manifest", manifest_path, "--policy", "entity", "--require-case-coverage", "--jobs", args.jobs]
        if plan.require_subtype_parity:
            command.append("--require-subtype-parity")
        for name in (*plan.prior_batches, plan.new_batch):
            command.extend(("--semantic-cases", tools / "catalog_batches" / (name + "_cases.json")))
        batch = run("batch", command, output / "batch/summary.json")
        for key in ("native_build", "ctest", "runtime_semantics", "generated_count", "overlay_entity_ready",
                    "semantic_cases"):
            report[key] = batch[key]
        generated = output / "batch/stage/generated"
        staged = read_catalogs(generated)
        if identity_rows(native, staged) != expected or batch["generated_count"] != plan.expected_count:
            raise ValueError("staged IDs differ from the locked cumulative manifest")
        report["previous_identity_order"] = "passed"
        if (width_contract(native, generated) != width_contract(native, native / "generated")
                or feature_width_contract(staged["entity_catalog.inc"]) != feature_width_contract(current["entity_catalog.inc"])):
            raise ValueError("entity feature dimensions changed")
        report["model_dimensions_unchanged"] = True
        if plan.require_model_compatibility:
            contract = width_contract(native, generated)
            library = lookup_library(output / "batch/stage/validation/build")
            report["model_compatibility"] = check_models(library, output, contract, len(expected), expected[-1]["name"])
            if not report["model_compatibility"]["passed"]:
                raise ValueError("semantic/identity model compatibility failed")
        coverage = previous_coverage(before, previous, batch)
        report["previous_case_coverage"] = coverage
        report["runtime_case_count"] = len(batch["semantic_cases"]["cases"])
        if report["runtime_case_count"] != plan.expected_cases:
            raise ValueError("unexpected cumulative runtime case count")
        covered = set(batch["semantic_cases"]["exercised_overlay_ids"])
        required = {row["id"] for row in expected[BASE_COUNT:]}
        report["case_coverage"] = {"required": len(required), "covered": len(required & covered),
                                   "missing": sorted(required - covered)}
        if coverage["missing"] or report["case_coverage"]["missing"] or not batch["overlay_entity_ready"]:
            raise ValueError("incomplete cumulative action-source coverage or entity readiness")
        if plan.require_subtype_parity:
            validation = batch["native_validation"]
            report["subtype_parity"] = validation.get("subtype_parity")
            report["subtype_parity_rows"] = validation.get("subtype_parity_rows")
            if report["subtype_parity"] != "passed" or report["subtype_parity_rows"] != plan.expected_count:
                raise ValueError("incomplete native subtype parity")
        report["status"] = "passed"
    except (OSError, ValueError, KeyError) as error:
        report["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(output / "summary.json")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
