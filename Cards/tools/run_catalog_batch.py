"""Screen, stage and validate one locked authored catalog without installing it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from catalog_manifest import json_file


def policy_flags(screen, policy, allow_projection):
    if screen.get("status") != "passed" or not screen.get("all_rule_candidates"):
        raise ValueError("capability screening blocked the batch")
    choices = screen["counts"]["choice_policies"]
    dynamic = choices.get("entity_choice_candidate", 0) + choices.get("rules_only_candidate", 0)
    if policy == "fixed" and dynamic:
        raise ValueError("dynamic definitions require explicit entity or rules-only policy")
    if policy == "entity" and choices.get("rules_only_candidate", 0):
        raise ValueError("batch contains choices outside entity-model support")
    projection = bool(screen.get("global_stage_flags") or screen["counts"].get("lossy_subtype_candidates"))
    if projection and not allow_projection:
        raise ValueError("batch requires explicit --allow-subtype-projection")
    flags = []
    if policy == "entity" and dynamic:
        flags.append("--allow-entity-choices")
    elif policy == "rules-only" and dynamic:
        flags.append("--allow-rules-only")
    if projection:
        flags.append("--allow-subtype-projection")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--probe", action="store_true", help="Run the combined synthetic C02/C07 and authored cases")
    parser.add_argument("--policy", choices=("fixed", "entity", "rules-only"), default="fixed")
    parser.add_argument("--allow-subtype-projection", action="store_true")
    parser.add_argument("--semantic-cases", type=Path, action="append", default=[])
    parser.add_argument("--require-case-coverage", action="store_true")
    parser.add_argument("--require-subtype-parity", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists() or output == native or native in output.parents or output == reference or reference in output.parents:
        parser.error("output must be fresh and outside the native/reference trees")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.probe and (args.semantic_cases or args.allow_subtype_projection or args.policy != "fixed"):
        parser.error("--probe selects its own entity policy and synthetic case inputs")
    if args.require_case_coverage and not args.semantic_cases and not args.probe:
        parser.error("--require-case-coverage needs --semantic-cases")
    output.mkdir(parents=True)
    policy = "entity" if args.probe else args.policy
    cases = [tools / "catalog_examples/batch_runtime_cases.json"] if args.probe else args.semantic_cases
    report = {"status": "failed", "steps": {}, "policy": policy, "installed": False,
              "native_build": "not_run", "ctest": "not_run", "runtime_semantics": "not_validated"}
    try:
        def run(label, command, summary):
            log = output / (label + ".log")
            print(f"{label}: {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run([sys.executable, *map(str, command)], stdout=stream, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(log)}
            if summary.is_file():
                report[label] = json_file(summary)
            if result.returncode:
                raise ValueError(f"{label} failed; see {log}")
            return report[label]
        if args.probe:
            location = output / "manifest"
            run("manifest", [tools / "catalog_manifest.py",
                            "--definitions", tools / "catalog_examples/probe.json",
                            "--definitions", tools / "catalog_examples/choice_probe.json",
                            "--output", location], location / "summary.json")
            manifest = location / "manifest.json"
        else:
            manifest = args.manifest.resolve()
        screen = output / "screen"
        common = ["--reference", reference, "--manifest", manifest]
        screened = run("screen", [tools / "catalog_capabilities.py", *common, "--output", screen,
                                   "--fail-on-blocked"], screen / "summary.json")
        flags = policy_flags(screened, policy, args.allow_subtype_projection)
        report["stage_flags"] = flags
        stage = output / "stage"
        staged = run("stage", [tools / "build_catalogs.py", *common, "--output", stage, *flags],
                     stage / "summary.json")
        if staged.get("manifest_identity_order") != "passed":
            raise ValueError("stage did not verify manifest identity")
        if staged.get("manifest") != screened.get("manifest"):
            raise ValueError("manifest changed between screening and staging")
        if policy == "fixed" and "--allow-subtype-projection" not in flags and staged.get("overlay_neural_ready") is not True:
            raise ValueError("fixed-policy stage not neural-ready")
        if policy == "entity" and "--allow-subtype-projection" not in flags and staged.get("overlay_entity_ready") is not True:
            raise ValueError("entity-policy stage not entity-ready")
        command = [tools / "validate_catalog_stage.py", "--stage", stage, "--jobs", args.jobs]
        for path in cases:
            command += ["--semantic-cases", path.resolve()]
        if args.require_case_coverage or args.probe:
            command.append("--require-case-coverage")
        if args.require_subtype_parity:
            command.append("--require-subtype-parity")
        if args.probe:
            command.append("--combined-probe")
        validated = run("native_validation", command, stage / "validation/summary.json")
        report.update(native_build=validated["native_build"], ctest=validated["ctest"],
                      runtime_semantics=validated["runtime_semantics"],
                      semantic_cases=validated.get("semantic_cases"),
                      overlay_neural_ready=staged["overlay_neural_ready"],
                      overlay_entity_ready=staged["overlay_entity_ready"],
                      generated_count=staged["generated_count"], appended=staged["appended"],
                      status="passed")
    except (OSError, ValueError, KeyError) as error:
        report["error"] = str(error)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        print(output / "summary.json")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
