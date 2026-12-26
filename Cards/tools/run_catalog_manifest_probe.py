"""Validate manifest creation, extension and reproducible staged identities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from catalog_manifest import json_file, load_manifest, identity_rows
from build_catalogs import read_catalogs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    native = tools.parent / "native"
    if output.exists() or output == native or native in output.parents or output == reference or reference in output.parents:
        parser.error("output must be fresh and outside the native/reference trees")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}}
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

        first, second = output / "manifest-a", output / "manifest-b"
        run("manifest_a", [tools / "catalog_manifest.py", "--definitions", tools / "catalog_examples/probe.json",
                           "--output", first], first / "summary.json")
        run("manifest_b", [tools / "catalog_manifest.py", "--previous", first / "manifest.json",
                           "--definitions", tools / "catalog_examples/choice_probe.json",
                           "--output", second], second / "summary.json")
        original = json_file(first / "manifest.json")
        extended = json_file(second / "manifest.json")
        if original["batches"] != extended["batches"][:len(original["batches"])]:
            raise ValueError("manifest extension changed earlier batch")
        report["append_only_manifest"] = "passed"

        baseline = read_catalogs(native / "generated")
        _, expected_a = load_manifest(first / "manifest.json", native, baseline)
        _, expected_b = load_manifest(second / "manifest.json", native, baseline)
        if expected_a != expected_b[:len(expected_a)]:
            raise ValueError("manifest extension renumbered earlier IDs")

        scan = output / "screen"
        screened = run("screen", [tools / "catalog_capabilities.py", "--reference", reference,
                          "--manifest", second / "manifest.json", "--output", scan, "--fail-on-blocked"],
                       scan / "summary.json")
        if screened["counts"]["rule_candidates"] != 4 or screened.get("manifest_verified") is not True:
            raise ValueError("manifest screening did not validate all four candidates")

        stage_a, stage_b = output / "stage-a", output / "stage-b"
        common = [tools / "build_catalogs.py", "--reference", reference]
        run("stage_a", common + ["--manifest", first / "manifest.json", "--output", stage_a],
            stage_a / "summary.json")
        run("stage_b", common + ["--manifest", second / "manifest.json", "--output", stage_b,
                                 "--allow-entity-choices"], stage_b / "summary.json")
        actual_a = identity_rows(native, read_catalogs(stage_a / "generated"))
        actual_b = identity_rows(native, read_catalogs(stage_b / "generated"))
        if actual_a != expected_a or actual_b != expected_b or actual_a != actual_b[:len(actual_a)]:
            raise ValueError("generated catalog identities differ from manifest")
        report["stable_native_ids"] = "passed"
        report["appended"] = actual_b[len(identity_rows(native, baseline)):]
        run("native_validation", [tools / "validate_catalog_stage.py", "--stage", stage_b,
                                  "--jobs", args.jobs], stage_b / "validation/summary.json")
        report["status"] = "passed"
    except (OSError, ValueError, KeyError) as error:
        report["error"] = str(error)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        print(output / "summary.json")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
