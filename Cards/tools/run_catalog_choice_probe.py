"""Stage schema-2 choices and verify default neural-readiness rejection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    tools = Path(__file__).resolve().parent
    if output.exists():
        parser.error("output already exists")
    output.mkdir(parents=True)
    report = {"status": "failed", "steps": {}}
    try:
        definitions = tools / "catalog_examples/choice_probe.json"

        def run(label, command, expected=0):
            path = output / (label + ".log")
            print(f"{label}: {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            report["steps"][label] = {"exit_code": result.returncode, "log": str(path)}
            if result.returncode != expected:
                raise ValueError(f"{label} failed; see {path}")

        build = [sys.executable, str(tools / "build_catalogs.py"), "--reference", str(reference)]
        run("baseline", [*build, "--output", str(output / "baseline"), "--check"])
        report["baseline"] = json.loads((output / "baseline/summary.json").read_text(encoding="utf-8"))
        run("strict", [*build, "--definitions", str(definitions), "--output", str(output / "strict")], expected=1)
        strict = json.loads((output / "strict/summary.json").read_text(encoding="utf-8"))
        if "dynamic action recipes are not neural-ready" not in strict.get("error", ""):
            raise ValueError("strict rejection failed for an unexpected reason")
        if (output / "strict/generated").exists():
            raise ValueError("strict rejection staged a catalog")
        report["strict_neural_gate"] = "passed"
        stage = output / "stage"
        run("stage", [*build, "--definitions", str(definitions), "--output", str(stage), "--allow-rules-only"])
        report["catalog_stage"] = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
        run("native", [sys.executable, str(tools / "validate_catalog_stage.py"), "--stage", str(stage),
                       "--jobs", str(args.jobs), "--choice-probe"])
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
