"""Measure archived generations against one fixed bounded heuristic PUCT agent."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from learning_curve import EVALUATOR, budget_options, native, read, valid_budget, verified_model


def archived_models(runs):
    states = [read(run / "state.json") for run in runs]
    options = states[0]["options"]
    initial = options["initial"]
    models = [initial]
    for state in states:
        if state["options"]["initial"]["sha256"] != models[-1]["sha256"]:
            raise ValueError("Archives must follow the training lineage in chronological order")
        models.extend(row["candidate"] for row in state["generations"])
    library = Path(options["library"]).resolve(strict=True)
    digest = native.digest(library)
    if any(state["options"]["library_sha256"] != digest for state in states):
        raise ValueError("Archives must use the same pinned native library")
    return models, library, digest


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate(args):
    models, library, digest = archived_models(args.run)
    generations = range(len(models)) if args.generations is None else args.generations
    if any(number >= len(models) for number in generations):
        raise ValueError(f"The supplied archives end at G{len(models) - 1}")
    selected = {f"G{number}": verified_model(models[number]) for number in generations}
    frozen = dict(reference="heuristic-bounded-puct", library_sha256=digest, seed=args.seed,
                  pairs_per_matchup=args.pairs_per_matchup, worlds=4, depth=12, turn_limit=50, decision_limit=8000,
                  open_lists=False, search_menu=[0, 0, 1], fixed_iteration_workers=args.jobs, timed_workers=1,
                  checkpoints={f"G{i}": record["sha256"] for i, record in enumerate(models)})
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "settings.json"
    if manifest.exists() and read(manifest) != frozen:
        raise ValueError("Use a separate output directory for different checkpoints or match settings")
    publish(manifest, frozen)
    summary = args.output / "summary.json"
    scores = read(summary) if summary.exists() else {}
    common = ["--library", str(library), "--heuristic-bounded-baseline", "--worlds", "4", "--depth", "12",
              "--turn-limit", "50", "--decision-limit", "8000", "--seed", str(args.seed),
              "--pairs-per-matchup", str(args.pairs_per_matchup)]
    for label, model in selected.items():
        for mode in args.modes:
            budgets = ["policy"] if mode == "policy" else args.budgets
            for budget in budgets:
                flags = budget_options(budget)
                if mode in ("prior", "value"):
                    flags += ["--head-ablation", mode]
                workers = 1 if budget.endswith("ms") else args.jobs
                key = f"{label}/{mode}/{budget}"
                directory = args.output / key
                output = directory / "summary.json"
                if not output.exists():
                    directory.mkdir(parents=True, exist_ok=True)
                    attempt = directory
                    for index in range(1, 10000):
                        if not (attempt / "games.jsonl").exists():
                            break
                        attempt = directory / f"attempt-{index}"
                    print(f"Starting {key} with {workers} worker(s)", flush=True)
                    with (directory / "console.log").open("a", encoding="utf-8") as log:
                        subprocess.run([sys.executable, "-B", str(EVALUATOR), *common, *flags, "--model", str(model),
                                        "--jobs", str(workers), "--output", str(attempt)], stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                    if attempt != directory:
                        publish(output, read(attempt / "summary.json"))
                row = read(output)
                if (row["model_sha256"] != frozen["checkpoints"][label] or row["library_sha256"] != digest
                        or not row["heuristic_bounded_baseline"] or row["seed"] != args.seed
                        or row["scheduled_pairs"] != args.pairs_per_matchup * len(native.PAIRINGS)):
                    raise ValueError(f"Arena result does not match the fixed reference and workload: {output}")
                scores[key] = row
                publish(summary, scores)
                print(f"{key} score {row['paired_score']}, completed {row['completed_pairs']}/{row['scheduled_pairs']} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True, help="archived runs in training order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=int, nargs="+", help="archive indices starting with G0")
    parser.add_argument("--budgets", nargs="+", default=("32", "64", "128", "256", "512", "10ms", "25ms"))
    parser.add_argument("--modes", choices=("full", "prior", "value", "policy"), nargs="+", default=("full",))
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=10)
    parser.add_argument("--jobs", type=native.count_arg, default=8)
    parser.add_argument("--seed", type=int, default=3476121400)
    args = parser.parse_args()
    if any(not valid_budget(budget) or budget == "policy" for budget in args.budgets):
        parser.error("Budget must be a positive trajectory count or millisecond cap, such as 25ms")
    if args.generations and not all(number >= 0 for number in args.generations):
        parser.error("Generation numbers must be nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
