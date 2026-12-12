"""Fit the archived paired Schema 4 and 5 datasets across initialization seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean, median
import random

from learning_curve import budget_options, valid_budget
from run_schema_comparison import TOOLS, read, run, verify_dataset_pair
from validation_cost import native


def fit_seed(seed, source, root, library):
    models = {}
    for schema in native.TACTICAL_SCHEMAS:
        work = root / f"seed-{seed}" / f"schema-{schema}"
        work.mkdir(parents=True)
        run(TOOLS / "train_native.py", work / "fit.log", "train", "--library", library,
            "--data", source / f"schema-{schema}" / "data", "--checkpoint", work / "checkpoint.npz",
            "--model", work / "agent.pv", "--archive-epochs", work / "epochs", "--hidden", 32, "--seed", seed,
            "--epochs", 2, "--batch-size", 48, "--transition-weight", 0.25)
        models[schema] = work
    print(f"Finished both fits for seed {seed}", flush=True)
    return models


def aggregate(rows):
    scores = [row["paired_score"] for row in rows if row["paired_score"] is not None]
    wins = sum(row["winners"].get("neural", 0) for row in rows)
    losses = sum(row["winners"].get("baseline", 0) for row in rows)
    games = sum(sum(row["winners"].values()) for row in rows)
    capped = sum(row["winners"].get(outcome, 0) for row in rows for outcome in ("turn_limit", "decision_limit"))
    totals = dict(scored_initializations=len(scores), wins=wins, losses=losses, caps=capped,
                  score_with_caps_as_draws=(wins + .5 * (games - wins - losses)) / games)
    if not scores:
        return totals
    rng = random.Random(72)
    bootstrap = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(6000))
    return dict(totals, mean_paired_score=mean(scores), median_paired_score=median(scores),
                min_paired_score=min(scores), max_paired_score=max(scores),
                initialization_bootstrap_95=[bootstrap[150], bootstrap[5849]] if len(scores) >= 2 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=native.count_arg, nargs="+", default=(71, 72, 73, 74, 75))
    parser.add_argument("--budgets", nargs="+", default=("24", "50ms"))
    parser.add_argument("--fit-jobs", type=native.count_arg, default=3)
    parser.add_argument("--arena-jobs", type=native.count_arg, default=4)
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=5)
    parser.add_argument("--arena-seed", type=native.count_arg, default=302030000)
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.budgets)) != len(args.budgets)
            or not all(map(valid_budget, args.budgets))):
        parser.error("Use distinct initialization seeds and valid arena budgets")
    root = args.output.resolve()
    root.mkdir(parents=True)
    source, library = args.source.resolve(strict=True), args.library.resolve(strict=True)
    requirements = verify_dataset_pair(source / "schema-4/data", source / "schema-5/data")
    manifests = {schema: read(source / f"schema-{schema}/data/dataset.json") for schema in native.TACTICAL_SCHEMAS}
    if len({row.get("teacher_sha256") for row in manifests.values()}) != 1:
        raise ValueError("Both representations must use one frozen teacher")
    report = dict(dataset=str(source), dataset_ids={key: native.dataset_identity(value) for key, value in manifests.items()},
                  library_sha256=native.digest(library), requirement_rows=requirements, initialization_seeds=args.seeds,
                  arenas={}, aggregates={})
    summary = root / "summary.json"
    with ThreadPoolExecutor(max_workers=args.fit_jobs) as pool:
        futures = {seed: pool.submit(fit_seed, seed, source, root, library) for seed in args.seeds}
    model_dirs = {seed: future.result() for seed, future in futures.items()}
    report["fits"] = {seed: {schema: str(work / "checkpoint.metrics.json") for schema, work in models.items()}
                      for seed, models in model_dirs.items()}
    # Finish fitting before timed arenas so their paired seats share a stable workload.
    for seed, models in model_dirs.items():
        work = root / f"seed-{seed}"
        report["arenas"][seed] = {}
        holdout = manifests[4].get("generalization_deck") or manifests[4].get("holdout_deck")
        for budget in args.budgets:
            print(f"Evaluating seed {seed} at {budget}", flush=True)
            run(TOOLS / "evaluate_native_prior.py", work / f"{budget}.log", "--library", library,
                "--model", models[5] / "agent.pv", "--baseline-model", models[4] / "agent.pv",
                "--output", work / budget, *(("--open-lists",) if manifests[4].get("open_lists") else ()),
                "--worlds", 4, "--depth", 12,
                "--turn-limit", 50, "--decision-limit", 1200, "--jobs", args.arena_jobs,
                "--seed", args.arena_seed, "--pairs-per-matchup", args.pairs_per_matchup,
                *(("--holdout-deck", holdout) if holdout else ()), *budget_options(budget))
            report["arenas"][seed][budget] = read(work / budget / "summary.json")
            report["aggregates"][budget] = aggregate([row[budget] for row in report["arenas"].values() if budget in row])
            summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
