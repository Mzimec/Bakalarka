"""Evaluate archived training checkpoints with paired seeds at several budgets."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from validation_cost import native


EVALUATOR = Path(__file__).resolve().parents[2] / "tools" / "evaluate_native_prior.py"
MILESTONES = (1000, 5000, 10000, 25000, 50000, 100000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_model(record):
    path = Path(record["model"])
    if native.digest(path) != record["sha256"]:
        raise ValueError(f"Archived model changed: {path}")
    return path


def checkpoints(manifests, initial_training_games=None):
    if initial_training_games is None:
        initial_training_games = manifests[0].get("initial_experience", {}).get("training_games")
    games = 0
    collection_cpu_hours = 0.0
    experiment_cpu_hours = 0.0
    previous = manifests[0]["options"]["initial"]
    seen_datasets = set()
    seen_generations = set()
    run_datasets = {}
    run_games = {}
    for state in manifests:
        run = native.dataset_identity(state["options"])
        if run not in run_datasets and state["options"]["initial"]["sha256"] != previous["sha256"]:
            raise ValueError("Runs must form a teacher chain in chronological order")
        within_run = run_datasets.setdefault(run, set())
        for generation in state["generations"]:
            dataset = Path(generation["dataset"])
            manifest = read(dataset / "dataset.json")
            identity = native.dataset_identity(manifest)
            generation_key = (run, generation["number"], identity, generation["candidate"]["sha256"])
            if generation_key in seen_generations:
                continue
            seen_generations.add(generation_key)
            training_games = manifest["games"] * len(manifest.get("train_matchups", native.PAIRINGS))
            new_games = 0 if identity in seen_datasets else training_games
            games += new_games
            if identity not in within_run:
                run_games[run] = run_games.get(run, 0) + training_games
                within_run.add(identity)
            collection = read(dataset / "collection.json")
            training = [row for name, row in collection["matchups"].items() if name.startswith("train-")]
            validation = [row for name, row in collection["matchups"].items() if name.startswith("validation-")]
            fit_path = Path(generation["candidate"]["weights"]).with_suffix(".metrics.json")
            metrics = read(fit_path)
            cpu = sum(row["cpu_seconds"] for row in training) / 3600 if training else None
            validation_cpu = sum(row["cpu_seconds"] for row in validation) / 3600 if validation else None
            fit_cpu = metrics.get("cpu_seconds")
            if identity in seen_datasets:
                counted_cpu, counted_validation_cpu = 0., 0.
            else:
                counted_cpu, counted_validation_cpu = cpu, validation_cpu
                seen_datasets.add(identity)
            if collection_cpu_hours is not None:
                collection_cpu_hours = collection_cpu_hours + counted_cpu if counted_cpu is not None else None
            if experiment_cpu_hours is not None:
                experiment_cpu_hours = (experiment_cpu_hours + counted_cpu + counted_validation_cpu + fit_cpu / 3600
                                        if all(value is not None for value in (counted_cpu, counted_validation_cpu, fit_cpu)) else None)
            initial_known = initial_training_games is not None
            yield dict(games=games, candidate=generation["candidate"], previous=previous,
                       dataset_identity=identity, dataset_training_games=training_games, new_training_games=new_games,
                       replay_training_games=metrics.get("replay_training_games", metrics["train_games"] - training_games),
                       available_training_examples=metrics.get("available_training_examples", metrics["train_examples"]),
                       selected_training_examples=metrics.get("selected_training_examples", metrics.get("fit_examples", metrics["train_examples"])),
                       run_generated_training_games=run_games[run], cumulative_unique_training_games=games,
                       initial_training_games=initial_training_games,
                       known_chain_training_games=games + (initial_training_games if initial_known else 0),
                       total_chain_training_games=games + initial_training_games if initial_known else None,
                       train_cpu_hours=cpu, cumulative_train_cpu_hours=collection_cpu_hours,
                       validation_cpu_hours=validation_cpu, cumulative_experiment_cpu_hours=experiment_cpu_hours,
                       fit_cpu_seconds=fit_cpu, fit_wall_seconds=metrics.get("wall_seconds"),
                       dataset_library_sha256=manifest["native"],
                       selected_epoch=next(row for row in metrics["epochs"] if row["epoch"] == metrics["best_epoch"]),
                       dataset=str(dataset), fit_metrics=str(fit_path), promotion_arena=generation["arena"])
            previous = generation["candidate"]


def budget_options(budget):
    if budget == "policy":
        return ["--policy-only"]
    common = ["--neural-value", "--final-neural-value", "--bounded-candidate",
              "--candidate-settings", "0", "0", "1", "--baseline-candidate-settings", "0", "0", "1"]
    if budget.endswith("ms"):
        return [*common, "--iterations", "4096", "--clock-ms", budget[:-2]]
    return [*common, "--iterations", budget]


def valid_budget(budget):
    return budget == "policy" or re.fullmatch(r"[1-9][0-9]*(?:ms)?", budget) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True, help="run directories in chronological order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--budgets", nargs="+", default=("policy", "24", "128", "256", "50ms"))
    parser.add_argument("--lightweight-budgets", nargs="+", default=(), help="evaluate these budgets at every archived generation")
    parser.add_argument("--milestones", type=native.count_arg, nargs="+", default=MILESTONES)
    parser.add_argument("--initial-training-games", type=int, help="known game count of the first imported checkpoint")
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=10)
    parser.add_argument("--jobs", type=native.count_arg, default=2)
    parser.add_argument("--worlds", type=native.count_arg, default=4)
    parser.add_argument("--depth", type=native.count_arg, default=12)
    parser.add_argument("--turn-limit", type=native.count_arg, default=50)
    parser.add_argument("--decision-limit", type=native.count_arg, default=1200)
    parser.add_argument("--seed", type=int, default=3400300000)
    parser.add_argument("--deck", choices=native.COLORS, help="evaluate only matchups involving this deck")
    parser.add_argument("--open-lists", action=argparse.BooleanOptionalAction, default=None,
                        help="override the latest run's deck visibility for every arena")
    parser.add_argument("--summary-only", action="store_true", help="summarize training and archived arenas without new matches")
    args = parser.parse_args()
    if args.initial_training_games is not None and args.initial_training_games < 0:
        parser.error("--initial-training-games must be nonnegative")
    if not all(map(valid_budget, (*args.budgets, *args.lightweight_budgets))):
        parser.error("budgets must be policy, a trajectory count, or a deadline such as 50ms")
    manifests = [read(run / "state.json") for run in args.run]
    open_lists = manifests[-1]["options"].get("open_lists", False) if args.open_lists is None else args.open_lists
    reference = manifests[0]["options"].get("arena_reference", manifests[0]["options"]["initial"])
    library = args.library.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {name: getattr(args, name) for name in ("pairs_per_matchup", "worlds", "depth", "seed", "deck",
                                                        "turn_limit", "decision_limit")}
    settings.update(library_sha256=native.digest(library), reference_sha256=reference["sha256"], open_lists=open_lists)
    manifest_path = args.output / "arena-settings.json"
    if manifest_path.exists() and read(manifest_path) != settings:
        raise ValueError("Choose a fresh output directory for different arena settings")
    manifest_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    common = ["--library", str(library)]
    if open_lists:
        common.append("--open-lists")
    for name in ("pairs_per_matchup", "jobs", "worlds", "depth", "seed", "turn_limit", "decision_limit"):
        common.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    if args.deck:
        common.extend(("--holdout-deck", args.deck))
    rows = []
    thresholds = set(args.milestones)
    for row in checkpoints(manifests, args.initial_training_games):
        reached = {milestone for milestone in thresholds if milestone <= row["games"]}
        thresholds -= reached
        row["milestones"] = sorted(reached)
        row["arenas"] = {}
        candidate = verified_model(row["candidate"])
        if args.deck:
            row["deck_in_current_training_split"] = any(
                args.deck in matchup.split("/") for matchup in read(Path(row["dataset"]) / "dataset.json")["train_matchups"])
        budgets = dict.fromkeys((*args.lightweight_budgets, *(args.budgets if reached else ())))
        if budgets and not args.summary_only:
            for role, record in (("fixed", reference), ("previous", row["previous"])):
                opponent = verified_model(record)
                for budget in budgets:
                    destination = args.output / f"games-{row['games']}-{row['candidate']['sha256'][:12]}" / record["sha256"] / budget
                    result_path = destination / "summary.json"
                    if not result_path.exists():
                        attempt = destination
                        index = 1
                        while (attempt / "games.jsonl").exists():
                            index += 1
                            attempt = destination / f"attempt-{index}"
                        subprocess.run([sys.executable, "-B", str(EVALUATOR), *common, *budget_options(budget),
                                        "--model", str(candidate), "--baseline-model", str(opponent),
                                        "--output", str(attempt)], check=True)
                        if attempt != destination:
                            result_path.write_bytes((attempt / "summary.json").read_bytes())
                    score = read(result_path)
                    row["arenas"][f"{role}/{budget}"] = {
                        field: score[field] for field in ("paired_score", "paired_bootstrap_95", "completed_pairs",
                                                         "scheduled_pairs", "work", "cpu_seconds")}
                    if role == "fixed" and score["paired_score"] is not None:
                        for label, hours in (("collection", row["cumulative_train_cpu_hours"]),
                                             ("experiment", row["cumulative_experiment_cpu_hours"])):
                            if hours:
                                row["arenas"][f"{role}/{budget}"][f"score_points_above_50_per_{label}_cpu_hour"] = (
                                    100 * (score["paired_score"] - 0.5) / hours)
        rows.append(row)
    (args.output / "learning-curve.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} archived checkpoints. Remaining milestones: {sorted(thresholds)}", flush=True)


if __name__ == "__main__":
    main()
