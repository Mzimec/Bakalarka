"""Fit Schema 4 and 5 from fresh weights on identical teacher games."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from learning_curve import budget_options, valid_budget
from validation_cost import native


TOOLS = Path(__file__).resolve().parents[2] / "tools"


def run(script, log, *args):
    with log.open("x", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-B", str(script), *map(str, args)], stdout=output,
                       stderr=subprocess.STDOUT, check=True)


def verify_dataset_pair(original, factorized):
    paths = sorted(path.name for path in original.glob("*.npz"))
    if not paths or paths != sorted(path.name for path in factorized.glob("*.npz")):
        raise ValueError("The paired collections produced different shards")
    requirement_rows = [0, 0]
    for path in paths:
        with native.np.load(original / path, allow_pickle=False) as left, native.np.load(factorized / path, allow_pickle=False) as right:
            if left.files != right.files:
                raise ValueError(f"Different shard columns in {path}")
            for name in left.files:
                if name in ("relations", "relations_index", "relations_offsets"):
                    continue
                a, b = left[name], right[name]
                if name == "collection_attempts":
                    a, b = a[:, :-2], b[:, :-2]  # CPU and elapsed time can differ.
                native.np.testing.assert_array_equal(a, b, err_msg=f"{path}: {name}")
            ordinary = []
            for index, shard in enumerate((left, right)):
                relations = shard["relations"]
                requirement = relations[:, 21] != 0
                requirement_rows[index] += int(requirement.sum())
                prefix = native.np.r_[0, native.np.cumsum(~requirement)]
                ordinary.append((relations[~requirement], shard["relations_index"][~requirement],
                                 prefix[shard["relations_offsets"]]))
            for a, b in zip(*ordinary):
                native.np.testing.assert_array_equal(a, b, err_msg=f"{path}: ordinary relations")
    return requirement_rows


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, help="frozen policy/value checkpoint used for both teachers")
    parser.add_argument("--output", type=Path, required=True)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--holdout-deck", choices=native.COLORS)
    split.add_argument("--generalization-deck", choices=native.COLORS)
    parser.add_argument("--games-per-matchup", type=native.count_arg, default=10)
    parser.add_argument("--validation-games", type=native.count_arg, default=5)
    parser.add_argument("--jobs", type=native.count_arg, default=4)
    parser.add_argument("--epochs", type=native.count_arg, default=2)
    parser.add_argument("--seed", type=native.count_arg, default=252030000)
    parser.add_argument("--turn-limit", type=native.count_arg, default=50)
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=5)
    parser.add_argument("--budgets", nargs="*", default=("24", "50ms"))
    args = parser.parse_args()
    if len(set(args.budgets)) != len(args.budgets) or not all(map(valid_budget, args.budgets)):
        parser.error("budgets must be distinct: policy, a trajectory count, or a deadline such as 50ms")
    args.output.mkdir(parents=True, exist_ok=False)
    library, teacher = args.library.resolve(strict=True), args.teacher.resolve(strict=True)
    root = args.output.resolve()
    common = ("--library", library, "--worlds", 4, "--depth", 12, "--jobs", args.jobs, "--open-lists",
              "--turn-limit", args.turn_limit, "--decision-limit", 1200)
    holdout = (("--holdout-deck", args.holdout_deck) if args.holdout_deck else
               ("--generalization-deck", args.generalization_deck) if args.generalization_deck else ())
    arena_deck = args.generalization_deck or args.holdout_deck
    arena_split = ("--holdout-deck", arena_deck) if arena_deck else ()
    model_dirs = {schema: root / f"schema-{schema}" for schema in native.TACTICAL_SCHEMAS}
    for schema, work in model_dirs.items():
        work.mkdir()
        print(f"Collecting Schema {schema}. Log: {work / 'collection.log'}", flush=True)
        run(TOOLS / "train_native.py", work / "collection.log", "collect", *common, *holdout,
            "--schema", schema, "--output", work / "data", "--teacher", "puct-final-bounded", "--teacher-model", teacher,
            "--opponent-features", "--transition-worlds", 4, "--seed", args.seed, "--shard-size", 2,
            "--games-per-matchup", args.games_per_matchup, "--validation-games", args.validation_games,
            "--iterations", 256, "--tiered-budgets", "--cache-menus", "--game-timings", "--cutoff-value", -0.05)
    requirements = verify_dataset_pair(*(work / "data" for work in model_dirs.values()))
    print(f"Matched teacher targets. Requirement rows: {requirements}", flush=True)
    result = {"teacher_sha256": native.digest(teacher), "library_sha256": native.digest(library), "seed": args.seed,
              "holdout_deck": args.holdout_deck, "generalization_deck": args.generalization_deck,
              "requirement_rows": requirements, "models": {}, "arenas": {}}
    for schema, work in model_dirs.items():
        print(f"Fitting Schema {schema}. Log: {work / 'fit.log'}", flush=True)
        run(TOOLS / "train_native.py", work / "fit.log", "train", "--library", library, "--data", work / "data",
            "--checkpoint", work / "checkpoint.npz", "--model", work / "agent.pv", "--hidden", 32, "--seed", 71,
            "--epochs", args.epochs, "--batch-size", 48, "--transition-weight", 0.25)
        fit = read(work / "checkpoint.metrics.json")
        games = read(work / "data/collection.json")["matchups"]
        result["models"][schema] = {
            "fit": fit, "train_collection_cpu_seconds": sum(row["cpu_seconds"] for name, row in games.items() if name.startswith("train-")),
            "validation_collection_cpu_seconds": sum(row["cpu_seconds"] for name, row in games.items() if name.startswith("validation-")),
        }
    summary = root / "summary.json"
    summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for budget in args.budgets:
        print(f"Paired arena at {budget}. Log: {root / (budget + '.log')}", flush=True)
        run(TOOLS / "evaluate_native_prior.py", root / (budget + ".log"), *common, *arena_split, *budget_options(budget),
            "--model", model_dirs[5] / "agent.pv", "--baseline-model", model_dirs[4] / "agent.pv",
            "--output", root / budget, "--seed", args.seed + 50000000, "--pairs-per-matchup", args.pairs_per_matchup)
        result["arenas"][budget] = read(root / budget / "summary.json")
        summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
