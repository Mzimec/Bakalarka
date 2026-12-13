"""Fit and evaluate paired relation-pooling variants on archived teacher data."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from learning_curve import budget_options, valid_budget
from replicate_schema_comparison import aggregate
from run_schema_comparison import TOOLS, read, run, verify_dataset_pair
from validation_cost import native


VARIANTS = {"4-sum": (4, "sum"), "4-mean": (4, "mean"), "4-mean-groups": (4, "mean"), "5-sum": (5, "sum"),
            "5-mean": (5, "mean"), "5-sqrt": (5, "sqrt"), "5-log-mean": (5, "log-mean"),
            "5-mean-groups": (5, "mean"), "5-sum-bce": (5, "sum"), "5-mean-groups-bce": (5, "mean")}
RELATION_MATRIX = ("4-sum", "4-mean", "5-sum", "5-mean", "5-sqrt", "5-log-mean")
CONTRASTS = (("4-mean", "4-sum"), ("5-mean", "5-sum"), ("5-mean", "4-mean"),
             ("5-sum", "4-sum"), ("5-sqrt", "5-sum"), ("5-log-mean", "5-sum"),
             ("4-mean-groups", "4-sum"), ("5-mean-groups", "4-mean-groups"),
             ("5-mean-groups", "5-mean"), ("5-mean-groups", "5-sum"),
             ("5-sum-bce", "5-sum"), ("5-mean-groups-bce", "5-mean-groups"))


def directory(args, seed, variant):
    return args.output / f"seed-{seed}" / variant


def fitted_directory(args, seed, variant):
    root = directory(args, seed, variant)
    pointer = root / "fit.current"
    if not pointer.is_file():
        return root
    attempt = pointer.read_text(encoding="utf-8").strip()
    if not attempt.startswith("fit-") or Path(attempt).name != attempt:
        raise ValueError(f"Invalid fit pointer {pointer}")
    return root / attempt


def fit(args, seed, variant):
    schema, pooling = VARIANTS[variant]
    mean_entity_groups = "mean-groups" in variant
    value_objective = "bce" if variant.endswith("-bce") else "mse"
    root = directory(args, seed, variant)
    path = fitted_directory(args, seed, variant)
    dataset = args.source / f"schema-{schema}/data"
    if (path / "checkpoint.metrics.json").is_file():
        metrics = read(path / "checkpoint.metrics.json")
        if (metrics["dataset_sha256"] != native.digest(dataset / "dataset.json")
                or metrics["relation_pooling"] != pooling
                or metrics.get("mean_entity_groups", False) != mean_entity_groups
                or metrics.get("value_objective", "mse") != value_objective
                or len(metrics["epochs"]) != args.epochs + 1):
            raise ValueError(f"Recorded fit differs from the requested experiment: {path}")
        return metrics
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        # Keep the samples and logs from an interrupted attempt for diagnosis.
        path = Path(mkdtemp(prefix="fit-", dir=root))
    run(TOOLS / "train_native.py", path / "fit.log", "train", "--library", args.library,
        "--dataset-library", args.dataset_library, "--data", dataset,
        "--checkpoint", path / "checkpoint.npz", "--model", path / "agent.pv", "--archive-epochs", path / "epochs",
        "--archive-weights", path / "weights", "--relation-pooling", pooling, "--seed", seed, "--hidden", 32,
        "--epochs", args.epochs, "--batch-size", 48, "--transition-weight", 0.25, "--value-objective", value_objective,
        *(("--mean-entity-groups",) if mean_entity_groups else ()))
    if path != root:
        pointer = root / "fit.current.tmp"
        pointer.write_text(path.name + "\n", encoding="utf-8")
        pointer.replace(root / "fit.current")
    print(f"Finished {variant}, seed {seed}", flush=True)
    return read(path / "checkpoint.metrics.json")


def arena(args, seed, candidate, baseline, budget, head, manifest):
    name = f"{candidate}-vs-{baseline}-{budget}-{head}"
    work = args.output / f"seed-{seed}" / "arenas"
    work.mkdir(parents=True, exist_ok=True)
    target = work / name
    log = work / f"{name}.log"
    pointer = work / f"{name}.current"
    deck = manifest.get("generalization_deck") or manifest.get("holdout_deck")
    model_path = fitted_directory(args, seed, candidate) / "agent.pv"
    baseline_path = fitted_directory(args, seed, baseline) / "agent.pv"
    if pointer.exists():
        attempt = pointer.read_text(encoding="utf-8").strip()
        if not attempt.startswith(f"{name}-") or Path(attempt).name != attempt:
            raise ValueError(f"Invalid arena pointer {pointer}")
        target = work / attempt / "arena"
    if not (target / "summary.json").is_file():
        attempt = None
        if target.exists() or log.exists():
            attempt = Path(mkdtemp(prefix=f"{name}-", dir=work))
            log, target = attempt / "matches.log", attempt / "arena"
        split = ("--holdout-deck", deck) if deck else ()
        visible = ("--open-lists",) if manifest.get("open_lists") else ()
        head_flags = ("--head-ablation", head) if head != "full" else ()
        run(TOOLS / "evaluate_native_prior.py", log, "--library", args.library,
            "--model", model_path, "--baseline-model", baseline_path,
            "--output", target, "--worlds", 4, "--depth", 12, "--seed", args.arena_seed,
            "--pairs-per-matchup", args.pairs_per_matchup, "--jobs", args.arena_jobs,
            "--turn-limit", 50, "--decision-limit", 1200, *split, *visible, *budget_options(budget), *head_flags)
        if attempt:
            pointer.write_text(attempt.name + "\n", encoding="utf-8")
    print(f"Finished arena {name}, seed {seed}", flush=True)
    report = read(target / "summary.json")
    expected_pairs = args.pairs_per_matchup * sum(deck is None or deck in matchup for matchup in native.PAIRINGS)
    if (report["seed"] != args.arena_seed or report["scheduled_pairs"] != expected_pairs
            or report["holdout_deck"] != deck or report["open_lists"] != bool(manifest.get("open_lists"))
            or report["model_sha256"] != native.digest(model_path)
            or report["baseline_sha256"] != native.digest(baseline_path)
            or report["library_sha256"] != native.digest(args.library)):
        raise ValueError(f"Recorded arena differs from the requested experiment: {target}")
    return name, report


def tactical(args, seed, variant):
    work = fitted_directory(args, seed, variant)
    report = work / "tactical.csv"
    if not report.exists():
        temporary = Path(mkdtemp(prefix="tactical-", dir=work)) / "report.csv"
        with temporary.open("x", encoding="utf-8") as stream:
            subprocess.run([str(args.tactical), "--leaf-value-study", str(work / "agent.pv"), "--iterations", "24",
                            "--worlds", "4", "--depth", "12", "--reference-iterations", "128"],
                           stdout=stream, check=True)
        temporary.replace(report)
        temporary.parent.rmdir()
    categories = {}
    with report.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            category = row["checkpoint"].split("/", 1)[0]
            for group in ("all", category):
                counts = categories.setdefault(group, {}).setdefault(row["mode"], dict(hits=0, trials=0))
                counts["hits"] += int(row["hit"])
                counts["trials"] += 1
    return dict(path=str(report), categories=categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "library", "dataset-library", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=RELATION_MATRIX)
    parser.add_argument("--seeds", nargs="+", type=native.count_arg, default=tuple(range(71, 76)))
    parser.add_argument("--epochs", type=native.count_arg, default=2)
    parser.add_argument("--fit-jobs", type=native.count_arg, default=2)
    parser.add_argument("--arena-jobs", type=native.count_arg, default=4)
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=5)
    parser.add_argument("--arena-seed", type=native.count_arg, default=352030000)
    parser.add_argument("--budgets", nargs="*", default=("policy", "24"))
    parser.add_argument("--head-ablations", action="store_true", help="repeat prior and value comparisons at 24 trajectories")
    parser.add_argument("--tactical", type=Path, help="native tactical benchmark executable")
    args = parser.parse_args()
    if not all(map(valid_budget, args.budgets)) or any(len(set(xs)) != len(xs) for xs in (args.seeds, args.variants, args.budgets)):
        parser.error("Use distinct seeds, variants and valid budgets")
    paths = (args.source, args.library, args.dataset_library)
    args.source, args.library, args.dataset_library = (p.resolve(strict=True) for p in paths)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.tactical:
        args.tactical = args.tactical.resolve(strict=True)
    manifest = read(args.source / "schema-4/data/dataset.json")
    datasets = [args.source / f"schema-{schema}/data" for schema in native.TACTICAL_SCHEMAS]
    report = dict(source=str(args.source), native_sha256=native.digest(args.library), requirement_rows=verify_dataset_pair(*datasets),
                  fits={}, arenas={}, aggregates={}, tactical={})
    summary = args.output / "summary.json"

    def publish():
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(summary)

    def verify_initial_weights(seed):
        baseline = fitted_directory(args, seed, args.variants[0]) / "weights/initial.npz"
        with native.np.load(baseline, allow_pickle=False) as expected:
            for variant in args.variants[1:]:
                actual = fitted_directory(args, seed, variant) / "weights/initial.npz"
                with native.np.load(actual, allow_pickle=False) as weights:
                    for key in expected.files:
                        if key.startswith("w_"):
                            native.np.testing.assert_array_equal(expected[key], weights[key], err_msg=variant)

    with ThreadPoolExecutor(max_workers=args.fit_jobs) as pool:
        tasks = {pool.submit(fit, args, seed, variant): (seed, variant) for seed in args.seeds for variant in args.variants}
        for task in as_completed(tasks):
            seed, variant = tasks[task]
            report["fits"].setdefault(seed, {})[variant] = task.result()
            publish()
    for seed in args.seeds:
        verify_initial_weights(seed)
    contrasts = [(candidate, baseline) for candidate, baseline in CONTRASTS
                 if candidate in args.variants and baseline in args.variants]
    for seed in args.seeds:
        for candidate, baseline in contrasts:
            cases = [(budget, "full") for budget in args.budgets]
            if args.head_ablations and candidate == "5-mean":
                cases.extend(("24", head) for head in ("prior", "value"))
            for budget, head in cases:
                name, result = arena(args, seed, candidate, baseline, budget, head, manifest)
                report["arenas"].setdefault(seed, {})[name] = result
                report["aggregates"][name] = aggregate([rows[name] for rows in report["arenas"].values() if name in rows])
                publish()
        if args.tactical:
            report["tactical"][seed] = {variant: tactical(args, seed, variant) for variant in args.variants}
            publish()


if __name__ == "__main__":
    main()
