"""Run frozen one-factor fitting comparisons with optional matched arenas."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark_fitting import TOOLS, positive_int, set_threads
from learning_curve import budget_options, native, read


AXES = {
    "learning-rate": ("0.001", "0.0005", "0.00025"),
    "batch-size": ("64", "128", "256", "512"),
    "mix-shards": ("4", "16", "32", "64"),
    "learning-rate-decay": ("1", "0.85", "0.7"),
    "learning-rate-schedule": ("constant", "exponential", "plateau", "cosine"),
    "value-loss-weight": ("0.25", "0.5", "1", "2"),
    "clip-norm": ("5", "2", "10"),
    "replay-capacity": ("0", "50000", "100000"),
    "replay-generations": ("0", "1", "2", "4"),
    "td-lambda": ("1", "0.95", "0.9", "0.7", "0.5"),
    "value-teacher-weight": ("0", "0.25", "0.5", "1"),
}


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = set_threads(os.environ.copy(), args.threads)
    fit = [sys.executable, "-B", str(TOOLS / "train_native.py"), "train", "--library", str(args.library),
           "--data", str(args.data), "--warm-start", str(args.checkpoint), "--hidden", "32", "--relation-pooling", "mean",
           "--mean-entity-groups", "--value-objective", "mse", "--fit-kernels", "combined", "--mix-shards", "4",
           "--replay-capacity", str(args.capacity), "--epochs", str(args.epochs), "--seed", str(args.seed), "--resume-fit"]
    fit += ["--learning-rate", str(args.base_learning_rate)]
    if args.axis == "learning-rate-schedule":
        fit += ["--learning-rate-decay", str(args.schedule_decay)]
    scope = dict(axis=args.axis, seed=args.seed, capacity=args.capacity, epochs=args.epochs, threads=args.threads,
                 library=str(args.library), data=str(args.data), checkpoint=str(args.checkpoint),
                 replay=[str(path) for path in args.replay_data], base_learning_rate=args.base_learning_rate,
                 schedule_decay=args.schedule_decay if args.axis == "learning-rate-schedule" else None, lanes={})
    for value in args.values or AXES[args.axis]:
        out = args.output / f"{args.axis}-{value}"
        out.mkdir()
        checkpoint = out / "checkpoint.npz"
        model = out / "candidate.pv"
        replay = args.replay_data
        axis_flags = ["--" + args.axis, value]
        if args.axis == "replay-generations":
            count = int(value)
            replay = replay[-count:] if count else []
            axis_flags = []
        for path in replay:
            axis_flags += ["--replay-data", str(path)]
        print(f"Fitting {out.name}", flush=True)
        with (out / "fit.log").open("x", encoding="utf-8") as log:
            subprocess.run([*fit, *axis_flags, "--checkpoint", str(checkpoint), "--model", str(model),
                            "--fit-profile", str(out / "profile.json")], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        metrics = read(checkpoint.with_suffix(".metrics.json"))
        scope["lanes"][value] = dict(best_epoch=metrics["best_epoch"], wall_seconds=metrics["wall_seconds"],
                                     cpu_seconds=metrics["cpu_seconds"], fit_examples=metrics["fit_examples"],
                                     fit_metrics=str(checkpoint.with_suffix(".metrics.json")))
        if args.arena_pairs:
            arena = out / "arena"
            command = [sys.executable, "-B", str(TOOLS / "evaluate_native_prior.py"), "--library", str(args.library),
                       "--model", str(model), "--heuristic-bounded-baseline", *budget_options("128"), "--depth", "12",
                       "--worlds", "4", "--turn-limit", "50", "--decision-limit", "8000", "--seed", str(args.arena_seed),
                       "--pairs-per-matchup", str(args.arena_pairs), "--jobs", str(args.jobs), "--output", str(arena)]
            with (out / "arena.log").open("x", encoding="utf-8") as log:
                subprocess.run(command, env=set_threads(os.environ.copy(), 1), stdout=log, stderr=subprocess.STDOUT, check=True)
            scope["lanes"][value]["arena"] = read(arena / "summary.json")
        temporary = args.output / "summary.tmp"
        temporary.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--replay-data", type=Path, action="append", default=[])
    parser.add_argument("--axis", choices=tuple(AXES), required=True)
    parser.add_argument("--values", nargs="+", type=str, help="override the values for this one factor")
    parser.add_argument("--base-learning-rate", type=float, default=.001)
    parser.add_argument("--schedule-decay", type=float, default=.8)
    parser.add_argument("--capacity", type=int, default=0, help="fixed position budget; 0 uses all available rows")
    parser.add_argument("--arena-pairs", type=int, default=0, help="mirrored pairs per matchup, or 0 to measure fitting only")
    for name, default in (("seed", 71), ("threads", 8), ("epochs", 5), ("jobs", 8), ("arena-seed", 3477021400)):
        parser.add_argument(f"--{name}", type=positive_int, default=default)
    args = parser.parse_args()
    if args.arena_pairs < 0 or args.capacity < 0:
        parser.error("arena pairs and position capacity must be nonnegative")
    if args.axis == "learning-rate-schedule":
        if any(value not in native.LR_SCHEDULES for value in (args.values or AXES[args.axis])):
            parser.error("unknown learning-rate schedule")
    elif args.axis == "replay-generations":
        try:
            if any(not 0 <= int(value) <= len(args.replay_data) for value in (args.values or AXES[args.axis])):
                parser.error("supply enough replay archives in oldest-first order for every replay count")
        except ValueError:
            parser.error("replay counts must be integers")
    elif args.values:
        try:
            for value in args.values:
                float(value)
        except ValueError:
            parser.error("use numeric factor values")
    run(args)


if __name__ == "__main__":
    main()
