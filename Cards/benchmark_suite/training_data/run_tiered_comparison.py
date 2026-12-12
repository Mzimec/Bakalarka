"""Run a paired fixed-budget and tiered-budget self-play training experiment."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
import sys
import os

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "Cards/tools/train_native.py"
ARENA = ROOT / "Cards/tools/evaluate_native_prior.py"
SEED = 150_030_000


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(source, destination):
    if destination.exists():
        if digest(source) != digest(destination):
            raise ValueError(f"Existing pinned file differs: {destination}")
    else:
        temporary = destination.with_suffix(".pin.tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    return destination


def state(run, phase, **details):
    status = dict(phase=phase, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **details)
    publish(run / "status.json", status)
    print(json.dumps(status), flush=True)


def open_process(script, args, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.log").open("ab") as log:
        command = [sys.executable, "-B", str(script), *map(str, args)]
        log.write(("\n" + subprocess.list2cmdline(command) + "\n").encode())
        log.flush()
        return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)


def finish(proc, description):
    code = proc.wait()
    if code:
        raise RuntimeError(f"{description} failed with exit code {code}. See its log.")


def collect(folder, shared, jobs, train_games, validation_games, *, tiered=False, turn_limit=50, seed=SEED):
    options = [
        "collect", "--output", folder / "data", "--library", shared["library"],
        "--teacher", "puct-final-bounded", "--teacher-model", shared["model"], "--schema", 4,
        "--open-lists", "--opponent-features", "--games-per-matchup", train_games,
        "--validation-games", validation_games, "--seed", seed, "--iterations", 256, "--game-timings",
        "--depth", 12, "--worlds", 4, "--jobs", jobs, "--shard-size", 3 if train_games > 1 else 1,
        "--root-noise", 0.2, "--root-concentration", 6, "--move-temperature", 1, "--temperature-turns", 6,
        "--turn-limit", turn_limit, "--decision-limit", 1200, "--cutoff-value", -0.05, "--transition-worlds", 4,
    ]
    if tiered:
        options.append("--tiered-budgets")
    finish(open_process(TRAIN, options, folder, "collection"), f"{folder.name} collection")
    report = load(folder / "data/collection.json")
    if not report["complete"] or report["completed_games"] != 10 * (train_games + validation_games):
        raise RuntimeError(f"Incomplete collection in {folder}")
    return report


def tier_samples(data):
    counts = {name: {"cheap": 0, "full": 0} for name in
              ("main", "reaction_or_other", "mana", "attackers", "move_choice", "blockers")}
    for path in data.glob("train-*.npz"):
        with np.load(path, allow_pickle=False) as shard:
            flags, weights, visits = (shard[key] for key in ("context_flags", "policy_weight", "search_trajectories"))
            if not np.array_equal(weights, (flags & 4) == 0) or not np.all(shard["value_weight"] == 1):
                raise ValueError(f"Invalid target masks in {path}")
            for name, selected, caps in (
                ("main", (flags & 8) != 0, (48, 256)),
                ("reaction_or_other", (flags & 248) == 0, (24, 128)),
                ("mana", (flags & 16) != 0, (8, 32)),
                ("attackers", (flags & 32) != 0, (48, 256)),
                ("move_choice", (flags & 64) != 0, (16, 64)),
                ("blockers", (flags & 128) != 0, (24, 128)),
            ):
                if not np.isin(visits[selected], caps).all() or not np.array_equal(weights[selected], visits[selected] != caps[0]):
                    raise ValueError(f"Invalid {name} budgets in {path}")
                counts[name]["cheap"] += int(np.count_nonzero(selected & (weights == 0)))
                counts[name]["full"] += int(np.count_nonzero(selected & (weights == 1)))
    if any(not sum(kinds[budget] for kinds in counts.values()) for budget in ("cheap", "full")):
        raise ValueError("Both search budgets must contribute sampled positions")
    return counts


def fit_paths(folder):
    for candidate in [folder / "model", *sorted(folder.glob("model-retry-*"), reverse=True)]:
        if all((candidate / file).exists() for file in ("agent.pv", "checkpoint.metrics.json")):
            return candidate, True
    preferred = folder / "model"
    if preferred.exists():
        preferred = folder / f"model-retry-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    return preferred, False


def start_fit(folder, shared, epochs, batch_size=48):
    target, complete = fit_paths(folder)
    if complete:
        return target, None
    options = [
        "train", "--library", shared["library"], "--data", folder / "data",
        "--checkpoint", target / "checkpoint.npz", "--model", target / "agent.pv",
        "--warm-start", shared["weights"], "--hidden", 32, "--batch-size", batch_size,
        "--epochs", epochs, "--patience", 2, "--min-delta", 0.001, "--transition-weight", 0.25,
    ]
    return target, open_process(TRAIN, options, target, "fit")


def validation_copy(hybrid, fixed, expected_games):
    source_dir = hybrid / "data"
    shards = sorted(source_dir.glob("validation-*.npz"))
    games = 0
    for source in shards:
        with np.load(source, allow_pickle=False) as shard:
            if "policy_weight" in shard:
                raise ValueError("The shared validation set must use fixed-budget targets")
            games += int(shard["completed_games"])
    if games != expected_games:
        raise ValueError(f"Expected {expected_games} shared validation games, found {games}")
    destination = fixed / "data"
    destination.mkdir(parents=True, exist_ok=True)
    if set(path.name for path in destination.glob("validation-*.npz")) - {path.name for path in shards}:
        raise ValueError("Fixed arm contains unexpected validation shards")
    for source in shards:
        pin(source, destination / source.name)


def run_experiment(run, args):
    shared = {
        "library": pin(args.library, run / "cards_priority.dll"),
        "model": pin(args.initial_model, run / "initial.pv"),
        "weights": pin(args.initial_checkpoint, run / "initial.npz"),
    }
    settings = dict(games_per_matchup=args.games_per_matchup, validation_games=args.validation_games,
                    epochs=args.epochs, pairs_per_matchup=args.pairs_per_matchup,
                    inputs={name: digest(path) for name, path in shared.items()})
    config = run / "settings.json"
    if config.exists() and load(config) != settings:
        raise ValueError("Resume requires the original training and arena settings")
    publish(config, settings)

    smoke = run / "smoke"
    if not (smoke / "verified.json").exists():
        state(run, "smoke_collection")
        collect(smoke, shared, min(args.jobs, 4), 1, 1, tiered=True, turn_limit=28, seed=174_030_000)
        makeup = tier_samples(smoke / "data")
        state(run, "smoke_fit", samples=makeup)
        output, process = start_fit(smoke, shared, 1)
        if process:
            finish(process, "Smoke fit")
        publish(smoke / "verified.json", dict(samples=makeup, model=str(output / "agent.pv")))

    hybrid, fixed = run / "hybrid", run / "fixed"
    state(run, "hybrid_collection")
    hybrid_report = collect(hybrid, shared, args.jobs, args.games_per_matchup, args.validation_games, tiered=True)
    makeup = tier_samples(hybrid / "data")
    validation_copy(hybrid, fixed, 10 * args.validation_games)
    state(run, "fixed_collection", hybrid_samples=makeup)
    fixed_report = collect(fixed, shared, args.jobs, args.games_per_matchup, args.validation_games)

    state(run, "fitting")
    students, processes = {}, {}
    for folder in (hybrid, fixed):
        students[folder.name], processes[folder.name] = start_fit(folder, shared, args.epochs)
    failures = [name for name, process in processes.items() if process is not None and process.wait()]
    if failures:
        raise RuntimeError(f"Fitting failed for {', '.join(failures)}. See its fit log.")

    arena = run / "arena"
    if not (arena / "summary.json").exists():
        if (arena / "games.jsonl").exists():
            arena = run / f"arena-retry-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        state(run, "arena", students={name: str(path) for name, path in students.items()})
        options = [
            "--library", shared["library"], "--output", arena, "--model", students["hybrid"] / "agent.pv",
            "--baseline-model", students["fixed"] / "agent.pv", "--open-lists", "--neural-value", "--final-neural-value",
            "--pairs-per-matchup", args.pairs_per_matchup, "--iterations", 24, "--worlds", 4, "--depth", 12,
            "--jobs", args.jobs, "--seed", 172_030_000, "--turn-limit", 50, "--decision-limit", 1200,
        ]
        finish(open_process(ARENA, options, run, "arena"), "Paired arena")
    summary = dict(
        collection=dict(hybrid=hybrid_report["train"], fixed=fixed_report["train"],
                        shared_validation=hybrid_report["validation"]),
        hybrid_samples=makeup,
        students={name: dict(model=str(path / "agent.pv"), metrics=load(path / "checkpoint.metrics.json"))
                  for name, path in students.items()},
        arena=load(arena / "summary.json"),
    )
    publish(run / "comparison.json", summary)
    state(run, "complete", comparison=str(run / "comparison.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "library", "initial-model", "initial-checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("games-per-matchup", 180), ("validation-games", 20),
                          ("jobs", 8), ("epochs", 6), ("pairs-per-matchup", 10)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if min(args.games_per_matchup, args.validation_games, args.epochs, args.pairs_per_matchup) < 1 or not 1 <= args.jobs <= 61:
        parser.error("Game counts and epochs must be positive, and jobs must be 1–61")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run_experiment(run, args)
        except Exception as error:
            state(run, "failed", error=str(error))
            raise


if __name__ == "__main__":
    main()
