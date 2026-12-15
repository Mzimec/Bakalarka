"""Run frozen-head target ablations with a common material-leaf opponent."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from value_targets import LANES
from run_value_arenas import digest, EVALUATOR
from compare_value_arenas import load_lane, validate_schedule, compare_games

HERE = Path(__file__).resolve().parent


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    names = list(dict.fromkeys(["mc", *args.lanes]))
    plan = dict(model_sha256=digest(args.model), checkpoint_sha256=digest(args.checkpoint),
                archive_library_sha256=digest(args.archive_library), library_sha256=digest(args.library),
                data=str(args.data), replay=list(map(str, args.replay_data)), lanes={name: LANES[name] for name in names},
                seed=args.seed, fit_seed=args.fit_seed, epochs=args.epochs, iterations=args.iterations,
                pairs_per_matchup=args.pairs_per_matchup, commands={})
    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    def execute(name, command, threads):
        plan["commands"][name] = command
        save("plan.json", plan)
        env = os.environ.copy()
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            env[key] = str(threads)
        print(name, flush=True)
        with (args.output / (name + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    fits = {}
    for name in names:
        directory = args.output / ("fit-" + name)
        cmd = [sys.executable, "-B", str(HERE / "benchmark_frozen_value.py"), "--library", str(args.archive_library),
               "--data", str(args.data), "--checkpoint", str(args.checkpoint), "--model", str(args.model),
               "--output", str(directory), "--target-lane", name, "--epochs", str(args.epochs),
               "--seed", str(args.fit_seed), "--threads", str(args.threads), "--batch-size", "64", "--learning-rate", ".00025"]
        for replay in args.replay_data:
            cmd.extend(("--replay-data", str(replay)))
        execute("fit-" + name, cmd, args.threads)
        report = json.loads((directory / "fit-summary.json").read_text(encoding="utf-8"))
        if (report["target_lane"] != name or report["selected_epoch"] != args.epochs
                or report["original_model_sha256"] != plan["model_sha256"]
                or report["selected_model_sha256"] != digest(directory / "candidate.pv")
                or not report["policy_logits_unchanged_python"] or not report["policy_logits_unchanged_native"]):
            raise ValueError(f"Invalid fit provenance: {name}")
        fits[name] = report
        save("fits.json", fits)
    if not args.pairs_per_matchup:
        return
    common = [sys.executable, "-B", str(EVALUATOR), "--library", str(args.library), "--baseline-model", str(args.model),
              "--neural-value", "--final-neural-value", "--bounded-candidate", "--candidate-settings", "0", "0", "1",
              "--baseline-candidate-settings", "0", "0", "1", "--baseline-neural-leaf-weight", "0",
              "--neural-leaf-weight", "1", "--worlds", "4", "--depth", "12", "--iterations", str(args.iterations),
              "--turn-limit", "50", "--decision-limit", "8000", "--jobs", str(args.jobs),
              "--pairs-per-matchup", str(args.pairs_per_matchup), "--seed", str(args.seed)]
    if args.open_lists:
        common.append("--open-lists")
    arenas = {}
    for name in ["original", *names]:
        directory = args.output / ("arena-" + name)
        model = args.model if name == "original" else args.output / ("fit-" + name) / "candidate.pv"
        execute("arena-" + name, [*common, "--model", str(model), "--output", str(directory)], 1)
        arenas[name] = load_lane(directory)
        if arenas[name][0]["model_sha256"] != digest(model):
            raise ValueError("Arena model mismatch")
        validate_schedule(arenas["original"], arenas[name])
    save("comparison.json", {name: dict(vs_original=compare_games(arenas["original"][1], lane[1]),
                                       vs_mc=compare_games(arenas["mc"][1], lane[1]), summary=lane[0])
                             for name, lane in arenas.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive-library", "library", "data", "checkpoint", "model", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--replay-data", type=Path, action="append", default=[])
    p.add_argument("--lanes", nargs="+", choices=LANES, default=list(LANES))
    for name, default in (("seed", 3485051400), ("fit-seed", 71), ("epochs", 8), ("threads", 4),
                          ("iterations", 128), ("jobs", 8), ("pairs-per-matchup", 2)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--open-lists", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.threads, args.jobs) < 1 or not 4 <= args.iterations <= 1000000 or not 0 <= args.pairs_per_matchup < 10000 or not 0 <= args.seed <= 2**32-100000:
        p.error("Invalid experiment settings")
    run(args)

if __name__ == "__main__":
    main()
