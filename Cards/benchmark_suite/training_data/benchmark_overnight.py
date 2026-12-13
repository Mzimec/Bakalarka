"""Measure matched short fitting and collection workloads before a generation run."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time, sleep

from benchmark_fitting import TOOLS, archived_inputs, set_threads, write_report
from compare_fitting_kernels import pick_batches


def fitting_lane(args):
    manifest, native, semantics = archived_inputs(args)
    model = native.load_training_model(args.checkpoint)
    model.configure_fitting("combined", semantics)
    paths = {}
    batches = pick_batches(args, native)
    for rows in batches.values():
        for path, _, _ in rows:
            if path not in paths:
                paths[path] = native.Shard(path, semantics, schema=manifest["schema"])

    def pack(rows):
        return native.from_shards([(paths[path], index) for path, index, _ in rows], model.groups)

    model.train_batch(pack(next(iter(batches.values()))))
    model = native.load_training_model(args.checkpoint)
    model.configure_fitting("combined", semantics)
    signature = sha256()
    measurements = []
    for phase, rows in batches.items():
        for path, index, _ in rows:
            signature.update(f"{phase}:{path.name}:{index}\n".encode())
        wall, cpu = perf_counter(), process_time()
        pack_seconds = 0.
        for _ in range(args.repeats):
            start = perf_counter()
            batch = pack(rows)
            pack_seconds += perf_counter() - start
            model.train_batch(batch)
        measurements.append(dict(phase=phase, positions=len(rows) * args.repeats, wall_seconds=perf_counter() - wall,
                                 cpu_seconds=process_time() - cpu, pack_seconds=pack_seconds))
    write_report(args.output, dict(threads=args.threads, batch_order_sha256=signature.hexdigest(), batches=measurements))


def collection_command(args):
    return [sys.executable, "-B", str(TOOLS / "train_native.py"), "collect", "--library", str(args.library),
            "--teacher-model", str(args.model), "--teacher", "puct-final-bounded", "--schema", "5",
            "--stack-context", "entity-mean", "--cache-menus", "--iterations", "256", "--worlds", "4", "--depth", "12",
            "--tiered-budgets", "--validation-tiered-budgets", "--value-only-per-seat", "4", "--mask-cutoffs",
            "--turn-limit", "50", "--decision-limit", "8000", "--shard-size", "2", "--game-timings",
            "--games-per-matchup", "4", "--validation-games", "4", "--seed", str(args.seed)]


def collection_workload(results):
    keys = ("attempts", "outcomes", "completed_turns_mean", "trajectories", "searches", "observed_roots",
            "neural_values", "material_fallbacks")
    return {matchup: {key: row[key] for key in keys} for matchup, row in results["matchups"].items()}


def collection(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = set_threads(os.environ.copy(), 1)
    common = collection_command(args)
    expected = None
    for workers in (8, 12, 16):
        lane = args.output / f"workers-{workers}"
        log = lane.with_suffix(".log")
        print(f"Starting collection with {workers} workers. Log {log}", flush=True)
        wall = perf_counter()
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run([*common, "--jobs", str(workers), "--output", str(lane)], check=True,
                           env=env, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = perf_counter() - wall
        results = json.loads((lane / "collection.json").read_text(encoding="utf-8"))
        games = results["completed_games"]
        if not results["complete"]:
            raise RuntimeError(f"Incomplete collection with {workers} workers")
        workload = collection_workload(results)
        if expected is not None and workload != expected:
            raise RuntimeError(f"Collection work differed with {workers} workers")
        expected = workload
        write_report(lane / "benchmark.json", dict(workers=workers, wall_seconds=elapsed, games=games,
                                                   games_per_second=games / elapsed))
        print(f"{workers} workers archived {games} games in {elapsed:.2f} s", flush=True)


def collection_resume(args, env):
    original = args.output / "dense"
    collection_run = [*collection_command(args), "--jobs", "8", "--output", str(original)]
    with (args.output / "collection.log").open("x", encoding="utf-8") as log:
        subprocess.run([*collection_run, "--max-shards", "3"], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        first_shards = {path.name: sha256(path.read_bytes()).hexdigest() for path in original.glob("train-*.npz")}
        assert len(first_shards) == 3
        subprocess.run(collection_run, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert all(sha256((original / name).read_bytes()).hexdigest() == digest for name, digest in first_shards.items())
    assert json.loads((original / "collection.json").read_text(encoding="utf-8"))["complete"]

    dataset = args.output / "dictionary"
    storage_tool = Path(__file__).with_name("benchmark_fitting_storage.py")
    subprocess.run([sys.executable, "-B", str(storage_tool), "convert", "--library", str(args.library), "--data", str(original),
                    "--codec", "dictionary", "--output", str(dataset)], env=env, check=True, stdout=subprocess.DEVNULL)
    return dataset, len(first_shards)


def verify_resume(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = set_threads(os.environ.copy(), args.threads)
    dataset, reused_shards = (args.data, None) if args.data else collection_resume(args, env)
    common = [sys.executable, "-B", str(TOOLS / "train_native.py"), "train", "--library", str(args.library),
              "--data", str(dataset), "--warm-start", str(args.checkpoint),
              "--hidden", "32", "--relation-pooling", "mean", "--mean-entity-groups", "--value-objective", "mse",
              "--fit-kernels", "combined", "--mix-shards", "4", "--epochs", "3", "--patience", "1", "--min-delta", "100",
              "--resume-fit"]
    for name in ("uninterrupted", "interrupted"):
        lane = args.output / name
        lane.mkdir()
        command = [*common, "--checkpoint", str(lane / "checkpoint.npz"), "--model", str(lane / "candidate.pv"),
                   "--fit-profile", str(lane / "profile.json")]
        with (lane / "fit.log").open("x", encoding="utf-8") as log:
            if name == "interrupted":
                journal = lane / "checkpoint.resume.json"
                with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
                    while process.poll() is None:
                        if journal.exists() and len(json.loads(journal.read_text(encoding="utf-8"))["metrics"]) == 2:
                            process.kill()
                            process.wait()
                            break
                        sleep(.025)
                    else:
                        raise RuntimeError("The fit ended before it could be stopped after epoch one")
                assert (lane / "checkpoint-epochs" / "epoch-001.npz").exists()
                assert not (lane / "candidate.pv").exists()
                assert "epoch-001" in (lane / "profile.json").read_text(encoding="utf-8")
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    sys.path.insert(0, str(TOOLS))
    import train_native as native

    control = args.output / "uninterrupted"
    resumed = args.output / "interrupted"
    assert "Resuming fitting after completed epoch 1" in (resumed / "fit.log").read_text(encoding="utf-8")
    fit_metrics = [json.loads((lane / "checkpoint.metrics.json").read_text(encoding="utf-8")) for lane in (control, resumed)]
    assert fit_metrics[0]["epochs"] == fit_metrics[1]["epochs"]
    assert all(result["stopped_early"] and len(result["epochs"]) == 3 for result in fit_metrics)
    assert (control / "candidate.pv").read_bytes() == (resumed / "candidate.pv").read_bytes()
    for epoch in (1, 2):
        filename = f"epoch-{epoch:03}.npz"
        with native.np.load(control / "checkpoint-epochs" / filename) as expected, \
             native.np.load(resumed / "checkpoint-epochs" / filename) as observed:
            assert expected.files == observed.files
            for key in expected.files:
                native.np.testing.assert_array_equal(expected[key], observed[key])
    epochs = [entry["name"] for entry in json.loads((resumed / "profile.json").read_text(encoding="utf-8"))["intervals"]
              if entry["name"].startswith("epoch-")]
    assert epochs == ["epoch-001", "epoch-002"]
    write_report(args.output / "result.json", dict(threads=args.threads, unchanged_collection_shards=reused_shards,
                                                   restored_epoch=1, matched_epochs=epochs, native_export_equal=True,
                                                   optimizer_equal=True, early_stopping_equal=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fitting-lane")
    collect = commands.add_parser("collection")
    resume = commands.add_parser("verify-resume")
    for command in (fit, collect, resume):
        command.add_argument("--library", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seed", type=int, required=True)
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--threads", type=int, choices=(1, 2, 4, 8), required=True)
    fit.set_defaults(batch_size=64, scan_shards=6, repeats=4, run=fitting_lane)
    collect.add_argument("--model", type=Path, required=True)
    collect.set_defaults(run=collection)
    resume.add_argument("--model", type=Path, help="teacher for the collection check")
    resume.add_argument("--data", type=Path, help="repeat only the fit check on an existing small dataset")
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=1)
    resume.set_defaults(run=verify_resume)
    args = parser.parse_args()
    if args.command == "verify-resume" and not (args.data or args.model):
        resume.error("provide --model to check collection or --data to check fitting only")
    args.run(args)


if __name__ == "__main__":
    main()
