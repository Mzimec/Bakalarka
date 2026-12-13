"""Profile archived Schema 5 fitting without collecting games or changing the archive."""

import argparse
from collections import defaultdict
import json
import linecache
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "Cards" / "tools"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def set_threads(env, threads):
    for key in THREAD_VARIABLES:
        env[key] = str(threads)
    return env


def summarize_lane(directory, settings):
    profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
    fit = json.loads((directory / "weights.metrics.json").read_text(encoding="utf-8"))
    epochs = [row for row in profile["intervals"] if row["name"].startswith("epoch-")]
    selected = next(row for row in fit["epochs"] if row["epoch"] == fit["best_epoch"])
    elapsed = {}
    running = 0.
    for row in profile["intervals"]:
        running += row["wall_seconds"]
        if row["name"].startswith(("validation-", "epoch-")):
            elapsed[int(row["name"].rsplit("-", 1)[1])] = running
    trajectory = [dict(epoch=row["epoch"], policy_cross_entropy=row["policy_cross_entropy"],
                       policy_kl=row["root_visit_policy_kl"], value_mse=row["value_mse"],
                       validation_loss=(row["policy_cross_entropy"] or 0.) + (row["value_mse"] or 0.),
                       elapsed_seconds=elapsed[row["epoch"]],
                       batch_order_sha256=row.get("training", {}).get("batch_order_sha256"))
                  for row in fit["epochs"]]
    return {**settings, "path": str(directory), "fit_wall_seconds": fit["wall_seconds"],
            "fit_cpu_seconds": fit["cpu_seconds"], "selected_epoch": fit["best_epoch"],
            "policy_cross_entropy": selected["policy_cross_entropy"], "value_mse": selected["value_mse"],
            "learning_curve": trajectory,
            "training_positions": sum(row["training_positions"] for row in epochs),
            "optimizer_updates": sum(row["optimizer_updates"] for row in epochs),
            "epoch_positions_per_second": [row["training_positions_per_second"] for row in epochs],
            "peak_rss_bytes": max((row["process_peak_rss_bytes"] or 0 for row in profile["intervals"]), default=0),
            "shard_cache": epochs[-1]["shard_cache"] if epochs else None}


def fit_lane(args, directory, data, replay, kernels, threads, batch_size, cache_mib, *, keep_epoch_weights=False):
    print(f"Fitting lane {directory.name}", flush=True)
    cmd = [sys.executable, "-B", str(TOOLS / "train_native.py"), "train", "--library", str(args.library),
           "--data", str(data), "--warm-start", str(args.checkpoint), "--hidden", "32",
           "--relation-pooling", "mean", "--mean-entity-groups", "--value-objective", "mse",
           "--epochs", str(args.epochs), "--seed", str(args.seed), "--mix-shards", str(args.mix_shards),
           "--batch-size", str(batch_size), "--model", str(directory / "agent.pv"),
           "--checkpoint", str(directory / "weights.npz"), "--fit-profile", str(directory / "profile.json"),
           "--fit-kernels", kernels, "--shard-cache-mib", str(cache_mib)]
    for path in replay:
        cmd.extend(("--replay-data", str(path)))
    if args.replay_capacity:
        cmd.extend(("--replay-capacity", str(args.replay_capacity)))
    if keep_epoch_weights:
        cmd.extend(("--archive-weights", str(directory / "epochs")))
    started = perf_counter()
    subprocess.run(cmd, check=True, env=set_threads(os.environ.copy(), threads))
    return summarize_lane(directory, dict(lane=directory.name, threads=threads, batch_size=batch_size,
                                         fit_kernels=kernels, cache_mib=cache_mib, data=str(data),
                                         replay=list(map(str, replay)), process_wall_seconds=perf_counter() - started))


def sweep(args):
    # Keep one axis fixed so a batch-size change cannot masquerade as a threading effect.
    lanes = ([(value, 64) for value in (1, 2, 4, 8)] if args.sweep == "threads" else
             [(args.threads, value) for value in (64, 128, 256, 512)] if args.sweep == "batches" else
             [(args.threads, args.batch_size)])
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for threads, batch_size in lanes:
        directory = args.output / f"threads-{threads}-batch-{batch_size}"
        results.append(fit_lane(args, directory, args.data, args.replay_data, args.fit_kernels, threads, batch_size,
                                args.shard_cache_mib))
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def compare_validation(reference, lane):
    control, experiment = reference["learning_curve"], lane["learning_curve"]
    matched = (len(control) == len(experiment)
               and all(a["batch_order_sha256"] == b["batch_order_sha256"] for a, b in zip(control, experiment)))
    if not matched or reference["optimizer_updates"] != lane["optimizer_updates"]:
        raise ValueError(f"{lane['lane']} used a different batch or optimizer update sequence")
    fields = ("policy_cross_entropy", "policy_kl", "value_mse", "validation_loss")
    deltas = {}
    for field in fields:
        checked = [(a[field], b[field]) for a, b in zip(control, experiment)]
        if any((a is None) != (b is None) for a, b in checked):
            raise ValueError(f"{lane['lane']} has different validation supervision for {field}")
        deltas[field] = max((abs(a - b) for a, b in checked if a is not None), default=None)
    targets = min(row["validation_loss"] for row in control[1:])
    reached = next((row for row in experiment[1:] if row["validation_loss"] <= targets + 1e-8), None)
    return dict(batch_order_matches=True, max_validation_delta=deltas, target_validation_loss=targets,
                seconds_to_target=reached["elapsed_seconds"] if reached else None,
                speedup=reference["process_wall_seconds"] / lane["process_wall_seconds"])


def compare_epoch_weights(reference, lane):
    import numpy as np

    def paths(result):
        return {path.name: path for path in (Path(result["path"]) / "epochs").glob("epoch-*.npz")}

    expected, observed = paths(reference), paths(lane)
    if not expected or expected.keys() != observed.keys():
        raise ValueError(f"{lane['lane']} did not save the same training epochs")
    results = {}
    for name in sorted(expected):
        largest, close = 0., True
        with np.load(expected[name], allow_pickle=False) as left, np.load(observed[name], allow_pickle=False) as right:
            keys = {key for key in left.files if key.startswith(("w_", "m_", "v_"))}
            actual_keys = {key for key in right.files if key.startswith(("w_", "m_", "v_"))}
            left_meta, right_meta = (json.loads(str(archive["metadata"])) for archive in (left, right))
            if keys != actual_keys or any(left_meta[key] != right_meta[key] for key in ("step", "training_games_seen")):
                raise ValueError(f"{lane['lane']} changed optimizer structure or update count in {name}")
            for key in sorted(keys):
                a, b = left[key], right[key]
                largest = max(largest, float(np.max(np.abs(a - b), initial=0.)))
                close &= bool(np.allclose(a, b, atol=2e-10, rtol=2e-8))
        results[name] = dict(max_absolute_delta=largest, within_tolerance=close)
    return results


def matrix(args):
    if len(args.replay_data) != len(args.encoded_replay_data):
        raise ValueError("Supply both representations of every replay dataset in matching order")
    for dense, encoded in [(args.data, args.encoded_data), *zip(args.replay_data, args.encoded_replay_data)]:
        if ((dense / "dataset.json").read_bytes() != (encoded / "dataset.json").read_bytes()
                or not (encoded / "feature-storage.json").exists()):
            raise ValueError(f"Dataset does not match the paired converted archive: {encoded}")
    args.output.mkdir(parents=True, exist_ok=False)
    lanes = [
        ("dense-reference", args.data, args.replay_data, "reference", 0),
        ("dense-combined", args.data, args.replay_data, "combined", 0),
        ("dictionary-reference", args.encoded_data, args.encoded_replay_data, "reference", 0),
        ("dictionary-combined", args.encoded_data, args.encoded_replay_data, "combined", 0),
        *((f"dictionary-combined-cache-{capacity}", args.encoded_data, args.encoded_replay_data, "combined", capacity)
          for capacity in args.cache_mib),
    ]
    results = []
    for name, data, replay, kernels, cache in lanes:
        lane = fit_lane(args, args.output / name, data, replay, kernels, args.threads, args.batch_size, cache,
                        keep_epoch_weights=True)
        control = results[0] if results else lane
        lane["comparison"] = compare_validation(control, lane)
        lane["comparison"]["epoch_weights_and_adam"] = compare_epoch_weights(control, lane)
        results.append(lane)
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.require_parity:
        for lane in results:
            comparison = lane["comparison"]
            if (any(value is not None and value > 1e-8 for value in comparison["max_validation_delta"].values())
                    or not all(row["within_tolerance"] for row in comparison["epoch_weights_and_adam"].values())):
                raise ValueError(f"{lane['lane']} diverged from the reference. See the saved comparison.")


def time_lines(function, methods):
    """Diagnostic per-line inclusive wall time for a single prepared batch."""
    tracked = {method.__code__ for method in methods}
    totals = defaultdict(lambda: [0, 0])

    def trace(frame, event, _):
        code = frame.f_code
        if code not in tracked:
            return None
        started = None
        previous = None

        def lines(frame, event, _):
            nonlocal started, previous
            if event not in ("line", "return"):
                return lines
            now = perf_counter_ns()
            if started is not None:
                counters = totals[code, previous]
                counters[0] += 1
                counters[1] += now - started
            if event == "line":
                previous = frame.f_lineno
                started = now
            return lines

        return lines

    previous_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        function()
    finally:
        sys.settrace(previous_trace)
    return [dict(function=code.co_qualname, line=line, source=linecache.getline(code.co_filename, line).strip(),
                 count=count, wall_seconds=elapsed / 1e9)
            for (code, line), (count, elapsed) in sorted(totals.items(), key=lambda row: -row[1][1])]


def archived_inputs(args):
    set_threads(os.environ, args.threads)
    sys.path.insert(0, str(TOOLS))
    import train_native as native

    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if manifest["native"] != native.digest(args.library):
        raise ValueError("The archived dataset requires its original native library")
    semantics = native.semantic_bundles(native.bind(args.library))
    return manifest, native, semantics


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def probe(args):
    manifest, native, semantics = archived_inputs(args)
    from fit_profile import measured_memory
    from fitting_batch_report import batch_throughput

    model = native.load_training_model(args.checkpoint)
    if manifest["schema"] != native.checkpoint_schema(args.checkpoint, model):
        raise ValueError("The checkpoint and archived dataset use different schemas")
    if model.stack_context != manifest.get("stack_context", "none"):
        raise ValueError("The checkpoint and archived dataset use different stack context")
    paths = sorted(args.data.glob("train-*.npz"))
    rng = native.np.random.default_rng(args.seed)
    candidates = defaultdict(list)
    for index in rng.permutation(len(paths))[:args.scan_shards]:
        path = paths[index]
        # Pick row references before inflating large feature arrays.
        with native.np.load(path, allow_pickle=False) as archive:
            turns = archive["turn"]
            counts = native.np.diff(archive["relations_offsets"]) if len(turns) else ()
        for i, (turn, count) in enumerate(zip(turns, counts)):
            stage = "early" if turn <= 10 else "middle" if turn <= 25 else "late"
            candidates[stage].append((int(count), path, i))
    methods = [cls.__dict__[name] for cls in type(model).__mro__ for name in
               ("_forward", "_encode_contextual_actions", "_argument_hidden", "_argument_backward",
                "loss_gradients", "train_batch") if name in cls.__dict__]
    rows_by_path = defaultdict(list)
    batches, results = {}, {}
    for stage, rows in candidates.items():
        if stage == "late":
            selected = sorted(rows, key=lambda row: -row[0])[:args.batch_size]
        else:
            selected = [rows[i] for i in rng.permutation(len(rows))[:args.batch_size]]
        batches[stage] = [None] * len(selected)
        results[stage] = dict(positions=len(selected), relations=sum(count for count, _, _ in selected))
        for slot, (_, path, index) in enumerate(selected):
            rows_by_path[path].append((stage, slot, index))
    preparation = []
    for path, rows in rows_by_path.items():
        stages = {}

        def measure(stage, function, /, *args, **kwargs):
            payload, stats = measured_memory(function, *args, **kwargs)
            stages[stage] = stats
            return payload

        shard = native.Shard(path, semantics, schema=manifest["schema"], measure=measure)
        size = sum(array.nbytes for array in shard.data.values())
        decoded = stages["npz_decode"]
        decoded.update(decoded_payload_bytes=size, shard_positions=len(shard),
                       decoded_mib_per_second=size / (decoded["wall_seconds"] * 2**20))
        items = measure("batch_reconstruction", lambda: [shard.item(index) for _, _, index in rows])
        packed = stages["batch_reconstruction"]
        packed.update(positions=len(items), positions_per_second=len(items) / packed["wall_seconds"])
        for (stage, slot, _), item in zip(rows, items):
            batches[stage][slot] = item
        preparation.append(dict(shard=path.name, **stages))
        del shard
    for stage, batch in batches.items():
        results[stage]["throughput"] = batch_throughput(model, batch, native.DeepSetsPolicyValueModel,
                                                      args.repeats, native.np)
        packed, rss = measured_memory(model._forward, [(item.state, item.actions) for item in batch])
        results[stage]["forward_memory"] = rss
        del packed
        if args.lines:
            results[stage]["lines"] = time_lines(lambda: model.train_batch(batch), methods)
    if not results:
        raise ValueError(f"No training positions in {args.data}")
    write_report(args.output, dict(data=str(args.data), checkpoint=str(args.checkpoint), seed=args.seed,
                                   threads=args.threads, batch_size=args.batch_size, preparation=preparation, batches=results))


def dataset_profile(args):
    _, native, semantics = archived_inputs(args)
    from fit_profile import measured_memory
    from fitting_dataset_report import inspect_dataset

    splits = inspect_dataset(args.data, native, semantics, args.shards_per_split, args.seed, measured_memory)
    write_report(args.output, dict(data=str(args.data), sample_seed=args.seed, shards_per_split=args.shards_per_split,
                                   splits=splits))


def shard_sizes(directory):
    results = {}
    for split in ("train", "validation"):
        sizes, files = [], []
        for path in sorted(directory.glob(f"{split}-*.npz")):
            with ZipFile(path) as archive:
                sizes.append(sum(member.file_size for member in archive.infolist()))
            files.append(path.stat().st_size)
        if sizes:
            results[split] = dict(shards=len(files), file_bytes=sum(files), decoded_npy_bytes=sum(sizes),
                                  median_decoded_shard_bytes=median(sizes), max_decoded_shard_bytes=max(sizes))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    series = commands.add_parser("sweep", help="run full fitting in each fresh process")
    series.add_argument("--sweep", choices=("single", "threads", "batches"), default="single")
    series.add_argument("--fit-kernels", choices=("reference", "semantic", "arrays", "combined"), default="reference")
    series.add_argument("--shard-cache-mib", type=positive_int, default=0)
    comparison = commands.add_parser("matrix", help="compare dense and dictionary lanes with matched epoch order")
    comparison.add_argument("--encoded-data", type=Path, required=True)
    comparison.add_argument("--encoded-replay-data", type=Path, action="append", default=[])
    comparison.add_argument("--cache-mib", type=positive_int, nargs="+", default=[])
    comparison.add_argument("--require-parity", action="store_true", help="fail if epoch weights or validation metrics diverge")
    for command in (series, comparison):
        command.add_argument("--epochs", type=positive_int, default=1)
        command.add_argument("--mix-shards", type=int, choices=range(1, 9), default=4)
        command.add_argument("--replay-data", type=Path, action="append", default=[])
        command.add_argument("--replay-capacity", type=positive_int, help="fit the same sampled training rows in every lane")
    detail = commands.add_parser("probe", help="trace individual NumPy operations on archived batches")
    detail.add_argument("--scan-shards", type=positive_int, default=12)
    detail.add_argument("--repeats", type=positive_int, default=3)
    detail.add_argument("--lines", action=argparse.BooleanOptionalAction, default=True,
                        help="also trace individual source lines in a separate update")
    for command in (series, comparison, detail):
        for name in ("library", "data", "checkpoint", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--seed", type=positive_int, default=71)
        command.add_argument("--threads", type=positive_int, default=1)
        command.add_argument("--batch-size", type=positive_int, default=64)
    size = commands.add_parser("shard-sizes", help="read archive headers to estimate decoded data sizes")
    size.add_argument("--data", type=Path, action="append", required=True)
    dataset = commands.add_parser("dataset-profile", help="inspect per-array sizes and sample decoded shard structure")
    for name in ("library", "data", "output"):
        dataset.add_argument(f"--{name}", type=Path, required=True)
    dataset.add_argument("--shards-per-split", type=positive_int, default=2)
    dataset.add_argument("--seed", type=positive_int, default=71)
    dataset.add_argument("--threads", type=positive_int, default=1)
    args = parser.parse_args()
    if args.command == "sweep":
        sweep(args)
    elif args.command == "matrix":
        matrix(args)
    elif args.command == "probe":
        probe(args)
    elif args.command == "dataset-profile":
        dataset_profile(args)
    else:
        print(json.dumps({str(path): shard_sizes(path) for path in args.data}, indent=2))


if __name__ == "__main__":
    main()
