"""Compare NumPy fitting kernels on identical staged batches and optimizer steps."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from benchmark_fitting import archived_inputs, positive_int, write_report
from fitting_batch_report import BatchClock, scoped_forward


KERNELS = ("reference", "semantic", "arrays", "combined")


def pick_batches(args, native):
    paths = sorted(args.data.glob("train-*.npz"))
    rng = native.np.random.default_rng(args.seed)
    buckets = defaultdict(list)
    for i in rng.permutation(len(paths))[:args.scan_shards]:
        path = paths[i]
        with native.np.load(path, allow_pickle=False) as archive:
            turns = archive["turn"]
            relations = native.np.diff(archive["relations_offsets"]) if len(turns) else ()
        for i, (turn, count) in enumerate(zip(turns, relations)):
            stage = "early" if turn <= 10 else "middle" if turn <= 25 else "late"
            buckets[stage].append((path, i, int(count)))
    batches = {}
    for stage, rows in sorted(buckets.items()):
        best = (sorted(rows, key=lambda row: -row[2]) if stage == "late" else
                [rows[i] for i in rng.permutation(len(rows))])
        batches[stage] = best[:args.batch_size]
    return batches


def fit_stage(model, prepare, repeats, native, clock, label, check):
    batch = prepare()
    before = model._forward(native.batch_inputs(batch))
    for field in ("logits", "values"):
        check(f"{label}.{field}", before[field])
    projected_semantic_rows = len(before["Xsem"])
    del before
    _, grads = model.loss_gradients(batch)
    for name, value in grads.items():
        check(f"{label}.grad.{name}", value)
    del batch, grads
    clock.times.clear()
    for _ in range(repeats):
        batch = prepare()
        with clock.scope("update"):
            model.train_batch(batch)
        del batch
    for kind in ("weights", "first", "second"):
        for name, value in getattr(model, kind).items():
            check(f"{label}.{kind}.{name}", value)
    times = {key: value[0] for key, value in clock.times.items()}
    feature_packing = sum(times.get(key, 0) for key in ("packing", "dense_copies", "pack_objects", "pack_semantics"))
    backprop = times["loss"] - times["forward"]
    return dict(projected_semantic_rows=projected_semantic_rows,
        seconds={key: ns / 1e9 for key, ns in dict(batch_construction=times["batch"], feature_packing=feature_packing,
                   forward=times["forward"] - feature_packing, loss_and_backward=backprop,
                   optimizer=times["update"] - times["loss"], complete=times["batch"] + times["update"]).items()})


def lane(args):
    manifest, native, bundles = archived_inputs(args)
    from fit_profile import peak_rss_bytes

    batches = pick_batches(args, native)
    if not batches:
        raise ValueError("No archived training rows")
    shards = {}
    model = native.load_training_model(args.checkpoint)
    if (native.checkpoint_schema(args.checkpoint, model) != manifest["schema"]
            or model.stack_context != manifest.get("stack_context", "none")):
        raise ValueError("Checkpoint feature configuration differs from the dataset")
    clock = BatchClock()

    def measure(label, function, /, *args, **kwargs):
        with clock.scope(label):
            return function(*args, **kwargs)

    mode = args.worker
    model.configure_fitting(mode, bundles, measure)
    if mode == "reference":
        base = native.DeepSetsPolicyValueModel
        base._forward = scoped_forward(base._forward, clock.scope)
    model._forward = clock.wrap("forward", model._forward)
    model.loss_gradients = clock.wrap("loss", model.loss_gradients)
    parity = args.output / "reference.npz"
    reference = {} if mode == "reference" else native.np.load(parity, allow_pickle=False)
    max_error = 0.

    def check(key, value):
        nonlocal max_error
        if mode == "reference":
            reference[key] = value.copy()
        else:
            expected = reference[key]
            max_error = max(max_error, float(native.np.max(native.np.abs(expected - value), initial=0.)))
            native.np.testing.assert_allclose(value, expected, rtol=2e-8, atol=2e-10, err_msg=key)

    results = {}
    for stage, chosen in batches.items():
        for path, _, _ in chosen:
            if path not in shards:
                shards[path] = native.Shard(path, bundles, schema=manifest["schema"])
        rows = [(shards[path], index) for path, index, _ in chosen]

        def prepare():
            with clock.scope("batch"):
                if mode in ("arrays", "combined"):
                    return native.from_shards(rows, model.groups)
                return [shard.item(index) for shard, index in rows]

        report = fit_stage(model, prepare, args.repeats, native, clock, stage, check)
        seconds = report["seconds"]["complete"]
        results[stage] = dict(positions=len(rows), relations=sum(count for _, _, count in chosen),
                              positions_per_second=len(rows) * args.repeats / seconds, **report)
    if mode == "reference":
        native.np.savez(parity, **reference)
    else:
        reference.close()
    write_report(args.output / f"{mode}.json", dict(mode=mode, seed=args.seed, repeats=args.repeats, threads=args.threads,
                                                  batches=results, max_absolute_parity_error=max_error,
                                                  process_peak_rss_bytes=peak_rss_bytes()))


def compare_static_projection(np, inputs, width, weights, gradient, repeats):
    """Test the affine split with row IDs supplied and charge discovery separately."""
    starts = perf_counter_ns()
    static = np.ascontiguousarray(inputs[:, :width])
    keys = static.view((np.void, width * static.itemsize)).ravel()
    _, selected, inverse = np.unique(keys, return_index=True, return_inverse=True)
    unique = static[selected]
    dynamic = np.ascontiguousarray(inputs[:, width:])
    static_weights, dynamic_weights = weights[:width], weights[width:]
    index_seconds = (perf_counter_ns() - starts) / 1e9

    def split_forward():
        return (unique @ static_weights)[inverse] + dynamic @ dynamic_weights

    def split_gradient():
        pooled = np.zeros((len(unique), gradient.shape[1]))
        np.add.at(pooled, inverse, gradient)
        return np.concatenate((unique.T @ pooled, dynamic.T @ gradient))

    forward = (lambda: inputs @ weights, split_forward)
    backward = (lambda: inputs.T @ gradient, split_gradient)
    for pair in (forward, backward):
        np.testing.assert_allclose(pair[0](), pair[1](), rtol=2e-8, atol=2e-10)
    results = dict(rows=len(inputs), distinct_static_rows=len(unique), index_build_seconds=index_seconds)
    for label, (dense, split) in (("forward", forward), ("weight_gradient", backward)):
        times = [0, 0]
        for rep in range(repeats):
            for index in ((1, 0) if rep % 2 else (0, 1)):
                started = perf_counter_ns()
                (dense, split)[index]()
                times[index] += perf_counter_ns() - started
        results[label] = dict(dense_seconds=times[0] / 1e9 / repeats, factored_seconds=times[1] / 1e9 / repeats,
                              speedup=times[0] / times[1])
    return results


def static_study(args):
    manifest, native, bundles = archived_inputs(args)
    model = native.load_training_model(args.checkpoint)
    model.configure_fitting("combined", bundles)
    batches = pick_batches(args, native)
    rng = native.np.random.default_rng(args.seed)
    reports = {}
    shards = {}
    for stage, chosen in batches.items():
        for path, _, _ in chosen:
            if path not in shards:
                shards[path] = native.Shard(path, bundles, schema=manifest["schema"])
        batch = native.from_shards([(shards[path], index) for path, index, _ in chosen], model.groups)
        projected = model._forward(batch.features)
        rows = {}
        for layer, key, width in (("entity", "Xe", model.entity_size), ("relation", "Xr", model.relation_size),
                                  ("argument", "Xg", model.argument_size)):
            features = projected[key]
            if len(features):
                gradient = rng.normal(size=(len(features), model.hidden))
                rows[layer] = compare_static_projection(native.np, features, width, model.weights["w" + layer],
                                                        gradient, args.repeats)
        reports[stage] = rows
    write_report(args.output, dict(data=str(args.data), repeats=args.repeats, threads=args.threads, batches=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 71), ("threads", 1), ("batch-size", 16), ("scan-shards", 3), ("repeats", 3)):
        parser.add_argument(f"--{name}", type=positive_int, default=default)
    parser.add_argument("--worker", choices=KERNELS, help=argparse.SUPPRESS)
    parser.add_argument("--static-study", action="store_true", help="compare static affine projections without fitting")
    args = parser.parse_args()
    if args.static_study:
        static_study(args)
        return
    if args.worker:
        lane(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for name in KERNELS:
        print(f"Comparing {name} kernels", flush=True)
        subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--worker", name], check=True, env=os.environ.copy())
        results.append(json.loads((args.output / f"{name}.json").read_text(encoding="utf-8")))
    write_report(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
