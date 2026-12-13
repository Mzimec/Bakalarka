"""Preprocess fitting shards losslessly or compare the three row encodings on a sample."""

import argparse
import json
from pathlib import Path
import tempfile

from benchmark_fitting import archived_inputs, positive_int, write_report


def convert(args):
    from fitting_storage import convert_dataset

    archived_inputs(args)
    report = convert_dataset(args.data, args.output, args.codec, verify=args.verify)
    print(json.dumps(report, indent=2))


def measure_shard(path, available, args, manifest, native, semantics):
    from fit_profile import measured_memory

    selected = None
    expected = None
    engine = native.np.random.default_rng(args.seed)
    outcomes = {}
    for codec, archive in available.items():
        shard, loading = measured_memory(native.Shard, archive, semantics, schema=manifest["schema"])
        payload = sum(row.nbytes for row in shard.data.values())
        if selected is None:
            selected = engine.permutation(len(shard))[:args.batch_size]
        rows = [(shard, i) for i in selected]
        model = native.load_training_model(args.checkpoint)
        model.configure_fitting("combined", semantics)
        phases = []
        for _ in range(args.repeats):
            batch, packing = measured_memory(native.from_shards, rows, model.groups)
            _, update = measured_memory(model.train_batch, batch)
            phases.append((packing["wall_seconds"], update["wall_seconds"]))
        state = (model.weights, model.first, model.second)
        if expected is None:
            expected = state
        else:
            for reference, observed in zip(expected, state):
                for key in reference:
                    native.np.testing.assert_array_equal(observed[key], reference[key])
        packed_seconds, update_seconds = map(sum, zip(*phases))
        outcomes[codec] = dict(file_bytes=archive.stat().st_size, decoded_payload_bytes=payload,
                              load=loading, pack_seconds=packed_seconds, update_seconds=update_seconds,
                              positions_per_second=len(selected) * args.repeats / (packed_seconds + update_seconds))
        del batch, rows, shard
    return dict(shard=path.name, positions=len(selected), measurements=outcomes)


def measure(args):
    from fit_profile import measured_memory
    from fitting_storage import CODECS, save_shard, source_arrays, stored_features

    manifest, native, semantics = archived_inputs(args)
    paths = sorted(args.data.glob(f"{args.split}-*.npz"))
    rng = native.np.random.default_rng(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for index in rng.permutation(len(paths))[:args.shards]:
        path = paths[index]
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            source = source_arrays(path)
            if not len(source["outcome"]):
                continue
            available, preprocess = {"dense": path}, {}
            for codec in CODECS:
                target = Path(temp) / (codec + ".npz")
                encoded, coding = measured_memory(stored_features, source, codec)
                _, serial = measured_memory(save_shard, target, encoded)
                preprocess[codec] = dict(encoding=coding, serialization=serial)
                available[codec] = target
                del encoded
            del source
            results.append(dict(measure_shard(path, available, args, manifest, native, semantics), preprocessing=preprocess))
    if not results:
        raise ValueError("No nonempty shards to measure")
    write_report(args.output, dict(data=str(args.data), split=args.split, threads=args.threads, seed=args.seed,
                                   repeats=args.repeats, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    conversion = commands.add_parser("convert")
    conversion.add_argument("--codec", choices=("csr", "dictionary", "sparse-dictionary"), required=True)
    conversion.add_argument("--verify", action="store_true", help="compare every encoded feature value by its float32 bits")
    benchmark = commands.add_parser("measure")
    benchmark.add_argument("--checkpoint", type=Path, required=True)
    benchmark.add_argument("--split", choices=("train", "validation"), default="train")
    for name, default in (("seed", 71), ("batch-size", 16), ("shards", 2), ("repeats", 3)):
        benchmark.add_argument(f"--{name}", type=positive_int, default=default)
    for command in (conversion, benchmark):
        for name in ("library", "data", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--threads", type=positive_int, default=1)
    args = parser.parse_args()
    # Load NumPy only after the benchmark's thread environment is set.
    from benchmark_fitting import set_threads, TOOLS
    import os
    import sys

    set_threads(os.environ, args.threads)
    sys.path.insert(0, str(TOOLS))
    if args.command == "convert":
        convert(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
