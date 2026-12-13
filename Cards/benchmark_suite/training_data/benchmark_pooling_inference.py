"""Time loaded native pooling modes on the same packed feature rows."""

import argparse
import ctypes as c
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import process_time_ns

from validation_cost import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "dataset-library", "library", "checkpoint", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--rounds", type=native.count_arg, default=13)
    args = parser.parse_args()
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if native.digest(args.dataset_library) != manifest["native"]:
        parser.error("Use the original library that produced the validation features")
    semantics = native.semantic_bundles(native.bind(args.dataset_library.resolve(strict=True)))
    schema = manifest["schema"]
    model = native.PolicyValueModel.load(args.checkpoint)
    if native.checkpoint_schema(args.checkpoint, model) != schema or schema not in native.TACTICAL_SCHEMAS:
        parser.error("Checkpoint and dataset must have the same tactical feature schema")
    items = []
    for path in sorted(args.data.glob("validation-*.npz")):
        shard = native.Shard(path, semantics, schema=schema)
        if len(shard):
            item = shard.item(len(shard) // 2)
            items.append((item.state, item.actions))
    data = model._forward(items)
    batch, feature_rows = native.pack_tactical_batch(model, data)
    logits, values = (native.np.empty_like(data[key]).ctypes.data_as(native.DOUBLE) for key in ("logits", "values"))
    dll = native.bind(args.library.resolve(strict=True))
    predict = dll.cards_native_model_predict_features
    predict.argtypes = (c.c_void_p, c.POINTER(native._Batch), native.DOUBLE, native.DOUBLE)
    predict.restype = c.c_bool
    modes = (*((name, False) for name in native.RELATION_POOLING), ("mean", True))
    results, handles = {}, {}
    with TemporaryDirectory(dir=args.output.resolve().parent) as temporary:
        try:
            for mode in modes:
                pooling, model.mean_entity_groups = mode
                path = Path(temporary) / "probe.pv"
                native.export_tactical(model, path, manifest["feature_flags"] | 1, schema, pooling)
                handles[mode] = native.load_model(dll, path, (schema,))
                path.unlink()
                if not predict(handles[mode], c.byref(batch), logits, values):
                    raise RuntimeError(f"Native packed inference rejected {mode}")
                results[mode] = []
            for round_index in range(args.rounds):
                offset = round_index % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    start = process_time_ns()
                    for _ in range(40):
                        if not predict(handles[mode], c.byref(batch), logits, values):
                            raise RuntimeError(f"Native packed inference rejected {mode}")
                    results[mode].append((process_time_ns() - start) / 40e6)
        finally:
            for model_handle in handles.values():
                dll.cards_pooled_model_destroy(model_handle)
    report = dict(positions=batch.states.count, relation_rows=batch.relations.count, action_rows=batch.actions.count,
                  cpu_ms_per_batch={f"{mode[0]}+mean-groups" if mode[1] else mode[0]:
                                    dict(median=median(times), samples=times) for mode, times in results.items()})
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
