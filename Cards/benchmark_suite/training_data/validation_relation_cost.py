"""Time the dense native forward pass with fewer edges on archived validation positions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import process_time_ns

from validation_cost import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve()
    config = json.loads((root / "generation-001/data/dataset.json").read_text(encoding="utf-8"))
    run = json.loads((root / "state.json").read_text(encoding="utf-8"))
    library = Path(run["options"]["library"])
    weights = Path(run["options"]["initial"]["weights"])
    if (native.digest(library) != config["native"]
            or native.digest(weights) != run["options"]["initial"]["weights_sha256"]):
        raise ValueError("The engine or initial weights differ from the collection")
    if native.checkpoint_pooling(weights) != "sum" or native.checkpoint_mean_entity_groups(weights):
        raise ValueError("This historical relation-pruning benchmark uses sum pooling. Use benchmark_pooling_inference.py to compare pooling modes.")
    semantics = native.semantic_bundles(native.bind(library))
    model = native.PolicyValueModel.load(weights)
    model._native_library = str(library)
    results = {}
    for filename, turns in (("game-00.npz", range(19, 25)), ("game-06.npz", range(38, 43))):
        shard = native.Shard(root / "validation-recovery" / filename, semantics, schema=4)
        positions = []
        for i, turn in enumerate(shard.data["turn"]):
            if turn not in turns:
                continue
            item = shard.item(i)
            state = item.state
            reduced = replace(state, relations=state.relations[::4])
            conditions = (("full", state), ("quarter", reduced))
            timings = {name: [] for name, _ in conditions}
            for _, features in conditions:
                model.predict_batch([(features, item.actions)])
            for step in range(8):
                for name, features in conditions if step % 2 == 0 else reversed(conditions):
                    started = process_time_ns()
                    for _ in range(4):
                        model.predict_batch([(features, item.actions)])
                    timings[name].append((process_time_ns() - started) / 4e6)
            positions.append(dict(turn=int(turn), entities=len(state.entities), relations=len(state.relations),
                                  full_cpu_ms=median(timings["full"]), quarter_cpu_ms=median(timings["quarter"])))
        results[filename] = positions
        print(filename, {field: round(median(row[field] for row in positions), 2)
                         for field in ("entities", "relations", "full_cpu_ms", "quarter_cpu_ms")}, flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()
