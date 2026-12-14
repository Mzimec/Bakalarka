"""Fit only the scalar value head and benchmark it against the fixed prior with material leaves."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from benchmark_fitting import archived_inputs, positive_int, set_threads, write_report
from compare_fitting_kernels import pick_batches
from learning_curve import EVALUATOR, budget_options, read


HEAD = ("wv", "bv")


def gradient_probe(args, native, semantics, model):
    np = native.np
    model.configure_fitting("combined", semantics)
    scores, shards = {}, {}
    shared = ("wsem", "bsem", "wentity", "bentity", "wrelation", "brelation", "ws", "bs")
    for band, rows in pick_batches(args, native).items():
        for path, _, _ in rows:
            if path not in shards:
                shards[path] = native.Shard(path, semantics, schema=5)
        batch = native.from_shards([(shards[path], index) for path, index, _ in rows], model.groups)
        _, policy = model.loss_gradients(batch, weight_decay=0, value_weight=0)
        value_batch = native.FittingBatch(batch.features, [target._replace(policy_weight=0.) for target in batch])
        _, value = model.loss_gradients(value_batch, weight_decay=0)
        left, right = (np.concatenate([grads[key].ravel() for key in shared]) for grads in (policy, value))
        pn, vn = float(np.linalg.norm(left)), float(np.linalg.norm(right))
        scores[band] = dict(positions=len(batch), policy_positions=sum(target.policy_weight > 0 for target in batch),
                            value_positions=sum(target.value_weight > 0 for target in batch),
                            policy_norm=pn, value_norm=vn, shared_cosine=float(left @ right / (pn * vn)) if pn and vn else None)
    args.output.mkdir(parents=True, exist_ok=False)
    write_report(args.output / "summary.json", dict(seed=args.seed, checkpoint_sha256=native.digest(args.checkpoint),
                                                     parameters=shared, scores=scores))


def archive_rows(args, native, semantics, model, directories, split):
    np = native.np
    paths = [path for directory in directories for path in sorted(directory.glob(f"{split}-*.npz"))]
    selected = native.fair_replay_rows(paths, args.capacity, args.seed) if split == "train" and args.capacity else None
    states, outcomes, phases, matchups = [], [], [], []
    parity_batch = None
    for index, path in enumerate(paths):
        if selected is not None and index not in selected:
            continue
        shard = native.Shard(path, semantics, schema=5)
        rows = np.asarray(selected[index]) if selected is not None else np.arange(len(shard))
        if "value_weight" in shard.data:
            rows = rows[shard.data["value_weight"][rows] > 0]
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start:start + args.batch_size]
            batch = native.from_shards([(shard, i) for i in batch_rows], model.groups)
            if split == "validation" and parity_batch is None and len(batch.features["actions"]):
                parity_batch = [shard.item(i) for i in batch_rows[:16]]
            features = batch.features.copy()
            for name in ("actions", "arguments", "asource", "aowners", "abundles", "gowners", "gsource", "gtarget", "gbundles", "parents"):
                features[name] = features[name][:0]
            features["counts"] = np.zeros_like(features["counts"])
            states.append(model._forward(features)["hs"])
            outcomes.append(shard.data["outcome"][batch_rows])
            if split == "validation":
                phases.extend(np.digitize(shard.data["turn"][batch_rows], [11, 26]))
                matchups.extend([path.stem.rsplit("-", 1)[0].removeprefix("validation-")] * len(batch_rows))
    if not states:
        raise ValueError(f"No usable positions in the {split} split")
    return np.concatenate(states), np.concatenate(outcomes), np.asarray(phases), np.asarray(matchups), parity_batch


def value_loss(np, model, arrays, weight_decay, value_weight):
    state, target = arrays
    value = np.tanh(state @ model.weights["wv"] + model.weights["bv"][0])
    error = value - target
    grad = 2 * value_weight / len(state) * error * (1 - value ** 2)
    penalty = weight_decay * (model.weights["wv"] ** 2).sum() / 2
    mse = (error ** 2).mean()
    return dict(value_loss=float(mse), loss=float(value_weight * mse + penalty)), {
        "wv": state.T @ grad + weight_decay * model.weights["wv"], "bv": np.asarray([grad.sum()])}


def diagnostics(np, values, truth, phases, matchups):
    def summary(mask):
        estimates, actual = values[mask], truth[mask]
        return dict(positions=len(actual), terminal_mse=float(np.mean((estimates - actual) ** 2)),
                    predicted_score=float(np.mean((estimates + 1) / 2)), observed_score=float(np.mean((actual + 1) / 2)))

    counts = np.minimum(9, np.asarray((values + 1) * 5, dtype=int))
    return dict(**summary(np.ones(len(values), dtype=bool)),
                saturated=float(np.mean(np.abs(values) >= .99)),
                calibration={str(i): summary(counts == i) for i in np.unique(counts)},
                by_stage={label: summary(phases == i) for i, label in enumerate(("turns-1-10", "turns-11-25", "turns-26+"))
                          if np.any(phases == i)},
                by_matchup={name: summary(matchups == name) for name in np.unique(matchups)},
                by_outcome={str(value): summary(truth == value) for value in np.unique(truth)})


def arena(args, model):
    common = [sys.executable, "-B", str(EVALUATOR), "--library", str(args.library), "--model", str(model),
              "--baseline-model", str(args.model), "--baseline-head-ablation", "prior", *budget_options("128"),
              "--worlds", "4", "--depth", "12", "--turn-limit", "50", "--decision-limit", "8000",
              "--pairs-per-matchup", str(args.arena_pairs), "--seed", str(args.arena_seed), "--jobs", str(args.jobs)]
    with (args.output / "arena.log").open("x", encoding="utf-8") as log:
        subprocess.run([*common, "--output", str(args.output / "arena")], stdout=log, stderr=subprocess.STDOUT,
                       env=set_threads(os.environ.copy(), 1), check=True)
    return read(args.output / "arena/summary.json")


def run(args):
    manifest, native, semantics = archived_inputs(args)
    np = native.np
    model = native.load_training_model(args.checkpoint)
    if (manifest["schema"] != 5 or native.checkpoint_schema(args.checkpoint, model) != 5
            or model.value_objective != "mse" or model.stack_context != manifest.get("stack_context", "none")):
        raise ValueError("The experiment requires a matching Schema 5 MSE checkpoint and archive")
    if args.gradient_probe:
        gradient_probe(args, native, semantics, model)
        return
    replay = [args.data, *args.replay_data]
    identity_fields = ("native", "schema", "stack_context", "feature_flags", "open_lists", "mask_cutoffs")
    for directory in args.replay_data:
        item = read(directory / "dataset.json")
        if any(item.get(key) != manifest.get(key) for key in identity_fields):
            raise ValueError(f"Replay archive has incompatible features: {directory}")
    args.output.mkdir(parents=True, exist_ok=False)
    flags = manifest["feature_flags"] | 1
    reexport = args.output / "initial.pv"
    native.export_tactical(model, reexport, flags, 5)
    if native.digest(reexport) != native.digest(args.model):
        raise ValueError("The warm-start optimizer and archived reference model describe different weights")
    original = {key: value.copy() for key, value in model.weights.items()}
    model.configure_fitting("combined", semantics)
    started = perf_counter()
    states, labels, *_ = archive_rows(args, native, semantics, model, replay, "train")
    val_states, truth, phases, matchups, parity_batch = archive_rows(args, native, semantics, model, [args.data], "validation")
    if parity_batch is None:
        raise ValueError("A validation action menu is required to verify policy parity")
    parity_items = [(example.state, example.actions) for example in parity_batch]
    model.configure_fitting("reference", semantics)
    expected_logits = model._forward(parity_items)["logits"]
    packing_seconds = perf_counter() - started

    def score():
        return diagnostics(np, np.tanh(val_states @ model.weights["wv"] + model.weights["bv"][0]), truth, phases, matchups)

    history = [score()]
    best = history[0]["terminal_mse"]
    best_epoch = 0
    checkpoint = args.output / "checkpoint.npz"
    native.atomic_bytes(checkpoint, native.training_checkpoint(model, 5))
    def head_gradients(batch, *, weight_decay, value_weight):
        return value_loss(np, model, batch, weight_decay, value_weight)

    model.loss_gradients = head_gradients
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(states))
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            model.train_batch((states[batch], labels[batch]), learning_rate=args.learning_rate)
        result = score()
        history.append(result)
        if result["terminal_mse"] < best:
            best, best_epoch = result["terminal_mse"], epoch
            native.atomic_bytes(checkpoint, native.training_checkpoint(model, 5))
        native.atomic_json(args.output / "validation.json", history)
        print(f"Epoch {epoch}: terminal validation MSE {result['terminal_mse']:.6f}", flush=True)
    selected = native.load_training_model(checkpoint)
    for key in original:
        if key not in HEAD:
            np.testing.assert_array_equal(selected.weights[key], original[key])
    features = selected._forward(parity_items)
    np.testing.assert_array_equal(features["logits"], expected_logits)
    export = args.output / "candidate.pv"
    native.export_tactical(selected, export, flags, 5)
    dll = native.bind(args.library)
    handle = native.load_model(dll, export)
    try:
        native_values = native.predict_tactical_export(dll, handle, selected, features)
        for key in ("values", "logits"):
            np.testing.assert_allclose(native_values[key], features[key], atol=1e-10, rtol=1e-10)
    finally:
        dll.cards_pooled_model_destroy(handle)
    report = dict(train_positions=len(states), validation_positions=len(truth), packing_seconds=packing_seconds,
                  fit_wall_seconds=perf_counter() - started, selected_epoch=best_epoch, validation=history,
                  original_model_sha256=native.digest(args.model), selected_model_sha256=native.digest(export))
    write_report(args.output / "fit-summary.json", report)
    if args.arena_pairs:
        report["arena"] = arena(args, export)
    write_report(args.output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 71), ("threads", 4), ("batch-size", 64), ("epochs", 8), ("jobs", 8), ("arena-seed", 3480021400)):
        parser.add_argument(f"--{name}", type=positive_int, default=default)
    parser.add_argument("--replay-data", type=Path, action="append", default=[])
    parser.add_argument("--model", type=Path, help="original native export for the frozen value arena")
    parser.add_argument("--gradient-probe", action="store_true", help="compare policy and value gradient directions without fitting")
    parser.add_argument("--scan-shards", type=positive_int, default=12)
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=.00025)
    parser.add_argument("--arena-pairs", type=int, default=0)
    args = parser.parse_args()
    if args.capacity < 0 or args.arena_pairs < 0:
        parser.error("capacity and arena pairs must be nonnegative")
    if not args.gradient_probe and not args.model:
        parser.error("A native --model is required to verify the frozen prior")
    run(args)


if __name__ == "__main__":
    main()
