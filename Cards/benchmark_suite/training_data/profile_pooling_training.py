"""Profile the same validation positions before and during a tactical model fit."""

import argparse
from collections import defaultdict
from copy import copy
from itertools import combinations
import json
from pathlib import Path

from profile_schema_latents import STAGES, correlation, effective_rank
from validation_cost import native


np = native.np
QUANTILES = (.5, .9, .99)


def describe(features, pre, activations):
    if not len(features):
        return None
    return dict(rows=len(features), input_l1=float(np.abs(features).sum(axis=1).mean()),
                input_l2=float(np.linalg.norm(features, axis=1).mean()),
                input_max_abs=float(np.abs(features).max()), input_mean=float(features.mean()),
                input_std=float(features.std()), input_abs_quantiles=np.quantile(np.abs(features), QUANTILES).tolist(),
                pre_mean=float(pre.mean()), pre_std=float(pre.std()),
                pre_abs_quantiles=np.quantile(np.abs(pre), QUANTILES).tolist(),
                activation_mean=float(activations.mean()), activation_std=float(activations.std()),
                saturated=float(np.mean(np.abs(activations) >= .99)))


def per_position(model, samples):
    data = model._forward([(item.state, item.actions) for item in samples])
    weights = model.weights
    h = model.hidden
    boundaries = (0, model.global_size, model.global_size + model.groups * h,
                  model.global_size + model.groups * (h + 1), data["Xs"].shape[1] - 1, data["Xs"].shape[1])
    state_components = {
        name: (data["Xs"][:, first:last], data["Xs"][:, first:last] @ weights["ws"][first:last])
        for name, first, last in zip(("globals", "entity_groups", "group_counts", "relation_pool", "relation_count"),
                                     boundaries, boundaries[1:])
    }
    args = data["aowners"][data["gowners"]]
    bundle_owners = np.empty(len(data["pooled_sem"]), dtype=np.int64)
    bundle_owners[data["ebundles"]] = data["egroups"] // model.groups
    bundle_owners[data["abundles"]] = data["aowners"]
    bundle_owners[data["gbundles"]] = args
    children = data["argument_aux"][2] @ weights["wtree"]
    layers = (
        ("sem", data["Xsem"], data["hsem"], bundle_owners[data["semowners"]], 0.),
        ("entity", data["Xe"], data["he"], data["egroups"] // model.groups, 0.),
        ("relation", data["Xr"], data["hr"], data["rowners"], 0.),
        ("argument", data["Xg"], data["hg"], args, children),
        ("a", data["Xa"], data["ha"], data["aowners"], 0.),
        ("s", data["Xs"], data["hs"], np.arange(len(samples)), 0.),
    )
    projections = [(name, inputs, inputs @ weights[f"w{name}"] + weights[f"b{name}"] + extra, outputs, owners)
                   for name, inputs, outputs, owners, extra in layers]
    pooled_components = {
        "semantic_bundles": (data["pooled_sem"], bundle_owners, np.bincount(data["semowners"], minlength=len(bundle_owners))),
        "argument_children": (data["argument_aux"][2], args,
                              np.bincount(data["argument_aux"][0][data["argument_aux"][0] >= 0], minlength=len(args))),
        "action_argument_roots": (data["Xa"][:, -h:], data["aowners"],
                                  np.bincount(data["gowners"][data["argument_roots"]], minlength=len(data["ha"]))),
    }
    for index, item in enumerate(samples):
        layer_stats = {}
        for name, inputs, pre, outputs, owners in projections:
            scope = owners == index
            layer_stats[name] = describe(inputs[scope], pre[scope], outputs[scope])
        value_pre = float(data["hs"][index] @ weights["wv"] + weights["bv"][0])
        layer_stats["value"] = describe(data["hs"][index:index + 1], np.array([[value_pre]]),
                                         data["values"][index:index + 1, None])
        components = {name: dict(count=len(item.state.relations) if name.startswith("relation") else len(item.state.entities),
                                 l2=float(np.linalg.norm(inputs[index])), pre_l2=float(np.linalg.norm(pre[index])),
                                 max_abs=float(np.abs(inputs[index]).max()))
                      for name, (inputs, pre) in state_components.items()}
        for name, (values, owners, totals) in pooled_components.items():
            present = owners == index
            if present.any():
                components[name] = dict(count=float(totals[present].mean()),
                                        l2=float(np.linalg.norm(values[present], axis=1).mean()),
                                        max_abs=float(np.abs(values[present]).max()))
        logits = data["logits"][data["aowners"] == index]
        logp = logits - logits.max()
        logp -= np.log(np.exp(logp).sum())
        yield dict(layers=layer_stats, pools=components, latent=data["hs"][index], value=data["values"][index],
                   terminal=item.terminal, entropy=float(-np.dot(np.exp(logp), logp)))


def summarize(rows):
    layers = defaultdict(list)
    pools = defaultdict(list)
    for row in rows:
        for name, stats in row["layers"].items():
            if stats is not None:
                layers[name].append(stats)
        for name, stats in row["pools"].items():
            pools[name].append(stats)

    def average(records):
        return {key: np.mean([row[key] for row in records], axis=0).tolist() for key in records[0]}

    latent = np.stack([r["latent"] for r in rows])
    values, outcomes = (np.array([r[field] for r in rows]) for field in ("value", "terminal"))
    terminal = np.isin(outcomes, (-1, 0, 1))
    variance = latent.var(axis=0)
    return dict(positions=len(rows), layers={name: average(records) for name, records in layers.items()},
                pools={name: dict(average(records), norm_vs_size=correlation([r["l2"] for r in records],
                                                                            [r["count"] for r in records]))
                       for name, records in pools.items()},
                latent_effective_rank=effective_rank(latent), latent_dimension_variance=variance.tolist(),
                pairwise_embedding_rms_distance=float(np.sqrt(2 * len(rows) * variance.sum() / (len(rows) - 1))) if len(rows) > 1 else None,
                value_prediction_variance=float(values.var()),
                terminal_positions=int(terminal.sum()),
                brier=float(np.mean(((values[terminal] - outcomes[terminal]) / 2) ** 2)) if terminal.any() else None,
                policy_entropy=float(np.mean([r["entropy"] for r in rows])))


def objective_gradients(path, batch, transition_weight):
    if not batch:
        return {}
    base = native.PolicyValueModel.load(path)
    model = native.TransitionPolicyValueModel(hidden=base.hidden, seed=0, transition_weight=0,
                                               relation_pooling=native.checkpoint_pooling(path),
                                               mean_entity_groups=native.checkpoint_mean_entity_groups(path),
                                               value_objective=native.checkpoint_value_objective(path),
                                               stack_context=native.checkpoint_stack_context(path))
    model.resume(base, path)
    gradient = {}
    for objective in ("policy", "value", "transition"):
        items = [copy(item) for item in batch]
        if objective != "policy":
            for item in items:
                item.policy_weight = 0.
        model.transition_weight = transition_weight if objective == "transition" else 0.
        _, gradient[objective] = model.loss_gradients(items, weight_decay=0., value_weight=float(objective == "value"))
    shared = ("wsem", "wentity", "wrelation", "wargument", "wtree", "wa", "ws")
    combined = {head: np.concatenate([gradient[head][key].ravel() for key in shared]) for head in gradient}
    norms = {head: float(np.linalg.norm(vector)) for head, vector in combined.items()}
    return dict(positions=len(batch), transition_positions=sum(item.transition is not None for item in batch),
                weight_norms={key: float(np.linalg.norm(value)) for key, value in model.weights.items()},
                per_parameter={head: {key: float(np.linalg.norm(value)) for key, value in entries.items()}
                               for head, entries in gradient.items()}, shared_norms=norms,
                shared_cosine={f"{a}/{b}": float(np.dot(combined[a], combined[b]) / (norms[a] * norms[b]))
                               if norms[a] and norms[b] else None for a, b in combinations(gradient, 2)})


def validation_chunks(data, semantics, schema, per_shard):
    for path in sorted(data.glob("validation-*.npz")):
        shard = native.Shard(path, semantics, schema=schema)
        matchup = path.stem.rsplit("-", 1)[0].removeprefix("validation-")
        count = min(len(shard), per_shard or len(shard))
        indexes = np.linspace(0, len(shard) - 1, count, dtype=int)
        for start in range(0, count, 16):
            samples = []
            for index in indexes[start:start + 16]:
                turn = shard.data["turn"][index]
                stage = STAGES[0 if turn <= 8 else 1 if turn < 30 else 2]
                samples.append((stage, matchup, int(shard.data["decision"][index]), shard.item(index)))
            yield samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset-library", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transition-weight", type=float, default=.25)
    parser.add_argument("--gradient-positions", type=native.count_arg, default=16)
    parser.add_argument("--max-positions-per-shard", type=native.count_arg, help="evenly sample a quicker diagnostic subset")
    args = parser.parse_args()
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if native.digest(args.dataset_library) != manifest["native"]:
        parser.error("Use the original library that produced the validation features")
    schema = manifest["schema"]
    semantics = native.semantic_bundles(native.bind(args.dataset_library.resolve(strict=True)))
    if args.output.exists() or len(set(args.checkpoint)) != len(args.checkpoint):
        parser.error("Choose a new output file and distinct checkpoint paths")
    models = {}
    groups = {}
    for path in args.checkpoint:
        model = native.load_training_model(path)
        if native.checkpoint_schema(path, model) != schema:
            parser.error(f"{path} does not match the dataset schema")
        models[path], groups[path] = model, defaultdict(list)
    positions = 0
    gradient_batch = []
    for chunk in validation_chunks(args.data, semantics, schema, args.max_positions_per_shard):
        samples = [sample[-1] for sample in chunk]
        labeled = [item for item in samples if item.transition is not None]
        gradient_batch.extend(labeled[:args.gradient_positions - len(gradient_batch)])
        positions += len(samples)
        for path, model in models.items():
            for (stage, matchup, decision, _), row in zip(chunk, per_position(model, samples)):
                for key in ("all", f"stage/{stage}", f"matchup/{matchup}", f"decision/{decision}"):
                    groups[path][key].append(row)
    if not positions:
        parser.error("No validation positions")
    results = {}
    for path, grouped in groups.items():
        results[str(path)] = dict(pooling=native.checkpoint_pooling(path), mean_entity_groups=native.checkpoint_mean_entity_groups(path),
                                  slices={key: summarize(rows) for key, rows in grouped.items()},
                                  gradients=objective_gradients(path, gradient_batch, args.transition_weight))
        print(f"Profiled {path}", flush=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
