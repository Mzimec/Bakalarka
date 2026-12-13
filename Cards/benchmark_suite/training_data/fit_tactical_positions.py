"""Fit existing tactical fixtures to test learnability with policy, value or both heads."""

import argparse
from collections import defaultdict
import ctypes as c
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

from compare_bounded_positions import Result
from profile_schema_latents import correlation, ranks
from tactical_training_data import action_key, bind, menu, native, np, position, read_fixtures, successor


@dataclass(frozen=True)
class Sample:
    name: str
    category: str
    split: str
    example: native.Example
    # Successor targets use the next actor. This sign converts predictions back to the root actor.
    perspective: int = 1
    branch: tuple | None = None


def encode(model, handle, fixture, actions, semantics):
    buffer = (native._Action * len(actions))(*(native._Action(*action) for action in actions))
    data = native.encode_root(handle, c.byref(fixture.knowledge), buffer, extended=True, dtype=np.float64, model=model)
    if data is None:
        return None
    return native.unpack_features(data.pop("state").tolist(),
        {name: (tuple(map(tuple, values.tolist())), indexes.tolist()) for name, (values, indexes) in data.items()},
        semantics, True)


def load_samples(dll, features_model, fixtures, records):
    semantics = native.semantic_bundles(dll)
    samples, unsupported = [], []
    for name, row in records.items():
        if not row["reliable"]:
            continue
        fixture = fixtures[name]
        actions = tuple(map(tuple, row["actions"]))
        with position(dll, fixture) as handle:
            if actions != menu(dll, handle):
                raise ValueError(f"Recorded actions changed in {name}")
            encoded = encode(features_model, handle, fixture, actions, semantics)
        if encoded is None:
            unsupported.append(dict(fixture=name, branch=None))
            continue
        state, features = encoded
        p = np.array(row["policy"])
        refs = row["stronger_reference"] or row["reference"]
        value = mean(run["value"] for run in refs)
        root = native.Example(state, features, p, value, p, value)
        samples.append(Sample(name, row["category"], row["split"], root))
        for label in row["successors"]:
            if label["terminal"] or not label["reliable"]:
                continue
            action = tuple(label["action"])
            child, actor = successor(dll, fixture, action)
            if actor != label["next_actor"]:
                raise ValueError(f"Actor changed for successor of {name}")
            with position(dll, child) as handle:
                encoded = encode(features_model, handle, child, (), semantics)
            if encoded is None:
                unsupported.append(dict(fixture=name, branch=action))
                continue
            state, features = encoded
            sign = 1 if actor == row["actor"] else -1
            target = label["value"] * sign
            example = native.Example(state, features, np.empty(0), target, np.empty(0), target, policy_weight=0.)
            samples.append(Sample(name, row["category"], row["split"], example, sign, action))
    return samples, unsupported


def collision_report(samples, stack_context="none"):
    states, roots = defaultdict(list), defaultdict(list)
    action_conflicts, projection_conflicts = [], []
    for row in samples:
        example = row.example
        states[example.state].append(row)
        if row.branch is not None:
            continue
        roots[(example.state, example.actions)].append(row)
        resolver = projected_endpoints(example.state, stack_context)
        projections = [action_projection_inputs(example.state, action, resolver) for action in example.actions]
        for left, right in combinations(range(len(example.actions)), 2):
            if example.policy[left] != example.policy[right]:
                conflict = dict(fixture=row.name, left=left, right=right)
                if example.actions[left] == example.actions[right]:
                    action_conflicts.append(conflict)
                if projections[left] == projections[right]:
                    projection_conflicts.append(conflict)
    value_conflicts = []
    for group in states.values():
        targets = [row.example.outcome for row in group]
        span = max(targets) - min(targets)
        if span > .08:
            value_conflicts.append(dict(samples=[dict(fixture=row.name, branch=row.branch, target=row.example.outcome)
                                                for row in group], target_span=span))
    duplicated_holdout, policy_conflicts = [], []
    for group in roots.values():
        if len({row.split for row in group}) > 1:
            duplicated_holdout.extend(row.name for row in group if row.split == "holdout")
        if any(not np.array_equal(a.example.policy, b.example.policy) for a, b in combinations(group, 2)):
            policy_conflicts.append([row.name for row in group])
    return dict(unique_encoded_states=len(states), unique_encoded_menus=len(roots), state_value_conflicts=value_conflicts,
                within_menu_policy_conflicts=action_conflicts, action_projection_conflicts=projection_conflicts,
                cross_root_policy_conflicts=policy_conflicts,
                holdout_exact_menu_duplicates=duplicated_holdout)


def projected_endpoints(state, stack_context):
    base = [(row, tuple(sorted(semantics))) for row, semantics in zip(state.entities, state.semantics)]
    if stack_context != "entity-mean":
        return base
    sources = {i: j for i, j, row in state.relations if row[3] and state.groups[j] in (2, 7)}
    messages = defaultdict(list)
    for i, j, row in state.relations:
        if row[4] and i in sources:
            messages[sources[i]].append((row, base[i], base[j]))
    return [(*payload, tuple(sorted(messages[i]))) for i, payload in enumerate(base)]


def action_projection_inputs(state, action, endpoints=None):
    """Canonicalize the features the action scorer actually sees for its bound entities."""
    endpoints = projected_endpoints(state, "none") if endpoints is None else endpoints
    def endpoint(index):
        return endpoints[index] if index >= 0 else ()
    forest = [[] for _ in range(len(action.arguments) + 1)]
    for index in reversed(range(len(action.arguments))):
        node = action.arguments[index]
        signature = (node.features, endpoint(node.source), endpoint(node.target),
                     tuple(sorted(node.semantics)), tuple(sorted(forest[index])))
        forest[action.argument_parents[index]].append(signature)
    return action.features, endpoint(action.source), tuple(sorted(action.semantics)), tuple(sorted(forest[-1]))


def metrics(model, samples):
    policies, value_rows, latent = [], [], []
    grouped = defaultdict(list)
    action_distances = []
    for start in range(0, len(samples), 16):
        batch = samples[start:start + 16]
        data = model._forward([(row.example.state, row.example.actions) for row in batch])
        offset = 0
        latent.extend(data["hs"])
        for row, count, value in zip(batch, data["counts"], data["values"]):
            actual = row.example.outcome
            value_rows.append((float(value), actual))
            if row.branch is not None:
                grouped[row.name].append((float(value) * row.perspective, actual * row.perspective))
            if count:
                scores = data["logits"][offset:offset + count]
                logp = scores - scores.max()
                logp -= np.log(np.exp(logp).sum())
                target = row.example.policy
                wanted = target > 0
                kl = float(target[wanted] @ (np.log(target[wanted]) - logp[wanted]))
                order = np.argsort(-scores, kind="stable")
                embeddings = data["ha"][offset:offset + count]
                if not wanted.all():
                    distances = np.linalg.norm(embeddings[wanted, None, :] - embeddings[None, ~wanted, :], axis=2)
                    action_distances.append(float(distances.min()))
                policies.append(dict(name=row.name, category=row.category, kl=kl, acceptable_probability=float(np.exp(logp[wanted]).sum()),
                                     top1=bool(wanted[order[0]]), top3=bool(wanted[order[:3]].any()), choice=int(order[0])))
            offset += count
    pred, target = np.asarray(value_rows).T
    comparable = [((a[0] - b[0]), (a[1] - b[1])) for values in grouped.values() for a, b in combinations(values, 2)
                  if abs(a[1] - b[1]) >= .05]
    sign_score = [1. if a * b > 0 else .5 if a == 0. else 0. for a, b in comparable]
    mse = float(np.mean((pred - target) ** 2))
    child_mask = np.array([row.branch is not None for row in samples])
    state_rows = np.asarray(latent)
    left, right = np.triu_indices(len(state_rows), k=1)
    different = np.abs(target[left] - target[right]) >= .1
    distances = np.linalg.norm(state_rows[left[different]] - state_rows[right[different]], axis=1)
    return dict(positions=len(samples), policy_positions=len(policies), policy_kl=mean(r["kl"] for r in policies),
                top1=mean(r["top1"] for r in policies), top3=mean(r["top3"] for r in policies),
                acceptable_probability=mean(r["acceptable_probability"] for r in policies), policy_choices=policies,
                value_mse=mse, soft_target_brier=mse / 4, value_rank=correlation(ranks(pred), ranks(target)),
                root_value_mse=float(np.mean((pred[~child_mask] - target[~child_mask]) ** 2)),
                successor_value_mse=float(np.mean((pred[child_mask] - target[child_mask]) ** 2)) if child_mask.any() else None,
                value_prediction_variance=float(pred.var()), value_pairs=len(comparable),
                value_pairwise=mean(sign_score) if sign_score else None,
                closest_different_value_embedding=float(distances.min()) if len(distances) else None,
                closest_acceptable_inferior_action_embedding=min(action_distances) if action_distances else None,
                state_saturation=float(np.mean(np.abs(latent) >= .99)))


def search_report(dll, model, fixture, row, budgets, seeds, worlds, depth, baselines):
    acceptable = set(map(tuple, row["acceptable"]))
    actions = (native._Action * len(row["actions"]))(*(native._Action(*action) for action in row["actions"]))
    rows = []
    with position(dll, fixture) as handle:
        identity = dll.cards_priority_hash(handle)
        scores, value = (c.c_double * len(actions))(), c.c_double()
        if not dll.cards_predict_neural_menu(model, handle, row["actor"], c.byref(fixture.knowledge),
                                            None, actions, len(actions), 30, scores, c.byref(value)):
            raise RuntimeError(f"Native direct policy failed in {fixture.name}")
        action = action_key(actions[int(np.argmax(scores))])
        rows.append(dict(mode="direct", trajectories=0, choice=action, hit=action in acceptable))
        if baselines:
            module, chosen = dll.cards_modular_create(), native._Action()
            if not module:
                raise RuntimeError("Could not initialize modular baseline")
            try:
                if dll.cards_modular_choose(module, handle, c.byref(chosen)):
                    action = action_key(chosen)
                    rows.append(dict(mode="modular", trajectories=0, choice=action, hit=action in acceptable))
            finally:
                dll.cards_modular_destroy(module)
        modes = [("prior-material", 57, 3, model), ("value-only", 58, 3, model), ("full", 55, 3, model)]
        if baselines:
            modes.append(("heuristic-material", 55, 2, None))
        for budget in budgets:
            for seed in seeds:
                for mode, backend, selection, weights in modes:
                    config = native.Config(seed, worlds, budget, depth, fixture.knowledge, selection, 8, weights)
                    result, count = Result(), c.c_size_t()
                    plan = (native._Action * 4096)()
                    started = perf_counter()
                    if not dll.cards_priority_choose_plan(handle, c.byref(config), backend, c.byref(result),
                                                          plan, len(plan), c.byref(count)):
                        raise RuntimeError(f"Native {mode} failed in {fixture.name}")
                    if dll.cards_priority_hash(handle) != identity:
                        raise RuntimeError(f"Search changed fixture {fixture.name}")
                    milliseconds = (perf_counter() - started) * 1000
                    action = action_key(result.search.choice)
                    rows.append(dict(mode=mode, seed=seed, trajectories=budget, completed=result.search.trajectories,
                                     choice=action, hit=action in acceptable, ms=milliseconds,
                                     neural_priors=result.neural_priors, neural_values=result.neural_values))
    return rows


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.data / "fixtures.bin"
    report_path = args.data / "reference.json"
    reference = json.loads(report_path.read_text(encoding="utf-8"))
    if (reference["settings"]["library"] != native.digest(args.reference_library or args.library)
            or reference["settings"]["fixture_archive"] != native.digest(archive)):
        raise ValueError("Reference data must match the fixture archive and native library")
    fixtures, records = read_fixtures(archive), reference["fixtures"]
    if set(fixtures) != set(records):
        raise ValueError("Complete the reference collection before fitting")
    native.initialize(args.library.resolve(strict=True), None, (args.worlds, 24, args.depth, 8), extended=True)
    dll = bind(args.library.resolve(strict=True))
    model = native.TransitionPolicyValueModel(hidden=args.hidden, seed=args.seed, transition_weight=0.,
                                              relation_pooling="mean", mean_entity_groups=True,
                                              value_objective=args.value_objective, stack_context=args.stack_context)
    initial = args.output / "initial.pv"
    native.export_tactical(model, initial, 1, args.schema)
    handle = native.load_model(dll, initial.resolve(), (args.schema,))
    try:
        samples, unsupported = load_samples(dll, handle, fixtures, records)
    finally:
        dll.cards_pooled_model_destroy(handle)
    collision = collision_report(samples, args.stack_context)
    roots = [r for r in samples if r.split == "train" and r.branch is None]
    successors = [r for r in samples if r.split == "train" and r.branch is not None]
    evaluation = {"train": roots + successors, "holdout": [r for r in samples if r.split == "holdout"]}
    train_states = {r.example.state for r in evaluation["train"]}
    unseen = [r for r in evaluation["holdout"] if r.example.state not in train_states]
    distinct = {r.name for r in unseen if r.branch is None}
    if distinct:
        evaluation["holdout_distinct"] = [r for r in unseen if r.name in distinct]
    policy_loss = args.objective != "value"
    value_loss = args.objective != "policy"
    root_examples = [row.example for row in roots]
    if not policy_loss:
        root_examples = [native.Example(item.state, item.actions, item.policy, item.outcome, item.visit_policy,
                                        item.terminal, policy_weight=0.) for item in root_examples]
    child_examples = [row.example for row in successors]
    # Match the policy exposures and root order across objectives. The value
    # lanes also see the same suffix examples in the same order.
    root_count = min(args.batch_size // 2, len(root_examples))
    child_count = min(args.batch_size - root_count, len(child_examples)) if value_loss else 0
    if not root_count:
        raise ValueError("The training split must include policy roots")
    root_rng = np.random.default_rng(args.seed)
    child_rng = np.random.default_rng(args.seed ^ 0x9E3779B9)
    steps = sorted({0, args.updates, *(step for step in (100, 500, 1000, 5000) if step < args.updates)})
    provenance = dict(schema=args.schema, seed=args.seed, objective=args.objective, hidden=args.hidden, batch_size=args.batch_size,
                      root_positions_per_update=root_count, successor_positions_per_update=child_count,
                      value_objective=args.value_objective, stack_context=args.stack_context, learning_rate=args.learning_rate,
                      inference_library_sha256=native.digest(args.library),
                      reference_sha256=native.digest(report_path))
    result = dict(settings=provenance, collision=collision, unsupported=unsupported, evaluations={}, search={})
    summary = args.output / "summary.json"

    def publish():
        temporary = summary.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(summary)

    cpu_start = process_time()
    processed = 0
    norm_max = 0.
    for step in range(args.updates + 1):
        if step in steps:
            result["evaluations"][step] = dict(cpu_seconds=process_time() - cpu_start, examples_processed=processed,
                max_gradient_norm=norm_max, **{split: metrics(model, rows) for split, rows in evaluation.items()})
            checkpoint = args.output / f"step-{step:05}.npz"
            checkpoint.write_bytes(native.training_checkpoint(model, args.schema))
            publish()
            observed = result["evaluations"][step]["train"]
            print(f"{args.objective} seed {args.seed} step {step}: policy KL {observed['policy_kl']:.4f}, "
                  f"value MSE {observed['value_mse']:.4f}, rank pairs {observed['value_pairwise']}", flush=True)
        if step == args.updates:
            break
        batch = [root_examples[i] for i in root_rng.choice(len(root_examples), root_count, replace=False)]
        batch += [child_examples[i] for i in child_rng.choice(len(child_examples), child_count, replace=False)]
        update = model.train_batch(batch, learning_rate=args.learning_rate, weight_decay=0., value_weight=float(value_loss))
        if not np.isfinite(update["gradient_norm"]):
            raise RuntimeError("Nonfinite gradient during tactical fit")
        norm_max = max(norm_max, update["gradient_norm"])
        processed += len(batch)
    final = args.output / "agent.pv"
    native.export_tactical(model, final, 1, args.schema)
    if args.skip_search:
        return
    supported_roots = {row.name for row in samples if row.branch is None}
    for checkpoint, path in (("initial", initial), ("trained", final)):
        handle = native.load_model(dll, path.resolve(), (args.schema,))
        try:
            result["search"][checkpoint] = {}
            for name, row in records.items():
                if name in supported_roots:
                    result["search"][checkpoint][name] = dict(split=row["split"], category=row["category"],
                        trials=search_report(dll, handle, fixtures[name], row, args.budgets, args.search_seeds,
                                             args.worlds, args.depth, checkpoint == "initial"))
            publish()
        finally:
            dll.cards_pooled_model_destroy(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--schema", type=int, choices=(4, 5), default=5)
    parser.add_argument("--reference-library", type=Path, help="original fixture label generator when re-encoding with a new DLL")
    parser.add_argument("--stack-context", choices=native.STACK_CONTEXTS, default="none")
    parser.add_argument("--objective", choices=("policy", "value", "joint"), default="joint")
    parser.add_argument("--value-objective", choices=native.VALUE_OBJECTIVES, default="mse")
    parser.add_argument("--updates", type=native.count_arg, default=1000)
    parser.add_argument("--batch-size", type=native.count_arg, default=16)
    parser.add_argument("--hidden", type=native.count_arg, default=32)
    parser.add_argument("--seed", type=native.count_arg, default=71)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--budgets", type=native.count_arg, nargs="+", default=[24, 128, 256])
    parser.add_argument("--search-seeds", type=native.count_arg, nargs="+", default=[13, 47, 1201])
    parser.add_argument("--worlds", type=native.count_arg, default=4)
    parser.add_argument("--depth", type=native.count_arg, default=12)
    parser.add_argument("--skip-search", action="store_true")
    args = parser.parse_args()
    if (not np.isfinite(args.learning_rate) or not 0 < args.learning_rate or args.batch_size < 2
            or args.worlds > min(64, *args.budgets) or args.stack_context != "none" and args.schema != 5):
        parser.error("Use a positive learning rate and a search budget covering the sampled worlds")
    main(args)
