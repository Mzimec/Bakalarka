"""Compare saved tactical inputs, saturation and predictions by game stage."""

import argparse
import json
from pathlib import Path

from validation_cost import native

np = native.np
STAGES = ("early", "middle", "late")


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def correlation(left, right):
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def effective_rank(hidden):
    energy = np.linalg.svd(hidden - hidden.mean(axis=0), compute_uv=False) ** 2
    weights = energy[energy > 0] / max(float(energy.sum()), np.finfo(float).tiny)
    return float(np.exp(-np.dot(weights, np.log(weights)))) if len(weights) else 0.0


def prediction_rows(model, data, semantics, schema, split):
    for path in sorted(data.glob(f"{split}-*.npz")):
        shard = native.Shard(path, semantics, schema=schema)
        matchup = path.stem.rsplit("-", 1)[0].removeprefix(f"{split}-")
        for start in range(0, len(shard), 8):
            stop = min(start + 8, len(shard))
            samples = [shard.item(i) for i in range(start, stop)]
            features = model._forward([(sample.state, sample.actions) for sample in samples])
            pre = features["Xs"] @ model.weights["ws"] + model.weights["bs"]
            actions = shard.data["actions_offsets"]
            offset = 0
            for row, i in enumerate(range(start, stop)):
                turn = shard.data["turn"][i]
                stage = STAGES[0 if turn <= 8 else 1 if turn < 30 else 2]
                count = actions[i + 1] - actions[i]
                scope = slice(actions[i], actions[i + 1])
                logits = features["logits"][offset:offset + count]
                stable = np.exp(logits - logits.max())
                policy = stable / stable.sum()
                visited = shard.data["visits"][scope] > 0
                q = shard.data["q"][scope][visited]
                options = logits[visited]
                left, right = np.triu_indices(len(q), k=1)
                ordered = q[left] != q[right]
                delta = options[left[ordered]] - options[right[ordered]]
                agrees = np.sign(delta) == np.sign(q[left[ordered]] - q[right[ordered]])
                yield stage, matchup, dict(decision=int(shard.data["decision"][i]), relations=len(samples[row].state.relations),
                                  pool=features["relation_pool"][row],
                                  hidden=features["hs"][row], pre=pre[row], value=features["values"][row],
                                  teacher=shard.data["root_value"][i], terminal=shard.data["outcome"][i],
                                  entropy=float(-np.dot(policy, np.log(np.maximum(policy, np.finfo(float).tiny)))),
                                  compared=len(delta), ordered=float(agrees.sum() + .5 * (delta == 0).sum()))
                offset += count


def summarize(rows):
    if not rows:
        return None
    def field(name):
        return np.asarray([row[name] for row in rows])

    pool, hidden, pre = field("pool"), field("hidden"), field("pre")
    values, outcomes = field("value"), field("terminal")
    terminal = np.isin(outcomes, (-1, 0, 1))
    expected, actual = (values[terminal] + 1) / 2, (outcomes[terminal] + 1) / 2
    saturated = np.mean(np.abs(hidden) >= .99, axis=1)
    bins = np.minimum(9, np.floor(expected * 10).astype(int))
    calibration = [dict(bin=int(i), count=int((bins == i).sum()), prediction=float(expected[bins == i].mean()),
                        actual=float(actual[bins == i].mean())) for i in sorted(set(bins))]
    pairs = int(field("compared").sum())
    variance = hidden.var(axis=0)
    return dict(positions=len(rows), relation_rows_mean=float(field("relations").mean()),
                pool_l1_mean=float(np.abs(pool).sum(axis=1).mean()), pool_l2_mean=float(np.linalg.norm(pool, axis=1).mean()),
                pool_abs_max=float(np.abs(pool).max()), preactivation_abs_quantiles=np.quantile(np.abs(pre), (.5, .9, .99)).tolist(),
                saturated_fraction=float(saturated.mean()), saturation_vs_rows=correlation(saturated, field("relations")),
                latent_variance=variance.tolist(), latent_effective_rank=effective_rank(hidden),
                pairwise_embedding_rms_distance=float(np.sqrt(2 * len(hidden) * variance.sum() / (len(hidden) - 1))) if len(hidden) > 1 else None,
                policy_entropy=float(field("entropy").mean()), value_variance=float(values.var()),
                value_quantiles=np.quantile(values, (.1, .5, .9)).tolist(),
                value_mse=float(np.mean((values[terminal] - outcomes[terminal]) ** 2)) if terminal.any() else None,
                brier=float(np.mean((expected - actual) ** 2)) if terminal.any() else None, calibration=calibration,
                root_value_teacher_rank=correlation(ranks(values), ranks(field("teacher"))),
                policy_action_teacher_q_pairwise_accuracy=float(field("ordered").sum() / pairs) if pairs else None,
                policy_action_teacher_q_pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="directory with the paired datasets")
    parser.add_argument("--models", type=Path, help="directory with fitted checkpoints, defaults to source")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    semantics = native.semantic_bundles(native.bind(args.library.resolve(strict=True)))
    result = {}
    for schema in native.TACTICAL_SCHEMAS:
        directory = f"schema-{schema}"
        checkpoint = (args.models or args.source) / directory / "checkpoint.npz"
        model = native.load_training_model(checkpoint)
        if native.checkpoint_schema(checkpoint, model) != schema:
            raise ValueError(f"Checkpoint has the wrong schema: {checkpoint}")
        grouped = {stage: [] for stage in STAGES}
        matchups = {}
        decisions = {}
        for stage, matchup, row in prediction_rows(model, args.source / directory / "data", semantics, schema, args.split):
            grouped[stage].append(row)
            matchups.setdefault(matchup, []).append(row)
            decisions.setdefault(row["decision"], []).append(row)
        result[schema] = {stage: summarize(rows) for stage, rows in grouped.items()}
        result[schema]["all"] = summarize([row for rows in grouped.values() for row in rows])
        result[schema]["by_matchup"] = {name: summarize(rows) for name, rows in matchups.items()}
        result[schema]["by_decision"] = {name: summarize(rows) for name, rows in decisions.items()}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"split": args.split, "results": result}, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
