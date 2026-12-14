"""Numerical helpers for controlled policy/value head isolation experiments."""

from collections import defaultdict
from math import sqrt

import numpy as np

HEAD = ("wv", "bv")
SHARED_LAYERS = {
    "semantic": ("wsem", "bsem"),
    "entity": ("wentity", "bentity"),
    "relation": ("wrelation", "brelation"),
    "state": ("ws", "bs"),
}
SHARED = tuple(key for keys in SHARED_LAYERS.values() for key in keys)


def stage_batches(paths, *, seed, scan_shards, batch_size, batches_per_stage):
    """Draw reproducible disjoint batches per turn band from a bounded shard sample."""
    if min(scan_shards, batch_size, batches_per_stage) <= 0:
        raise ValueError("Gradient sampling limits must be positive")
    paths = sorted(paths)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index in rng.permutation(len(paths))[:scan_shards]:
        path = paths[index]
        with np.load(path, allow_pickle=False) as archive:
            turns = archive["turn"]
            for row, turn in enumerate(turns):
                band = "early" if turn <= 10 else "middle" if turn <= 25 else "late"
                groups[band].append((path, row))
    result = {}
    for band, rows in sorted(groups.items()):
        order = rng.permutation(len(rows))[:batch_size * batches_per_stage]
        result[band] = [tuple(rows[i] for i in order[start:start + batch_size])
                        for start in range(0, len(order), batch_size)]
    return result


def gradient_statistics(policy, value, keys):
    """Compare only the supplied shared parameters; zero norms have no direction."""
    left, right = (np.concatenate([np.asarray(grads[key], dtype=np.float64).ravel() for key in keys])
                   for grads in (policy, value))
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Incompatible or nonfinite task gradients")
    pn, vn = float(np.linalg.norm(left)), float(np.linalg.norm(right))
    cosine = float(np.clip((left / pn) @ (right / vn), -1., 1.)) if pn and vn else None
    # An orthogonal pair can differ from zero by a few floating-point ulps.
    if cosine is not None and abs(cosine) < 1e-12:
        cosine = 0.
    return dict(policy_norm=pn, value_norm=vn,
                value_to_policy_norm=vn / pn if pn else None, cosine=cosine)


def summarize_gradients(rows):
    """Keep undefined directions out of percentiles, not as artificial zeros."""
    def describe(key):
        values = np.asarray([row[key] for row in rows if row[key] is not None], dtype=np.float64)
        if not len(values):
            return dict(count=0, undefined=len(rows), minimum=None, p10=None, median=None, p90=None, maximum=None)
        return dict(count=len(values), undefined=len(rows) - len(values), minimum=float(values.min()),
                    p10=float(np.percentile(values, 10)), median=float(np.median(values)),
                    p90=float(np.percentile(values, 90)), maximum=float(values.max()))

    result = {key: describe(key) for key in ("policy_norm", "value_norm", "value_to_policy_norm", "cosine")}
    defined = [row["cosine"] for row in rows if row["cosine"] is not None]
    result["negative_cosine_fraction"] = sum(value < 0 for value in defined) / len(defined) if defined else None
    return result


def reset_adam(model):
    """Start a diagnostic refit with fresh Adam state, without changing weights."""
    for moments in (model.first, model.second):
        for value in moments.values():
            value.fill(0.)
    model.step = 0


def initialize_head(model, mode, seed):
    """Use identical optimizer initialization in both diagnostic lanes."""
    if mode not in ("existing", "random"):
        raise ValueError(f"Unknown value-head initialization: {mode}")
    if mode == "random":
        rng = np.random.default_rng(seed ^ 0x56414C55)
        # Match the Deep Sets constructor's value-head distribution.
        model.weights["wv"][...] = rng.normal(0., 1. / sqrt(model.hidden), model.weights["wv"].shape)
        model.weights["bv"].fill(0.)
        model.invalidate_cache()
    reset_adam(model)


def value_head_loss(weights, states, targets, *, weight_decay, value_weight):
    """Return gradients only for the scalar tanh value projection."""
    value = np.tanh(states @ weights["wv"] + weights["bv"][0])
    error = value - targets
    grad = 2 * value_weight / len(states) * error * (1 - value ** 2)
    penalty = weight_decay * (weights["wv"] ** 2).sum() / 2
    mse = (error ** 2).mean()
    return dict(value_loss=float(mse), loss=float(value_weight * mse + penalty)), {
        "wv": states.T @ grad + weight_decay * weights["wv"], "bv": np.asarray([grad.sum()])}
