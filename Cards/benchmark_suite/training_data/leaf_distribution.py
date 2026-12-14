"""Bounded sampling and descriptive diagnostics for Schema 5 state embeddings.

All distance thresholds are empirical validation-reference thresholds, not tests of
value correctness or independent observations. No game outcomes label search leaves.
"""

from collections import Counter, defaultdict
import random

import numpy as np

STAGES = ("turns-1-10", "turns-11-25", "turns-26+")
STATUSES = ("ok", "projection_rejected", "forward_rejected", "nonfinite_value",
            "unsupported_request", "partial_discard", "layer_change", "draft_spell",
            "extended_stack", "temporary_effect", "skipped_untap")
DECISIONS = ("priority", "attackers", "blockers", "combat_damage", "discard", "starter",
             "mulligan", "bottom", "trigger_order", "scry", "optional_effect", "trigger_target",
             "choose_move", "replacement", "replacement_order", "replacement_acceptance",
             "damage_order", "spell_target", "entry_copy", "entry_attachment")
PHASES = dict(zip((0, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16),
                  ("isolated", "upkeep", "draw", "precombat_main", "begin_combat", "declare_attackers",
                   "declare_blockers", "first_combat_damage", "combat_damage", "end_combat",
                   "postcombat_main", "end_step", "cleanup", "pregame")))


def stage(turn):
    return 0 if turn <= 10 else 1 if turn <= 25 else 2


def decision_name(value):
    return DECISIONS[value] if 0 <= value < len(DECISIONS) else f"unknown:{value}"


def phase_name(value):
    return PHASES.get(value, f"unknown:{value}")


class Reservoir:
    """Uniform without-replacement stream sample with a deterministic private RNG.

    Call reserve before copying a borrowed native buffer. None means discard it.
    """
    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError("Reservoir capacity must be positive")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.seen = 0
        self.rows = []

    def reserve(self):
        self.seen += 1
        if len(self.rows) < self.capacity:
            return len(self.rows)
        index = self.rng.randrange(self.seen)
        return index if index < self.capacity else None

    def store(self, index, row):
        if index == len(self.rows):
            self.rows.append(row)
        else:
            self.rows[index] = row

    def add(self, row):
        index = self.reserve()
        if index is not None:
            self.store(index, row)


def finite_matrix(values, name):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not result.shape[1] or not np.isfinite(result).all():
        raise ValueError(f"Invalid {name} embedding matrix")
    return result


def nearest_rms(reference, queries, batch_size=128):
    """Exact Euclidean distance divided by sqrt(hidden width), bounded temporary storage."""
    reference = finite_matrix(reference, "reference")
    queries = finite_matrix(queries, "query")
    if not len(reference) or reference.shape[1] != queries.shape[1] or batch_size < 1:
        raise ValueError("Incompatible nearest-neighbor inputs")
    reference_norms = np.einsum("ij,ij->i", reference, reference)
    distances = []
    for start in range(0, len(queries), batch_size):
        part = queries[start:start + batch_size]
        norms = np.einsum("ij,ij->i", part, part)
        squared = norms[:, None] + reference_norms[None, :] - 2 * (part @ reference.T)
        # Recompute the selected distance directly to avoid cancellation at zero.
        nearest = reference[np.argmin(squared, axis=1)]
        distances.append(np.sqrt(np.mean((part - nearest) ** 2, axis=1)))
    return np.concatenate(distances) if distances else np.empty(0)


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite diagnostic value")
    return dict(count=len(values), mean=float(values.mean()), std=float(values.std()),
                p05=float(np.quantile(values, .05)), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), maximum=float(values.max()))


def compare_support(train, validation, leaves, minimum=32):
    """Compare sampled leaves with held-out roots against the same training reference."""
    counts = dict(train=len(train), validation=len(validation), leaves=len(leaves))
    if min(counts.values()) < minimum:
        return dict(counts=counts, available=False, reason="insufficient_sample")
    train, validation, leaves = (finite_matrix(x, "support") for x in (train, validation, leaves))
    distances = nearest_rms(train, validation)
    observed = nearest_rms(train, leaves)
    threshold = float(np.quantile(distances, .95))
    return dict(counts=counts, available=True, validation_distance=describe(distances),
                leaf_distance=describe(observed), validation_p95_threshold=threshold,
                validation_fraction_above_p95=float(np.mean(distances > threshold)),
                leaf_fraction_above_p95=float(np.mean(observed > threshold)),
                centroid_rms_shift=float(np.sqrt(np.mean((leaves.mean(axis=0) - validation.mean(axis=0)) ** 2))))


def embedding_values(embeddings, weights, bias):
    embeddings = finite_matrix(embeddings, "value input")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (embeddings.shape[1],) or not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("Value head and embedding width do not match")
    return np.tanh(embeddings @ weights + float(bias))


def check_value_parity(embeddings, observed, weights, bias, atol=1e-10):
    observed = np.asarray(observed, dtype=np.float64)
    expected = embedding_values(embeddings, weights, bias)
    if observed.shape != expected.shape or not len(expected):
        raise ValueError("No matching native value observations")
    np.testing.assert_allclose(observed, expected, rtol=atol, atol=atol)
    return float(np.max(np.abs(expected - observed)))


class BranchDiagnostics:
    """Per-game accumulator of successful final leaves by actual root edge and sampled world.

    The branch means describe visited leaves, not ground-truth Q-values. Terminal leaves
    and failed predictions are not included. Selection frequencies/depths may differ.
    """
    def __init__(self):
        self.groups = defaultdict(dict)

    def add(self, root_id, world_index, edge, neural, material, depth):
        if edge < 0:
            return
        cell = self.groups[(root_id, world_index)].setdefault(edge, [0, 0., 0., 0.])
        cell[0] += 1
        cell[1] += neural
        cell[2] += material
        cell[3] += depth

    def summarize(self, minimum=4):
        comparable, roots = [], set()
        for (root_id, world), edges in self.groups.items():
            eligible = [np.asarray(row[1:]) / row[0] for row in edges.values() if row[0] >= minimum]
            if len(eligible) < 2:
                continue
            roots.add(root_id)
            means = np.asarray(eligible)
            neural, material, depth = means.T
            left, right = np.triu_indices(len(means), 1)
            dn, dm = neural[left] - neural[right], material[left] - material[right]
            strict = (np.abs(dn) > 1e-9) & (np.abs(dm) > 1e-9)
            comparable.append(dict(root_id=root_id, world_index=world, branches=len(eligible),
                                   comparable_pairs=int(strict.sum()),
                                   disagreements=int(np.sum((dn[strict] * dm[strict]) < 0)),
                                   neural_range=float(np.ptp(neural)), material_range=float(np.ptp(material)),
                                   mean_depth_range=float(np.ptp(depth))))
        pairs = sum(row["comparable_pairs"] for row in comparable)
        disagreements = sum(row["disagreements"] for row in comparable)
        return dict(roots=len(roots), root_world_groups=len(comparable), comparable_pairs=pairs,
                    disagreements=disagreements, disagreement_fraction=disagreements / pairs if pairs else None,
                    neural_range=describe([row["neural_range"] for row in comparable]),
                    material_range=describe([row["material_range"] for row in comparable]),
                    mean_depth_range=describe([row["mean_depth_range"] for row in comparable]))


def frequencies(rows, key):
    return dict(sorted(Counter(key(row) for row in rows).items()))


def score_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    return dict(**describe(values), saturated=float(np.mean(np.abs(values) >= .99)))


def analyze_stage(train, validation, leaves, minimum):
    """Restrict the primary leaf comparison to the same turn band and decision type."""
    train_h, valid_h, leaf_h = (x["embedding"] for x in (train, validation, leaves))
    same = leaves["viewer"] == leaves["actor"]
    by_decision = {}
    for code in sorted(set(map(int, leaves["decision"]))):
        a, b = train["decision"] == code, validation["decision"] == code
        c = leaves["decision"] == code
        by_decision[decision_name(code)] = dict(
            viewer_is_actor=compare_support(train_h[a], valid_h[b], leaf_h[c & same], minimum),
            viewer_is_not_actor=compare_support(train_h[a], valid_h[b], leaf_h[c & ~same], minimum))
    # Broad stage comparison has different request mixtures; report as secondary context.
    return dict(all_requests=compare_support(train_h, valid_h, leaf_h, minimum),
                viewer_is_actor=compare_support(train_h, valid_h, leaf_h[same], minimum),
                viewer_is_not_actor=compare_support(train_h, valid_h, leaf_h[~same], minimum),
                by_decision=by_decision, train_value=score_summary(train["value"]),
                validation_value=score_summary(validation["value"]), leaf_value=score_summary(leaves["value"]),
                leaf_material=score_summary(leaves["material"]),
                leaf_value_material_gap=describe(np.abs(leaves["value"] - leaves["material"])),
                leaf_tree_depth=describe(leaves["tree_depth"]))
