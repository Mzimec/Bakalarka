"""Independent numerical tests for the value isolation benchmark."""

from types import SimpleNamespace

import numpy as np
import pytest

from value_head_diagnostics import (gradient_statistics, initialize_head, reset_adam,
                                    stage_batches, summarize_gradients, value_head_loss)


def test_gradient_statistics_distinguish_alignment_conflict_and_undefined():
    p = {"w": np.array([3., 4.])}
    aligned = gradient_statistics(p, {"w": 2 * p["w"]}, ("w",))
    opposed = gradient_statistics(p, {"w": -p["w"]}, ("w",))
    orthogonal = gradient_statistics(p, {"w": np.array([4., -3.])}, ("w",))
    undefined = gradient_statistics({"w": np.zeros(2)}, p, ("w",))
    assert aligned == pytest.approx(dict(policy_norm=5., value_norm=10., value_to_policy_norm=2., cosine=1.))
    assert opposed["cosine"] == pytest.approx(-1.)
    assert orthogonal["cosine"] == pytest.approx(0., abs=1e-15)
    assert undefined["cosine"] is None and undefined["value_to_policy_norm"] is None
    stats = summarize_gradients([aligned, opposed, orthogonal, undefined])
    assert stats["cosine"]["count"] == 3
    assert stats["cosine"]["undefined"] == 1
    assert stats["cosine"]["median"] == pytest.approx(0., abs=1e-15)
    assert stats["negative_cosine_fraction"] == pytest.approx(1 / 3)
    assert summarize_gradients([undefined])["negative_cosine_fraction"] is None


def test_gradient_statistics_reject_nonfinite_and_mismatched_gradients():
    with pytest.raises(ValueError):
        gradient_statistics({"w": np.array([np.nan])}, {"w": np.array([1.])}, ("w",))
    with pytest.raises(ValueError):
        gradient_statistics({"w": np.zeros(2)}, {"w": np.zeros(3)}, ("w",))


def test_gradient_batch_sampling_is_seeded_disjoint_and_stage_stratified(tmp_path):
    turns = np.tile([1, 10, 11, 25, 26, 50], 6)
    paths = []
    for i in range(3):
        path = tmp_path / f"train-{i}.npz"
        np.savez(path, turn=turns)
        paths.append(path)
    settings = dict(seed=19, scan_shards=2, batch_size=3, batches_per_stage=4)
    batches = stage_batches(paths, **settings)
    assert batches == stage_batches(reversed(paths), **settings)
    assert set(batches) == {"early", "middle", "late"}
    all_rows = []
    for stage, groups in batches.items():
        assert len(groups) == 4
        for group in groups:
            assert len(group) == 3
            for path, row in group:
                turn = turns[row]
                assert stage == ("early" if turn <= 10 else "middle" if turn <= 25 else "late")
                all_rows.append((path, row))
    assert len(set(all_rows)) == len(all_rows)
    assert len({path for path, _ in all_rows}) == 2
    assert stage_batches([], **settings) == {}


def fixture_model():
    weights = dict(wv=np.array([.3, -.2]), bv=np.array([.4]), wp=np.array([.7, -.1]), ws=np.eye(2))
    return SimpleNamespace(hidden=2, weights=weights, first={k: np.ones_like(v) for k, v in weights.items()},
                           second={k: np.ones_like(v) for k, v in weights.items()}, step=42,
                           invalidate_cache=lambda: None)


@pytest.mark.parametrize("mode", ("existing", "random"))
def test_refit_initialization_never_changes_policy_and_resets_optimizer(mode):
    first, second = fixture_model(), fixture_model()
    original = {key: value.copy() for key, value in first.weights.items()}
    initialize_head(first, mode, 7)
    initialize_head(second, mode, 7)
    for key in first.weights:
        np.testing.assert_array_equal(first.weights[key], second.weights[key])
        if key not in ("wv", "bv") or mode == "existing":
            np.testing.assert_array_equal(first.weights[key], original[key])
    if mode == "random":
        assert not np.array_equal(first.weights["wv"], original["wv"])
        np.testing.assert_array_equal(first.weights["bv"], np.zeros(1))
    assert first.step == 0
    assert all(not np.any(v) for moments in (first.first, first.second) for v in moments.values())
    frozen = {key: value.copy() for key, value in first.weights.items()}
    reset_adam(first)
    for key in frozen:
        np.testing.assert_array_equal(frozen[key], first.weights[key])


def test_head_gradients_match_finite_difference_and_do_not_update_shared_weights():
    model = fixture_model()
    weights = model.weights
    states = np.array([[.2, .4], [.7, -.3], [-.1, .2]]) @ weights["ws"]
    targets = np.array([1., -1., 0.])
    kwargs = dict(weight_decay=.02, value_weight=.7)
    original = {key: value.copy() for key, value in weights.items()}
    policy_logits = states @ weights["wp"]
    _, grads = value_head_loss(weights, states, targets, **kwargs)
    assert set(grads) == {"wv", "bv"}
    for key, gradient in grads.items():
        for index in np.ndindex(gradient.shape):
            before = weights[key][index]
            eps = 1e-6
            weights[key][index] = before + eps
            upper = value_head_loss(weights, states, targets, **kwargs)[0]["loss"]
            weights[key][index] = before - eps
            lower = value_head_loss(weights, states, targets, **kwargs)[0]["loss"]
            weights[key][index] = before
            assert gradient[index] == pytest.approx((upper - lower) / (2 * eps), abs=1e-9)
    for key, gradient in grads.items():
        weights[key] -= .1 * gradient
    np.testing.assert_array_equal(states @ weights["wp"], policy_logits)
    for key in ("wp", "ws"):
        np.testing.assert_array_equal(weights[key], original[key])
