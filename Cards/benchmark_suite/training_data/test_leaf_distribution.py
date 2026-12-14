"""Numerical and sampling contracts; native ABI parity is checked by the probe itself."""

import numpy as np
import pytest

from leaf_distribution import (BranchDiagnostics, Reservoir, analyze_stage, check_value_parity,
                               compare_support, embedding_values, nearest_rms, stage)


def test_reservoir_is_bounded_reproducible_and_unique():
    a, b = Reservoir(16, 71), Reservoir(16, 71)
    for i in range(500):
        a.add(i)
        slot = b.reserve()
        if slot is not None:
            b.store(slot, i)
    assert a.rows == b.rows
    assert a.seen == b.seen == 500
    assert len(set(a.rows)) == len(a.rows) == 16
    assert any(i >= 16 for i in a.rows)


def test_reservoir_keeps_all_short_stream():
    sample = Reservoir(16, 71)
    for i in range(5):
        sample.add(i)
    assert sample.rows == list(range(5))
    assert sample.seen == 5


def test_nearest_rms_matches_dense_reference():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(20, 7)), rng.normal(size=(13, 7))
    expected = np.sqrt(np.mean((b[:, None, :] - a[None, :, :]) ** 2, axis=2)).min(axis=1)
    np.testing.assert_allclose(nearest_rms(a, b, 3), expected, atol=1e-12)
    np.testing.assert_allclose(nearest_rms(a, a), 0., atol=3e-8)
    assert nearest_rms(a, b[:0]).size == 0


def test_nearest_rejects_nonfinite_and_width_mismatch():
    with pytest.raises(ValueError):
        nearest_rms([[np.nan]], [[0.]])
    with pytest.raises(ValueError):
        nearest_rms([[1., 2.]], [[0.]])


def test_support_distinguishes_shifted_samples():
    train = np.linspace(-1, 1, 100).reshape(-1, 1)
    valid = train[::2] + .003
    leaves = valid + 4
    comparison = compare_support(train, valid, leaves, 10)
    assert comparison["available"]
    assert comparison["leaf_fraction_above_p95"] == 1.
    assert comparison["validation_fraction_above_p95"] <= .05 + 1e-9
    assert comparison["centroid_rms_shift"] == pytest.approx(4.)
    assert not compare_support(train, valid[:1], leaves)["available"]


def test_value_parity_catches_wrong_embedding_or_head():
    states = np.array([[.3, .7], [-.2, .4]])
    weights = np.array([.5, -.8])
    expected = np.tanh(states @ weights + .1)
    np.testing.assert_allclose(embedding_values(states, weights, .1), expected)
    assert check_value_parity(states, expected, weights, .1) == 0.
    with pytest.raises(AssertionError):
        check_value_parity(states, expected, weights, .2)
    with pytest.raises(ValueError):
        check_value_parity(states, expected[:1], weights, .1)


def test_branch_comparison_is_paired_by_root_and_world():
    groups = BranchDiagnostics()
    for _ in range(4):
        groups.add(0, 0, 1, .6, -.2, 2)
        groups.add(0, 0, 2, -.4, .5, 3)
        # Same edge IDs in another world, but no other edge there.
        groups.add(0, 1, 1, -.8, -.8, 1)
        groups.add(1, 0, 2, .9, .9, 1)
        groups.add(0, 0, -1, 0., 0., 0)
    groups.add(0, 0, 3, 0., 0., 1)
    result = groups.summarize(4)
    assert result["roots"] == result["root_world_groups"] == result["comparable_pairs"] == 1
    assert result["disagreement_fraction"] == 1.
    assert result["neural_range"]["mean"] == pytest.approx(1.)
    assert result["mean_depth_range"]["mean"] == pytest.approx(1.)


def test_branch_ties_are_not_counted_as_rank_agreement():
    groups = BranchDiagnostics()
    groups.add(0, 0, 1, .5, .2, 1)
    groups.add(0, 0, 2, .5, .3, 2)
    result = groups.summarize(1)
    assert result["comparable_pairs"] == 0
    assert result["disagreement_fraction"] is None


def test_stage_comparison_separates_viewer_perspective_and_request_type():
    roots = dict(embedding=np.array([[0.], [1.], [0.], [1.]]),
                 decision=np.array([0, 0, 1, 1]), value=np.zeros(4))
    leaves = dict(embedding=np.array([[0.], [3.], [0.], [3.]]), decision=np.array([0, 0, 1, 1]),
                  value=np.zeros(4), material=np.zeros(4), tree_depth=np.ones(4),
                  viewer=np.zeros(4), actor=np.array([0, 1, 0, 1]))
    result = analyze_stage(roots, roots, leaves, 1)
    for request in ("priority", "attackers"):
        group = result["by_decision"][request]
        assert group["viewer_is_actor"]["leaf_fraction_above_p95"] == 0.
        assert group["viewer_is_not_actor"]["leaf_fraction_above_p95"] == 1.
    assert [stage(n) for n in (1, 10, 11, 25, 26)] == [0, 0, 1, 1, 2]
