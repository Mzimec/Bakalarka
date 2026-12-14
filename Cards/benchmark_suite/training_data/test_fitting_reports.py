import numpy as np
import pytest
from types import SimpleNamespace

from fitting_batch_report import batch_throughput
from fitting_dataset_report import array_shape, ragged_padding, semantic_usage
from test_relation_pooling import tactical_example, native
from packed_fitting import FitTarget, FittingBatch, SemanticRows, from_objects, from_shards
from fitting_storage import CODECS, EncodedRows, encode_rows


def test_sparse_estimate_and_ragged_padding_account_for_indexes():
    rows = np.array([[0, .1, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    stats = array_shape("relations", rows, dict(compressed_bytes=12, decoded_npy_bytes=164))
    assert stats["shape"] == [3, 3]
    assert stats["nonzero_density"] == 1 / 3
    assert stats["csr"]["estimated_bytes"] == 3 * (4 + 1) + 4 * 4
    assert stats["half_precision"]["changed_values"] == 1
    assert stats["row_dictionary_sample"]["distinct_rows"] == 2
    padding = ragged_padding(dict(relations=rows, relations_offsets=np.array([0, 1, 3]),
                                  relations_index=np.zeros((3, 2), dtype=np.int32)))["relations"]
    assert padding["stored_padding_rows"] == 0
    assert padding["extra_bytes_if_shard_max_padded"] == 3 * 4 + 2 * 4


def test_semantic_storage_counts_repeated_rows_across_bundles():
    bundles = (((1., 0.),), ((1., 0.), (0., 1.)))
    indexes = {"entities_index": np.array([[0, 1], [1, 1], [2, 0]])}
    row = semantic_usage(indexes, bundles, np.asarray([1, 2]))
    assert (row["logical_semantic_rows"], row["distinct_semantic_rows"], row["repeated_semantic_rows"]) == (5, 2, 3)


def test_batch_probe_matches_reference_update():
    settings = dict(hidden=8, seed=13, transition_weight=0, relation_pooling="mean",
                    mean_entity_groups=True, stack_context="entity-mean")
    reference = native.TransitionPolicyValueModel(**settings)
    profiled = native.TransitionPolicyValueModel(**settings)
    sample = tactical_example(reference, (1.,), 1.)
    empty = native.Example(sample.state, (), np.empty(0), -1., np.empty(0), -1., policy_weight=0.)
    batch = [sample, empty]
    reference.train_batch(batch)
    measured = batch_throughput(profiled, batch, native.DeepSetsPolicyValueModel, 1, np)
    assert measured["observed_positions"] == 2
    assert reference.step == profiled.step == 1
    for kind in ("weights", "first", "second"):
        for key, expected in getattr(reference, kind).items():
            np.testing.assert_array_equal(getattr(profiled, kind)[key], expected)


def test_semantic_projection_preserves_bundle_multiplicity():
    a, b = (1., 0.), (0., 1.)
    catalog = SemanticRows(((a, a, b), (), (b, a)), 2)
    rows, _, inverse, multiplicity = catalog.prepare([np.asarray([0, 1, 0, 2])], True)
    np.testing.assert_array_equal((multiplicity @ rows)[inverse], [[2., 1.], [0., 0.], [2., 1.], [1., 1.]])
    assert len(rows) == 2


def test_td_respects_same_seat_order_root_quality_and_value_masks():
    data = dict(seeds=np.array([9, 9, 9, 9, 9, 9, 10, 10]), seats=np.array([0, 0, 1, 0, 0, 0, 0, 0]),
                decision_id=np.array([4, 1, 3, 2, 6, -1, 1, 2]),
                outcome=np.array([1., 1., -1., 1., 1., 1., 0., 0.]),
                root_value=np.array([.6, .4, -.4, -.8, -.9, 0., .8, -.8]),
                context_flags=np.array([0, 0, 0, native.TRAINING_CHEAP_SEARCH, 0, 0, 0, 0]),
                value_weight=np.array([1, 1, 1, 1, 0, 1, 0, 0]))
    np.testing.assert_array_equal(native.td_targets(data, 1., 0.), data["outcome"])
    np.testing.assert_allclose(native.td_targets(data, .5, 0.), [1., .8, -1., .8, 1., 1., 0., 0.])
    np.testing.assert_allclose(native.td_targets(data, .5, 1.), [1., 0., -1., .8, 1., 1., 0., 0.])
    data["root_value"] = np.ones(8, dtype=np.float32)
    np.testing.assert_array_equal(native.td_targets(data, .9, 1.), data["outcome"])


@pytest.mark.parametrize("precision,transfer", [("float64", "separate"), ("float64", "packed"), ("float32", "packed")])
def test_torch_gradients_keep_transition_labels_and_empty_policy_rows(precision, transfer):
    pytest.importorskip("torch")
    from torch_fitting import TorchFitting

    model = native.TransitionPolicyValueModel(hidden=8, seed=13, transition_weight=.2, relation_pooling="mean",
                                              mean_entity_groups=True, stack_context="entity-mean", value_objective="bce")
    row = tactical_example(model, (1.,), 1.)
    model.configure_fitting("combined", row.state.semantics)
    features = from_objects([(row.state, row.actions), (row.state, ())], model, model.fit_semantics)
    row = FitTarget(row.policy, row.outcome, row.visit_policy, row.terminal, row.transition, np.float32(1.), np.float32(1.))
    empty = FitTarget(np.empty(0), -1., np.empty(0), -1., None, np.float32(0.), np.float32(1.))
    batch = FittingBatch(features, [row, empty])
    expected, expected_grads = model.loss_gradients(batch)
    actual, grads = TorchFitting(model, "cpu", precision, transfer).loss_gradients(batch)
    atol, rtol = (1e-12, 1e-10) if precision == "float64" else (2e-6, 1e-5)
    np.testing.assert_allclose(list(actual.values()), list(expected.values()), atol=atol, rtol=rtol)
    for key in grads:
        np.testing.assert_allclose(grads[key], expected_grads[key], atol=atol, rtol=rtol)


def test_learning_rate_schedules_use_only_completed_epochs():
    args = SimpleNamespace(learning_rate=1., learning_rate_decay=.5, learning_rate_min_ratio=.1,
                           learning_rate_plateau_patience=2, min_delta=.01, epochs=5)
    metrics = [dict(policy_cross_entropy=0.0, value_mse=value) for value in (1., .8, .81, .81, .5)]
    for mode, expected in (("constant", [1., 1., 1., 1., 1.]), ("exponential", [1., .5, .25, .125, .0625]),
                           ("plateau", [1., 1., 1., .5, .5])):
        args.learning_rate_schedule = mode
        assert [native.fitting_learning_rate(args, i, metrics[:i]) for i in range(1, 6)] == expected
    args.learning_rate_schedule = "cosine"
    assert native.fitting_learning_rate(args, 1, metrics[:1]) == pytest.approx(1.)
    assert native.fitting_learning_rate(args, 5, metrics[:5]) == pytest.approx(.1)


def test_semantic_kernel_preserves_predictions_and_gradients():
    options = dict(hidden=8, seed=13, transition_weight=.2, relation_pooling="mean",
                   mean_entity_groups=True, stack_context="entity-mean")
    reference = native.TransitionPolicyValueModel(**options)
    model = native.TransitionPolicyValueModel(**options)
    sample = tactical_example(reference, (1.,), 1.)
    empty = native.Example(sample.state, (), np.empty(0), -1., np.empty(0), -1., policy_weight=0.)
    sample.value_weight = 0.
    bundles = list(sample.state.semantics)
    for action in sample.actions:
        bundles.append(action.semantics)
        bundles.extend(arg.semantics for arg in action.arguments)
    model.configure_fitting("semantic", tuple(bundles))
    for key in ("logits", "values"):
        inputs = [(item.state, item.actions) for item in (sample, empty)]
        np.testing.assert_allclose(reference._forward(inputs)[key], model._forward(inputs)[key], atol=1e-12, rtol=1e-10)
    expected, expected_grads = reference.loss_gradients([sample, empty])
    actual, grads = model.loss_gradients([sample, empty])
    np.testing.assert_allclose(list(expected.values()), list(actual.values()), atol=1e-12, rtol=1e-10)
    for key in grads:
        np.testing.assert_allclose(grads[key], expected_grads[key], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("codec", CODECS)
def test_feature_storage_is_bitwise_lossless_on_slices(codec):
    rows = np.array([[0, -0.0, .1, 0], [0, 0, 0, 0], [2, 0, 0, -8],
                     [0, -0.0, .1, 0]], dtype=np.float32)
    encoded = EncodedRows(encode_rows(rows, codec))
    for selected in (slice(None), slice(1, 3), slice(0, 4, 2), slice(3, 0, -1), slice(2, 2)):
        np.testing.assert_array_equal(encoded[selected].view(np.uint32), rows[selected].view(np.uint32))
    empty = EncodedRows(encode_rows(rows[:0], codec))
    assert empty[:].shape == (0, 4)


def test_direct_batch_rebases_interleaved_argument_trees():
    class Shard:
        def target(self, i):
            return i

    shard = Shard()
    shard.data = {"state": np.zeros((2, 1))}
    for name, index in (
        ("entities", [[1, 0], [1, 0]]),
        ("relations", [[0, 0], [0, 0]]),
        ("actions", [[0, 0], [-1, 0], [-1, 0]]),
        ("arguments", [[1, 0, -1, 0, -1], [0, -1, 0, 0, -1], [1, 0, -1, 0, 0], [0, 0, -1, 0, -1]]),
    ):
        array = np.asarray(index)
        shard.data[name] = np.arange(len(array), dtype=np.float32).reshape(-1, 1)
        shard.data[name + "_index"] = array
        shard.data[name + "_offsets"] = np.asarray([0, len(array) - 1, len(array)])
    batch = from_shards([(shard, 1), (shard, 0)], 12)
    assert batch.targets == [1, 0]
    np.testing.assert_array_equal(batch.features["gowners"], [0, 1, 2, 2])
    np.testing.assert_array_equal(batch.features["parents"], [-1, -1, -1, 2])
    np.testing.assert_array_equal(batch.features["gsource"], [0, -1, 1, 1])
    np.testing.assert_array_equal(batch.features["arguments"][:, 0], [3, 1, 0, 2])


def test_shard_cache_obeys_payload_budget_and_skips_dense_shards():
    class Shard:
        def __init__(self, value):
            self.data = {"rows": value}

    dense = np.arange(8, dtype=np.float32).reshape(4, 2)
    encoded = EncodedRows(encode_rows(dense, "dictionary"))
    cache = native.ShardCache(2 * encoded.nbytes)
    readers = {name: Shard(encoded) for name in ("a", "b", "c")}
    readers["dense"] = Shard(dense)
    for key in ("a", "b", "a", "c", "a", "dense"):
        assert cache.load(key, readers.__getitem__) is readers[key]
    assert list(cache.entries) == ["c", "a"]
    assert cache.stats() == dict(budget_bytes=2 * encoded.nbytes, retained_bytes=2 * encoded.nbytes,
                                 peak_retained_bytes=2 * encoded.nbytes, hits=2, misses=4, evictions=1, uncached=1)
