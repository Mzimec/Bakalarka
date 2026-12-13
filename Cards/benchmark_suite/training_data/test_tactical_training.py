"""Verify the tactical policy target gate and collision accounting."""

from dataclasses import replace
import ctypes as c
import os
from pathlib import Path

import numpy as np
import pytest

from fit_tactical_positions import Sample, action_projection_inputs, collision_report, encode, projected_endpoints
from tactical_training_data import bind, menu, native, position, read_fixtures, summarize_policy
from test_relation_pooling import tactical_example


def search_rows(choice, actions, values):
    return {"choice": choice, "actions": [{"action": action, "q": value, "visits": visits}
                                         for action, (value, visits) in zip(actions, values)]}


def test_reference_target_keeps_supported_ties_and_rejects_conflict():
    actions = ((1,), (2,), (3,))
    matching = search_rows(actions[1], actions, ((.400, 40), (.418, 50), (-.2, 10)))
    target = summarize_policy(actions, actions[0], [matching] * 5)
    assert target["reliable"]
    assert target["acceptable"] == [actions[0], actions[1]]
    assert target["policy"] == [.5, .5, 0.]
    conflicting = search_rows(actions[1], actions, ((.2, 10), (.6, 80), (-.2, 10)))
    assert not summarize_policy(actions, actions[0], [conflicting] * 5)["reliable"]
    unstable = summarize_policy(actions, actions[0], [matching] * 3 +
                                [search_rows(actions[0], actions, ((.400, 50), (.393, 40), (-.2, 10)))] * 2)
    assert not unstable["reliable"]


def test_matching_visible_menus_cross_split_even_when_labels_differ():
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0)
    a = tactical_example(model, (1.,), 1.)
    b = tactical_example(model, (1.,), -1.)
    results = collision_report([Sample("train", "combat", "train", a), Sample("test", "combat", "holdout", b)])
    assert results["holdout_exact_menu_duplicates"] == ["test"]
    assert results["cross_root_policy_conflicts"] == [["train", "test"]]
    assert results["state_value_conflicts"][0]["target_span"] == 2.


def test_distinct_bindings_to_identical_entity_features_collide_at_projection():
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0)
    sample = tactical_example(model, (1.,), 1.)
    first = sample.actions[0]
    changed = replace(first.arguments[0], target=0)
    second = replace(first, arguments=(changed, first.arguments[1]))
    assert first != second
    assert action_projection_inputs(sample.state, first) == action_projection_inputs(sample.state, second)


def test_full_game_validation_separates_policy_and_terminal_masks():
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0)
    sample = tactical_example(model, (1.,), 1.)
    capped = native.Example(sample.state, sample.actions, sample.policy, 0., sample.visit_policy, 0., value_weight=0.)
    value_only = native.Example(sample.state, (), np.empty(0), -1., np.empty(0), -1., policy_weight=0.)
    censored, observed = native.evaluate(model, [capped, value_only])
    assert censored[0] is not None
    assert all(censored[i] is None for i in (1, 3, 5, 8, 9))
    assert all(observed[i] is None for i in (0, 2, 4, 6, 7))
    assert observed[1] >= 0 and observed[9] == 0.


def test_mixed_shards_keep_budget_and_expose_independent_games(monkeypatch):
    class Rows:
        def __init__(self, path, _):
            self.path = path

        def __len__(self):
            return 7

        def item(self, i):
            return self.path, i

    monkeypatch.setattr(native, "Shard", Rows)
    paths = ["first", "second", "third"]
    selected = {i: [0, 2, 4, 5, 6] for i in range(len(paths))}
    lanes = [list(native.training_batches(paths, None, {}, selected, 4, width, np.random.default_rng(42)))
             for width in (1, 3)]
    local, mixed = lanes
    assert list(map(len, local)) == list(map(len, mixed))
    assert sorted(sum(local, [])) == sorted(sum(mixed, []))
    assert all(len({path for path, _ in batch}) == 1 for batch in local)
    assert any(len({path for path, _ in batch}) > 1 for batch in mixed)


@pytest.mark.parametrize("context", native.STACK_CONTEXTS)
def test_native_stack_context(tmp_path, context):
    library = os.environ.get("CARDS_STACK_CONTEXT_LIBRARY")
    archive = os.environ.get("CARDS_STACK_VARIANTS")
    if not library or not archive:
        pytest.skip("Set CARDS_STACK_CONTEXT_LIBRARY and CARDS_STACK_VARIANTS to test native fixtures")
    library = Path(library).resolve()
    native.initialize(library, None, (4, 24, 12, 8), extended=True)
    dll = bind(library)
    semantics = native.semantic_bundles(dll)
    fixtures = read_fixtures(Path(archive))
    model = native.TransitionPolicyValueModel(hidden=16, seed=71, transition_weight=0,
                                              relation_pooling="mean", mean_entity_groups=True, stack_context=context)
    export = tmp_path / "weights.pv"
    native.export_tactical(model, export, 1, 5)
    handle = native.load_model(dll, export, (5,))

    def prediction(fixture):
        with position(dll, fixture) as pointer:
            actions = menu(dll, pointer)
            assert fixture.expected in actions
            state, features = encode(handle, pointer, fixture, actions, semantics)
            data = model._forward([(state, features)])
            rows, value = (c.c_double * len(actions))(), c.c_double()
            array = (native._Action * len(actions))(*(native._Action(*action) for action in actions))
            for options in (0, 30):
                assert dll.cards_predict_neural_menu(handle, pointer, dll.cards_priority_actor(pointer),
                                                    c.byref(fixture.knowledge), None, array, len(actions), options,
                                                    rows, c.byref(value))
                np.testing.assert_allclose(rows, data["logits"], atol=1e-10)
                np.testing.assert_allclose(value.value, data["values"][0], atol=1e-10)
        correct = actions.index(fixture.expected)
        other, = (i for i, action in enumerate(actions) if action[0] == fixture.expected[0] and i != correct)
        endpoints = projected_endpoints(state, context)
        equality = action_projection_inputs(state, features[correct], endpoints) == action_projection_inputs(state, features[other], endpoints)
        assert equality == (context == "none")
        return state, features, correct, data["logits"][[correct, other]]

    try:
        scores = {name: prediction(fixture) for name, fixture in fixtures.items()}
        key = "stack/counter-lethal-instead-of-bait"
        state, features, correct, values = scores[key]
        np.testing.assert_allclose(values, scores["stack/swapped-card-slots"][-1], atol=1e-10)
        np.testing.assert_allclose(scores["stack/lethal-below-bait"][-1],
                                   scores["stack/lethal-below-bait-swapped-slots"][-1], atol=1e-10)
        if context == "none":
            np.testing.assert_allclose(*values, atol=1e-10)
        else:
            assert abs(values[0] - values[1]) > 1e-7
            target = np.eye(len(features))[correct]
            row = native.Example(state, features, target, 0., target, 0., value_weight=0.)
            if context == "entity-mean":
                _, gradients = model.loss_gradients([row], weight_decay=0)
                w = model.weights["wrelation"]
                dw = gradients["wrelation"]
                index = np.unravel_index(np.abs(dw).argmax(), dw.shape)
                assert abs(dw[index]) > 1e-8
                original = w[index]
                w[index] = original + 1e-5
                plus = model.loss_gradients([row], weight_decay=0)[0]["loss"]
                w[index] = original - 1e-5
                minus = model.loss_gradients([row], weight_decay=0)[0]["loss"]
                w[index] = original
                np.testing.assert_allclose(dw[index], (plus - minus) / 2e-5, rtol=1e-5, atol=1e-9)
            for _ in range(25):
                model.train_batch([row], learning_rate=.01, weight_decay=0.)
            assert np.argmax(model._forward([(state, features)])["logits"]) == correct

        hidden_archive = os.environ.get("CARDS_TACTICAL_FIXTURES")
        if hidden_archive:
            hidden = read_fixtures(Path(hidden_archive))
            encoded = []
            for name in ("bluff/hold-glint-hidden-shock", "bluff/hold-glint-hidden-land"):
                fixture = hidden[name]
                with position(dll, fixture) as pointer:
                    encoded.append(encode(handle, pointer, fixture, menu(dll, pointer), semantics))
            assert encoded[0] == encoded[1]
    finally:
        dll.cards_pooled_model_destroy(handle)
