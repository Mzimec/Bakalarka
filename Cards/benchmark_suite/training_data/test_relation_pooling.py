"""Exercise pooling counts, gradients and the exported native forward pass."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation_cost import native


np = native.np
from game.ai.training.tactical_features import TacticalEntityState, TacticalEntityAction, EntityArgument


def zeros(width):
    return (0.,) * width


def sample(model, count):
    row = (1., *zeros(model.relation_size - 1))
    entity = (1., *zeros(model.entity_size - 1))
    state = TacticalEntityState(zeros(model.global_size), (entity,) * 3, ((),) * 3, (0,) * 3,
                                ((0, 0, row),) * count)
    actions = (TacticalEntityAction(zeros(model.action_size), -1, (), ()),
               TacticalEntityAction((1., *zeros(model.action_size - 1)), 0, (), ()))
    return native.Example(state, actions, np.array([.1, .9]), .75, np.array([.1, .9]), 1.)


@pytest.mark.parametrize("pooling,scale,mean_groups", [
    ("sum", 1., False), ("mean", .25, False), ("sqrt", .5, False), ("log-mean", np.log(5) / 4, False),
    ("mean", .25, True),
])
def test_scaling_gradient_and_checkpoint(tmp_path, pooling, scale, mean_groups):
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0, relation_pooling=pooling,
                                              mean_entity_groups=mean_groups)
    batch = [sample(model, count) for count in (0, 1, 4)]
    items = [(item.state, item.actions) for item in batch]
    data = model._forward(items)
    np.testing.assert_array_equal(data["relation_pool"][0], 0.)
    np.testing.assert_allclose(data["relation_pool"][1], data["hr"][0] * (np.log(2) if pooling == "log-mean" else 1))
    np.testing.assert_allclose(data["relation_pool"][2], data["hr"][1:].sum(axis=0) * scale)
    np.testing.assert_array_equal(data["Xs"][:, -1], np.log1p([0, 1, 4]))
    start = model.global_size
    expected_groups = data["he"][0] * (1 if mean_groups else 3)
    np.testing.assert_allclose(data["Xs"][0, start:start + model.hidden], expected_groups)
    _, grads = model.loss_gradients(batch, weight_decay=0)
    for key, index in (("wrelation", (0, 0)), ("ws", (-2, 1)), ("wentity", (0, 0))):
        weight = model.weights[key]
        original = weight[index]
        eps = 1e-5
        weight[index] = original + eps
        plus, _ = model.loss_gradients(batch, weight_decay=0)
        weight[index] = original - eps
        minus, _ = model.loss_gradients(batch, weight_decay=0)
        weight[index] = original
        assert abs(grads[key][index]) > 1e-7
        np.testing.assert_allclose(grads[key][index], (plus["loss"] - minus["loss"]) / (2 * eps),
                                   atol=1e-9, rtol=1e-5)
    path = tmp_path / "weights.npz"
    path.write_bytes(native.training_checkpoint(model, 5))
    restored = native.load_training_model(path)
    assert native.checkpoint_schema(path, restored) == 5
    assert native.checkpoint_pooling(path) == pooling
    assert native.checkpoint_mean_entity_groups(path) == mean_groups
    np.testing.assert_array_equal(data["values"], restored._forward(items)["values"])


@pytest.mark.parametrize("pooling,mean_groups", [*((name, False) for name in native.RELATION_POOLING), ("mean", True)])
def test_native_export(tmp_path, pooling, mean_groups):
    library = os.environ.get("CARDS_POOLING_TEST_LIBRARY")
    if not library:
        pytest.skip("Set CARDS_POOLING_TEST_LIBRARY to a current native library")
    dll = native.bind(Path(library).resolve(strict=True))
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0, relation_pooling=pooling,
                                              mean_entity_groups=mean_groups)
    data = model._forward([(item.state, item.actions) for item in (sample(model, 0), sample(model, 4))])
    path = tmp_path / "agent.pv"
    native.export_tactical(model, path, 1, 5, pooling)
    handle = native.load_model(dll, path, (5,))
    try:
        predictions = native.predict_tactical_export(dll, handle, model, data)
        for key in predictions:
            np.testing.assert_allclose(data[key], predictions[key], atol=1e-10)
    finally:
        dll.cards_pooled_model_destroy(handle)
    if pooling != "sum":
        model_bytes = path.read_bytes()
        path.write_bytes(model_bytes[:20] + b"\xff\xff\xff\xff" + model_bytes[24:])
        assert not dll.cards_pooled_model_load(str(path).encode("utf-8"))


def tactical_example(model, inputs, outcome, *, policy_weight=1., value_weight=1.):
    features = (*inputs, *zeros(model.global_size - len(inputs)))
    entity = (.4, *zeros(model.entity_size - 1))
    semantics = ((.6, *zeros(model.semantic_size - 1)),)
    relation = (1., *zeros(model.relation_size - 1))
    state = TacticalEntityState(features, (entity, entity), (semantics, semantics), (0, 0), ((0, 1, relation),))
    argument = EntityArgument((.7, *zeros(model.argument_size - 1)), 0, 1, semantics)
    actions = (TacticalEntityAction((-1., *zeros(model.action_size - 1)), 0, semantics, (argument, argument), (-1, 0)),
               TacticalEntityAction((1., *zeros(model.action_size - 1)), 0, semantics, (argument, argument), (-1, 0)))
    target = np.array([.15, .85] if outcome > 0 else [.85, .15])
    transitions = np.zeros((2, len(native.TRANSITION_FIELDS)))
    transitions[1, 1] = -3.
    return native.Example(state, actions, target, outcome, target, outcome, transitions, policy_weight, value_weight)


@pytest.mark.parametrize("objective", ("policy", "value", "transition", "combined"))
def test_nested_shared_gradients(objective):
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=.25 if objective in
                                              ("transition", "combined") else 0., relation_pooling="mean",
                                              mean_entity_groups=True)
    items = [tactical_example(model, (1., -.2), 1., policy_weight=float(objective in ("policy", "combined"))),
             tactical_example(model, (-1., .3), -1., policy_weight=0., value_weight=0.)]
    value_weight = float(objective in ("value", "combined"))

    def loss():
        return model.loss_gradients(items, weight_decay=.003, value_weight=value_weight)

    _, grads = loss()
    epsilon = 1e-5
    for key, grad in grads.items():
        # Probe the most active entry so a tiny gradient cannot hide a mismatch.
        index = np.unravel_index(np.argmax(np.abs(grad)), grad.shape)
        weight = model.weights[key]
        original = weight[index]
        weight[index] = original + epsilon
        upper = loss()[0]["loss"]
        weight[index] = original - epsilon
        lower = loss()[0]["loss"]
        weight[index] = original
        np.testing.assert_allclose(grad[index], (upper - lower) / (2 * epsilon), atol=1e-9, rtol=1e-5, err_msg=key)


def test_overfit_sixteen_positions_and_resume(tmp_path):
    model = native.TransitionPolicyValueModel(hidden=8, seed=37, transition_weight=.25, relation_pooling="mean",
                                              mean_entity_groups=True)
    items = [tactical_example(model, (float(sign), i / 16), float(sign))
             for sign in (-1, 1) for i in range(8)]
    initial, _ = model.loss_gradients(items, weight_decay=0)
    for _ in range(140):
        model.train_batch(items, learning_rate=.01, weight_decay=0)
    losses, gradients = model.loss_gradients(items, weight_decay=0)
    policy_entropy = -float(items[0].policy @ np.log(items[0].policy))
    assert losses["policy_loss"] - policy_entropy < .02
    assert losses["value_loss"] < .02
    assert losses["transition_loss"] < initial["transition_loss"] / 4
    assert all(np.isfinite(gradient).all() for gradient in gradients.values())

    checkpoint = tmp_path / "weights.npz"
    checkpoint.write_bytes(native.training_checkpoint(model, 5))
    restored = native.load_training_model(checkpoint)
    restored.transition_weight = .25
    assert model.step == restored.step
    model.train_batch(items, learning_rate=.01, weight_decay=0)
    restored.train_batch(items, learning_rate=.01, weight_decay=0)
    for key in model.weights:
        np.testing.assert_array_equal(model.weights[key], restored.weights[key])


def test_bce_value_gradient_at_saturation(tmp_path):
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0, value_objective="bce")
    model.weights["bv"][0] = 50.
    example = tactical_example(model, (1.,), -1., policy_weight=0)
    losses, gradients = model.loss_gradients([example], weight_decay=0)
    assert losses["value_loss"] > 90
    assert gradients["bv"][0] == 2.
    epsilon = 1e-4
    model.weights["bv"][0] += epsilon
    higher = model.loss_gradients([example], weight_decay=0)[0]["loss"]
    model.weights["bv"][0] -= 2 * epsilon
    lower = model.loss_gradients([example], weight_decay=0)[0]["loss"]
    np.testing.assert_allclose((higher - lower) / (2 * epsilon), gradients["bv"][0], atol=1e-8)
    checkpoint = tmp_path / "weights.npz"
    checkpoint.write_bytes(native.training_checkpoint(model, 5))
    restored = native.load_training_model(checkpoint)
    assert restored.value_objective == "bce"
    model.value_objective = "mse"
    assert model.loss_gradients([example], weight_decay=0)[1]["bv"][0] == 0.


@pytest.mark.parametrize("pooling,mean_groups,objective,magic", [
    ("sum", False, "mse", b"CARDPV07"), ("mean", True, "bce", b"CARDPV09"),
])
def test_generation_initial_export(tmp_path, pooling, mean_groups, objective, magic):
    from learn_native import initial_teacher

    args = SimpleNamespace(initial_model=None, initial_checkpoint=None, schema=5, hidden=4, seed=19,
                           relation_pooling=pooling, mean_entity_groups=mean_groups, value_objective=objective,
                           opponent_features=False, transition_weight=0, stack_context="none")
    initial = initial_teacher(args, tmp_path)
    assert Path(initial["model"]).read_bytes()[:8] == magic
    assert native.checkpoint_pooling(initial["weights"]) == pooling
    assert native.checkpoint_value_objective(initial["weights"]) == objective
    assert initial_teacher(args, tmp_path) == initial
    args.relation_pooling = "sqrt"
    with pytest.raises(ValueError, match="pooling"):
        initial_teacher(args, tmp_path)


def test_export_rejects_mismatched_pooling(tmp_path):
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0, relation_pooling="mean")
    with pytest.raises(ValueError, match="relation pooling"):
        native.export_tactical(model, tmp_path / "weights.pv", 1, 5, "sum")


def test_empty_menu_is_a_value_only_training_example():
    model = native.TransitionPolicyValueModel(hidden=4, seed=19, transition_weight=0,
                                              relation_pooling="mean", mean_entity_groups=True)
    sample_with_menu = sample(model, 1)
    leaf = native.Example(sample_with_menu.state, (), np.empty(0), .75, np.empty(0), .75, policy_weight=0)
    loss, gradient = model.loss_gradients([leaf], weight_decay=0)
    assert loss["policy_loss"] == 0.
    assert loss["value_loss"] > 0.
    assert np.linalg.norm(gradient["wv"]) > 0.
    np.testing.assert_array_equal(gradient["wp"], 0.)
    leaf.policy_weight = 1.
    with pytest.raises(ValueError, match="policy target"):
        model.loss_gradients([leaf], weight_decay=0)
