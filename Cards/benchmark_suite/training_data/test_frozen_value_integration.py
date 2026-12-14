"""Check the head-only update against the actual tactical model and checkpoint loader."""

import numpy as np
import pytest

from test_relation_pooling import native, tactical_example
from value_head_diagnostics import HEAD, initialize_head, reset_adam, value_head_loss


@pytest.mark.parametrize("mode", ("existing", "random"))
def test_frozen_head_refit_preserves_real_policy_and_checkpoint(tmp_path, mode):
    model = native.TransitionPolicyValueModel(hidden=8, seed=13, transition_weight=0., relation_pooling="mean",
                                              mean_entity_groups=True, stack_context="entity-mean")
    examples = [tactical_example(model, (1., -.2), 1.), tactical_example(model, (-1., .3), -1.)]
    items = [(example.state, example.actions) for example in examples]
    before = model._forward(items)
    logits, states = before["logits"].copy(), before["hs"].copy()
    frozen = {key: value.copy() for key, value in model.weights.items() if key not in HEAD}
    initialize_head(model, mode, 71)
    value_before = model._forward(items)["values"].copy()
    labels = np.asarray([example.outcome for example in examples])

    def head_gradients(batch, *, weight_decay, value_weight):
        return value_head_loss(model.weights, *batch, weight_decay=weight_decay, value_weight=value_weight)

    model.loss_gradients = head_gradients
    for _ in range(5):
        model.train_batch((states, labels), learning_rate=.001)
    after = model._forward(items)
    np.testing.assert_array_equal(after["logits"], logits)
    np.testing.assert_array_equal(after["hs"], states)
    assert not np.array_equal(after["values"], value_before)
    for key, expected in frozen.items():
        np.testing.assert_array_equal(model.weights[key], expected)

    reset_adam(model)
    checkpoint = tmp_path / "refitted.npz"
    checkpoint.write_bytes(native.training_checkpoint(model, 5))
    restored = native.load_training_model(checkpoint)
    assert restored.step == 0
    assert all(not np.any(v) for moments in (restored.first, restored.second) for v in moments.values())
    restored_forward = restored._forward(items)
    np.testing.assert_array_equal(restored_forward["logits"], logits)
    np.testing.assert_array_equal(restored_forward["values"], after["values"])
