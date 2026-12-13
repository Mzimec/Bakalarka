"""Verify the tactical policy target gate and collision accounting."""

from dataclasses import replace

from fit_tactical_positions import Sample, action_projection_inputs, collision_report
from tactical_training_data import native, summarize_policy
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
