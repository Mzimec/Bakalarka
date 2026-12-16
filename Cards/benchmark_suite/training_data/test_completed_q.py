"""Completed-Q audit and fitting target regressions."""
import numpy as np
import pytest
from audit_completed_q import audit_shard, summarize


def write(path, policy=(.25, .5, .25)):
    np.savez(path, visits=np.array([2, 6, 0], np.int32),
             completed_policy=np.array(policy, np.float32), actions_offsets=np.array([0, 3, 3]),
             policy_weight=np.array([1., 0.]), decision=np.array([0, 1]))


def test_audit_preserves_unvisited_mass(tmp_path):
    path = tmp_path / "sample.npz"
    write(path)
    count, rows = audit_shard(path)
    assert count == 2 and len(rows) == 1
    result = summarize(rows)
    assert result["unvisited_mass"] == pytest.approx(.25)
    assert result["total_variation"] == pytest.approx(.25)
    assert result["coverage"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("policy", [(0., .5, .25), (-.25, 1., .25), (float("nan"), .5, .5)])
def test_invalid_target_rejected(tmp_path, policy):
    path = tmp_path / "invalid.npz"
    write(path, policy)
    with pytest.raises(ValueError):
        audit_shard(path)


def test_shard_target_uses_same_visits_and_value():
    # Import the real training path used by both reference and packed fitting.
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from train_native import Shard
    shard = Shard.__new__(Shard)
    shard.policy_q_weight = shard.value_teacher_weight = 0.
    shard.td_values = None
    shard.data = dict(actions_offsets=np.array([0, 3, 3]), visits=np.array([2, 6, 0]),
                      completed_policy=np.array([.25, .5, .25], np.float32), outcome=np.array([1, -1]),
                      policy_weight=np.array([1., 0.]), value_weight=np.array([1., 1.]))
    shard.policy_target = "visits"
    old = shard.target(0)
    shard.policy_target = "completed-q"
    new = shard.target(0)
    np.testing.assert_allclose(old.policy, [.25, .75, 0.])
    np.testing.assert_allclose(new.policy, [.25, .5, .25])
    np.testing.assert_array_equal(old.visit_policy, new.visit_policy)
    assert old.outcome == new.outcome == 1.
    value_only = shard.target(1)
    assert len(value_only.policy) == 0 and value_only.policy_weight == 0 and value_only.outcome == -1.


