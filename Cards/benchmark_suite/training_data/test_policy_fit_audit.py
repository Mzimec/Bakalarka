"""Fixed-policy fitting audit metrics."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from train_native import policy_audit_row, summarize_policy_audit


def test_exact_target_has_zero_kl():
    target = np.array([.2, .8])
    visits = np.array([.9, .1])
    row = policy_audit_row(target, visits, np.log(target))
    assert row["target_kl"] == pytest.approx(0.)
    assert row["target_top1"] == 1.
    assert row["visit_top1"] == 0.
    assert row["visit_kl"] > 0.
    assert row["target_mass_at_choice"] == .8


def test_uniform_baseline_and_ties():
    row = policy_audit_row(np.array([.5, .5, 0.]), np.array([.5, .5, 0.]), np.log(np.full(3, 1/3)))
    assert row["target_kl"] == pytest.approx(row["uniform_target_kl"])
    assert row["uniform_target_top1"] == pytest.approx(2/3)
    assert row["target_top1"] == 1.


def test_aggregation_and_empty():
    first = policy_audit_row(np.array([.2, .8]), np.array([.5, .5]), np.log(np.array([.2, .8])))
    second = policy_audit_row(np.array([.2, .8]), np.array([.5, .5]), np.log(np.array([.8, .2])))
    result = summarize_policy_audit([first, second])
    assert result["positions"] == 2
    assert result["target_top1"] == .5
    assert result["target_kl"] == pytest.approx((first["target_kl"] + second["target_kl"])/2)
    with pytest.raises(ValueError):
        summarize_policy_audit([])


def test_evaluate_preserves_legacy_rows_and_skips_masked(monkeypatch):
    from types import SimpleNamespace
    import train_native as trainer
    monkeypatch.setattr(trainer, "batch_inputs", lambda batch: batch)
    batch = [SimpleNamespace(policy_weight=1., value_weight=0., policy=np.array([.2, .8]),
                             visit_policy=np.array([.9, .1])),
             SimpleNamespace(policy_weight=0., value_weight=0.)]
    model = SimpleNamespace(predict_batch=lambda rows: [(np.log([.2, .8]), 0.), ([], 0.)])
    audit = []
    legacy = trainer.evaluate(model, batch)
    scored = trainer.evaluate(model, batch, audit)
    assert scored == legacy
    assert len(audit) == 1 and audit[0]["target_kl"] == pytest.approx(0.)
    assert scored[1] == (None,) * 10
