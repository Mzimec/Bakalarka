"""Pure Python checks for strict-mode diagnostic ABI and matched-prefix validator."""
import ctypes as c
from copy import deepcopy
import pytest
from benchmark_strict_neural import compare_pair, summarize
from strict_neural import NativeNeuralFailure, failure_details


def completed():
    return dict(report={"status": 0}, failure=None, postgame={}, opening={}, first_fallback=None,
                committed_decisions=50, trace_sha256="full")


def rejected(kind=2):
    permissive, strict = completed(), completed()
    permissive["first_fallback"] = dict(root_id=10, prefix_sha256="prefix", heuristic_priors=int(kind == 1),
                                        heuristic_values=int(kind == 2))
    strict.update(report={"status": 4}, committed_decisions=10, trace_sha256="prefix",
                  failure=dict(kind=kind, root_id=10, root_phase=4, kind_name="policy" if kind == 1 else "value",
                               status_name="skipped_untap"))
    return permissive, strict


def test_abi():
    assert c.sizeof(NativeNeuralFailure) == 56
    assert failure_details(NativeNeuralFailure()) is None
    failure = NativeNeuralFailure(kind=2, status=10, root_id=17)
    assert failure_details(failure)["status_name"] == "skipped_untap"
    assert failure_details(failure)["kind_name"] == "value"


@pytest.mark.parametrize("kind,status", [(1, 0), (3, 1), (2, 11), (-1, 2)])
def test_invalid_failure(kind, status):
    with pytest.raises(ValueError):
        failure_details(NativeNeuralFailure(kind=kind, status=status))


def test_identical():
    assert compare_pair(completed(), completed()) == "identical"


@pytest.mark.parametrize("kind", [1, 2])
def test_rejection(kind):
    assert compare_pair(*rejected(kind)) == "rejected_before_commit"


@pytest.mark.parametrize("field,value", [("trace_sha256", "wrong"), ("committed_decisions", 11),
                                          ("report", {"status": 0}), ("postgame", {"heuristic_values": 1})])
def test_mismatched_abort(field, value):
    p, s = rejected()
    s[field] = value
    with pytest.raises(ValueError):
        compare_pair(p, s)


def test_failed_search_never_accepted_as_completed():
    p, _ = rejected()
    with pytest.raises(ValueError):
        compare_pair(p, completed())


def test_legacy_without_fallback_cannot_differ():
    p, s = completed(), completed()
    s["trace_sha256"] = "different"
    with pytest.raises(ValueError):
        compare_pair(p, s)


def test_summary():
    p, s = rejected()
    rows = [dict(matchup="blue/red", seed=1, starter=0, permissive=p, strict=s,
                 comparison="rejected_before_commit")]
    result = summarize(rows)
    assert result["first_failure_reasons"] == {"value/skipped_untap": 1}
    assert result["failures"][0]["root_id"] == 10
