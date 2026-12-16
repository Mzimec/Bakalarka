import ctypes as c
import numpy as np
import pytest
from collect_fixed_policy import choose_roots, merge_labels, resolve_public_history


def test_select_width_buckets_deterministically():
    rows = [dict(id=i, width=w) for i, w in enumerate([2, 2, 2, 3, 5, 10, 11])]
    result = choose_roots(rows, 4, 17)
    assert result == choose_roots(rows, 4, 17)
    assert sorted(x['width'] for x in result)[:3] == [2, 3, 5]
    assert len({x['id'] for x in result}) == 4
    assert len(choose_roots(rows, 100, 17)) == len(rows)


def test_merge_real_visits_and_marginal_policies():
    a = dict(keys=[(1,), (2,), (3,)], visits=[4, 4, 0], q=[.5, -.5, 0.], policy=[.6, .3, .1])
    b = dict(keys=[(3,), (1,), (2,)], visits=[2, 2, 4], q=[1., -.5, .5], policy=[.4, .4, .2])
    out = merge_labels([a, b])
    np.testing.assert_array_equal(out['visits'], [6, 8, 2])
    np.testing.assert_allclose(out['q'], [1/6, 0., 1.])
    np.testing.assert_allclose(out['completed_policy'], [.5, .25, .25])
    assert out['root_value'] == 3/16


def test_menu_mismatch_not_silently_imputed():
    a = dict(keys=[(1,), (2,)], visits=[4, 4], q=[0., 0.], policy=[.5, .5])
    b = dict(a, keys=[(1,), (3,)])
    with pytest.raises(ValueError, match='menu changed'):
        merge_labels([a, b])


def test_invalid_target_rejected():
    a = dict(keys=[(1,), (2,)], visits=[4, 4], q=[0., 0.], policy=[.5, .3])
    with pytest.raises(ValueError, match='Invalid teacher labels'):
        merge_labels([a])


def test_first_root_has_empty_public_history():
    history_type = (c.c_int32 * 16) * 2
    public = resolve_public_history(c.POINTER(history_type)(), history_type, 0)
    assert bool(public)
    np.testing.assert_array_equal(np.ctypeslib.as_array(public.contents), np.zeros((2, 16)))


def test_bound_public_history_is_preserved():
    history_type = (c.c_int32 * 16) * 2
    summary = history_type()
    summary[1][3] = 7
    public = c.pointer(summary)
    assert resolve_public_history(public, history_type, 9) is public
    assert public.contents[1][3] == 7


def test_missing_history_after_first_action_is_not_masked():
    history_type = (c.c_int32 * 16) * 2
    with pytest.raises(RuntimeError, match='after 1 committed decisions'):
        resolve_public_history(c.POINTER(history_type)(), history_type, 1)
