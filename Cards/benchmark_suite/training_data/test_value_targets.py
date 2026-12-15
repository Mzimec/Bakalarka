import numpy as np
import pytest
from value_targets import make_targets, LANES


def data():
    return dict(outcome=np.array([1., 1., 1., -1., 1., 1.]),
                decision_id=np.array([1, 3, 5, 1, -1, 7]),
                seeds=np.array([1, 1, 1, 2, 1, 1]), seats=np.zeros(6),
                value_weight=np.array([1, 1, 1, 1, 1, 0]),
                actions_offsets=np.array([0, 2, 4, 6, 8, 8, 10]),
                root_value=np.array([.2, .4, .6, -.2, 0., .9]),
                context_flags=np.zeros(6, dtype=int))


def test_mc():
    d = data()
    t, _ = make_targets(d, np.zeros(6), *LANES['mc'])
    np.testing.assert_array_equal(t, d['outcome'])


def test_search():
    t, r = make_targets(data(), np.zeros(6), 'search', .5)
    np.testing.assert_allclose(t, [.6, .7, .8, -.6, 1, 1])
    assert r['changed'] == 4


def test_td():
    t, r = make_targets(data(), np.zeros(6), 'td-search', .5)
    np.testing.assert_allclose(t, [.6, .8, 1, -1, 1, 1])
    assert r['links'] == 2


def test_frozen():
    t, _ = make_targets(data(), np.array([0, -.2, -.4, 0, 0, 0]), 'td-frozen', .5)
    np.testing.assert_allclose(t, [.05, .3, 1, -1, 1, 1])


def test_cheap():
    d = data(); d['context_flags'][2] = 4
    t, _ = make_targets(d, np.zeros(6), 'td-search', .5)
    np.testing.assert_allclose(t, [.7, 1, 1, -1, 1, 1])


def test_lambda_one():
    d = data(); t, _ = make_targets(d, np.zeros(6), 'td-search', 1.)
    np.testing.assert_array_equal(t, d['outcome'])


def test_seats():
    d = data(); d['seats'][1] = 1
    t, _ = make_targets(d, np.zeros(6), 'td-search', 0.)
    np.testing.assert_allclose(t, [.6, 1, 1, -1, 1, 1])


def test_duplicate():
    d = data(); d['decision_id'][1] = 1
    with pytest.raises(ValueError, match='Duplicate'):
        make_targets(d, np.zeros(6), 'td-search', .5)


def test_masked_cutoff():
    d = data(); d['outcome'][5] = .3
    make_targets(d, np.zeros(6), 'td-search', .5)
    d['value_weight'][5] = 1
    with pytest.raises(ValueError, match='Unmasked'):
        make_targets(d, np.zeros(6), 'td-search', .5)
