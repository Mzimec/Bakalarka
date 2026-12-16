import pytest
from audit_fixed_teacher import audit, compare, grouped


def row(seed, preset, counts, qs, selected=0, keys=None, policy_keys=None, position='p'):
    keys = list(range(len(counts))) if keys is None else keys
    policy_keys = keys if policy_keys is None else policy_keys
    return dict(position_id=position, slate='macro', seed=seed, preset=preset,
                budget=sum(counts), trajectories=sum(counts), elapsed_ns=1000000,
                coverage=sum(n > 0 for n in counts) / len(counts), world_fingerprint=seed,
                selected_policy_key=[policy_keys[selected]], arms=[dict(key=[k], policy_key=[p], visits=n,
                mean_value=q, selected=i == selected) for i, (k, p, n, q) in enumerate(zip(keys, policy_keys, counts, qs))])


def test_grouping_preserves_visits_and_values():
    groups, choice = grouped(row(1, 'puct', [2, 6, 8], [1., 0., -.5], 1, policy_keys=[0, 0, 1]))
    assert groups == {(0,): [8, 2.], (1,): [8, -4.]}
    assert choice == (0,)


def test_cross_seed_reference_detects_disagreement():
    a = row(1, 'reference', [12, 4], [.5, -.5])
    b = row(2, 'reference', [4, 12], [-.5, .5], 1)
    result = compare(a, b, 4)
    assert result['regret'] == 1.
    assert result['visit_tv'] == .5
    assert not result['choice_agreement']
    assert result['distinct_world_fingerprint']
    assert compare(a, b, 8)['regret'] is None


def test_different_slates_do_not_get_tv():
    a = row(1, 'reference', [8, 8], [0., 0.], keys=[0, 1])
    b = row(2, 'reference', [8, 8], [0., 0.], keys=[1, 2])
    result = compare(a, b, 4)
    assert result['visit_tv'] is None
    assert result['regret'] is None
    assert result['menu_jaccard'] == pytest.approx(1/3)


def test_audit_separates_same_and_cross_seed():
    rows = [row(1, 'reference', [12, 4], [.5, -.5]), row(2, 'reference', [4, 12], [-.5, .5], 1),
            row(1, 'puct', [6, 2], [.4, -.4]), row(2, 'puct', [2, 6], [-.4, .4], 1)]
    result = audit(rows, 4)
    assert result['unique_positions'] == 1
    assert result['reference_by_slate']['macro']['cross_seed_stability']['mean_regret'] == 1.
    lane = result['results'][0]
    assert lane['same_seed_reference']['mean_regret'] == 0.
    assert lane['cross_seed_reference']['mean_regret'] == 1.
    assert lane['repeat_seed_stability']['choice_agreement'] == 0.
    with pytest.raises(ValueError, match='Duplicate search'):
        audit(rows + [rows[0]], 4)
    with pytest.raises(ValueError, match='missing'):
        audit(rows[1:], 4)


def test_reject_inconsistent_budget():
    a = row(1, 'puct', [8, 8], [0., 0.])
    a['trajectories'] += 1
    with pytest.raises(ValueError, match='visit total'):
        grouped(a)
