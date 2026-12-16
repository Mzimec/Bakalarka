from copy import deepcopy
import pytest
from benchmark_gumbel_calibration import PRESETS, DEFAULT_PRESETS, reference_metrics, summarize, selected


def row(key, group, visits, value, chosen=0):
    return dict(key=[key], policy_key=[group], visits=visits, mean_value=value, selected=chosen, plan_fingerprint=key)


def test_reference_metrics_distinguishes_compound_and_policy():
    ref = [row(1, 1, 8, .25, 1), row(2, 1, 8, .75), row(3, 3, 8, .1)]
    probe = deepcopy(ref)
    probe[0]['selected'], probe[1]['selected'] = 0, 1
    m = reference_metrics(probe, ref, 4)
    assert not m['raw_agreement'] and m['policy_agreement']
    assert m['reference_regret'] == 0
    assert m['reference_policy_q'] == .5


def test_reference_unsupported_not_imputed():
    ref = [row(1, 1, 8, .5, 1), row(2, 2, 1, -.5)]
    probe = [row(1, 1, 4, .5), row(2, 2, 4, .5, 1)]
    m = reference_metrics(probe, ref, 4)
    assert m['reference_q'] is None and m['reference_regret'] is None
    assert m['reference_policy_regret'] is None


def test_mismatched_slate_rejected():
    with pytest.raises(ValueError, match='slate'):
        reference_metrics([row(1, 1, 8, .5, 1)], [row(2, 2, 8, .5, 1)], 4)


def test_mismatched_group_rejected():
    with pytest.raises(ValueError, match='grouping'):
        reference_metrics([row(1, 2, 8, .5, 1)], [row(1, 1, 8, .5, 1)], 4)


def test_unvisited_selected_rejected():
    with pytest.raises(ValueError):
        selected([row(1, 1, 0, 0., 1)])


def test_summary_retains_missing_reference_and_seed_instability():
    common = dict(slate='macro', budget=32, preset='legacy', position_id='p0',
                  raw_agreement=False, policy_agreement=True, reference_regret=None,
                  reference_policy_regret=.1, elapsed_ns=1000000, coverage=.5, min_elimination_worlds=1)
    result = summarize([dict(common, selected_plan_fingerprint=1), dict(common, selected_plan_fingerprint=2)])[0]
    assert result['positions'] == 1 and result['searches'] == 2
    assert result['unstable_positions'] == 1 and result['multi_seed_positions'] == 1
    assert result['supported_raw'] == 0 and result['mean_reference_regret'] is None
    assert result['supported_policy'] == 2 and result['mean_policy_regret'] == .1


def test_presets_include_legacy_and_world_aware():
    assert PRESETS['legacy'] == (16, 0, 2., 1., 0.)
    assert PRESETS['worlds'][1] == 1
    assert set(DEFAULT_PRESETS) <= PRESETS.keys()


def test_mismatched_compound_plan_rejected():
    ref = [row(1, 1, 8, .5, 1)]
    probe = deepcopy(ref)
    probe[0]['plan_fingerprint'] = 999
    with pytest.raises(ValueError, match='Compound plan'):
        reference_metrics(probe, ref, 4)


@pytest.mark.parametrize("budget, expected", [(32, 1.), (128, 1.), (512, .5), (2048, .25), (4096, 2 ** -.5 / 4)])
def test_budget_noise_changes_only_noise(budget, expected):
    from benchmark_gumbel_calibration import preset_for_budget
    settings = preset_for_budget("q20-budget", budget)
    assert settings == pytest.approx((16, 0, 20., expected, 0.))
    assert PRESETS["q20-budget"] == PRESETS["q20"]


def test_adaptive_presets_isolate_visit_scaling():
    from benchmark_gumbel_calibration import preset_for_budget
    for budget in (128, 512, 2048):
        for scale in (10, 20):
            base = preset_for_budget(f"q{scale}", budget)
            adaptive = preset_for_budget(f"q{scale}-adaptive", budget)
            assert adaptive == (*base[:4], 50.)
        assert preset_for_budget("q20-noise-zero", budget) == (16, 0, 20., 0., 0.)
        for name in DEFAULT_PRESETS:
            assert preset_for_budget(name, budget) == PRESETS[name]


def test_budget_preset_rejects_nonpositive_budget():
    from benchmark_gumbel_calibration import preset_for_budget
    with pytest.raises(ValueError, match="positive"):
        preset_for_budget("q20-budget", 0)
