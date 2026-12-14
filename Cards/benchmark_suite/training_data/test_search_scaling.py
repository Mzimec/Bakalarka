"""Numerical regression tests; no native DLL or checkpoint required."""
import math

import pytest

from benchmark_search_scaling import (Metrics, aggregate_telemetry, paired_score,
                                      paired_rows, root_metrics)


def test_uniform_visits():
    row = root_metrics([2, 2, 2, 2], [-1, 0, 0.5, 1])
    assert row['normalized_entropy'] == pytest.approx(1)
    assert row['effective_actions'] == pytest.approx(4)
    assert row['coverage'] == 1
    assert row['top_visit_share'] == 0.25
    assert row['q_range'] == 2
    assert row['q_top_gap'] == 0.5


def test_unvisited_rows_do_not_enter_q_statistics():
    row = root_metrics([9, 1, 0, 0], [0.2, -0.8, float('nan'), 0.99])
    assert row['visited_actions'] == 2
    assert row['coverage'] == 0.5
    assert row['top_visit_share'] == 0.9
    assert row['q_range'] == 1
    assert row['weighted_q'] == pytest.approx(0.1)
    assert row['weighted_q_std'] == pytest.approx(0.3)
    assert row['normalized_entropy'] == pytest.approx(-(0.9*math.log(0.9)+0.1*math.log(0.1))/math.log(4))


def test_zero_and_single_visited():
    assert root_metrics([0, 0], [0, 0]) is None
    row = root_metrics([3, 0], [0.5, 0])
    assert row['q_range'] is None
    assert row['q_top_gap'] is None
    assert row['weighted_q_std'] == 0
    assert row['top_visit_share'] == 1
    assert root_metrics([1], [0])['normalized_entropy'] == 0


@pytest.mark.parametrize('visits,values', [([1], []), ([-1], [0]), ([1], [float('nan')]), ([1], [2])])
def test_bad_root_rows(visits, values):
    with pytest.raises(ValueError):
        root_metrics(visits, values)


def game(seed, seat, winner, matchup='W/U'):
    return dict(matchup=matchup, seed=seed, starting_seat=0, candidate_seat=seat, winner=winner)


def test_mirrored_pairs_and_bootstrap():
    games = [game(1, 0, 'candidate'), game(1, 1, 'baseline'),
             game(2, 0, 'candidate'), game(2, 1, 'candidate')]
    summary = paired_score(games, bootstrap_samples=1000)
    assert summary['conditional_pair_score'] == 0.75
    assert summary['delta_vs_half'] == 0.25
    assert summary['all_scheduled_score_bounds'] == [0.75, 0.75]
    assert summary['paired_bootstrap_95'] == [0.5, 1]


def test_cutoffs_not_scored_as_losses_or_draws():
    games = [game(1, 0, 'candidate'), game(1, 1, 'draw'),
             game(2, 0, 'candidate'), game(2, 1, 'turn_limit')]
    summary = paired_score(games)
    assert summary['completed_pairs'] == 1
    assert summary['completed_games'] == 3
    assert summary['conditional_pair_score'] == 0.75
    assert summary['all_scheduled_score_bounds'] == [0.625, 0.875]
    assert summary['paired_bootstrap_95'] is None


def test_schedule_validation():
    with pytest.raises(ValueError):
        paired_rows([game(1, 0, 'candidate')])
    with pytest.raises(ValueError):
        paired_rows([game(1, 0, 'candidate'), game(1, 0, 'candidate')])


def test_root_telemetry_uses_root_count_weighting():
    a, b = Metrics(), Metrics()
    a.add({'coverage': 1, 'q_range': None})
    b.add({'coverage': 0.25, 'q_range': 1})
    b.add({'coverage': 0.25, 'q_range': 0.5})
    games = [dict(counters={role: {'searches': n} for role in ('candidate', 'baseline')},
                  root_metrics={role: {'all': metric.export()} for role in ('candidate', 'baseline')})
             for n, metric in [(1,a),(2,b)]]
    result = aggregate_telemetry(games)['candidate']
    assert result['counters']['searches'] == 3
    assert result['groups']['all']['coverage'] == {'mean': 0.5, 'count': 3}
    assert result['groups']['all']['q_range'] == {'mean': 0.75, 'count': 2}
