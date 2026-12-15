"""Pure-Python regressions for the paired neutral candidate benchmark."""
from copy import deepcopy
import pytest
from benchmark_neutral_candidates import (audit_errors, game_score, gumbel_lane_settings,
                                         lane_configuration, parity_signature, schedule, summarize)


@pytest.mark.parametrize("lane,seat,modes,widths", [
    ("gumbel-ranked", 0, [5,0], [0,0]),
    ("gumbel-ranked", 1, [0,5], [0,0]),
    ("gumbel-macro", 0, [6,4], [64,64]),
    ("gumbel-macro", 1, [4,6], [64,64]),
    ("q20-ranked", 0, [7,0], [0,0]),
    ("q20-ranked", 1, [0,7], [0,0]),
    ("q20-macro", 0, [8,4], [64,64]),
    ("q20-macro", 1, [4,8], [64,64]),
    ("combined-zero-ranked", 0, [9,0], [0,0]),
    ("combined-zero-ranked", 1, [0,9], [0,0]),
    ("combined-zero-macro", 0, [10,4], [64,64]),
    ("combined-zero-macro", 1, [4,10], [64,64]),
    ("neural-macro", 0, [4,0], [64,0]),
    ("atomic", 1, [0,1], [0,0]),
])
def test_lane_configuration(lane, seat, modes, widths):
    assert lane_configuration(lane, seat, 64) == (modes, widths)


@pytest.mark.parametrize("preset,expected", [
    ("gumbel", (16, 2., 1., 0., False)),
    ("q20", (16, 20., 1., 0., False)),
    ("combined-zero", (8, 10., 0., 50., True)),
])
def test_match_preset_metadata(preset, expected):
    ranked = gumbel_lane_settings(preset + "-ranked")
    assert ranked == gumbel_lane_settings(preset + "-macro")
    assert tuple(ranked[k] for k in ("max_candidates", "q_scale", "noise_scale", "visit_offset", "world_aware")) == expected
    assert not ranked["completed_q"]
    assert gumbel_lane_settings("neural-macro") is None


def row(seat=0, status=0, lost=2, seed=10):
    return dict(matchup="white/blue",seed=seed,starter=0,neutral_seat=seat,
                ok=True,failure=None,observer_error="",committed_decisions=5,trace_sha256="abc",wall_seconds=1.5,
                report=dict(status=status,lost_players=lost,turn=3,decisions=[2,3],searches=[1,1],
                            trajectories=[32,32],advances=[80,80]),opening=[{},{}],
                postgame=[dict(searches=1,elapsed_ns=1_000_000,root_actions=4,covered_actions=3,max_root_actions=4),
                          dict(searches=1,elapsed_ns=2_000_000,root_actions=10,covered_actions=8,max_root_actions=10)])


def test_schedule():
    games=list(schedule([("white","blue"),("white","black")],100,2))
    assert len(games)==16 and len(set(games))==16
    assert games[0]==(("white","blue"),100,0,0)
    assert games[1]==(("white","blue"),100,0,1)
    assert games[-1]==(("white","black"),10101,0,1)


@pytest.mark.parametrize("seat,lost,expected",[(0,1,0),(0,2,1),(1,1,1),(1,2,0)])
def test_score(seat,lost,expected):
    assert game_score(row(seat,lost=lost))==expected


@pytest.mark.parametrize("status",[2,3,4,5,6])
def test_incomplete_is_not_draw(status):
    assert game_score(row(status=status,lost=0)) is None


def test_terminal_draw():
    assert game_score(row(status=1,lost=3))==.5
    assert game_score(row(status=1,lost=0)) is None
    assert "invalid_terminal_report" in audit_errors(row(status=1,lost=0))


def test_failure_boundary():
    r=row(status=4,lost=0)
    r["failure"]=dict(root_id=5,kind_name="policy",status_name="unsupported_request")
    assert audit_errors(r)==["strict_inference_rejected"]
    r["failure"]["root_id"]=4
    assert "invalid_rejection_boundary" in audit_errors(r)


def test_unknown_native_error():
    r=row(status=6,lost=0)
    assert "native_match_failed_without_inference_diagnostic" in audit_errors(r)
    r["ok"]=False
    assert "native_call_rejected" in audit_errors(r)


def test_fallback_is_error():
    r=row()
    r["postgame"][0]["heuristic_priors"]=1
    assert "heuristic_evaluation_committed" in audit_errors(r)
    summary=summarize([r,row(1,lost=1)])
    assert summary["complete_mirrored_pairs"]==0
    assert summary["neutral_score_bounds"]==[.5,1.]


def test_decision_count():
    r=row(); r["committed_decisions"]=4
    assert "decision_count_mismatch" in audit_errors(r)


def test_paired_aggregate():
    result=summarize([row(0,lost=2),row(1,lost=1),row(0,lost=1,seed=11),row(1,lost=2,seed=11)])
    assert result["neutral_score_on_complete_pairs"]==.5
    assert result["neutral_score_bounds"]==[.5,.5]
    assert result["complete_mirrored_pairs"]==2
    assert result["work"]["neutral"]["mean_search_ms"]==1.5
    assert result["work"]["neutral"]["mean_root_actions"]==7
    assert result["work"]["neutral"]["root_coverage"]==11/14
    assert result["work"]["neutral"]["totals"]["max_root_actions"]==10


def test_capped_pair_and_bounds():
    result=summarize([row(0,lost=2),row(1,status=2,lost=0)])
    assert result["terminal_games"]==1
    assert result["complete_mirrored_pairs"]==0
    assert result["neutral_score_on_complete_pairs"] is None
    assert result["neutral_score_bounds"]==[.5,1.]
    assert result["errors"]=={}


@pytest.mark.parametrize("rows",[[row(0)],[row(0),row(0)]])
def test_invalid_pair(rows):
    with pytest.raises(ValueError):
        summarize(rows)


def test_parity_ignores_timing_not_trace():
    r=row(); other=deepcopy(r); other["wall_seconds"]=2
    assert parity_signature(r)==parity_signature(other)
    other["trace_sha256"]="def"
    assert parity_signature(r)!=parity_signature(other)
