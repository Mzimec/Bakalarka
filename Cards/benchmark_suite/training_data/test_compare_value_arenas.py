import json

import pytest

from compare_value_arenas import compare_games, load_lane, validate_schedule, MATCH_FIELDS


def schedule(*pairs):
    return {("white/blue", i, 0, seat): outcome for i, pair in enumerate(pairs) for seat, outcome in enumerate(pair)}


def test_paired_delta_and_cutoff_bounds():
    old = schedule(("baseline", "draw"), ("neural", "turn_limit"))
    new = schedule(("neural", "draw"), ("baseline", "decision_limit"))
    result = compare_games(old, new, 100)
    assert result["common_completed_pairs"] == 1
    assert result["paired_delta"] == .5
    assert result["paired_delta_bootstrap_95"] == [.5, .5]
    assert result["all_scheduled_delta_bounds"] == [-.25, .25]
    assert result["reference_cutoffs"] == result["candidate_cutoffs"] == 1


def test_all_cutoffs_no_point_estimate():
    result = compare_games(schedule(("turn_limit", "draw")), schedule(("decision_limit", "draw")), 100)
    assert result["paired_delta"] is None
    assert result["paired_delta_bootstrap_95"] is None
    assert result["all_scheduled_delta_bounds"] == [-.5, .5]


def test_identical_completed_lanes():
    games = schedule(("neural", "baseline"), ("draw", "draw"))
    result = compare_games(games, games, 100)
    assert result["paired_delta"] == 0
    assert result["all_scheduled_delta_bounds"] == [0, 0]


def test_different_schedule_rejected():
    with pytest.raises(ValueError, match="schedules"):
        compare_games(schedule(("draw", "draw")), schedule(("draw", "draw"), ("draw", "draw")), 100)


def test_loader_rejects_duplicate_games(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"scheduled_pairs": 1}))
    row = dict(matchup="white/blue", seed=1, starting_seat=0, neural_seat=0, winner="draw")
    (tmp_path / "games.jsonl").write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_lane(tmp_path)


def test_schedule_checks_settings():
    summary = dict.fromkeys(MATCH_FIELDS)
    summary.update(baseline_neural_leaf_weight=0, baseline_sha256="fixed", bounded_candidate=True,
                   final_neural_value=True, seed=1)
    games = schedule(("draw", "draw"))
    validate_schedule((summary, games), (summary.copy(), games))
    with pytest.raises(ValueError, match="seed"):
        validate_schedule((summary, games), (dict(summary, seed=2), games))


def test_refit_provenance(tmp_path):
    from run_value_arenas import check_refit, digest, build_lanes, EVALUATOR
    model = tmp_path / "candidate.pv"
    model.write_bytes(b"refitted")
    report = dict(original_model_sha256="original", selected_model_sha256=digest(model),
                  head_initialization="existing", policy_logits_unchanged_python=True, policy_logits_unchanged_native=True)
    (tmp_path / "fit-summary.json").write_text(json.dumps(report))
    assert check_refit(tmp_path, "original", "existing") == model
    assert len(build_lanes(model, model, model)) == 7
    assert EVALUATOR.parts[-3:] == ("Cards", "tools", "evaluate_native_prior.py")
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="provenance"):
        check_refit(tmp_path, "original", "existing")
