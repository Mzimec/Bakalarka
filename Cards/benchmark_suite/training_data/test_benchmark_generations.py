import json

from benchmark_generations import audit, select


def test_directed_arena_counts_caps_without_assuming_their_outcome(tmp_path):
    log = tmp_path / "games.jsonl"
    games = [dict(matchup="white/blue", seed=17, starting_seat=0, neural_seat=seat, winner=winner,
                  turns=turn, seconds=2, neural_priors=10, prior_fallbacks=0, neural_values=10,
                  value_fallbacks=0, baseline_priors=10, baseline_prior_fallbacks=0,
                  baseline_values=10, baseline_value_fallbacks=0)
             for seat, winner, turn in ((0, "neural", 20), (1, "turn_limit", 51))]
    log.write_text("\n".join(map(json.dumps, games)), encoding="utf-8")
    report = audit(log)
    assert report["scheduled_pairs"] == 1
    assert report["completed_pairs"] == 0
    assert report["total"]["all_game_score_bounds"] == [.5, 1.]
    assert report["blue"]["plays-blue"]["turn_caps"] == 1
    assert report["blue"]["against-blue"]["wins"] == 1
    assert report["directed_matchups"]["white/blue"]["decisive_win_rate"] == 1.


def test_predecessor_uses_candidate_even_when_promotion_failed():
    initial = {"model": "initial.pv"}
    first = {"number": 1, "candidate": {"model": "first.pv"}, "decision": "incumbent-retained"}
    second = {"number": 2, "candidate": {"model": "second.pv"}}
    state = {"options": {"initial": initial}, "best": initial, "generations": [first, second]}
    assert select(state, 1) == (first, initial)
    assert select(state) == (second, first["candidate"])
