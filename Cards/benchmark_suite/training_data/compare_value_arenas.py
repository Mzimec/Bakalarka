"""Compare fixed-prior value experiments on identical mirrored game schedules."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean


SCORES = {"neural": 1., "baseline": 0., "draw": .5}
CUTOFFS = {"turn_limit", "decision_limit"}
MATCH_FIELDS = ("library_sha256", "baseline_sha256", "budget", "seed", "open_lists",
                "candidate_settings", "baseline_candidate_settings", "baseline_neural_leaf_weight",
                "bounded_candidate", "final_neural_value", "policy_only", "head_ablation",
                "baseline_head_ablation")


def load_lane(path):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    games = {}
    with (path / "games.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            game = json.loads(line)
            key = (game["matchup"], game["seed"], game["starting_seat"], game["neural_seat"])
            if key in games:
                raise ValueError(f"Duplicate game in {path}: {key}")
            if key[2] not in (0, 1) or key[3] not in (0, 1):
                raise ValueError(f"Invalid seat: {key}")
            if game["winner"] not in SCORES.keys() | CUTOFFS:
                raise ValueError(f"Unexpected outcome: {game['winner']}")
            games[key] = game["winner"]
    if not games or len(games) != 2 * summary["scheduled_pairs"]:
        raise ValueError(f"Incomplete game log: {path}")
    for key in games:
        if (*key[:3], 1 - key[3]) not in games:
            raise ValueError(f"Missing mirrored game: {key}")
    return summary, games


def validate_schedule(reference, candidate):
    left, right = reference[0], candidate[0]
    for field in MATCH_FIELDS:
        if field not in left or field not in right or left[field] != right[field]:
            raise ValueError(f"Mismatched or missing experiment setting: {field}")
    if reference[1].keys() != candidate[1].keys():
        raise ValueError("Game schedules differ")
    if (left["baseline_neural_leaf_weight"] != 0 or not left["baseline_sha256"]
            or not left["bounded_candidate"] or not left["final_neural_value"]
            or left["policy_only"] or left["head_ablation"] or left["baseline_head_ablation"]):
        raise ValueError("Expected bounded final-value search against a fixed material-leaf baseline")


def interval(outcome):
    return (SCORES[outcome], SCORES[outcome]) if outcome in SCORES else (0., 1.)


def bootstrap_interval(groups, repetitions, seed):
    rng = random.Random(seed)
    values = sorted(mean(value for group in groups.values() for value in rng.choices(group, k=len(group)))
                    for _ in range(repetitions))
    return [values[int(.025 * (repetitions - 1))], values[int(.975 * (repetitions - 1))]]


def compare_games(reference, candidate, repetitions=6000, seed=72):
    """Use complete mirrored pairs for inference; bound the effect of every cutoff separately."""
    if reference.keys() != candidate.keys() or not reference:
        raise ValueError("Game schedules differ or are empty")
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions")
    groups = defaultdict(list)
    pair_bounds = defaultdict(list)
    total = defaultdict(int)
    completed = defaultdict(int)
    for key in sorted(reference):
        matchup, _, _, seat = key
        if seat != 0:
            continue
        keys = (key, (*key[:3], 1))
        old, new = ([games[k] for k in keys] for games in (reference, candidate))
        total[matchup] += 1
        lows, highs = [], []
        for a, b in zip(old, new):
            alo, ahi = interval(a)
            blo, bhi = interval(b)
            lows.append(blo - ahi)
            highs.append(bhi - alo)
        pair_bounds[matchup].append((mean(lows), mean(highs)))
        if all(result in SCORES for result in old + new):
            completed[matchup] += 1
            groups[matchup].append(mean(SCORES[b] - SCORES[a] for a, b in zip(old, new)))
    if not total:
        raise ValueError("No mirrored pairs")
    rows = [value for group in groups.values() for value in group]
    bounds = [value for group in pair_bounds.values() for value in group]
    return dict(scheduled_pairs=sum(total.values()), common_completed_pairs=len(rows),
                reference_cutoffs=sum(value in CUTOFFS for value in reference.values()),
                candidate_cutoffs=sum(value in CUTOFFS for value in candidate.values()),
                paired_delta=mean(rows) if rows else None,
                paired_delta_bootstrap_95=bootstrap_interval(groups, repetitions, seed) if rows else None,
                all_scheduled_delta_bounds=[mean(lo for lo, _ in bounds), mean(hi for _, hi in bounds)],
                by_matchup={name: dict(scheduled_pairs=count, common_completed_pairs=completed[name],
                                       paired_delta=mean(groups[name]) if groups[name] else None,
                                       all_scheduled_delta_bounds=[mean(lo for lo, _ in pair_bounds[name]),
                                                                   mean(hi for _, hi in pair_bounds[name])])
                            for name, count in sorted(total.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--lane", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = load_lane(args.reference)
    results = []
    for path in args.lane:
        candidate = load_lane(path)
        validate_schedule(reference, candidate)
        results.append(dict(path=str(path), model_sha256=candidate[0]["model_sha256"],
                            neural_leaf_weight=candidate[0]["neural_leaf_weight"],
                            neural_values=candidate[0]["neural_values"],
                            prior_fallbacks=candidate[0]["heuristic_fallbacks"],
                            value_fallbacks=candidate[0]["heuristic_value_fallbacks"],
                            **compare_games(reference[1], candidate[1])))
    report = dict(reference=str(args.reference), reference_model_sha256=reference[0]["model_sha256"],
                  reference_neural_leaf_weight=reference[0]["neural_leaf_weight"],
                  seed=reference[0]["seed"], budget=reference[0]["budget"], comparisons=results,
                  interpretation="Score deltas are fractions, not percentages. Bootstrap conditions on common completed pairs; bounds include all scheduled games. No multiple-comparison correction.")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
