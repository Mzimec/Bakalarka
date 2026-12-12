"""Verify and summarize the matched-world Serra Angel comparison."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def decisions(path):
    ignored = {"cpu_seconds", "cpu_since_previous_observer"}
    return [{key: value for key, value in row.items() if key not in ignored}
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "life" in row]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    before, after = decisions(args.reference), decisions(args.replay)
    if not before or before != after:
        raise ValueError("The diagnostic replay changed a game decision or its recorded search")
    keys = ("turn", "seed", "mode", "world", "action", "visits", "wins", "losses",
            "draws", "value_sum", "opponent_turns", "cutoffs", "completed_responses", "opponent_life_sum")
    pairs = defaultdict(dict)
    for line in args.worlds.read_text().splitlines():
        if not line.startswith("PAIRED_ATTACK,"):
            continue
        values = [float(value) if key == "value_sum" else int(value)
                  for key, value in zip(keys, line.split(",")[1:], strict=True)]
        row = dict(zip(keys, values, strict=True))
        pair = pairs[tuple(row[key] for key in ("turn", "mode", "seed", "world"))]
        if row["action"] in pair:
            raise ValueError("Duplicate arm for a sampled world")
        pair[row["action"]] = row
    groups = defaultdict(dict)
    for (turn, mode, seed, world), pair in pairs.items():
        if pair.keys() != {0, 1} or pair[0]["visits"] != pair[1]["visits"] or not pair[0]["visits"]:
            raise ValueError(f"Unmatched runs at turn {turn}, mode {mode}, seed {seed}, world {world}")
        for arm in pair.values():
            if sum(arm[key] for key in ("wins", "losses", "draws", "cutoffs")) != arm["visits"]:
                raise ValueError("Every trajectory must be accounted for")
        groups[turn, mode].setdefault(seed, []).append(pair)
    if groups.keys() != {(turn, mode) for turn in (23, 27) for mode in range(3)}:
        raise ValueError("Missing either a root or a search mode")
    print(f"Matched {len(before)} decisions with the pinned replay")
    for (turn, mode), seeds in sorted(groups.items()):
        expected_visits = (16, 32, 128)[mode]
        if len(seeds) != 3 or any(len(worlds) != 4 for worlds in seeds.values()):
            raise ValueError(f"Expected three seeds with four worlds at turn {turn}, mode {mode}")
        matched = [pair for worlds in seeds.values() for pair in worlds]
        if any(pair[0]["visits"] != expected_visits for pair in matched):
            raise ValueError(f"Unexpected trajectory count at turn {turn}, mode {mode}")
        differences = [(p[1]["value_sum"] - p[0]["value_sum"]) / p[0]["visits"] for p in matched]
        visits = sum(pair[0]["visits"] for pair in matched)
        print(f"Turn {turn} mode {mode}, {len(matched)} matched worlds, "
              f"attack/skip/tied worlds {sum(d > 1e-9 for d in differences)}/"
              f"{sum(d < -1e-9 for d in differences)}/{sum(abs(d) <= 1e-9 for d in differences)}")
        for action, name in ((0, "skip"), (1, "attack")):
            data = [pair[action] for pair in matched]
            totals = {key: sum(row[key] for row in data)
                      for key in ("value_sum", "wins", "losses", "draws", "cutoffs",
                                  "opponent_turns", "completed_responses", "opponent_life_sum")}
            print(f'  {name} {visits} trajectories, Q {totals["value_sum"] / visits:.5f}, '
                  f'opponent life at tree leaf {totals["opponent_life_sum"] / visits:.2f}, '
                  f'next turn {totals["opponent_turns"]}, completed responses {totals["completed_responses"]}, '
                  f'win/loss/draw/cutoff {totals["wins"]}/{totals["losses"]}/{totals["draws"]}/{totals["cutoffs"]}')


if __name__ == "__main__":
    main()
