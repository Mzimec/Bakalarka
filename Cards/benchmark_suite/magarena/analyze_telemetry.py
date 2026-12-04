"""Summarize fresh MCTS updates, reused visits and early wins from Magarena duel logs."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from statistics import mean, median


CACHE = re.compile(r"^MCTS cached=(\d+)$")
UPDATE = re.compile(r"^MCTS cheat=(false|true).*\bphase=(\S+) sims=(\d+) time=(\d+)$")
SELECTED = re.compile(r"^\* \[\d+/\d+/(\?|(?:win|lose):\d+)\]")


@dataclass(frozen=True)
class Search:
    cached: int
    phase: str
    updates: int
    milliseconds: int
    result: str


def read_log(path):
    """Keep the cache count, update counter and selected action from the same search."""
    cache = header = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := CACHE.fullmatch(line):
            if cache is not None or header is not None:
                raise ValueError(f"{path}: incomplete search before {line}")
            cache = int(match[1])
        elif match := UPDATE.fullmatch(line):
            cheat, phase, updates, milliseconds = match.groups()
            if cheat != "false" or cache is None or header is not None:
                raise ValueError(f"{path}: invalid or cheating MCTS search")
            header = cache, phase, int(updates), int(milliseconds)
            cache = None
        elif header is not None and (match := SELECTED.match(line)):
            yield Search(*header, match[1].split(":")[0])
            header = None
    if cache is not None or header is not None:
        raise ValueError(f"{path}: incomplete final search")


def read_run(directory):
    games = [json.loads(line) for line in (directory / "games.jsonl").read_text(encoding="utf-8").splitlines()]
    searches = []
    for game in games:
        if "error" in game:
            raise ValueError(f"{directory}: a duel failed")
        name = f"{'-'.join(game['decks'])}-{game['seed']}-{game['start']}"
        path = directory / game["variant"] / name / "magarena-mcts.log"
        rows = list(read_log(path))
        if ([row.updates for row in rows] != game["magarena_tree_updates"]
                or [row.milliseconds for row in rows] != game["magarena_search_ms"]):
            raise ValueError(f"{path}: telemetry differs from games.jsonl")
        searches.extend(rows)
    return len(games), searches


def describe(searches):
    if not searches:
        return {"searches": 0}
    updates = [row.updates for row in searches]
    elapsed = [row.milliseconds for row in searches]
    return {
        "searches": len(searches),
        "mean_updates": mean(updates),
        "median_updates": median(updates),
        "median_cached_visits": median(row.cached for row in searches),
        "median_ms": median(elapsed),
        "updates_per_second": 1000 * sum(updates) / sum(elapsed) if any(elapsed) else None,
        "single_update": updates.count(1),
    }


def report(searches, min_full_ms):
    full = [row for row in searches if row.milliseconds >= min_full_ms]
    early = [row for row in searches if row.milliseconds < min_full_ms]
    early_wins = [row for row in early if row.result == "win"]
    return {
        "all": describe(searches),
        "with_cached_visits": sum(row.cached > 0 for row in searches),
        "full": describe(full),
        "full_cold": describe([row for row in full if not row.cached]),
        "full_warm": describe([row for row in full if row.cached]),
        "early_chosen_win": describe(early_wins),
        "early_chosen_win_cold": describe([row for row in early_wins if not row.cached]),
        "early_chosen_win_warm": describe([row for row in early_wins if row.cached]),
        "early_other": describe([row for row in early if row.result != "win"]),
        "full_by_phase": {
            phase: describe([row for row in full if row.phase == phase])
            for phase in sorted({row.phase for row in full})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--min-full-ms", type=int, default=900)
    args = parser.parse_args()
    if args.min_full_ms < 1:
        parser.error("--min-full-ms must be positive")
    games = 0
    searches = []
    for directory in args.runs:
        count, rows = read_run(directory)
        games += count
        searches.extend(rows)
    print(json.dumps({"games": games, "min_full_ms": args.min_full_ms,
                      **report(searches, args.min_full_ms)}, indent=2))


if __name__ == "__main__":
    main()
