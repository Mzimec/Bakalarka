"""Summarize the paired bounded-search collection benchmark, including partial runs."""

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("ordinary-fixed", "bounded-fixed", "ordinary-tiered", "bounded-tiered")
COMPARISONS = (("ordinary-fixed", "bounded-fixed"), ("ordinary-tiered", "bounded-tiered"),
               ("ordinary-fixed", "ordinary-tiered"), ("bounded-fixed", "bounded-tiered"))


def load_games(folder):
    manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    fields = manifest["collection_attempt_fields"]
    games = {}
    for path in sorted(folder.glob("train-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            attempts = data["collection_attempts"]
            if len(attempts) != 1 or int(data["completed_games"]) != 1:
                raise ValueError(f"{path} must contain one game and no retries")
            game = dict(zip(fields, map(int, attempts[0]), strict=True))
            seed = game["seed"]
            if seed in games or not np.all(data["seeds"] == seed):
                raise ValueError(f"Duplicated or inconsistent game seed in {path}")
            turns = data["turn"]
            policy = data["policy_weight"] if "policy_weight" in data else np.ones(len(turns))
            games[seed] = dict(game, matchup=path.stem.rsplit("-", 1)[0].removeprefix("train-"),
                               examples=len(turns), policy_examples=int(np.count_nonzero(policy)),
                               late_examples=int(np.count_nonzero(turns >= 30)),
                               stored_candidates=int(data["actions_offsets"][-1]) if len(turns) else 0)
    return games


def describe(games):
    rows = tuple(games.values())
    if not rows:
        return {"games": 0}
    summary = {"games": len(rows)}
    for metric in ("cpu_ns", "wall_ns"):
        times = np.asarray([row[metric] for row in rows]) / 1e9
        slowest = max(rows, key=lambda row: row[metric])
        summary[metric.removesuffix("_ns")] = dict(
            seconds=float(times.sum()), mean=float(times.mean()), median=float(np.median(times)),
            p90=float(np.percentile(times, 90)), p99=float(np.percentile(times, 99)), max=float(times.max()),
            max_seed=slowest["seed"], max_turn=slowest["turns"], max_matchup=slowest["matchup"],
        )
    fields = ("trajectories", "advances", "searches", "examples", "policy_examples", "late_examples",
              "stored_candidates", "observed_roots", "neural_values", "material_fallbacks")
    summary.update({field: sum(row[field] for row in rows) for field in fields})
    for count in ("trajectories", "examples", "policy_examples"):
        summary[f"cpu_seconds_per_{count}"] = summary["cpu"]["seconds"] / summary[count] if summary[count] else None
    summary["mean_candidates_per_stored_position"] = (
        summary["stored_candidates"] / summary["examples"] if summary["examples"] else None)
    summary["mean_turns"] = sum(row["turns"] for row in rows) / len(rows)
    summary["truncated_games"] = sum(row["status"] in (2, 3) for row in rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for name in ARMS:
        folder = args.run / name / "data"
        arms[name] = load_games(folder) if (folder / "dataset.json").exists() else {}
    paired = {}
    for first, second in COMPARISONS:
        common = arms[first].keys() & arms[second].keys()
        if not common:
            continue
        if any(arms[first][seed]["matchup"] != arms[second][seed]["matchup"] for seed in common):
            raise ValueError("A matched seed was used for two different deck pairings")
        base = sum(arms[first][seed]["cpu_ns"] for seed in common)
        candidate = sum(arms[second][seed]["cpu_ns"] for seed in common)
        paired[f"{first} to {second}"] = dict(
            games=len(common), base_cpu_seconds=base / 1e9, candidate_cpu_seconds=candidate / 1e9,
            cpu_ratio=base / candidate if candidate else None,
            faster_games=sum(arms[second][seed]["cpu_ns"] < arms[first][seed]["cpu_ns"] for seed in common),
        )
    summary = dict(arms={name: describe(games) for name, games in arms.items()}, paired=paired, games=arms)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
    for comparison, row in paired.items():
        print(f"{comparison}: {row['games']} games, {row['base_cpu_seconds']:.2f} to "
              f"{row['candidate_cpu_seconds']:.2f} CPU s", flush=True)


if __name__ == "__main__":
    main()
