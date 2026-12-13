"""Play or audit mirrored matches between archived self-play generations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from learning_curve import EVALUATOR, budget_options, native, read, valid_budget, verified_model


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def describe(games):
    outcomes = Counter(game["winner"] for game in games)
    wins, losses, draws = (outcomes[key] for key in ("neural", "baseline", "draw"))
    caps = outcomes["turn_limit"] + outcomes["decision_limit"]
    score = wins + .5 * draws
    result = dict(games=len(games), wins=wins, losses=losses, draws=draws, turn_caps=outcomes["turn_limit"],
                  decision_caps=outcomes["decision_limit"], decisive_win_rate=rate(wins, wins + losses),
                  completed_score=rate(score, wins + losses + draws),
                  all_game_score_bounds=[rate(score, len(games)), rate(score + caps, len(games))],
                  median_turns=median(game["turns"] for game in games),
                  median_seconds=median(game["seconds"] for game in games))
    for role, counters in {
        "candidate": (("prior_fallbacks", "neural_priors"), ("value_fallbacks", "neural_values")),
        "opponent": (("baseline_prior_fallbacks", "baseline_priors"), ("baseline_value_fallbacks", "baseline_values")),
    }.items():
        result[role] = {}
        for key, (fallback, learned) in zip(("prior", "value"), counters):
            falls, neural = (sum(game[field] for game in games) for field in (fallback, learned))
            result[role][key] = dict(fallbacks=falls, learned=neural, fallback_fraction=rate(falls, falls + neural))
    return result


def audit(path):
    groups, directed, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    games = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for game in games:
        if game["winner"] not in ("neural", "baseline", "draw", "turn_limit", "decision_limit"):
            raise ValueError(f"{path} must contain games against a neural checkpoint")
        deck = game["matchup"].split("/")
        seat = game["neural_seat"]
        own, other = deck[seat], deck[1 - seat]
        groups["plays-blue" if own == "blue" else "against-blue" if other == "blue" else "no-blue"].append(game)
        directed[f"{own}/{other}"].append(game)
        pairs[game["matchup"], game["seed"]].append(game)
    if not games or any(len(pair) != 2 or {row["neural_seat"] for row in pair} != {0, 1}
                       or pair[0]["starting_seat"] != pair[1]["starting_seat"] for pair in pairs.values()):
        raise ValueError(f"{path} must contain complete mirrored pairs")
    return dict(total=describe(games),
                blue={key: describe(rows) for key, rows in sorted(groups.items())},
                directed_matchups={key: describe(rows) for key, rows in sorted(directed.items())},
                scheduled_pairs=len(pairs),
                completed_pairs=sum(all(game["winner"] in ("neural", "baseline", "draw") for game in pair)
                                    for pair in pairs.values()))


def select(state, generation=None):
    rows = state["generations"]
    if not rows:
        raise ValueError("The run has no archived generation")
    number = rows[-1]["number"] if generation is None else generation
    for i, row in enumerate(rows):
        if row["number"] == number:
            previous = rows[i - 1]["candidate"] if i else state["options"]["initial"]
            return row, previous
    raise ValueError(f"No archived local generation {number}")


def checkpoint_weights(record):
    path = Path(record["weights"])
    if native.digest(path) != record["weights_sha256"]:
        raise ValueError(f"Archived optimizer checkpoint changed: {path}")
    return native.load_training_model(path)


def validation_probe(run, generation):
    """Compare frozen policies and values on the same saved observations."""
    state = read(run / "state.json")
    selected, previous = select(state, generation)
    dataset = Path(selected["dataset"])
    manifest = read(dataset / "dataset.json")
    library = Path(state["options"]["library"])
    if native.digest(library) != manifest["native"]:
        raise ValueError("The archived validation library changed")
    semantics = native.semantic_bundles(native.bind(library))
    models = [checkpoint_weights(row) for row in (previous, selected["candidate"])]
    values, passes = defaultdict(list), defaultdict(list)
    np = native.np
    for path in sorted(dataset.glob("validation-*.npz")):
        _, first, second, _ = path.stem.split("-")
        decks = first, second
        shard = native.Shard(path, semantics, schema=manifest["schema"])
        for start in range(0, len(shard), 32):
            batch = [shard.item(i) for i in range(start, min(start + 32, len(shard)))]
            current = [(row.state, row.actions) for row in batch]
            old, new = (model.predict_batch(current) for model in models)
            for i, (row, (old_logits, old_value), (new_logits, new_value)) in enumerate(zip(batch, old, new), start):
                seat = shard.data["seats"][i]
                own, other = decks[seat], decks[1 - seat]
                role = "plays-blue" if own == "blue" else "against-blue" if other == "blue" else "no-blue"
                turn, seed = int(shard.data["turn"][i]), int(shard.data["seeds"][i])
                if row.value_weight:
                    stage = "1-10" if turn <= 10 else "11-25" if turn <= 25 else "26+"
                    entry = (seed, (row.terminal + 1) / 2, (old_value + 1) / 2, (new_value + 1) / 2)
                    for key in ("all", stage):
                        values[role, key].append(entry)
                # Schema 5 action columns 0 and 3 indicate a spell or activation and a pass.
                if (manifest["schema"] == 5 and shard.data["decision"][i] == 0
                        and any(action.features[0] for action in row.actions)
                        and any(action.features[3] for action in row.actions)):
                    active = "opponent-turn" if shard.data["context_flags"][i] & 1 else "own-turn"
                    passes[role, active].append((seed, *(bool(row.actions[np.argmax(scores)].features[3])
                                                          for scores in (old_logits, new_logits))))

    def value_report(rows):
        seeds, terminal, old, new = np.asarray(rows).T
        return dict(positions=len(rows), games=len(set(seeds)), observed_score=float(terminal.mean()),
                    predicted_score=[float(v.mean()) for v in (old, new)],
                    brier=[float(np.mean((v - terminal) ** 2)) for v in (old, new)])

    return dict(models=["previous", "candidate"], dataset=str(dataset),
                values={"/".join(key): value_report(rows) for key, rows in sorted(values.items())},
                direct_passes={"/".join(key): dict(positions=len(rows), games=len({row[0] for row in rows}),
                                                    top1_pass=[sum(row[i] for row in rows) for i in (1, 2)])
                               for key, rows in sorted(passes.items())})


def run(args):
    state = read(args.run / "state.json")
    selected, previous = select(state, args.generation)
    if args.baseline_run:
        previous = select(read(args.baseline_run / "state.json"), args.baseline_generation)[0]["candidate"]
    candidate, opponent = map(verified_model, (selected["candidate"], previous))
    options = state["options"]
    library = (args.library or Path(options["library"])).resolve(strict=True)
    library_sha = native.digest(library)
    if args.library is None and library_sha != options["library_sha256"]:
        raise ValueError("The archived native library changed")
    budgets = args.budgets
    args.output.mkdir(parents=True, exist_ok=False)
    results = dict(candidate=selected["candidate"], previous=previous, library_sha256=library_sha, budgets={})
    common = ["--library", str(library), "--model", str(candidate), "--baseline-model", str(opponent),
              "--worlds", str(args.worlds), "--depth", str(args.depth), "--turn-limit", str(args.turn_limit),
              "--decision-limit", str(args.decision_limit), "--pairs-per-matchup", str(args.pairs_per_matchup),
              "--seed", str(args.seed), "--jobs", str(args.jobs)]
    if options.get("open_lists", False):
        common.append("--open-lists")
    if args.deck:
        common.extend(("--holdout-deck", args.deck))
    for budget in budgets:
        output = args.output / budget
        subprocess.run([sys.executable, "-B", str(EVALUATOR), *common, *budget_options(budget),
                        "--output", str(output)], check=True)
        results["budgets"][budget] = dict(arena=read(output / "summary.json"), **audit(output / "games.jsonl"))
        (args.output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("run", help="evaluate an archived generation")
    play.add_argument("--run", type=Path, required=True)
    play.add_argument("--generation", type=native.count_arg, help="local generation number; default is latest")
    play.add_argument("--baseline-run", type=Path, help="override the predecessor with another run's candidate")
    play.add_argument("--baseline-generation", type=native.count_arg)
    play.add_argument("--library", type=Path, help="override the pinned native library for both players")
    play.add_argument("--output", type=Path, required=True)
    play.add_argument("--budgets", nargs="+", default=["128"], help="policy, trajectories, or a deadline such as 50ms")
    play.add_argument("--deck", choices=native.COLORS, help="restrict evaluation to matchups involving this deck")
    for name, default in (("pairs-per-matchup", 10), ("worlds", 4), ("depth", 12), ("turn-limit", 50),
                          ("decision-limit", 8000), ("seed", 3_400_400_000), ("jobs", 4)):
        play.add_argument(f"--{name}", type=native.count_arg, default=default)
    report = commands.add_parser("audit", help="summarize an existing games.jsonl without playing games")
    report.add_argument("--games", type=Path, required=True)
    probe = commands.add_parser("validation", help="probe the frozen checkpoints on archived validation positions")
    probe.add_argument("--run", type=Path, required=True)
    probe.add_argument("--generation", type=native.count_arg)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.games), indent=2))
        return
    if args.command == "validation":
        print(json.dumps(validation_probe(args.run, args.generation), indent=2))
        return
    if (len(set(args.budgets)) != len(args.budgets) or not all(map(valid_budget, args.budgets))
            or args.baseline_generation is not None and args.baseline_run is None):
        parser.error("Use distinct budgets and supply --baseline-run with --baseline-generation")
    run(args)


if __name__ == "__main__":
    main()
