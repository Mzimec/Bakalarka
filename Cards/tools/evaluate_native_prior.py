"""Pair neural and heuristic IS-MCTS, with optional neural leaf evaluation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import train_native as native
from game.simulation.native_match import _Observer

NEURAL_PRIOR = 16  # SearchBackend::ismcts_neural_prior
ISMCTS = 0       # SearchBackend::ismcts
OUTCOMES = ("win", "draw", "turn_limit", "decision_limit")
_learner_backend = NEURAL_PRIOR
_baseline_model = None


def initialize(library, model, budget, neural_value, baseline_model=None):
    global _learner_backend, _baseline_model
    _learner_backend = ISMCTS if neural_value else NEURAL_PRIOR
    native.initialize(library, model, budget)
    _baseline_model = None
    if baseline_model:
        _baseline_model = native._library.cards_pooled_model_load(str(baseline_model).encode("utf-8"))
        if not _baseline_model or native._library.cards_native_model_schema(_baseline_model) != 2:
            raise RuntimeError("The baseline must be a native v2-compatible model")
    function = native._library.cards_play_match
    function.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                         c.POINTER(native._Report), _Observer, c.c_void_p, c.c_int)
    function.restype = c.c_int


def play_pair(task):
    matchup, repeat = task
    colors = native.PAIRINGS[matchup]
    seed = 101_000_003 + matchup * 10_000 + repeat
    game = native.create_game(colors, seed, repeat % 2)
    results = []
    for seat in (repeat % 2, 1 - repeat % 2):
        baseline = (native._Agent(_learner_backend, 3, *native._budget, _baseline_model) if _baseline_model
                    else native._Agent(ISMCTS, 2, *native._budget))
        learner = native._Agent(_learner_backend, 3, *native._budget, native._encoder)
        agents = (native._Agent * 2)(*[learner if index == seat else baseline for index in range(2)])
        report = native._Report()
        neural_priors = prior_fallbacks = neural_values = value_fallbacks = baseline_priors = baseline_values = 0

        @_Observer
        def observe(_, pointer):
            nonlocal neural_priors, prior_fallbacks, neural_values, value_fallbacks, baseline_priors, baseline_values
            event = pointer.contents
            if event.actor == seat:
                neural_priors += event.neural_priors
                prior_fallbacks += event.heuristic_priors
                neural_values += event.neural_values
                value_fallbacks += event.heuristic_values
            else:
                baseline_priors += event.neural_priors
                baseline_values += event.neural_values
            return 1

        start = perf_counter()
        ok = native._library.cards_play_match(c.byref(game), agents, 100, 8000, c.byref(report), observe, None, 0)
        seconds = perf_counter() - start
        if (not ok or not 0 <= report.status < len(OUTCOMES) or (not _baseline_model and (baseline_priors or baseline_values))
                or (_learner_backend == NEURAL_PRIOR and (neural_values or baseline_values))):
            raise RuntimeError(f"Unexpected match status or neural value use for {colors}, seed {seed}, seat {seat}.")
        opponent = "baseline" if _baseline_model else "heuristic"
        winner = (opponent if report.lost_players & (1 << seat) else "neural") if report.status == 0 else OUTCOMES[report.status]
        results.append(dict(matchup="/".join(colors), seed=seed, starting_seat=repeat % 2, neural_seat=seat,
                            winner=winner, turns=report.turn, seconds=seconds, neural_priors=neural_priors,
                            prior_fallbacks=prior_fallbacks, neural_values=neural_values, value_fallbacks=value_fallbacks,
                            baseline_priors=baseline_priors, baseline_values=baseline_values))
    return results


def summarize(games, pairs_by_matchup, start, args):
    opponent = "baseline" if args.baseline_model else "heuristic"
    winners = Counter(game["winner"] for game in games)
    groups = defaultdict(list)
    paired = Counter()
    for name, pairs in sorted(pairs_by_matchup.items()):
        for pair in sorted(pairs, key=lambda group: group[0]["seed"]):
            results = [game["winner"] for game in pair]
            paired["/".join(sorted(results))] += 1
            if all(result in ("neural", opponent, "draw") for result in results):
                groups[name].append(mean(1 if result == "neural" else 0.5 if result == "draw" else 0 for result in results))
    rng = random.Random(72)
    scores = [score for group in groups.values() for score in group]
    bootstrap = sorted(mean(score for group in groups.values() for score in rng.choices(group, k=len(group)))
                       for _ in range(6000)) if scores else []
    return dict(budget=dict(worlds=args.worlds, iterations=args.iterations, depth=args.depth, settlement=8),
                neural_leaf_evaluation=args.neural_value,
                model_sha256=native.digest(args.model), library_sha256=native.digest(args.library),
                baseline_sha256=native.digest(args.baseline_model) if args.baseline_model else None,
                holdout_deck=args.holdout_deck,
                winners=dict(winners), paired_outcomes=dict(paired), completed_pairs=len(scores),
                matchups={name: dict(Counter(game["winner"] for pair in pairs for game in pair))
                          for name, pairs in sorted(pairs_by_matchup.items())},
                paired_score=mean(scores) if scores else None,
                paired_bootstrap_95=[bootstrap[150], bootstrap[5849]] if bootstrap else None,
                neural_priors=sum(game["neural_priors"] for game in games),
                heuristic_fallbacks=sum(game["prior_fallbacks"] for game in games),
                neural_values=sum(game["neural_values"] for game in games),
                baseline_priors=sum(game["baseline_priors"] for game in games),
                baseline_values=sum(game["baseline_values"] for game in games),
                heuristic_value_fallbacks=sum(game["value_fallbacks"] for game in games),
                elapsed_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path, help="compare directly with a second checkpoint")
    parser.add_argument("--holdout-deck", choices=native.COLORS, help="restrict matches to the named ANB deck")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=native.LIBRARY)
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=20)
    parser.add_argument("--iterations", type=native.count_arg, default=32)
    parser.add_argument("--worlds", type=native.count_arg, default=4)
    parser.add_argument("--depth", type=native.count_arg, default=8)
    parser.add_argument("--jobs", type=native.count_arg, default=8)
    parser.add_argument("--neural-value", action="store_true", help="use the neural value head at leaves as well")
    args = parser.parse_args()
    if not 1 <= args.worlds <= min(args.iterations, 64) or args.iterations > 1_000_000 or args.depth > 128:
        parser.error("invalid native search budget")
    if args.jobs > 61 or args.pairs_per_matchup > 10000:
        parser.error("maximums are 61 workers and 10000 pairs per matchup")
    args.model, args.library = args.model.resolve(strict=True), args.library.resolve(strict=True)
    if args.baseline_model:
        args.baseline_model = args.baseline_model.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(matchup, repeat) for repeat in range(args.pairs_per_matchup)
             for matchup, colors in enumerate(native.PAIRINGS) if not args.holdout_deck or args.holdout_deck in colors]
    results = []
    pairings = defaultdict(list)
    start = perf_counter()
    with (args.output / "games.jsonl").open("x", encoding="utf-8") as log, ProcessPoolExecutor(
        max_workers=args.jobs, initializer=initialize,
        initargs=(args.library, args.model, (args.worlds, args.iterations, args.depth, 8), args.neural_value, args.baseline_model)
    ) as pool:
        futures = [pool.submit(play_pair, task) for task in tasks]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                pair = future.result()
                pairings[pair[0]["matchup"]].append(pair)
                results.extend(pair)
                for game in pair:
                    log.write(json.dumps(game) + "\n")
                if done % 10 == 0 or done == len(tasks):
                    print(f"{2 * done}/{2 * len(tasks)} games in {perf_counter() - start:.1f} s", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    summary = summarize(results, pairings, start, args)
    if not summary["neural_priors"]:
        raise RuntimeError("The evaluation made no neural prior predictions.")
    if args.neural_value and not summary["neural_values"]:
        raise RuntimeError("The evaluation made no neural value predictions.")
    if args.baseline_model and (not summary["baseline_priors"] or (args.neural_value and not summary["baseline_values"])):
        raise RuntimeError("The comparison model made no predictions.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
