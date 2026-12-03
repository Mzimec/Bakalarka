"""Compare Cards agents against official Magarena on paired projected duels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from statistics import mean
import sys
from types import SimpleNamespace
from time import perf_counter


CARDS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CARDS / "tools"))
from run_magarena_duel import NativeSearch, compile_host, load_deck, play


def run_game(settings, runtime, output, classpath, variant, model, decks, seed, start):
    game_options = SimpleNamespace(**vars(settings), seed=seed, start=start,
                                   cards_backend="uct-uniform" if model is None else "ismcts")
    game_dir = output / variant / f"{decks[0]}-{decks[1]}-{seed}-{start}"
    game_dir.mkdir(parents=True)
    search = NativeSearch(settings.library, model, False, game_options.cards_backend,
                          settings.worlds, settings.iterations, settings.depth, settings.cards_time_ms)
    try:
        started = perf_counter()
        result = play(game_options, search, tuple(settings.rosters[color] for color in decks),
                      runtime, game_dir, classpath)
        if (result["trajectories"] <= 0 or bool(result["neural_priors"]) != bool(model)
                or bool(result["neural_values"]) != bool(model)):
            raise RuntimeError("The timed native agent did not exercise the requested search path.")
        return dict(result, variant=variant, decks=decks, wall_seconds=perf_counter() - started)
    finally:
        search.close()


def summarize(games):
    winners = Counter("draw" if game["winner"] is None else "cards" if game["winner"] == 0 else "magarena"
                      for game in games)
    pairs = defaultdict(list)
    for game in games:
        score = 0.5 if game["winner"] is None else float(game["winner"] == 0)
        pairs[tuple(game["decks"]), game["seed"]].append(score)
    strata = defaultdict(list)
    for (decks, _), pair in sorted(pairs.items()):
        if len(pair) == 2:
            strata[decks].append(mean(pair))
    rng = random.Random(72)
    scores = [score for group in strata.values() for score in group]
    samples = sorted(mean(score for group in strata.values() for score in rng.choices(group, k=len(group)))
                     for _ in range(6000)) if scores else []
    cards_time = sum(game["cards_search_ns"] for game in games)
    cards_searches = sum(game["cards_search_decisions"] for game in games)
    magarena_time = sum(game["opponent_choice_ns"] for game in games)
    magarena_choices = sum(game["opponent_decisions"] for game in games)
    return dict(games=len(games), wins=dict(winners), completed_pairs=len(scores),
                paired_score=mean(scores) if scores else None,
                paired_bootstrap_95=[samples[150], samples[5849]] if samples else None,
                cards_searches=cards_searches, magarena_choices=magarena_choices,
                cards_search_seconds_per_game=cards_time / 1e9 / len(games),
                magarena_choice_seconds_per_game=magarena_time / 1e9 / len(games),
                cards_ms_per_search=cards_time / 1e6 / cards_searches,
                magarena_ms_per_ai_call=magarena_time / 1e6 / magarena_choices,
                cards_trajectories_per_search=sum(game["trajectories"] for game in games) / cards_searches,
                neural_priors=sum(game["neural_priors"] for game in games),
                neural_values=sum(game["neural_values"] for game in games))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--magarena", type=Path, default=CARDS / "artifacts/magarena-runtime/Magarena-1.96")
    parser.add_argument("--java", required=True, help="Java 8 runtime executable")
    parser.add_argument("--javac", default="javac")
    parser.add_argument("--library", type=Path, default=CARDS / "artifacts/cpp-priority-build/Release/cards_priority.dll")
    parser.add_argument("--old-model", type=Path, default=CARDS / "artifacts/native-training-anb-500/policy.pv")
    parser.add_argument("--new-model", type=Path,
                        default=CARDS / "benchmark_suite/training_data/runs/uct-uniform-512-6000/history.pv")
    parser.add_argument("--pairs-per-deck-order", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not (1 <= args.jobs <= 16 and 1 <= args.pairs_per_deck_order <= 1000 and 1 <= args.seed < 2**31 - 4000):
        parser.error("invalid worker count, pair count or seed")
    args.java, args.javac = shutil.which(args.java), shutil.which(args.javac)
    if not args.java or not args.javac:
        parser.error("java and javac executables are required")
    for path in (args.library, args.old_model, args.new_model, args.magarena / "Magarena.jar"):
        if not path.is_file():
            parser.error(f"missing {path}")
    output = args.output.resolve()
    output.mkdir(parents=True)
    runtime = args.magarena.resolve()
    settings = SimpleNamespace(java=args.java, javac=args.javac, library=args.library.resolve(),
                               opponent="mcts", level=1, threads=1, worlds=8, depth=16,
                               iterations=100_000, cards_time_ms=1000,
                               rosters={color: load_deck(CARDS / f"data/decks/xmage/{color}-duel.dck")
                                        for color in ("red", "green")})
    classpath = compile_host(settings, runtime, output)
    variants = {"old-puct": args.old_model.resolve(), "new-puct": args.new_model.resolve(), "uct-uniform": None}
    started = perf_counter()
    results = defaultdict(list)
    errors = []
    orders = (("red", "red"), ("red", "green"), ("green", "red"), ("green", "green"))
    with (output / "games.jsonl").open("x", encoding="utf-8") as log, ThreadPoolExecutor(args.jobs) as pool:
        pending = {
            pool.submit(run_game, settings, runtime, output, classpath, variant, model, decks, seed, start):
                (variant, decks, seed, start)
            for repeat in range(args.pairs_per_deck_order)
            for order, decks in enumerate(orders)
            for seed in (args.seed + order * args.pairs_per_deck_order + repeat,)
            for start in ("cards", "cpu")
            for variant, model in variants.items()
        }
        for done, future in enumerate(as_completed(pending), 1):
            try:
                result = future.result()
            except (OSError, ValueError, RuntimeError) as error:
                variant, decks, seed, start = pending[future]
                result = dict(variant=variant, decks=decks, seed=seed, start=start, error=str(error))
                errors.append(result)
                print(result, flush=True)
            else:
                results[result["variant"]].append(result)
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(f"{done}/{len(pending)} games in {perf_counter() - started:.1f} s", flush=True)
    summary = dict(variants={name: summarize(games) for name, games in sorted(results.items())},
                   failed_games=len(errors), elapsed_seconds=perf_counter() - started,
                   seed=args.seed, jobs=args.jobs, pairs_per_deck_order=args.pairs_per_deck_order,
                   worlds=settings.worlds, depth=settings.depth, cards_time_ms=settings.cards_time_ms,
                   magarena_level=settings.level, magarena_threads=settings.threads,
                   sha256={name: sha256(path.read_bytes()).hexdigest() for name, path in (
                       ("cards_library", args.library), ("magarena_jar", runtime / "Magarena.jar"),
                       ("old_model", args.old_model), ("new_model", args.new_model))})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
