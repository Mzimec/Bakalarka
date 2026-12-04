"""Compare Cards agents against official Magarena on paired projected duels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from statistics import mean, median
import sys
from types import SimpleNamespace
from time import perf_counter


CARDS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CARDS / "tools"))
from run_magarena_duel import NativeSearch, compile_host, load_deck, play
from uct_arena_stats import sweep_sprt
from xmage_duel import UNIFORM_UCT_BACKENDS


def run_game(settings, runtime, output, classpath, variant, model, decks, seed, start, time_ms, iterations,
             combat_plans, backend, choice_budget, frontier_expansions=1, magarena_cache=True):
    game_options = SimpleNamespace(**vars(settings), seed=seed, start=start,
                                   cards_backend=backend,
                                   cards_time_ms=time_ms, iterations=iterations, choice_budget=choice_budget,
                                   magarena_cache=magarena_cache)
    game_dir = output / variant / f"{decks[0]}-{decks[1]}-{seed}-{start}"
    game_dir.mkdir(parents=True)
    search = NativeSearch(settings.library, model, False, game_options.cards_backend,
                          settings.worlds, iterations, settings.depth, time_ms, track_work=True, combat_plans=combat_plans,
                          track_tree_work=settings.track_tree_work, track_choices=settings.choice_telemetry,
                          choice_budget=choice_budget, frontier_expansions=frontier_expansions)
    try:
        started = perf_counter()
        result = play(game_options, search, tuple(settings.rosters[color] for color in decks),
                      runtime, game_dir, classpath)
        if (result["trajectories"] <= 0 or bool(result["neural_priors"]) != bool(model)
                or bool(result["neural_values"]) != bool(model)):
            raise RuntimeError("The timed native agent did not exercise the requested search path.")
        return dict(result, variant=variant, decks=decks, combat_plans=combat_plans, wall_seconds=perf_counter() - started)
    finally:
        search.close()


def summarize(games, sprt=False):
    winners = Counter()
    by_decks = defaultdict(Counter)
    pairs = defaultdict(list)
    for game in games:
        winner = "draw" if game["winner"] is None else "cards" if game["winner"] == 0 else "magarena"
        winners[winner] += 1
        by_decks["/".join(game["decks"])][winner] += 1
        score = 0.5 if game["winner"] is None else float(game["winner"] == 0)
        pairs[tuple(game["decks"]), game["seed"]].append(score)
    strata = defaultdict(list)
    for (decks, _), pair in sorted(pairs.items()):
        if len(pair) == 2:
            strata[decks].append(mean(pair))
    rng = random.Random(72)
    scores = [score for group in strata.values() for score in group]
    can_resample = bool(scores) and all(len(group) >= 2 for group in strata.values())
    samples = sorted(mean(score for group in strata.values() for score in rng.choices(group, k=len(group)))
                     for _ in range(6000)) if can_resample else []
    cards_time = sum(game["cards_search_ns"] for game in games)
    cards_searches = sum(game["cards_search_decisions"] for game in games)
    magarena_time = sum(game["opponent_choice_ns"] for game in games)
    magarena_choices = sum(game["opponent_decisions"] for game in games)
    updates = [count for game in games for count in game.get("magarena_tree_updates", ())]
    magarena_ms = [ms for game in games for ms in game.get("magarena_search_ms", ())]
    measured = [game["cards_tree_work"] for game in games if "cards_tree_work" in game]
    cards_tree_work = {key: sum(row[key] for row in measured) for key in measured[0]} if measured else {}
    cards_choices = [count for game in games for count in game.get("cards_simulated_choices", ())]
    magarena_simulated = [sum(row.values()) for game in games for row in game.get("magarena_choice_work", ())]
    return dict(games=len(games), wins=dict(winners), by_decks=dict(by_decks), completed_pairs=len(scores),
                paired_score=mean(scores) if scores else None,
                paired_bootstrap_95=[samples[150], samples[5849]] if samples else None,
                cards_searches=cards_searches, magarena_choices=magarena_choices,
                cards_search_seconds_per_game=cards_time / 1e9 / len(games),
                magarena_choice_seconds_per_game=magarena_time / 1e9 / len(games),
                cards_ms_per_search=cards_time / 1e6 / cards_searches,
                magarena_ms_per_ai_call=magarena_time / 1e6 / magarena_choices,
                magarena_logged_searches=len(updates),
                magarena_tree_updates_mean=mean(updates) if updates else None,
                magarena_tree_updates_median=median(updates) if updates else None,
                magarena_ms_per_logged_search=mean(magarena_ms) if magarena_ms else None,
                cards_trajectories_per_search=sum(game["trajectories"] for game in games) / cards_searches,
                neural_priors=sum(game["neural_priors"] for game in games),
                neural_values=sum(game["neural_values"] for game in games),
                **({"cards_tree_work": cards_tree_work,
                    "cards_tree_updates_per_search": cards_tree_work["tree_updates"] / cards_searches}
                   if measured else {}),
                **({"simulated_choices": {
                    "cards_mean": mean(cards_choices), "cards_median": median(cards_choices),
                    "magarena_mean": mean(magarena_simulated), "magarena_median": median(magarena_simulated),
                }} if cards_choices and magarena_simulated else {}),
                **({"sprt": sweep_sprt(pairs)} if sprt else {}))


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
    parser.add_argument("--worlds", type=int, default=8, choices=range(1, 65), metavar="N")
    parser.add_argument("--uct-times-ms", type=int, nargs="+", help="compare these Cards times against Magarena level 1")
    parser.add_argument("--uct-iteration-budgets", type=int, nargs="+", help="try fixed iterations against Magarena level 1")
    parser.add_argument("--uct-style", choices=tuple(UNIFORM_UCT_BACKENDS), nargs="+",
                        help="UCT variants to compare at each explicit time or iteration budget")
    parser.add_argument("--magarena-telemetry", action="store_true")
    parser.add_argument("--choice-telemetry", action="store_true", help="count simulated choices on both engines")
    parser.add_argument("--choice-budgets", type=int, nargs="+", help="same simulated-choice budget for both engines")
    parser.add_argument("--compare-allocation", action="store_true",
                        help="compare baseline, Cards with three expansions, and Magarena with a fresh tree")
    parser.add_argument("--compare-sims", action="store_true", help="measure native tree entries and late stops like Magarena")
    parser.add_argument("--compare-combat", action="store_true", help="pair complete and staged combat at each budget")
    parser.add_argument("--deck-orders", choices=("red/red", "red/green", "green/red", "green/green"), nargs="+",
                        help="restrict the deck assignments")
    parser.add_argument("--sprt", action="store_true", help="evaluate a fixed confirmation series with a sweep SPRT")
    args = parser.parse_args()
    if not (1 <= args.jobs <= 16 and 1 <= args.pairs_per_deck_order <= 1000 and 1 <= args.seed < 2**31 - 4000):
        parser.error("invalid worker count, pair count or seed")
    times, budgets = args.uct_times_ms or [], args.uct_iteration_budgets or []
    if not all(1 <= time <= 60000 for time in times) or not all(8 <= n <= 1_000_000 for n in budgets):
        parser.error("invalid UCT time or iteration budget")
    if len(set(times)) != len(times) or len(set(budgets)) != len(budgets):
        parser.error("choose each time or iteration budget once")
    choices = args.choice_budgets or []
    if choices and (times or budgets or len(set(choices)) != len(choices)
                    or not all(100 <= n <= 10_000_000 for n in choices)):
        parser.error("choose unique choice budgets and run them separately from time and iteration budgets")
    count_choices = args.choice_telemetry or bool(choices)
    explicit_budget = bool(times or budgets or choices)
    styles = args.uct_style or ["uct-uniform"]
    if args.uct_style and (not explicit_budget or len(styles) != len(set(styles))):
        parser.error("--uct-style requires an explicit UCT budget and unique styles")
    if (args.compare_sims or count_choices) and (not explicit_budget or args.compare_combat):
        parser.error("tree and choice telemetry require an explicit uniform UCT budget and complete declarations")
    if args.compare_sims and not count_choices and styles != ["uct-uniform"]:
        parser.error("unbudgeted tree-update telemetry is limited to baseline UCT")
    if args.compare_allocation and (not choices or styles != ["uct-uniform"]):
        parser.error("--compare-allocation requires the baseline UCT choice budget")
    if args.sprt and ((len(times) + len(budgets) + len(choices)) * len(styles) != 1
                      or args.compare_combat or args.compare_allocation):
        parser.error("the confirmation series requires one predefined UCT budget")
    args.java, args.javac = shutil.which(args.java), shutil.which(args.javac)
    if not args.java or not args.javac:
        parser.error("java and javac executables are required")
    model_paths = {} if explicit_budget else {"old_model": args.old_model, "new_model": args.new_model}
    for path in (args.library, *model_paths.values(), args.magarena / "Magarena.jar"):
        if not path.is_file():
            parser.error(f"missing {path}")
    output = args.output.resolve()
    output.mkdir(parents=True)
    runtime = args.magarena.resolve()
    settings = SimpleNamespace(java=args.java, javac=args.javac, library=args.library.resolve(),
                               opponent="mcts", level=10 if choices else 1, threads=1, worlds=args.worlds, depth=16,
                               magarena_telemetry=args.magarena_telemetry or args.compare_sims or count_choices,
                               track_tree_work=args.compare_sims, choice_telemetry=count_choices,
                               rosters={color: load_deck(CARDS / f"data/decks/xmage/{color}-duel.dck")
                                        for color in ("red", "green")})
    classpath = compile_host(settings, runtime, output)
    names = {style: "uct" if style == "uct-uniform" else style for style in styles}
    timed_iterations = 1_000_000 if args.compare_sims else 100_000
    variants = {f"{names[style]}-{time}ms": (None, time, timed_iterations, True, style, 0)
                for time in times for style in styles}
    variants.update({f"{names[style]}-{n}-iterations": (None, 0, n, True, style, 0)
                     for n in budgets for style in styles})
    variants.update({f"{names[style]}-{n}-choices": (None, 0, 1_000_000, True, style, n)
                     for n in choices for style in styles})
    if not variants:
        variants = {"old-puct": (args.old_model.resolve(), 1000, 100_000, True, "ismcts", 0),
                    "new-puct": (args.new_model.resolve(), 1000, 100_000, True, "ismcts", 0),
                    "uct-uniform": (None, 1000, 100_000, True, "uct-uniform", 0)}
    if args.compare_combat:
        variants.update({f"{name}-staged": (model, time, n, False, backend, choice_budget)
                         for name, (model, time, n, _, backend, choice_budget) in list(variants.items())})
    allocation = {}
    if args.compare_allocation:
        for name, budget in list(variants.items()):
            variants[f"{name}-frontier3"] = budget
            allocation[f"{name}-frontier3"] = (3, True)
            variants[f"{name}-magarena-fresh"] = budget
            allocation[f"{name}-magarena-fresh"] = (1, False)
    started = perf_counter()
    results = defaultdict(list)
    errors = []
    orders = (("red", "red"), ("red", "green"), ("green", "red"), ("green", "green"))
    if args.deck_orders:
        orders = tuple(decks for decks in orders if "/".join(decks) in args.deck_orders)
    with (output / "games.jsonl").open("x", encoding="utf-8") as log, ThreadPoolExecutor(args.jobs) as pool:
        pending = {
            pool.submit(run_game, settings, runtime, output, classpath, variant, model, decks, seed, start, time, n,
                        combat, backend, choice_budget, *allocation.get(variant, (1, True))):
                (variant, decks, seed, start)
            for repeat in range(args.pairs_per_deck_order)
            for order, decks in enumerate(orders)
            for seed in (args.seed + order * args.pairs_per_deck_order + repeat,)
            for start in ("cards", "cpu")
            for variant, (model, time, n, combat, backend, choice_budget) in variants.items()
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
    summary = dict(variants={name: summarize(games, args.sprt) for name, games in sorted(results.items())},
                   failed_games=len(errors), elapsed_seconds=perf_counter() - started,
                   seed=args.seed, jobs=args.jobs, pairs_per_deck_order=args.pairs_per_deck_order,
                   worlds=settings.worlds, depth=settings.depth,
                   deck_orders=orders,
                   budgets={name: dict(time_ms=time, iterations=n, combat_plans=combat, backend=backend,
                                      choice_budget=choice_budget, frontier_expansions=allocation.get(name, (1, True))[0],
                                      magarena_cache=allocation.get(name, (1, True))[1])
                            for name, (_, time, n, combat, backend, choice_budget) in variants.items()},
                   cards_compare_sims=settings.track_tree_work or count_choices, choice_telemetry=count_choices,
                   magarena_level=settings.level, magarena_threads=settings.threads,
                   sha256={name: sha256(path.read_bytes()).hexdigest() for name, path in (
                       ("cards_library", args.library), ("magarena_jar", runtime / "Magarena.jar"), *model_paths.items())})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
