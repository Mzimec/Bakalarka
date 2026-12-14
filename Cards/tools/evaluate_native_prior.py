"""Pair neural and heuristic IS-MCTS, with optional neural leaf evaluation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter, process_time

import train_native as native
from game.simulation.native_match import _Observer

NEURAL_PRIOR = 16  # SearchBackend::ismcts_neural_prior
ISMCTS = 0       # SearchBackend::ismcts
FINAL_NEURAL_VALUE = 54  # SearchBackend::ismcts_final_neural_value
BOUNDED_FINAL_NEURAL_VALUE = 55  # SearchBackend::ismcts_final_neural_bounded
DIRECT_POLICY = 56  # SearchBackend::neural_policy
BOUNDED_PRIOR, BOUNDED_VALUE = 57, 58
PREGAME = 16
OUTCOMES = ("win", "draw", "turn_limit", "decision_limit")
WORK_SUMS = ("searches", "trajectories", "advances", "search_wall_ns", "opening_searches", "opening_trajectories",
             "timed_searches", "deadline_overshoots", "deadline_overshoot_ns", "policy_calls", "policy_wall_ns")
WORK_MAXIMA = ("max_search_wall_ns", "max_deadline_overshoot_ns")
_learner_backend = NEURAL_PRIOR
_baseline_backend = NEURAL_PRIOR
_baseline_model = None
_clock_ns = 0
_candidate_settings = None
_heuristic_bounded_baseline = False
_leaf_weights = None


def initialize(library, model, budget, neural_value, baseline_model=None, clock_ms=0, final_neural_value=False,
               bounded_candidate=False, candidate_settings=None, baseline_candidate_settings=None, policy_only=False,
               head_ablation=None, heuristic_bounded_baseline=False, baseline_head_ablation=None, leaf_weights=None):
    global _learner_backend, _baseline_backend, _baseline_model, _clock_ns, _candidate_settings, _heuristic_bounded_baseline
    global _leaf_weights
    _baseline_backend = (FINAL_NEURAL_VALUE if final_neural_value else ISMCTS) if neural_value else NEURAL_PRIOR
    if candidate_settings is not None:
        _baseline_backend = BOUNDED_FINAL_NEURAL_VALUE
    _learner_backend = BOUNDED_FINAL_NEURAL_VALUE if bounded_candidate else _baseline_backend
    if policy_only:
        _learner_backend = _baseline_backend = DIRECT_POLICY
    elif head_ablation:
        _learner_backend = _baseline_backend = {"prior": BOUNDED_PRIOR, "value": BOUNDED_VALUE}[head_ablation]
    if baseline_head_ablation:
        _baseline_backend = {"prior": BOUNDED_PRIOR, "value": BOUNDED_VALUE}[baseline_head_ablation]
    _heuristic_bounded_baseline = heuristic_bounded_baseline
    if heuristic_bounded_baseline:
        _baseline_backend = BOUNDED_FINAL_NEURAL_VALUE
    native.initialize(library, model, budget)
    _baseline_model = None
    if baseline_model:
        _baseline_model = native.load_model(native._library, baseline_model)
    function = native._library.cards_play_match
    function.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                         c.POINTER(native._Report), _Observer, c.c_void_p, c.c_int)
    function.restype = c.c_int
    _clock_ns = int(clock_ms * 1_000_000)
    _leaf_weights = leaf_weights
    _candidate_settings = (candidate_settings, baseline_candidate_settings or (0, 0, 0)) if candidate_settings else None
    if _candidate_settings is not None:
        experiment = native._library.cards_play_candidate_match
        experiment.argtypes = (*function.argtypes[:-1], c.c_int64, c.POINTER(native.CandidateSearchOptions))
        experiment.restype = c.c_int
        if _leaf_weights is not None:
            value_match = native._library.cards_play_candidate_value_match
            value_match.argtypes = (*experiment.argtypes, native.DOUBLE)
            value_match.restype = c.c_int
    if _clock_ns:
        timed = native._library.cards_play_timed_match
        timed.argtypes = (*function.argtypes[:-1], c.c_int64)
        timed.restype = c.c_int


def play_pair(task):
    matchup, repeat, base_seed, open_lists, limits, trace_actions = task
    colors = native.PAIRINGS[matchup]
    seed = base_seed + matchup * 10_000 + repeat
    game = native.create_game(colors, seed, repeat % 2, open_lists)
    results = []
    for seat in (repeat % 2, 1 - repeat % 2):
        baseline = (native._Agent(_baseline_backend, 3, *native._budget, _baseline_model) if _baseline_model
                    else native._Agent(_baseline_backend if _heuristic_bounded_baseline else ISMCTS, 2, *native._budget))
        learner = native._Agent(_learner_backend, 3, *native._budget, native._encoder)
        agents = (native._Agent * 2)(*[learner if index == seat else baseline for index in range(2)])
        report = native._Report()
        neural_priors = prior_fallbacks = neural_values = value_fallbacks = baseline_priors = baseline_values = 0
        baseline_prior_fallbacks = baseline_value_fallbacks = 0
        telemetry = [{name: 0 for name in (*WORK_SUMS[3:], *WORK_MAXIMA)} for _ in range(2)]
        actions = []

        @_Observer
        def observe(_, pointer):
            nonlocal neural_priors, prior_fallbacks, neural_values, value_fallbacks, baseline_priors, baseline_values
            nonlocal baseline_prior_fallbacks, baseline_value_fallbacks
            event = pointer.contents
            if trace_actions:
                actions.append(dict(turn=event.turn, phase=event.phase, decision=event.decision, actor=event.actor,
                                    options=event.options, action=[getattr(event.action, name) for name, _ in native._Action._fields_],
                                    trajectories=event.trajectories, neural_values=event.neural_values,
                                    material_values=event.heuristic_values))
            work = telemetry[event.actor]
            if event.trajectories:
                work["search_wall_ns"] += event.elapsed_ns
                work["max_search_wall_ns"] = max(work["max_search_wall_ns"], event.elapsed_ns)
                if event.phase == PREGAME:
                    work["opening_searches"] += 1
                    work["opening_trajectories"] += event.trajectories
                elif _clock_ns:
                    overshoot = max(0, event.elapsed_ns - _clock_ns)
                    work["timed_searches"] += 1
                    work["deadline_overshoots"] += int(overshoot > 0)
                    work["deadline_overshoot_ns"] += overshoot
                    work["max_deadline_overshoot_ns"] = max(work["max_deadline_overshoot_ns"], overshoot)
            elif event.neural_priors or event.heuristic_priors:
                work["policy_calls"] += 1
                work["policy_wall_ns"] += event.elapsed_ns
            if event.actor == seat:
                neural_priors += event.neural_priors
                prior_fallbacks += event.heuristic_priors
                neural_values += event.neural_values
                value_fallbacks += event.heuristic_values
            else:
                baseline_priors += event.neural_priors
                baseline_values += event.neural_values
                baseline_prior_fallbacks += event.heuristic_priors
                baseline_value_fallbacks += event.heuristic_values
            return 1

        start, started_cpu = perf_counter(), process_time()
        arguments = (c.byref(game), agents, *limits, c.byref(report), observe, None)
        if _candidate_settings is not None:
            seat_options = (native.CandidateSearchOptions * 2)()
            for index, settings in zip((seat, 1 - seat), _candidate_settings):
                seat_options[index] = native.CandidateSearchOptions(*settings)
            if _leaf_weights is None:
                ok = native._library.cards_play_candidate_match(*arguments, _clock_ns, seat_options)
            else:
                weights = (c.c_double * 2)()
                weights[seat], weights[1 - seat] = _leaf_weights
                ok = native._library.cards_play_candidate_value_match(*arguments, _clock_ns, seat_options, weights)
        else:
            ok = (native._library.cards_play_timed_match(*arguments, _clock_ns) if _clock_ns
                  else native._library.cards_play_match(*arguments, 0))
        seconds, cpu_seconds = perf_counter() - start, process_time() - started_cpu
        if (not ok or not 0 <= report.status < len(OUTCOMES) or (not _baseline_model and (baseline_priors or baseline_values))
                or (_learner_backend == NEURAL_PRIOR and (neural_values or baseline_values))):
            raise RuntimeError(f"Match {colors}, seed {seed}, seat {seat} returned {ok}, status {report.status}, "
                               f"neural values {neural_values}/{baseline_values}.")
        opponent = "baseline" if _baseline_model else "heuristic"
        winner = (opponent if report.lost_players & (1 << seat) else "neural") if report.status == 0 else OUTCOMES[report.status]
        work = {role: {**{name: getattr(report, name)[index] for name in WORK_SUMS[:3]}, **telemetry[index]}
                for role, index in (("candidate", seat), ("opponent", 1 - seat))}
        results.append(dict(matchup="/".join(colors), seed=seed, starting_seat=repeat % 2, neural_seat=seat,
                            winner=winner, turns=report.turn, seconds=seconds, cpu_seconds=cpu_seconds, neural_priors=neural_priors,
                            prior_fallbacks=prior_fallbacks, neural_values=neural_values, value_fallbacks=value_fallbacks,
                            baseline_prior_fallbacks=baseline_prior_fallbacks, baseline_value_fallbacks=baseline_value_fallbacks,
                            baseline_priors=baseline_priors, baseline_values=baseline_values, work=work))
        if trace_actions:
            results[-1]["actions"] = actions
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
    work = {role: {**{field: sum(game["work"][role][field] for game in games) for field in WORK_SUMS},
                   **{field: max(game["work"][role][field] for game in games) for field in WORK_MAXIMA}}
            for role in ("candidate", "opponent")}
    return dict(budget=dict(worlds=args.worlds, iterations=args.iterations, depth=args.depth, settlement=8,
                            clock_ms=args.clock_ms, turn_limit=args.turn_limit, decision_limit=args.decision_limit),
                neural_leaf_evaluation=args.neural_value and args.head_ablation != "prior",
                final_neural_value=args.final_neural_value and args.head_ablation != "prior",
                policy_only=args.policy_only,
                head_ablation=args.head_ablation,
                baseline_head_ablation=args.baseline_head_ablation or (args.head_ablation if args.baseline_model else None),
                neural_leaf_weight=args.neural_leaf_weight, baseline_neural_leaf_weight=args.baseline_neural_leaf_weight,
                heuristic_bounded_baseline=args.heuristic_bounded_baseline,
                bounded_candidate=args.bounded_candidate,
                candidate_settings=args.candidate_settings,
                baseline_candidate_settings=args.baseline_candidate_settings,
                model_sha256=native.digest(args.model), library_sha256=native.digest(args.library),
                baseline_sha256=native.digest(args.baseline_model) if args.baseline_model else None,
                holdout_deck=args.holdout_deck, holdout_card=args.holdout_card,
                exclude_deck=args.exclude_deck, exclude_card=args.exclude_card,
                selected_matchup=args.matchup, pair_index=args.pair_index, trace_actions=args.trace_actions,
                seed=args.seed, open_lists=args.open_lists, scheduled_pairs=len(games) // 2,
                winners=dict(winners), paired_outcomes=dict(paired), completed_pairs=len(scores),
                matchups={name: dict(Counter(game["winner"] for pair in pairs for game in pair))
                          for name, pairs in sorted(pairs_by_matchup.items())},
                paired_score=mean(scores) if scores else None,
                paired_wins=sum(score > 0.5 for score in scores),
                paired_losses=sum(score < 0.5 for score in scores),
                paired_bootstrap_95=[bootstrap[150], bootstrap[5849]] if bootstrap else None,
                neural_priors=sum(game["neural_priors"] for game in games),
                heuristic_fallbacks=sum(game["prior_fallbacks"] for game in games),
                neural_values=sum(game["neural_values"] for game in games),
                baseline_priors=sum(game["baseline_priors"] for game in games),
                baseline_values=sum(game["baseline_values"] for game in games),
                baseline_prior_fallbacks=sum(game["baseline_prior_fallbacks"] for game in games),
                baseline_value_fallbacks=sum(game["baseline_value_fallbacks"] for game in games),
                heuristic_value_fallbacks=sum(game["value_fallbacks"] for game in games),
                work=work, cpu_seconds=sum(game["cpu_seconds"] for game in games), elapsed_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-model", type=Path, help="compare directly with a second checkpoint")
    baseline.add_argument("--heuristic-bounded-baseline", action="store_true", help="compare with bounded PUCT without a neural model")
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument("--holdout-deck", choices=native.COLORS, help="restrict matches to the named ANB deck")
    holdout.add_argument("--holdout-card", help="restrict matches to deck pairings containing this card")
    holdout.add_argument("--exclude-deck", choices=native.COLORS, help="evaluate without this deck")
    holdout.add_argument("--exclude-card", help="evaluate without decks containing this card")
    holdout.add_argument("--matchup", nargs=2, choices=native.COLORS, help="evaluate only this deck pair")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=native.LIBRARY)
    parser.add_argument("--pairs-per-matchup", type=native.count_arg, default=20)
    parser.add_argument("--pair-index", type=int, help="replay just this zero-based pair index in the selected matchup")
    parser.add_argument("--trace-actions", action="store_true", help="include the committed decisions in each game log row")
    parser.add_argument("--iterations", type=native.count_arg, default=32)
    parser.add_argument("--worlds", type=native.count_arg, default=4)
    parser.add_argument("--depth", type=native.count_arg, default=8)
    parser.add_argument("--turn-limit", type=native.count_arg, default=native.COLLECTION_LIMITS[0])
    parser.add_argument("--decision-limit", type=native.count_arg, default=native.COLLECTION_LIMITS[1])
    parser.add_argument("--clock-ms", type=float, default=0, help="equal cooperative deadline per search, with iterations as a cap")
    parser.add_argument("--seed", type=int, default=101_000_003)
    parser.add_argument("--open-lists", action="store_true", help="expose both deck profiles to schema 4")
    parser.add_argument("--jobs", type=native.count_arg, default=8)
    parser.add_argument("--policy-only", action="store_true", help="score the current menu directly for the neural model(s)")
    parser.add_argument("--head-ablation", choices=("prior", "value"),
                        help="keep ranked bounded menus and isolate the prior or leaf value")
    parser.add_argument("--baseline-head-ablation", choices=("prior", "value"),
                        help="override the neural heads used by the bounded baseline model")
    parser.add_argument("--neural-leaf-weight", type=float, help="candidate's neural share when blending with material leaves")
    parser.add_argument("--baseline-neural-leaf-weight", type=float, help="baseline's neural share of the leaf evaluation")
    parser.add_argument("--neural-value", action="store_true", help="use the neural value head at leaves as well")
    parser.add_argument("--final-neural-value", action="store_true", help="evaluate only the final nonterminal leaf")
    parser.add_argument("--bounded-candidate", action="store_true",
                        help="use bounded complete-plan search for the candidate, ordinary for the baseline")
    parser.add_argument("--candidate-settings", type=int, nargs=3, metavar=("ROOT_WIDTH", "INTERNAL_WIDTH", "CACHE"),
                        help="compare experimental settings against ranked bounded search (0 width keeps ranked combat)")
    parser.add_argument("--baseline-candidate-settings", type=int, nargs=3,
                        metavar=("ROOT_WIDTH", "INTERNAL_WIDTH", "CACHE"),
                        help="override ranked, uncached baseline settings in a candidate experiment")
    args = parser.parse_args()
    if args.policy_only and (not (args.baseline_model or args.heuristic_bounded_baseline) or args.neural_value
                            or args.clock_ms or args.candidate_settings or args.head_ablation):
        parser.error("--policy-only requires a second model or the bounded heuristic baseline, with an untimed match")
    if args.head_ablation and not args.candidate_settings:
        parser.error("--head-ablation requires bounded candidate options for both models")
    if args.baseline_head_ablation and (not args.baseline_model or not args.candidate_settings):
        parser.error("--baseline-head-ablation requires a baseline checkpoint and bounded candidate options")
    if args.final_neural_value and not args.neural_value:
        parser.error("--final-neural-value requires --neural-value")
    if args.bounded_candidate and not args.final_neural_value:
        parser.error("--bounded-candidate requires --final-neural-value")
    if args.candidate_settings is not None:
        if not args.bounded_candidate or not (args.baseline_model or args.heuristic_bounded_baseline):
            parser.error("--candidate-settings requires bounded search on both sides")
    if args.heuristic_bounded_baseline and not (args.policy_only or args.candidate_settings):
        parser.error("A bounded heuristic comparison requires matching --candidate-settings or --policy-only")
    weights = (args.neural_leaf_weight, args.baseline_neural_leaf_weight)
    leaf_weights = None
    if any(weight is not None for weight in weights):
        if (not args.candidate_settings or not args.final_neural_value or args.head_ablation
                or args.baseline_head_ablation or args.baseline_neural_leaf_weight is not None and not args.baseline_model
                or any(weight is not None and not 0 <= weight <= 1 for weight in weights)):
            parser.error("Leaf blending requires bounded final-value search, weights in [0,1] and no head ablation")
        leaf_weights = tuple(1.0 if weight is None else weight for weight in weights)
    if args.baseline_candidate_settings is not None and args.candidate_settings is None:
        parser.error("--baseline-candidate-settings requires --candidate-settings")
    for settings in (args.candidate_settings, args.baseline_candidate_settings):
        if settings is None:
            continue
        root, internal, cache = settings
        if any(width != 0 and not 2 <= width <= 64 for width in (root, internal)) or cache not in (0, 1):
            parser.error("candidate widths must be 0 or 2–64 and the cache must be 0 or 1")
    if not 1 <= args.worlds <= min(args.iterations, 64) or args.iterations > 1_000_000 or args.depth > 128:
        parser.error("invalid native search budget")
    if args.jobs > 61 or args.pairs_per_matchup > 10000:
        parser.error("maximums are 61 workers and 10000 pairs per matchup")
    if args.pair_index is not None and (not args.matchup or not 0 <= args.pair_index < 10000):
        parser.error("--pair-index requires a matchup and an index from 0 to 9999")
    if args.matchup and args.matchup[0] == args.matchup[1]:
        parser.error("--matchup requires two different decks")
    if max(args.turn_limit, args.decision_limit) > 2**31 - 1:
        parser.error("match limits must fit in a signed 32-bit integer")
    if not 0 <= args.seed <= 0xFFFFFFFF - 100_000:
        parser.error("arena seed is out of range")
    if not 0 <= args.clock_ms <= 60000 or 0 < args.clock_ms < 0.001:
        parser.error("clock must be zero or between 0.001 and 60000 ms")
    args.model, args.library = args.model.resolve(strict=True), args.library.resolve(strict=True)
    if leaf_weights is not None and not hasattr(native.bind(args.library), "cards_play_candidate_value_match"):
        parser.error("The requested native library predates the leaf-blending experiment")
    if args.baseline_model:
        args.baseline_model = args.baseline_model.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.matchup:
        matchups = [next(pair for pair in native.PAIRINGS if set(pair) == set(args.matchup))]
    elif args.exclude_deck or args.exclude_card:
        matchups, _ = native.matchup_splits(args.exclude_deck, args.exclude_card)
    else:
        _, matchups = native.matchup_splits(args.holdout_deck, args.holdout_card)
    limits = (args.turn_limit, args.decision_limit)
    repeats = [args.pair_index] if args.pair_index is not None else range(args.pairs_per_matchup)
    tasks = [(native.PAIRINGS.index(colors), repeat, args.seed, args.open_lists, limits, args.trace_actions)
             for repeat in repeats for colors in matchups]
    results = []
    pairings = defaultdict(list)
    start = perf_counter()
    with (args.output / "games.jsonl").open("x", encoding="utf-8") as log, ProcessPoolExecutor(
        max_workers=args.jobs, initializer=initialize,
        initargs=(args.library, args.model, (args.worlds, args.iterations, args.depth, 8), args.neural_value,
                  args.baseline_model, args.clock_ms, args.final_neural_value, args.bounded_candidate,
                  args.candidate_settings, args.baseline_candidate_settings, args.policy_only, args.head_ablation,
                  args.heuristic_bounded_baseline, args.baseline_head_ablation, leaf_weights)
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
    expect_prior = args.head_ablation != "value"
    expect_value = args.neural_value and args.head_ablation != "prior"
    for role, priors, values in (("candidate", summary["neural_priors"], summary["neural_values"]),
                                 ("baseline", summary["baseline_priors"], summary["baseline_values"])):
        if role == "baseline" and not args.baseline_model:
            continue
        mode = args.baseline_head_ablation if role == "baseline" else None
        role_prior, role_value = (mode != "value", mode == "value") if mode else (expect_prior, expect_value)
        if leaf_weights is not None:
            role_value = leaf_weights[0 if role == "candidate" else 1] > 0
        if bool(priors) != role_prior or bool(values) != role_value:
            raise RuntimeError(f"The {role} did not use the requested neural heads ({priors} priors, {values} values).")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
