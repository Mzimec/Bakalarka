"""Run the paired leaf evaluator games and value calibration checks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import evaluate_native_prior as evaluator
import train_native as native
from game.ai.training.training_model import PolicyValueModel
from uct_arena_stats import sweep_sprt
from xmage_duel import UNIFORM_UCT_BACKENDS, load_deck


BACKENDS = {"material": 16, "neural": 0, "playout": 17, "mixed": 18}
ROLLOUT_BACKENDS = {"final-material": 19, "greedy-8": 20, "greedy-32": 21, "terminal-greedy": 22,
                    "terminal-softmax": 23, "terminal-softmax-2": 24, "softmax-8-2": 25, "softmax-32-2": 26}
BACKENDS.update(ROLLOUT_BACKENDS)
UCT_REUSE_STATS = "uct-reuse-stats"
UCT_STATE_REUSE = {UCT_REUSE_STATS, "uct-anchor-pool", "uct-anchor-reuse"}
UCT_DETAILED_WORK = UCT_STATE_REUSE | {"uct-terminal", "uct-solved"}
UCT_EXPERIMENTS = {"uct-reuse": 31, "uct-terminal": 32, UCT_REUSE_STATS: 33,
                   "uct-anchor-pool": 42, "uct-anchor-reuse": 43, "uct-solved": 46}
CHOICE_UCT = {**UNIFORM_UCT_BACKENDS, **UCT_EXPERIMENTS,
              "uct-pool": UNIFORM_UCT_BACKENDS["uct-uniform"], "uct-mast-frozen": 45,
              "uct-ranked-requests-custom": UNIFORM_UCT_BACKENDS["uct-ranked-requests"],
              "uct-mana-requests-custom": UNIFORM_UCT_BACKENDS["uct-mana-requests"]}
UCT_TERMINAL_GREEDY = 53  # SearchBackend::ismcts_uct_terminal_greedy
UCT_BACKENDS = {**CHOICE_UCT, "uct-softmax": 23, "uct-greedy-32": 21,
                "uct-terminal-greedy": UCT_TERMINAL_GREEDY, "uct-terminal-greedy-pool": UCT_TERMINAL_GREEDY}
BACKENDS.update(UCT_BACKENDS)
RANKED_CUSTOM = {"uct-ranked-requests-custom", "uct-mana-requests-custom"}
MANA_REQUEST_MODES = {"uct-mana-requests", "uct-mana-requests-custom", "uct-uniform-mana"}
NEURAL_VALUE = {"neural", "mixed"}
OUTCOMES = ("win", "draw", "turn_limit", "decision_limit")
_custom_decks = {}
_mast_buckets = 0
_mast_table = None


class UctExperimentWork(c.Structure):
    _fields_ = [(name, c.c_int64) for name in (
        "reuse_searches", "reuse_matches", "reuse_orderings",
        "terminal_probes", "terminal_proofs", "terminal_cache_hits",
    )]


class UctReuseWork(c.Structure):
    _fields_ = [("experiment", UctExperimentWork), *[(name, c.c_int64) for name in (
        "retained_nodes", "incompatible_worlds", "imported_searches", "imported_visits",
    )]]

class UctChoiceWork(c.Structure):
    _fields_ = [(name, c.c_int64) for name in (
        "tree_choices", "forced_tree_choices", "rollout_choices", "reached_budget", "sampled_worlds",
    )]


class UctChoiceReuseWork(c.Structure):
    _fields_ = [("work", UctChoiceWork), ("reuse", UctReuseWork)]


class MastBucket(c.Structure):
    _fields_ = [("count", c.c_uint64), ("total", c.c_double)]


def initialize_matches(library, model, budget, custom_paths, clock_ns, uct_experiment, choice_budget,
                       choice_reuse, collect_mast, mast_table, random_candidates):
    global _mast_buckets, _mast_table
    evaluator.initialize(library, model, budget, False)
    if choice_budget:
        measured = native._library.cards_play_uct_choice_match
        measured.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64, c.POINTER(UctChoiceWork))
        measured.restype = c.c_int
        if random_candidates is not None:
            measured = native._library.cards_play_ranked_choice_match
            measured.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64, c.POINTER(UctChoiceWork),
                                 c.c_int, c.c_int)
            measured.restype = c.c_int
        if choice_reuse:
            measured = native._library.cards_play_uct_choice_reuse_match
            measured.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64, c.POINTER(UctChoiceReuseWork))
            measured.restype = c.c_int
        if collect_mast or mast_table:
            count = native._library.cards_uct_mast_bucket_count
            count.argtypes, count.restype = (), c.c_size_t
            _mast_buckets = count()
            measured = native._library.cards_play_uct_mast_match
            measured.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64, c.POINTER(UctChoiceWork),
                                 c.POINTER(MastBucket), c.POINTER(MastBucket), c.c_size_t)
            measured.restype = c.c_int
            if mast_table:
                if len(mast_table) != _mast_buckets:
                    raise ValueError("Frozen MAST table length differs from the native catalog")
                _mast_table = (MastBucket * _mast_buckets)(*(MastBucket(*row) for row in mast_table))
    if uct_experiment:
        use_stats = uct_experiment == UCT_REUSE_STATS
        measured = (native._library.cards_play_uct_reuse_match if use_stats
                    else native._library.cards_play_uct_experiment_match)
        measured.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64,
                             c.POINTER(UctReuseWork if use_stats else UctExperimentWork))
        measured.restype = c.c_int
        if use_stats:
            previous = native._library.cards_play_uct_experiment_match
            previous.argtypes = (*native._library.cards_play_match.argtypes[:-1], c.c_int64, c.POINTER(UctExperimentWork))
            previous.restype = c.c_int
    if clock_ns:
        timed = native._library.cards_play_timed_match
        timed.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                          c.POINTER(native._Report), evaluator._Observer, c.c_void_p, c.c_int64)
        timed.restype = c.c_int
    _custom_decks.clear()
    for path in custom_paths:
        definitions = []
        for name, count in load_deck(path).items():
            encoded = name.encode("utf-8")
            definition = native._library.cards_definition_id(encoded, len(encoded))
            if not definition:
                raise ValueError(f"Unsupported card {name} in {path}")
            definitions.extend([definition] * count)
        _custom_decks[str(path)] = definitions


def play_pair(task):
    (matchup, repeat, seed_base, variant, baseline, candidate_iterations, candidate_worlds, candidate_depth,
     clock_ns, choice_budget, collect_mast, custom_paths, random_candidates, open_lists, training_search) = task
    colors = tuple(Path(path).stem for path in custom_paths) if custom_paths else native.PAIRINGS[matchup]
    seed = seed_base + matchup * 10_000 + repeat
    starter = repeat % 2
    if custom_paths:
        first, second = (_custom_decks[path] for path in custom_paths)
        game = native._GameConfig(seed, starter, 20, 7, 60, 0)
        if min(len(first), len(second)) < 60 or len(first) + len(second) > len(game.definitions):
            raise ValueError(f"Invalid deck sizes for {colors}")
        game.deck_size[:] = (len(first), len(second))
        game.definitions[:len(first) + len(second)] = first + second
    else:
        game = native.create_game(colors, seed, starter, open_lists)
    if custom_paths and open_lists:
        game.menu_flags |= 4  # MenuFlag::open_decklists
    if MANA_REQUEST_MODES.intersection((variant, baseline)):
        game.menu_flags |= 1  # Both agents can execute native mana actions.
    rows = []
    for seat in (starter, 1 - starter):
        names = [baseline, baseline]
        names[seat] = variant
        worlds, iterations, depth, settlement = native._budget
        agents = (native._Agent * 2)(*(native._Agent(BACKENDS[name], 0 if name in UCT_BACKENDS else 3,
                     candidate_worlds if index == seat else worlds,
                     candidate_iterations if index == seat else iterations,
                     candidate_depth if index == seat else depth, settlement,
                     None if name in UCT_BACKENDS else native._encoder)
                     for index, name in enumerate(names)))
        report = native._Report()
        values, priors, fallbacks, search_ns = ([0, 0] for _ in range(4))
        history_attempts, history_advances = [0, 0], [0, 0]
        timed_trajectories, timed_advances = [0, 0], [0, 0]
        decision_ns = ([], [])
        choice_reuse = bool(choice_budget and set(names) & UCT_DETAILED_WORK)
        uct_experiment = choice_reuse or (not choice_budget and bool(set(names) & UCT_EXPERIMENTS.keys()))
        use_stats = not choice_budget and bool(set(names) & UCT_STATE_REUSE)
        experiment = (UctExperimentWork * 2)()
        reuse_work = (UctReuseWork * 2)() if use_stats else None
        choice_work = (UctChoiceWork * 2)() if choice_budget else None
        extended = (UctChoiceReuseWork * 2)() if choice_reuse else None
        learned = (MastBucket * _mast_buckets)() if collect_mast else None
        observed_proofs = [0, 0]

        @evaluator._Observer
        def observe(_, pointer):
            event = pointer.contents
            actor = event.actor
            values[actor] += event.neural_values
            priors[actor] += event.neural_priors
            fallbacks[actor] += event.heuristic_values
            history_attempts[actor] += event.history_attempts
            history_advances[actor] += event.history_advances
            proofs = (reuse_work[actor].experiment if use_stats else experiment[actor]).terminal_proofs
            if event.trajectories or event.advances or proofs != observed_proofs[actor]:
                observed_proofs[actor] = proofs
                search_ns[actor] += event.elapsed_ns
                if clock_ns and event.phase != 16:  # Phase::pregame has a shared opening policy.
                    decision_ns[actor].append(event.elapsed_ns)
                    timed_trajectories[actor] += event.trajectories
                    timed_advances[actor] += event.advances
            return 1

        start = perf_counter()
        match_args = (c.byref(game), agents, 100, 8000, c.byref(report), observe, None, clock_ns)
        if collect_mast or _mast_table is not None:
            ok = native._library.cards_play_uct_mast_match(*match_args[:-1], choice_budget, choice_work,
                                                          _mast_table, learned, _mast_buckets)
        elif choice_reuse:
            ok = native._library.cards_play_uct_choice_reuse_match(*match_args[:-1], choice_budget, extended)
            choice_work = [row.work for row in extended]
            reuse_work = [row.reuse for row in extended]
        elif variant in RANKED_CUSTOM:
            ok = native._library.cards_play_ranked_choice_match(*match_args[:-1], choice_budget, choice_work,
                                                                seat, random_candidates)
        elif choice_budget:
            ok = native._library.cards_play_uct_choice_match(*match_args[:-1], choice_budget, choice_work)
        elif use_stats:
            ok = native._library.cards_play_uct_reuse_match(*match_args, reuse_work)
        elif uct_experiment:
            ok = native._library.cards_play_uct_experiment_match(*match_args, experiment)
        elif clock_ns:
            ok = native._library.cards_play_timed_match(*match_args)
        else:
            # The collector requests root statistics, which also changes how
            # the native match executes compound combat decisions.
            ok = native._library.cards_play_match(*match_args[:-1], int(training_search))
        seconds = perf_counter() - start
        if not ok or not 0 <= report.status < len(OUTCOMES) or any(
                values[actor] and names[actor] not in NEURAL_VALUE for actor in range(2)):
            raise RuntimeError(f"Invalid match for {variant}, {colors}, seed {seed}, status {report.status}")
        winner = OUTCOMES[report.status]
        if winner == "win":
            winner = baseline if report.lost_players & (1 << seat) else variant
        rows.append(dict(matchup="/".join(colors), seed=seed, starting_seat=starter, variant=variant, baseline=baseline,
                         variant_seat=seat, winner=winner, turn=report.turn, seconds=seconds,
                         searches=list(report.searches), trajectories=list(report.trajectories),
                         advances=list(report.advances), neural_priors=priors, neural_values=values,
                         value_fallbacks=fallbacks, search_ns=search_ns, decision_ns=decision_ns,
                         history_attempts=history_attempts, history_advances=history_advances,
                         timed_trajectories=timed_trajectories, timed_advances=timed_advances,
                         uct_experiment=[{key: getattr(work, key) for key, _ in UctExperimentWork._fields_}
                                         for work in ([row.experiment for row in reuse_work] if reuse_work is not None else experiment)]
                         if uct_experiment else None,
                         **({"uct_reuse": [{key: getattr(work, key) for key, _ in UctReuseWork._fields_ if key != "experiment"}
                                           for work in reuse_work]} if reuse_work is not None else {}),
                         **({"choice_work": [{key: getattr(work, key) for key, _ in UctChoiceWork._fields_}
                                             for work in choice_work]} if choice_budget else {}),
                         **({"mast_training": [(i, row.count, row.total) for i, row in enumerate(learned) if row.count],
                             "mast_buckets": _mast_buckets} if collect_mast else {})))
    return rows


def match_summary(pairs, variant, baseline, clock_ns, sprt=False):
    games = [game for pair in pairs for game in pair]
    outcome = {baseline: 0, "draw": 0.5, variant: 1}
    groups = defaultdict(list)
    outcomes_by_matchup = defaultdict(Counter)
    sweep_pairs = {}
    for pair in pairs:
        outcomes_by_matchup[pair[0]["matchup"]].update(row["winner"] for row in pair)
        if all(game["winner"] in outcome for game in pair):
            groups[pair[0]["matchup"]].append(mean(outcome[game["winner"]] for game in pair))
            sweep_pairs[pair[0]["matchup"], pair[0]["seed"]] = [outcome[row["winner"]] for row in pair]
    scores = [score for group in groups.values() for score in group]
    rng = random.Random(72)
    bootstrap = sorted(mean(score for group in groups.values() for score in rng.choices(group, k=len(group)))
                       for _ in range(6000)) if len(scores) >= 2 else []
    counts = {}
    for name in (variant, baseline):
        seats = [(game, game["variant_seat"] if name == variant else 1 - game["variant_seat"]) for game in games]
        counts[name] = {field: sum(game[field][seat] for game, seat in seats)
                        for field in ("searches", "trajectories", "advances", "neural_priors", "neural_values",
                                      "value_fallbacks", "search_ns", "history_attempts", "history_advances")}
        row = counts[name]
        row["ms_per_search"] = row["search_ns"] / (1e6 * row["searches"]) if row["searches"] else None
        if name in UCT_EXPERIMENTS and games[0]["uct_experiment"] is not None:
            row["uct_experiment"] = {field: sum(game["uct_experiment"][seat][field] for game, seat in seats)
                                     for field, _ in UctExperimentWork._fields_}
        if name in UCT_STATE_REUSE and "uct_reuse" in games[0]:
            row["uct_reuse"] = {field: sum(game["uct_reuse"][seat][field] for game, seat in seats)
                                for field, _ in UctReuseWork._fields_ if field != "experiment"}
        if "choice_work" in games[0]:
            row["choice_work"] = {field: sum(game["choice_work"][seat][field] for game, seat in seats)
                                  for field, _ in UctChoiceWork._fields_}
        if bool(row["neural_priors"]) != (name not in UCT_BACKENDS) or (
                name in NEURAL_VALUE and not row["neural_values"]):
            raise RuntimeError(f"Unexpected neural inference in {name} versus {variant}")
        if clock_ns:
            durations = sorted(nanos for game, seat in seats for nanos in game["decision_ns"][seat])
            if not durations:
                raise RuntimeError(f"No timed decisions in {name} versus {variant}")
            row.update(timed_decisions=len(durations), timed_ms_mean=mean(durations) / 1e6,
                       timed_ms_median=median(durations) / 1e6, timed_ms_p95=durations[int(0.95 * len(durations))] / 1e6,
                       timed_ms_max=durations[-1] / 1e6,
                       timed_over_budget_plus_ms=sum(nanos > clock_ns + 1_000_000 for nanos in durations),
                       trajectories_per_timed_decision=sum(game["timed_trajectories"][seat] for game, seat in seats) / len(durations),
                       timed_total_steps_per_second=1e9 * sum(game["timed_advances"][seat] for game, seat in seats) / sum(durations))
    return dict(winners=dict(Counter(game["winner"] for game in games)), completed_pairs=len(scores),
                paired_score=mean(scores) if scores else None,
                paired_bootstrap_95=[bootstrap[150], bootstrap[5849]] if bootstrap else None, work=counts,
                by_matchup=dict(outcomes_by_matchup),
                **({"sprt": sweep_sprt(sweep_pairs)} if sprt else {}))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def matches(args):
    candidate_iterations = args.candidate_iterations or args.iterations
    candidate_worlds = args.candidate_worlds or args.worlds
    candidate_depth = args.candidate_depth or args.depth
    if (not 1 <= args.worlds <= min(args.iterations, 64) or not 1 <= candidate_worlds <= min(candidate_iterations, 64)
            or max(args.iterations, candidate_iterations) > 1_000_000 or max(args.depth, candidate_depth) > 128):
        raise ValueError("Invalid search budget")
    if args.jobs > 61 or args.seeds > 10_000:
        raise ValueError("Maximums are 61 workers and 10000 seeds per matchup")
    library = args.library.resolve(strict=True)
    model = args.model.resolve(strict=True) if args.model else None
    variants = args.variants or (list(ROLLOUT_BACKENDS)[1:] if args.baseline == "final-material"
                                 else ["neural", "playout", "mixed"])
    if len(set(variants)) != len(variants) or args.baseline in variants:
        raise ValueError("Select each evaluator at most once and keep it distinct from the baseline")
    if model is None and not set([args.baseline, *variants]) <= UCT_BACKENDS.keys():
        raise ValueError("--model is required for an evaluator that uses a neural prior or value")
    names = {args.baseline, *variants}
    choice_budget = args.choice_budget or 0
    if choice_budget and (args.clock_ms or choice_budget > 10_000_000 or not names <= CHOICE_UCT.keys()):
        raise ValueError("Choice budgeting requires uniform UCT on both sides and no deadline")
    choice_reuse = bool(choice_budget and names & UCT_DETAILED_WORK)
    if bool(RANKED_CUSTOM.intersection(variants)) != (args.random_candidates is not None) or args.baseline in RANKED_CUSTOM:
        raise ValueError("--random-candidates requires a custom ranked-request or mana-request variant")
    if args.random_candidates is not None and (not 0 <= args.random_candidates <= 62
            or not choice_budget or choice_reuse or args.collect_mast or args.mast_table):
        raise ValueError("--random-candidates requires a choice-budgeted arena and a quota from 0 to 62")
    uct_experiment = UCT_REUSE_STATS if names & UCT_STATE_REUSE else bool(names & UCT_EXPERIMENTS.keys())
    if args.training_search and (args.clock_ms or choice_budget or uct_experiment):
        raise ValueError("Training search uses the fixed-iteration root-statistics match API")
    if uct_experiment and not names <= CHOICE_UCT.keys():
        raise ValueError("Measured reuse and terminal backends require uniform UCT on both sides")
    if bool(args.mast_table) != ("uct-mast-frozen" in names):
        raise ValueError("uct-mast-frozen requires --mast-table")
    if (args.collect_mast or args.mast_table) and (not choice_budget or len(variants) != 1 or choice_reuse
            or (args.collect_mast and (args.mast_table or "uct-mast" not in names))):
        raise ValueError("MAST training and evaluation each require a single choice-budgeted comparison")
    mast_table = None
    if args.mast_table:
        source = json.loads(args.mast_table.read_text(encoding="utf-8"))
        if source["library_sha256"] != native.digest(library):
            raise ValueError("The frozen MAST table requires the same native catalog build used for training")
        mast_table = source["buckets"]
    clock_ns = (args.clock_ms or 0) * 1_000_000
    if args.clock_ms and (args.clock_ms > 60000 or not set([args.baseline, *variants]) <= (ROLLOUT_BACKENDS | UCT_BACKENDS).keys()):
        raise ValueError("The timed arena requires final-leaf agents and at most 60 s per decision")
    deck_pairs = [tuple(str(path.resolve(strict=True)) for path in pair) for pair in args.decks] if args.decks else [None] * len(native.PAIRINGS)
    custom_paths = sorted({Path(path) for pair in deck_pairs if pair for path in pair})
    if args.seed + (len(deck_pairs) - 1) * 10_000 + args.seeds > 2**32:
        raise ValueError("The chosen seeds do not fit the native 32-bit seed")
    tasks = [(matchup, repeat, args.seed, name, args.baseline, candidate_iterations, candidate_worlds,
              candidate_depth, clock_ns, choice_budget, args.collect_mast, paths, args.random_candidates,
              args.open_lists, args.training_search)
             for repeat in range(args.seeds) for matchup, paths in enumerate(deck_pairs) for name in variants]
    budget = (args.worlds, args.iterations, args.depth, 8)
    pairs = defaultdict(list)
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    mast_totals = None
    with (args.output / "matches.jsonl").open("x", encoding="utf-8") as log, ProcessPoolExecutor(
        max_workers=args.jobs, initializer=initialize_matches,
        initargs=(library, model, budget, custom_paths, clock_ns, uct_experiment and not choice_budget, choice_budget,
                  choice_reuse, args.collect_mast, mast_table, args.random_candidates),
    ) as pool:
        pending = [pool.submit(play_pair, task) for task in tasks]
        try:
            for done, future in enumerate(as_completed(pending), 1):
                pair = future.result()
                pairs[pair[0]["variant"]].append(pair)
                for game in pair:
                    if args.collect_mast:
                        buckets = game.pop("mast_buckets")
                        if mast_totals is None:
                            mast_totals = [[0, 0.0] for _ in range(buckets)]
                        for index, count, value in game.pop("mast_training"):
                            mast_totals[index][0] += count
                            mast_totals[index][1] += value
                    log.write(json.dumps(game) + "\n")
                log.flush()
                if done % 10 == 0 or done == len(tasks):
                    print(f"{done}/{len(tasks)} pairs in {perf_counter() - start:.1f} s", flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if mast_totals is not None:
        write_json(args.output / "mast-table.json", dict(library_sha256=native.digest(library),
                   seed=args.seed, seeds_per_matchup=args.seeds, buckets=mast_totals))
    write_json(args.output / "matches-summary.json", dict(
        worlds=args.worlds, candidate_worlds=candidate_worlds, iterations=args.iterations,
        candidate_iterations=candidate_iterations, choice_budget=choice_budget,
        random_candidates=args.random_candidates,
        baseline=args.baseline, depth=args.depth, candidate_depth=candidate_depth, settlement=8,
        open_lists=args.open_lists, training_search=args.training_search, jobs=args.jobs, clock_ms=args.clock_ms,
        deck_pairs=deck_pairs if args.decks else native.PAIRINGS,
        seed=args.seed, seeds_per_matchup=args.seeds, model_sha256=native.digest(model) if model else None,
        library_sha256=native.digest(library), elapsed_seconds=perf_counter() - start,
        mast_table_sha256=native.digest(args.mast_table) if args.mast_table else None,
        comparisons={name: match_summary(sorted(pairs[name], key=lambda pair: pair[0]["seed"]), name,
                                         args.baseline, clock_ns, args.sprt) for name in variants}))


def tactics(args):
    path = args.output / "tactics.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    expected = ("material", "neural", "playout", "mixed", "reference")
    keys = {(row["checkpoint"], row["seed"]) for row in rows}
    if not keys or any(len(groups[mode]) != len(keys) or
                       {(row["checkpoint"], row["seed"]) for row in groups[mode]} != keys for mode in expected):
        raise ValueError("Incomplete paired tactical matrix")
    summary = {}
    for mode in expected:
        trials = groups[mode]
        summary[mode] = {field: sum(int(row[field]) for row in trials) for field in (
            "hit", "reference_agreement", "advances", "neural_priors", "neural_values", "value_fallbacks")}
        milliseconds = [float(row["ms"]) for row in trials]
        summary[mode].update(cases=len(keys), total_ms=sum(milliseconds), median_ms=median(milliseconds),
                             iterations=int(trials[0]["iterations"]))
    write_json(args.output / "tactics-summary.json", dict(checkpoints=len({case for case, _ in keys}),
               worlds=sorted({int(row["worlds"]) for row in rows}), depth=int(rows[0]["depth"]), modes=summary))


def rollouts(args):
    def read(name):
        with (args.output / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    kernels = defaultdict(list)
    for row in read("kernel.csv"):
        kernels[row["mode"]].append(row)
    kernel = {}
    for name, rows in kernels.items():
        totals = {field: sum(int(row[field]) for row in rows)
                  for field in ("runs", "steps", "terminal", "capped", "deck_outs")}
        totals["steps_per_second"] = 1000 * totals["steps"] / sum(float(row["ms"]) for row in rows)
        totals["steps_per_rollout"] = totals["steps"] / totals["runs"]
        kernel[name] = totals

    cases = defaultdict(list)
    for row in read("tactics.csv"):
        cases[row["mode"]].append(row)
    baseline = cases["final-material"]
    keys = {(row["checkpoint"], row["seed"]) for row in baseline}
    if not keys or set(cases) != set(ROLLOUT_BACKENDS) or any(
        len(rows) != len(keys) or {(row["checkpoint"], row["seed"]) for row in rows} != keys
        for rows in cases.values()
    ):
        raise ValueError("Incomplete paired rollout matrix")

    def by_checkpoint(rows):
        hits = defaultdict(list)
        for row in rows:
            hits[row["checkpoint"]].append(int(row["hit"]))
        return {name: mean(values) for name, values in hits.items()}

    base_hits = by_checkpoint(baseline)
    modes = {}
    for name, rows in cases.items():
        hits = by_checkpoint(rows)
        totals = {field: sum(int(row[field]) for row in rows)
                  for field in ("hit", "advances", "runs", "rollout_steps", "terminal", "capped", "deck_outs")}
        totals.update(median_ms=median(float(row["ms"]) for row in rows),
                      mean_ms=mean(float(row["ms"]) for row in rows),
                      checkpoints_majority=sum(rate > 0.5 for rate in hits.values()),
                      better_than_material=sum(rate > base_hits[case] for case, rate in hits.items()),
                      worse_than_material=sum(rate < base_hits[case] for case, rate in hits.items()))
        modes[name] = totals
    write_json(args.output / "rollout-summary.json", dict(kernel=kernel, tactics=modes, checkpoints=len(base_hits),
               cases=len(keys), iterations=int(baseline[0]["iterations"]), depth=int(baseline[0]["depth"]),
               worlds=sorted({int(row["worlds"]) for row in baseline})))


def summarize_t1(args):
    with (args.output / "kernel.csv").open(encoding="utf-8", newline="") as stream:
        kernel_rows = list(csv.DictReader(stream))
    kernel = {field: sum(int(row[field]) for row in kernel_rows)
              for field in ("runs", "steps", "terminal", "capped", "deck_outs")}
    kernel["steps_per_second"] = 1000 * kernel["steps"] / sum(float(row["ms"]) for row in kernel_rows)
    kernel["steps_per_rollout"] = kernel["steps"] / kernel["runs"]

    with (args.output / "tactics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_mode = defaultdict(lambda: defaultdict(list))
    keys = {(row["checkpoint"], row["seed"]) for row in rows}
    for row in rows:
        by_mode[row["mode"]][row["checkpoint"]].append(row)
    modes = {}
    for name in ("uct-uniform", "uct-softmax", "uct-greedy-32", "greedy-32"):
        positions = by_mode[name]
        trials = [row for seeds in positions.values() for row in seeds]
        if not keys or len(trials) != len(keys) or {(row["checkpoint"], row["seed"]) for row in trials} != keys:
            raise ValueError(f"Incomplete tactical cases for {name}")
        regrets, agreements = [], []
        per_position = {}
        for position, seeds in positions.items():
            regret = [float(row["regret"]) for row in seeds if row["regret"]]
            rank = [float(row["rank_correct"]) / int(row["rank_pairs"]) for row in seeds if int(row["rank_pairs"])]
            if regret:
                regrets.append(mean(regret))
            if rank:
                agreements.append(mean(rank))
            per_position[position] = dict(hit=mean(int(row["hit"]) for row in seeds),
                                          gold_hit=mean(int(row["gold_hit"]) for row in seeds),
                                          gold_reference_hit=mean(int(row["gold_reference_hit"]) for row in seeds),
                                          regret=mean(regret) if regret else None, rank=mean(rank) if rank else None)
        modes[name] = dict(checkpoints=len(positions), majority_hits=sum(item["hit"] > 0.5 for item in per_position.values()),
                           witness_agreement=mean(item["hit"] for item in per_position.values()),
                           gold_agreement=mean(item["gold_hit"] for item in per_position.values()),
                           gold_reference_witness=mean(item["gold_reference_hit"] for item in per_position.values()),
                           regret=mean(regrets) if regrets else None, regret_positions=len(regrets),
                           sibling_order=mean(agreements) if agreements else None, order_positions=len(agreements),
                           median_ms=median(float(row["ms"]) for row in trials), per_position=per_position)
    write_json(args.output / "t1-summary.json", dict(kernel=kernel, tactics=modes, iterations=int(rows[0]["iterations"]),
                                                     worlds=int(rows[0]["worlds"]), depth=int(rows[0]["depth"])))


def collect_calibration(args):
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    teacher = args.teacher.resolve(strict=True)
    if native.digest(teacher) != manifest["native"]:
        raise ValueError("Use the original library that generated the validation features")
    if args.games > 10_000:
        raise ValueError("Use at most 10000 fresh games per matchup")
    native.initialize(teacher, args.data / "encoder-v2.pv", tuple(manifest["budget"]))
    args.output.mkdir(parents=True, exist_ok=False)
    seed_base = 243_000_000
    for matchup, colors in enumerate(native.PAIRINGS):
        rows = []
        skipped = 0
        for game in range(args.games):
            seed = seed_base + matchup * 1_000_000 + game
            for retry in range(20):
                result = native.play(colors, seed + retry * 10_000, game % 2, manifest["examples"])
                if result is not None:
                    rows.extend(result)
                    break
                skipped += 1
            else:
                raise RuntimeError(f"Unable to finish {colors} for seed {seed}")
        path = args.output / f"validation-{'-'.join(colors)}-0000.npz"
        native.save_shard(path, rows, args.games, skipped)
        print(f"{'/'.join(colors)}: {args.games} games, {len(rows)} positions", flush=True)
    write_json(args.output / "dataset.json", dict(manifest, games=0, validation_games=args.games,
               fresh_seed_base=seed_base))


def calibration(args):
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if native.digest(args.teacher) != manifest["native"]:
        raise ValueError("Use the original library that generated the validation features")
    model = PolicyValueModel.load(args.checkpoint)
    semantics = native.semantic_bundles(native.bind(args.teacher.resolve(strict=True)))
    shards = sorted(args.data.glob("validation-*.npz"))
    if not shards:
        raise ValueError("The dataset has no validation shards")
    args.output.mkdir(parents=True, exist_ok=True)
    saved_games, bins = 0, defaultdict(list)
    with (args.output / "calibration-positions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("matchup", "seed", "seat", "phase", "turn", "prediction", "observed_score"))
        for path in shards:
            shard = native.Shard(path, semantics)
            saved_games += int(shard.data["completed_games"])
            matchup = path.stem.rsplit("-", 1)[0].removeprefix("validation-")
            for start in range(0, len(shard), 128):
                batch = [shard.item(i) for i in range(start, min(start + 128, len(shard)))]
                values = model.predict_batch([(item.state, ()) for item in batch])
                for index, (_, value) in enumerate(values, start):
                    state = shard.data["state"][index]
                    phase = int(state[8:24].argmax()) + 1
                    group = {4: "main1", 13: "main2", 14: "end", 15: "end"}.get(
                        phase, "combat" if 5 <= phase <= 12 else "other")
                    turn = round(float(native.np.expm1(state[0])))
                    prediction = (float(value) + 1) / 2
                    observed = (float(shard.data["outcome"][index]) + 1) / 2
                    bins[group].append((prediction, observed))
                    writer.writerow((matchup, int(shard.data["seeds"][index]), int(shard.data["seats"][index]),
                                     group, turn, prediction, observed))

    bins["all"] = [row for rows in bins.values() for row in rows]
    summary = {}
    for group, rows in sorted(bins.items()):
        buckets = defaultdict(list)
        for prediction, observed in rows:
            buckets[min(9, int(prediction * 10))].append((prediction, observed))
        reliability = [dict(lower=i / 10, upper=(i + 1) / 10, positions=len(cell),
                            prediction=mean(p for p, _ in cell), observed=mean(y for _, y in cell))
                       for i, cell in sorted(buckets.items())]
        summary[group] = dict(positions=len(rows), brier=mean((p - y) ** 2 for p, y in rows),
                              brier_constant_half=mean((0.5 - y) ** 2 for _, y in rows),
                              calibration_error=sum(cell["positions"] * abs(cell["prediction"] - cell["observed"])
                                                    for cell in reliability) / len(rows), reliability=reliability)
    split = "fresh self-play" if "fresh_seed_base" in manifest else "checkpoint validation"
    if saved_games != manifest["validation_games"] * len(native.PAIRINGS):
        raise ValueError("The calibration dataset is missing games")
    write_json(args.output / "calibration-summary.json", dict(games=saved_games, split=split,
               checkpoint_sha256=native.digest(args.checkpoint), phases=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="check", required=True)
    match = commands.add_parser("matches", help="compare every selected evaluator against material")
    match.add_argument("--model", type=Path, help="required for agents with neural policy or value")
    match.add_argument("--library", type=Path, default=native.LIBRARY)
    match.add_argument("--worlds", type=native.count_arg, default=4)
    match.add_argument("--iterations", type=native.count_arg, default=128)
    match.add_argument("--candidate-iterations", type=native.count_arg, help="override the variant budget only")
    match.add_argument("--candidate-worlds", type=native.count_arg, help="override the variant's world pool size only")
    match.add_argument("--candidate-depth", type=native.count_arg, help="override the variant's depth only")
    match.add_argument("--open-lists", action="store_true", help="use public decklists for both players")
    match.add_argument("--training-search", action="store_true", help="request root statistics like the training collector")
    match.add_argument("--choice-budget", type=native.count_arg, help="common simulated choices per search")
    match.add_argument("--random-candidates", type=int, help="override the quota for the custom ranked-request or mana-request variant")
    match.add_argument("--sprt", action="store_true", help="report the first sweep SPRT boundary")
    match.add_argument("--collect-mast", action="store_true", help="aggregate terminal rollout returns for later use")
    match.add_argument("--mast-table", type=Path, help="frozen table from an earlier --collect-mast run")
    match.add_argument("--baseline", choices=BACKENDS, default="material")
    match.add_argument("--clock-ms", type=native.count_arg, help="same cooperative time budget for both agents")
    match.add_argument("--decks", type=Path, nargs=2, action="append", metavar=("DECK_A", "DECK_B"),
                       help="replace the ANB pairings with one or more .dck pairs")
    match.add_argument("--depth", type=native.count_arg, default=16)
    match.add_argument("--seed", type=native.count_arg, default=193_000_003, help="base seed for paired openings")
    match.add_argument("--seeds", type=native.count_arg, default=4, help="seeds per ANB matchup and comparison")
    match.add_argument("--jobs", type=native.count_arg, default=4)
    match.add_argument("--variants", choices=list(BACKENDS)[1:], nargs="+")
    calibrate = commands.add_parser("calibration", help="score the value head on held-out self-play games")
    for name in ("data", "teacher", "checkpoint"):
        calibrate.add_argument("--" + name, type=Path, required=True)
    fresh = commands.add_parser("collect-calibration", help="collect new games from the original teacher")
    fresh.add_argument("--data", type=Path, required=True, help="original training dataset and encoder scaffold")
    fresh.add_argument("--teacher", type=Path, required=True)
    fresh.add_argument("--games", type=native.count_arg, default=20, help="fresh games per ANB matchup")
    for command in (match, calibrate, fresh, commands.add_parser("tactics", help="summarize the native tactical CSV"),
                    commands.add_parser("rollouts", help="summarize rollout kernel and length ablation CSVs"),
                    commands.add_parser("t1", help="summarize UCT rollout, tactical hit, regret and sibling ranking")):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"matches": matches, "calibration": calibration, "collect-calibration": collect_calibration,
     "tactics": tactics, "rollouts": rollouts, "t1": summarize_t1}[args.check](args)


if __name__ == "__main__":
    main()
