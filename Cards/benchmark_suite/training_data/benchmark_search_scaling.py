"""Fixed-checkpoint, fixed-trajectory ablation of neural leaf scale and PUCT exploration.

Each lane plays the unchanged G5 search directly in both seats on matched seeds.
No material blending is introduced; pre-existing inference fallbacks remain active.
Native root telemetry uses the engine's canonical reported action groups.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
from time import perf_counter


LANES = {
    "reference": (1.0, 1.0),
    "puct-1.5": (1.0, 1.5),
    "puct-2": (1.0, 2.0),
    "puct-4": (1.0, 4.0),
    "value-0.5": (0.5, 1.0),
    "value-0.25": (0.25, 1.0),
    "value-0.5-puct-1.5": (0.5, 1.5),
}
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
OUTCOMES = ("win", "draw", "turn_limit", "decision_limit")
_native = _observer_type = _play = _legacy = _options = _agents = None


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def digest(path):
    with Path(path).open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def root_metrics(visits, values):
    """Use only visited Q-values; entropy denominator includes all reported groups."""
    if len(visits) != len(values) or any(v < 0 for v in visits):
        raise ValueError("Invalid root statistic")
    total = sum(visits)
    if not total:
        return None
    active = [(v, q) for v, q in zip(visits, values) if v]
    if any(not math.isfinite(q) or not -1.000001 <= q <= 1.000001 for _, q in active):
        raise ValueError("Invalid visited Q-value")
    n = len(visits)
    entropy = -sum((v / total) * math.log(v / total) for v, _ in active)
    qs = sorted((q for _, q in active), reverse=True)
    weighted_q = sum(v * q for v, q in active) / total
    return {
        "reported_actions": n,
        "visited_actions": len(active),
        "coverage": len(active) / n,
        "root_visits": total,
        "entropy": entropy,
        "normalized_entropy": entropy / math.log(n) if n > 1 else 0.0,
        "effective_actions": math.exp(entropy),
        "top_visit_share": max(visits) / total,
        "weighted_q": weighted_q,
        "q_range": qs[0] - qs[-1] if len(qs) >= 2 else None,
        "q_top_gap": qs[0] - qs[1] if len(qs) >= 2 else None,
        "weighted_q_std": math.sqrt(sum(v * (q - weighted_q) ** 2 for v, q in active) / total),
    }


class Metrics:
    def __init__(self):
        self.sums = Counter()
        self.counts = Counter()

    def add(self, values):
        for name, value in values.items():
            if value is not None:
                self.sums[name] += value
                self.counts[name] += 1

    def export(self):
        return {name: {"sum": self.sums[name], "count": count,
                       "mean": self.sums[name] / count}
                for name, count in sorted(self.counts.items())}


def stage(turn):
    return "early" if turn <= 10 else "mid" if turn <= 25 else "late"


def initialize(library, model, budget):
    # Import the engine only inside initialized workers so numerical tests are standalone.
    global _native, _observer_type, _play, _legacy, _options, _agents
    from learning_curve import native
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE, _Observer
    native.initialize(Path(library), Path(model), budget, True, schema=5)
    _native, _observer_type = native, _Observer
    _agents = (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, native._encoder)
                                    for _ in range(2)])
    _options = (native.CandidateSearchOptions * 2)(*[native.CandidateSearchOptions(0, 0, 1) for _ in range(2)])
    arguments = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                 c.POINTER(native._Report), _Observer, c.c_void_p)
    _play = native._library.cards_play_candidate_scaling_match
    _play.argtypes = (*arguments, c.POINTER(native.CandidateSearchOptions),
                      c.POINTER(c.c_double), c.POINTER(c.c_double), c.c_int)
    _play.restype = c.c_int
    _legacy = native._library.cards_play_candidate_match
    _legacy.argtypes = (*arguments, c.c_int64, c.POINTER(native.CandidateSearchOptions))
    _legacy.restype = c.c_int


def play_game(colors, seed, starter, candidate_seat, settings, limits, open_lists,
              report_roots=True, legacy=False):
    native = _native
    game = native.create_game(colors, seed, starter, open_lists)
    report = native._Report()
    counters = [Counter(), Counter()]
    root_stats = [defaultdict(Metrics), defaultdict(Metrics)]
    errors = []
    trace = sha256()
    scales = (c.c_double * 2)(1.0, 1.0)
    multipliers = (c.c_double * 2)(1.0, 1.0)
    scales[candidate_seat], multipliers[candidate_seat] = settings

    @_observer_type
    def observe(_, pointer):
        try:
            event = pointer.contents
            actor = event.actor
            if actor not in (0, 1):
                raise ValueError(f"Invalid observer actor {actor}")
            work = counters[actor]
            # Exclude timing and root reports from the parity digest, retain moves and search work.
            identity = (event.turn, event.phase, event.decision, actor,
                        tuple(getattr(event.action, name) for name, _ in native._Action._fields_),
                        event.trajectories, event.advances, event.nodes,
                        event.neural_priors, event.heuristic_priors,
                        event.neural_values, event.heuristic_values)
            trace.update((repr(identity) + "\n").encode("utf-8"))
            for field in ("neural_priors", "heuristic_priors", "neural_values", "heuristic_values"):
                work[field] += getattr(event, field)
            if not event.trajectories or event.phase == 16:  # pregame is not the tested search
                return 1
            work["searches"] += 1
            work["search_wall_ns"] += event.elapsed_ns
            work["trajectories"] += event.trajectories
            work["advances"] += event.advances
            count = event.root_statistics_count
            if count and not bool(event.root_statistics):
                raise ValueError("Null root statistic buffer")
            if not count:
                work["missing_root_rows"] += 1
                return 1
            rows = event.root_statistics
            metrics = root_metrics([rows[i].visits for i in range(count)],
                                   [rows[i].mean_value for i in range(count)])
            if metrics is None:
                work["zero_visit_roots"] += 1
                return 1
            work["reported_roots"] += 1
            if count != event.root_actions:
                work["root_count_mismatch"] += 1
            if metrics["root_visits"] != event.trajectories:
                work["visit_count_mismatch"] += 1
            metrics["trajectories"] = event.trajectories
            metrics["advances"] = event.advances
            metrics["nodes"] = event.nodes
            root_stats[actor]["all"].add(metrics)
            root_stats[actor][stage(event.turn)].add(metrics)
            root_stats[actor][f"decision-{event.decision}"].add(metrics)
            return 1
        except Exception as error:
            errors.append(error)
            return 0

    started = perf_counter()
    arguments = (c.byref(game), _agents, *limits, c.byref(report), observe, None)
    if legacy:
        ok = _legacy(*arguments, 0, _options)
    else:
        ok = _play(*arguments, _options, scales, multipliers, int(report_roots))
    seconds = perf_counter() - started
    if errors:
        raise errors[0]
    if not ok or report.status not in range(len(OUTCOMES)):
        raise RuntimeError(f"Native scaling match failed: {colors}, seed={seed}, starter={starter}, "
                           f"seat={candidate_seat}, settings={settings}, return={ok}, status={report.status}")
    if report.status == 0:
        if report.lost_players not in (1, 2):
            raise ValueError(f"Invalid terminal loser mask {report.lost_players}")
        winner = "baseline" if report.lost_players & (1 << candidate_seat) else "candidate"
    else:
        winner = OUTCOMES[report.status]
    roles = (("candidate", candidate_seat), ("baseline", 1 - candidate_seat))
    return dict(matchup="/".join(colors), seed=seed, starting_seat=starter, candidate_seat=candidate_seat,
                winner=winner, turns=report.turn, seconds=seconds, trace_sha256=trace.hexdigest(),
                report=dict(status=report.status, lost_players=report.lost_players, turns=report.turn,
                            decisions=list(report.decisions), searches=list(report.searches),
                            trajectories=list(report.trajectories), advances=list(report.advances)),
                counters={role: dict(counters[seat]) for role, seat in roles},
                root_metrics={role: {group: accumulator.export() for group, accumulator in root_stats[seat].items()}
                              for role, seat in roles})


def play_pair(task):
    lane, colors, seed, starter, settings, limits, open_lists = task
    games = [play_game(colors, seed, starter, seat, settings, limits, open_lists) for seat in (0, 1)]
    return lane, games


def game_score(game):
    return {"candidate": 1.0, "baseline": 0.0, "draw": 0.5,
            "turn_limit": None, "decision_limit": None}[game["winner"]]


def paired_rows(games):
    pairs = defaultdict(dict)
    for game in games:
        key = (game["matchup"], game["seed"], game["starting_seat"])
        seat = game["candidate_seat"]
        if seat not in (0, 1) or seat in pairs[key]:
            raise ValueError(f"Invalid or duplicate seat in pair {key}")
        pairs[key][seat] = game_score(game)
    if any(set(seats) != {0, 1} for seats in pairs.values()):
        raise ValueError("Incomplete mirrored schedule")
    return pairs


def quantile(sorted_values, p):
    index = (len(sorted_values) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def paired_score(games, bootstrap_samples=5000, seed=71471):
    """Stratified bootstrap over mirrored seed pairs, never over individual games."""
    pairs = paired_rows(games)
    complete = defaultdict(list)
    observed = [score for seats in pairs.values() for score in seats.values() if score is not None]
    n = 2 * len(pairs)
    if not n:
        raise ValueError("Empty arena")
    for (matchup, _, _), seats in pairs.items():
        if None not in seats.values():
            complete[matchup].append(mean(seats.values()))
    flattened = [value for values in complete.values() for value in values]
    point = mean(flattened) if flattened else None
    interval = None
    # One completed pair per stratum cannot estimate within-stratum uncertainty.
    if set(complete) == {key[0] for key in pairs} and min(map(len, complete.values())) >= 2 and bootstrap_samples:
        rng = random.Random(seed)
        replicates = sorted(mean(rng.choice(values) for values in complete.values() for _ in values)
                            for _ in range(bootstrap_samples))
        interval = [quantile(replicates, 0.025), quantile(replicates, 0.975)]
    return dict(scheduled_games=n, completed_games=len(observed), scheduled_pairs=len(pairs),
                completed_pairs=len(flattened), conditional_pair_score=point,
                delta_vs_half=None if point is None else point - 0.5, paired_bootstrap_95=interval,
                all_scheduled_score_bounds=[sum(observed) / n, (sum(observed) + n - len(observed)) / n],
                outcomes=dict(Counter(game["winner"] for game in games)),
                by_matchup={matchup: dict(scheduled_pairs=sum(key[0] == matchup for key in pairs),
                                           completed_pairs=len(complete[matchup]),
                                           score=mean(complete[matchup]) if complete[matchup] else None)
                            for matchup in sorted({key[0] for key in pairs})})


def aggregate_telemetry(games):
    result = {}
    for role in ("candidate", "baseline"):
        counts = Counter()
        sums = defaultdict(Counter)
        samples = defaultdict(Counter)
        for game in games:
            counts.update(game["counters"][role])
            for group, metrics in game["root_metrics"][role].items():
                for name, value in metrics.items():
                    sums[group][name] += value["sum"]
                    samples[group][name] += value["count"]
        result[role] = dict(counters=dict(counts), groups={
            group: {name: dict(mean=sums[group][name] / count, count=count)
                    for name, count in sorted(sample.items())}
            for group, sample in sorted(samples.items())})
    return result


def parity_check(colors, seed, settings, limits, open_lists):
    kwargs = (colors, seed, 0, 0, settings, limits, open_lists)
    with_rows = play_game(*kwargs)
    without_rows = play_game(*kwargs, report_roots=False)
    def comparable(game):
        return game["trace_sha256"], game["report"]
    if comparable(with_rows) != comparable(without_rows):
        raise RuntimeError(f"Root reporting changed match behavior for settings {settings}")
    if settings == LANES["reference"]:
        old = play_game(*kwargs, report_roots=False, legacy=True)
        if comparable(with_rows) != comparable(old):
            raise RuntimeError("Default scaling differs from the original bounded candidate API")
    if not sum(role.get("reported_roots", 0) for role in with_rows["counters"].values()):
        raise RuntimeError("Parity match produced no root telemetry")
    return dict(settings=settings, trace_sha256=with_rows["trace_sha256"], report=with_rows["report"],
                root_reporting_equal=True, legacy_equal=True if settings == LANES["reference"] else None)


def run(args):
    # Prevent one BLAS thread pool per core in the parallel match workers.
    for key in THREAD_VARIABLES:
        os.environ[key] = "1"
    budget = (4, args.iterations, 12, 8)
    limits = (50, 8000)
    if args.iterations < 4 or not 0 <= args.seed < 2**32 or args.pairs_per_matchup >= 10_000:
        raise ValueError("Invalid budget or seed schedule")
    lanes = dict.fromkeys(("reference", *args.lanes)) if args.lanes else LANES
    lanes = {name: LANES[name] for name in lanes}
    if len(lanes) < 2:
        raise ValueError("Select at least one non-reference lane")
    library, model = args.library.resolve(), args.model.resolve()
    initialize(str(library), str(model), budget)
    schedule = [(tuple(colors), args.seed + 10_000 * i + repeat, repeat % 2)
                for i, colors in enumerate(_native.PAIRINGS) for repeat in range(args.pairs_per_matchup)]
    if not schedule or max(seed for _, seed, _ in schedule) >= 2**32:
        raise ValueError("Invalid seed schedule")
    args.output.mkdir(parents=True, exist_ok=False)
    plan = dict(model=str(model), model_sha256=digest(model), library=str(library), library_sha256=digest(library),
                seed=args.seed, budget=budget, limits=limits, open_lists=args.open_lists,
                pairs_per_matchup=args.pairs_per_matchup, jobs=args.jobs, lanes=lanes,
                candidate_settings=[0, 0, 1], baseline_settings=LANES["reference"],
                schedule=[dict(matchup="/".join(colors), seed=seed, starter=starter)
                          for colors, seed, starter in schedule])
    write_json(args.output / "plan.json", plan)
    parity = {}
    for lane, settings in lanes.items():
        parity[lane] = parity_check(schedule[0][0], schedule[0][1], settings, limits, args.open_lists)
        print(f"Parity passed: {lane}", flush=True)
    write_json(args.output / "parity.json", parity)
    started = perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize,
                             initargs=(str(library), str(model), budget)) as pool:
        for lane, settings in lanes.items():
            output = args.output / lane
            output.mkdir()
            tasks = [(lane, colors, seed, starter, settings, limits, args.open_lists)
                     for colors, seed, starter in schedule]
            games = []
            with (output / "games.jsonl").open("x", encoding="utf-8") as stream:
                for index, (name, pair) in enumerate(pool.map(play_pair, tasks), 1):
                    if name != lane:
                        raise RuntimeError("Worker returned wrong lane")
                    games.extend(pair)
                    for game in pair:
                        stream.write(json.dumps(game, allow_nan=False) + "\n")
                    stream.flush()
                    if index % 10 == 0 or index == len(tasks):
                        print(f"{lane}: {index}/{len(tasks)} pairs", flush=True)
            summary = dict(settings=settings, **paired_score(games), telemetry=aggregate_telemetry(games))
            write_json(output / "summary.json", summary)
            results[lane] = summary
            if lane == "reference":
                if any(games[i]["trace_sha256"] != games[i+1]["trace_sha256"]
                       or games[i]["report"] != games[i+1]["report"] for i in range(0, len(games), 2)):
                    raise RuntimeError("Identical A/A settings produced seat-label-dependent games")
    write_json(args.output / "summary.json", dict(plan=plan, parity=parity, lanes=results,
        arena_wall_seconds=perf_counter() - started,
        interpretation=["All lanes directly face the identical unscaled G5 checkpoint.",
                        "No deliberate material mixing; existing neural fallbacks remain unchanged.",
                        "Only successful nonterminal neural values are scaled; terminal rewards are unchanged.",
                        "PUCT multiplier does not alter forced first visits to unvisited actions.",
                        "Telemetry means weight searched roots, not independent games; rows may group complete plans.",
                        "Bootstrap uses completed mirrored pairs stratified by matchup, no multiplicity correction.",
                        "Small screens are exploratory; confirm selected settings with new seeds."]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "model", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--pairs-per-matchup", type=positive_int, default=2)
    parser.add_argument("--iterations", type=positive_int, default=128)
    parser.add_argument("--jobs", type=positive_int, default=8)
    parser.add_argument("--seed", type=int, default=3483051400)
    parser.add_argument("--lanes", nargs="+", choices=tuple(LANES))
    parser.add_argument("--open-lists", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
