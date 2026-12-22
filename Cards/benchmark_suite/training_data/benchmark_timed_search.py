"""P46: same cooperative wall-clock budget, paired strict-neural PUCT arena.

The iteration count is a safety ceiling, not a budget target. No policy/value
training or default change. Each completed game is saved before aggregation.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import struct
import subprocess
import sys
import traceback
from time import perf_counter, perf_counter_ns

import benchmark_search_efficiency as p45
import benchmark_p38d_world_allocation as p38d

p37, arena, p44 = p45.p37, p45.arena, p45.p44
I, P = p45.I, p45.P
BASELINE = "full-memo"
DEFAULT_PROFILES = ("root-memo", "depth2-memo", "expansion")
PROFILES = (*DEFAULT_PROFILES, "expansion-root-view", "infoset-expansion",
            "infoset-expansion-root-view", "infoset-expansion-no-memo", "infoset-cache", "infoset-cache-root-view",
            *p45.FRONTIER_PROFILES)
DEPTH_FIELDS = ("trajectories", "transition_sum", "branching_sum", "max_transitions", "max_branching", "cache_limited_searches")


class DepthWork(c.Structure):
    _fields_ = [(name, c.c_int64) for name in DEPTH_FIELDS]


def bind(path):
    dll = p45.bind(path)
    fn = dll.cards_play_timed_neutral_candidate_match
    fn.argtypes = (c.POINTER(p37.Game), c.POINTER(p37.Agent), I, I, c.POINTER(p37.Report),
                   arena.Observer, P, c.c_int64, c.POINTER(p38d.WorldWork),
                   c.POINTER(DepthWork), c.POINTER(p45.reuse.Failure))
    fn.restype = I
    opening = getattr(dll, "cards_play_timed_opening_control_match", None)
    if opening is not None:
        opening.argtypes = (*fn.argtypes, c.POINTER(P), I, c.POINTER(DepthWork))
        opening.restype = I
    return dll


def ratio(a, b):
    return a / b if b else None


def quantile(values, q):
    """Nearest-rank quantile; report the definition even for tiny samples."""
    if not values:
        return None
    return sorted(values)[max(0, ceil(q * len(values)) - 1)]


def clock_summary(rows, budget_ns, ceiling):
    # rows: native pre-move search latency, backed-up trajectories, tree nodes.
    times = [r[0] for r in rows]
    trajectories = [r[1] for r in rows]
    nodes = [r[2] for r in rows]
    n = len(rows)
    if any(t < 0 or not 1 <= b <= ceiling or s < 1 for t, b, s in rows):
        raise ValueError("Invalid native search sample")
    excess = [max(0, t - budget_ns) for t in times] if budget_ns else []
    def ms(x):
        return x / 1e6 if x is not None else None
    return dict(searches=n, mean_ms=ms(ratio(sum(times), n)), p50_ms=ms(quantile(times, .5)),
                p95_ms=ms(quantile(times, .95)), p99_ms=ms(quantile(times, .99)),
                max_ms=ms(max(times, default=None)),
                total_ns=sum(times), trajectories=sum(trajectories),
                mean_trajectories=ratio(sum(trajectories), n),
                p50_trajectories=quantile(trajectories, .5),
                p95_trajectories=quantile(trajectories, .95),
                total_tree_nodes=sum(nodes), mean_tree_nodes=ratio(sum(nodes), n),
                overshoots=sum(e > 0 for e in excess) if budget_ns else None,
                overshoot_fraction=ratio(sum(e > 0 for e in excess), n) if budget_ns else None,
                over_20pct_fraction=ratio(sum(t * 5 > budget_ns * 6 for t in times), n) if budget_ns else None,
                mean_budget_utilization=ratio(sum(times), n * budget_ns) if budget_ns else None,
                overshoot_total_ns=sum(excess) if budget_ns else None,
                max_overshoot_ms=ms(max(excess, default=None)),
                ceiling_hits=sum(b == ceiling for b in trajectories),
                ceiling_fraction=ratio(sum(b == ceiling for b in trajectories), n))


def validate_exposure(row, searches, trajectories, worlds):
    n, requested, admitted, used = (row[k] for k in p38d.FIELDS[:4])
    if (n != searches or requested != n * worlds or not n <= used <= admitted <= requested
            or used != admitted or used > trajectories
            or row["unused_pool_searches"] or not 0 <= row["partial_pool_searches"] <= n
            or bool(row["partial_pool_searches"]) != (admitted != requested)
            or any(row[k] for k in p38d.GUMBEL_FIELDS)
            or not n <= row["min_load_sum"] <= row["max_load_sum"] <= trajectories
            or row["max_load_sum"] - row["min_load_sum"] > n):
        raise RuntimeError(f"Invalid strict PUCT world exposure: {row}")


def validate_depth(row, trajectories, advances, limit):
    t, total, branching, maximum, branch_max, cache_limited = (row[k] for k in DEPTH_FIELDS)
    if (t != trajectories or not t <= branching <= total <= min(advances, t * limit)
            or not 0 <= branch_max <= maximum <= limit
            or (t and (not branch_max or branching > t * branch_max or total > t * maximum))
            or not 0 <= cache_limited <= t
            or (not t and (maximum or branch_max))):
        raise RuntimeError(f"Invalid macro/branching depth counters: {row}")


def opening_hand_size(actions, hand, complete):
    if not complete:
        return None
    m = actions["mulligan"]
    # London setup returns m cards after each redraw, including any
    # forced singleton bottom action; no search-only approximation.
    if not (0 <= m <= hand and actions["keep"] == int(m < hand)
            and actions["put_on_bottom"] == m * (m + 1) // 2):
        raise RuntimeError(f"Inconsistent complete London mulligan trace: {actions}")
    return hand - m


def run_game(dll, candidate, opponent, rosters, spec, args, clock_ms, ceiling=None, opening_models=None):
    cap = args.max_iterations if ceiling is None else ceiling
    fixed_opening = getattr(args, "opening_iterations", 0)
    if bool(fixed_opening) != bool(opening_models):
        raise ValueError("Fixed opening requires two distinct configured model handles")
    models = arena.seat_settings(spec, candidate, opponent)
    agents = (p37.Agent * 2)(*[p37.Agent(55, 3, args.worlds, cap, args.depth, args.settlement, m)
                               for m in models])
    report, failure, exposure = p37.Report(), p45.reuse.Failure(), p38d.WorldWork()
    depth_work = (DepthWork * 2)()
    config = p37.make_game(spec, rosters)
    work = [dict.fromkeys((*arena.WORK, "neural_priors", "neural_values",
                           "opening_searches", "postgame_searches",
                           "opening_trajectories", "postgame_trajectories"), 0) for _ in range(2)]
    samples = [[], []]
    phase_samples = {phase: [[], []] for phase in ("opening", "postgame")}
    phase_work = {phase: [dict.fromkeys((*arena.WORK, "neural_priors", "neural_values"), 0)
                         for _ in range(2)] for phase in phase_samples}
    opening_actions = [dict(keep=0, mulligan=0, put_on_bottom=0, choose_starter=0) for _ in range(2)]
    opening_trace = sha256()
    opening_complete = False
    trace = sha256()
    errors = []

    @arena.Observer
    def observe(_, ptr):
        nonlocal opening_complete
        try:
            e = ptr.contents
            if e.actor not in (0, 1) or e.heuristic_priors or e.heuristic_values:
                raise RuntimeError("Unexpected actor or heuristic fallback")
            phase = "opening" if e.phase == 16 else "postgame"
            action_bytes = struct.pack("<11i", e.turn, e.phase, e.decision, e.actor, e.options,
                                       *(getattr(e.action, n) for n, _ in p37.Action._fields_))
            if phase == "opening":
                if opening_complete:
                    raise RuntimeError("Returned to pregame after play started")
                kind = {8: "choose_starter", 9: "keep", 10: "mulligan", 11: "put_on_bottom"}.get(e.action.kind)
                if kind is None:
                    raise RuntimeError("Unexpected opening action")
                opening_actions[e.actor][kind] += 1
                opening_trace.update(action_bytes)
            else:
                opening_complete = True
            w = work[e.actor]
            pw = phase_work[phase][e.actor]
            if e.trajectories:
                budget_cap = fixed_opening if fixed_opening and phase == "opening" else cap
                fixed = not clock_ms or (fixed_opening and phase == "opening")
                if not 1 <= e.trajectories <= budget_cap or (fixed and e.trajectories != budget_cap):
                    raise RuntimeError("Invalid completed trajectory count")
                w[phase + "_searches"] += 1
                w[phase + "_trajectories"] += e.trajectories
                row = [e.elapsed_ns, e.trajectories, e.nodes]
                samples[e.actor].append(row)
                phase_samples[phase][e.actor].append(row)
            for target in (w, pw):
                target["decisions"] += 1
                target["decision_elapsed_ns"] += e.elapsed_ns
                if e.trajectories:
                    target["searches"] += 1
                    target["search_elapsed_ns"] += e.elapsed_ns
                for k in ("trajectories", "advances", "neural_priors", "neural_values", *arena.HISTORY):
                    target[k] += getattr(e, k)
            trace.update(action_bytes)
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    start = perf_counter_ns()
    call = (c.byref(config), agents, args.turn_limit, args.decision_limit, c.byref(report), observe,
            None, clock_ms * 1_000_000, c.byref(exposure), depth_work, c.byref(failure))
    opening_depth_work = (DepthWork * 2)()
    if fixed_opening:
        fn = getattr(dll, "cards_play_timed_opening_control_match", None)
        if fn is None:
            raise RuntimeError("P48 native library required")
        # Opening models follow the experimental role even in a main-model
        # mirror: separate handles are required for per-role accounting.
        seats = (P * 2)(*opening_models if spec["candidate_seat"] == 0 else opening_models[::-1])
        ok = fn(*call, seats, fixed_opening, opening_depth_work)
    else:
        ok = dll.cards_play_timed_neutral_candidate_match(*call)
    elapsed = perf_counter_ns() - start
    if not ok or failure.kind or errors:
        raise RuntimeError(f"Timed match rejected {spec}: {ok=}, {errors=}, neural={failure.kind}/{failure.status}")
    result = p37.snapshot(report)
    world_work = p38d.snapshot(exposure)
    depth = [{k: getattr(row, k) for k in DEPTH_FIELDS} for row in depth_work]
    opening_depth = [{k: getattr(row, k) for k in DEPTH_FIELDS} for row in opening_depth_work]
    for i, w in enumerate(work):
        frontier_getter = getattr(dll,"cards_native_model_information_frontier_limit",None)
        frontier_limit = frontier_getter(models[i]) if frontier_getter is not None else 0
        if frontier_limit < 0:
            raise RuntimeError("Invalid frontier model")
        postgame_limit = frontier_limit or args.depth + args.settlement
        if any(w[k] != result[k][i] for k in ("decisions", "searches", "trajectories", "advances")):
            delta = {k: (w[k],result[k][i]) for k in ("decisions","searches","trajectories","advances")
                     if w[k] != result[k][i]}
            raise RuntimeError(f"Native observer accounting differs: {spec}, seat={i}, "
                               f"status={result['status']}, turn={result['turn']}, observed/reported={delta}")
        for phase in ("opening", "postgame"):
            pw = phase_work[phase][i]
            validate_exposure(world_work[phase][i], pw["searches"], pw["trajectories"], args.worlds)
            # Do not apply a postgame clock or ceiling to fixed-opening rows.
            fixed = fixed_opening and phase == "opening"
            sample = clock_summary(phase_samples[phase][i], 0 if fixed else clock_ms * 1_000_000,
                                   fixed_opening if fixed else cap)
            if (sample["searches"], sample["trajectories"], sample["total_ns"]) != (
                    pw["searches"], pw["trajectories"], pw["search_elapsed_ns"]):
                raise RuntimeError("Clock samples differ from observer work")
        if fixed_opening:
            for d, phase in ((opening_depth[i], "opening"), (depth[i], "postgame")):
                pw = phase_work[phase][i]
                validate_depth(d, pw["trajectories"], pw["advances"],
                               args.depth + args.settlement if phase=="opening" else postgame_limit)
            if opening_depth[i]["cache_limited_searches"]:
                raise RuntimeError("Full-memo opening unexpectedly cache-limited")
            search_count = phase_work["postgame"][i]["searches"]
        else:
            validate_depth(depth[i], w["trajectories"], w["advances"], postgame_limit)
            search_count = w["searches"]
        if depth[i]["cache_limited_searches"] > search_count or (not clock_ms and depth[i]["cache_limited_searches"]):
            raise RuntimeError("Unexpected cache-limited search count")
        if any(w[k] != sum(phase_work[phase][i][k] for phase in phase_work)
               for k in phase_work["opening"][i]):
            raise RuntimeError("Phase work does not sum to total")
        a = opening_actions[i]
        a["starting_hand_size"] = opening_hand_size(a, config.hand, opening_complete)
    if fixed_opening and not opening_complete:
        raise RuntimeError("Fixed opening did not complete before game cap")
    return dict(spec=spec, report=result, work=work, elapsed_ns=elapsed,
                outcome=arena.outcome(result, spec["candidate_seat"]), action_trace=trace.hexdigest(),
                seat_worlds=[args.worlds] * 2, seat_iterations=[cap] * 2, iterations=cap,
                clock_ms=clock_ms, search_samples=samples, world_work=world_work, depth_work=depth,
                opening_depth_work=opening_depth if fixed_opening else None,
                phase_samples=phase_samples, phase_work=phase_work,
                opening=dict(fixed_iterations=fixed_opening, completed=opening_complete,
                             action_trace=opening_trace.hexdigest(), seats=opening_actions))


def summarize(games, args, clock_ms):
    summary = arena.arena_summary(games)
    summary["clock_ms"] = clock_ms
    summary["clock"] = {}
    summary["world_exposure"] = {}
    summary["depth"] = {}
    fixed = getattr(args, "opening_iterations", 0)
    summary["clock_scope"] = "postgame" if fixed else "all_searches"
    summary["opening_audit"] = {}
    summary["phase_work"] = {"opening": {}, "postgame": {}}
    summary["opening_clock"] = {}
    for role, offset in (("candidate", 0), ("opponent", 1)):
        seats = [(g, g["spec"]["candidate_seat"] ^ offset) for g in games]
        rows = [r for g, i in seats for r in (g["phase_samples"]["postgame"][i] if fixed else g["search_samples"][i])]
        summary["clock"][role] = clock_summary(rows, clock_ms * 1_000_000, args.max_iterations)
        opening_rows = [r for g, i in seats for r in g["phase_samples"]["opening"][i]]
        summary["opening_clock"][role] = clock_summary(opening_rows, 0 if fixed else clock_ms * 1_000_000,
                                                       fixed or args.max_iterations)
        for phase in ("opening", "postgame"):
            counts = Counter()
            for g, i in seats: counts.update(g["phase_work"][phase][i])
            summary["phase_work"][phase][role] = dict(counts)
        audits = [g["opening"]["seats"][i] for g, i in seats]
        completed = [a for a in audits if a["starting_hand_size"] is not None]
        summary["opening_audit"][role] = dict(games=len(audits), completed=len(completed),
            mulligans=sum(a["mulligan"] for a in audits), keep=sum(a["keep"] for a in audits),
            bottom_actions=sum(a["put_on_bottom"] for a in audits),
            mulligan_histogram=dict(sorted(Counter(a["mulligan"] for a in completed).items())),
            starting_hand_histogram=dict(sorted(Counter(a["starting_hand_size"] for a in completed).items())),
            mean_starting_hand_size=ratio(sum(a["starting_hand_size"] for a in completed),len(completed)))
        world = Counter()
        for g, i in seats:
            for phase in (("postgame",) if fixed else ("opening", "postgame")):
                world.update(g["world_work"][phase][i])
        summary["world_exposure"][role] = dict(world,
            mean_admitted_worlds=ratio(world["admitted_worlds"], world["searches"]),
            mean_visited_worlds=ratio(world["visited_worlds"], world["searches"]),
            trajectories_per_visited_world=ratio(summary["clock"][role]["trajectories"], world["visited_worlds"]))
        d = {k: (max if k.startswith("max_") else sum)(g["depth_work"][i][k] for g, i in seats)
             for k in DEPTH_FIELDS}
        summary["depth"][role] = dict(d, mean_transitions=ratio(d["transition_sum"], d["trajectories"]),
                                      mean_branching_depth=ratio(d["branching_sum"], d["trajectories"]))
    a, b = (summary["clock"][r] for r in ("candidate", "opponent"))
    cost_ratio = ratio(a["mean_ms"], b["mean_ms"]) if a["mean_ms"] is not None and b["mean_ms"] else None
    # Thresholds are descriptive pre-registered timing flags, not proof of
    # identical compute. A capped search can be much faster than its allowance.
    comparable = cost_ratio is not None and .8 <= cost_ratio <= 1.2
    saturated = any((s["ceiling_fraction"] or 0) > .01 for s in (a, b))
    overrun = any((s["over_20pct_fraction"] or 0) > .05 for s in (a, b))
    cache_limited = any((ratio(summary["depth"][role]["cache_limited_searches"],
                               summary["clock"][role]["searches"]) or 0) > .01
                        for role in ("candidate", "opponent"))
    summary["timing_quality"] = dict(mean_search_time_ratio=cost_ratio,
        within_20pct_mean_time=comparable, ceiling_saturation=saturated,
        frequent_large_overruns=overrun, cache_saturation=cache_limited,
        eligible_for_time_comparison=comparable and not saturated and not overrun and not cache_limited)
    # P37's status is useful evidence of strength, but should not automatically
    # promote a method when clock quality is poor or after multiple comparisons.
    summary["fixed_design_selection"] = summary.pop("selection")
    summary["selection"] = "exploratory_confirm_on_fresh_seeds"
    return summary


def collect(dll, candidate, opponent, rosters, specs, args, clock, output, progress, ceiling=None, jobs=None, opening_models=None):
    data = []
    with ThreadPoolExecutor(max_workers=args.jobs if jobs is None else jobs) as pool:
        futures = [pool.submit(run_game, dll, candidate, opponent, rosters, s, args, clock, ceiling, opening_models) for s in specs]
        for f in as_completed(futures):
            game = f.result()
            p37.write_json(output / f"{game['spec']['id']:05}.json", game)
            data.append(game)
            progress(game, len(data), len(specs))
    return sorted(data, key=lambda g: g["spec"]["id"])


def inference_summary(dll, model, name, work):
    native = p45.search_totals(dll, model)
    p45.validate_totals(native, work["searches"], work["trajectories"])
    if any(native[k] != work[k] for k in ("neural_priors", "neural_values")):
        raise RuntimeError("Native search work differs from observer")
    result = dict(p45.summarize_work(native, work["searches"], work["trajectories"],
        p44.stats(dll, model), p45.expansion_stats(dll, model), name,
        p45.information_stats(dll, model), p45.information_cache_stats(dll, model)), native_search_work=native)
    frontier = p45.information_frontier_stats(dll,model)
    if name in p45.FRONTIER_PROFILES:
        if frontier is None or frontier["searches"]!=work["searches"] or frontier["trajectories"]!=work["trajectories"]:
            raise RuntimeError("Frontier accounting disagrees with search work")
        if (frontier["expansions"]!=result["expansion"]["stops"]
                or frontier["terminals"]!=result["expansion"]["terminal"]
                or sum(frontier[k] for k in ("emergency_cutoffs","deadline_cutoffs","other_cutoffs"))
                    !=result["expansion"]["cutoff_values"]
                or sum(frontier[k] for k in ("expansions","terminals","emergency_cutoffs","deadline_cutoffs","other_cutoffs"))
                    !=frontier["trajectories"]):
            raise RuntimeError("Invalid frontier stop accounting")
    elif frontier and any(frontier.values()):
        raise RuntimeError("Frontier leaked into legacy search")
    result["frontier"] = frontier if name in p45.FRONTIER_PROFILES else None
    info = result["information_expansion"]
    if info is not None:
        seconds = work["search_elapsed_ns"]/1e9
        result["information_throughput"] = dict(search_seconds=seconds,
            new_nodes_per_second=ratio(info["new_nodes"],seconds),
            tree_nodes_per_second=ratio(info["tree_nodes"],seconds),
            trajectories_per_second=ratio(result["trajectories"],seconds),
            physical_forwards_per_second=ratio(result["physical_search_forwards"],seconds),
            new_nodes_per_trajectory=ratio(info["new_nodes"],result["trajectories"]),
            node_visits_per_second=ratio(frontier["node_visits"],seconds) if name in p45.FRONTIER_PROFILES else None)
    return result


def check_openings(games, reference):
    for g in games:
        spec = g["spec"]
        key = (tuple(spec["colors"]), spec["seed"], spec["starter"])
        if not g["opening"]["completed"]:
            raise RuntimeError("Opening was not completed")
        trace = g["opening"]["action_trace"]
        if reference.setdefault(key, trace) != trace:
            raise RuntimeError(f"Fixed opening changed for identical physical deal: {key}")
    return len(reference)


def run(args):
    dll = candidate = opponent = None
    opening_models = []
    opening_reference = {}
    fixed = args.opening_iterations
    state = dict(version=1, status="running", phase="loading", lanes={}, fixed_controls={}, timed_controls={},
        fixed_opening_iterations=fixed, opening_profile=BASELINE if fixed else "same-as-postgame",
        opening_unique_deals=0, opening_trace_checks=0,
        library_sha256=p37.digest(args.library), model_sha256=p37.digest(args.model),
        script_sha256=p37.digest(__file__), seed=args.seed, clock_ms=args.clock_ms,
        profiles=args.profiles, baseline=BASELINE, matchups=args.matchups, pairs=args.pairs_per_matchup,
        worlds=args.worlds, iteration_ceiling=args.max_iterations, depth=args.depth, settlement=args.settlement,
        limits=[args.turn_limit, args.decision_limit], jobs=args.jobs, precision=args.precision, reuse=args.reuse,
        warnings=[
            "Clock starts before native live menu enumeration; includes belief sampling, inference, final selection, plan preparation. Excludes later action commit and observer/Python.",
            "Cooperative wall clock, not CPU-time or hard cancellation. Complete one round of admitted worlds, then check between trajectories. Final selection may overrun.",
            "A fast search can hit the safety ceiling before its clock; report saturation rather than calling that equal time.",
            "Timed expansion stops after a completed backup if its 8 MiB menu cache fills; report these roots separately. If a legal backup/first round cannot complete, reject the game.",
            "Both players receive the same requested clock, world count, depth, settlement and iteration ceiling. Actual states, search counts and admitted worlds differ.",
            "Fixed mirror controls require exact trace/report equality at fixed iterations; timed mirrors deliberately do not require equality because clocks change iteration counts.",
            "Full-memo is the settled frontier (stop after an expanded edge when settled, or depth/settlement cutoff); expansion stops before a newly scored retained internal menu.",
            "Infoset-expansion stops before selecting any action at the first new decision information set; a new physical menu at a known node may still require policy inference.",
            "Physical menu expansions are not globally unique information-set nodes. Depth is macro transitions including forced actions; branching depth is backed-up tree edges.",
            "There are no heuristic fallbacks, training noise or model updates. Strict schema 5 with opening features required.",
            "Jobs>1 affects wall-clock scheduling; use jobs=1 for final confirmation. Timing flags are descriptive, not tests of equal compute.",
            "All lanes exploratory. Pair-swapped outcomes; caps are unknown, not losses or draws. Confirm a selected lane on fresh seeds."
        ])
    if fixed:
        state["warnings"].append("P48: fixed-iteration full-memo opening with distinct frozen model handles; identical opening action trace required for each physical deal across seats, clocks and lanes. Clock/depth/inference summaries are postgame-only; work remains whole-game. Opening has separate accounting and no time cap.")
    def save(phase, **updates):
        state.update(phase=phase, **updates)
        p37.write_json(args.output / "summary.json", state)

    def progress(label):
        def callback(g, n, total):
            print(label, f"{n}/{total}", g["outcome"], flush=True)
            save(label, progress=dict(done=n, total=total))
        return callback
    try:
        save("loading")
        dll = bind(args.library)
        candidate, opponent = p44.load(dll, args), None
        opponent = p44.load(dll, args)
        if fixed:
            if not hasattr(dll, "cards_play_timed_opening_control_match"):
                raise RuntimeError("P48 native library required")
            for _ in range(2):
                opening_models.append(p44.load(dll, args))
        def prepare_opening():
            for model in opening_models:
                p45.configure(dll, model, BASELINE)
        def verify_opening(games):
            if fixed:
                state["opening_unique_deals"] = check_openings(games, opening_reference)
                state["opening_trace_checks"] += len(games)
        pairs = [tuple(x.split("/")) for x in args.matchups]
        rosters = p37.roster_ids(dll, args.rosters, sorted({x for p in pairs for x in p}))
        state["rosters"] = rosters
        schedule = arena.schedule(pairs, args.seed, args.pairs_per_matchup, 1)
        mirrors = [s for s in schedule if s["lane"] == "mirror-opponent"]
        trials = [s for s in schedule if s["lane"] == "arena"]
        for name in (BASELINE, *args.profiles):
            p45.configure(dll, opponent, name)
            prepare_opening()
            label = "fixed-control-" + name
            save(label, progress=None)
            data = collect(dll, opponent, opponent, rosters, mirrors, args, 0,
                           args.output / label, progress(label), ceiling=args.control_iterations, jobs=1, opening_models=opening_models)
            verify_opening(data)
            state["fixed_controls"][name] = arena.mirror_summary(data)
            save(label)
        for clock in args.clock_ms:
            p45.configure(dll, opponent, BASELINE)
            prepare_opening()
            label = f"{clock}ms-clock-control"
            save(label, progress=None)
            data = collect(dll, opponent, opponent, rosters, mirrors, args, clock,
                           args.output / label, progress(label), opening_models=opening_models)
            verify_opening(data)
            state["timed_controls"][str(clock)] = summarize(data, args, clock)
            save(label)
            for name in args.profiles:
                label = f"{clock}ms-{name}"
                p45.configure(dll, candidate, name)
                p45.configure(dll, opponent, BASELINE)
                prepare_opening()
                save(label, progress=None)
                start = perf_counter()
                games = collect(dll, candidate, opponent, rosters, trials, args, clock,
                                args.output / label, progress(label), opening_models=opening_models)
                verify_opening(games)
                summary = summarize(games, args, clock)
                summary["wall_seconds"] = perf_counter() - start
                summary["candidate_profile"], summary["opponent_profile"] = name, BASELINE
                work = summary["phase_work"]["postgame"] if fixed else summary["work"]
                summary["inference"] = {
                    "candidate": inference_summary(dll, candidate, name, work["candidate"]),
                    "opponent": inference_summary(dll, opponent, BASELINE, work["opponent"])}
                if fixed:
                    summary["opening_inference"] = {
                        role: inference_summary(dll, model, BASELINE, summary["phase_work"]["opening"][role])
                        for role, model in zip(("candidate", "opponent"), opening_models)}
                    if summary["opening_audit"]["candidate"] != summary["opening_audit"]["opponent"]:
                        raise RuntimeError("Paired fixed opening audit differs between roles")
                if p45.PROFILES[name][3] >= 3:
                    info = summary["inference"]["candidate"]["information_expansion"]
                    if info["tree_nodes"] != summary["clock"]["candidate"]["total_tree_nodes"]:
                        raise RuntimeError("Information node counter differs from observed tree sizes")
                    if any(row[2] > row[1] + 1 for game in games
                           for row in (game["phase_samples"]["postgame"] if fixed else game["search_samples"])[game["spec"]["candidate_seat"]]):
                        raise RuntimeError("A search expanded more than one information node per trajectory")
                state["lanes"][label] = summary
                save(label)
                print(json.dumps(dict(lane=label, outcomes=summary["outcomes"],
                       score=summary["completed_pair_score"], clock=summary["clock"],
                       clock_scope=summary["clock_scope"], opening_audit=summary["opening_audit"],
                       timing_quality=summary["timing_quality"]), indent=2), flush=True)
        save("complete", status="complete", progress=None)
    except Exception as exc:
        save(state["phase"], status="failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if candidate: dll.cards_pooled_model_destroy(candidate)
        if opponent: dll.cards_pooled_model_destroy(opponent)
        for model in opening_models: dll.cards_pooled_model_destroy(model)


def supervise(args):
    path = args.output / "summary.json"
    if path.exists():
        raise ValueError("Choose a fresh output directory (prior games are preserved)")
    p37.write_json(path, dict(status="running", phase="starting"))
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"])
    try:
        code = proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        if proc.poll() is None: proc.kill()
        proc.wait()
        state = p37.read_json(path)
        state["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(path, state)
        raise SystemExit(124 if isinstance(exc, subprocess.TimeoutExpired) else 130)
    if code:
        state = p37.read_json(path)
        if state["status"] == "running":
            state.update(status="failed", worker_exit_code=code)
            p37.write_json(path, state)
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rosters", type=Path)
    parser.add_argument("--opening-iterations", type=int, default=0,
                        help="P48 fixed Full PUCT opening budget; 0 preserves P46/P47 behavior")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(DEFAULT_PROFILES))
    parser.add_argument("--clock-ms", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--matchups", nargs="+", choices=["/".join(x) for x in p37.PAIRINGS],
                        default=["/".join(x) for x in p37.PAIRINGS])
    parser.add_argument("--precision", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--reuse", type=int, choices=(0, 1, 2), default=1)
    for name, default in (("worlds", 4), ("max-iterations", 32768), ("depth", 12), ("settlement", 8),
                          ("turn-limit", 50), ("decision-limit", 8000), ("pairs-per-matchup", 1),
                          ("control-iterations", 32), ("jobs", 1), ("seed", 4290000000),
                          ("timeout-seconds", 7200)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (1 <= args.worlds <= min(64, args.control_iterations, args.max_iterations)
            and args.control_iterations <= args.max_iterations <= 65536
            and (not args.opening_iterations or args.worlds <= args.opening_iterations <= 4096)
            and 1 <= args.depth <= 64 and 0 <= args.settlement <= 64
            and 1 <= args.turn_limit <= 100 and 1 <= args.decision_limit <= 8000
            and 1 <= args.pairs_per_matchup <= 20 and 1 <= args.jobs <= 32
            and 0 <= args.seed < 2**32 - 1200000 and args.timeout_seconds >= 5
            and all(1 <= b <= 1000 for b in args.clock_ms)
            and all(len(set(xs)) == len(xs) for xs in (args.matchups, args.profiles, args.clock_ms))):
        parser.error("Invalid clock arena settings")
    (run if args.worker else supervise)(args)


if __name__ == "__main__":
    main()
