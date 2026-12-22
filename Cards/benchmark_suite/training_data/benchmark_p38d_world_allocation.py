"""P38d: matched factorial arena for root selector, trajectory budget and worlds."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import benchmark_p38c_root_arena as p38c

p37, arena, p38 = p38c.p37, p38c.arena, p38c.p38
I = p37.I
BUDGETS, WORLDS = (128, 512, 2048), (4, 16, 64)
# Run the constant-ratio diagonal first. Same seed schedule for all nine cells.
CELLS = [(128, 4), (512, 16), (2048, 64)] + [
    (b, w) for b in BUDGETS for w in WORLDS if b // w != 32]
NAMES = {f"b{b}-w{w}": (b, w) for b, w in CELLS}
FIELDS = ("searches", "requested_worlds", "admitted_worlds", "visited_worlds",
    "partial_pool_searches", "unused_pool_searches", "min_load_sum", "max_load_sum",
    "gumbel_searches", "gumbel_menu_arms", "gumbel_decision_arms", "gumbel_decision_worlds",
    "gumbel_decision_slots", "gumbel_full_arms", "gumbel_selected_worlds",
    "gumbel_selected_slots", "gumbel_selected_full")
GUMBEL_FIELDS = FIELDS[8:]


class RootWorldWork(c.Structure):
    _fields_ = [(name, c.c_int64) for name in FIELDS]


class WorldWork(c.Structure):
    _fields_ = [("opening", RootWorldWork * 2), ("postgame", RootWorldWork * 2)]


def bind(path):
    dll = p38c.bind(path)
    fn = dll.cards_play_calibrated_world_match
    fn.argtypes = (c.POINTER(p37.Game), c.POINTER(p37.Agent), I, I, c.POINTER(p37.Report),
        arena.Observer, c.c_void_p, c.POINTER(I), c.POINTER(p38.Calibration), I, I, I,
        c.POINTER(WorldWork), c.POINTER(p38.Failure))
    fn.restype = I
    return dll


def snapshot(work):
    return {phase: [{k: getattr(row, k) for k in FIELDS} for row in getattr(work, phase)]
            for phase in ("opening", "postgame")}


def validate_exposure(row, searches, budget, worlds, gumbel):
    if set(row) != set(FIELDS) or any(type(v) is not int or v < 0 for v in row.values()):
        raise ValueError("Invalid native world exposure fields")
    n, requested, admitted, used = (row[k] for k in FIELDS[:4])
    if n != searches or requested != n * worlds or not n <= used <= admitted <= requested:
        raise ValueError("World exposure does not match searched-root budget")
    if not n and any(row.values()):
        raise ValueError("Nonzero world work without search")
    partial, unused = row["partial_pool_searches"], row["unused_pool_searches"]
    low, high = row["min_load_sum"], row["max_load_sum"]
    if (partial > n or unused > n or bool(partial) != (requested > admitted)
            or bool(unused) != (admitted > used) or not 0 <= low <= high <= n * budget
            or high < n or high * worlds < n * budget):
        raise ValueError("Invalid world load accounting")
    if not gumbel:
        if any(row[k] for k in GUMBEL_FIELDS) or used != admitted or low < n or high - low > n:
            raise ValueError("PUCT must use round-robin world exposure without Gumbel counters")
        return
    g, menu, arms, seen, slots, full, selected, selected_slots, selected_full = (
        row[k] for k in GUMBEL_FIELDS)
    if (g != n or not n <= arms <= menu or not arms <= seen <= slots
            or slots > arms * worlds or full > arms or selected_slots != admitted
            or not n <= selected <= selected_slots or selected_full > n
            or selected > seen or selected_full > full):
        raise ValueError("Invalid Gumbel elimination exposure")


def validate_game(data, spec, identity):
    p38c.validate_game(data, spec, identity)
    if data["opening_worlds"] != identity["opening_worlds"]:
        raise ValueError("Incorrect opening world allocation")
    if set(data["world_work"]) != {"opening", "postgame"}:
        raise ValueError("Missing world work")
    for phase in ("opening", "postgame"):
        rows = data["world_work"][phase]
        if len(rows) != 2:
            raise ValueError("Expected world work for each physical seat")
        opening = phase == "opening"
        for seat, row in enumerate(rows):
            validate_exposure(row, data["work"][seat][phase+"_searches"],
                identity["opening_iterations"] if opening else data["seat_iterations"][seat],
                identity["opening_worlds"] if opening else identity["worlds"],
                not opening and data["seat_modes"][seat] == 14)
            if not opening and data["seat_modes"][seat] == 14:
                if row["gumbel_menu_arms"] != data["work"][seat]["postgame_root_actions"]:
                    raise ValueError("Gumbel menu accounting mismatch")


def run_game(dll, model, spec, identity):
    config = p37.make_game(spec, identity["rosters"])
    modes, budgets = p38c.seat_modes(spec), arena.seat_budgets(spec, identity)
    agents = (p37.Agent * 2)(*[p37.Agent(p38c.BACKEND, p38c.SELECTION, identity["worlds"], b,
        identity["depth"], identity["settlement"], model) for b in budgets])
    settings = (p38.Calibration * 2)(*[p38.Calibration(**identity["gumbel"]) for _ in range(2)])
    report, failure, exposure = p37.Report(), p38.Failure(), WorldWork()
    trace, opening_trace = sha256(), sha256()
    work, opening = p38c.empty_work(), p38c.empty_opening()
    errors = []

    @arena.Observer
    def observer(_, event):
        try:
            p38c.observe_event(event.contents, work, opening, trace, opening_trace,
                budgets, identity["opening_iterations"])
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    start = perf_counter_ns()
    ok = dll.cards_play_calibrated_world_match(c.byref(config), agents, *identity["limits"],
        c.byref(report), observer, None, (I * 2)(*modes), settings,
        identity["opening_iterations"], identity["opening_worlds"], identity["cache_menus"],
        c.byref(exposure), c.byref(failure))
    elapsed = perf_counter_ns() - start
    if errors or not ok or failure.kind or report.status not in range(4):
        raise ValueError(json.dumps(dict(message="Strict world arena rejected", spec=spec, ok=ok,
            native_status=report.status, callback_errors=errors,
            native_failure={n: getattr(failure, n) for n, _ in p38.Failure._fields_})))
    result = p37.snapshot(report)
    data = dict(spec=spec, seat_modes=modes, seat_worlds=[identity["worlds"]]*2,
        seat_iterations=budgets, iterations=budgets[0] if budgets[0]==budgets[1] else None,
        opening_worlds=identity["opening_worlds"], report=result,
        outcome=arena.outcome(result, spec["candidate_seat"]), action_trace=trace.hexdigest(),
        opening_trace=opening_trace.hexdigest(), opening_work=opening, work=work,
        world_work=snapshot(exposure), elapsed_ns=elapsed)
    validate_game(data, spec, identity)
    return data


def worker(task):
    library, model_path, identity, spec, filename = task
    path = Path(filename)
    if path.exists():
        data = p37.read_json(path)
        validate_game(data, spec, identity)
        return data
    dll = bind(library)
    model = dll.cards_pooled_model_load(str(Path(model_path).resolve()).encode("utf-8"))
    try:
        if not model or dll.cards_native_model_schema(model) != 5:
            raise ValueError("Expected frozen schema-5 model with pregame support")
        data = run_game(dll, model, spec, identity)
        p37.write_json(path, data)
        return data
    except Exception as exc:
        p37.write_json(path.with_suffix(".failure.json"), dict(spec=spec, error=str(exc)))
        raise
    finally:
        if model:
            dll.cards_pooled_model_destroy(model)


def run_tasks(args, identity, specs, output):
    tasks = [(str(args.library.resolve()), str(args.model.resolve()), identity, spec,
        str(output/"games"/spec["lane"]/f"{spec['id']:05}.json")) for spec in specs]
    data = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            game = future.result()
            data.append(game)
            print(f"{identity['lane']} {i}/{len(tasks)} {game['spec']['lane']} "
                  f"{game['spec']['colors']} {game['outcome']}", flush=True)
    return sorted(data, key=lambda g: (g["spec"]["lane"], g["spec"]["id"]))


def physical_key(game):
    spec = game["spec"]
    return tuple(spec["colors"]), spec["seed"], spec["starter"]


def check_openings(games, reference):
    # Independently validate the shared opening across roles, controls and cells.
    for game in games:
        key = physical_key(game)
        opening = (game["opening_trace"], game["opening_work"], game["world_work"]["opening"])
        if key in reference and reference[key] != opening:
            raise ValueError("Common opening diverged across roles/configurations/cells")
        reference[key] = opening


def check_mirrors(games):
    result = p38c.mirror_summary(games)
    for _, a, b in arena.group_pairs(games):
        if a["world_work"] != b["world_work"]:
            raise ValueError("Mirror changed physical world exposure")
    result["world_work_equal"] = True
    return result


def exposure_summary(games):
    result = {}
    for role, candidate in (("candidate", True), ("opponent", False)):
        sums = Counter({k: 0 for k in FIELDS})
        trajectories = 0
        for game in games:
            seat = game["spec"]["candidate_seat"] if candidate else 1-game["spec"]["candidate_seat"]
            sums.update(game["world_work"]["postgame"][seat])
            trajectories += game["work"][seat]["postgame_trajectories"]

        def ratio(a, b):
            return a/b if b else None

        n = sums["searches"]
        arms = sums["gumbel_decision_arms"]
        result[role] = dict(sums,
            mean_requested_worlds=ratio(sums["requested_worlds"], n),
            mean_admitted_worlds=ratio(sums["admitted_worlds"], n),
            mean_visited_worlds=ratio(sums["visited_worlds"], n),
            trajectories_per_admitted_slot=ratio(trajectories, sums["admitted_worlds"]),
            trajectories_per_visited_slot=ratio(trajectories, sums["visited_worlds"]),
            visited_pool_fraction=ratio(sums["visited_worlds"], sums["admitted_worlds"]),
            partial_pool_fraction=ratio(sums["partial_pool_searches"], n),
            unused_pool_fraction=ratio(sums["unused_pool_searches"], n),
            mean_min_world_load=ratio(sums["min_load_sum"], n),
            mean_max_world_load=ratio(sums["max_load_sum"], n),
            gumbel_arm_coverage=ratio(arms, sums["gumbel_menu_arms"]),
            gumbel_arm_world_coverage=ratio(sums["gumbel_decision_worlds"], sums["gumbel_decision_slots"]),
            gumbel_full_arm_fraction=ratio(sums["gumbel_full_arms"], arms),
            gumbel_selected_world_coverage=ratio(sums["gumbel_selected_worlds"], sums["gumbel_selected_slots"]),
            gumbel_selected_full_fraction=ratio(sums["gumbel_selected_full"], sums["gumbel_searches"]))
    return result


def run_cell(args, shared, name, reference):
    budget, worlds = NAMES[name]
    output = args.output/name
    identity = dict(shared, lane=name, worlds=worlds, budget=budget, candidate_budget=budget,
        opponent_budget=budget, candidate_worlds=worlds, opponent_worlds=worlds,
        candidate_mode=14, opponent_mode=1, nominal_trajectories_per_world=budget/worlds)
    manifest = output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest) != identity:
            raise ValueError(f"Cell identity changed: {name}; use a fresh output directory")
    else:
        p37.write_json(manifest, identity)
    specs = arena.schedule(identity["pairings"], identity["seed"], identity["pairs_per_matchup"],
        identity["mirror_pairs"])
    control = run_tasks(args, identity, [s for s in specs if s["lane"] != "arena"], output)
    mirrors = {lane: check_mirrors([g for g in control if g["spec"]["lane"] == lane])
        for lane in ("mirror-opponent", "mirror-candidate")}
    check_openings(control, reference)
    p37.write_json(output/"controls.json", mirrors)
    games = run_tasks(args, identity, [s for s in specs if s["lane"] == "arena"], output)
    check_openings(games, reference)
    result = dict(design=identity, controls=mirrors, arena=p38c.summarize(games),
        postgame_world_exposure=exposure_summary(games))
    p37.write_json(output/"summary.json", result)
    return result, games


def pair_bounds(games):
    result = {}
    for key, a, b in arena.group_pairs(games):
        outcomes = (a["outcome"], b["outcome"])
        lo, hi = arena.bound_scores(outcomes)
        result[key] = (lo, hi, all(x in arena.SCORES for x in outcomes))
    return result


def contrast(by_cell, weights):
    """Signed score differences on the SAME physical pairs, including cap bounds."""
    if not weights or not set(weights) <= set(by_cell):
        raise ValueError("Missing contrast cells")
    keys = set(by_cell[next(iter(weights))])
    if not keys or any(set(by_cell[name]) != keys for name in weights):
        raise ValueError("Contrasts require the same nonempty scheduled physical pairs")
    if sum(weights.values()) != 0:
        raise ValueError("Contrast weights must sum to zero")
    rows, completed = [], []
    for key in sorted(keys):
        matchup = "/".join(key[0])
        lo = hi = 0.
        complete = True
        for name, weight in weights.items():
            a, b, done = by_cell[name][key]
            lo += weight * (a if weight > 0 else b)
            hi += weight * (b if weight > 0 else a)
            complete &= done
        rows.append((matchup, key[3], dict(lower=lo, upper=hi)))
        if complete:
            completed.append((matchup, key[3], dict(score=lo)))
    lower = arena.pair_estimate(rows, "lower")
    upper = arena.pair_estimate(rows, "upper")
    return dict(weights=weights, pairs=len(rows), all_pair_delta_bounds=[lower["mean"], upper["mean"]],
        lower_bound_bootstrap=lower, upper_bound_bootstrap=upper,
        completed_pair_delta=arena.pair_estimate(completed, "score"))


def planned_contrasts():
    result = {}
    for b in BUDGETS:
        for a, z in ((4, 16), (16, 64), (4, 64)):
            result[f"fixed-budget-{b}-w{a}-to-w{z}"] = {f"b{b}-w{z}": 1, f"b{b}-w{a}": -1}
    for w in WORLDS:
        for a, z in ((128, 512), (512, 2048), (128, 2048)):
            result[f"fixed-worlds-{w}-b{a}-to-b{z}"] = {f"b{z}-w{w}": 1, f"b{a}-w{w}": -1}
    result["fixed-nominal-ratio-32-low-to-mid"] = {"b512-w16": 1, "b128-w4": -1}
    result["fixed-nominal-ratio-32-mid-to-high"] = {"b2048-w64": 1, "b512-w16": -1}
    result["fixed-nominal-ratio-32-low-to-high"] = {"b2048-w64": 1, "b128-w4": -1}
    result["fixed-nominal-ratio-8"] = {"b512-w64": 1, "b128-w16": -1}
    result["fixed-nominal-ratio-128"] = {"b2048-w16": 1, "b512-w4": -1}
    result["extreme-budget-by-world-interaction"] = {
        "b2048-w64": 1, "b2048-w4": -1, "b128-w64": -1, "b128-w4": 1}
    return result


def summarize_grid(shared, summaries, by_cell, opening_pairs):
    contrasts, pending = {}, []
    for name, weights in planned_contrasts().items():
        if set(weights) <= set(by_cell):
            contrasts[name] = contrast(by_cell, weights)
        else:
            pending.append(name)
    return dict(design=shared, cells=summaries, completed_cells=list(summaries),
        common_opening_physical_deals=opening_pairs, contrasts=contrasts, pending_contrasts=pending,
        complete_grid=set(summaries)==set(NAMES),
        warnings=[
            "Candidate is calibrated Gumbel; opponent is PUCT. Both use the same budgets/worlds within each cell.",
            "Budget is total trajectories per searched root, not per world. Search shares an information-set tree.",
            "Requested, admitted and actually visited worlds are distinct metrics; slots need not be unique hidden states.",
            "Gumbel elimination exposure uses the decision snapshot, not extra visits after selection. PUCT has no comparable per-arm decision snapshot.",
            "All cells share the same fresh physical deals and fixed 128/4 PUCT pregame by default.",
            "Contrasts are changes in relative Gumbel score; they do not measure absolute algorithm strength across cells.",
            "Fixed nominal ratios do not fix admitted or visited ratios, menu widths, or computational cost.",
            "Whole-pair stratified bootstrap intervals are exploratory and not adjusted across contrasts or bounds.",
            "Capped games have unknown scores; bounds include them. Completed-pair contrasts are conditional on all involved games ending.",
            "Per-cell search times compare naturally visited states; they are not a fixed-position kernel benchmark."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", default=p38c.EXPECTED_MODEL)
    parser.add_argument("--rosters", type=Path)
    parser.add_argument("--matchup", choices=["/".join(pair) for pair in p37.PAIRINGS])
    parser.add_argument("--cells", nargs="+", choices=list(NAMES), default=list(NAMES))
    parser.add_argument("--pairs-per-matchup", type=p37.positive, default=3)
    parser.add_argument("--mirror-pairs", type=p37.positive, default=1)
    parser.add_argument("--opening-iterations", type=p37.positive, default=128)
    parser.add_argument("--opening-worlds", type=p37.positive, default=4)
    parser.add_argument("--depth", type=p37.positive, default=12)
    parser.add_argument("--settlement", type=int, default=8)
    parser.add_argument("--turn-limit", type=p37.positive, default=50)
    parser.add_argument("--decision-limit", type=p37.positive, default=8000)
    parser.add_argument("--seed", type=int, default=3530000000)
    parser.add_argument("--jobs", type=p37.positive, default=4)
    args = parser.parse_args()
    pairings = [tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (len(set(args.cells)) == len(args.cells)
            and 1 <= args.opening_worlds <= min(64, args.opening_iterations)
            and args.opening_iterations <= 1000000 and 1 <= args.depth <= 128 and 0 <= args.settlement <= 64
            and 0 <= args.seed < 2**32-1100000 and args.pairs_per_matchup < 10000
            and args.mirror_pairs < 10000*len(pairings)):
        parser.error("Invalid seeds, cells or search budgets")
    if any(abs(s-root) < 100000 for s in (args.seed, args.seed+1000000)
           for root in (3500000000, 3510000000, 3520000000, 3521000000)):
        parser.error("Arena must not overlap earlier P38a/b/c experiments")
    model_sha = p37.digest(args.model)
    if model_sha.lower() != args.expected_model_sha256.lower():
        parser.error(f"Model hash mismatch: {model_sha}; use the P38c teacher")
    dll = bind(args.library)
    shared = dict(version=1, library_sha256=p37.digest(args.library), model_sha256=model_sha,
        script_sha256=p37.digest(__file__), p38c_sha256=p37.digest(p38c.__file__),
        p38b_sha256=p37.digest(p38c.calibration.__file__), p38_sha256=p37.digest(p38.__file__),
        p37_sha256=p37.digest(p37.__file__), arena_sha256=p37.digest(arena.__file__),
        pairings=[list(pair) for pair in pairings], rosters=p37.roster_ids(dll, args.rosters,
            sorted({color for pair in pairings for color in pair})),
        seed=args.seed, mirror_seed=args.seed+1000000, pairs_per_matchup=args.pairs_per_matchup,
        mirror_pairs=args.mirror_pairs, opening_iterations=args.opening_iterations,
        opening_worlds=args.opening_worlds, depth=args.depth, settlement=args.settlement,
        limits=[args.turn_limit, args.decision_limit], gumbel=p38c.calibration.settings(
            top_k=0, noise=0., q=50., world=False), cache_menus=1, open_lists=False,
        grid={name: list(settings) for name, settings in NAMES.items()})
    manifest = args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest) != shared:
            parser.error("Grid identity changed; use a fresh output directory")
    else:
        p37.write_json(manifest, shared)
    summaries, by_cell, reference = {}, {}, {}
    # Revalidate previously completed cells as well as requested ones. This
    # retains earlier contrasts when the user runs the remaining cells later.
    selected = [name for name in NAMES if name in args.cells or (args.output/name/"summary.json").exists()]
    for name in selected:
        summaries[name], games = run_cell(args, shared, name, reference)
        by_cell[name] = pair_bounds(games)
        summary = summarize_grid(shared, summaries, by_cell, len(reference))
        p37.write_json(args.output/"summary.json", summary)
        print(json.dumps({name: summaries[name]}, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
