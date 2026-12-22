"""P37: independent, offline calibration of the non-neural UCT teacher.

Only the cheap driver commits actions. Probe searches borrow its real live
information set and never contribute to its reports. No fitting is performed.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
import os
from pathlib import Path
import random
from statistics import mean
import struct
import sys
from time import perf_counter_ns

COLORS = ("white", "blue", "black", "red", "green")
PAIRINGS = tuple(combinations(COLORS, 2))
STATUSES = ("win", "draw", "turn_limit", "decision_limit")
UCT_UNIFORM_MANA = 52
I, U, L, D = c.c_int32, c.c_uint32, c.c_int64, c.c_double
ROOT = Path(__file__).resolve().parents[3]


# Deliberately standalone: the calibration does not import the training
# machinery or a neural model. The default decks use the usual reference roster.
class Game(c.Structure):
    _fields_ = [("seed", U)] + [(n, I) for n in
        ("starter", "life", "hand", "minimum_deck_size", "maximum_copies")] + [
        ("deck_size", I * 2), ("definitions", I * 256), ("menu_flags", I),
        ("copy_entries", I), ("event_programs", I)]


class Agent(c.Structure):
    _fields_ = [(n, I) for n in ("backend", "selection", "worlds", "iterations",
                                 "depth", "settlement")] + [("model", c.c_void_p)]


class Report(c.Structure):
    _fields_ = [(n, I) for n in ("status", "turn", "lost_players")] + [
        ("decisions", I * 2), ("searches", I * 2), ("trajectories", L * 2), ("advances", L * 2)]


class Action(c.Structure):
    _fields_ = [(n, I) for n in ("kind", "card", "target", "ability", "second_target", "cost_card")]


class EventPrefix(c.Structure):
    _fields_ = [(n, I) for n in ("turn", "phase", "decision", "actor", "options")] + [
        ("action", Action)]


class Search(c.Structure):
    _fields_ = [("choice", Action)] + [(n, I) for n in ("trajectories", "nodes", "advances", "max_undo")]


class Result(c.Structure):
    _fields_ = [("search", Search)] + [(n, I) for n in ("worlds", "root_actions", "covered_actions")] + [
        ("mean_value", D)] + [(n, I) for n in ("neural_priors", "heuristic_priors", "neural_values",
        "heuristic_values", "history_attempts", "history_advances", "history_worlds",
        "history_candidates", "history_draws")]


class Rollouts(c.Structure):
    _fields_ = [(n, L) for n in ("runs", "steps", "terminal", "capped", "deck_outs")]


class Row(c.Structure):
    _fields_ = [("key", I * 8), ("policy_key", I * 8)] + [(n, I) for n in
        ("visits", "selected", "decision_visits", "decision_worlds")] + [
        ("plan_fingerprint", c.c_uint64), ("world_fingerprint", c.c_uint64)] + [(n, D) for n in
        ("prior", "mean_value", "log_prior", "gumbel_noise", "decision_q", "decision_scale", "decision_score")]


class Lane(c.Structure):
    _fields_ = [("iterations", I), ("stream", U)]


class Probe(c.Structure):
    _fields_ = [(n, I) for n in ("root_id", "turn", "phase", "decision", "actor", "lane",
        "iterations")] + [("seed", U), ("result", Result), ("rollouts", Rollouts),
        ("elapsed_ns", L), ("rows", c.POINTER(Row)), ("row_count", c.c_size_t)]


DecisionObserver = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(EventPrefix))
ProbeObserver = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(Probe))


def bind(path):
    dll = c.CDLL(str(Path(path).resolve()))
    common = (c.POINTER(Game), c.POINTER(Agent), I, I, c.POINTER(Report),
              DecisionObserver, c.c_void_p)
    for name, args in (
        ("cards_definition_id", (c.c_char_p, c.c_size_t)),
        ("cards_play_match", common + (I,)),
        ("cards_play_uct_teacher_probe", common + (c.POINTER(Lane), c.c_size_t,
                                                  c.POINTER(I), c.c_size_t, ProbeObserver))):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, I
    return dll


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def roster_ids(dll, path, colors):
    if path:
        raw = read_json(path)
    else:
        sys.path.insert(0, os.environ.get("CARDS_PYTHON_REFERENCE",
            str(ROOT / "Cards/artifacts/worktrees/cpp-mcts/Cards")))
        from game.cards.decks import load_arena_starter
        raw = {color: list(load_arena_starter(color).cards) for color in colors}
    result = {}
    for color in colors:
        cards = []
        for name, count in raw[color]:
            key = name.encode("utf-8")
            definition = dll.cards_definition_id(key, len(key))
            if not definition or not isinstance(count, int) or count < 1:
                raise ValueError(f"Invalid native roster entry: {color} {name} {count}")
            cards.extend([definition] * count)
        if not 60 <= len(cards) <= 128:
            raise ValueError(f"Invalid starter deck size: {color} {len(cards)}")
        result[color] = cards
    return result


def make_game(spec, rosters):
    game = Game(spec["seed"], spec["starter"], 20, 7, 60, 4)
    first, second = (rosters[color] for color in spec["colors"])
    game.deck_size[:] = len(first), len(second)
    game.definitions[:len(first) + len(second)] = first + second
    return game


def snapshot(report):
    if not 0 <= report.status < len(STATUSES):
        raise ValueError(f"Native match failed: status={report.status}")
    return dict(status=STATUSES[report.status], turn=report.turn, lost_players=report.lost_players,
        **{n: list(getattr(report, n)) for n in ("decisions", "searches", "trajectories", "advances")})


def label_lanes(budgets, reference):
    return [dict(name=f"uct-{b}", iterations=b, stream=0) for b in budgets] + [
        dict(name="reference-matched", iterations=reference, stream=0),
        dict(name="reference-independent", iterations=reference, stream=1)]


def probe_payload(sample, lanes):
    s, r = sample, sample.result
    lane = lanes[s.lane]
    if s.iterations != lane["iterations"] or r.search.trajectories != s.iterations:
        raise ValueError("Unexpected trajectory budget")
    if any((r.neural_priors, r.heuristic_priors, r.neural_values, r.heuristic_values)):
        raise ValueError("Non-uniform/learned evaluation in UCT probe")
    if s.rollouts.runs != s.rollouts.terminal + s.rollouts.capped:
        raise ValueError("Broken rollout accounting")
    rows = []
    worlds = set()
    for row in s.rows[:s.row_count]:
        if row.visits < 0 or row.selected not in (0, 1) or not isfinite(row.mean_value):
            raise ValueError("Invalid root statistics")
        if row.visits and not -1.0000001 <= row.mean_value <= 1.0000001:
            raise ValueError("UCT Q outside terminal-reward range")
        worlds.add(row.world_fingerprint)
        rows.append(dict(key=list(row.key), policy_key=list(row.policy_key), visits=row.visits,
                         q=row.mean_value, selected=bool(row.selected), plan=row.plan_fingerprint))
    if len(worlds) != 1 or sum(x["selected"] for x in rows) != 1 or not sum(x["visits"] for x in rows):
        raise ValueError("Missing canonical root statistics")
    if len({tuple(x["key"]) for x in rows}) != len(rows):
        raise ValueError("Duplicate compound root key")
    return dict(root_id=s.root_id, turn=s.turn, phase=s.phase, decision=s.decision, actor=s.actor,
        lane=lane["name"], seed=s.seed, worlds=r.worlds, world_fingerprint=worlds.pop(),
        trajectories=r.search.trajectories, advances=r.search.advances, elapsed_ns=s.elapsed_ns,
        rollouts={n: getattr(s.rollouts,n) for n,_ in Rollouts._fields_}, rows=rows)


def run_match(dll, spec, identity, iterations, root_indices=()):
    game = make_game(spec, identity["rosters"])
    agents = (Agent * 2)(*[Agent(UCT_UNIFORM_MANA, 0, identity["worlds"], n,
                               identity["depth"], identity["settlement"]) for n in iterations])
    report, trace, labels, errors = Report(), sha256(), [], []
    count = 0

    @DecisionObserver
    def decision(_, event):
        nonlocal count
        try:
            e = event.contents
            trace.update(struct.pack("<11i", e.turn, e.phase, e.decision, e.actor, e.options,
                *(getattr(e.action, n) for n, _ in Action._fields_)))
            count += 1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @ProbeObserver
    def observe(_, sample):
        try:
            labels.append(probe_payload(sample.contents, identity["lanes"]))
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    start = perf_counter_ns()
    common = (c.byref(game), agents, *identity["limits"], c.byref(report), decision, None)
    if root_indices:
        lanes = (Lane * len(identity["lanes"]))(*[Lane(x["iterations"], x["stream"]) for x in identity["lanes"]])
        indices = (I * len(root_indices))(*root_indices)
        ok = dll.cards_play_uct_teacher_probe(*common, lanes, len(lanes), indices, len(indices), observe)
    else:
        ok = dll.cards_play_match(*common, 0)
    elapsed = perf_counter_ns() - start
    if errors or not ok:
        raise ValueError(f"Native call failed: {errors}")
    result = snapshot(report)
    if count != sum(result["decisions"]):
        raise ValueError("Committed action trace count differs from match report")
    return dict(report=result, action_trace=trace.hexdigest(), elapsed_ns=elapsed, labels=labels)


def policy(label):
    """Marginalize payment alternatives, retaining the actual selected group."""
    groups = {}
    selected = None
    for row in label["rows"]:
        key = tuple(row["policy_key"])
        v, total = groups.get(key, (0, 0.0))
        groups[key] = v + row["visits"], total + row["visits"] * row["q"]
        if row["selected"]:
            selected = key
    total = sum(v for v, _ in groups.values())
    if not total or selected not in groups or not groups[selected][0]:
        raise ValueError("Invalid selected policy group")
    return groups, selected, total


def metrics(a, b, anchor, min_visits):
    """Compare a to b. Signed gap evaluates a and anchor using b's Q only."""
    am, ak, av = policy(a)
    bm, bk, bv = policy(b)
    _, anchor_key, _ = policy(anchor)
    common = am.keys() & bm.keys()
    union = am.keys() | bm.keys()
    tv = .5 * sum(abs(am.get(k, (0, 0))[0] / av - bm.get(k, (0, 0))[0] / bv) for k in union)
    def q_at(k):
        n, total = bm.get(k, (0, 0))
        return total / n if n >= min_visits else None
    aq, rq = q_at(ak), q_at(anchor_key)
    supported = [k for k in sorted(common) if min(am[k][0], bm[k][0]) >= min_visits]
    directions = []
    for i, j in combinations(supported, 2):
        da = am[i][1] / am[i][0] - am[j][1] / am[j][0]
        db = bm[i][1] / bm[i][0] - bm[j][1] / bm[j][0]
        if da and db:
            directions.append(float(da * db > 0))
    return dict(agreement=float(ak == bk), same_menu=float(am.keys() == bm.keys()),
        same_worlds=float(a["world_fingerprint"] == b["world_fingerprint"]),
        menu_jaccard=len(common) / len(union), union_tv=tv,
        aligned_tv=tv if am.keys() == bm.keys() else None,
        selected_supported=float(aq is not None), q_gap=(rq-aq) if rq is not None and aq is not None else None,
        pairwise_rank_agreement=mean(directions) if directions else None,
        rank_comparisons=len(directions), ref_groups=len(bm), candidate_groups=len(am))


def clustered(rows, field, seed=673):
    # Equal weight per driver game, with a stratified bootstrap of whole games.
    games = defaultdict(list)
    for matchup, game, values in rows:
        value = values[field]
        if value is not None:
            games[matchup, game].append(value)
    by_matchup = defaultdict(list)
    for (matchup, _), vals in games.items():
        by_matchup[matchup].append(mean(vals))
    vals = [v for group in by_matchup.values() for v in group]
    if not vals:
        return dict(mean=None, roots=0, games=0, bootstrap_95=None)
    rng = random.Random(seed)
    interval = None
    if len(vals) >= 2 and any(len(g) >= 2 for g in by_matchup.values()):
        boot = sorted(mean(x for group in by_matchup.values()
            for x in rng.choices(group, k=len(group))) for _ in range(2000))
        interval = [boot[50], boot[1949]]
    return dict(mean=mean(vals), roots=sum(map(len,games.values())), games=len(vals), bootstrap_95=interval)


def summarize(games, identity):
    matched, independent = "reference-matched", "reference-independent"
    comparisons, costs, roots = defaultdict(list), defaultdict(Counter), Counter()
    stages, contexts = defaultdict(list), Counter()
    for game in games:
        matchup = "/".join(game["spec"]["colors"])
        labels = defaultdict(dict)
        for label in game["labels"]:
            group = labels[label["root_id"]]
            if label["lane"] in group:
                raise ValueError("Duplicated probe lane")
            group[label["lane"]] = label
            work = costs[label["lane"]]
            work.update(roots=1, trajectories=label["trajectories"], advances=label["advances"],
                        elapsed_ns=label["elapsed_ns"], **label["rollouts"])
        for group in labels.values():
            if set(group) != {x["name"] for x in identity["lanes"]}:
                raise ValueError("Incomplete matched probe")
            anchor, ref = group[matched], group[independent]
            if anchor["seed"] == ref["seed"]:
                raise ValueError("Reference streams are not independent")
            if len(policy(anchor)[0]) < 2 or len(policy(ref)[0]) < 2:
                roots["degenerate"] += 1
                continue
            roots["informative"] += 1
            stage = "early" if anchor["turn"] <= 8 else "mid" if anchor["turn"] <= 16 else "late"
            contexts[(stage,anchor["phase"],anchor["decision"])] += 1
            # Ref-to-ref estimates the repeatability ceiling, not ground truth.
            pairs = [("reference-repeatability", anchor, ref)]
            for lane in identity["lanes"][:-2]:
                a = group[lane["name"]]
                if a["seed"] != anchor["seed"]:
                    raise ValueError("Matched lanes have different seeds")
                pairs.extend([(lane["name"] + "/matched", a, anchor), (lane["name"] + "/independent", a, ref)])
            for name, a, b in pairs:
                row = metrics(a, b, anchor, identity["min_q_visits"])
                # Only the independent reference gives out-of-stream Q estimates.
                if name.endswith("/matched") or name == "reference-repeatability":
                    row["q_gap"] = None
                entry = (matchup, game["spec"]["id"], row)
                comparisons[name].append(entry)
                stages[(stage,name)].append(entry)
    summaries = {name: {field: clustered(rows, field) for field in rows[0][2]}
                 for name, rows in comparisons.items()}
    for work in costs.values():
        work["rollout_cap_fraction"] = work["capped"] / work["runs"] if work["runs"] else None
    return dict(games=len(games), statuses=dict(Counter(g["report"]["status"] for g in games)),
        control_games=sum(bool(g.get("control")) for g in games), roots=dict(roots),
        comparisons=summaries, lane_work=costs,
        driver_control_ns=sum(g["control_elapsed_ns"] for g in games),
        probe_match_elapsed_ns=sum(g["elapsed_ns"] for g in games),
        informative_contexts=[dict(stage=s,phase=p,decision=d,roots=n) for (s,p,d),n in sorted(contexts.items())],
        comparisons_by_stage={f"{stage}/{name}": {field: clustered(rows,field) for field in
            ("agreement","union_tv","selected_supported","q_gap","pairwise_rank_agreement")}
            for (stage,name),rows in sorted(stages.items())},
        warnings=["Reference is a higher-budget UCT estimate, not an optimal-policy oracle.",
                  "Q gap is signed; it compares candidate and matched-reference choices using independent-reference Q only.",
                  "Missing/low-visit Qs and unequal menus are not imputed. Interval resamples driver games within matchup.",
                  "Terminal-only rollout: a 1000-step nonterminal cap returns neutral 0, not material value."])


def sample_indices(total, count, stride, seed):
    """Thin roots with a randomized offset, then sample the whole game in strata."""
    if not total:
        return []
    rng = random.Random(seed ^ 0x7d36fbd1)
    eligible = list(range(rng.randrange(min(stride, total)), total, stride))
    if len(eligible) <= count:
        return eligible
    return [rng.choice(eligible[i*len(eligible)//count:(i+1)*len(eligible)//count])
            for i in range(count)]


def worker(task):
    library, identity, spec, output = task
    path = Path(output)
    if path.exists():
        data = read_json(path)
        if data.get("spec") != spec or data.get("control") != {"report": True, "action_trace": True}:
            raise ValueError(f"Invalid cached game: {path}")
        return data
    dll = bind(library)
    driver = [identity["driver_iterations"]] * 2
    # The first driver pass tells us how many roots exist; the second pass
    # labels a stratified selection across the entire game, not only openings.
    control = run_match(dll, spec, identity, driver)
    indices = sample_indices(sum(control["report"]["searches"]), identity["roots_per_game"],
                             identity["stride"], spec["seed"])
    data = run_match(dll, spec, identity, driver, indices)
    equality = {k: data[k] == control[k] for k in ("report", "action_trace")}
    if not all(equality.values()):
        raise ValueError(f"Probing changed driver behavior: {equality}")
    if len(data["labels"]) != len(indices) * len(identity["lanes"]):
        raise ValueError("Incomplete scheduled probe")
    data.update(spec=spec, control=equality, root_indices=indices, control_elapsed_ns=control["elapsed_ns"])
    write_json(path, data)
    return data


def tasks(args, identity):
    specs = []
    for i, pair in enumerate(args.pairings):
        for j in range(args.games_per_matchup):
            specs.append(dict(id=len(specs), colors=list(pair), seed=args.seed + 10000*i+j, starter=j%2))
    return [(str(args.library.resolve()), identity, spec, str(args.output/"games"/f"{spec['id']:05}.json"))
            for spec in specs]


def arena_worker(task):
    library, identity, spec, budget, reference, output = task
    path = Path(output)
    if path.exists():
        data = read_json(path)
        if data.get("spec") != spec or data.get("budget") != budget or data.get("reference") != reference:
            raise ValueError(f"Invalid cached arena game: {path}")
        return data
    dll = bind(library)
    seat = spec["candidate_seat"]
    iterations = [reference, reference]
    iterations[seat] = budget
    game = run_match(dll, spec, identity, iterations)
    r = game["report"]
    if r["status"] == "win":
        if r["lost_players"] not in (1, 2):
            raise ValueError("Invalid winning match report")
        outcome = "opponent" if r["lost_players"] & (1 << seat) else "candidate"
    else:
        outcome = r["status"]
    data = dict(spec=spec, budget=budget, reference=reference, outcome=outcome, **game)
    write_json(path, data)
    return data


def arena_summary(games):
    score = {"candidate": 1.0, "opponent": 0.0, "draw": .5}
    pair_games = defaultdict(dict)
    counts = Counter(g["outcome"] for g in games)
    for g in games:
        spec = g["spec"]
        key = ("/".join(spec["colors"]), spec["seed"], spec["starter"])
        if spec["candidate_seat"] in pair_games[key]:
            raise ValueError("Duplicated arena game")
        pair_games[key][spec["candidate_seat"]] = g
    pairs = []
    outcomes = Counter()
    for (matchup, seed, starter), pair in pair_games.items():
        if set(pair) != {0, 1}:
            raise ValueError("Incomplete arena schedule")
        a, b = pair[0]["outcome"], pair[1]["outcome"]
        outcomes["/".join(sorted((a,b)))] += 1
        if a in score and b in score:
            pairs.append((matchup, seed, dict(score=(score[a]+score[b])/2)))
        # Identical budget is a deterministic role-swap control; capped
        # games stay capped, but physical action traces must still match.
        if pair[0]["budget"] == pair[0]["reference"]:
            if any(pair[0][field] != pair[1][field] for field in ("report","action_trace")):
                raise ValueError("Arena mirror changed physical trajectories")
    known = sum(counts[k] * v for k,v in score.items())
    unknown = len(games)-sum(counts[k] for k in score)
    return dict(games=len(games), outcomes=counts, paired_outcomes=outcomes, completed_pairs=len(pairs),
        scheduled_pairs=len(pair_games), paired_score=clustered(pairs,"score") if pairs else None,
        all_game_score_bounds=[known/len(games),(known+unknown)/len(games)])


def arena(args, identity):
    reference = args.arena_reference or max(args.budgets)
    seed = args.arena_seed if args.arena_seed is not None else args.seed + 1000000
    if not (args.worlds <= reference <= 1000000 and 0 <= seed < 2**32-100000
            and args.arena_pairs < 10000 and abs(seed-args.seed) >= 100000):
        raise ValueError("Arena requires independent seeds and valid budgets")
    directory = args.output/"arena"
    manifest = dict(identity=identity, arena_reference=reference, arena_seed=seed, arena_pairs=args.arena_pairs)
    path = directory/"manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Arena identity changed; use a different output directory")
    if not path.exists():
        write_json(path,manifest)
    specs = []
    for i, pair in enumerate(args.pairings):
        for j in range(args.arena_pairs):
            for seat in (0,1):
                specs.append(dict(id=len(specs),colors=list(pair),seed=seed+10000*i+j,
                                  starter=j%2,candidate_seat=seat))
    results = {}
    for budget in sorted(set(args.budgets+[reference])):
        work = [(str(args.library.resolve()), identity, spec, budget, reference,
                 str(directory/str(budget)/f"{spec['id']:05}.json")) for spec in specs]
        games = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i, game in enumerate(pool.map(arena_worker,work),1):
                games.append(game)
                print(f"arena {budget}/{reference} {i}/{len(work)} {game['outcome']}",flush=True)
        results[str(budget)] = arena_summary(games)
    write_json(directory/"summary.json",dict(reference=reference, lanes=results))
    print(json.dumps(results,indent=2,allow_nan=False))


def positive(x):
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rosters", type=Path, help="Optional JSON color -> [[card name, count], ...]")
    p.add_argument("--matchup", choices=["/".join(pair) for pair in PAIRINGS])
    p.add_argument("--games-per-matchup", type=positive, default=2)
    p.add_argument("--driver-iterations", type=positive, default=32)
    p.add_argument("--budgets", type=positive, nargs="+", default=[128,512,2048])
    p.add_argument("--reference-iterations", type=positive, default=8192)
    p.add_argument("--worlds", type=positive, default=4)
    p.add_argument("--depth", type=positive, default=12)
    p.add_argument("--settlement", type=int, default=8)
    p.add_argument("--turn-limit", type=positive, default=50)
    p.add_argument("--decision-limit", type=positive, default=8000)
    p.add_argument("--roots-per-game", type=positive, default=3)
    p.add_argument("--stride", type=positive, default=8)
    p.add_argument("--min-q-visits", type=positive, default=8)
    p.add_argument("--seed", type=int, default=3200000000)
    p.add_argument("--jobs", type=positive, default=4)
    p.add_argument("--phase", choices=("probe","arena","all"), default="probe")
    p.add_argument("--arena-pairs", type=positive, default=1)
    p.add_argument("--arena-reference", type=positive)
    p.add_argument("--arena-seed", type=int)
    args = p.parse_args()
    args.pairings = [tuple(args.matchup.split("/"))] if args.matchup else PAIRINGS
    if not (0 <= args.seed < 2**32-100000 and args.games_per_matchup < 10000
            and 1 <= args.worlds <= 64 and 1 <= args.depth <= 128 and 0 <= args.settlement <= 64
            and args.worlds <= args.driver_iterations <= 1000000
            and args.budgets == sorted(set(args.budgets)) and len(args.budgets) <= 30
            and args.worlds <= min(args.budgets) <= max(args.budgets) < args.reference_iterations <= 1000000):
        p.error("Invalid seed, trajectory budgets, or search configuration")
    dll = bind(args.library)
    identity = dict(version=1, library_sha256=digest(args.library), script_sha256=digest(__file__),
        backend="uct-uniform-mana", model=None, open_lists=False, pairings=[list(pair) for pair in args.pairings],
        rosters=roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed, games_per_matchup=args.games_per_matchup, driver_iterations=args.driver_iterations,
        lanes=label_lanes(args.budgets,args.reference_iterations), worlds=args.worlds, depth=args.depth,
        settlement=args.settlement, limits=[args.turn_limit,args.decision_limit], stride=args.stride,
        roots_per_game=args.roots_per_game,min_q_visits=args.min_q_visits)
    manifest = args.output/"manifest.json"
    if manifest.exists():
        if read_json(manifest) != identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        write_json(manifest,identity)
    if args.phase in ("probe","all"):
        work = tasks(args,identity)
        games = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i, game in enumerate(pool.map(worker,work),1):
                games.append(game)
                print(f"{i}/{len(work)} {game['spec']['colors']} {game['report']['status']} "
                      f"labels={len(game['labels'])}",flush=True)
        summary = summarize(games,identity)
        write_json(args.output/"summary.json",summary)
        print(json.dumps(summary,indent=2,allow_nan=False))
        if not summary["roots"].get("informative"):
            raise ValueError("No informative matched roots; increase sampling")
    if args.phase in ("arena","all"):
        arena(args,identity)


if __name__ == "__main__":
    main()
