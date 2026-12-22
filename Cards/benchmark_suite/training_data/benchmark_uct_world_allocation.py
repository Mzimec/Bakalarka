"""P37b: sweep world counts at fixed UCT budget on identical information sets.

Two seed streams per allocation, two separate high-budget reference streams.
Pairing is by root and game, never by assuming nested sampled world pools.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import struct
from time import perf_counter_ns

import benchmark_bootstrap_teacher as p37

I, U = p37.I, p37.U
REFERENCE = ("reference-a", "reference-b")
FIELDS = ("agreement", "union_tv", "aligned_tv", "same_menu", "menu_jaccard",
          "same_worlds", "pairwise_rank_agreement", "rank_comparisons", "selected_supported",
          "q_gap", "q_gap_supported")
DELTA = ("agreement", "union_tv", "pairwise_rank_agreement", "q_gap", "selected_supported")
HISTORY = ("history_attempts", "history_advances", "history_worlds", "history_candidates", "history_draws")


class WorldLane(c.Structure):
    _fields_ = [("iterations", I), ("stream", U), ("worlds", I)]


def bind(path):
    dll = p37.bind(path)
    fn = dll.cards_play_uct_teacher_world_probe
    fn.argtypes = (c.POINTER(p37.Game), c.POINTER(p37.Agent), I, I, c.POINTER(p37.Report),
                   p37.DecisionObserver, c.c_void_p, c.POINTER(WorldLane), c.c_size_t,
                   c.POINTER(I), c.c_size_t, p37.ProbeObserver)
    fn.restype = I
    return dll


def label_lanes(counts, budget, reference_worlds, reference_iterations):
    return [dict(name=f"w{worlds}-{side}", iterations=budget, worlds=worlds, stream=i)
            for worlds in counts for i, side in enumerate(("a", "b"))] + [
        dict(name=name, iterations=reference_iterations, worlds=reference_worlds, stream=i + 2)
        for i, name in enumerate(REFERENCE)]


def run_probe(dll, spec, identity, root_indices):
    """Same driver trace encoding as P37; only the opt-in label ABI changes."""
    iterations = [identity["driver_iterations"]] * 2
    if not root_indices:
        return p37.run_match(dll, spec, identity, iterations)
    game = p37.make_game(spec, identity["rosters"])
    agents = (p37.Agent * 2)(*[p37.Agent(p37.UCT_UNIFORM_MANA, 0, identity["worlds"], n,
                             identity["depth"], identity["settlement"]) for n in iterations])
    report, trace, labels, errors = p37.Report(), sha256(), [], []
    count = 0

    @p37.DecisionObserver
    def decision(_, event):
        nonlocal count
        try:
            e = event.contents
            trace.update(struct.pack("<11i", e.turn, e.phase, e.decision, e.actor, e.options,
                *(getattr(e.action, n) for n, _ in p37.Action._fields_)))
            count += 1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @p37.ProbeObserver
    def observe(_, sample):
        try:
            s = sample.contents
            lane = identity["lanes"][s.lane]
            payload = p37.probe_payload(s, identity["lanes"])
            if not 1 <= payload["worlds"] <= lane["worlds"]:
                raise ValueError("Invalid admitted-world count")
            payload.update(requested_worlds=lane["worlds"],
                           **{name: getattr(s.result, name) for name in HISTORY})
            if not 0 <= payload["history_worlds"] <= payload["worlds"]:
                raise ValueError("Invalid history-world accounting")
            labels.append(payload)
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    lanes = (WorldLane * len(identity["lanes"]))(*[
        WorldLane(x["iterations"], x["stream"], x["worlds"]) for x in identity["lanes"]])
    indices = (I * len(root_indices))(*root_indices)
    start = perf_counter_ns()
    ok = dll.cards_play_uct_teacher_world_probe(c.byref(game), agents, *identity["limits"],
        c.byref(report), decision, None, lanes, len(lanes), indices, len(indices), observe)
    elapsed = perf_counter_ns() - start
    if errors or not ok:
        raise ValueError(f"Native world probe failed: {errors}")
    result = p37.snapshot(report)
    if count != sum(result["decisions"]):
        raise ValueError("Committed action trace count differs from match report")
    return dict(report=result, action_trace=trace.hexdigest(), elapsed_ns=elapsed, labels=labels)


def group_roots(labels, identity):
    roots = defaultdict(dict)
    expected = {x["name"]: x for x in identity["lanes"]}
    for label in labels:
        name = label["lane"]
        lanes = roots[label["root_id"]]
        if name in lanes or name not in expected:
            raise ValueError("Duplicate or unknown probe lane")
        lane = expected[name]
        if (label["requested_worlds"] != lane["worlds"]
                or label["trajectories"] != lane["iterations"]
                or not 1 <= label["worlds"] <= lane["worlds"]):
            raise ValueError("Probe configuration mismatch")
        lanes[name] = label
    for lanes in roots.values():
        if set(lanes) != set(expected):
            raise ValueError("Incomplete world-allocation root")
        contexts = {(x["turn"], x["phase"], x["decision"], x["actor"]) for x in lanes.values()}
        if len(contexts) != 1:
            raise ValueError("Lanes differ in live root context")
        streams = defaultdict(set)
        for name, label in lanes.items():
            streams[expected[name]["stream"]].add(label["seed"])
        if any(len(s) != 1 for s in streams.values()) or len(set.union(*streams.values())) != len(streams):
            raise ValueError("Matched or independent seed stream mismatch")
    return roots


def average_metrics(rows):
    # Equally weight the available directional comparisons of ONE root.
    result = {}
    for field in FIELDS:
        if field == "q_gap_supported":
            result[field] = mean(r["q_gap"] is not None for r in rows)
            continue
        present = [r[field] for r in rows if r[field] is not None]
        result[field] = mean(present) if present else None
    return result


def repeatability(a, b, min_visits):
    rows = [p37.metrics(a,b,a,min_visits), p37.metrics(b,a,b,min_visits)]
    for row in rows:
        row["q_gap"] = None  # there is no independently evaluated comparator here
    result = average_metrics(rows)
    result["q_gap_supported"] = None
    return result


def directional_reference(candidate, reference, min_visits):
    # Candidate a/b use streams 0/1; ref a/b use streams 2/3.
    # Ref A chooses the comparator, ref B evaluates both choices (and vice versa).
    # All four comparisons belong to the same live root, not four observations.
    return [p37.metrics(c,reference[i],reference[1-i],min_visits)
            for c in candidate for i in (0,1)]


def against_reference(candidate, reference, min_visits):
    return average_metrics(directional_reference(candidate,reference,min_visits))


def work_summary(labels):
    out = Counter()
    actual, hist = [], []
    for label in labels:
        out.update(probes=1, trajectories=label["trajectories"], advances=label["advances"],
                   elapsed_ns=label["elapsed_ns"], requested_world_slots=label["requested_worlds"],
                   admitted_world_slots=label["worlds"], **label["rollouts"],
                   **{n:label[n] for n in HISTORY})
        actual.append(label["worlds"])
        hist.append(label["history_worlds"])
        out["full_pool_probes"] += label["worlds"] == label["requested_worlds"]
        out["partial_pool_probes"] += label["worlds"] < label["requested_worlds"]
        out["history_attempted_probes"] += label["history_attempts"] > 0
        out["history_admitted_probes"] += label["history_worlds"] > 0
        out["history_attempted_direct_fallback_probes"] += (
            label["history_attempts"] > 0 and label["history_worlds"] == 0)
    out = dict(out)
    if out["probes"]:
        out.update(mean_admitted_worlds=mean(actual), min_admitted_worlds=min(actual),
                   max_admitted_worlds=max(actual), admitted_histogram=dict(sorted(Counter(actual).items())),
                   mean_history_worlds=mean(hist), mean_elapsed_ms=out["elapsed_ns"]/out["probes"]/1e6,
                   full_pool_fraction=out["full_pool_probes"]/out["probes"],
                   rollout_cap_fraction=out["capped"]/out["runs"] if out["runs"] else None)
    return dict(out)


def delta_metrics(row, base):
    return {field: row[field]-base[field] if row[field] is not None and base[field] is not None else None
            for field in DELTA}


def paired_directional_delta(rows, base):
    # Subtract on the SAME seed/reference direction before averaging. In
    # particular, unsupported candidate and baseline Qs are not imputed.
    if len(rows) != len(base):
        raise ValueError("Unpaired directional comparisons")
    changes = [delta_metrics(a,b) for a,b in zip(rows,base)]
    out = {}
    for field in DELTA:
        present = [row[field] for row in changes if row[field] is not None]
        out[field] = mean(present) if present else None
    out["q_gap_pair_support"] = mean(row["q_gap"] is not None for row in changes)
    out["rank_pair_support"] = mean(row["pairwise_rank_agreement"] is not None for row in changes)
    return out


def summarize(games, identity):
    all_lanes = defaultdict(list)
    comparisons, deltas, stages = defaultdict(list), defaultdict(list), defaultdict(list)
    contexts, root_counts = Counter(), Counter()
    baseline = identity["world_counts"][0]
    for game in games:
        matchup = "/".join(game["spec"]["colors"])
        game_id = game["spec"]["id"]
        roots = group_roots(game["labels"], identity)
        for label in game["labels"]:
            all_lanes[label["lane"]].append(label)
        prior_ref = {r["root_id"]:r["metrics"] for r in game.get("p37_reference_repeatability", [])}
        for root_id, root in roots.items():
            reference = [root[k] for k in REFERENCE]
            if any(len(p37.policy(r)[0]) < 2 for r in reference):
                root_counts["degenerate"] += 1
                continue
            root_counts["informative"] += 1
            turn = reference[0]["turn"]
            stage = "early" if turn <= 8 else "mid" if turn <= 16 else "late"
            contexts[(stage,reference[0]["phase"],reference[0]["decision"])] += 1
            per_root = {}
            rows = {"reference-repeatability": repeatability(*reference, identity["min_q_visits"])}
            if root_id in prior_ref:
                rows["p37-reference-repeatability"] = prior_ref[root_id]
                d = delta_metrics(rows["reference-repeatability"],prior_ref[root_id])
                d.update(elapsed_ratio=None,q_gap_pair_support=None,rank_pair_support=None)  # old run
                deltas["reference-minus-p37-reference"].append((matchup,game_id,d))
            times = {}
            for worlds in identity["world_counts"]:
                a,b = (root[f"w{worlds}-{s}"] for s in ("a","b"))
                name = f"w{worlds}"
                rows[name+"/repeatability"] = repeatability(a,b,identity["min_q_visits"])
                per_root[worlds] = directional_reference((a,b),reference,identity["min_q_visits"])
                rows[name+"/independent-reference"] = average_metrics(per_root[worlds])
                times[worlds] = mean((a["elapsed_ns"],b["elapsed_ns"]))
            for name, row in rows.items():
                entry = (matchup,game_id,row)
                comparisons[name].append(entry)
                stages[(stage,name)].append(entry)
            for worlds, row in per_root.items():
                if worlds == baseline:
                    continue
                d = paired_directional_delta(row,per_root[baseline])
                d["elapsed_ratio"] = times[worlds]/times[baseline] if times[baseline] else None
                deltas[f"w{worlds}-minus-w{baseline}"].append((matchup,game_id,d))
    def summarize_rows(rows, fields):
        return {f:p37.clustered(rows,f) for f in fields}
    work = {name:work_summary(labels) for name,labels in all_lanes.items()}
    for worlds in identity["world_counts"]:
        work[f"w{worlds}"] = work_summary(all_lanes[f"w{worlds}-a"]+all_lanes[f"w{worlds}-b"])
    work["reference"] = work_summary(all_lanes[REFERENCE[0]]+all_lanes[REFERENCE[1]])
    return dict(games=len(games), statuses=dict(Counter(g["report"]["status"] for g in games)),
        control_games=sum(bool(g["control"]) for g in games),
        p37_matched_games=sum(bool(g.get("p37_control")) for g in games),
        roots=dict(root_counts),
        design=dict(driver_worlds=identity["worlds"],budget=identity["budget"],world_counts=identity["world_counts"],
                    reference_worlds=identity["reference_worlds"],reference_iterations=identity["reference_iterations"],
                    candidate_streams=[0,1],reference_streams=[2,3],baseline_worlds=baseline),
        informative_contexts=[dict(stage=s,phase=p,decision=d,roots=n)
                              for (s,p,d),n in sorted(contexts.items())],
        comparisons={name:summarize_rows(rows,FIELDS) for name,rows in comparisons.items()},
        paired_deltas={name:summarize_rows(rows,(*DELTA,"elapsed_ratio","q_gap_pair_support","rank_pair_support")) for name,rows in deltas.items()},
        comparisons_by_stage={f"{stage}/{name}":summarize_rows(rows,DELTA)
                              for (stage,name),rows in sorted(stages.items())},
        work=work,
        driver_control_ns=sum(g["control_elapsed_ns"] for g in games),
        probe_match_elapsed_ns=sum(g["elapsed_ns"] for g in games),
        warnings=["Both high-budget references are estimates, not perfect-play oracles.",
                  "Per-root directional metrics are averaged before game-cluster bootstrap.",
                  "Q gap is signed; missing Q estimates and unrankable pairs are not imputed.",
                  "World counts are admitted pool slots, not a count of unique hidden states.",
                  "Equal seeds across allocations do not assert nested world pools.",
                  "All trajectories are fixed, but sampling and elapsed/advance costs can vary.",
                  "A 1000-step nonterminal rollout cap returns neutral 0."])


def check_p37(old, current, identity):
    if any(old[k] != current[k] for k in ("spec","report","action_trace","root_indices")):
        raise ValueError("P37 driver replay differs")
    baseline = identity["world_counts"][0]
    new = {x["root_id"]:x for x in current["labels"] if x["lane"] == f"w{baseline}-a"}
    original = {x["root_id"]:x for x in old["labels"] if x["lane"] == f"uct-{identity['budget']}"}
    if set(new) != set(original):
        raise ValueError("P37 baseline roots differ")
    fields = ("turn","phase","decision","actor","seed","worlds","world_fingerprint",
              "trajectories","advances","rollouts","rows")
    for root in original:
        if any(new[root][k] != original[root][k] for k in fields):
            raise ValueError(f"P37 baseline statistics differ at root {root}")
    return True


def previous_reference_rows(old, identity):
    roots = defaultdict(dict)
    for label in old["labels"]:
        if label["lane"] in ("reference-matched","reference-independent"):
            roots[label["root_id"]][label["lane"]] = label
    out = []
    for rid, pair in sorted(roots.items()):
        a,b = pair["reference-matched"],pair["reference-independent"]
        if a["seed"] == b["seed"] or any(x["trajectories"] != identity["reference_iterations"] for x in (a,b)):
            raise ValueError("P37 reference budget or streams differ")
        if min(len(p37.policy(x)[0]) for x in (a,b)) >= 2:
            out.append(dict(root_id=rid,metrics=repeatability(a,b,identity["min_q_visits"])))
    return out


def worker(task):
    library, identity, spec, output, old_dir = task
    path = Path(output)
    if path.exists():
        data = p37.read_json(path)
        if data.get("spec") != spec or data.get("control") != {"report":True,"action_trace":True}:
            raise ValueError(f"Invalid cached game: {path}")
        group_roots(data["labels"],identity)
        if len(data["labels"]) != len(data["root_indices"])*len(identity["lanes"]):
            raise ValueError(f"Incomplete cached game: {path}")
        if old_dir:
            old = p37.read_json(Path(old_dir)/"games"/path.name)
            check_p37(old,data,identity)
            if data.get("p37_reference_repeatability") != previous_reference_rows(old,identity):
                raise ValueError("Cached P37 reference audit differs")
        return data
    dll = bind(library)
    control = p37.run_match(dll,spec,identity,[identity["driver_iterations"]]*2)
    indices = p37.sample_indices(sum(control["report"]["searches"]),identity["roots_per_game"],
                                identity["stride"],spec["seed"])
    data = run_probe(dll,spec,identity,indices)
    equality = {k: data[k] == control[k] for k in ("report","action_trace")}
    if not all(equality.values()):
        raise ValueError(f"World probe changed driver: {equality}")
    if len(data["labels"]) != len(indices)*len(identity["lanes"]):
        raise ValueError("Incomplete scheduled world probe")
    group_roots(data["labels"],identity)
    data.update(spec=spec,control=equality,root_indices=indices,control_elapsed_ns=control["elapsed_ns"])
    if old_dir:
        old = p37.read_json(Path(old_dir)/"games"/path.name)
        data["p37_control"] = check_p37(old,data,identity)
        data["p37_reference_repeatability"] = previous_reference_rows(old,identity)
    p37.write_json(path,data)
    return data


def verify_p37_manifest(directory, identity):
    path = directory/"manifest.json"
    old = p37.read_json(path)
    keys = ("backend","model","open_lists","pairings","rosters","seed","games_per_matchup",
            "driver_iterations","worlds","depth","settlement","limits","stride","roots_per_game")
    if any(old.get(k) != identity[k] for k in keys):
        raise ValueError("P37 control manifest has a different driver schedule")
    if identity["world_counts"][0] != old["worlds"] or not any(
            x["name"] == f"uct-{identity['budget']}" and x["stream"] == 0 for x in old["lanes"]):
        raise ValueError("P37 control needs the same baseline world count and trajectory budget")
    refs = {x["name"]:x for x in old["lanes"]}
    if any(refs[name]["iterations"] != identity["reference_iterations"]
           for name in ("reference-matched","reference-independent")):
        raise ValueError("P37 reference trajectory budget must match to compare reference repeatability")
    return p37.digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rosters", type=Path)
    p.add_argument("--matchup", choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--games-per-matchup", type=p37.positive, default=2)
    p.add_argument("--driver-iterations", type=p37.positive, default=32)
    p.add_argument("--driver-worlds", type=p37.positive, default=4)
    p.add_argument("--budget", type=p37.positive, default=512)
    p.add_argument("--world-counts", type=p37.positive, nargs="+", default=[4,8,16,32,64])
    p.add_argument("--reference-worlds", type=p37.positive, default=64)
    p.add_argument("--reference-iterations", type=p37.positive, default=8192)
    p.add_argument("--depth", type=p37.positive, default=12)
    p.add_argument("--settlement", type=int, default=8)
    p.add_argument("--turn-limit", type=p37.positive, default=50)
    p.add_argument("--decision-limit", type=p37.positive, default=8000)
    p.add_argument("--roots-per-game", type=p37.positive, default=3)
    p.add_argument("--stride", type=p37.positive, default=8)
    p.add_argument("--min-q-visits", type=p37.positive, default=8)
    p.add_argument("--seed", type=int, default=3200000000)
    p.add_argument("--jobs", type=p37.positive, default=4)
    p.add_argument("--p37-control", type=Path, help="Optional original P37 output directory for exact baseline audit")
    args = p.parse_args()
    args.pairings = [tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    counts = args.world_counts
    if not (0 <= args.seed < 2**32-100000 and args.games_per_matchup < 10000
            and 1 <= args.driver_worlds <= min(64,args.driver_iterations)
            and args.driver_iterations <= 1000000 and 1 <= args.depth <= 128 and 0 <= args.settlement <= 64
            and counts == sorted(set(counts)) and 2 <= len(counts) <= 15
            and max(counts) <= min(64,args.budget,args.reference_worlds)
            and args.reference_worlds <= 64 and args.budget < args.reference_iterations <= 1000000
            and args.reference_iterations >= args.reference_worlds):
        p.error("Invalid world/trajectory budgets (native limit 64 worlds), seed or search configuration")
    dll = bind(args.library)
    identity = dict(version=1, library_sha256=p37.digest(args.library), script_sha256=p37.digest(__file__),
        p37_script_sha256=p37.digest(p37.__file__), backend="uct-uniform-mana",model=None, open_lists=False,
        pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,driver_iterations=args.driver_iterations,
        worlds=args.driver_worlds,world_counts=counts,budget=args.budget,reference_worlds=args.reference_worlds,
        reference_iterations=args.reference_iterations,
        lanes=label_lanes(counts,args.budget,args.reference_worlds,args.reference_iterations),
        depth=args.depth,settlement=args.settlement,limits=[args.turn_limit,args.decision_limit],
        stride=args.stride,roots_per_game=args.roots_per_game,min_q_visits=args.min_q_visits)
    if args.p37_control:
        identity["p37_control_manifest_sha256"] = verify_p37_manifest(args.p37_control,identity)
    manifest = args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest) != identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    old = str(args.p37_control.resolve()) if args.p37_control else None
    work = [(*task,old) for task in p37.tasks(args,identity)]
    games = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,game in enumerate(pool.map(worker,work),1):
            games.append(game)
            print(f"{i}/{len(work)} {game['spec']['colors']} {game['report']['status']} "
                  f"labels={len(game['labels'])}",flush=True)
    summary = summarize(games,identity)
    p37.write_json(args.output/"summary.json",summary)
    print(json.dumps(summary,indent=2,allow_nan=False))
    if not summary["roots"].get("informative"):
        raise ValueError("No informative matched roots; increase sampling")


if __name__ == "__main__":
    main()
