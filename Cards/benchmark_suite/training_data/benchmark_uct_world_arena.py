"""P37c/d: seat-swapped arena of two UCT world/trajectory allocations.

Uses the existing native match ABI. No networks, teacher probes or native
changes needed. Identical-world mirror controls run before the actual arena.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import perf_counter_ns

import benchmark_bootstrap_teacher as p37

I, L = p37.I, p37.L
SCORES = {"candidate": 1., "opponent": 0., "draw": .5}
CAPPED = {"turn_limit", "decision_limit"}
WORK = ("decisions","searches","trajectories","advances","search_elapsed_ns",
        "decision_elapsed_ns","history_attempts","history_advances","history_worlds",
        "history_candidates","history_draws")
HISTORY = WORK[-5:]


class Event(c.Structure):
    # Complete NativeDecisionEvent layout, including the borrowed rows pointer.
    # This arena never requests root rows or dereferences that pointer.
    _fields_ = p37.EventPrefix._fields_ + [("elapsed_ns", L)] + [
        (n,I) for n in ("trajectories","advances","nodes","covered_actions","root_actions")] + [
        ("root_statistics",c.c_void_p),("root_statistics_count",c.c_size_t)] + [
        (n,I) for n in ("neural_priors","heuristic_priors","neural_values","heuristic_values",*HISTORY)]


Observer = c.CFUNCTYPE(c.c_int,c.c_void_p,c.POINTER(Event))


def bind(path):
    dll = c.CDLL(str(Path(path).resolve()))
    dll.cards_definition_id.argtypes = (c.c_char_p,c.c_size_t)
    dll.cards_definition_id.restype = I
    dll.cards_play_match.argtypes = (c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,
                                   c.POINTER(p37.Report),Observer,c.c_void_p,I)
    dll.cards_play_match.restype = I
    return dll


def seat_settings(spec, candidate, opponent):
    lane = spec["lane"]
    if lane == "mirror-candidate":
        return [candidate,candidate]
    if lane == "mirror-opponent":
        return [opponent,opponent]
    if lane != "arena":
        raise ValueError(f"Unknown lane {lane}")
    return [candidate,opponent] if spec["candidate_seat"] == 0 else [opponent,candidate]


def seat_worlds(spec, identity):
    return seat_settings(spec,identity["candidate_worlds"],identity["opponent_worlds"])


def seat_budgets(spec, identity):
    return seat_settings(spec,identity.get("candidate_budget",identity["budget"]),
                         identity.get("opponent_budget",identity["budget"]))


def outcome(report, seat):
    status = report["status"]
    if status == "win":
        if report["lost_players"] not in (1,2):
            raise ValueError("Invalid winning native match")
        return "opponent" if report["lost_players"] & (1 << seat) else "candidate"
    if status not in CAPPED | {"draw"}:
        raise ValueError(f"Unexpected match status {status}")
    return status


def validate_game(data, spec, identity):
    if data["spec"] != spec or data["seat_worlds"] != seat_worlds(spec,identity):
        raise ValueError("Cached arena game has incorrect spec/configuration")
    budgets = seat_budgets(spec,identity)
    actual = data.get("seat_iterations",[data["iterations"]]*2)
    if actual != budgets or data["iterations"] != (budgets[0] if budgets[0]==budgets[1] else None):
        raise ValueError("Unexpected trajectory budget")
    report = data["report"]
    if data["outcome"] != outcome(report,spec["candidate_seat"]):
        raise ValueError("Outcome differs from native report")
    if len(data["work"]) != 2 or not data["action_trace"]:
        raise ValueError("Missing native work or action trace")
    for seat, work in enumerate(data["work"]):
        if any(work[k] != report[k][seat] for k in ("decisions","searches","trajectories","advances")):
            raise ValueError("Decision observer accounting differs from native report")
        if work["trajectories"] != work["searches"]*budgets[seat]:
            raise ValueError("Agent did not spend the fixed budget per searched root")
        if any(work[k] < 0 for k in WORK) or work["search_elapsed_ns"] > work["decision_elapsed_ns"]:
            raise ValueError("Invalid work/timing counters")


def run_game(dll, spec, identity):
    config = p37.make_game(spec,identity["rosters"])
    worlds = seat_worlds(spec,identity)
    budgets = seat_budgets(spec,identity)
    agents = (p37.Agent*2)(*[p37.Agent(p37.UCT_UNIFORM_MANA,0,w,b,
                                     identity["depth"],identity["settlement"]) for w,b in zip(worlds,budgets)])
    report, trace, errors = p37.Report(),sha256(),[]
    work = [{k:0 for k in WORK} for _ in range(2)]

    @Observer
    def observe(_, event):
        try:
            e=event.contents
            if e.actor not in (0,1):
                raise ValueError("Unknown actor")
            trace.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                     *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
            if any((e.neural_priors,e.heuristic_priors,e.neural_values,e.heuristic_values)):
                raise ValueError("Non-uniform/learned evaluation in UCT arena")
            w=work[e.actor]
            w["decisions"]+=1
            w["decision_elapsed_ns"]+=e.elapsed_ns
            if e.trajectories:
                if e.trajectories != budgets[e.actor]:
                    raise ValueError("Unexpected per-root trajectory count")
                w["searches"]+=1
                w["search_elapsed_ns"]+=e.elapsed_ns
            w["trajectories"]+=e.trajectories
            w["advances"]+=e.advances
            for name in HISTORY:
                w[name]+=getattr(e,name)
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    start=perf_counter_ns()
    ok=dll.cards_play_match(c.byref(config),agents,*identity["limits"],c.byref(report),observe,None,0)
    elapsed=perf_counter_ns()-start
    if errors or not ok:
        raise ValueError(f"Native match failed: {errors}")
    result=p37.snapshot(report)
    data=dict(spec=spec,seat_worlds=worlds,seat_iterations=budgets,
              iterations=budgets[0] if budgets[0]==budgets[1] else None,report=result,
              outcome=outcome(result,spec["candidate_seat"]),action_trace=trace.hexdigest(),
              elapsed_ns=elapsed,work=work)
    validate_game(data,spec,identity)
    return data


def schedule(pairings, seed, pairs, mirror_pairs):
    """Fixed physical rosters and starter within each pair; only agents swap."""
    result=[]
    # Spread the few control pairs across matchups (instead of all white/blue).
    # If requested controls exceed number of matchups, cycle through additional
    # seeds. For each allocation use identical mirror deals.
    for lane in ("mirror-opponent","mirror-candidate"):
        for j in range(mirror_pairs):
            i=j%len(pairings)
            rep=j//len(pairings)
            for seat in (0,1):
                result.append(dict(id=2*j+seat,pair_id=j,lane=lane,colors=list(pairings[i]),
                    seed=seed+1000000+10000*i+rep,starter=rep%2,candidate_seat=seat))
    for i,pair in enumerate(pairings):
        for j in range(pairs):
            pair_id=i*pairs+j
            for seat in (0,1):
                result.append(dict(id=2*pair_id+seat,pair_id=pair_id,lane="arena",
                    colors=list(pair),seed=seed+10000*i+j,starter=j%2,candidate_seat=seat))
    return result


def group_pairs(games):
    pairs=defaultdict(dict)
    for game in games:
        s=game["spec"]
        key=(tuple(s["colors"]),s["seed"],s["starter"],s["pair_id"])
        if s["candidate_seat"] not in (0,1) or s["candidate_seat"] in pairs[key]:
            raise ValueError("Invalid or duplicate arena seat")
        pairs[key][s["candidate_seat"]]=game
    result=[]
    for key,pair in sorted(pairs.items()):
        if set(pair)!={0,1}:
            raise ValueError("Incomplete paired arena schedule")
        result.append((key,pair[0],pair[1]))
    return result


def mirror_summary(games):
    pairs=group_pairs(games)
    for _,a,b in pairs:
        if a["spec"]["lane"]!=b["spec"]["lane"] or a["seat_worlds"]!=b["seat_worlds"]:
            raise ValueError("Invalid mirror pair")
        a_budgets=a.get("seat_iterations",[a["iterations"]]*2)
        b_budgets=b.get("seat_iterations",[b["iterations"]]*2)
        if len(set(a["seat_worlds"]))!=1 or a_budgets!=b_budgets or len(set(a_budgets))!=1:
            raise ValueError("Both mirror seats must use identical worlds and budgets")
        if any(a[k]!=b[k] for k in ("report","action_trace")):
            raise ValueError("World-allocation mirror changed physical trajectories")
        if a["outcome"]=="candidate" and b["outcome"]!="opponent" or (
                a["outcome"]=="opponent" and b["outcome"]!="candidate"):
            raise ValueError("Mirror roles not reversed")
        if a["outcome"] not in ("candidate","opponent") and a["outcome"]!=b["outcome"]:
            raise ValueError("Mirror termination mismatch")
    return dict(pairs=len(pairs),games=len(games),action_trace_equal=True,report_equal=True,
                outcomes=dict(Counter(g["outcome"] for g in games)))


def bound_scores(outcomes):
    known=sum(SCORES.get(x,0.) for x in outcomes)
    missing=sum(x in CAPPED for x in outcomes)
    if any(x not in SCORES and x not in CAPPED for x in outcomes):
        raise ValueError("Unexpected outcome")
    return known/len(outcomes),(known+missing)/len(outcomes)


def pair_estimate(rows, field):
    result=p37.clustered(rows,field)
    return dict(mean=result["mean"],pairs=result["games"],bootstrap_95=result["bootstrap_95"])


def workload(games):
    totals={"candidate":Counter(),"opponent":Counter()}
    for game in games:
        seat=game["spec"]["candidate_seat"]
        for role,idx in (("candidate",seat),("opponent",1-seat)):
            totals[role].update(game["work"][idx])
    result={}
    for role,work in totals.items():
        searches=work["searches"]
        result[role]=dict(work,mean_search_decision_ms=work["search_elapsed_ns"]/searches/1e6 if searches else None,
            mean_advances_per_search=work["advances"]/searches if searches else None,
            mean_history_worlds_per_search=work["history_worlds"]/searches if searches else None)
    a,b=result["candidate"]["mean_search_decision_ms"],result["opponent"]["mean_search_decision_ms"]
    return dict(**result,candidate_to_opponent_search_time_ratio=a/b if a is not None and b else None)


def arena_summary(games):
    pairs=group_pairs(games)
    counts=Counter(g["outcome"] for g in games)
    complete=[]
    all_pairs=[]
    pair_outcomes=Counter()
    by_matchup=defaultdict(list)
    by_start=defaultdict(list)
    wins=losses=ties=0
    for (colors,seed,starter,pair_id),a,b in pairs:
        matchup="/".join(colors)
        outcomes=(a["outcome"],b["outcome"])
        pair_outcomes["/".join(sorted(outcomes))]+=1
        lo,hi=bound_scores(outcomes)
        all_pairs.append((matchup,pair_id,dict(lower=lo,upper=hi)))
        if all(x in SCORES for x in outcomes):
            complete.append((matchup,pair_id,dict(score=lo)))
            wins+=lo>.5
            losses+=lo<.5
            ties+=lo==.5
        by_matchup[matchup].extend(outcomes)
        for g in (a,b):
            role="candidate_starts" if g["spec"]["candidate_seat"]==starter else "opponent_starts"
            by_start[role].append(g["outcome"])
    if not pairs:
        raise ValueError("No arena pairs")
    lower=pair_estimate(all_pairs,"lower")
    upper=pair_estimate(all_pairs,"upper")
    complete_score=pair_estimate(complete,"score")
    # Conservative screening: even worst/best treatment of caps needs to
    # clear 0.5 in the corresponding whole-pair bootstrap interval.
    # Smoke/single-matchup runs must not select a production teacher even
    # when their empirical interval happens to be degenerate.
    selection_ready=(set(by_matchup)=={"/".join(pair) for pair in p37.PAIRINGS}
                     and min(map(len,by_matchup.values()))>=6)
    if selection_ready and lower["bootstrap_95"] and lower["bootstrap_95"][0]>.5:
        decision="promote_candidate"
    elif selection_ready and upper["bootstrap_95"] and upper["bootstrap_95"][1]<.5:
        decision="retain_opponent_evidence"
    else:
        decision="inconclusive_retain_opponent_default"
    known=sum(counts[x] for x in SCORES)
    def breakdown(groups):
        return {k:dict(games=len(v),outcomes=dict(Counter(v)),all_game_score_bounds=list(bound_scores(v)))
                for k,v in sorted(groups.items())}
    return dict(games=len(games),scheduled_pairs=len(pairs),completed_pairs=len(complete),
        outcomes=dict(counts),paired_outcomes=dict(pair_outcomes),paired_wins=wins,paired_losses=losses,
        paired_ties=ties,completed_pair_score=complete_score,
        known_game_score=sum(counts[x]*v for x,v in SCORES.items())/known if known else None,
        all_game_score_bounds=[lower["mean"],upper["mean"]],
        lower_bound_bootstrap=lower,upper_bound_bootstrap=upper,
        per_matchup=breakdown(by_matchup),by_starting_role=breakdown(by_start),
        work=workload(games),summed_match_elapsed_ns=sum(g["elapsed_ns"] for g in games),
        selection_ready=selection_ready,selection=decision)


def worker(task):
    library,identity,spec,output=task
    path=Path(output)
    if path.exists():
        data=p37.read_json(path)
        validate_game(data,spec,identity)
        return data
    data=run_game(bind(library),spec,identity)
    p37.write_json(path,data)
    return data


def run_tasks(args,identity,specs):
    tasks=[(str(args.library.resolve()),identity,s,
            str(args.output/"games"/s["lane"]/f"{s['id']:05}.json")) for s in specs]
    data=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            game=future.result()
            data.append(game)
            print(f"{i}/{len(tasks)} {game['spec']['lane']} "
                  f"{game['spec']['colors']} {game['outcome']}",flush=True)
    return sorted(data,key=lambda g:(g["spec"]["lane"],g["spec"]["id"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--pairs-per-matchup",type=p37.positive,default=5)
    p.add_argument("--mirror-pairs",type=p37.positive,default=1,
                   help="Number of homogeneous control pairs per allocation, across matchups")
    p.add_argument("--budget",type=p37.positive,default=512,help="Shared/default per-root trajectory budget")
    p.add_argument("--candidate-budget",type=p37.positive,help="Override candidate trajectory budget")
    p.add_argument("--opponent-budget",type=p37.positive,help="Override opponent trajectory budget")
    p.add_argument("--candidate-worlds",type=p37.positive,default=64)
    p.add_argument("--opponent-worlds",type=p37.positive,default=4)
    p.add_argument("--depth",type=p37.positive,default=12)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--turn-limit",type=p37.positive,default=50)
    p.add_argument("--decision-limit",type=p37.positive,default=8000)
    p.add_argument("--seed",type=int,default=3300000000)
    p.add_argument("--jobs",type=p37.positive,default=4)
    args=p.parse_args()
    pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    cb=args.candidate_budget or args.budget
    ob=args.opponent_budget or args.budget
    if not (1<=args.opponent_worlds<=min(64,ob) and 1<=args.candidate_worlds<=min(64,cb)
            and max(cb,ob)<=1000000 and (cb,args.candidate_worlds)!=(ob,args.opponent_worlds) and 1<=args.depth<=128 and 0<=args.settlement<=64
            and 0<=args.seed<2**32-1100000 and args.pairs_per_matchup<10000
            and args.mirror_pairs<10000*len(pairings)):
        p.error("Invalid world/trajectory budgets, seeds or search configuration")
    if abs(args.seed-3200000000)<100000 or abs(args.seed+1000000-3200000000)<100000:
        p.error("Arena must not overlap the original P37/P37b root schedule")
    dll=bind(args.library)
    identity=dict(version=2,library_sha256=p37.digest(args.library),script_sha256=p37.digest(__file__),
        p37_script_sha256=p37.digest(p37.__file__),backend="uct-uniform-mana",model=None,open_lists=False,
        pairings=[list(pair) for pair in pairings],rosters=p37.roster_ids(dll,args.rosters,
            sorted({color for pair in pairings for color in pair})),
        seed=args.seed,mirror_seed=args.seed+1000000,pairs_per_matchup=args.pairs_per_matchup,
        mirror_pairs=args.mirror_pairs,budget=args.budget,candidate_budget=cb,opponent_budget=ob,
        candidate_worlds=args.candidate_worlds,
        opponent_worlds=args.opponent_worlds,depth=args.depth,settlement=args.settlement,
        limits=[args.turn_limit,args.decision_limit])
    manifest=args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError("Arena identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    specs=schedule(pairings,args.seed,args.pairs_per_matchup,args.mirror_pairs)
    control=run_tasks(args,identity,[s for s in specs if s["lane"]!="arena"])
    mirrors={lane:mirror_summary([g for g in control if g["spec"]["lane"]==lane])
             for lane in ("mirror-opponent","mirror-candidate")}
    p37.write_json(args.output/"controls.json",mirrors)
    main_games=run_tasks(args,identity,[s for s in specs if s["lane"]=="arena"])
    summary=dict(design={k:identity[k] for k in ("seed","mirror_seed","candidate_worlds","opponent_worlds",
        "budget","candidate_budget","opponent_budget","depth","settlement","limits","pairs_per_matchup","mirror_pairs")},
        controls=mirrors,arena=arena_summary(main_games),
        warnings=["Both games in a pair keep the deck rosters, starter and deal seed fixed.",
                  "Turn/decision caps have unknown scores; bounds include them.",
                  "Completed-pair score is conditional on both games ending.",
                  "Bootstrap resamples entire pairs within matchup; bound intervals are separate, not a simultaneous CI.",
                  "Search-decision time includes native pre-move work, not only the search kernel.",
                  "History worlds are accepted history samples, not all admitted worlds.",
                  "Screening requires all ten matchups and at least three scheduled pairs each.",
                  "Inconclusive is not evidence of equivalence; retain the configured opponent default for now.",
                  "Different trajectory budgets compare playing strength at different compute costs, not equal-compute efficiency."])
    p37.write_json(args.output/"summary.json",summary)
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
