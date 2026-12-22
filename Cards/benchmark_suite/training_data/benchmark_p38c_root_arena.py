"""P38c: strict paired match arena for calibrated Gumbel and full atomic PUCT."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import perf_counter_ns

import benchmark_gumbel_full_menu as p38
import benchmark_p38b_gumbel_calibration as calibration

p37, arena = p38.p37, p38.arena
I = p37.I
PREGAME = p38.PREGAME
BACKEND, SELECTION = 55, 3  # ismcts_final_neural_bounded / neural_puct
EXPECTED_MODEL = "f606bf5cc6d84ddcb54b021d2795605da34b1387e50f9ee5e3601f5ebc4bcae0"
LANES = {"equal128":(128,128), "equal512":(512,512),
         "equal2048":(2048,2048), "cross128-512":(128,512)}
INFERENCE = ("neural_priors","neural_values","heuristic_priors","heuristic_values")
OPENING = ("decisions","searches","trajectories","advances","neural_priors","neural_values")
EXTRA_WORK = (*INFERENCE,"opening_searches","opening_trajectories","opening_search_elapsed_ns",
    "postgame_searches","postgame_trajectories","postgame_search_elapsed_ns",
    "postgame_root_actions","postgame_covered_actions")
WORK = (*arena.WORK,*EXTRA_WORK)


def bind(path):
    dll=p38.bind(path)
    fn=dll.cards_play_calibrated_root_match
    fn.argtypes=(c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,c.POINTER(p37.Report),
        arena.Observer,c.c_void_p,c.POINTER(I),c.POINTER(p38.Calibration),I,I,c.POINTER(p38.Failure))
    fn.restype=I
    return dll


def seat_modes(spec):
    return arena.seat_settings(spec,14,1)


def empty_work():
    return [{k:0 for k in WORK} for _ in range(2)]


def empty_opening():
    return [{k:0 for k in OPENING} for _ in range(2)]


def observe_event(e, work, opening, trace, opening_trace, budgets, opening_iterations):
    if e.actor not in (0,1) or e.options<1 or e.elapsed_ns<0 or e.trajectories<0:
        raise ValueError("Invalid native decision")
    if any(getattr(e,k)<0 for k in INFERENCE) or e.heuristic_priors or e.heuristic_values:
        raise ValueError("Strict neural arena used heuristic fallback")
    payload=struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                       *(getattr(e.action,n) for n,_ in p37.Action._fields_))
    trace.update(payload)
    w=work[e.actor]
    pregame=e.phase==PREGAME
    if pregame:
        opening_trace.update(payload)
        o=opening[e.actor]
        o["decisions"]+=1
        for k in ("trajectories","advances","neural_priors","neural_values"):
            o[k]+=getattr(e,k)
        if e.trajectories:
            o["searches"]+=1
    w["decisions"]+=1
    w["decision_elapsed_ns"]+=e.elapsed_ns
    if e.trajectories:
        if e.trajectories!=(opening_iterations if pregame else budgets[e.actor]):
            raise ValueError("Incorrect opening or post-pregame trajectory budget")
        w["searches"]+=1
        w["search_elapsed_ns"]+=e.elapsed_ns
        prefix="opening" if pregame else "postgame"
        w[prefix+"_searches"]+=1
        w[prefix+"_trajectories"]+=e.trajectories
        w[prefix+"_search_elapsed_ns"]+=e.elapsed_ns
        if not pregame:
            if not 0<=e.covered_actions<=e.root_actions:
                raise ValueError("Invalid root action coverage")
            w["postgame_root_actions"]+=e.root_actions
            w["postgame_covered_actions"]+=e.covered_actions
    for name in ("trajectories","advances",*arena.HISTORY,*INFERENCE):
        w[name]+=getattr(e,name)


def validate_game(data,spec,identity):
    budgets=arena.seat_budgets(spec,identity)
    if (data["spec"]!=spec or data["seat_modes"]!=seat_modes(spec)
            or data["seat_worlds"]!=[identity["worlds"]]*2 or data["seat_iterations"]!=budgets
            or data["iterations"]!=(budgets[0] if budgets[0]==budgets[1] else None)):
        raise ValueError("Cached arena game has incorrect spec/configuration")
    report=data["report"]
    if data["outcome"]!=arena.outcome(report,spec["candidate_seat"]):
        raise ValueError("Outcome differs from native report")
    if len(data["work"])!=2 or len(data["opening_work"])!=2 or not data["action_trace"] or not data["opening_trace"]:
        raise ValueError("Missing native work or action trace")
    if data["elapsed_ns"]<0:
        raise ValueError("Invalid elapsed time")
    for seat,(w,o) in enumerate(zip(data["work"],data["opening_work"])):
        if any(w[k]!=report[k][seat] for k in ("decisions","searches","trajectories","advances")):
            raise ValueError("Decision accounting differs from native report")
        if (any(w[k]<0 for k in WORK) or any(o[k]<0 or o[k]>w[k] for k in OPENING)
                or w["heuristic_priors"] or w["heuristic_values"]
                or w["postgame_covered_actions"]>w["postgame_root_actions"]):
            raise ValueError("Invalid strict search/coverage counters")
        if (w["opening_searches"]!=o["searches"] or w["opening_trajectories"]!=o["trajectories"]
                or o["trajectories"]!=o["searches"]*identity["opening_iterations"]
                or w["postgame_trajectories"]!=w["postgame_searches"]*budgets[seat]
                or w["searches"]!=w["opening_searches"]+w["postgame_searches"]
                or w["trajectories"]!=w["opening_trajectories"]+w["postgame_trajectories"]):
            raise ValueError("Incorrect searched-root trajectory accounting")
        if (w["search_elapsed_ns"]!=w["opening_search_elapsed_ns"]+w["postgame_search_elapsed_ns"]
                or w["search_elapsed_ns"]>w["decision_elapsed_ns"]):
            raise ValueError("Invalid timing counters")


def run_game(dll,model,spec,identity):
    config=p37.make_game(spec,identity["rosters"])
    modes,budgets=seat_modes(spec),arena.seat_budgets(spec,identity)
    agents=(p37.Agent*2)(*[p37.Agent(BACKEND,SELECTION,identity["worlds"],b,
                                  identity["depth"],identity["settlement"],model) for b in budgets])
    # PUCT ignores this entry; identical settings used for all Gumbel seats.
    settings=(p38.Calibration*2)(*[p38.Calibration(**identity["gumbel"]) for _ in range(2)])
    native_modes=(I*2)(*modes)
    report,failure=p37.Report(),p38.Failure()
    trace,opening_trace=sha256(),sha256()
    work,opening=empty_work(),empty_opening()
    errors=[]
    @arena.Observer
    def observer(_,event):
        try:
            observe_event(event.contents,work,opening,trace,opening_trace,budgets,identity["opening_iterations"])
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0
    start=perf_counter_ns()
    ok=dll.cards_play_calibrated_root_match(c.byref(config),agents,*identity["limits"],c.byref(report),
        observer,None,native_modes,settings,identity["opening_iterations"],identity["cache_menus"],c.byref(failure))
    elapsed=perf_counter_ns()-start
    if errors or not ok or failure.kind or report.status not in range(4):
        # Never score an aborted/unsupported/error match as a loss or draw.
        raise ValueError(json.dumps(dict(message="Strict arena match rejected",spec=spec,ok=ok,
            native_status=report.status,turn=report.turn,callback_errors=errors,
            native_failure={n:getattr(failure,n) for n,_ in p38.Failure._fields_})))
    result=p37.snapshot(report)
    data=dict(spec=spec,seat_modes=modes,seat_worlds=[identity["worlds"]]*2,seat_iterations=budgets,
        iterations=budgets[0] if budgets[0]==budgets[1] else None,report=result,
        outcome=arena.outcome(result,spec["candidate_seat"]),action_trace=trace.hexdigest(),
        opening_trace=opening_trace.hexdigest(),opening_work=opening,work=work,elapsed_ns=elapsed)
    validate_game(data,spec,identity)
    return data


def verify_openings(games):
    pairs=arena.group_pairs(games)
    for _,a,b in pairs:
        if any(a[k]!=b[k] for k in ("opening_trace","opening_work")):
            raise ValueError("Common opening diverged within a paired deal")
    return len(pairs)


def mirror_summary(games):
    for g in games:
        expected=1 if g["spec"]["lane"]=="mirror-opponent" else 14
        if g["seat_modes"]!=[expected,expected]:
            raise ValueError("Mirror must use homogeneous native modes")
    result=arena.mirror_summary(games)
    result["opening_pairs_equal"]=verify_openings(games)
    return result


def summarize(games):
    n=verify_openings(games)
    result=arena.arena_summary(games)
    result["opening_pairs_equal"]=n
    # Retain exploratory bound intervals, but do not perform model promotion.
    result["screening_direction"]={
        "promote_candidate":"candidate-favored",
        "retain_opponent_evidence":"opponent-favored",
        "inconclusive_retain_opponent_default":"inconclusive",
    }[result.pop("selection")]
    result["work"].pop("candidate_to_opponent_search_time_ratio",None)
    for role in ("candidate","opponent"):
        w=result["work"][role]
        searches=w["postgame_searches"]
        w["mean_postgame_search_ms"]=w["postgame_search_elapsed_ns"]/searches/1e6 if searches else None
        w["postgame_coverage"]=w["postgame_covered_actions"]/w["postgame_root_actions"] if w["postgame_root_actions"] else None
        w["mean_postgame_searches_per_game"]=searches/result["games"]
    a,b=(result["work"][role]["mean_postgame_search_ms"] for role in ("candidate","opponent"))
    result["work"]["candidate_to_opponent_postgame_search_time_ratio"]=a/b if a is not None and b else None
    return result


def worker(task):
    library,model_path,identity,spec,output=task
    path=Path(output)
    if path.exists():
        data=p37.read_json(path)
        validate_game(data,spec,identity)
        return data
    dll=bind(library)
    model=dll.cards_pooled_model_load(str(Path(model_path).resolve()).encode("utf-8"))
    try:
        if not model or dll.cards_native_model_schema(model)!=5:
            raise ValueError("Expected a frozen schema-5 model with pregame features")
        data=run_game(dll,model,spec,identity)
        p37.write_json(path,data)
        return data
    except Exception as exc:
        # Keep a diagnostic file separate from resumable successful games.
        p37.write_json(path.with_suffix(".failure.json"),dict(spec=spec,error=str(exc)))
        raise
    finally:
        if model:
            dll.cards_pooled_model_destroy(model)


def run_tasks(args,identity,specs,output):
    tasks=[(str(args.library.resolve()),str(args.model.resolve()),identity,s,
            str(output/"games"/s["lane"]/f"{s['id']:05}.json")) for s in specs]
    data=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            g=future.result()
            data.append(g)
            print(f"{identity['lane']} {i}/{len(tasks)} {g['spec']['lane']} "
                  f"{g['spec']['colors']} {g['outcome']}",flush=True)
    return sorted(data,key=lambda g:(g["spec"]["lane"],g["spec"]["id"]))


def run_lane(args,shared,lane):
    candidate_budget,opponent_budget=LANES[lane]
    output=args.output/lane
    identity=dict(shared,lane=lane,budget=candidate_budget,candidate_budget=candidate_budget,
        opponent_budget=opponent_budget,candidate_worlds=shared["worlds"],opponent_worlds=shared["worlds"],
        candidate_mode=14,opponent_mode=1)
    manifest=output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError(f"Arena identity changed: {lane}; use a fresh output directory")
    else:
        p37.write_json(manifest,identity)
    specs=arena.schedule(identity["pairings"],identity["seed"],identity["pairs_per_matchup"],identity["mirror_pairs"])
    control=run_tasks(args,identity,[s for s in specs if s["lane"]!="arena"],output)
    mirrors={name:mirror_summary([g for g in control if g["spec"]["lane"]==name])
             for name in ("mirror-opponent","mirror-candidate")}
    opening_by_spec={}
    for g in control:
        spec=g["spec"]
        key=(tuple(spec["colors"]),spec["seed"],spec["starter"],spec["candidate_seat"])
        physical=(g["opening_trace"],g["opening_work"])
        if key in opening_by_spec and opening_by_spec[key]!=physical:
            raise ValueError("Common opening differs across mirror configurations")
        opening_by_spec[key]=physical
    p37.write_json(output/"controls.json",mirrors)
    main_games=run_tasks(args,identity,[s for s in specs if s["lane"]=="arena"],output)
    data=dict(design=identity,controls=mirrors,common_opening_across_controls=True,arena=summarize(main_games),
        warnings=["PUCT and Gumbel share the same strict neural PUCT opening, budget and belief settings.",
          "After pregame only the root selector differs; both have full canonical atomic internal menus.",
          "Candidate is calibrated Gumbel Q50/noise 0 with affordable adaptive K and unaligned world rounds.",
          "Both games in a pair keep physical deck rosters, starter and deal seed fixed.",
          "All lanes share the same deal schedule, so across-lane estimates are not independent.",
          "Turn/decision caps have unknown scores; bounds include them.",
          "Completed-pair mean is conditional on both games ending.",
          "Whole-pair bootstrap intervals are exploratory and not adjusted across lanes/bounds.",
          "Screening is not automatic promotion; inconclusive is not evidence of equivalence.",
          "Different trajectory budgets are not equal-compute tests; report measured postgame time and work.",
          "Model/inference failures invalidate the affected run; no heuristic retry or awarded winner."])
    p37.write_json(output/"summary.json",data)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected-model-sha256",default=EXPECTED_MODEL)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--lanes",nargs="+",choices=list(LANES),default=list(LANES))
    p.add_argument("--pairs-per-matchup",type=p37.positive,default=3)
    p.add_argument("--mirror-pairs",type=p37.positive,default=1)
    p.add_argument("--worlds",type=p37.positive,default=4)
    p.add_argument("--opening-iterations",type=p37.positive,default=128)
    p.add_argument("--depth",type=p37.positive,default=12)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--turn-limit",type=p37.positive,default=50)
    p.add_argument("--decision-limit",type=p37.positive,default=8000)
    p.add_argument("--seed",type=int,default=3520000000)
    p.add_argument("--jobs",type=p37.positive,default=4)
    args=p.parse_args()
    pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (len(set(args.lanes))==len(args.lanes)
            and 1<=args.worlds<=min(64,args.opening_iterations,min(min(LANES[x]) for x in args.lanes))
            and args.opening_iterations<=1000000 and 1<=args.depth<=128 and 0<=args.settlement<=64
            and 0<=args.seed<2**32-1100000 and args.pairs_per_matchup<10000
            and args.mirror_pairs<10000*len(pairings)):
        p.error("Invalid seeds, lanes or search budgets")
    if any(abs(s-root_seed)<100000 for s in (args.seed,args.seed+1000000)
           for root_seed in (3500000000,3510000000)):
        p.error("Arena must not overlap P38a/b root samples")
    model_sha=p37.digest(args.model)
    if model_sha.lower()!=args.expected_model_sha256.lower():
        p.error(f"Model hash mismatch: {model_sha}; use the P38b teacher")
    dll=bind(args.library)
    shared=dict(version=1,library_sha256=p37.digest(args.library),model_sha256=model_sha,
        script_sha256=p37.digest(__file__),p37_sha256=p37.digest(p37.__file__),
        p38_sha256=p37.digest(p38.__file__),p38b_sha256=p37.digest(calibration.__file__),
        arena_sha256=p37.digest(arena.__file__),pairings=[list(pair) for pair in pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in pairings for color in pair})),
        seed=args.seed,mirror_seed=args.seed+1000000,pairs_per_matchup=args.pairs_per_matchup,
        mirror_pairs=args.mirror_pairs,worlds=args.worlds,opening_iterations=args.opening_iterations,
        depth=args.depth,settlement=args.settlement,limits=[args.turn_limit,args.decision_limit],
        gumbel=calibration.settings(top_k=0,noise=0.,q=50.,world=False),cache_menus=1,open_lists=False)
    summaries={}
    for lane in args.lanes:
        summaries[lane]=run_lane(args,shared,lane)
        # Each completed lane is independently persisted; this aggregate
        # contains only lanes requested by this invocation.
        p37.write_json(args.output/"summary.json",dict(lanes=summaries))
        print(json.dumps({lane:summaries[lane]},indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
