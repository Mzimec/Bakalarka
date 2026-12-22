"""Fresh paired value-only arena for P34. The original student is always a control."""
import argparse
from collections import Counter
import ctypes as c
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from benchmark_fitting import TOOLS, write_report
from benchmark_value_path import DecisionTrace, DecisionObserver
from benchmark_leaf_distribution import report_identity
from fit_value_distillation import LANES


def paired_games(pairings, seed, repeats):
    return [(colors,seed+10000*i+repeat,repeat%2,seat)
            for i,colors in enumerate(pairings) for repeat in range(repeats) for seat in (0,1)]


def summarize(games, seed=91):
    counts=Counter(g["outcome"] for g in games)
    pairs={}
    for g in games:
        key=(tuple(g["colors"]),g["seed"],g["starter"])
        if g["candidate_seat"] in pairs.setdefault(key,{}):
            raise ValueError("Duplicate seat in arena pair")
        pairs[key][g["candidate_seat"]]=g["outcome"]
    if any(set(pair)!={0,1} for pair in pairs.values()):
        raise ValueError("Incomplete seat-swapped arena pair")
    score={"candidate":1.,"opponent":0.,"draw":.5}
    completed=[sum(score[o] for o in pair.values())/2 for pair in pairs.values()
               if all(o in score for o in pair.values())]
    n=len(games)
    if not n:
        raise ValueError("No arena games")
    if completed:
        samples=np.asarray(completed)
        rng=np.random.default_rng(seed)
        boot=samples[rng.integers(len(samples),size=(10000,len(samples)))].mean(axis=1)
        ci=list(map(float,np.quantile(boot,[.025,.975])))
    else:
        ci=None
    return dict(games=n,pairs=len(pairs),outcomes=dict(counts),completed_pairs=len(completed),
        paired_score=float(np.mean(completed)) if completed else None,paired_bootstrap_95=ci,
        paired_wins=sum(x>0.5 for x in completed),paired_losses=sum(x<0.5 for x in completed),
        win_fraction=counts["candidate"]/n,
        win_fraction_bounds=[counts["candidate"]/n,
            (counts["candidate"]+counts["turn_limit"]+counts["decision_limit"])/n],
        matchup_outcomes={"/".join(colors):dict(Counter(g["outcome"] for g in games if tuple(g["colors"])==colors))
                          for colors in sorted({tuple(g["colors"]) for g in games})})


def play_lane(native, identity, candidate, opponent):
    dll=native._library
    fn=dll.cards_play_candidate_match
    fn.argtypes=(c.POINTER(native._GameConfig),c.POINTER(native._Agent),c.c_int,c.c_int,
                 c.POINTER(native._Report),DecisionObserver,c.c_void_p,c.c_int64,c.POINTER(native.CandidateSearchOptions))
    fn.restype=c.c_int
    options=(native.CandidateSearchOptions*2)(*[native.CandidateSearchOptions(*identity["candidate_settings"]) for _ in range(2)])
    games=[]
    budget=identity["budget"]
    limits=identity["limits"]
    for colors,seed,starter,seat in paired_games(native.PAIRINGS,identity["arena_seed"],identity["arena_pairs"]):
        handles=[opponent,opponent]
        handles[seat]=candidate
        # Backend 58 = ismcts_bounded_value, selection 3 = native model selection
        # flag. Inside this backend tree selection is UCT and policy inference is disabled.
        agents=(native._Agent*2)(*[native._Agent(58,3,*budget,handle) for handle in handles])
        game=native.create_game(colors,seed,starter,identity["open_lists"])
        report,trace=native._Report(),DecisionTrace()
        started=perf_counter()
        ok=fn(c.byref(game),agents,*limits,c.byref(report),trace.callback,None,0,options)
        summary=trace.summary()
        if not ok or not 0<=report.status<=3 or trace.count!=sum(report.decisions):
            raise RuntimeError(f"Arena match failed: {report_identity(report)}")
        if any(s.get("neural_priors",0) or s.get("heuristic_priors",0)
               or s.get("heuristic_values",0) for s in trace.work):
            raise RuntimeError("Arena was not pure neural-value search")
        if report.status==0:
            winner={1:1,2:0}[report.lost_players]
            outcome="candidate" if winner==seat else "opponent"
        else:
            outcome={1:"draw",2:"turn_limit",3:"decision_limit"}[report.status]
        games.append(dict(colors=list(colors),seed=seed,starter=starter,candidate_seat=seat,outcome=outcome,
                          report=report_identity(report),trace=summary,wall_seconds=perf_counter()-started))
        print(f'{len(games)} {colors} {seed} candidate seat={seat}: {outcome}',flush=True)
    if not sum(sum(s.get("neural_values",0) for s in g["trace"]["neural_work"]) for g in games):
        raise RuntimeError("No neural leaf evaluations in arena")
    return games


def run(args):
    sys.path.insert(0,str(TOOLS))
    import train_native as native
    fit=json.loads((args.fit/"fit-summary.json").read_text(encoding="utf-8"))
    collection=fit["identity"]
    if (native.digest(args.library)!=collection["library_sha256"]
            or native.digest(args.model)!=collection["student_sha256"]
            or native.digest(args.teacher)!=collection["teacher_sha256"]):
        raise ValueError("Arena engine, teacher or student differs from collected experiment")
    if set(collection["collection_seeds"]["arena"]) & (set(collection["collection_seeds"]["train"])|
                                                       set(collection["collection_seeds"]["validation"])):
        raise ValueError("Arena seeds overlap fitted games")
    paths={"original-student":args.model}
    for name,_,_ in LANES:
        path=args.fit/fit["lanes"][name]["model"]
        if native.digest(path)!=fit["lanes"][name]["model_sha256"]:
            raise ValueError("Fitted model hash mismatch")
        paths[name]=path
    opponent_path=args.teacher if args.against=="teacher" else args.model
    identity=dict(version=1,fit_sha256=native.digest(args.fit/"fit-summary.json"),
        library_sha256=collection["library_sha256"],opponent_sha256=native.digest(opponent_path),
        candidate_sha256={k:native.digest(v) for k,v in paths.items()},
        budget=collection["budget"],limits=collection["limits"],seed=collection["arena_seed"],
        repeats=collection["arena_pairs"],against=args.against,backend="ismcts_bounded_value",
        candidate_settings=collection["candidate_settings"],open_lists=collection["open_lists"])
    args.output.mkdir(parents=True,exist_ok=True)
    config=args.output/"arena-config.json"
    if config.exists():
        if json.loads(config.read_text(encoding="utf-8"))!=identity:
            raise ValueError("Arena resume configuration changed")
    else:
        write_report(config,identity)
    native.initialize(args.library,None,tuple(collection["budget"]),True,schema=5)
    opponent=native.load_model(native._library,opponent_path.resolve(),(5,))
    results={}
    try:
        for name,path in paths.items():
            dest=args.output/f"{name}.json"
            if dest.exists():
                lane=json.loads(dest.read_text(encoding="utf-8"))
                if lane["model_sha256"]!=identity["candidate_sha256"][name]:
                    raise ValueError("Resumed arena candidate differs")
                if lane["summary"]!=summarize(lane["games"]):
                    raise ValueError("Resumed arena summary differs")
            else:
                print(f"Playing {name} vs {args.against}",flush=True)
                candidate=native.load_model(native._library,path.resolve(),(5,))
                try:
                    games=play_lane(native,collection,candidate,opponent)
                finally:
                    native._library.cards_pooled_model_destroy(candidate)
                lane=dict(model_sha256=identity["candidate_sha256"][name],games=games,summary=summarize(games))
                write_report(dest,lane)
            results[name]=lane["summary"]
            print(name,results[name],flush=True)
    finally:
        native._library.cards_pooled_model_destroy(opponent)
    summary=args.output/"arena-summary.json"
    if not summary.exists():
        write_report(summary,dict(**identity,lanes=results,
            validation_mse={"original-student":fit["baseline"]["validation"]["balanced"]["mse"],
                            **{name:value["validation"]["balanced"]["mse"] for name,value in fit["lanes"].items()}},
            caveat="Teacher targets are not terminal outcomes. Capped games are not assigned a winner."))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("library","fit","model","teacher","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--against",choices=("teacher","student"),default="teacher")
    run(parser.parse_args())


if __name__=="__main__":
    main()
