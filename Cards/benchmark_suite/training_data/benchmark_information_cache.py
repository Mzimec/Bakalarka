"""P49 fixed-work parity and timing audit on identical games (not a strength arena)."""
import argparse
import json
from pathlib import Path
from statistics import median

import benchmark_timed_search as bench


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    target = args.output/"summary.json"
    if target.exists():
        raise ValueError("Choose a fresh output directory")
    source = json.loads(args.roster_summary.read_text(encoding="utf-8"))
    dll = bench.bind(str(args.library.resolve()))
    handles = [bench.p44.load(dll,args) for _ in range(4)]
    a,b,oa,ob = handles
    reference_dll = bench.bind(str(args.reference_library.resolve())) if args.reference_library else None
    reference_handles = [bench.p44.load(reference_dll,args) for _ in range(4)] if reference_dll else []
    result = dict(status="running",model=str(args.model.resolve()),
                  model_sha256=bench.p37.digest(args.model),
                  library_sha256=bench.p37.digest(args.library),
                  script_sha256=bench.p37.digest(Path(__file__)),
                  roster_summary=str(args.roster_summary.resolve()),
                  worlds=args.worlds,repeats=args.repeats,turn_limit=args.turn_limit,
                  decision_limit=args.decision_limit,matchups=args.matchups,
                  iterations=args.max_iterations,opening_iterations=args.opening_iterations,
                  depth=args.depth,settlement=args.settlement,precision=args.precision,reuse=args.reuse,
                  seed=args.seed,rows=[])
    if reference_dll:
        result["reference_library_sha256"] = bench.p37.digest(args.reference_library)
    def save():
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    save()
    try:
        for i, matchup in enumerate(args.matchups):
            spec = dict(lane="arena",pair_id=i,id=i,colors=matchup.split("/"),
                        seed=args.seed+i,starter=i%2,candidate_seat=i%2)
            reference = None
            names = ["infoset-expansion","infoset-cache"]
            if reference_dll:
                names.insert(1,"infoset-cache-reference")
            for repeat in range(args.repeats):
                for name in names if repeat%2==0 else names[::-1]:
                    active_dll = reference_dll if name.endswith("-reference") else dll
                    ca,op,opening_a,opening_b = reference_handles if name.endswith("-reference") else handles
                    profile = "infoset-cache" if name.endswith("-reference") else name
                    for m,n in ((ca,profile),(op,bench.BASELINE),(opening_a,bench.BASELINE),(opening_b,bench.BASELINE)):
                        bench.p45.configure(active_dll,m,n)
                    game = bench.run_game(active_dll,ca,op,source["rosters"],spec,args,0,
                                          opening_models=[opening_a,opening_b])
                    work = game["phase_work"]["postgame"][spec["candidate_seat"]]
                    inf = bench.inference_summary(active_dll,ca,profile,work)
                    behavior = (game["action_trace"],game["report"],inf["expansion"],inf["information_expansion"])
                    if reference is None:
                        reference = behavior
                    if behavior != reference:
                        raise RuntimeError(f"Fixed-work behavior changed: {matchup}, {name}")
                    row = dict(matchup=matchup,repeat=repeat,profile=name,parity=True,
                               search_ns=work["search_elapsed_ns"],inference=inf)
                    result["rows"].append(row)
                    save()
                    print(json.dumps({k:v for k,v in row.items() if k!="inference"}),flush=True)
            # Recompute every cache hit as an independent audit on the same game.
            for m,profile in ((a,"infoset-cache"),(b,bench.BASELINE),(oa,bench.BASELINE),(ob,bench.BASELINE)):
                bench.p45.configure(dll,m,profile,m==a)
            game = bench.run_game(dll,a,b,source["rosters"],spec,args,0,opening_models=[oa,ob])
            inf = bench.inference_summary(dll,a,"infoset-cache",game["phase_work"]["postgame"][spec["candidate_seat"]])
            if (game["action_trace"],game["report"],inf["expansion"],inf["information_expansion"]) != reference:
                raise RuntimeError("Verification changed fixed-work behavior")
            cache = inf["information_cache"]
            if not cache["hits"] or cache["verified"]!=cache["hits"] or cache["failures"]:
                raise RuntimeError("Cache verification not exercised or failed")
            result.setdefault("verification",[]).append(dict(matchup=matchup,cache=cache))
        totals = {name:sum(median(r["search_ns"] for r in result["rows"]
                                 if r["profile"]==name and r["matchup"]==matchup)
                          for matchup in args.matchups) for name in names}
        result.update(status="complete",median_search_ns=totals,
                      cached_to_baseline_time=totals["infoset-cache"]/totals["infoset-expansion"])
        if reference_dll:
            result["cached_to_reference_time"] = totals["infoset-cache"]/totals["infoset-cache-reference"]
    except Exception as exc:
        result.update(status="failed",error=str(exc))
        raise
    finally:
        save()
        for m in handles:
            dll.cards_pooled_model_destroy(m)
        for m in reference_handles:
            reference_dll.cards_pooled_model_destroy(m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","roster-summary","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--reference-library",type=Path,
                        help="Optional previous P49 DLL: compare its cache in the same timing session")
    parser.add_argument("--matchups",nargs="+",default=["white/blue","red/green"])
    for name,default in (("max-iterations",512),("opening-iterations",512),("worlds",4),
                         ("depth",12),("settlement",8),("turn-limit",50),("decision-limit",8000),
                         ("precision",2),("reuse",1),("seed",4289100000),("repeats",2)):
        parser.add_argument("--"+name,type=int,default=default)
    args = parser.parse_args()
    if args.repeats<1 or not 1<=args.worlds<=args.max_iterations<=4096:
        parser.error("Invalid repetitions or trajectory budget")
    run(args)
