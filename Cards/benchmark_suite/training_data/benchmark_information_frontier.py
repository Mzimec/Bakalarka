"""P50 exploratory throughput pilot, paired seats and fixed P48 openings."""
import argparse
import json
from pathlib import Path

import benchmark_timed_search as bench


PROFILES = ("infoset-expansion", "infoset-cache", "infoset-frontier", "infoset-cache-frontier")


def run(args):
    target = args.output/"summary.json"
    if target.exists():
        raise ValueError("Choose a fresh output directory")
    source = json.loads(args.roster_summary.read_text(encoding="utf-8"))
    dll = bench.bind(str(args.library.resolve()))
    handles = [bench.p44.load(dll,args) for _ in range(4)]
    candidate,opponent,oa,ob = handles
    result = dict(status="running",model_sha256=bench.p37.digest(args.model),
                  library_sha256=bench.p37.digest(args.library),
                  script_sha256=bench.p37.digest(Path(__file__)),
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  profiles=PROFILES,rosters=source["rosters"],lanes={})
    openings = {}
    specs = [s for s in bench.arena.schedule([x.split("/") for x in args.matchups],args.seed,1,0)
             if s["lane"] == "arena"]
    def save():
        bench.p37.write_json(target,result)
    save()
    try:
        for index,clock in enumerate(args.clock_ms):
            for name in PROFILES if index%2==0 else PROFILES[::-1]:
                label = f"{clock}ms-{name}"
                for m,profile in ((candidate,name),(opponent,bench.BASELINE),(oa,bench.BASELINE),(ob,bench.BASELINE)):
                    bench.p45.configure(dll,m,profile)
                games = []
                for spec in specs:
                    game = bench.run_game(dll,candidate,opponent,source["rosters"],spec,args,clock,
                                          opening_models=[oa,ob])
                    bench.p37.write_json(args.output/label/f"{spec['id']:05}.json",game)
                    games.append(game)
                    bench.check_openings([game],openings)
                    print(json.dumps(dict(lane=label,game=spec["id"],outcome=game["outcome"])),flush=True)
                summary = bench.summarize(games,args,clock)
                work = summary["phase_work"]["postgame"]["candidate"]
                inf = bench.inference_summary(dll,candidate,name,work)
                summary["inference"] = inf
                info = inf["information_expansion"]
                if info["tree_nodes"] != summary["clock"]["candidate"]["total_tree_nodes"]:
                    raise RuntimeError("Node accounting differs from observed tree sizes")
                nodes = info["new_nodes"]
                seconds = work["search_elapsed_ns"]/1e9
                visits = summary["depth"]["candidate"]["branching_sum"]+nodes
                if inf["frontier"] and visits != inf["frontier"]["node_visits"]:
                    raise RuntimeError("Information visit accounting differs from branching depth")
                summary["comparison"] = dict(new_nodes_per_second=nodes/seconds,
                    node_visits_per_second=visits/seconds,
                    new_nodes_per_search=nodes/inf["roots"],
                    trajectories_per_node=inf["trajectories"]/nodes,
                    forwards_per_node=inf["physical_search_forwards"]/nodes,
                    policy_forwards_per_node=inf["physical_policy_calls"]/nodes,
                    expansion_fraction=nodes/inf["trajectories"],
                    cutoff_fraction=inf["expansion"]["cutoff_values"]/inf["trajectories"],
                    terminal_fraction=inf["expansion"]["terminal"]/inf["trajectories"])
                result["lanes"][label] = summary
                save()
                print(json.dumps(dict(lane=label,**summary["comparison"])),flush=True)
        result.update(status="complete",opening_unique_deals=len(openings))
    except Exception as exc:
        result.update(status="failed",error=str(exc))
        raise
    finally:
        save()
        for m in handles:
            dll.cards_pooled_model_destroy(m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","roster-summary","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--matchups",nargs="+",default=["white/blue","red/green"])
    parser.add_argument("--clock-ms",nargs="+",type=int,default=[25,100])
    for name,default in (("max-iterations",32768),("opening-iterations",512),("worlds",4),
                         ("depth",12),("settlement",8),("turn-limit",50),("decision-limit",8000),
                         ("precision",2),("reuse",1),("seed",4289200000)):
        parser.add_argument("--"+name,type=int,default=default)
    args = parser.parse_args()
    if not (1<=args.worlds<=min(64,args.opening_iterations,args.max_iterations)
            and args.opening_iterations<=4096 and args.max_iterations<=65536
            and all(1<=x<=1000 for x in args.clock_ms)):
        parser.error("Invalid search budget")
    run(args)
