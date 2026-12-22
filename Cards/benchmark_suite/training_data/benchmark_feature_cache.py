"""P42: exact live-graph and normalized-node reuse on top of P41 mode 2.

Independent uncached feature construction verifies board rows, sparse
requirements, graph checks and action arguments on actual cache hits.
Identical game traces and work counts gate the timing comparison.
"""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import benchmark_batched_inference as bench
import benchmark_incremental_inference as inc

p37 = bench.p37
NAMES = {0: "p41", 1: "graph", 2: "graph-node", 3: "node", 4: "graph-topology"}
COUNTERS = ("graph_queries", "graph_hits", "graph_evictions", "topology_hits",
            "requirements_reused", "links_reused", "node_queries", "node_hits",
            "verified_boards", "verified_chunks", "verified_topology", "verify_failures")


def bind(path):
    dll = inc.bind(path)
    dll.cards_native_model_set_feature_cache.argtypes = (c.c_void_p, c.c_int, c.c_uint64)
    dll.cards_native_model_set_feature_cache.restype = c.c_int
    dll.cards_native_model_feature_cache_stats.argtypes = (c.c_void_p, c.POINTER(c.c_uint64), c.c_size_t)
    dll.cards_native_model_feature_cache_stats.restype = c.c_int
    return dll


def configure(dll, model, mode, verify=0):
    inc.configure(dll, model, 2, verify)
    if not dll.cards_native_model_set_feature_cache(model, mode, verify if mode else 0):
        raise RuntimeError(f"Feature mode {mode} rejected")


def stats(dll, model):
    raw = (c.c_uint64 * len(COUNTERS))()
    if not dll.cards_native_model_feature_cache_stats(model, raw, len(raw)):
        raise RuntimeError("Feature counter ABI mismatch")
    result = dict(zip(COUNTERS, raw))
    for prefix in ("graph", "node"):
        q = result[prefix+"_queries"]
        result[prefix+"_hit_rate"] = result[prefix+"_hits"]/q if q else None
    return result


def checked(dll, model, specs, rosters, args, mode, reference=None, verify=0):
    configure(dll, model, mode, verify)
    lane = bench.lane(dll, model, specs, rosters, args, args.turn_limit, args.jobs)
    lane["counters"] = inc.stats(dll, model)
    lane["features"] = stats(dll, model)
    f, p = lane["features"], lane["counters"]
    if reference is not None and not inc.same_games(reference["results"], lane["results"]):
        raise RuntimeError(f"Game trace, report or work diverged in {NAMES[mode]}")
    if not p["boards"] or not p["entity_cross"] or p["verify_failures"] or f["verify_failures"]:
        raise RuntimeError(f"P41/P42 controls failed: {p=} {f=}")
    if verify and p["verified_boards"] < verify:
        raise RuntimeError("Insufficient independent P41 forward controls")
    if mode in (1, 2, 4) and (not f["graph_hits"] or not f["requirements_reused"]):
        raise RuntimeError("Live tactical graph with requirements was not reused")
    if mode == 4 and (not f["topology_hits"] or (verify and f["verified_topology"] < max(1,verify//4))):
        raise RuntimeError(f"Insufficient independent topology reuse controls: {f}")
    if mode in (2, 3) and not f["node_hits"]:
        raise RuntimeError("Node reuse was not exercised")
    if mode and verify and f["verified_boards"] < verify:
        raise RuntimeError(f"Only {f['verified_boards']} verified hit boards; add games or lower --verify-boards")
    return lane


def child(args):
    dll, model = None, None
    path = args.output/"summary.json"
    state = dict(version=1, status="running", phase="loading", baseline="P41 full projection cache",
                 budget=[args.worlds,args.iterations,args.depth,args.settlement], jobs=args.jobs,
                 limits=[args.turn_limit,args.decision_limit], seed=args.seed, precision=args.precision,
                 mode=args.mode, repeats=args.repeats, library_sha256=p37.digest(args.library),
                 model_sha256=p37.digest(args.model), verification={}, lanes={},
                 warning="All lanes use identical mixed precision and P41 mode 2. Capped games measure fixed-workload throughput, not strength. Timing includes counters.")
    def save(phase, **updates):
        state.update(phase=phase, **updates)
        p37.write_json(path,state)
    try:
        save("loading")
        dll=bind(args.library)
        model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
        if not model or dll.cards_native_model_schema(model)!=5:
            raise RuntimeError("Expected schema-5 model")
        if not dll.cards_native_model_set_mixed_projection(model,args.precision):
            raise RuntimeError("Selected precision rejected")
        pairs=[tuple(x.split("/")) for x in args.matchups]
        rosters=p37.roster_ids(dll,args.rosters,sorted({x for p in pairs for x in p}))
        specs=[dict(colors=list(pair),seed=args.seed+1000*i+j,starter=j%2)
               for i,pair in enumerate(pairs) for j in range(args.games_per_matchup)]
        state["specs"]=specs
        save("verification-p41")
        reference=checked(dll,model,specs,rosters,args,0,verify=args.verify_boards)
        state["verification"]["p41"]=dict(features=reference["features"],counters=reference["counters"])
        for m in args.feature_modes:
            if not m:
                continue
            save("verification-"+NAMES[m])
            result=checked(dll,model,specs,rosters,args,m,reference,args.verify_boards)
            state["verification"][NAMES[m]]=dict(features=result["features"],counters=result["counters"])
            print("Exact verification",NAMES[m],json.dumps(result["features"]),flush=True)
            save("verification-"+NAMES[m])
        for r in range(args.repeats):
            offset=(r//2)%len(args.feature_modes)
            order=args.feature_modes[offset:]+args.feature_modes[:offset]
            if r%2:
                order=list(reversed(order))
            for m in order:
                name=NAMES[m]
                save(f"timing-{r+1}-{name}")
                lane=checked(dll,model,specs,rosters,args,m,reference)
                state["lanes"].setdefault(name,[]).append(lane)
                print("Timing",name,round(lane["games_per_minute"],3),"games/min",
                      "state ms",round(lane["counters"]["state_ns"]/1e6,3),flush=True)
                save(f"timing-{r+1}-{name}")
        def totals(runs):
            return dict(seconds=sum(x["seconds"] for x in runs), games=sum(x["games"] for x in runs),
                        search_ns=sum(x["work"]["search_ns"] for x in runs),
                        counters={k:sum(x["counters"][k] for x in runs) for k in inc.COUNTERS},
                        features={k:sum(x["features"][k] for x in runs) for k in COUNTERS})
        baseline=totals(state["lanes"]["p41"])
        state["comparison"]={}
        for name,runs in state["lanes"].items():
            t=totals(runs)
            f=t["features"]
            def ratio(k):
                return baseline["counters"][k]/t["counters"][k] if t["counters"][k] else None
            state["comparison"][name]=dict(
                all_action_traces_reports_and_work_equal=True,
                wall_speedup=baseline["seconds"]/t["seconds"], search_speedup=baseline["search_ns"]/t["search_ns"],
                state_encoding_speedup=ratio("state_ns"), forward_speedup=ratio("forward_ns"),
                games_per_minute=60*t["games"]/t["seconds"],
                state_share_of_search=t["counters"]["state_ns"]/t["search_ns"],
                hit_rates={**{k:f[k+"_hits"]/f[k+"_queries"] if f[k+"_queries"] else None for k in ("graph","node")},
                           "topology_only":f["topology_hits"]/f["graph_queries"] if f["graph_queries"] else None},
                totals=t)
        save("complete",status="complete")
        print(json.dumps(state["comparison"],indent=2),flush=True)
    except Exception as exc:
        save(state["phase"],status="failed",error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        if model:
            dll.cards_pooled_model_destroy(model)


def supervise(args):
    path=args.output/"summary.json"
    if path.exists():
        raise ValueError("Choose a fresh output directory")
    p37.write_json(path,dict(version=1,status="running",phase="starting"))
    env=dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS","1")
    env.setdefault("OMP_NUM_THREADS","1")
    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],env=env)
    try:
        code=proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        partial=p37.read_json(path)
        partial["status"]="timeout" if isinstance(exc,subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(path,partial)
        print(f"Stopped child; partial report saved: {path}",flush=True)
        return
    if code:
        partial=p37.read_json(path)
        if partial.get("status")=="running":
            partial.update(status="failed",worker_exit_code=code)
            p37.write_json(path,partial)
        raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--rosters",type=Path)
    parser.add_argument("--matchups",nargs="+",choices=["/".join(x) for x in p37.PAIRINGS],
                        default=["white/blue","blue/red","red/green"])
    parser.add_argument("--precision",type=int,choices=(0,1,2),default=2)
    parser.add_argument("--feature-modes",type=int,nargs="+",choices=tuple(NAMES),default=[0,1,2,3,4])
    parser.add_argument("--mode",type=int,choices=(1,4,6),default=4)
    for name,default in (("worlds",4),("iterations",128),("depth",12),("settlement",8),
                         ("turn-limit",16),("decision-limit",8000),("games-per-matchup",2),
                         ("seed",4201000000),("jobs",4),("repeats",2),
                         ("verify-boards",512),("timeout-seconds",240)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not (1<=args.worlds<=min(64,args.iterations) and args.iterations<=4096
            and 1<=args.depth<=64 and 0<=args.settlement<=64
            and 1<=args.turn_limit<=50 and 1<=args.decision_limit<=8000
            and 1<=args.games_per_matchup<=20 and 1<=args.jobs<=32 and 1<=args.repeats<=8
            and 1<=args.verify_boards<=100000 and args.timeout_seconds>=5
            and 0<=args.seed<2**32-100000 and 0 in args.feature_modes
            and len(set(args.feature_modes))==len(args.feature_modes) and len(args.feature_modes)>=2
            and len(set(args.matchups))==len(args.matchups)):
        parser.error("Invalid bounded experiment settings")
    (child if args.worker else supervise)(args)


if __name__=="__main__":
    main()
