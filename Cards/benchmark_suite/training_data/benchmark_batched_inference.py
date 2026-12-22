"""P40: validate FP32 against dense native FP64, then measure live self-play.

No promotion or strength conclusion: precision can change search traces.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from pathlib import Path
from time import perf_counter
import json
from hashlib import sha256
import struct

import numpy as np
import batched_inference as fast
import benchmark_gumbel_full_menu as p38

p37,arena,I=p38.p37,p38.arena,p38.I


class Options(c.Structure):
    _fields_=[("root_random_width",I),("internal_random_width",I),("cache_menus",I)]


def bind(path):
    dll=p38.bind(path)
    fast.bind(dll)
    fn=dll.cards_play_neutral_candidate_match
    fn.argtypes=(c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,c.POINTER(p37.Report),
                 arena.Observer,c.c_void_p,c.POINTER(Options),c.POINTER(I),c.POINTER(p38.Failure))
    fn.restype=I
    return dll


def game(dll,model,spec,rosters,args,turn_limit):
    config=p37.make_game(spec,rosters)
    agents=(p37.Agent*2)(*[p37.Agent(55,3,args.worlds,args.iterations,args.depth,
                                    args.settlement,model) for _ in range(2)])
    options=(Options*2)(Options(0,0,1),Options(0,0,1))
    modes=(I*2)(args.mode,args.mode)
    report,failure=p37.Report(),p38.Failure()
    work=dict(searches=0,trajectories=0,advances=0,neural_priors=0,neural_values=0,search_ns=0)
    errors=[]
    trace=sha256()
    @arena.Observer
    def observe(_,ptr):
        e=ptr.contents
        trace.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                 *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
        if e.phase!=p38.PREGAME and (e.heuristic_priors or e.heuristic_values):
            errors.append("Unexpected non-neural fallback")
            return 0
        if e.trajectories:
            work["searches"]+=1
            work["search_ns"]+=e.elapsed_ns
        for k in ("trajectories","advances","neural_priors","neural_values"):
            work[k]+=getattr(e,k)
        return 1
    ok=dll.cards_play_neutral_candidate_match(c.byref(config),agents,turn_limit,args.decision_limit,
        c.byref(report),observe,None,options,modes,c.byref(failure))
    if not ok or failure.kind or errors or report.status not in range(4):
        raise RuntimeError(f"Native match rejected: {ok=} status={report.status} "
                           f"{errors=} failure={[(n,getattr(failure,n)) for n,_ in failure._fields_]}")
    return dict(spec=spec,report=p37.snapshot(report),work=work,action_trace=trace.hexdigest())


def lane(dll,model,specs,rosters,args,turn_limit,jobs):
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=list(pool.map(lambda spec:game(dll,model,spec,rosters,args,turn_limit),specs))
    elapsed=perf_counter()-start
    work={k:sum(r["work"][k] for r in results) for k in results[0]["work"]}
    return dict(seconds=elapsed,games=len(results),games_per_minute=60*len(results)/elapsed,
                trajectories_per_second=work["trajectories"]/elapsed,
                neural_evaluations_per_second=(work["neural_priors"]+work["neural_values"])/elapsed,
                work=work,results=results)


def run(args):
    dll=bind(args.library)
    rosters=p37.roster_ids(dll,args.rosters,sorted({col for pair in args.pairings for col in pair}))
    if args.device=="native":
        xp=None
        device="Native FP64"
    elif args.device=="cuda":
        import cupy as xp
        if not xp.cuda.runtime.getDeviceCount():
            raise RuntimeError("CUDA device not available")
        device=xp.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(device,bytes): device=device.decode()
    else:
        xp=np
        device="NumPy CPU FP32"
    model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
    if not model or dll.cards_native_model_schema(model)!=5:
        if model: dll.cards_pooled_model_destroy(model)
        raise ValueError("Expected a schema-5 model")
    specs=[dict(colors=list(pair),seed=args.seed+1000*i+j,starter=j%2)
           for i,pair in enumerate(args.pairings) for j in range(args.games_per_matchup)]
    try:
        if args.device=="native":
            baseline=lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
            report=dict(version=1,device=device,library_sha256=p37.digest(args.library),
                        model_sha256=p37.digest(args.model),native=baseline,
                        settings=dict(jobs=args.jobs,budget=[args.worlds,args.iterations,args.depth,args.settlement],
                                      limits=[args.turn_limit,args.decision_limit],mode=args.mode))
            p37.write_json(args.output/"summary.json",report)
            print("Native CPU:",baseline["games_per_minute"],"games/min",flush=True)
            return
        # Separate parity and GPU initialization from measured matches.
        with fast.Backend(dll,model,xp,args.max_batch,args.wait_us,args.tolerance) as backend:
            try:
                lane(dll,model,specs[:min(args.jobs,len(specs))],rosters,args,args.validation_turns,args.jobs)
            except Exception:
                print("\n".join(backend.errors))
                raise
            parity=backend.summary()
        if not parity["validation_requests"] or parity["policy_top1_agreement"] is None:
            raise RuntimeError("Validation did not exercise nontrivial policy menus")
        print("Parity:",json.dumps(parity),flush=True)
        baseline=lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
        print("Native CPU:",baseline["games_per_minute"],"games/min",flush=True)
        with fast.Backend(dll,model,xp,args.max_batch,args.wait_us) as backend:
            try:
                # Warm the persistent weights/allocator in this worker.
                lane(dll,model,specs[:1],rosters,args,args.validation_turns,1)
                backend.batches.clear()
                accelerated=lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
            except Exception:
                print("\n".join(backend.errors))
                raise
            accelerated["batching"]=backend.summary()
        if not accelerated["batching"]["requests"]:
            raise RuntimeError("External forward was not used")
        report=dict(version=1,device=device,library_sha256=p37.digest(args.library),
                    model_sha256=p37.digest(args.model),settings=dict(jobs=args.jobs,max_batch=args.max_batch,
                    wait_us=args.wait_us,budget=[args.worlds,args.iterations,args.depth,args.settlement],
                    limits=[args.turn_limit,args.decision_limit],mode=args.mode,tolerance=args.tolerance),
                    parity=parity,native=baseline,accelerated=accelerated,
                    wall_speedup=baseline["seconds"]/accelerated["seconds"],
                    trajectory_throughput_ratio=accelerated["trajectories_per_second"]/baseline["trajectories_per_second"],
                    warnings=["FP32 can change search trajectories. Do not equate game throughput with playing strength.",
                              "Dense export bypasses native sparse/deck projection caches; includes all packing/queue costs.",
                              "Validation compares the same dense inputs with the native FP64 reference."])
        p37.write_json(args.output/"summary.json",report)
        print(json.dumps({k:v for k,v in report.items() if k not in ("native","accelerated")},indent=2))
        print("Batching:",accelerated["batching"],flush=True)
    finally:
        dll.cards_pooled_model_destroy(model)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--device",choices=("numpy","cuda","native"),default="cuda")
    p.add_argument("--mode",type=int,choices=(1,4,6),default=4)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    for name,default in (("worlds",4),("iterations",128),("depth",12),("settlement",8),
                         ("games-per-matchup",1),("seed",3600000000),("jobs",8),
                         ("max-batch",32),("wait-us",100),("turn-limit",50),
                         ("validation-turns",8),("decision-limit",8000)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--tolerance",type=float,default=2e-4)
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (1<=args.worlds<=min(64,args.iterations) and 1<=args.jobs<=64
            and 1<=args.max_batch<=128 and 0<=args.wait_us<=100000 and args.games_per_matchup>=1
            and args.turn_limit>=1 and args.validation_turns>=1 and args.tolerance>0
            and args.depth>=1 and args.settlement>=0 and args.decision_limit>=1
            and 0<=args.seed<2**32-100000):
        p.error("Invalid experiment settings")
    run(args)


if __name__=="__main__":
    main()
