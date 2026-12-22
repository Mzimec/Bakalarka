"""P44: compare same-input value reuse and internal policy scope in full games.

Screen same seeds at fixed trajectory budget, then optionally compare a chosen
candidate in a fresh paired arena. Fixed iterations (not a hard clock).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import traceback
from time import perf_counter, perf_counter_ns

import benchmark_training_reuse as reuse
import benchmark_uct_world_arena as arena
from benchmark_batched_inference import Options

p37 = reuse.p37
I, P = c.c_int32, c.c_void_p
NAMES = ("requests","hits","policy_hits","value_stores","policy_stores","verified","failures")
# depth = inclusive macro/atomic transition index, not branching-node depth
# scope applies to the internal atomic menu, before macro construction.
PROFILES = {
    "full": (-1,0,0),
    "value-memo": (-1,0,1),
    "joint-memo": (-1,0,2),
    "internal-16": (-1,16,0),
    "internal-8": (-1,8,0),
    "depth2-8": (2,8,0),
    "root-full": (0,0,0),
    "root-8": (0,8,0),
    "root-16": (0,16,0),
}


def bind(path):
    dll=reuse.bind(path)
    dll.cards_native_model_set_search_scope.argtypes=(P,I,I,I,I)
    dll.cards_native_model_set_search_scope.restype=I
    dll.cards_native_model_value_memo_stats.argtypes=(P,c.POINTER(c.c_uint64),c.c_size_t)
    dll.cards_native_model_value_memo_stats.restype=I
    return dll


def configure(dll,model,name,verify=False):
    depth,width,memo=PROFILES[name]
    if not dll.cards_native_model_set_search_scope(model,depth,width,memo,int(verify)):
        raise RuntimeError(f"Scope rejected: {name}")


def stats(dll,model):
    values=(c.c_uint64*len(NAMES))()
    if not dll.cards_native_model_value_memo_stats(model,values,len(values)):
        raise RuntimeError("Memo ABI mismatch")
    result=dict(zip(NAMES,values))
    result["hit_rate"]=result["hits"]/result["requests"] if result["requests"] else None
    return result


def load(dll,args):
    model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
    if not model or dll.cards_native_model_schema(model)!=5:
        if model: dll.cards_pooled_model_destroy(model)
        raise RuntimeError("Schema 5 required")
    try:
        if not dll.cards_native_model_set_mixed_projection(model,args.precision):
            raise RuntimeError("Precision rejected")
        reuse.configure(dll,model,args.reuse)
        return model
    except Exception:
        dll.cards_pooled_model_destroy(model)
        raise


def screen(dll,model,rosters,specs,args,state,save):
    order=list(args.profiles)
    if "full" not in order:
        raise ValueError("Full reference required")
    order.remove("full")
    order.insert(0,"full")
    ref=None
    def run(name,verify=False):
        configure(dll,model,name,verify)
        label=name+("-verified" if verify else "")
        save("screen-"+label,progress=[])
        def progress(r):
            state["progress"].append(r["spec"])
            print(label,len(state["progress"]),"/",len(specs),r["report"]["status"],flush=True)
            save("screen-"+label)
        result=reuse.lane(dll,model,specs,rosters,args,progress,
                            ref if PROFILES[name][:2]==(-1,0) else None)
        result["memo"]=stats(dll,model)
        result["scope"]=PROFILES[name]
        if result["memo"]["failures"]:
            raise RuntimeError("Memo verification failed")
        if verify and (not result["memo"]["hits"] or result["memo"]["verified"]!=result["memo"]["hits"]):
            raise RuntimeError("Memo audit was not exercised")
        if name.startswith("root-") and result["work"]["neural_priors"]>result["work"]["observed_roots"]:
            raise RuntimeError("Root-only policy evaluated internal menus")
        return result
    for name in order:
        result=run(name)
        if name=="full":
            ref=result["results"]
        state["screen"][name]=result
        save("screen-"+name)
    if "joint-memo" in order:
        state["verification"]=run("joint-memo",True)
        save("verified")
    reference=state["screen"]["full"]
    comparison={}
    for name,r in state["screen"].items():
        work=r["work"]; roots=work["observed_roots"]; m=r["memo"]
        if not roots: raise RuntimeError("No observed search roots; increase turn limit or games")
        comparison[name]=dict(attempts_per_minute=r["games_per_minute"],
            completed_games_per_minute=60*(r["statuses"]["win"]+r["statuses"]["draw"])/r["seconds"],
            wall_speedup=reference["seconds"]/r["seconds"],
            roots_per_second=roots/r["seconds"],policy_calls_per_root=work["neural_priors"]/roots,
            logical_values_per_root=work["neural_values"]/roots,
            physical_value_calls_per_root=((m["requests"]-m["hits"]) if PROFILES[name][2] else work["neural_values"])/roots,
            memo=m,statuses=r["statuses"])
    state["comparison"]=comparison
    print(json.dumps(comparison,indent=2),flush=True)


def arena_game(dll,model_a,model_b,rosters,spec,args,mirror=False,candidate_mirror=False):
    seat=spec["candidate_seat"]
    models=[model_b,model_b]
    budgets=[args.candidate_iterations if candidate_mirror else args.iterations]*2
    if not mirror:
        models[seat]=model_a
        budgets[seat]=args.candidate_iterations
    agents=(p37.Agent*2)(*[p37.Agent(55,3,args.worlds,b,args.depth,args.settlement,m)
                            for b,m in zip(budgets,models)])
    modes=(I*2)(4,4)
    options=(Options*2)(Options(0,0,1),Options(0,0,1))
    config=p37.make_game(spec,rosters)
    report,failure=p37.Report(),reuse.Failure()
    work=[dict.fromkeys((*arena.WORK,"neural_priors","neural_values"),0) for _ in range(2)]
    trace=sha256()
    errors=[]
    @arena.Observer
    def observe(_,ptr):
        try:
            e=ptr.contents
            if e.heuristic_priors or e.heuristic_values:
                raise RuntimeError("Unexpected heuristic fallback")
            w=work[e.actor]
            w["decisions"]+=1
            w["decision_elapsed_ns"]+=e.elapsed_ns
            if e.trajectories:
                if e.trajectories!=budgets[e.actor]:
                    raise RuntimeError("Unexpected trajectory budget")
                w["searches"]+=1
                w["search_elapsed_ns"]+=e.elapsed_ns
            for k in ("trajectories","advances","neural_priors","neural_values",*arena.HISTORY):
                w[k]+=getattr(e,k)
            trace.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                     *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
            return 1
        except Exception as exc:
            errors.append(str(exc)); return 0
    start=perf_counter_ns()
    ok=dll.cards_play_neutral_candidate_match(c.byref(config),agents,args.turn_limit,args.decision_limit,
        c.byref(report),observe,None,options,modes,c.byref(failure))
    if not ok or failure.kind or errors:
        raise RuntimeError(f"Arena rejected {spec}: {errors=} failure={failure.kind}/{failure.status}")
    result=p37.snapshot(report)
    for i,w in enumerate(work):
        if any(w[k]!=result[k][i] for k in ("decisions","searches","trajectories","advances")):
            raise RuntimeError("Native observer accounting differs")
        if not mirror and i==seat and args.candidate.startswith("root-") and w["neural_priors"]>w["searches"]:
            raise RuntimeError("Root-only policy evaluated internal menus")
    return dict(spec=spec,report=result,work=work,outcome=arena.outcome(result,seat),
                action_trace=trace.hexdigest(),seat_worlds=[args.worlds]*2,seat_iterations=budgets,
                iterations=budgets[0] if budgets[0]==budgets[1] else None,
                elapsed_ns=perf_counter_ns()-start)


def arena_run(dll,model,rosters,pairs,args,state,save):
    other=load(dll,args)
    try:
        configure(dll,model,args.candidate)
        configure(dll,other,"full")
        specs=arena.schedule(pairs,args.seed+10000000,args.arena_pairs,1)
        mirrors=[dict(x) for x in specs if x["lane"]=="mirror-opponent"]
        state["mirror"]=arena.mirror_summary([arena_game(dll,model,other,rosters,x,args,True) for x in mirrors])
        candidate_mirrors=[dict(x) for x in arena.schedule(pairs,args.seed+10000000,args.arena_pairs,1) if x["lane"]=="mirror-candidate"]
        state["candidate_mirror"]=arena.mirror_summary([arena_game(dll,model,model,rosters,x,args,True,True) for x in candidate_mirrors])
        configure(dll,model,args.candidate)  # reset mirror-only memo counters
        specs=[x for x in specs if x["lane"]=="arena"]
        save("arena",progress=[])
        results=[]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(arena_game,dll,model,other,rosters,x,args) for x in specs]
            for f in as_completed(futures):
                r=f.result(); results.append(r)
                state["progress"].append(r["spec"])
                print("arena",len(results),"/",len(specs),r["outcome"],flush=True)
                save("arena")
        state["arena_results"]=sorted(results,key=lambda r:r["spec"]["id"])
        state["arena"]=arena.arena_summary(results)
        state["arena"]["candidate_memo"]=stats(dll,model)
        state["arena"]["neural_work"]={role: {k:sum(r["work"][r["spec"]["candidate_seat"] if role=="candidate" else 1-r["spec"]["candidate_seat"]][k] for r in results) for k in ("neural_priors","neural_values")} for role in ("candidate","opponent")}
        print(json.dumps(state["arena"],indent=2),flush=True)
    finally:
        dll.cards_pooled_model_destroy(other)


def run(args):
    dll=model=None
    path=args.output/"summary.json"
    state=dict(version=1,status="running",phase="loading",screen={},library_sha256=p37.digest(args.library),
        model_sha256=p37.digest(args.model),budget=[args.worlds,args.iterations,args.depth,args.settlement],
        limits=[args.turn_limit,args.decision_limit],precision=args.precision,reuse=args.reuse,
        jobs=args.jobs,seed=args.seed,profiles=args.profiles,candidate=args.candidate,
        candidate_iterations=args.candidate_iterations,
        warnings=["Screen timings include training observer, not shard I/O. Caps are not wins.",
          "Memo matches exact packed fields, viewer and knowledge/history within one immutable sampled world.",
          "Joint memo does not move the final leaf or substitute the opponent's value.",
          "Scope limits atomic components, not guaranteed final compound width; mandatory combat choices may exceed cap.",
          "Depth counts transitions including forced actions; uniform atomic scores preserve compound weighting.",
          "Arena uses fixed iterations; unequal budgets are not inherently equal time."])
    def save(phase,**kw):
        state.update(phase=phase,**kw);p37.write_json(path,state)
    try:
        save("loading")
        dll=bind(args.library);model=load(dll,args)
        pairs=[tuple(p.split("/")) for p in args.matchups]
        rosters=p37.roster_ids(dll,args.rosters,sorted({c for p in pairs for c in p}))
        specs=[dict(colors=list(p),seed=args.seed+1000*i+j,starter=j%2)
                for i,p in enumerate(pairs) for j in range(args.games_per_matchup)]
        if args.phase in ("screen","all"):
            screen(dll,model,rosters,specs,args,state,save)
        if args.phase in ("arena","all"):
            arena_run(dll,model,rosters,pairs,args,state,save)
        save("complete",status="complete")
    except Exception as exc:
        save(state["phase"],status="failed",error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if model: dll.cards_pooled_model_destroy(model)


def supervise(args):
    path=args.output/"summary.json"
    if path.exists(): raise ValueError("Choose a fresh output directory")
    p37.write_json(path,dict(status="running",phase="starting"))
    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"])
    try:
        code=proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
        if proc.poll() is None: proc.kill()
        proc.wait()
        s=p37.read_json(path);s["status"]="timeout" if isinstance(exc,subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(path,s)
        raise SystemExit(124 if isinstance(exc,subprocess.TimeoutExpired) else 130)
    if code:
        s=p37.read_json(path)
        if s["status"]=="running": s.update(status="failed",worker_exit_code=code);p37.write_json(path,s)
        raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"): parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--rosters",type=Path)
    parser.add_argument("--matchups",nargs="+",choices=["/".join(x) for x in p37.PAIRINGS],
                        default=["/".join(x) for x in p37.PAIRINGS])
    parser.add_argument("--profiles",nargs="+",choices=tuple(PROFILES),
                        default=["full","value-memo","joint-memo","internal-8","depth2-8","root-full","root-8"])
    parser.add_argument("--phase",choices=("screen","arena","all"),default="screen")
    parser.add_argument("--candidate",choices=tuple(PROFILES),default="root-8")
    parser.add_argument("--precision",choices=(0,1,2),type=int,default=2)
    parser.add_argument("--reuse",choices=(0,1,2),type=int,default=1)
    for name,default in (("worlds",4),("iterations",128),("candidate-iterations",0),("depth",12),
        ("settlement",8),("turn-limit",100),("decision-limit",8000),("jobs",4),
        ("seed",4260000000),("games-per-matchup",1),("arena-pairs",3),("export-stride",8),("timeout-seconds",1800)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    args.candidate_iterations=args.candidate_iterations or args.iterations
    args.mode=11;args.root_noise=0.;args.move_temperature=0.;args.temperature_turns=0;args.tiered=False
    if not (1<=args.worlds<=min(64,args.iterations,args.candidate_iterations)
        and max(args.iterations,args.candidate_iterations)<=4096 and 1<=args.depth<=64
        and 0<=args.settlement<=64 and 1<=args.turn_limit<=100 and 1<=args.decision_limit<=8000
        and 1<=args.jobs<=32 and 1<=args.games_per_matchup<=20 and 1<=args.arena_pairs<=20
        and 0<=args.seed<2**32-12000000 and 1<=args.export_stride<=1024 and args.timeout_seconds>=5
        and len(set(args.matchups))==len(args.matchups) and len(set(args.profiles))==len(args.profiles)):
        parser.error("Invalid experiment settings")
    (run if args.worker else supervise)(args)


if __name__=="__main__":
    main()
