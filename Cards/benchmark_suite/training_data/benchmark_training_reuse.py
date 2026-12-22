"""P43: production inference reuse through the strict native training ABI.

Reference, projection-only, and combined caches use the same precision,
teacher, seed, budget and exploration. Hash training roots, exact labels,
public history and sampled dense feature exports before accepting timings.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter
import traceback

import benchmark_feature_cache as fc
from batched_inference import Batch
from benchmark_uct_world_arena import Event
from benchmark_gumbel_full_menu import Failure

p37 = fc.p37
I, D, P, Z = c.c_int32, c.c_double, c.c_void_p, c.c_size_t
History = (I * 16) * 2
HistoryObserver = c.CFUNCTYPE(I,P,P,P,c.POINTER(Event),c.POINTER(History),c.c_uint32)
FeatureVisitor = c.CFUNCTYPE(None,P,c.POINTER(Batch),c.POINTER(D),Z)
NAMES = ("uncached","projection","combined")
CONFIG = ("precision","projection_cache","feature_cache","projection_measure","feature_measure")
ROW_COLUMNS = dict(states=(), actions=("source","bundle"),
                   entities=("owner","bundle"), relations=("source","target"),
                   arguments=("owner","source","target","bundle","parent"))


class Root(c.Structure):
    _fields_ = [("action",p37.Action),("visits",I),("mean_value",D)]


class Completed(c.Structure):
    _fields_ = [("event",Event),("policy",c.POINTER(D))]


class Exploration(c.Structure):
    _fields_ = [("noise",D),("concentration",D),("temperature",D),("turns",I)]


def bind(path):
    dll=fc.bind(path)
    for name,args,result in (
        ("cards_native_model_configure_reuse",(P,I,I,c.c_uint64),I),
        ("cards_native_model_inference_config",(P,c.POINTER(c.c_int),Z),I),
        ("cards_completed_q_policy_offset",(),Z),
        ("cards_play_neutral_training_match",(c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,
         c.POINTER(p37.Report),HistoryObserver,P,c.POINTER(Exploration),I,I,I,c.POINTER(Failure)),I),
        ("cards_visit_entity_features_with_history",(P,P,P,c.POINTER(History),
         c.POINTER(p37.Action),Z,FeatureVisitor,P),I)):
        fn=getattr(dll,name)
        fn.argtypes,fn.restype=args,result
    if dll.cards_completed_q_policy_offset()!=Completed.policy.offset:
        raise RuntimeError("Completed-Q observer ABI mismatch")
    return dll


def config(dll,model):
    values=(c.c_int*len(CONFIG))()
    if not dll.cards_native_model_inference_config(model,values,len(values)):
        raise RuntimeError("Inference profile ABI mismatch")
    return dict(zip(CONFIG,values))


def configure(dll,model,level,measure=False,verify=0):
    if not dll.cards_native_model_configure_reuse(model,level,int(measure),verify):
        raise RuntimeError("Reuse profile rejected")
    expected=dict(projection_cache=2 if level else 0,feature_cache=2 if level==2 else 0,
                  projection_measure=int(measure),feature_measure=int(measure and level==2))
    actual=config(dll,model)
    if any(actual[k]!=v for k,v in expected.items()):
        raise RuntimeError(f"Unexpected effective profile {actual}")


def game(dll,model,spec,rosters,args):
    game_config=p37.make_game(spec,rosters)
    agents=(p37.Agent*2)(*[p37.Agent(55,3,args.worlds,args.iterations,args.depth,args.settlement,model)
                            for _ in range(2)])
    report,failure=p37.Report(),Failure()
    exploration=Exploration(args.root_noise,10.,args.move_temperature,args.temperature_turns)
    roots,features=sha256(),sha256()
    errors=[]
    work=dict(observed_roots=0,eligible_roots=0,exported_roots=0,policy_rows=0,
              neural_priors=0,neural_values=0)

    @FeatureVisitor
    def receive(_,ptr,_semantic,_hidden):
        try:
            batch=ptr.contents
            features.update(struct.pack("<QQ",batch.groups,batch.bundles))
            for name,columns in ROW_COLUMNS.items():
                rows=getattr(batch,name)
                features.update(struct.pack("<QQ",rows.count,rows.width))
                if not rows.count:
                    continue
                if not rows.values:
                    raise RuntimeError("Missing feature values")
                features.update(c.string_at(rows.values,rows.count*rows.width*c.sizeof(D)))
                for column in columns:
                    index=getattr(rows,column)
                    if not index:
                        raise RuntimeError(f"Missing index {name}/{column}")
                    features.update(c.string_at(index,rows.count*c.sizeof(c.c_int64)))
        except Exception as exc:
            errors.append(str(exc))

    @HistoryObserver
    def observe(_,position,knowledge,ptr,history,flags):
        try:
            e=ptr.contents
            count=e.root_statistics_count
            if count<2 or not e.root_statistics:
                raise RuntimeError("Missing training root")
            if e.heuristic_priors or e.heuristic_values:
                raise RuntimeError("Strict training used heuristic fallback")
            work["observed_roots"]+=1
            work["policy_rows"]+=count
            work["neural_priors"]+=e.neural_priors
            work["neural_values"]+=e.neural_values
            roots.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                     *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
            roots.update(struct.pack("<14iQI",e.trajectories,e.advances,e.nodes,e.covered_actions,
                e.root_actions,e.neural_priors,e.heuristic_priors,e.neural_values,e.heuristic_values,
                e.history_attempts,e.history_advances,e.history_worlds,e.history_candidates,
                e.history_draws,count,flags))
            roots.update(bytes([bool(history)]))
            roots.update(c.string_at(history,c.sizeof(History)) if history else bytes(c.sizeof(History)))
            rows=c.cast(e.root_statistics,c.POINTER(Root))
            for i in range(count):
                row=rows[i]
                q=row.mean_value if row.visits else 0.
                if row.visits<0 or not math.isfinite(q):
                    raise RuntimeError("Invalid training visit/Q target")
                roots.update(struct.pack("<7id",*(getattr(row.action,n) for n,_ in p37.Action._fields_),
                                         row.visits,q))
            if args.mode==11:
                policy=c.cast(ptr,c.POINTER(Completed)).contents.policy
                if not policy:
                    raise RuntimeError("Missing completed-Q targets")
                values=policy[:count]
                if not all(math.isfinite(x) and x>=0 for x in values) or abs(sum(values)-1)>1e-6:
                    raise RuntimeError("Invalid completed-Q target")
                roots.update(struct.pack(f"<{count}d",*values))
            # Same eligibility gate as train_native.py; deterministic stride
            # rather than reservoir sampling so independent lanes export the same roots.
            if count<=64 and e.covered_actions>=2:
                work["eligible_roots"]+=1
                if (work["eligible_roots"]-1)%args.export_stride==0:
                    actions=(p37.Action*count)(*(rows[i].action for i in range(count)))
                    if not dll.cards_visit_entity_features_with_history(
                            model,position,knowledge,history,actions,count,receive,None) or errors:
                        raise RuntimeError("Training feature export rejected")
                    work["exported_roots"]+=1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    ok=dll.cards_play_neutral_training_match(c.byref(game_config),agents,args.turn_limit,
            args.decision_limit,c.byref(report),observe,None,c.byref(exploration),
            int(args.tiered),1,args.mode,c.byref(failure))
    if not ok or errors or failure.kind or report.status not in range(4):
        raise RuntimeError(f"Strict training rejected {spec}: {ok=} status={report.status} "
                           f"{errors=} failure={[(n,getattr(failure,n)) for n,_ in failure._fields_]}")
    return dict(spec=spec,report=p37.snapshot(report),work=work,
                root_digest=roots.hexdigest(),feature_digest=features.hexdigest())


def signature(result):
    return result["spec"],result["report"],result["root_digest"],result["feature_digest"],result["work"]


def lane(dll,model,specs,rosters,args,on_progress=lambda _x:None,reference=None):
    results=[None]*len(specs)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures={pool.submit(game,dll,model,spec,rosters,args):i for i,spec in enumerate(specs)}
        for future in as_completed(futures):
            i=futures[future]
            result=future.result()
            if reference is not None and signature(result)!=signature(reference[i]):
                raise RuntimeError(f"Training regression at {specs[i]}")
            results[i]=result
            on_progress(result)
    seconds=perf_counter()-start
    work={k:sum(r["work"][k] for r in results) for k in results[0]["work"]}
    if not work["exported_roots"] or not work["neural_values"]:
        raise RuntimeError("Training workload did not exercise neural labels and exports")
    statuses={k:sum(r["report"]["status"]==k for r in results) for k in p37.STATUSES}
    return dict(results=results,seconds=seconds,games=len(results),work=work,statuses=statuses,
                games_per_minute=60*len(results)/seconds)


def run(args):
    dll=model=None
    path=args.output/"summary.json"
    state=dict(version=1,status="running",phase="loading",library_sha256=p37.digest(args.library),
               model_sha256=p37.digest(args.model),precision=args.precision,seed=args.seed,
               mode=args.mode,budget=[args.worlds,args.iterations,args.depth,args.settlement],
               limits=[args.turn_limit,args.decision_limit],jobs=args.jobs,export_stride=args.export_stride,
               exploration=[args.root_noise,10.,args.move_temperature,args.temperature_turns],
               tiered=args.tiered,lanes={},verification={},warning=(
                   "Timing includes training observer and sampled dense export, not Python reservoir or shard I/O. "
                   "Only observed training roots, labels and reports are compared, not every atomic move. "
                   "Capped games are not wins. Same-precision speed only."))
    def save(phase,**updates):
        state.update(phase=phase,**updates)
        p37.write_json(path,state)
    try:
        save("loading")
        dll=bind(args.library)
        model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
        if not model or dll.cards_native_model_schema(model)!=5:
            raise RuntimeError("Expected schema-5 model")
        state["loaded_profile"]=config(dll,model)
        expected=dict(zip(CONFIG,(args.precision,2,2,0,0)))
        if not args.allow_nondefault and state["loaded_profile"]!=expected:
            raise RuntimeError(f"Build did not load production profile {expected}: {state['loaded_profile']}")
        if not dll.cards_native_model_set_mixed_projection(model,args.precision):
            raise RuntimeError("Precision rejected")
        pairs=[tuple(p.split("/")) for p in args.matchups]
        rosters=p37.roster_ids(dll,args.rosters,sorted({c for pair in pairs for c in pair}))
        specs=[dict(colors=list(pair),seed=args.seed+1000*i+j,starter=j%2)
               for i,pair in enumerate(pairs) for j in range(args.games_per_matchup)]
        state["specs"]=specs
        reference=None
        def execute(label,level,measure=False,verify=0):
            configure(dll,model,level,measure,verify)
            save(label,progress=[])
            def progress(result):
                state["progress"].append(result["spec"])
                print(label,len(state["progress"]),"/",len(specs),
                      result["spec"],result["report"]["status"],flush=True)
                save(label)
            result=lane(dll,model,specs,rosters,args,progress,reference)
            result["profile"]=config(dll,model)
            result["projection_counters"]=fc.inc.stats(dll,model)
            result["feature_counters"]=fc.stats(dll,model)
            if not measure and (any(result["projection_counters"][k] for k in fc.inc.COUNTERS)
                 or any(result["feature_counters"][k] for k in fc.COUNTERS)):
                raise RuntimeError("Production lane unexpectedly collected global telemetry")
            return result
        # First establish a reference. Subsequent repeats rotate the order.
        for repeat in range(args.repeats):
            order=list(range(3))
            if repeat%2:
                order.reverse()
            for level in order:
                name=NAMES[level]
                result=execute(f"timing-{repeat+1}-{name}",level)
                if reference is None:
                    reference=result["results"]
                state["lanes"].setdefault(name,[]).append(result)
                print(name,round(result["games_per_minute"],3),"games/min",flush=True)
                save(state["phase"])
        verified=execute("verification-combined",2,True,args.verify_boards)
        p,f=verified["projection_counters"],verified["feature_counters"]
        state["verification"]=verified
        save("verification-combined")
        if (p["verified_boards"]<args.verify_boards or f["verified_boards"]<args.verify_boards
                or p["verify_failures"] or f["verify_failures"] or not p["entity_cross"]
                or not f["graph_hits"] or not f["node_hits"]):
            raise RuntimeError("Independent P41/P42 controls failed or unexercised")
        baseline=sum(x["seconds"] for x in state["lanes"]["uncached"])
        state["comparison"]={}
        for name,runs in state["lanes"].items():
            seconds=sum(r["seconds"] for r in runs)
            games=sum(r["games"] for r in runs)
            state["comparison"][name]=dict(wall_speedup=baseline/seconds,games_per_minute=60*games/seconds,
                complete_games_per_minute=60*sum(r["statuses"]["win"]+r["statuses"]["draw"] for r in runs)/seconds,
                observed_roots_per_second=sum(r["work"]["observed_roots"] for r in runs)/seconds)
        save("complete",status="complete",all_training_roots_labels_exports_reports_equal=True)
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
        raise SystemExit(124 if isinstance(exc,subprocess.TimeoutExpired) else 130)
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
                        default=["/".join(x) for x in p37.PAIRINGS])
    parser.add_argument("--precision",type=int,choices=(0,1,2),default=2)
    parser.add_argument("--mode",type=int,choices=(4,11),default=11)
    parser.add_argument("--allow-nondefault",action="store_true")
    parser.add_argument("--tiered",action="store_true")
    parser.add_argument("--root-noise",type=float,default=0.0)
    parser.add_argument("--move-temperature",type=float,default=0.0)
    for name,default in (("worlds",4),("iterations",128),("depth",12),("settlement",8),
                         ("turn-limit",100),("decision-limit",8000),("games-per-matchup",2),
                         ("seed",4250000000),("jobs",4),("repeats",1),("temperature-turns",0),
                         ("export-stride",8),("verify-boards",512),("timeout-seconds",600)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not (1<=args.worlds<=min(64,args.iterations) and args.iterations<=4096
            and 1<=args.depth<=64 and 0<=args.settlement<=64
            and 1<=args.turn_limit<=100 and 1<=args.decision_limit<=8000
            and 1<=args.games_per_matchup<=20 and 1<=args.jobs<=32 and 1<=args.repeats<=8
            and 1<=args.verify_boards<=100000 and args.timeout_seconds>=5
            and 0<=args.seed<2**32-100000 and 1<=args.export_stride<=1024
            and 0<=args.root_noise<=1 and 0<=args.move_temperature<=10
            and 0<=args.temperature_turns<=100 and len(set(args.matchups))==len(args.matchups)
            and (not args.tiered or (args.iterations==256 and args.worlds<=8))):
        parser.error("Invalid bounded experiment settings")
    (run if args.worker else supervise)(args)


if __name__=="__main__":
    main()
