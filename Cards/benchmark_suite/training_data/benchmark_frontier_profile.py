"""Profile matched Frontier searches on deterministic, replayable pre-commit roots."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path

import benchmark_timed_search as bench

STAGES = "sampling image_copy determinize legal key lookup selection advance policy board entity relation action forward expansion backup undo cache_lookup known_step novel_step forced_step residual observe_view world_init".split()
U = c.c_uint64
I = c.c_int
P = c.c_void_p
Callback = c.CFUNCTYPE(None,P,P,I,I,I,I,I,I)


class Work(c.Structure):
    _fields_ = [("ns", U*len(STAGES)), ("calls", U*len(STAGES)), ("loads", U*64), ("tree_bytes", U), ("allocations",U*len(STAGES)), ("bytes",U*len(STAGES)), ("inclusive",U*len(STAGES))]


def select(catalog, count):
    # Round-robin across phase of game and decision context. Alternate the
    # extremes of battlefield/menu complexity within each stratum.
    groups = {}
    for r in catalog:
        group = (min(2,(r["turn"]-1)//5), r["decision"], r["phase"] in (4,13), bool(r["stack"]))
        groups.setdefault(group,[]).append(r)
    for group in groups.values():
        group.sort(key=lambda r:(r["options"],r["battlefield"],r["id"]))
    selected = []
    while len(selected)<count and any(groups.values()):
        for group in groups.values():
            if group:
                selected.append(group.pop(-1 if len(selected)//len(groups)%2==0 else 0))
            if len(selected)==count:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path("Cards/artifacts/fitting/p13b-neural-pregame/pregame-untrained.pv"))
    parser.add_argument("--roster-summary",type=Path,default=Path("Cards/artifacts/fitting/p48-opening-control/summary.json"))
    parser.add_argument("--corpus",type=Path,help="Replay the exact roots from an existing corpus.json")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    args.precision,args.reuse,args.worlds,args.max_iterations,args.depth,args.settlement=2,1,4,32,12,8
    args.turn_limit,args.decision_limit,args.opening_iterations=50,8000,128
    os.environ["CARDS_INFORMATION_CACHE_LIGHT"]="1"
    os.environ.pop("CARDS_INFORMATION_CACHE_FAST",None)
    dll=bench.bind(str(args.library.resolve()))
    dll.cards_frontier_probe_size.argtypes=[]
    dll.cards_frontier_probe_size.restype=c.c_size_t
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        raise RuntimeError("Frontier profiling ABI size differs")
    dll.cards_frontier_probe_install.argtypes=[Callback]
    dll.cards_frontier_probe_install.restype=None
    run=dll.cards_frontier_probe_run
    run.argtypes=[P,P,P,I,I,I,c.POINTER(Work),c.POINTER(bench.DepthWork),c.POINTER(U),c.POINTER(I),I]
    run.restype=I
    handles=[bench.p44.load(dll,args) for _ in range(5)]
    rosters=json.loads(args.roster_summary.read_text())["rosters"]
    profile="infoset-cache-frontier"
    for m in handles:
        bench.p45.configure(dll,m,profile if m in handles[:2]+handles[4:] else bench.BASELINE)
    catalog,rows,errors=[],[],[]
    specs=[dict(lane="arena",pair_id=i,id=i,colors=colors.split("/"),seed=4289500011+i,starter=i%2,candidate_seat=0)
           for i,colors in enumerate(("white/blue","red/green","black/white","blue/red"))]
    traces={}
    selected={}
    if args.corpus:
        frozen=json.loads(args.corpus.read_text())
        if frozen["model_sha256"]!=bench.p37.digest(args.model) or frozen["rosters"]!=rosters:
            raise ValueError("Frozen driver model or rosters differ")
        specs,selected=frozen["specs"],frozen["roots"]
        traces={int(k):v for k,v in frozen["traces"].items()}
    try:
        for replay in ((True,) if args.corpus else (False,True)):
            for spec in specs:
                index=0
                @Callback
                def observe(pos,config,turn,phase,decision,options,battlefield,stack):
                    nonlocal index
                    identity=f"{spec['id']}/{index}"
                    index+=1
                    root=dict(id=identity,turn=turn,phase=phase,decision=decision,options=options,battlefield=battlefield,stack=stack)
                    if errors: return
                    try:
                        if not replay: catalog.append(root); return
                        if identity not in selected: return
                        if selected[identity]!=root: raise ValueError("Root metadata changed")
                        for iterations,ms in ((128,0),(512,0),(2048,0),(32768,25),(32768,100)):
                            pair=[]
                            for instrument in ((index%2,1-index%2) if not ms else (0,)):
                                m=handles[-1]
                                bench.p45.configure(dll,m,profile)
                                work,depth,elapsed,visits=Work(),bench.DepthWork(),U(),(I*4096)()
                                n=run(pos,config,m,iterations,ms,instrument,c.byref(work),c.byref(depth),c.byref(elapsed),visits,len(visits))
                                if n<=0: raise ValueError(f"Probe rejected {identity} {iterations} {ms}")
                                f=bench.p45.information_frontier_stats(dll,m)
                                v=list(visits[:n])
                                if not ms and f["trajectories"]!=iterations: raise ValueError("Incomplete fixed search")
                                if not sum(v): raise ValueError("Empty visit policy")
                                row=dict(root=identity,iterations=iterations,ms=ms,profiled=instrument,ns=elapsed.value,
                                         visits=v,frontier=f,depth={k:getattr(depth,k) for k in bench.DEPTH_FIELDS})
                                if instrument:
                                    row.update(stages={k:[work.calls[i],work.ns[i],work.allocations[i],work.bytes[i],work.inclusive[i]] for i,k in enumerate(STAGES)},
                                               world_loads=list(work.loads[:4]),tree_vector_bytes=work.tree_bytes)
                                    if sum(work.ns)>elapsed.value or sum(work.loads)!=f["trajectories"]: raise ValueError("Invalid exclusive accounting")
                                rows.append(row); pair.append((v,f))
                            if len(pair)==2 and pair[0]!=pair[1]: raise ValueError("Profiling changed fixed search")
                    except Exception as exc: errors.append(exc)
                dll.cards_frontier_probe_install(observe)
                game=bench.run_game(dll,*handles[:2],rosters,spec,args,0,opening_models=handles[2:4])
                if errors: raise errors[0]
                if traces.setdefault(spec["id"],game["action_trace"])!=game["action_trace"]: raise ValueError("Replay diverged")
            if not replay:
                selected={r["id"]:r for r in select(catalog,48)}
                bench.p37.write_json(args.output/"corpus.json",dict(specs=specs,traces=traces,roots=selected,rosters=rosters,
                    model_sha256=bench.p37.digest(args.model),library_sha256=bench.p37.digest(args.library)))
        if args.corpus:
            bench.p37.write_json(args.output/"corpus.json", frozen)
        if len(rows)!=8*len(selected): raise ValueError("Missing searches")
        bench.p37.write_json(args.output/"searches.json",rows)
        summary={}
        for it,ms in ((128,0),(512,0),(2048,0),(32768,25),(32768,100)):
            group=[r for r in rows if r["iterations"]==it and r["ms"]==ms]
            base=[r for r in group if not r["profiled"]]
            prof=[r for r in group if r["profiled"]]
            ns=sum(r["ns"] for r in base)
            def total(k): return sum(r["frontier"][k] for r in base)
            traj=total("trajectories")
            comparison=[next(r for r in rows if r["root"]==b["root"] and not r["profiled"] and r["iterations"]==2048) for b in base]
            tv=[sum(abs(x/sum(b["visits"])-y/sum(ref["visits"])) for x,y in zip(b["visits"],ref["visits"],strict=True))/2 for b,ref in zip(base,comparison)]
            out=dict(roots=len(base),nodes_s=total("expansions")*1e9/ns,new_nodes=total("expansions")/len(base),
                     known_visits=(total("node_visits")-total("expansions"))/traj,expansions_per_trajectory=total("expansions")/traj,
                     mean_steps=total("macro_steps")/traj,max_steps=max(r["frontier"]["max_steps"] for r in base),
                     mean_policy_tv_to_2048=sum(tv)/len(tv))
            if prof:
                pns=sum(r["ns"] for r in prof)
                out["instrumented_to_plain"]=pns/ns
                out["mean_tree_vector_bytes"]=sum(r["tree_vector_bytes"] for r in prof)/len(prof)
                out["stages"]={}
                for k in STAGES:
                    calls=sum(r["stages"][k][0] for r in prof)
                    t=sum(r["stages"][k][1] for r in prof)
                    out["stages"][k]=dict(allocations=sum(r["stages"][k][2] for r in prof),allocated_bytes=sum(r["stages"][k][3] for r in prof),inclusive_ns=sum(r["stages"][k][4] for r in prof),calls=calls,ns=t,ns_per_call=t/calls if calls else None,percent=100*t/pns)
                out["unattributed_percent"]=100-sum(x["percent"] for x in out["stages"].values())
            summary[f"{it}/{ms}"]=out
        bench.p37.write_json(args.output/"summary.json",summary)
        bench.p37.write_json(args.output/"run.json",dict(library_sha256=bench.p37.digest(args.library),
            model_sha256=bench.p37.digest(args.model),script_sha256=bench.p37.digest(Path(__file__)),
            driver_iterations=args.max_iterations,opening_iterations=args.opening_iterations,worlds=args.worlds,
            depth=args.depth,settlement=args.settlement,precision=args.precision,reuse=args.reuse,profile=profile,
            cache_mode="light",status="complete"))
    finally:
        dll.cards_frontier_probe_install(Callback())
        for m in handles: dll.cards_pooled_model_destroy(m)


if __name__=="__main__":
    main()
