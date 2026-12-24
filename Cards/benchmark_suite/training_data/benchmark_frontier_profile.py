"""Profile matched Frontier searches on deterministic, replayable pre-commit roots."""
import argparse
import ctypes as c
import json
import os
import time
from pathlib import Path

import benchmark_timed_search as bench

STAGES = "sampling image_copy determinize legal key lookup selection advance policy board entity relation action forward expansion backup undo cache_lookup known_step novel_step forced_step residual observe_view world_init".split()
U = c.c_uint64
I = c.c_int
P = c.c_void_p
Callback = c.CFUNCTYPE(None,P,P,I,I,I,I,I,I)
BOARD_ALLOCATION_SITES = "ability_rows deck_rows live_topology requirement_assessment bound_requirements".split()


class BoardAllocationWork(c.Structure):
    _fields_ = [("calls", U*len(BOARD_ALLOCATION_SITES)), ("bytes", U*len(BOARD_ALLOCATION_SITES))]



VIEW_STAGES = "observe_layout observe_layout_reused observe_public observe_private observe_journal".split()


NN_STAGES = "nn_workspace nn_semantic nn_entity nn_entity_pool nn_relation nn_requirement nn_relation_pool nn_global nn_stack_context nn_argument nn_argument_tree nn_action nn_value nn_policy".split()
CACHE_FIELDS = "menu_limit menu_charge menu_retained menu_normal menu_pass menu_denied menu_diagnostic_ns".split()


def work_type(stages, cache=False):
    class Work(c.Structure):
        _fields_ = [("ns", U*len(stages)), ("calls", U*len(stages)), ("loads", U*64),
                    ("tree_bytes", U), ("allocations",U*len(stages)), ("bytes",U*len(stages)),
                    ("inclusive",U*len(stages))] + ([(name, U) for name in CACHE_FIELDS] if cache else [])
    return Work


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
    parser.add_argument("--audit-only",action="store_true",help="Capture exact root inputs and predictions for parity")
    parser.add_argument("--audit-reference",type=Path,help="Require exact parity with this encoder-audit.json")
    parser.add_argument("--board-allocations",action="store_true",help="Attribute allocations in instrumented searches")
    parser.add_argument("--board-reuse",type=int,choices=range(5),help="Override the probe's feature-cache mode")
    parser.add_argument("--incremental",type=int,choices=range(4),help="Override incremental inference on the probe only")
    parser.add_argument("--verify-board-reuse",action="store_true",
                        help="Independently verify every feature-cache hit in the audit")
    parser.add_argument("--clock-ms",type=int,nargs="+",default=[25,100])
    parser.add_argument("--iterations",type=int,nargs="+",default=[128,512,2048])
    parser.add_argument("--cpu-mask",type=int,help="Pin this Windows benchmark process to a logical CPU")
    parser.add_argument("--menu-cache-mib",type=int,choices=range(1,257),metavar="1..256",
                        help="Override the Frontier logical menu budget (P59)")
    parser.add_argument("--timed-iterations",type=int,default=32768,choices=range(4,65537),
                        metavar="4..65536",help="Safety ceiling for timed searches")
    parser.add_argument("--max-roots",type=int,help="Replay only the first N frozen roots for a short screening run")
    parser.add_argument("--warmup",type=int,default=0,help="Unrecorded fixed trajectories per root before measurement")
    args=parser.parse_args()
    if args.cpu_mask:
        kernel = c.WinDLL("kernel32",use_last_error=True)
        kernel.GetCurrentProcess.restype=P
        kernel.SetProcessAffinityMask.argtypes=[P,c.c_size_t]
        kernel.SetProcessAffinityMask.restype=I
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),args.cpu_mask):
            raise c.WinError(c.get_last_error())
    if any(not 1<=clock<=5000 for clock in args.clock_ms):
        parser.error("Clock budgets must be in 1..5000 ms")
    if len(set(args.clock_ms))!=len(args.clock_ms) or len(set(args.iterations))!=len(args.iterations):
        parser.error("Duplicate budgets")
    if not args.iterations or any(not 4<=it<=65536 for it in args.iterations):
        parser.error("Fixed budgets must be in 4..65536")
    if args.warmup and not 4<=args.warmup<=65536:
        parser.error("Warmup must be zero or 4..65536 trajectories")
    if args.max_roots is not None and (not args.corpus or args.max_roots<1 or args.audit_only):
        parser.error("--max-roots requires a frozen corpus and a positive count, outside audit mode")
    reference_iterations=max(args.iterations)
    budgets=[(it,0) for it in args.iterations]+[(args.timed_iterations,ms) for ms in args.clock_ms]
    if args.verify_board_reuse and (not args.audit_only or args.board_reuse not in (1,3,4)):
        parser.error("--verify-board-reuse requires --audit-only and board mode 1, 3 or 4")
    if args.audit_reference and not args.audit_only:
        parser.error("--audit-reference requires --audit-only")
    if args.audit_only and not args.corpus:
        parser.error("--audit-only requires --corpus")
    args.output.mkdir(parents=True,exist_ok=False)
    args.precision,args.reuse,args.worlds,args.max_iterations,args.depth,args.settlement=2,1,4,32,12,8
    args.turn_limit,args.decision_limit,args.opening_iterations=50,8000,128
    os.environ["CARDS_INFORMATION_CACHE_LIGHT"]="1"
    os.environ.pop("CARDS_INFORMATION_CACHE_FAST",None)
    if args.menu_cache_mib is not None:
        os.environ["CARDS_FRONTIER_MENU_CACHE_MIB"]=str(args.menu_cache_mib)
    dll=bench.bind(str(args.library.resolve()))
    dll.cards_frontier_probe_size.argtypes=[]
    dll.cards_frontier_probe_size.restype=c.c_size_t
    stages = STAGES
    Work = work_type(stages)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = STAGES + VIEW_STAGES
        Work = work_type(stages)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = STAGES + VIEW_STAGES + NN_STAGES
        Work = work_type(stages, cache=True)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = STAGES + VIEW_STAGES + NN_STAGES + ['policy_inference', 'policy_workspace', 'policy_cache_lookup', 'policy_cache_input', 'policy_cache_action_input', 'policy_cache_hit', 'policy_cache_store', 'policy_chunk'] + ['policy_encoder_setup', 'policy_batch_view', 'policy_action_reset', 'policy_light_cache', 'policy_light_prefix'] + ['board_order', 'board_cards', 'board_players', 'board_links', 'board_stack', 'board_profiles', 'board_finalize', 'encoder_reset', 'encoder_indices'] + ['reset_entity_clear', 'reset_entity_flags', 'reset_relation_flags', 'reset_other', 'finalize_materialize', 'finalize_sparse_audit', 'finalize_mask_audit']
        Work = work_type(stages, cache=True)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = STAGES + VIEW_STAGES + NN_STAGES + ['policy_inference', 'policy_workspace', 'policy_cache_lookup', 'policy_cache_input', 'policy_cache_action_input', 'policy_cache_hit', 'policy_cache_store', 'policy_chunk'] + ['policy_encoder_setup', 'policy_batch_view', 'policy_action_reset', 'policy_light_cache', 'policy_light_prefix'] + ['board_order', 'board_cards', 'board_players', 'board_links', 'board_stack', 'board_profiles', 'board_finalize', 'encoder_reset', 'encoder_indices'] + ['reset_entity_clear', 'reset_entity_flags', 'reset_relation_flags', 'reset_other', 'finalize_materialize', 'finalize_sparse_audit', 'finalize_mask_audit'] + ['forward_state_setup', 'forward_cache_setup', 'forward_board_other', 'forward_action_other', 'forward_tree_setup', 'forward_tree_other', 'forward_output_setup']
        Work = work_type(stages, cache=True)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = STAGES + VIEW_STAGES + NN_STAGES + ['policy_inference', 'policy_workspace', 'policy_cache_lookup', 'policy_cache_input', 'policy_cache_action_input', 'policy_cache_hit', 'policy_cache_store', 'policy_chunk'] + ['policy_encoder_setup', 'policy_batch_view', 'policy_action_reset', 'policy_light_cache', 'policy_light_prefix'] + ['board_order', 'board_cards', 'board_players', 'board_links', 'board_stack', 'board_profiles', 'board_finalize', 'encoder_reset', 'encoder_indices'] + ['reset_entity_clear', 'reset_entity_flags', 'reset_relation_flags', 'reset_other', 'finalize_materialize', 'finalize_sparse_audit', 'finalize_mask_audit'] + ['forward_state_setup', 'forward_cache_setup', 'forward_board_other', 'forward_action_other', 'forward_tree_setup', 'forward_tree_other', 'forward_output_setup'] + ['forward_endpoint_setup', 'forward_context_scan', 'forward_context_config', 'forward_entity_config', 'forward_relation_config']
        Work = work_type(stages, cache=True)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        stages = stages + ['profiles_decks', 'profiles_graph_lookup', 'profiles_topology', 'profiles_opportunities', 'profiles_writeback']
        Work = work_type(stages, cache=True)
    if dll.cards_frontier_probe_size()!=c.sizeof(Work):
        raise RuntimeError("Frontier profiling ABI size differs")
    has_cache_metrics = hasattr(Work, "menu_limit")
    if not has_cache_metrics and (args.menu_cache_mib is not None or any(ms>1000 for ms in args.clock_ms)):
        raise RuntimeError("Capacity override and >1000 ms budgets require a P59 library")
    dll.cards_frontier_probe_install.argtypes=[Callback]
    dll.cards_frontier_probe_install.restype=None
    run=dll.cards_frontier_probe_run
    run.argtypes=[P,P,P,I,I,I,c.POINTER(Work),c.POINTER(bench.DepthWork),c.POINTER(U),c.POINTER(I),I]
    run.restype=I
    if args.board_allocations:
        tag = dll.cards_frontier_board_allocation_probe
        tag.argtypes = [c.POINTER(BoardAllocationWork),c.c_size_t]
        tag.restype = I
    handles=[bench.p44.load(dll,args) for _ in range(5)]
    rosters=json.loads(args.roster_summary.read_text())["rosters"]
    profile="infoset-cache-frontier"
    for m in handles:
        bench.p45.configure(dll,m,profile if m in handles[:2]+handles[4:] else bench.BASELINE)
    if args.board_reuse is not None:
        configure_board = dll.cards_native_model_configure_board_reuse
        configure_board.argtypes = [P,I,I,U]
        configure_board.restype = I
        verify = (1 << 64)-1 if args.verify_board_reuse else 0
        if not configure_board(handles[-1],args.board_reuse,int(args.verify_board_reuse),verify):
            raise RuntimeError("Board reuse mode rejected")
    get_config = dll.cards_native_model_inference_config
    get_config.argtypes = [P,c.POINTER(I),c.c_size_t]
    get_config.restype = I
    def inference_config():
        values = (I*5)()
        if not get_config(handles[-1],values,len(values)):
            raise RuntimeError("Inference config rejected")
        return list(values)
    original_inference = inference_config()
    if args.incremental is not None:
        setter = dll.cards_native_model_set_incremental
        setter.argtypes = [P,I,U,I]
        setter.restype = I
        if not setter(handles[-1],args.incremental,0,0):
            raise RuntimeError("Incremental mode rejected")
    actual_inference = inference_config()
    print("Probe inference config (precision, incremental, feature, incremental_measure, feature_measure):",
          original_inference, "->", actual_inference, flush=True)
    if args.incremental is not None and actual_inference[1] != args.incremental:
        raise RuntimeError("Incremental override not applied")
    catalog,rows,errors=[],[],[]
    audit = {}
    if args.audit_only:
        import audit_frontier_encoder
        audit_frontier_encoder.bind(dll)
    specs=[dict(lane="arena",pair_id=i,id=i,colors=colors.split("/"),seed=4289500011+i,starter=i%2,candidate_seat=0)
           for i,colors in enumerate(("white/blue","red/green","black/white","blue/red"))]
    traces={}
    selected={}
    if args.corpus:
        frozen=json.loads(args.corpus.read_text())
        if frozen["model_sha256"]!=bench.p37.digest(args.model) or frozen["rosters"]!=rosters:
            raise ValueError("Frozen driver model or rosters differ")
        specs,selected=frozen["specs"],frozen["roots"]
        if args.max_roots is not None:
            selected=dict(list(selected.items())[:args.max_roots])
            frozen=dict(frozen, roots=selected)
        traces={int(k):v for k,v in frozen["traces"].items()}
    try:
        for replay in ((True,) if args.corpus else (False,True)):
            for spec in specs:
                if replay and not any(k.startswith(f"{spec['id']}/") for k in selected):
                    print(f"Skip game {spec['id']}: no selected roots", flush=True)
                    continue
                game_started = time.perf_counter()
                print(f"Game {spec['id']} START replay={replay}", flush=True)
                index=0
                @Callback
                def observe(pos,config,turn,phase,decision,options,battlefield,stack):
                    nonlocal index
                    identity=f"{spec['id']}/{index}"
                    index+=1
                    if index == 1 or index % 25 == 0 or identity in selected:
                        print(f"Replay {identity} turn={turn} phase={phase} decision={decision} selected={identity in selected}", flush=True)
                    root=dict(id=identity,turn=turn,phase=phase,decision=decision,options=options,battlefield=battlefield,stack=stack)
                    if errors: return
                    try:
                        if not replay: catalog.append(root); return
                        if identity not in selected: return
                        if selected[identity]!=root: raise ValueError("Root metadata changed")
                        if args.audit_only:
                            audit[identity] = audit_frontier_encoder.capture(dll,handles[-1],pos,config)
                            return
                        if args.warmup:
                            m=handles[-1]
                            bench.p45.configure(dll,m,profile)
                            w,d,e,v=Work(),bench.DepthWork(),U(),(I*4096)()
                            print(f"Warmup {identity} START", flush=True)
                            n=run(pos,config,m,args.warmup,0,0,c.byref(w),c.byref(d),c.byref(e),v,len(v))
                            print(f"Warmup {identity} END", flush=True)
                            if n<=0: raise ValueError(f"Warmup rejected {identity}")
                        for iterations,ms in budgets:
                            pair=[]
                            for instrument in ((index%2,1-index%2) if not ms else (0,)):
                                m=handles[-1]
                                bench.p45.configure(dll,m,profile)
                                work,depth,elapsed,visits=Work(),bench.DepthWork(),U(),(I*4096)()
                                allocation = BoardAllocationWork() if args.board_allocations and instrument else None
                                if allocation is not None and not tag(c.byref(allocation),c.sizeof(allocation)):
                                    raise RuntimeError("Board allocation ABI size differs")
                                try:
                                    print(f"Probe {identity} START iterations={iterations} ms={ms} instrument={instrument}", flush=True)
                                    n=run(pos,config,m,iterations,ms,instrument,c.byref(work),c.byref(depth),c.byref(elapsed),visits,len(visits))
                                    print(f"Probe {identity} END ns={elapsed.value}", flush=True)
                                finally:
                                    if allocation is not None:
                                        tag(None,c.sizeof(allocation))
                                if n<=0: raise ValueError(f"Probe rejected {identity} {iterations} {ms}")
                                f=bench.p45.information_frontier_stats(dll,m)
                                v=list(visits[:n])
                                if not ms and f["trajectories"]!=iterations: raise ValueError("Incomplete fixed search")
                                if not sum(v): raise ValueError("Empty visit policy")
                                row=dict(root=identity,iterations=iterations,ms=ms,profiled=instrument,ns=elapsed.value,
                                         visits=v,frontier=f,depth={k:getattr(depth,k) for k in bench.DEPTH_FIELDS})
                                if has_cache_metrics:
                                    row["menu_cache"]={k:getattr(work,k) for k in CACHE_FIELDS}
                                    if not work.menu_limit or work.menu_charge>work.menu_limit:
                                        raise ValueError("Invalid menu cache charge")
                                    row["stop_reason"]=("cache" if depth.cache_limited_searches else
                                                        "trajectory_limit" if f["trajectories"]==iterations else
                                                        "deadline") if ms else "fixed"
                                    if not ms and work.menu_denied:
                                        raise ValueError("Fixed search exceeded the menu cache; increase capacity or reduce fixed budget")
                                if instrument:
                                    row.update(stages={k:[work.calls[i],work.ns[i],work.allocations[i],work.bytes[i],work.inclusive[i]] for i,k in enumerate(stages)},
                                               world_loads=list(work.loads[:4]),tree_vector_bytes=work.tree_bytes)
                                    if sum(work.ns)>elapsed.value or sum(work.loads)!=f["trajectories"]: raise ValueError("Invalid exclusive accounting")
                                if allocation is not None:
                                    row["board_allocations"]={name:[allocation.calls[i],allocation.bytes[i]]
                                                              for i,name in enumerate(BOARD_ALLOCATION_SITES)}
                                rows.append(row); pair.append((v,f))
                            if len(pair)==2 and pair[0]!=pair[1]: raise ValueError("Profiling changed fixed search")
                        bench.p37.write_json(args.output/"partial-searches.json", rows)
                        print(f"Root {identity} COMPLETE rows={len(rows)}", flush=True)
                    except Exception as exc: errors.append(exc)
                dll.cards_frontier_probe_install(observe)
                game=bench.run_game(dll,*handles[:2],rosters,spec,args,0,opening_models=handles[2:4])
                print(f"Game {spec['id']} END wall_seconds={time.perf_counter()-game_started:.3f}", flush=True)
                if errors: raise errors[0]
                if traces.setdefault(spec["id"],game["action_trace"])!=game["action_trace"]: raise ValueError("Replay diverged")
            if not replay:
                selected={r["id"]:r for r in select(catalog,48)}
                bench.p37.write_json(args.output/"corpus.json",dict(specs=specs,traces=traces,roots=selected,rosters=rosters,
                    model_sha256=bench.p37.digest(args.model),library_sha256=bench.p37.digest(args.library)))
        if args.corpus:
            bench.p37.write_json(args.output/"corpus.json", frozen)
        if args.audit_only:
            if audit.keys()!=selected.keys():
                raise ValueError("Missing encoder audits")
            bench.p37.write_json(args.output/"encoder-audit.json",audit)
            if args.verify_board_reuse:
                from benchmark_feature_cache import stats
                getter = dll.cards_native_model_feature_cache_stats
                getter.argtypes = [P,c.POINTER(U),c.c_size_t]
                getter.restype = I
                counts = stats(dll,handles[-1])
                expected = counts["node_hits"] if args.board_reuse == 3 else counts["graph_hits"]+counts["topology_hits"]
                exercised = counts["verified_boards"] > 0
                complete = counts["verified_boards"] == expected if args.board_reuse != 3 else exercised
                if not exercised or not complete or counts["verify_failures"]:
                    raise ValueError(f"Incomplete or failed board audit: {counts}")
                bench.p37.write_json(args.output/"board-audit.json",counts)
            if args.audit_reference:
                reference = json.loads(args.audit_reference.read_text())
                if audit.keys()!=reference.keys():
                    raise ValueError("Encoder audit schedules differ")
                for root, actual in audit.items():
                    different = [key for key, value in actual.items() if reference[root].get(key)!=value]
                    if different:
                        raise ValueError(f"{root}: encoder audit differs in {', '.join(different)}")
            return
        if len(rows)!=(2*len(args.iterations)+len(args.clock_ms))*len(selected): raise ValueError("Missing searches")
        bench.p37.write_json(args.output/"searches.json",rows)
        summary={}
        for it,ms in budgets:
            group=[r for r in rows if r["iterations"]==it and r["ms"]==ms]
            base=[r for r in group if not r["profiled"]]
            prof=[r for r in group if r["profiled"]]
            ns=sum(r["ns"] for r in base)
            def total(k): return sum(r["frontier"][k] for r in base)
            traj=total("trajectories")
            comparison=[next(r for r in rows if r["root"]==b["root"] and not r["profiled"] and not r["ms"] and r["iterations"]==reference_iterations) for b in base]
            tv=[sum(abs(x/sum(b["visits"])-y/sum(ref["visits"])) for x,y in zip(b["visits"],ref["visits"],strict=True))/2 for b,ref in zip(base,comparison)]
            out=dict(roots=len(base),nodes_s=total("expansions")*1e9/ns,new_nodes=total("expansions")/len(base),
                     known_visits=(total("node_visits")-total("expansions"))/traj,expansions_per_trajectory=total("expansions")/traj,
                     mean_steps=total("macro_steps")/traj,max_steps=max(r["frontier"]["max_steps"] for r in base),
                     **{f"mean_policy_tv_to_{reference_iterations}":sum(tv)/len(tv)})
            if has_cache_metrics:
                out["menu_cache"]={k:{"mean":sum(r["menu_cache"][k] for r in base)/len(base),
                                      "max":max(r["menu_cache"][k] for r in base)} for k in CACHE_FIELDS}
                out["stop_reasons"]={reason:sum(r["stop_reason"]==reason for r in base)
                                     for reason in ("cache","deadline","trajectory_limit","fixed")}
                out["mean_budget_utilization"]=ns/(len(base)*ms*1e6) if ms else None
            if prof:
                pns=sum(r["ns"] for r in prof)
                out["instrumented_to_plain"]=pns/ns
                out["mean_tree_vector_bytes"]=sum(r["tree_vector_bytes"] for r in prof)/len(prof)
                out["stages"]={}
                for k in stages:
                    calls=sum(r["stages"][k][0] for r in prof)
                    t=sum(r["stages"][k][1] for r in prof)
                    out["stages"][k]=dict(allocations=sum(r["stages"][k][2] for r in prof),allocated_bytes=sum(r["stages"][k][3] for r in prof),inclusive_ns=sum(r["stages"][k][4] for r in prof),calls=calls,ns=t,ns_per_call=t/calls if calls else None,ns_per_expansion=t/max(1,sum(r["frontier"]["expansions"] for r in prof)),percent=100*t/pns)
                if args.board_allocations:
                    out["board_allocations"]={name:[sum(r["board_allocations"][name][i] for r in prof)
                                                   for i in range(2)] for name in BOARD_ALLOCATION_SITES}
                out["unattributed_percent"]=100-sum(x["percent"] for x in out["stages"].values())
            summary[f"{it}/{ms}"]=out
        bench.p37.write_json(args.output/"summary.json",summary)
        bench.p37.write_json(args.output/"run.json",dict(library_sha256=bench.p37.digest(args.library),
            model_sha256=bench.p37.digest(args.model),script_sha256=bench.p37.digest(Path(__file__)),
            driver_iterations=args.max_iterations,opening_iterations=args.opening_iterations,worlds=args.worlds,
            depth=args.depth,settlement=args.settlement,precision=args.precision,reuse=args.reuse,profile=profile,
            cache_mode="light",board_reuse=args.board_reuse,cpu_mask=args.cpu_mask,
            original_inference=original_inference,actual_inference=inference_config(),
            incremental=args.incremental,
            menu_cache_mib=os.environ.get("CARDS_FRONTIER_MENU_CACHE_MIB"),warmup=args.warmup,status="complete"))
    finally:
        dll.cards_frontier_probe_install(Callback())
        for m in handles: dll.cards_pooled_model_destroy(m)


if __name__=="__main__":
    main()
