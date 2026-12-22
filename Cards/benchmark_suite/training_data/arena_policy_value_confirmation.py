"""P35: fresh matched confirmation of the P34 value repair and policy integration.

No training or model selection is performed here. Every lane uses the same
deal/starter schedule prefix, paired by swapping candidate and opponent seats.
Ranked value/full comparisons use the existing P34 DLL; strict lanes use its
fail-closed neutral candidate match API (mode 4, not a completed-Q target).
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import ctypes as c
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct
import sys
from time import perf_counter, process_time

import numpy as np

from benchmark_fitting import TOOLS, positive_int
from benchmark_value_path import DecisionTrace, DecisionObserver
from benchmark_leaf_distribution import report_identity
from arena_value_distillation import paired_games

PAIRINGS = tuple(combinations(("white","blue","black","red","green"),2))
MODELS = {"original":"original-student", "a":"p34a-roots-head", "b":"p34b-roots-leaves-head", "c":"p34c-roots-leaves-state"}
PHASES = ("value","policy","strict")
BACKENDS = {"value":58,"full":55,"strict-ranked":55,"strict-macro":55}
STRICT_MODES = {"strict-ranked":0,"strict-macro":4}
SCORED = {"candidate":1.0,"opponent":0.0,"draw":0.5}
CAPPED = {"turn_limit","decision_limit"}
FAIL_FIELDS = ("kind","status","turn","phase","decision","viewer","actor","root_id","root_turn",
               "root_phase","root_decision","menu_size","neural_priors","neural_values")


class NeuralFailure(c.Structure):
    _fields_ = [(name,c.c_int32) for name in FAIL_FIELDS]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def audit_export(source,candidate,parameters,state_layer):
    """Check actual .pv bytes against the original and the exported refit arrays.

    P34 starts from a CARDPV10 (Schema 5, stack-context) model. The only allowed
    byte intervals are ws/bs at the start (C only), and wv/bv before wtree.
    """
    base, fitted=source.read_bytes(),candidate.read_bytes()
    if len(base)!=len(fitted) or len(base)<28 or base[:28]!=fitted[:28]:
        raise ValueError("P34 export changed header or model size")
    magic,h,flags,schema,pooling,stack=struct.unpack("<8sIIIII",base[:28])
    if magic!=b"CARDPV10" or schema!=5 or not h or not stack:
        raise ValueError("Expected the P34 Schema 5 CARDPV10 export")
    keys={"wv","bv","ws","bs"} if state_layer else {"wv","bv"}
    with np.load(parameters,allow_pickle=False) as archive:
        if set(archive.files)!=keys:
            raise ValueError("Unexpected parameter delta keys")
        params={k:archive[k] for k in keys}
    if (params["wv"].shape!=(h,) or params["bv"].shape!=(1,)
            or any(not np.isfinite(a).all() for a in params.values())):
        raise ValueError("Invalid value parameter delta")
    def packed(*names):
        return b"".join(params[name].astype("<f8",copy=False).tobytes(order="C") for name in names)
    value=packed("wv","bv")
    value_start=len(base)-8*(h*h+h+1)
    intervals=[(value_start,value)]
    if state_layer:
        if params["ws"].shape!=(72+12*(h+1)+h+1,h) or params["bs"].shape!=(h,):
            raise ValueError("Invalid state parameter delta")
        intervals.append((28,packed("ws","bs")))
    cursor=0
    changed={}
    for start,payload in sorted(intervals):
        end=start+len(payload)
        if start<max(cursor,28) or end>len(base) or base[cursor:start]!=fitted[cursor:start]:
            raise ValueError("Bytes outside the permitted refit layers changed")
        if fitted[start:end]!=payload:
            raise ValueError("Export does not match the recorded refit parameters")
        changed[str(start)]=sum(x!=y for x,y in zip(base[start:end],fitted[start:end]))
        cursor=end
    if base[cursor:]!=fitted[cursor:]:
        raise ValueError("Bytes after the permitted refit layers changed")
    return dict(hidden=h,flags=flags,schema=schema,pooling=pooling,stack=stack,
                allowed_weights=sorted(keys),changed_bytes_by_offset=changed,non_refit_bytes_equal=True)


def make_lanes(value_pairs,policy_pairs,strict_pairs):
    result=[]
    def add(phase,name,candidate,opponent,cmode,omode,repeats):
        result.append(dict(phase=phase,name=name,candidate=candidate,opponent=opponent,
                           candidate_mode=cmode,opponent_mode=omode,repeats=repeats))
    for model in MODELS:
        add("value",f"value-{model}",model,"teacher","value","value",value_pairs)
    add("value","value-mirror","teacher","teacher","value","value",min(2,value_pairs))
    for model in ("original","a","c"):
        add("policy",f"full-{model}",model,"teacher","full","full",policy_pairs)
    for model in ("a","c","teacher"):
        add("policy",f"policy-{model}",model,"teacher","full","value",policy_pairs)
    for model in ("original","a","c"):
        add("strict",f"strict-macro-{model}",model,"teacher","strict-macro","strict-macro",strict_pairs)
    for model in ("a","c"):
        add("strict",f"strict-ranked-{model}",model,"teacher","strict-ranked","strict-macro",strict_pairs)
    return result


def make_specs(pairings,seed,repeats):
    if not 0<repeats<10000:
        raise ValueError("Pairs per matchup must be in [1,9999]")
    result=[dict(id=i,colors=list(colors),seed=game_seed,starter=starter,candidate_seat=seat)
            for i,(colors,game_seed,starter,seat) in enumerate(paired_games(pairings,seed,repeats))]
    if not all(0<=g["seed"]<2**32 for g in result):
        raise ValueError("Arena seed schedule exceeds uint32")
    return result


def verify_identity(args):
    fit=read_json(args.fit/"fit-summary.json")
    collection=fit["identity"]
    hashes={"original":collection["student_sha256"],"teacher":collection["teacher_sha256"]}
    paths={"original":args.model.resolve(),"teacher":args.teacher.resolve()}
    audits={}
    for key in ("a","b","c"):
        lane=fit["lanes"][MODELS[key]]
        paths[key]=(args.fit/lane["model"]).resolve()
        hashes[key]=lane["model_sha256"]
        audits[key]=audit_export(paths["original"],paths[key],
                         args.fit/f"{MODELS[key]}-parameters.npz",key=="c")
        if not set(lane["changed_weights"])<=set(audits[key]["allowed_weights"]):
            raise ValueError("Fit report contains forbidden changed weights")
    if digest(args.library)!=collection["library_sha256"]:
        raise ValueError("Use the exact P34 DLL, no native rebuild needed")
    if any(digest(paths[key])!=expected for key,expected in hashes.items()):
        raise ValueError("P35 model hashes do not match P34 artifacts")
    lanes=make_lanes(args.value_pairs,args.policy_pairs,args.strict_pairs)
    specs=make_specs(PAIRINGS,args.seed,max(l["repeats"] for l in lanes))
    forbidden=set().union(*(set(seeds) for seeds in collection["collection_seeds"].values()))
    if forbidden & {g["seed"] for g in specs}:
        raise ValueError("P35 seed overlaps P34 training, validation or arena")
    identity=dict(version=1,fit_sha256=digest(args.fit/"fit-summary.json"),
        library_sha256=collection["library_sha256"],models=hashes,weight_audits=audits,
        budget=collection["budget"],limits=collection["limits"],
        candidate_settings=collection["candidate_settings"],open_lists=collection["open_lists"],
        seed=args.seed,pairings=[list(pair) for pair in PAIRINGS],lanes=lanes,
        validation_mse={"original":fit["baseline"]["validation"]["balanced"]["mse"],
                        **{key:fit["lanes"][MODELS[key]]["validation"]["balanced"]["mse"] for key in ("a","b","c")}})
    return identity,paths


def bind_api(native):
    common=(c.POINTER(native._GameConfig),c.POINTER(native._Agent),c.c_int,c.c_int,
            c.POINTER(native._Report),DecisionObserver,c.c_void_p)
    ranked=native._library.cards_play_candidate_match
    ranked.argtypes=common+(c.c_int64,c.POINTER(native.CandidateSearchOptions))
    ranked.restype=c.c_int
    strict=native._library.cards_play_neutral_candidate_match
    strict.argtypes=common+(c.POINTER(native.CandidateSearchOptions),c.POINTER(c.c_int32),c.POINTER(NeuralFailure))
    strict.restype=c.c_int
    return ranked,strict


def play_one(native,handles,identity,lane,spec,api):
    candidate_seat=spec["candidate_seat"]
    modes=[lane["opponent_mode"]]*2
    models=[lane["opponent"]]*2
    modes[candidate_seat]=lane["candidate_mode"]
    models[candidate_seat]=lane["candidate"]
    agents=(native._Agent*2)(*[native._Agent(BACKENDS[modes[i]],3,*identity["budget"],handles[models[i]])
                              for i in (0,1)])
    options=(native.CandidateSearchOptions*2)(*[native.CandidateSearchOptions(*identity["candidate_settings"])
                                               for _ in range(2)])
    game=native.create_game(spec["colors"],spec["seed"],spec["starter"],identity["open_lists"])
    report,trace,failure=native._Report(),DecisionTrace(),NeuralFailure()
    common=(c.byref(game),agents,*identity["limits"],c.byref(report),trace.callback,None)
    started,cpu=perf_counter(),process_time()
    if all(mode in STRICT_MODES for mode in modes):
        seat_modes=(c.c_int32*2)(*[STRICT_MODES[mode] for mode in modes])
        ok=api[1](*common,options,seat_modes,c.byref(failure))
    elif not any(mode in STRICT_MODES for mode in modes):
        ok=api[0](*common,0,options)
    else:
        raise ValueError("Cannot mix strict and non-strict ABI modes")
    summary=trace.summary()
    error=None
    if not ok:
        outcome,error="invalid","Native match rejected arguments or execution"
    elif trace.count!=sum(report.decisions):
        outcome,error="invalid","Committed action trace count differs from report"
    elif failure.kind:
        outcome,error="neural_rejected","Strict neural inference rejected"
        if report.status!=4:
            outcome,error="invalid","Neural failure without aborted status"
    elif not 0<=report.status<=3:
        outcome,error="invalid",f"Unexpected native status {report.status}"
    elif any(s.get("heuristic_priors",0) or s.get("heuristic_values",0) for s in trace.work):
        outcome,error="invalid","Heuristic prior or value fallback in evaluation"
    elif any(modes[i]=="value" and trace.work[i].get("neural_priors",0) for i in (0,1)):
        outcome,error="invalid","Value-only seat evaluated neural priors"
    elif report.status==0:
        if report.lost_players not in (1,2):
            outcome,error="invalid","Invalid winner mask"
        else:
            outcome="candidate" if {1:1,2:0}[report.lost_players]==candidate_seat else "opponent"
    else:
        outcome={1:"draw",2:"turn_limit",3:"decision_limit"}[report.status]
    return dict(spec=spec,lane=lane["name"],outcome=outcome,error=error,
        failure={key:getattr(failure,key) for key in FAIL_FIELDS} if failure.kind else None,
        report=report_identity(report),trace=summary,wall_seconds=perf_counter()-started,
        cpu_seconds=process_time()-cpu)


_WORKER=None


def init_worker(library,paths,identity):
    global _WORKER
    sys.path.insert(0,str(TOOLS))
    import train_native as native
    if tuple(native.PAIRINGS)!=PAIRINGS:
        raise ValueError("Native deck-pairing order changed")
    native.initialize(Path(library),None,tuple(identity["budget"]),True,schema=5)
    handles={key:native.load_model(native._library,Path(path),(5,)) for key,path in paths.items()}
    _WORKER=(native,handles,identity,bind_api(native))


def worker(task):
    lane,spec=task
    native,handles,identity,api=_WORKER
    return play_one(native,handles,identity,lane,spec,api)


def pair_key(spec):
    return (tuple(spec["colors"]),spec["seed"],spec["starter"])


def pairs(games):
    result=defaultdict(dict)
    for g in games:
        key=pair_key(g["spec"])
        seat=g["spec"]["candidate_seat"]
        if seat not in (0,1) or seat in result[key]:
            raise ValueError("Duplicate or invalid seat in arena pair")
        result[key][seat]=g
    if not result or any(set(pair)!={0,1} for pair in result.values()):
        raise ValueError("Missing complete seat-swapped pair")
    return result


def stratified_ci(samples,seed=95):
    """Bootstrap complete seed-pairs within each fixed matchup."""
    if not samples:
        return None
    groups=defaultdict(list)
    for key,value in samples:
        groups[key[0]].append(value)
    rng=np.random.default_rng(seed)
    sums=np.zeros(10000)
    for colors in sorted(groups):
        x=np.asarray(groups[colors],dtype=np.float64)
        sums+=x[rng.integers(len(x),size=(len(sums),len(x)))].sum(axis=1)
    return list(map(float,np.quantile(sums/len(samples),[.025,.975])))


def bounds(outcome):
    if outcome in SCORED:
        return SCORED[outcome],SCORED[outcome]
    if outcome in CAPPED:
        return 0.,1.
    raise ValueError("Invalid result cannot be scored")


def summarize(games,lane):
    paired=pairs(games)
    counts=Counter(g["outcome"] for g in games)
    invalid=sum(n for kind,n in counts.items() if kind not in SCORED and kind not in CAPPED)
    work={"candidate":Counter(),"opponent":Counter()}
    for g in games:
        for i in (0,1):
            role="candidate" if i==g["spec"]["candidate_seat"] else "opponent"
            work[role].update(g["trace"]["neural_work"][i])
            for name in ("decisions","searches","trajectories","advances"):
                work[role][name]+=g["report"][name][i]
    contracts=[]
    for role,mode in (("candidate",lane["candidate_mode"]),("opponent",lane["opponent_mode"])):
        w=work[role]
        if not w["neural_values"]:
            contracts.append(f"{role}: no neural leaf evaluation")
        if mode=="value" and w["neural_priors"]:
            contracts.append(f"{role}: value-only has neural priors")
        if mode!="value" and not w["neural_priors"]:
            contracts.append(f"{role}: no neural policy evaluation")
        if w["heuristic_priors"] or w["heuristic_values"]:
            contracts.append(f"{role}: heuristic fallback")
    mirror=None
    if lane["candidate"]==lane["opponent"] and lane["candidate_mode"]==lane["opponent_mode"]:
        mirror=all(pair[0]["trace"]==pair[1]["trace"] and pair[0]["report"]==pair[1]["report"]
                   for pair in paired.values())
        if not mirror:
            contracts.append("Seat-swap identical-model mirror is not deterministic")
    valid=not invalid and not contracts
    complete=[]
    if valid:
        for key,pair in paired.items():
            outcomes=[g["outcome"] for g in pair.values()]
            if all(o in SCORED for o in outcomes):
                complete.append((key,sum(SCORED[o] for o in outcomes)/2))
        intervals=[bounds(g["outcome"]) for g in games]
        score_bounds=[float(np.mean(x)) for x in zip(*intervals)]
    else:
        score_bounds=None
    return dict(games=len(games),pairs=len(paired),outcomes=dict(counts),valid=valid,
        contract_errors=contracts,invalid_games=invalid,mirror_equal=mirror,
        caps=counts["turn_limit"]+counts["decision_limit"],completed_pairs=len(complete),
        complete_pair_score=float(np.mean([x for _,x in complete])) if complete else None,
        paired_bootstrap_95=stratified_ci(complete),score_bounds_all_games=score_bounds,
        win_fraction=counts["candidate"]/len(games) if valid else None,
        work={role:dict(w) for role,w in work.items()},
        cpu_seconds=sum(g["cpu_seconds"] for g in games),wall_seconds_sum=sum(g["wall_seconds"] for g in games),
        first_failures=[dict(spec=g["spec"],outcome=g["outcome"],error=g["error"],failure=g["failure"])
                        for g in games if g["outcome"] not in SCORED and g["outcome"] not in CAPPED][:10],
        matchup_outcomes={"/".join(colors):dict(Counter(g["outcome"] for g in games if tuple(g["spec"]["colors"])==colors))
                          for colors in sorted({tuple(g["spec"]["colors"]) for g in games})})


def matched_delta(left,right):
    """Left minus right; fixed deal/seat contexts; caps propagate bounds."""
    a,b=pairs(left),pairs(right)
    common=sorted(a.keys()&b.keys())
    if not common:
        raise ValueError("No matching arena pairs")
    complete,lower,upper=[],[],[]
    for key in common:
        values=[]
        for seat in (0,1):
            p,q=a[key][seat]["outcome"],b[key][seat]["outcome"]
            pl,pu=bounds(p)
            ql,qu=bounds(q)
            lower.append(pl-qu)
            upper.append(pu-ql)
            if p in SCORED and q in SCORED:
                values.append(SCORED[p]-SCORED[q])
        if len(values)==2:
            complete.append((key,sum(values)/2))
    return dict(matched_pairs=len(common),completed_pairs=len(complete),
        complete_pair_delta=float(np.mean([x for _,x in complete])) if complete else None,
        paired_delta_bootstrap_95=stratified_ci(complete),
        delta_bounds_all_matched_games=[float(np.mean(lower)),float(np.mean(upper))])


def comparison_plan():
    result=[]
    for phase in ("value","full","strict-macro"):
        for key in ("a","c"):
            result.append((f"{phase}-{key}-vs-original",f"{phase}-{key}",f"{phase}-original"))
        result.append((f"{phase}-c-vs-a",f"{phase}-c",f"{phase}-a"))
    result.extend((("value-b-vs-a","value-b","value-a"),
                   ("value-c-vs-b","value-c","value-b"),
                   ("value-b-vs-original","value-b","value-original")))
    for key in ("a","c"):
        result.append((f"policy-gain-{key}",f"policy-{key}",f"value-{key}"))
        result.append((f"strict-macro-gain-{key}",f"strict-macro-{key}",f"strict-ranked-{key}"))
    result.append(("teacher-policy-gain","policy-teacher","value-mirror"))
    return result


def game_path(output,lane,spec):
    return output/"games"/lane["name"]/f'{spec["id"]:05d}.json'


def load_game(path,lane,spec):
    g=read_json(path)
    if g["spec"]!=spec or g["lane"]!=lane["name"]:
        raise ValueError(f"Saved game does not match the locked schedule: {path}")
    return g


def write_summary(output,identity):
    all_games,results,pending={}, {}, []
    for lane in identity["lanes"]:
        specs=make_specs(PAIRINGS,identity["seed"],lane["repeats"])
        paths=[game_path(output,lane,spec) for spec in specs]
        if not all(path.exists() for path in paths):
            pending.append(dict(lane=lane["name"],done=sum(p.exists() for p in paths),expected=len(paths)))
            continue
        games=[load_game(path,lane,spec) for path,spec in zip(paths,specs)]
        all_games[lane["name"]]=games
        results[lane["name"]]=dict(config=lane,**summarize(games,lane))
    comparisons={}
    for name,left,right in comparison_plan():
        if left in results and right in results:
            if results[left]["valid"] and results[right]["valid"]:
                comparisons[name]=dict(left=left,right=right,**matched_delta(all_games[left],all_games[right]))
            else:
                comparisons[name]=dict(left=left,right=right,unavailable="Invalid lane or inference contract")
    write=dict(identity,lane_plan=identity["lanes"],lanes=results,pending=pending,comparisons=comparisons,notes=[
        "Fixed iteration budgets, not fixed wall-time. Work and CPU seconds are reported.",
        "Policy gain fixes the teacher to ranked value-only and changes the candidate from UCT value-only to policy-guided PUCT.",
        "Strict macro gain fixes the teacher to strict neural-macro. Both candidate modes use full PUCT.",
        "Strict mode 4 is PUCT inference with neural-macro proposals; completed-Q is a training target, not scored here.",
        "All complete-pair intervals are descriptive stratified bootstraps. Censored scores are bounded, never imputed.",
        "Identical-model teacher mirror is a deterministic implementation control; not an independent strength estimate.",
        "No arena results are used to refit a model. These seeds were not used for P34 collection or validation."])
    gates={}
    for key in ("a","c"):
        name=f"value-{key}-vs-original"
        comparison=comparisons.get(name)
        if comparison and "complete_pair_delta" in comparison:
            ci=comparison["paired_delta_bootstrap_95"]
            mirror=results.get("value-mirror")
            gates[name]=dict(positive_confirmed=(None if mirror is None else bool(
                mirror["valid"] and ci and ci[0]>0 and comparison["delta_bounds_all_matched_games"][0]>0)),
                interpretation="Valid teacher mirror, paired interval above zero and worst-case cap bound above zero.")
        elif comparison:
            gates[name]=dict(positive_confirmed=False,interpretation="Invalid lane")
    write["confirmation_gates"]=gates
    atomic_json(output/"p35-summary.json",write)
    return write


def run(args):
    identity,paths=verify_identity(args)
    output=args.output
    config=output/"p35-config.json"
    if config.exists():
        if read_json(config)!=identity:
            raise ValueError("Resume config changed; choose a fresh output directory")
    else:
        atomic_json(config,identity)
    selected=[lane for lane in identity["lanes"] if args.phase=="all" or lane["phase"]==args.phase]
    tasks=[]
    for lane in selected:
        specs=make_specs(PAIRINGS,identity["seed"],lane["repeats"])
        for spec in specs:
            path=game_path(output,lane,spec)
            if path.exists():
                load_game(path,lane,spec)
            else:
                tasks.append((lane,spec))
    print(f"{args.phase}: {len(tasks)} remaining matches; {args.workers} workers",flush=True)
    if tasks:
        kwargs=(str(args.library.resolve()),{k:str(v) for k,v in paths.items()},identity)
        if args.workers==1:
            init_worker(*kwargs)
            results=(worker(task) for task in tasks)
            for index,g in enumerate(results,1):
                lane=next(l for l in selected if l["name"]==g["lane"])
                atomic_json(game_path(output,lane,g["spec"]),g)
                if index%10==0 or g["error"] or index==len(tasks):
                    print(f'{index}/{len(tasks)} {g["lane"]}: {g["outcome"]}',flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=kwargs) as pool:
                remaining=iter(tasks)
                futures={}
                def submit_next():
                    task=next(remaining,None)
                    if task is not None:
                        futures[pool.submit(worker,task)]=task
                for _ in range(min(len(tasks),2*args.workers)):
                    submit_next()
                index=0
                while futures:
                    done,_=wait(futures,return_when=FIRST_COMPLETED)
                    for future in done:
                        lane,spec=futures.pop(future)
                        g=future.result()
                        if g["spec"]!=spec or g["lane"]!=lane["name"]:
                            raise RuntimeError("Worker returned the wrong match")
                        atomic_json(game_path(output,lane,spec),g)
                        index+=1
                        if index%10==0 or g["error"] or index==len(tasks):
                            print(f'{index}/{len(tasks)} {g["lane"]}: {g["outcome"]}',flush=True)
                        submit_next()
    summary=write_summary(output,identity)
    for name,lane in summary["lanes"].items():
        print(f'{name}: valid={lane["valid"]}, score={lane["complete_pair_score"]}, outcomes={lane["outcomes"]}',flush=True)
    print(output/"p35-summary.json",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("library","fit","model","teacher","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name,default in (("seed",4200001400),("value-pairs",10),("policy-pairs",4),("strict-pairs",2),("workers",4)):
        parser.add_argument(f"--{name}",type=positive_int,default=default)
    parser.add_argument("--phase",choices=(*PHASES,"all"),default="value")
    run(parser.parse_args())


if __name__=="__main__":
    main()
