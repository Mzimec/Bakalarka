"""P38a/b screening: paired full/capped atomic roots, PUCT and two Gumbel widths."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from statistics import mean
import struct
from time import perf_counter_ns

import benchmark_bootstrap_teacher as p37
import benchmark_uct_world_allocation as p37b
import benchmark_uct_world_arena as arena

I, U = p37.I, p37.U
# Fixed non-neural driver; the native probe supplies the frozen model.
BACKEND, SELECTION, PREGAME = p37.UCT_UNIFORM_MANA, 0, 16
MODES = {"full-puct":1, "full-gumbel-k16":13, "full-gumbel-adaptive":14,
         "capped-puct":15, "capped-gumbel-k16":16, "capped-gumbel-adaptive":17}
REFERENCE = p37b.REFERENCE


class Lane(c.Structure):
    _fields_ = [("iterations",I),("stream",U),("worlds",I),("mode",I),("root_width",I)]


class Calibration(c.Structure):
    _fields_ = [("top_k",I),("world_aware",I),("q_scale",c.c_double),
                ("noise_scale",c.c_double),("visit_offset",c.c_double)]


class Failure(c.Structure):
    _fields_ = [(n,I) for n in ("kind","status","turn","phase","decision","viewer","actor",
        "root_id","root_turn","root_phase","root_decision","menu_size","neural_priors","neural_values")]


class NeuralProbe(c.Structure):
    _fields_ = [("sample",p37.Probe),("status",I),("failure",Failure)]


Observer=c.CFUNCTYPE(c.c_int,c.c_void_p,c.POINTER(NeuralProbe))


def bind(path, calibrated=False):
    dll=arena.bind(path)
    common=(c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,c.POINTER(p37.Report),
            arena.Observer,c.c_void_p)
    for name,args,restype in (
        ("cards_pooled_model_load",(c.c_char_p,),c.c_void_p),
        ("cards_pooled_model_destroy",(c.c_void_p,),None),
        ("cards_native_model_schema",(c.c_void_p,),I),
        ("cards_play_neural_root_probe",common+(c.c_void_p,I,c.POINTER(Lane),c.c_size_t,
            c.POINTER(I),c.c_size_t,Observer),I)):
        fn=getattr(dll,name)
        fn.argtypes,fn.restype=args,restype
    if calibrated:
        fn=dll.cards_play_neural_root_calibration_probe
        fn.argtypes=common+(c.c_void_p,I,c.POINTER(Lane),c.POINTER(Calibration),
            c.c_size_t,c.POINTER(I),c.c_size_t,Observer)
        fn.restype=I
    return dll


def label_lanes(budgets,modes,worlds,root_cap,reference):
    result=[dict(name=f"t{b}/{name}/{side}",iterations=b,stream=i,worlds=worlds,
                 mode=MODES[name],root_width=root_cap if name.startswith("capped-") else 0)
            for b in budgets for name in modes for i,side in enumerate(("a","b"))]
    return result+[dict(name=name,iterations=reference,stream=i+2,worlds=worlds,mode=1,root_width=0)
                   for i,name in enumerate(REFERENCE)]


def payload(probe,lanes):
    sample=probe.sample
    lane=lanes[sample.lane]
    common=dict(lane=lane["name"],root_id=sample.root_id,turn=sample.turn,phase=sample.phase,
        decision=sample.decision,actor=sample.actor,seed=sample.seed,elapsed_ns=sample.elapsed_ns,
        requested_iterations=sample.iterations,status=probe.status)
    if sample.iterations!=lane["iterations"]:
        raise ValueError("Unexpected requested budget")
    if probe.status:
        if probe.status not in (1,2) or bool(probe.failure.kind)!=(probe.status==2) or sample.row_count:
            raise ValueError("Invalid rejected probe")
        return dict(common,failure={n:getattr(probe.failure,n) for n,_ in Failure._fields_})
    if probe.failure.kind:
        raise ValueError("Successful row contains a neural failure")
    r=sample.result
    if sample.iterations!=lane["iterations"] or r.search.trajectories!=lane["iterations"]:
        raise ValueError("Unexpected neural probe budget")
    if not 1<=r.worlds<=lane["worlds"] or r.heuristic_priors or r.heuristic_values:
        raise ValueError("Invalid sampled worlds or heuristic fallback")
    if any(getattr(sample.rollouts,n) for n,_ in p37.Rollouts._fields_):
        raise ValueError("Neural probe executed rollouts")
    rows=[]
    for row in sample.rows[:sample.row_count]:
        if (row.visits<0 or row.selected not in (0,1) or not isfinite(row.prior)
                or row.prior<0 or not isfinite(row.mean_value) or abs(row.mean_value)>1.000001):
            raise ValueError("Invalid neural root row")
        rows.append(dict(key=list(row.key),policy_key=list(row.policy_key),visits=row.visits,
            selected=bool(row.selected),q=row.mean_value,prior=row.prior,plan=row.plan_fingerprint,
            world_fingerprint=row.world_fingerprint,decision_visits=row.decision_visits,
            decision_worlds=row.decision_worlds,noise=row.gumbel_noise))
        if "calibration" in lane:
            rows[-1].update(decision_q=row.decision_q,decision_scale=row.decision_scale,
                           decision_score=row.decision_score,log_prior=row.log_prior)
    if (len(rows)!=r.root_actions or not rows or len({tuple(x["key"]) for x in rows})!=len(rows)
            or sum(x["selected"] for x in rows)!=1 or not any(x["selected"] and x["visits"]>0 for x in rows)
            or sum(x["visits"]>0 for x in rows)!=r.covered_actions
            or sum(x["visits"] for x in rows)!=r.search.trajectories
            or len({x["world_fingerprint"] for x in rows})!=1):
        raise ValueError("Invalid complete atomic root accounting")
    return dict(common,worlds=r.worlds,world_fingerprint=rows[0]["world_fingerprint"],
        trajectories=r.search.trajectories,advances=r.search.advances,neural_priors=r.neural_priors,
        neural_values=r.neural_values,root_actions=r.root_actions,covered_actions=r.covered_actions,
        rows=rows)


def choose_roots(roots,total,wide,stride,seed):
    """Fixed count of regular roots plus deliberately wide roots, without replacement."""
    if not 0<=wide<=total:
        raise ValueError("Invalid root quotas")
    ordinary=p37.sample_indices(len(roots),total-wide,stride,seed) if total>wide else []
    # Seeded tie-breaking among equally wide positions. The selection uses
    # only driver menu width, never probe results or future outcomes.
    rng=random.Random(seed ^ 0x9FE47DA1)
    available=[i for i in range(len(roots)) if i not in ordinary]
    rng.shuffle(available)
    available.sort(key=lambda i:roots[i]["width"],reverse=True)
    broad=available[:wide]
    # If stride yielded fewer regular roots, fill using remaining positions.
    extra=[i for i in available if i not in broad][:max(0,total-len(ordinary)-len(broad))]
    return sorted(ordinary+broad+extra),set(broad+extra)


def run_match(dll,model,spec,identity,indices=()):
    game=p37.make_game(spec,identity["rosters"])
    agents=(p37.Agent*2)(*[p37.Agent(BACKEND,SELECTION,identity["worlds"],identity["driver_iterations"],
                                     identity["depth"],identity["settlement"],None) for _ in range(2)])
    report=p37.Report()
    trace,roots,labels,errors=sha256(),[],[],[]
    count=0

    @arena.Observer
    def decision(_,event):
        nonlocal count
        try:
            e=event.contents
            trace.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                     *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
            if e.trajectories and e.phase!=PREGAME:
                if e.trajectories!=identity["driver_iterations"] or any(
                        (e.heuristic_priors,e.heuristic_values,e.neural_priors,e.neural_values)):
                    raise ValueError("UCT driver budget or inference mismatch")
                roots.append(dict(root_id=count,turn=e.turn,phase=e.phase,decision=e.decision,actor=e.actor,
                                  width=e.options))
            count+=1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @Observer
    def observe(_,sample):
        try:
            labels.append(payload(sample.contents,identity["lanes"]))
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    args=(c.byref(game),agents,*identity["limits"],c.byref(report),decision,None)
    start=perf_counter_ns()
    if indices:
        lanes=(Lane*len(identity["lanes"]))(*[Lane(x["iterations"],x["stream"],x["worlds"],
            x["mode"],x["root_width"]) for x in identity["lanes"]])
        ix=(I*len(indices))(*indices)
        if identity.get("calibrated"):
            settings=(Calibration*len(lanes))(*[Calibration(**x["calibration"]) for x in identity["lanes"]])
            ok=dll.cards_play_neural_root_calibration_probe(*args,model,1,lanes,settings,
                len(lanes),ix,len(ix),observe)
        else:
            ok=dll.cards_play_neural_root_probe(*args,model,1,lanes,len(lanes),ix,len(ix),observe)
    else:
        ok=dll.cards_play_match(*args,0)
    elapsed=perf_counter_ns()-start
    if errors or not ok or report.status not in range(4):
        raise ValueError(f"Native driver/probe rejected: ok={ok}, status={report.status}, callback={errors}")
    result=p37.snapshot(report)
    if count!=sum(result["decisions"]):
        raise ValueError("Trace length mismatch")
    return dict(report=result,action_trace=trace.hexdigest(),roots=roots,labels=labels,elapsed_ns=elapsed)


def group_roots(game,identity):
    expected={l["name"]:l for l in identity["lanes"]}
    roots=defaultdict(dict)
    driver={r["root_id"]:r for r in game["roots"]}
    for row in game["labels"]:
        if row["lane"] not in expected or row["lane"] in roots[row["root_id"]]:
            raise ValueError("Duplicate or unknown probe lane")
        roots[row["root_id"]][row["lane"]]=row
    selected={game["roots"][i]["root_id"] for i in game["root_indices"]}
    if set(roots)!=selected:
        raise ValueError("Missing or unexpected sampled root")
    for rid,lanes in roots.items():
        if set(lanes)!=set(expected):
            raise ValueError("Incomplete paired root")
        streams=defaultdict(list)
        for name,label in lanes.items():
            meta=expected[name]
            if any(label[k]!=driver[rid][k] for k in ("turn","phase","decision","actor")):
                raise ValueError("Probe differs from live root context")
            if label["requested_iterations"]!=meta["iterations"]:
                raise ValueError("Probe budget mismatch")
            streams[meta["stream"]].append(label)
        all_full=[r for name,r in lanes.items() if not expected[name]["root_width"] and not r["status"]]
        for group in streams.values():
            if len({r["seed"] for r in group})!=1 or len({
                    (r["worlds"],r["world_fingerprint"]) for r in group if not r["status"]})>1:
                raise ValueError("Matched lanes disagree on admitted belief pool")
        if len({group[0]["seed"] for group in streams.values()})!=len(streams):
            raise ValueError("Independent streams collide")
        if not all_full:
            continue # no successful uncapped width to validate against
        full=all_full[0]["rows"]
        stable={tuple(r["key"]):(r["prior"],r["plan"]) for r in full}
        for name,label in lanes.items():
            if label["status"]:
                continue
            meta=expected[name]
            cap=meta["root_width"]
            order=sorted(full,key=lambda r:(-r["prior"],r["key"]))
            retained=order[:cap] if cap else order
            keys={tuple(r["key"]) for r in retained}
            mass=sum(r["prior"] for r in retained)
            actual={tuple(r["key"]):r for r in label["rows"]}
            if set(actual)!=keys:
                raise ValueError("Root prefilter did not retain the exact intended atomic menu")
            for key,r in actual.items():
                probability,plan=stable[key]
                target=probability/mass if cap and len(full)>cap else probability
                if r["plan"]!=plan or abs(r["prior"]-target)>1e-6:
                    raise ValueError("Matched prior or action identity differs")
            if meta["mode"] in (13,14,16,17):
                width=len(keys)
                settings=meta.get("calibration")
                top_k=settings["top_k"] if settings else (16 if meta["mode"] in (13,16) else 0)
                cycle=label["worlds"] if settings and settings["world_aware"] else 1
                k=min(width,meta["iterations"],top_k or width)
                def cost(n):
                    result=0
                    while n>1:
                        result+=n
                        n=(n+1)//2
                    return result
                while cost(k)*cycle>meta["iterations"]:
                    k-=1
                if label["covered_actions"]!=k:
                    raise ValueError("Gumbel sampled unexpected number of arms")
                if settings:
                    for row in label["rows"]:
                        n=row["decision_visits"]
                        if (not 0<=n<=row["visits"] or bool(n)!=bool(row["visits"])
                                or row["decision_worlds"]!=min(n,label["worlds"])):
                            raise ValueError("Invalid Gumbel elimination accounting")
                        if not n:
                            continue
                        if k>1 and n%cycle:
                            raise ValueError("Gumbel eliminated before a complete requested world cycle")
                        if (not all(isfinite(row[f]) for f in ("log_prior","noise","decision_q",
                                "decision_scale","decision_score"))
                                or abs(row["decision_q"])>1.000001):
                            raise ValueError("Nonfinite Gumbel elimination diagnostic")
                        if not settings["visit_offset"] and abs(row["decision_scale"]-settings["q_scale"])>1e-8:
                            raise ValueError("Unexpected Gumbel Q scale")
                        expected_score=(row["log_prior"]+settings["noise_scale"]*row["noise"]
                                        +row["decision_scale"]*row["decision_q"])
                        if abs(row["decision_score"]-expected_score)>1e-8:
                            raise ValueError("Unexpected Gumbel elimination score")
    return roots


def worker(task):
    library,identity,spec,output,model_path=task
    path=Path(output)
    if path.exists():
        data=p37.read_json(path)
        if data.get("spec")!=spec or data.get("control")!={"report":True,"action_trace":True,"roots":True}:
            raise ValueError("Invalid cached probe game")
        group_roots(data,identity)
        return data
    dll=bind(library,identity.get("calibrated",False))
    model=dll.cards_pooled_model_load(str(Path(model_path).resolve()).encode("utf-8"))
    if not model or dll.cards_native_model_schema(model)!=5:
        if model:
            dll.cards_pooled_model_destroy(model)
        raise ValueError("Expected a schema-5 frozen model")
    try:
        control=run_match(dll,model,spec,identity)
        indices,wide=choose_roots(control["roots"],identity["roots_per_game"],identity["wide_roots"],
                                  identity["stride"],spec["seed"])
        data=run_match(dll,model,spec,identity,indices) if indices else dict(control)
        equality={k:data[k]==control[k] for k in ("report","action_trace","roots")}
        if not all(equality.values()):
            raise ValueError("Probe changed committed driver match")
        data.update(spec=spec,control=equality,root_indices=indices,wide_indices=sorted(wide),
                    control_elapsed_ns=control["elapsed_ns"])
        group_roots(data,identity)
        p37.write_json(path,data)
        return data
    finally:
        dll.cards_pooled_model_destroy(model)


def summarize(games,identity):
    entries,deltas,work=defaultdict(list),defaultdict(list),defaultdict(Counter)
    roots=Counter()
    attempts=defaultdict(Counter)
    reject_contexts=Counter()
    for game in games:
        matchup="/".join(game["spec"]["colors"])
        gid=game["spec"]["id"]
        broad={game["roots"][i]["root_id"] for i in game["wide_indices"]}
        for rid,lanes in group_roots(game,identity).items():
            refs=[lanes[name] for name in REFERENCE]
            roots["sampled"]+=1
            roots["wide_selected"]+=rid in broad
            roots["complete"]+=all(not row["status"] for row in lanes.values())
            for name,r in lanes.items():
                cell="reference" if name in REFERENCE else name.rsplit("/",1)[0]
                attempts[cell]["attempted"]+=1
                attempts[cell]["ok" if not r["status"] else "neural_rejected" if r["status"]==2
                               else "search_rejected"]+=1
                if r["status"]:
                    f=r["failure"]
                    reject_contexts[(cell,r["status"],f["kind"],f["status"],f["phase"],f["decision"])]+=1
                    continue
                work[cell].update(probes=1,trajectories=r["trajectories"],advances=r["advances"],
                    elapsed_ns=r["elapsed_ns"],root_actions=r["root_actions"],covered_actions=r["covered_actions"],
                    neural_priors=r["neural_priors"],neural_values=r["neural_values"],admitted_worlds=r["worlds"])
                if identity.get("calibrated") and any(row["decision_worlds"]>=0 for row in r["rows"]):
                    sampled=[row for row in r["rows"] if row["decision_visits"]>0]
                    work[cell].update(decision_arms=len(sampled),
                        complete_world_arms=sum(row["decision_worlds"]==r["worlds"] for row in sampled),
                        decision_visits=sum(row["decision_visits"] for row in sampled))
            full=[r for name,r in lanes.items() if not r["status"] and
                  (name in REFERENCE or "/full-" in name)]
            if not full:
                roots["unknown_full_width"]+=1
                continue
            w=full[0]["root_actions"]
            roots["cap_binding"]+=w>identity["root_cap"]
            roots["wider_than_16"]+=w>16
            if w<2:
                roots["degenerate"]+=1
                continue
            if any(r["status"] for r in refs):
                roots["reference_rejected"]+=1
                continue
            roots["informative"]+=1
            groups=["all","cap-binding" if w>identity["root_cap"] else "cap-inactive",
                    "wide-selected" if rid in broad else "ordinary"]
            if w>16:
                groups.append("wider-than-16")
            if identity.get("calibrated"):
                groups += [f"width-over-{cap}" if w>cap else f"width-at-most-{cap}"
                           for cap in identity.get("width_strata",[])]
            dr={}
            times={}
            rows={"reference-repeatability":p37b.repeatability(*refs,identity["min_q_visits"])}
            for b in identity["budgets"]:
                for mode in identity["modes"]:
                    name=f"t{b}/{mode}"
                    candidates=[lanes[f"{name}/{side}"] for side in ("a","b")]
                    if any(r["status"] for r in candidates):
                        continue
                    dr[name]=p37b.directional_reference(candidates,refs,identity["min_q_visits"])
                    rows[name]=p37b.average_metrics(dr[name])
                    rows[name+"/repeatability"]=p37b.repeatability(*candidates,identity["min_q_visits"])
                    times[name]=mean(r["elapsed_ns"] for r in candidates)
            for group in groups:
                for name,row in rows.items():
                    entries[group+"/"+name].append((matchup,gid,row))
                for b in identity["budgets"]:
                    for mode in identity["modes"]:
                        a=f"t{b}/{mode}"
                        # Separate equal-menu scheduler effects and fixed-scheduler prefilter effects.
                        comparisons=[]
                        if "gumbel" in mode:
                            comparisons.append(f"t{b}/{mode.split('-')[0]}-puct")
                            if mode.endswith("adaptive"):
                                comparisons.append(f"t{b}/{mode.replace('adaptive','k16')}")
                        if mode.startswith("capped-"):
                            comparisons.append(f"t{b}/{mode.replace('capped-','full-',1)}")
                        if "contrasts" in identity:
                            comparisons=[f"t{b}/{other}" for candidate,other in identity["contrasts"]
                                         if candidate==mode]
                        for c0 in comparisons:
                            if a not in dr or c0 not in dr:
                                continue
                            d=p37b.paired_directional_delta(dr[a],dr[c0])
                            d["elapsed_ratio"]=times[a]/times[c0] if times[c0] else None
                            deltas[group+"/"+a+"-minus-"+c0].append((matchup,gid,d))
    def estimates(data,fields):
        return {name:{f:p37.clustered(rows,f) for f in fields} for name,rows in sorted(data.items())}
    costs={name:dict(w,mean_root_actions=w["root_actions"]/w["probes"],
                    mean_covered_actions=w["covered_actions"]/w["probes"],
                    coverage=w["covered_actions"]/w["root_actions"],
                    mean_elapsed_ms=w["elapsed_ns"]/w["probes"]/1e6)
           for name,w in sorted(work.items())}
    return dict(design={k:identity[k] for k in ("budgets","modes","worlds","root_cap","reference_iterations",
                    "driver_iterations","depth","settlement","roots_per_game","wide_roots","stride","seed")},
        games=len(games),driver_controls=sum(all(g["control"].values()) for g in games),
        library_sha256=identity["library_sha256"],model_sha256=identity["model_sha256"],roots=dict(roots),
        screening=dict(has_binding_cap=bool(roots["cap_binding"]),has_menu_over_16=bool(roots["wider_than_16"]),
            reference_informative_fraction=roots["informative"]/roots["sampled"] if roots["sampled"] else None,
            fully_supported_fraction=roots["complete"]/roots["sampled"] if roots["sampled"] else None),
        comparisons=estimates(entries,p37b.FIELDS),
        paired_deltas=estimates(deltas,(*p37b.DELTA,"q_gap_pair_support","rank_pair_support","elapsed_ratio")),
        work=costs,attempts={k:dict(v) for k,v in sorted(attempts.items())},
        rejection_contexts=[dict(cell=k[0],status=k[1],failure_kind=k[2],failure_status=k[3],
            failure_phase=k[4],failure_decision=k[5],count=n) for k,n in sorted(reject_contexts.items())],
        warnings=[
            "Full means every canonical atomic engine action except concede, not all macro combinations.",
            "Both cap variants use the same full atomic internal menus. Only the root is prefiltered.",
            "Adaptive Gumbel has no fixed K, but shrinks to the affordable sequential-halving width.",
            "Reference PUCT is an estimate, not ground truth; Q/rank comparisons have conditional support.",
            "Wide roots are deliberately oversampled by the driver raw menu width; these results do not estimate natural playing strength.",
            "Cap-binding and wider-than-16 strata may have small samples; report support before interpreting.",
            "Bootstrap clusters driver games within matchup; intervals are exploratory and not simultaneous.",
            "Rejected lanes emit no Q. A cell comparison needs both candidate and both reference streams; contrasts need both cells on the same root.",
            "Rejection rates are primary feasibility diagnostics. Conditional quality metrics may be biased by rejected roots.",
            "Probe work counts successful labels, including degenerate roots, not rejected or driver work. No model is trained."])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--games-per-matchup",type=p37.positive,default=2)
    p.add_argument("--budgets",type=p37.positive,nargs="+",default=[128,512])
    p.add_argument("--modes",nargs="+",choices=list(MODES),default=list(MODES))
    p.add_argument("--root-cap",type=p37.positive,default=16)
    p.add_argument("--reference-iterations",type=p37.positive,default=2048)
    p.add_argument("--worlds",type=p37.positive,default=4)
    p.add_argument("--driver-iterations",type=p37.positive,default=32)
    p.add_argument("--depth",type=p37.positive,default=12)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--turn-limit",type=p37.positive,default=50)
    p.add_argument("--decision-limit",type=p37.positive,default=8000)
    p.add_argument("--roots-per-game",type=p37.positive,default=4)
    p.add_argument("--wide-roots",type=int,default=2)
    p.add_argument("--stride",type=p37.positive,default=8)
    p.add_argument("--min-q-visits",type=p37.positive,default=8)
    p.add_argument("--seed",type=int,default=3500000000)
    p.add_argument("--jobs",type=p37.positive,default=4)
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (args.budgets==sorted(set(args.budgets)) and len(set(args.modes))==len(args.modes)
            and "full-puct" in args.modes and 2*len(args.budgets)*len(args.modes)+2<=32
            and 2<=args.root_cap<=64 and 0<=args.wide_roots<=args.roots_per_game
            and 1<=args.worlds<=min(64,args.driver_iterations,min(args.budgets))
            and max(args.budgets)<args.reference_iterations<=1000000
            and args.driver_iterations<=1000000 and 1<=args.depth<=128 and 0<=args.settlement<=64
            and 0<=args.seed<2**32-100000 and args.games_per_matchup<10000):
        p.error("Invalid budgets, mode grid (32 native lanes max), worlds or root quotas")
    dll=bind(args.library)
    identity=dict(version=1,library_sha256=p37.digest(args.library),model_sha256=p37.digest(args.model),
        script_sha256=p37.digest(__file__),p37_sha256=p37.digest(p37.__file__),
        p37b_sha256=p37.digest(p37b.__file__),arena_sha256=p37.digest(arena.__file__),
        pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,budgets=args.budgets,modes=args.modes,
        worlds=args.worlds,root_cap=args.root_cap,reference_iterations=args.reference_iterations,
        driver_iterations=args.driver_iterations,driver_backend="uct-uniform-mana",depth=args.depth,settlement=args.settlement,
        limits=[args.turn_limit,args.decision_limit],roots_per_game=args.roots_per_game,wide_roots=args.wide_roots,
        stride=args.stride,min_q_visits=args.min_q_visits,
        lanes=label_lanes(args.budgets,args.modes,args.worlds,args.root_cap,args.reference_iterations))
    manifest=args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    tasks=[(*t,str(args.model.resolve())) for t in p37.tasks(args,identity)]
    games=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            g=future.result()
            games.append(g)
            print(f"{i}/{len(tasks)} {g['spec']['colors']} {g['report']['status']} "
                  f"sampled={len(g['root_indices'])}",flush=True)
    result=summarize(sorted(games,key=lambda g:g["spec"]["id"]),identity)
    p37.write_json(args.output/"summary.json",result)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["roots"].get("informative"):
        print("No jointly supported reference roots; inspect rejection diagnostics before interpreting.",flush=True)


if __name__=="__main__":
    main()
