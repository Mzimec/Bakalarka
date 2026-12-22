"""Measure menu width and cost on matched live roots, without changing the driver."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import random
from statistics import mean, median
import struct
from time import perf_counter_ns

import benchmark_gumbel_full_menu as base

p37, arena = base.p37, base.arena
I, L = p37.I, p37.L
U64 = c.c_uint64
TEACHER = "f606bf5cc6d84ddcb54b021d2795605da34b1387e50f9ee5e3601f5ebc4bcae0"
BUCKETS = ("0-1", "2-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129+")
STAGES = "atomic combat ranking requests mana filtering policy value apply rollback sampling tree".split()
COUNTERS = ("state_encoding_ns action_encoding_ns forward_ns encoded_actions proposals scored_proposals "
            "random_attempts combat_plans request_plans mana_plans discarded_candidates node_visits "
            "internal_menus repeated_internal_menus cache_hits cache_misses cached_priors cache_entries "
            "cache_payload_bytes trajectory_fingerprint").split()
DECISIONS = ("priority attackers blockers combat_damage discard starter mulligan bottom trigger_order scry "
             "optional_effect trigger_target choose_move replacement replacement_order replacement_acceptance "
             "damage_order spell_target entry_copy entry_attachment").split()


class Stage(c.Structure):
    _fields_ = [("calls", U64), ("wall_ns", U64)]


class Menu(c.Structure):
    _fields_ = [("menus", U64), ("candidates", U64)]


class Work(c.Structure):
    _fields_ = ([(n, Stage) for n in STAGES] + [(n, U64) for n in COUNTERS]
                + [("by_request", Menu*20), ("by_depth", Menu*192)])


class Widths(c.Structure):
    _fields_ = [("root_atomic_width", U64)] + [(n, Menu*8) for n in
                ("internal_atomic", "internal_generated", "internal_visits")]


class Probe(c.Structure):
    _fields_ = [("probe", base.NeuralProbe), ("profile_elapsed_ns", L),
                ("work", Work), ("widths", Widths)]


Observer = c.CFUNCTYPE(I, c.c_void_p, c.POINTER(Probe))


def bind(path):
    dll = base.bind(path, True)
    fn = dll.cards_play_menu_cost_probe
    fn.argtypes = (c.POINTER(p37.Game), c.POINTER(p37.Agent), I, I, c.POINTER(p37.Report),
                   arena.Observer, c.c_void_p, c.c_void_p, I, c.POINTER(base.Lane),
                   c.POINTER(base.Calibration), c.c_size_t, c.POINTER(I), c.c_size_t, Observer)
    fn.restype = I
    return dll


def lanes(iterations, worlds):
    return [dict(name=name, mode=mode, root_width=width, iterations=iterations, worlds=worlds,
                 stream=0, calibration=dict(top_k=0, world_aware=0, q_scale=50.0,
                                            noise_scale=0.0, visit_offset=0.0))
            for name, mode, width in (("atomic-puct",1,0), ("atomic-gumbel",14,0),
                                      ("macro-puct",4,64), ("macro-gumbel",6,64))]


def choose_roots(roots,total,wide,stride,seed):
    ordinary = p37.sample_indices(len(roots), total-wide, stride, seed) if total>wide else []
    rest = [i for i in range(len(roots)) if i not in ordinary]
    random.Random(seed ^ 0x9FE47DA1).shuffle(rest)
    rest.sort(key=lambda i: roots[i]["width"], reverse=True)
    broad = [i for i in rest if roots[i]["decision"] in (1,2)][:wide//2]
    broad += [i for i in rest if i not in broad][:max(0,total-len(ordinary)-len(broad))]
    return sorted(ordinary+broad), sorted(broad)


def menu_dict(m):
    return dict(menus=m.menus, candidates=m.candidates)


def payload(d, configs, with_rows=False):
    probe, s = d.probe, d.probe.sample
    lane = configs[s.lane]
    row = dict(lane=lane["name"], root_id=s.root_id, turn=s.turn, phase=s.phase,
               decision=s.decision, actor=s.actor, seed=s.seed, status=probe.status)
    if (s.row_count and not with_rows) or s.iterations != lane["iterations"]:
        raise ValueError("Unexpected rows or probe budget")
    if probe.status:
        if probe.status not in (1,2) or bool(probe.failure.kind)!=(probe.status==2):
            raise ValueError("Invalid probe rejection")
        return dict(row, failure={n:getattr(probe.failure,n) for n,_ in base.Failure._fields_})
    r = s.result
    if (probe.failure.kind or r.search.trajectories != lane["iterations"]
            or not 1<=r.worlds<=lane["worlds"] or r.heuristic_priors or r.heuristic_values
            or not 1<=r.covered_actions<=r.root_actions or not isfinite(r.mean_value)
            or s.elapsed_ns<=0 or d.profile_elapsed_ns<=0
            or any(getattr(s.rollouts,n) for n,_ in p37.Rollouts._fields_)):
        raise ValueError("Invalid successful strict-neural probe")
    w = d.work
    hist = {name:[menu_dict(m) for m in getattr(d.widths,name)]
            for name in ("internal_atomic","internal_generated","internal_visits")}
    depth = [menu_dict(m) for m in w.by_depth]
    for name in ("internal_atomic","internal_generated"):
        if sum(m["menus"] for m in hist[name]) != w.internal_menus:
            raise ValueError("Generation width histogram mismatch")
    if sum(m["menus"] for m in hist["internal_visits"]) != w.internal_menus+w.cache_hits:
        raise ValueError("Internal visit count mismatch")
    for field in ("menus","candidates"):
        if sum(m[field] for m in hist["internal_visits"]) != sum(m[field] for m in depth[1:]):
            raise ValueError("Depth and width counters differ")
    return dict(row, elapsed_ns=s.elapsed_ns, profile_elapsed_ns=d.profile_elapsed_ns,
        worlds=r.worlds, trajectories=r.search.trajectories, advances=r.search.advances,
        root_atomic_width=d.widths.root_atomic_width, root_actions=r.root_actions,
        covered_actions=r.covered_actions, neural_priors=r.neural_priors, neural_values=r.neural_values,
        hist=hist, work={n:getattr(w,n) for n in COUNTERS},
        stages={n:dict(calls=getattr(w,n).calls, wall_ns=getattr(w,n).wall_ns) for n in STAGES},
        by_request=[menu_dict(m) for m in w.by_request], by_depth=depth)


def run_match(dll,model,spec,identity,indices=(),probe_call=None):
    if not indices:
        return base.run_match(dll,model,spec,identity)
    game = p37.make_game(spec,identity["rosters"])
    agents = (p37.Agent*2)(*[p37.Agent(base.BACKEND,base.SELECTION,identity["worlds"],
        identity["driver_iterations"],identity["depth"],identity["settlement"],None) for _ in range(2)])
    report=p37.Report()
    trace,roots,labels,errors=sha256(),[],[],[]
    count=0

    @arena.Observer
    def decision(_, event):
        nonlocal count
        try:
            e=event.contents
            trace.update(struct.pack("<11i",e.turn,e.phase,e.decision,e.actor,e.options,
                                     *(getattr(e.action,n) for n,_ in p37.Action._fields_)))
            if e.trajectories and e.phase!=base.PREGAME:
                if e.trajectories!=identity["driver_iterations"] or any(
                        (e.heuristic_priors,e.heuristic_values,e.neural_priors,e.neural_values)):
                    raise ValueError("Driver budget or inference mismatch")
                roots.append(dict(root_id=count,turn=e.turn,phase=e.phase,decision=e.decision,
                                  actor=e.actor,width=e.options))
            count+=1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @Observer
    def observe(_, sample):
        try:
            labels.append(payload(sample.contents,identity["lanes"]))
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    configs=identity["lanes"]
    native=(base.Lane*len(configs))(*[base.Lane(x["iterations"],x["stream"],x["worlds"],
        x["mode"],x["root_width"]) for x in configs])
    settings=(base.Calibration*len(configs))(*[base.Calibration(**x["calibration"]) for x in configs])
    ix=(I*len(indices))(*indices)
    start=perf_counter_ns()
    args=(c.byref(game),agents,*identity["limits"],c.byref(report),decision,None)
    if probe_call is None:
        ok=dll.cards_play_menu_cost_probe(*args,model,1,native,settings,len(native),ix,len(ix),observe)
    else:
        ok=probe_call(dll,args,model,native,settings,ix,configs,labels,errors)
    if errors or not ok or report.status not in range(4):
        raise ValueError(f"Native menu probe rejected: ok={ok}, status={report.status}, errors={errors}")
    result=p37.snapshot(report)
    if count!=sum(result["decisions"]):
        raise ValueError("Driver trace length mismatch")
    return dict(report=result,action_trace=trace.hexdigest(),roots=roots,labels=labels,
                elapsed_ns=perf_counter_ns()-start)


def group_roots(game,identity):
    names={l["name"] for l in identity["lanes"]}
    selected={game["roots"][i]["root_id"]:game["roots"][i] for i in game["root_indices"]}
    groups=defaultdict(dict)
    for row in game["labels"]:
        rid,name=row["root_id"],row["lane"]
        if rid not in selected or name not in names or name in groups[rid]:
            raise ValueError("Unexpected or duplicate probe")
        if any(row[k]!=selected[rid][k] for k in ("turn","phase","decision","actor")):
            raise ValueError("Root context mismatch")
        groups[rid][name]=row
    if set(groups)!=set(selected) or any(set(g)!=names for g in groups.values()):
        raise ValueError("Incomplete matched roots")
    for group in groups.values():
        if len({r["seed"] for r in group.values()})!=1:
            raise ValueError("Matched lane seeds differ")
    return groups


def worker(task):
    library,identity,spec,output,model_path=task
    path=Path(output)
    if path.exists():
        data=p37.read_json(path)
        if data.get("spec")!=spec or data.get("control")!={"report":True,"action_trace":True,"roots":True}:
            raise ValueError("Invalid cached game")
        group_roots(data,identity)
        return data
    dll=bind(library)
    model=dll.cards_pooled_model_load(str(Path(model_path).resolve()).encode("utf-8"))
    try:
        if not model or dll.cards_native_model_schema(model)!=5:
            raise ValueError("Expected schema-5 frozen model")
        control=run_match(dll,model,spec,identity)
        indices,wide=choose_roots(control["roots"],identity["roots_per_game"],identity["wide_roots"],
                                  identity["stride"],spec["seed"])
        data=run_match(dll,model,spec,identity,indices) if indices else dict(control)
        equality={k:data[k]==control[k] for k in ("report","action_trace","roots")}
        if not all(equality.values()):
            raise ValueError("Probing changed driver match")
        data.update(spec=spec,control=equality,root_indices=indices,wide_indices=wide,
                    control_elapsed_ns=control["elapsed_ns"])
        group_roots(data,identity)
        p37.write_json(path,data)
        return data
    finally:
        if model:
            dll.cards_pooled_model_destroy(model)


def bucket(width):
    return BUCKETS[next((i for i,v in enumerate((1,4,8,16,32,64,128)) if width<=v),7)]


def describe(rows):
    if not rows:
        return dict(n=0)
    times=sorted(r["elapsed_ns"]/1e6 for r in rows)
    return dict(n=len(rows),games=len({r["game_id"] for r in rows}),mean_ms=mean(times),
        median_ms=median(times),p90_ms=times[ceil(.9*len(times))-1],max_ms=times[-1],
        sum_ms=sum(times),mean_root_atomic=mean(r["root_atomic_width"] for r in rows),
        mean_root_candidates=mean(r["root_actions"] for r in rows),
        visited_fraction=sum(r["covered_actions"] for r in rows)/sum(r["root_actions"] for r in rows),
        mean_advances=mean(r["advances"] for r in rows),
        mean_encoded_actions=mean(r["work"]["encoded_actions"] for r in rows),
        mean_profile_ms=mean(r["profile_elapsed_ns"]/1e6 for r in rows),
        mean_stage_ms={n:mean(r["stages"][n]["wall_ns"]/1e6 for r in rows) for n in STAGES},
        mean_nn_components_ms={n:mean(r["work"][n]/1e6 for r in rows)
            for n in ("state_encoding_ns","action_encoding_ns","forward_ns")},
        width_histograms={name:{b:{f:sum(r["hist"][name][i][f] for r in rows)
            for f in ("menus","candidates")} for i,b in enumerate(BUCKETS)}
            for name in ("internal_atomic","internal_generated","internal_visits")},
        menu_visits_by_request={name:{f:sum(r["by_request"][i][f] for r in rows)
            for f in ("menus","candidates")} for i,name in enumerate(DECISIONS)})


def summarize(games,identity):
    entries=defaultdict(list)
    attempts=defaultdict(Counter)
    pairs=defaultdict(list)
    comparisons=[("macro-puct","atomic-puct"),("macro-gumbel","atomic-gumbel"),
                 ("atomic-gumbel","atomic-puct"),("macro-gumbel","macro-puct")]
    sampled=0
    for g in games:
        wide={g["roots"][i]["root_id"] for i in g["wide_indices"]}
        driver={r["root_id"]:r for r in g["roots"]}
        for rid,group in group_roots(g,identity).items():
            sampled+=1
            cohort="wide" if rid in wide else "ordinary"
            dec=DECISIONS[driver[rid]["decision"]]
            dw=bucket(driver[rid]["width"])
            for name,r in group.items():
                attempts[name]["attempted"]+=1
                attempts[name][f"status_{r['status']}"]+=1
                if r["status"]:
                    attempts[name][f"rejected/{dec}/{cohort}"]+=1
                    continue
                r=dict(r,game_id=g["spec"]["id"])
                for key in ("all",cohort,"decision/"+dec,"driver-width/"+dw,
                            "final-root-width/"+bucket(r["root_actions"])):
                    entries[name+"/"+key].append(r)
            for a,b in comparisons:
                x,y=group[a],group[b]
                if x["status"] or y["status"]:
                    continue
                for key in ("all",cohort,"decision/"+dec,"driver-width/"+dw):
                    pairs[a+"_vs_"+b+"/"+key].append((x["elapsed_ns"],y["elapsed_ns"]))
    return dict(design=identity,games=len(games),sampled_roots=sampled,
        attempts={k:dict(v) for k,v in sorted(attempts.items())},
        work={k:describe(v) for k,v in sorted(entries.items())},
        paired_cost={k:dict(n=len(v),median_ratio=median(x/y for x,y in v),
                           total_time_ratio=sum(x for x,y in v)/sum(y for x,y in v))
                     for k,v in sorted(pairs.items())},
        warnings=[
            "Wide roots deliberately oversample large driver menus and combat; separate ordinary and wide cohorts.",
            "Driver width is the observed live menu, not the canonical atomic or final search menu.",
            "Macro denotes existing bounded neural-macro plans, not exhaustive macro enumeration. Atomic root modes are uncapped.",
            "Fixed nominal budget/depth does not equalize number of primitive advances or admitted worlds across modes.",
            "Matched seeds do not guarantee identical admitted belief pools across different menu constructions.",
            "Elapsed wall time is from non-profiled search; breakdown is from a deterministic profiled repeat.",
            "Stage timings may overlap; do not sum them or infer exact time fractions from them.",
            "Internal visit histograms count occurrences, including cache hits, not unique tree edges.",
            "Rejected searches are excluded from cost ratios; comparisons are exploratory, not strength estimates.",
            "Wall timing includes concurrent worker contention; use jobs=1 for isolated latency."])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    for name,default in (("games-per-matchup",2),("roots-per-game",10),("stride",8),
        ("worlds",4),("iterations",128),("driver-iterations",32),("depth",12),
        ("turn-limit",50),("decision-limit",8000),("jobs",1)):
        p.add_argument("--"+name,type=p37.positive,default=default)
    p.add_argument("--wide-roots",type=int,default=4)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--seed",type=int,default=3540000000)
    p.add_argument("--expected-model-sha256",default=TEACHER)
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (0<=args.wide_roots<=args.roots_per_game and 1<=args.depth<=128
            and 0<=args.settlement<=64 and 0<=args.seed<2**32-100000
            and 1<=args.worlds<=min(64,args.iterations,args.driver_iterations)
            and max(args.iterations,args.driver_iterations)<=1000000 and args.games_per_matchup<10000):
        p.error("Invalid experiment settings")
    model_hash=p37.digest(args.model)
    if model_hash!=args.expected_model_sha256.lower():
        p.error(f"Model hash mismatch: {model_hash}")
    dll=bind(args.library)
    identity=dict(version=1,library_sha256=p37.digest(args.library),model_sha256=model_hash,
        script_sha256=p37.digest(__file__),dependencies={Path(m.__file__).name:p37.digest(m.__file__)
            for m in (base,p37,arena,base.p37b)},pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,worlds=args.worlds,
        iterations=args.iterations,driver_iterations=args.driver_iterations,depth=args.depth,
        settlement=args.settlement,limits=[args.turn_limit,args.decision_limit],
        roots_per_game=args.roots_per_game,wide_roots=args.wide_roots,stride=args.stride,jobs=args.jobs,
        lanes=lanes(args.iterations,args.worlds))
    manifest=args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    tasks=[(*t,str(args.model.resolve())) for t in p37.tasks(args,identity)]
    games=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,future in enumerate(as_completed([pool.submit(worker,t) for t in tasks]),1):
            g=future.result()
            games.append(g)
            print(f"{i}/{len(tasks)} {g['spec']['colors']} sampled={len(g['root_indices'])}",flush=True)
    result=summarize(sorted(games,key=lambda g:g["spec"]["id"]),identity)
    p37.write_json(args.output/"summary.json",result)
    print(json.dumps({k:{f:v[f] for f in ("n","median_ms","p90_ms","mean_root_candidates",
        "mean_encoded_actions")} for k,v in result["work"].items() if k.endswith("/all")},indent=2))
    print("Full summary:",args.output/"summary.json")


if __name__=="__main__":
    main()
