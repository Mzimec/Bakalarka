"""P38f: fixed-budget pre-neural uniform sampling versus uncapped proposal scoring."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
import json
from pathlib import Path
from statistics import mean, median

import benchmark_p38e_menu_width as e

p37, base, arena = e.p37, e.base, e.arena
I, U64 = e.I, e.U64
FIELDS = ("root_before root_after root_required menus before after required binding_menus overflow_menus "
          "combat_menus combat_before combat_after combat_overflow_menus policy_calls policy_rows").split()
MODES = {"macro-puct":4,"macro-gumbel":6}
CAPS = (16,8,4,2)


class Reduction(c.Structure):
    _fields_ = [(name,U64) for name in FIELDS]


Observer = c.CFUNCTYPE(I,c.c_void_p,c.POINTER(e.Probe),c.POINTER(Reduction))


def bind(path):
    dll=e.bind(path)
    fn=dll.cards_play_prefilter_probe
    fn.argtypes=(c.POINTER(p37.Game),c.POINTER(p37.Agent),I,I,c.POINTER(p37.Report),
        arena.Observer,c.c_void_p,c.c_void_p,I,c.POINTER(base.Lane),
        c.POINTER(base.Calibration),c.POINTER(I),c.c_size_t,c.POINTER(I),c.c_size_t,Observer)
    fn.restype=I
    return dll


def lanes(iterations,worlds,mode,reference,caps=CAPS):
    def lane(name,budget,cap,mode):
        return dict(name=name,iterations=budget,worlds=worlds,mode=MODES[mode],root_width=64,
            stream=0,cap=cap,calibration=dict(top_k=0,world_aware=0,q_scale=50.0,
                                              noise_scale=0.0,visit_offset=0.0))
    return ([lane("full",iterations,0,mode)] +
            [lane(f"sample-{cap}",iterations,cap,mode) for cap in caps] +
            [lane("reference",reference,0,"macro-puct")])


def validate_counts(w,cap):
    if not (0<w["root_after"]<=w["root_before"]<=w["before"]
            and w["root_after"]<=w["after"]<=w["before"]
            and 0<=w["root_required"]<=w["root_after"]
            and 0<=w["combat_after"]<=w["combat_before"]<=w["before"]
            and w["combat_after"]<=w["after"]
            and 0<w["menus"] and 0<=w["combat_menus"]<=w["menus"]
            and 0<=w["binding_menus"]<=w["menus"]
            and 0<=w["overflow_menus"]<=w["combat_menus"]
            and w["overflow_menus"]==w["combat_overflow_menus"]
            and 0<=w["policy_calls"]<=w["menus"] and 2*w["policy_calls"]<=w["policy_rows"]<=w["after"]
            and 0<=w["required"]<=w["after"]):
        raise ValueError(f"Invalid prefilter counts: {w}")
    if not cap:
        if (w["before"]!=w["after"] or w["root_before"]!=w["root_after"]
                or w["combat_before"]!=w["combat_after"] or w["binding_menus"]
                or w["overflow_menus"] or w["required"]):
            raise ValueError("Uncapped probe changed proposal width")
    elif w["root_after"]!=min(w["root_before"],max(cap,w["root_required"])):
        raise ValueError("Unexpected root cap/floor")
    if w["before"]>w["after"] and not w["binding_menus"]:
        raise ValueError("Missing binding count")
    if cap and w["after"]>cap*w["menus"]+w["required"]:
        raise ValueError("Unexpected aggregate cap overflow")


def payload(d,counts,configs):
    row=e.payload(d,configs,with_rows=True)
    if row["status"]:
        if d.probe.sample.row_count:
            raise ValueError("Rejected lane exposed partial rows")
        return row
    w={n:getattr(counts,n) for n in FIELDS}
    cap=configs[d.probe.sample.lane]["cap"]
    validate_counts(w,cap)
    # The existing calibration ABI exposes ungrouped compound plans. Rows
    # are from the profiled repeat and use fingerprints of executable actions.
    details=base.payload(d.probe,configs)
    if w["policy_calls"]!=row["neural_priors"] or w["policy_rows"]>row["work"]["encoded_actions"]:
        raise ValueError("Proposal row/call accounting differs from actual inference")
    if w["menus"]!=row["work"]["internal_menus"]+1:
        raise ValueError("Expected one root proposal plus each generated internal menu")
    return dict(row,reduction=w,rows=details["rows"],world_fingerprint=details["world_fingerprint"])


def probe_call(dll,args,model,native,settings,ix,configs,labels,errors):
    @Observer
    def observe(_,probe,counts):
        try:
            labels.append(payload(probe.contents,counts.contents,configs))
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0
    caps=(I*len(configs))(*[lane["cap"] for lane in configs])
    return dll.cards_play_prefilter_probe(*args,model,1,native,settings,caps,
                                         len(native),ix,len(ix),observe)


def run_match(dll,model,spec,identity,indices=()):
    return e.run_match(dll,model,spec,identity,indices,probe_call)


def group_roots(game,identity):
    groups=e.group_roots(game,identity)
    for group in groups.values():
        successful=[r for r in group.values() if not r["status"]]
        if len({r["reduction"]["root_before"] for r in successful})>1:
            raise ValueError("Different full proposal widths on matched root")
        # No cap changes the full root proposal distribution or executable menu.
        a,b=group["full"],group["reference"]
        if not a["status"] and not b["status"]:
            def clean(r):
                return sorted((x["plan"],tuple(x["key"]),x["prior"]) for x in r["rows"])
            if clean(a)!=clean(b):
                raise ValueError("Reference did not preserve the full compound menu and prior")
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
        indices,wide=e.choose_roots(control["roots"],identity["roots_per_game"],identity["wide_roots"],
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


def fraction(a,b):
    return a/b if b else None


def describe(rows):
    if not rows:
        return dict(n=0)
    w=Counter()
    for r in rows:
        w.update(r["reduction"])
    result=e.describe(rows)
    # Omit bulky duplicated histograms from the summary. Raw game files retain them.
    for field in ("width_histograms","menu_visits_by_request"):
        result.pop(field)
    result.update(proposal_totals=dict(w),
        root_reduced_fraction=mean(r["reduction"]["root_after"]<r["reduction"]["root_before"] for r in rows),
        single_root_plan_fraction=mean(r["root_actions"]==1 for r in rows),
        retained_fraction=fraction(w["after"],w["before"]),
        combat_retained_fraction=fraction(w["combat_after"],w["combat_before"]),
        mean_policy_rows=w["policy_rows"]/len(rows),mean_policy_calls=w["policy_calls"]/len(rows),
        binding_fraction=fraction(w["binding_menus"],w["menus"]),
        overflow_fraction=fraction(w["overflow_menus"],w["menus"]),
        combat_overflow_fraction=fraction(w["combat_overflow_menus"],w["combat_menus"]))
    return result


def compare(candidate,reference,min_visits):
    """Unchanged live root, exact executable plan fingerprints, no imputed Q."""
    chosen=next(x for x in candidate["rows"] if x["selected"])
    target=next(x for x in reference["rows"] if x["selected"])
    matches=[x for x in reference["rows"] if x["plan"]==chosen["plan"]]
    same_worlds=candidate["world_fingerprint"]==reference["world_fingerprint"]
    q_gap=None
    if same_worlds and len(matches)==1 and min(matches[0]["visits"],target["visits"])>=min_visits:
        q_gap=target["q"]-matches[0]["q"]
    return dict(retained=any(x["plan"]==target["plan"] for x in candidate["rows"]),
        agreement=chosen["plan"]==target["plan"],
        reference_contains_choice=bool(matches),same_world_pool=same_worlds,q_gap=q_gap)


def quality(rows):
    q=[r["q_gap"] for r in rows if r["q_gap"] is not None]
    return dict(n=len(rows),reference_plan_retained=mean(r["retained"] for r in rows),
        selected_plan_agreement=mean(r["agreement"] for r in rows),
        choice_in_reference_menu=mean(r["reference_contains_choice"] for r in rows),
        same_world_pool_fraction=mean(r["same_world_pool"] for r in rows),
        q_gap_n=len(q),mean_reference_selected_minus_chosen_q=mean(q) if q else None)


def summarize(games,identity):
    entries=defaultdict(list)
    attempts=defaultdict(Counter)
    pairs=defaultdict(list)
    qualities=defaultdict(list)
    count=0
    for g in games:
        wide={g["roots"][i]["root_id"] for i in g["wide_indices"]}
        for rid,group in group_roots(g,identity).items():
            count+=1
            full,ref=group["full"],group["reference"]
            for name,r in group.items():
                attempts[name]["attempted"]+=1
                attempts[name][f"status_{r['status']}"]+=1
                if r["status"]:
                    continue
                groups=("all","wide" if rid in wide else "ordinary",
                    "decision/"+e.DECISIONS[r["decision"]],
                    "proposal-width/"+e.bucket(r["reduction"]["root_before"]))
                if name.startswith("sample-"):
                    groups += ("root-reduced" if r["reduction"]["root_after"]<r["reduction"]["root_before"]
                               else "root-unchanged",)
                for cell in groups:
                    key=name+"/"+cell
                    entries[key].append(dict(r,game_id=g["spec"]["id"]))
                    if name!="reference" and not ref["status"]:
                        qualities[key].append(compare(r,ref,identity["min_q_visits"]))
                    if name.startswith("sample-") and not full["status"]:
                        pairs[key].append((r,full))
    def cost(rows):
        return dict(n=len(rows),median_time_ratio=median(a["elapsed_ns"]/b["elapsed_ns"] for a,b in rows),
            total_time_ratio=sum(a["elapsed_ns"] for a,b in rows)/sum(b["elapsed_ns"] for a,b in rows),
            policy_row_ratio=fraction(sum(a["reduction"]["policy_rows"] for a,b in rows),
                                      sum(b["reduction"]["policy_rows"] for a,b in rows)),
            encoded_action_ratio=fraction(sum(a["work"]["encoded_actions"] for a,b in rows),
                                          sum(b["work"]["encoded_actions"] for a,b in rows)),
            mean_delta_root_width=mean(a["reduction"]["root_after"]-b["reduction"]["root_after"] for a,b in rows))
    return dict(design=identity,games=len(games),sampled_roots=count,
        attempts={k:dict(v) for k,v in sorted(attempts.items())},
        work={k:describe(v) for k,v in sorted(entries.items())},
        paired_cost_vs_full={k:cost(v) for k,v in sorted(pairs.items())},
        quality_vs_reference={k:quality(v) for k,v in sorted(qualities.items())},
        warnings=[
            "Fixed seed, trajectories, nominal depth and world request; changes in visited states are part of the treatment.",
            "Reduction precedes inference at root and internal menu generation. It does not avoid enumerating legal atomic actions.",
            "Priority pass and combat skip are reserved; each forced blocker keeps a legal option, and nontrivial declarations retain at least one extra component. Combat floor can exceed cap.",
            "Sampling uses observable action keys and information-set digest, not a strength heuristic. The subset is fixed per information set and seed.",
            "Full means no pre-neural reduction; macro plan width still follows the existing bounded 64-plan generator.",
            "Reference is higher-budget macro PUCT, not an oracle. Exact full-plan retention can differ from atomic move retention.",
            "Q gap is signed and computed only on jointly supported reference plans with matching admitted world fingerprints. No imputed Q.",
            "Quality and latency describe deliberately sampled roots, not arena win rates. Wide/combat roots are oversampled.",
            "Elapsed wall times are from clean searches; counters and plan rows from verified profiled repeats. Stage timers may overlap.",
            "Wall timing includes worker contention; use jobs=1 for isolated latency."])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--mode",choices=MODES,default="macro-puct")
    p.add_argument("--caps",nargs="+",type=int,default=list(CAPS))
    for name,default in (("games-per-matchup",2),("roots-per-game",10),("stride",8),
        ("worlds",4),("iterations",128),("reference-iterations",512),("driver-iterations",32),
        ("depth",12),("turn-limit",50),("decision-limit",8000),("jobs",1),("min-q-visits",4)):
        p.add_argument("--"+name,type=p37.positive,default=default)
    p.add_argument("--wide-roots",type=int,default=4)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--seed",type=int,default=3540000000)
    p.add_argument("--expected-model-sha256",default=e.TEACHER)
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if not (len(set(args.caps))==len(args.caps) and all(2<=cap<=64 for cap in args.caps)
            and 0<=args.wide_roots<=args.roots_per_game and 1<=args.depth<=128
            and 0<=args.settlement<=64 and 0<=args.seed<2**32-100000
            and 1<=args.worlds<=min(64,args.iterations,args.driver_iterations)
            and args.iterations<args.reference_iterations<=1000000
            and args.driver_iterations<=1000000 and args.games_per_matchup<10000):
        p.error("Invalid experiment settings")
    model_hash=p37.digest(args.model)
    if model_hash!=args.expected_model_sha256.lower():
        p.error(f"Model hash mismatch: {model_hash}")
    dll=bind(args.library)
    identity=dict(version=1,library_sha256=p37.digest(args.library),model_sha256=model_hash,
        script_sha256=p37.digest(__file__),dependencies={Path(m.__file__).name:p37.digest(m.__file__)
            for m in (e,base,p37,arena,base.p37b)},pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,worlds=args.worlds,
        iterations=args.iterations,reference_iterations=args.reference_iterations,
        driver_iterations=args.driver_iterations,depth=args.depth,settlement=args.settlement,
        limits=[args.turn_limit,args.decision_limit],roots_per_game=args.roots_per_game,
        wide_roots=args.wide_roots,stride=args.stride,jobs=args.jobs,min_q_visits=args.min_q_visits,
        lanes=lanes(args.iterations,args.worlds,args.mode,args.reference_iterations,args.caps))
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
    print(json.dumps({k:v for k,v in result["paired_cost_vs_full"].items() if k.endswith("/all")},indent=2))
    print("Full summary:",args.output/"summary.json")


if __name__=="__main__":
    main()
