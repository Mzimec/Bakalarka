"""P38b: frozen-model Gumbel calibration and matched atomic root-cap sweeps."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import benchmark_gumbel_full_menu as p38

p37, p37b, arena = p38.p37, p38.p37b, p38.arena


def settings(top_k=0, noise=1., q=20., world=False):
    return dict(top_k=top_k, world_aware=int(world), q_scale=float(q),
                noise_scale=float(noise), visit_offset=0.)


def presets(phase, noise=0., q=20., world=False, top_k=0, caps=(8,16,32,64)):
    """Name -> (native mode, cap, settings); predeclare all comparisons."""
    cells, contrasts = {}, []
    def add(name, mode, cap=0, **kwargs):
        cells[name] = dict(mode=mode, root_width=cap, calibration=settings(**kwargs))
    def compare(a,b):
        if (a,b) not in contrasts:
            contrasts.append((a,b))
    add("full-puct",1)
    if phase == "calibration":
        base="full-gumbel-adaptive"
        add(base,14)
        add("full-gumbel-k16",13,top_k=16)
        compare("full-gumbel-k16",base)
        for n in (0.,.25,.5):
            name=f"full-gumbel-n{n:g}"
            add(name,14,noise=n)
            compare(name,base)
        for noise_scale in (0.,1.):
            anchor=base if noise_scale else "full-gumbel-n0"
            for scale in (10.,50.):
                name=f"full-gumbel-n{noise_scale:g}-q{scale:g}"
                add(name,14,noise=noise_scale,q=scale)
                compare(name,anchor)
            name=f"full-gumbel-n{noise_scale:g}-world"
            add(name,14,noise=noise_scale,world=True)
            compare(name,anchor)
        add("full-gumbel-n0-k16",13,noise=0.,top_k=16)
        compare("full-gumbel-n0-k16","full-gumbel-n0")
        compare("full-gumbel-n0-k16","full-gumbel-k16")
        for name in cells:
            if "gumbel" in name:
                compare(name,"full-puct")
    elif phase == "menus":
        add("full-gumbel-tuned",14,noise=noise,q=q,world=world,top_k=top_k)
        compare("full-gumbel-tuned","full-puct")
        for cap in caps:
            p,g=f"capped-puct-{cap}",f"capped-gumbel-{cap}"
            add(p,15,cap)
            add(g,17,cap,noise=noise,q=q,world=world,top_k=top_k)
            compare(p,"full-puct")
            compare(g,"full-gumbel-tuned")
            compare(g,p)
    else:
        raise ValueError("Unknown phase")
    return cells,contrasts


def label_lanes(budgets,cells,worlds,reference):
    result=[dict(name=f"t{b}/{name}/{side}",iterations=b,stream=i,worlds=worlds,**cell)
            for b in budgets for name,cell in cells.items() for i,side in enumerate(("a","b"))]
    return result+[dict(name=name,iterations=reference,stream=i+2,worlds=worlds,
        mode=1,root_width=0,calibration=settings()) for i,name in enumerate(p38.REFERENCE)]


# The previous benchmark is an optional strict replay control, not a prior
# to tune against. All overlapping lanes must produce the exact same rows.
MATCH_FIELDS=("model_sha256","pairings","rosters","seed","games_per_matchup",
    "worlds","reference_iterations","driver_iterations","driver_backend","depth",
    "settlement","limits","roots_per_game","wide_roots","stride","min_q_visits")


def check_manifest(old,new):
    for key in MATCH_FIELDS:
        if old.get(key)!=new.get(key):
            raise ValueError(f"P38a control identity mismatch: {key}")
    if not set(new["budgets"]) & set(old["budgets"]):
        raise ValueError("No matching P38a trajectory budget")
    previous={l["name"]:l for l in old["lanes"]}
    shared=[]
    for lane in new["lanes"]:
        name=lane["name"]
        if name not in previous:
            continue
        if any(previous[name][k]!=lane[k] for k in ("iterations","stream","worlds","mode","root_width")):
            raise ValueError(f"P38a lane identity mismatch: {name}")
        # A reference or an unmodified, explicitly configured P38a preset.
        if lane["mode"] in (13,14,16,17):
            expected=settings(top_k=16 if lane["mode"] in (13,16) else 0)
            if lane["calibration"]!=expected:
                raise ValueError(f"P38a Gumbel preset mismatch: {name}")
        shared.append(name)
    if not set(p38.REFERENCE)<=set(shared) or len(shared)<=len(p38.REFERENCE):
        raise ValueError("P38a control lacks overlapping candidate and reference streams")
    return sorted(shared)


def check_control(game,old,expected_names=None):
    for key in ("spec","report","action_trace","roots","root_indices","wide_indices","control"):
        if old.get(key)!=game.get(key):
            raise ValueError(f"P38a committed driver mismatch: {key}")
    previous={(r["root_id"],r["lane"]):r for r in old["labels"]}
    if len(previous)!=len(old["labels"]):
        raise ValueError("Duplicate archived P38a label")
    expected_keys=None
    if expected_names is not None:
        expected_keys={(game["roots"][i]["root_id"],name) for i in game["root_indices"]
                       for name in expected_names}
        if not expected_keys<=previous.keys():
            raise ValueError("Missing archived P38a comparison rows")
    checked=0
    for row in game["labels"]:
        key=(row["root_id"],row["lane"])
        if key not in previous:
            continue
        baseline=previous[key]
        for field,value in baseline.items():
            if field=="elapsed_ns":
                continue
            if field=="rows":
                # P38b adds score-decomposition fields but retains P38a rows.
                actual=[{k:r[k] for k in old_row} for r,old_row in zip(row[field],value)]
                if len(row[field])!=len(value) or actual!=value:
                    raise ValueError(f"P38a calibration row drift: {key}")
            elif row.get(field)!=value:
                raise ValueError(f"P38a calibration label drift: {key} {field}")
        checked+=1
    if expected_keys is not None and checked!=len(expected_keys):
        raise ValueError("Incorrect number of matched P38a labels")
    if game["root_indices"] and not checked:
        raise ValueError("No overlapping P38a labels")
    return checked


def worker(task):
    *base,control=task
    game=p38.worker(tuple(base))
    matched=0
    if control:
        old=p37.read_json(Path(control)/"games"/Path(base[3]).name)
        matched=check_control(game,old,base[1]["p38a_overlap"])
    return game,matched


def summarize(games,identity,matched):
    out=p38.summarize(games,identity)
    out["design"].update(phase=identity["phase"],cells=identity["cells"],
                         contrasts=identity["contrasts"],width_strata=identity["width_strata"])
    out["p38a_control"]=dict(requested=bool(identity.get("p38a_manifest_sha256")),
        manifest_sha256=identity.get("p38a_manifest_sha256"),matched_labels=matched)
    # Work-weighted diagnostics: count the actual arms seen, not menu size.
    for cell in out["work"].values():
        n=cell.get("decision_arms",0)
        if n:
            cell["complete_world_arm_fraction"]=cell["complete_world_arms"]/n
            cell["mean_visits_at_elimination"]=cell["decision_visits"]/n
    # More budget with the same menu/parameters: matched directional deltas.
    deltas=defaultdict(list)
    for game in games:
        for rid,lanes in p38.group_roots(game,identity).items():
            refs=[lanes[name] for name in p38.REFERENCE]
            if any(r["status"] for r in refs) or refs[0]["root_actions"]<2:
                continue
            width=refs[0]["root_actions"]
            for name in identity["modes"]:
                by_budget={}
                for b in identity["budgets"]:
                    candidates=[lanes[f"t{b}/{name}/{side}"] for side in ("a","b")]
                    if not any(r["status"] for r in candidates):
                        by_budget[b]=p37b.directional_reference(candidates,refs,identity["min_q_visits"])
                for lo,hi in zip(identity["budgets"],identity["budgets"][1:]):
                    if lo not in by_budget or hi not in by_budget:
                        continue
                    d=p37b.paired_directional_delta(by_budget[hi],by_budget[lo])
                    for group in ("all","wider-than-16" if width>16 else "at-most-16"):
                        deltas[f"{group}/{name}/t{hi}-minus-t{lo}"].append(
                            ("/".join(game["spec"]["colors"]),game["spec"]["id"],d))
    out["budget_deltas"]={name:{f:p37.clustered(rows,f) for f in
        (*p37b.DELTA,"q_gap_pair_support","rank_pair_support")} for name,rows in sorted(deltas.items())}
    out["warnings"] += [
        "Calibration changes noise and Q scale, not the frozen value or policy model.",
        "Gumbel ranking noise is fixed per arm within a search; reducing it is an evaluation intervention, not an automatic self-play recommendation.",
        "World-aware elimination may shrink K at fixed trajectories. Report both arm coverage and complete-world arm fractions.",
        "Visit distributions reflect different allocation objectives; TV to PUCT is not a measure of game strength.",
        "Same stream gives matched belief samples. Different root caps can change which RNG draws attach to retained Gumbel arms.",
        "Menu caps apply only at the root and are based on clean prior, not heuristic scoring.",
        "Use an independent-seed paired arena before selecting a playing-strength winner. No multiple-testing adjustment."
    ]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--p38a-control",type=Path)
    p.add_argument("--phase",choices=("calibration","menus"),default="calibration")
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--games-per-matchup",type=p37.positive,default=2)
    p.add_argument("--budgets",type=p37.positive,nargs="+",default=[128,512])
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
    p.add_argument("--noise",type=float,default=None,help="Menu sweep only; explicitly select after calibration")
    p.add_argument("--q-scale",type=float,default=None,help="Menu sweep only")
    p.add_argument("--world-aware",action="store_true",help="Menu sweep only")
    p.add_argument("--top-k",type=int,default=0,help="Menu sweep only; 0 means affordable adaptive K")
    p.add_argument("--caps",type=p37.positive,nargs="+",default=[8,16,32,64])
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    if args.phase=="menus":
        if args.noise is None or args.q_scale is None:
            p.error("Menu phase needs explicit --noise and --q-scale from calibration")
        if not (0<=args.noise<=10 and 0<=args.q_scale<=100 and 0<=args.top_k<=64):
            p.error("Invalid Gumbel settings")
    elif args.noise is not None or args.q_scale is not None or args.world_aware or args.top_k:
        p.error("Calibration has a fixed prespecified grid; overrides are menu-only")
    if not (args.budgets==sorted(set(args.budgets))
            and args.caps==sorted(set(args.caps)) and all(2<=cap<=64 for cap in args.caps)
            and 0<=args.wide_roots<=args.roots_per_game
            and 1<=args.worlds<=min(64,args.driver_iterations,min(args.budgets))
            and max(args.budgets)<args.reference_iterations<=1000000
            and args.driver_iterations<=1000000 and 1<=args.depth<=128 and 0<=args.settlement<=64
            and 0<=args.seed<2**32-100000 and args.games_per_matchup<10000):
        p.error("Invalid budget, worlds, caps or root quotas")
    cells,contrasts=presets(args.phase,args.noise,args.q_scale,args.world_aware,args.top_k,args.caps)
    lanes=label_lanes(args.budgets,cells,args.worlds,args.reference_iterations)
    if len(lanes)>128:
        p.error("Too many native lanes; split the budget grid")
    dll=p38.bind(args.library,True)
    identity=dict(version=1,calibrated=True,phase=args.phase,library_sha256=p37.digest(args.library),
        model_sha256=p37.digest(args.model),script_sha256=p37.digest(__file__),
        p38_sha256=p37.digest(p38.__file__),p37_sha256=p37.digest(p37.__file__),
        p37b_sha256=p37.digest(p37b.__file__),arena_sha256=p37.digest(arena.__file__),
        pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in args.pairings for color in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,budgets=args.budgets,modes=list(cells),
        cells=cells,contrasts=[list(c) for c in contrasts],width_strata=args.caps if args.phase=="menus" else [],
        worlds=args.worlds,root_cap=16,reference_iterations=args.reference_iterations,
        driver_iterations=args.driver_iterations,driver_backend="uct-uniform-mana",depth=args.depth,
        settlement=args.settlement,limits=[args.turn_limit,args.decision_limit],
        roots_per_game=args.roots_per_game,wide_roots=args.wide_roots,stride=args.stride,
        min_q_visits=args.min_q_visits,lanes=lanes)
    if args.p38a_control:
        old_manifest=args.p38a_control/"manifest.json"
        identity["p38a_overlap"]=check_manifest(p37.read_json(old_manifest),identity)
        identity["p38a_manifest_sha256"]=p37.digest(old_manifest)
    manifest=args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    control=str(args.p38a_control.resolve()) if args.p38a_control else None
    tasks=[(*t,str(args.model.resolve()),control) for t in p37.tasks(args,identity)]
    print(f"{len(tasks)} games, up to {len(tasks)*args.roots_per_game} roots, {len(lanes)} lanes/root, "
          f"up to {len(tasks)*args.roots_per_game*sum(l['iterations'] for l in lanes)} trajectories",flush=True)
    games,matched=[],0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            g,n=future.result()
            games.append(g)
            matched+=n
            print(f"{i}/{len(tasks)} {g['spec']['colors']} sampled={len(g['root_indices'])} "
                  f"matched_p38a_labels={n}",flush=True)
    result=summarize(sorted(games,key=lambda g:g["spec"]["id"]),identity,matched)
    p37.write_json(args.output/"summary.json",result)
    # Detailed bootstrap tables live in summary.json; stdout stays concise.
    print(json.dumps({key:result[key] for key in ("design","roots","screening","p38a_control","attempts","work")},
                     indent=2,allow_nan=False))
    if not result["roots"].get("informative"):
        print("No jointly supported reference roots; inspect rejection diagnostics.",flush=True)


if __name__=="__main__":
    main()
