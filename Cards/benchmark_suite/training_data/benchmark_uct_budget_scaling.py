"""P37d: crossed trajectory-budget/world-count probe on paired live roots.

Every cell shares the same two candidate seed streams and two independent
reference streams. Probe calls never change the driver's committed action.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean

import benchmark_bootstrap_teacher as p37
import benchmark_uct_world_allocation as p37b


def cell(budget, worlds):
    return f"t{budget}-w{worlds}"


def label_lanes(budgets, worlds, reference_worlds, reference_iterations):
    return [dict(name=f"{cell(b,w)}-{side}", iterations=b, worlds=w, stream=i)
            for b in budgets for w in worlds for i,side in enumerate(("a","b"))] + [
        dict(name=name, iterations=reference_iterations, worlds=reference_worlds, stream=i+2)
        for i,name in enumerate(p37b.REFERENCE)]


def interaction(rows):
    """(high budget/wide - high budget/narrow) - (low/wide - low/narrow).

    Use common support across all four configurations and the same reference
    direction; never subtract separately averaged, differently supported Qs.
    """
    if len(rows) != 4 or len({len(v) for v in rows}) != 1 or not rows[0]:
        raise ValueError("Unpaired interaction")
    changes = {f:[] for f in p37b.DELTA}
    for directions in zip(*rows):
        for f in changes:
            a,b,c,d = (r[f] for r in directions)
            changes[f].append(a-b-c+d if None not in (a,b,c,d) else None)
    out = {f:mean(present) if (present:=[x for x in v if x is not None]) else None
           for f,v in changes.items()}
    for field,name in (("q_gap","q_gap_pair_support"),("pairwise_rank_agreement","rank_pair_support")):
        out[name] = mean(x is not None for x in changes[field])
    return out


def verify_p37b_manifest(directory, identity):
    path = directory/"manifest.json"
    old = p37.read_json(path)
    keys = ("library_sha256","backend","model","open_lists","pairings","rosters","seed",
            "games_per_matchup","driver_iterations","worlds","depth","settlement","limits",
            "stride","roots_per_game","min_q_visits","reference_worlds","reference_iterations")
    if any(old.get(k)!=identity[k] for k in keys):
        raise ValueError("P37b control library, driver, reference schedule or settings differ")
    if old["budget"]!=identity["budgets"][0] or not set(identity["world_counts"])<=set(old["world_counts"]):
        raise ValueError("P37b control must contain the lowest budget and all selected world counts")
    expected = p37b.label_lanes(old["world_counts"],old["budget"],
                                old["reference_worlds"],old["reference_iterations"])
    if old["lanes"]!=expected:
        raise ValueError("Unexpected P37b seed/label schedule")
    return p37.digest(path)


def check_p37b(old, current, identity):
    if any(old[k]!=current[k] for k in ("spec","report","action_trace","root_indices","control")):
        raise ValueError("P37b matched driver replay differs")
    baseline=identity["budgets"][0]
    wanted={name:name for name in p37b.REFERENCE}
    wanted.update({f"w{w}-{s}":f"{cell(baseline,w)}-{s}"
                   for w in identity["world_counts"] for s in ("a","b")})
    original={(x["root_id"],wanted[x["lane"]]):x for x in old["labels"] if x["lane"] in wanted}
    new={(x["root_id"],x["lane"]):x for x in current["labels"] if x["lane"] in wanted.values()}
    if set(original)!=set(new) or len(new)!=len(current["root_indices"])*len(wanted):
        raise ValueError("P37b control roots/lanes differ")
    for key in new:
        # Timing is non-deterministic; every other recorded statistic must agree.
        if {k:v for k,v in original[key].items() if k not in ("lane","elapsed_ns")} != {
                k:v for k,v in new[key].items() if k not in ("lane","elapsed_ns")}:
            raise ValueError(f"P37b baseline/reference differs at {key}")
    return True


def worker(task):
    library,identity,spec,output,old_dir=task
    # Reuse the P37b native probe and driver isolation control unchanged.
    data=p37b.worker((library,identity,spec,output,None))
    if old_dir:
        old=p37.read_json(Path(old_dir)/"games"/Path(output).name)
        data["p37b_control"]=check_p37b(old,data,identity)
        p37.write_json(Path(output),data)
    return data


def summarize(games,identity):
    budgets,worlds=identity["budgets"],identity["world_counts"]
    configurations=[(b,w) for b in budgets for w in worlds]
    b0,w0=budgets[0],worlds[0]
    comparisons,deltas,interactions,stages= (defaultdict(list) for _ in range(4))
    labels=defaultdict(list)
    roots=Counter()
    for game in games:
        matchup="/".join(game["spec"]["colors"])
        gid=game["spec"]["id"]
        for label in game["labels"]:
            labels[label["lane"]].append(label)
        for root in p37b.group_roots(game["labels"],identity).values():
            refs=[root[k] for k in p37b.REFERENCE]
            if any(len(p37.policy(r)[0])<2 for r in refs):
                roots["degenerate"]+=1
                continue
            roots["informative"]+=1
            stage="early" if refs[0]["turn"]<=8 else "mid" if refs[0]["turn"]<=16 else "late"
            entries={"reference-repeatability":p37b.repeatability(*refs,identity["min_q_visits"])}
            directional,times={},{}
            for b,w in configurations:
                name=cell(b,w)
                a,c=(root[f"{name}-{s}"] for s in ("a","b"))
                directional[b,w]=p37b.directional_reference((a,c),refs,identity["min_q_visits"])
                times[b,w]=mean((a["elapsed_ns"],c["elapsed_ns"]))
                entries[name+"/independent-reference"]=p37b.average_metrics(directional[b,w])
                entries[name+"/repeatability"]=p37b.repeatability(a,c,identity["min_q_visits"])
            for name,row in entries.items():
                comparisons[name].append((matchup,gid,row))
                stages[stage+"/"+name].append((matchup,gid,row))

            def contrast(name,a,c):
                row=p37b.paired_directional_delta(directional[a],directional[c])
                row["elapsed_ratio"]=times[a]/times[c] if times[c] else None
                deltas[name].append((matchup,gid,row))

            for b,w in configurations:
                name=cell(b,w)
                if (b,w)!=(b0,w0):
                    contrast(f"baseline/{name}-minus-{cell(b0,w0)}",(b,w),(b0,w0))
                if b!=b0:
                    contrast(f"budget/{name}-minus-{cell(b0,w)}",(b,w),(b0,w))
                if w!=w0:
                    contrast(f"worlds/{name}-minus-{cell(b,w0)}",(b,w),(b,w0))
                if b!=b0 and w!=w0:
                    row=interaction([directional[k] for k in ((b,w),(b,w0),(b0,w),(b0,w0))])
                    interactions[f"{name}-minus-{cell(b,w0)}-minus-{cell(b0,w)}+{cell(b0,w0)}"].append(
                        (matchup,gid,row))

    def estimates(groups,fields):
        return {name:{f:p37.clustered(rows,f) for f in fields} for name,rows in sorted(groups.items())}
    support=("q_gap_pair_support","rank_pair_support")
    work={}
    for b,w in configurations:
        name=cell(b,w)
        rows=labels[name+"-a"]+labels[name+"-b"]
        work[name]=p37b.work_summary(rows)
        work[name]["nominal_trajectories_per_world"]=b/w
        work[name]["mean_trajectories_per_admitted_world"]=mean(
            r["trajectories"]/r["worlds"] for r in rows) if rows else None
    work["reference"]=p37b.work_summary(labels[p37b.REFERENCE[0]]+labels[p37b.REFERENCE[1]])
    return dict(design={k:identity[k] for k in ("budgets","world_counts","reference_iterations",
                    "reference_worlds","depth","settlement","min_q_visits","seed","worlds",
                    "driver_iterations","games_per_matchup","roots_per_game","stride","limits")},
        library_sha256=identity.get("library_sha256"),games=len(games),
        statuses=dict(Counter(g["report"]["status"] for g in games)),roots=dict(roots),
        driver_controls=sum(all(g["control"].values()) for g in games),
        p37b_matched_games=sum(bool(g.get("p37b_control")) for g in games),
        comparisons=estimates(comparisons,p37b.FIELDS),
        paired_deltas=estimates(deltas,(*p37b.DELTA,*support,"elapsed_ratio")),
        interaction_effects=estimates(interactions,(*p37b.DELTA,*support)),
        comparisons_by_stage=estimates(stages,p37b.DELTA),
        work=work,driver_control_ns=sum(g["control_elapsed_ns"] for g in games),
        probe_match_elapsed_ns=sum(g["elapsed_ns"] for g in games),
        warnings=["References are noisy high-budget UCT estimates, not perfect-play labels.",
                  "One root contributes at most one averaged observation to each metric; bootstrap clusters whole driver games.",
                  "Contrasts are candidate minus comparator; lower union_tv and signed q_gap, higher agreement and rank are preferred.",
                  "Q/rank contrasts and interactions use common directional support; inspect support before interpreting them.",
                  "Interaction is a difference of differences, not an absolute strength estimate.",
                  "Intervals are exploratory marginal intervals, not multiplicity-corrected.",
                  "Nominal trajectories/world and admitted slots are ratios, not proof of equal allocation or unique worlds.",
                  "Fixed trajectories do not imply fixed CPU cost; inspect elapsed time, advances and rollout caps.",
                  "Probe results screen configurations; confirm playing strength on independent paired arena deals."])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--matchup",choices=["/".join(pair) for pair in p37.PAIRINGS])
    p.add_argument("--games-per-matchup",type=p37.positive,default=2)
    p.add_argument("--driver-iterations",type=p37.positive,default=32)
    p.add_argument("--driver-worlds",type=p37.positive,default=4)
    p.add_argument("--budgets",type=p37.positive,nargs="+",default=[512,2048,4096])
    p.add_argument("--world-counts",type=p37.positive,nargs="+",default=[4,16,64])
    p.add_argument("--reference-worlds",type=p37.positive,default=64)
    p.add_argument("--reference-iterations",type=p37.positive,default=8192)
    p.add_argument("--depth",type=p37.positive,default=12)
    p.add_argument("--settlement",type=int,default=8)
    p.add_argument("--turn-limit",type=p37.positive,default=50)
    p.add_argument("--decision-limit",type=p37.positive,default=8000)
    p.add_argument("--roots-per-game",type=p37.positive,default=3)
    p.add_argument("--stride",type=p37.positive,default=8)
    p.add_argument("--min-q-visits",type=p37.positive,default=8)
    p.add_argument("--seed",type=int,default=3200000000)
    p.add_argument("--jobs",type=p37.positive,default=4)
    p.add_argument("--p37b-control",type=Path,help="Optional exact replay audit against P37b game files")
    args=p.parse_args()
    args.pairings=[tuple(args.matchup.split("/"))] if args.matchup else p37.PAIRINGS
    b,w=args.budgets,args.world_counts
    if not (b==sorted(set(b)) and w==sorted(set(w)) and len(b)>=2 and len(w)>=2
            and 2*len(b)*len(w)+2<=32 and max(w)<=min(64,min(b),args.reference_worlds)
            and max(b)<args.reference_iterations<=1000000
            and args.reference_worlds<=64 and args.reference_iterations>=args.reference_worlds
            and 1<=args.driver_worlds<=min(64,args.driver_iterations)
            and args.driver_iterations<=1000000 and 1<=args.depth<=128 and 0<=args.settlement<=64
            and 0<=args.seed<2**32-100000 and args.games_per_matchup<10000):
        p.error("Invalid crossed grid (at most 32 native lanes), budget, seeds or search configuration")
    dll=p37b.bind(args.library)
    identity=dict(version=1,library_sha256=p37.digest(args.library),script_sha256=p37.digest(__file__),
        p37_script_sha256=p37.digest(p37.__file__),p37b_script_sha256=p37.digest(p37b.__file__),
        backend="uct-uniform-mana",model=None,open_lists=False,pairings=[list(pair) for pair in args.pairings],
        rosters=p37.roster_ids(dll,args.rosters,sorted({c for pair in args.pairings for c in pair})),
        seed=args.seed,games_per_matchup=args.games_per_matchup,driver_iterations=args.driver_iterations,
        worlds=args.driver_worlds,budgets=b,world_counts=w,reference_worlds=args.reference_worlds,
        reference_iterations=args.reference_iterations,lanes=label_lanes(b,w,args.reference_worlds,args.reference_iterations),
        depth=args.depth,settlement=args.settlement,limits=[args.turn_limit,args.decision_limit],
        stride=args.stride,roots_per_game=args.roots_per_game,min_q_visits=args.min_q_visits)
    if args.p37b_control:
        identity["p37b_control_manifest_sha256"]=verify_p37b_manifest(args.p37b_control,identity)
    manifest=args.output/"manifest.json"
    if manifest.exists():
        if p37.read_json(manifest)!=identity:
            raise ValueError("Experiment identity changed; use a different output directory")
    else:
        p37.write_json(manifest,identity)
    old=str(args.p37b_control.resolve()) if args.p37b_control else None
    tasks=[(*t,old) for t in p37.tasks(args,identity)]
    games=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            game=future.result()
            games.append(game)
            print(f"{i}/{len(tasks)} {game['spec']['colors']} {game['report']['status']} "
                  f"labels={len(game['labels'])}",flush=True)
    summary=summarize(sorted(games,key=lambda g:g["spec"]["id"]),identity)
    p37.write_json(args.output/"summary.json",summary)
    print(json.dumps(summary,indent=2,allow_nan=False))
    if not summary["roots"].get("informative"):
        raise ValueError("No informative matched roots; increase sampling")


if __name__=="__main__":
    main()
