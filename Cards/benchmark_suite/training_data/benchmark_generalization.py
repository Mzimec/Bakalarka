"""P36: clean deck holdout, matched labels, identity/local/context representation ablation.

Run collect -> fit -> test -> arena, or all. Training never consumes test
shards. Native UCT teacher has no learned parameters. Uses P35 match ABI.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from benchmark_fitting import TOOLS, positive_int
from arena_policy_value_confirmation import (PAIRINGS, atomic_json, read_json, digest,
    make_specs, init_worker, worker, summarize, stratified_ci)

COLORS = tuple(dict.fromkeys(color for pair in PAIRINGS for color in pair))
LANES = {"identity": 246, "local": 118, "context": 112}  # collection flags; history added on export
PARTITIONS = ("fit", "seen", "held")
PHASES = ("collect", "fit", "test", "arena")
LABEL_FIELDS = ("seeds", "seats", "outcome", "turn", "phase", "decision", "decision_id",
    "context_flags", "sample_buckets", "timing_pair", "visits", "q", "root_value",
    "actions_offsets", "actions", "policy_weight", "value_weight", "search_trajectories",
    "completed_games", "skipped_limits")


def runtime():
    sys.path.insert(0, str(TOOLS))
    import train_native as native
    return native


def lock(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Experiment identity changed: {path}")
    else:
        atomic_json(path, data)


def roster_split(rosters, held):
    retained = [list(pair) for pair in PAIRINGS if held not in pair]
    test = [list(pair) for pair in PAIRINGS if held in pair]
    known = {card["id"] for color in COLORS if color != held for card in rosters[color]}
    unknown = {card["id"] for card in rosters[held]} - known
    if not unknown:
        raise ValueError("Held deck has no exclusive native card definitions")
    return retained, test, sorted(known), sorted(unknown)


def plan(args, native):
    if args.seed < 1 or args.seed + 110_000_000 >= 2**32:
        raise ValueError("Seed leaves insufficient uint32 space for all partitions")
    if min(args.train_games, args.validation_games, args.test_games) < 2:
        raise ValueError("Use at least two games per matchup per split")
    if max(args.train_games, args.validation_games, args.test_games) > 9999 or args.arena_pairs > 9999:
        raise ValueError("Match schedule would overlap")
    dll = native.bind(args.library)
    rosters = {}
    for color in COLORS:
        roster = []
        for name, count in native.load_arena_starter(color).cards:
            raw = name.encode("utf-8")
            definition = dll.cards_definition_id(raw, len(raw))
            if not definition:
                raise ValueError(f"Card absent from DLL: {name}")
            roster.append(dict(name=name, id=definition, copies=int(count)))
        rosters[color] = roster
    retained, held, known, unknown = roster_split(rosters, args.holdout)
    base = len(native.semantic_bundles(dll))
    catalog = native.semantic_bundles(dll, identity=True)
    identity_count = len(catalog) - base
    if not any(card["id"] in unknown and card["name"].casefold() not in ("plains","island","swamp","mountain","forest","wastes") for card in rosters[args.holdout]):
        raise ValueError("Held deck must contain an exclusive nonbasic card")
    if not identity_count or max(card["id"] for roster in rosters.values() for card in roster) > identity_count:
        raise ValueError("Identity bundle catalog does not cover roster")
    return dict(version=1, library_sha256=digest(args.library), driver_sha256=digest(Path(__file__)),
        trainer_sha256=digest(TOOLS/"train_native.py"), holdout=args.holdout, rosters=rosters,
        retained_matchups=retained, held_matchups=held, known_ids=known, unknown_ids=unknown,
        identity_base=base, identity_count=identity_count, lanes=LANES,
        unknown_nonbasic_ids=[card["id"] for card in rosters[args.holdout] if card["id"] in unknown
            and card["name"].casefold() not in ("plains","island","swamp","mountain","forest","wastes")],
        seed=args.seed, seeds=dict(fit=args.seed, seen=args.seed+30_000_000,
                                  held=args.seed+60_000_000, arena=args.seed+90_000_000),
        train_games=args.train_games, validation_games=args.validation_games, test_games=args.test_games,
        arena_pairs=args.arena_pairs, budget=[4,128,12,8], limits=[80,8000],
        candidate_settings=[0,0,1], open_lists=False, epochs=args.epochs, hidden=32,
        init_seed=731, learning_rate=.001, batch_size=64,
        teacher="uct-uniform-mana", teacher_sha256=None)


def lane_dir(root, lane, part):
    return root/"data"/lane/part


def model_paths(root, lane):
    return (root/"fit"/lane/"h32.npz", root/"fit"/lane/"h32.pv")


def collect_options(root, library, config, lane, part, jobs):
    fit = part == "fit"
    command = [sys.executable, str(TOOLS/"train_native.py"), "collect", "--library", str(library),
        "--output", str(lane_dir(root,lane,part)), "--schema", "5", "--stack-context", "entity-mean",
        "--teacher", config["teacher"], "--seed", str(config["seeds"][part]),
        "--games-per-matchup", str(config["train_games"] if fit else 0),
        "--validation-games", str(config["validation_games"] if fit else config["test_games"]),
        "--holdout-deck" if part=="held" else "--generalization-deck", config["holdout"],
        "--worlds","4","--iterations","128","--depth","12","--turn-limit","80","--decision-limit","8000",
        "--examples-per-seat","3","--tactical-per-seat","2","--value-only-per-seat","8",
        "--shard-size","8","--jobs",str(jobs),"--mask-cutoffs","--collection-diagnostics",
        "--skip-untap-features","--compound-move-features","--pregame-features"]
    if lane != "context":
        command += ["--no-deck-features", "--no-live-features"]
    if lane == "identity":
        command += ["--identity-semantics"]
    return command


def execute(command):
    print(" ".join(map(str,command)),flush=True)
    subprocess.run(command,check=True)


def expected_shards(config, part):
    train = config["train_games"] if part=="fit" else 0
    validation = config["validation_games"] if part=="fit" else config["test_games"]
    return {f"{split}-{'-'.join(colors)}-{start:04}.npz": min(8, n-start)
            for split,n,pairs in (("train",train,config["retained_matchups"]),
                                     ("validation",validation,config["held_matchups"] if part=="held" else config["retained_matchups"]))
            for colors in pairs for start in range(0,n,8)}


def label_digest(data, fields):
    import hashlib
    out=hashlib.sha256()
    for name in fields:
        a=np.ascontiguousarray(data[name])
        out.update(name.encode())
        out.update(str(a.shape).encode())
        out.update(a.dtype.str.encode())
        out.update(a.tobytes())
    return out.hexdigest()


def attempt_schedule(config, part, name, attempts, count):
    split,first,second,start = name[:-4].split("-")
    pair = PAIRINGS.index((first,second))
    offset = config["seeds"][part]+pair*2_000_000+(split=="validation")*1_000_000+int(start)
    # mask_cutoffs retains capped games rather than replacing them with new seeds.
    if len(attempts)!=count or not np.array_equal(attempts[:,0],np.arange(offset,offset+count)):
        raise ValueError(f"Unexpected game seed schedule: {name}")
    if not np.isin(attempts[:,1],(0,1,2,3)).all():
        raise ValueError(f"Aborted or unsupported game: {name}")
    return attempts[:,0].astype(np.uint32)


def exposed_rows(data, base, n, unseen):
    """IDs in the actor-visible physical, ability and stack entity rows."""
    e = data["entities_index"][:,1]
    if np.any((e>0)&(e<base)) or np.any(e>=base+n):
        raise ValueError("Identity lane has a non-identity card/entity bundle")
    a = data["actions_index"][:,1]
    if np.any((a>0)&(a<base)) or np.any(a>=base+n):
        raise ValueError("Identity lane has a non-identity action bundle")
    if np.any(data["arguments_index"][:,3]):
        raise ValueError("Identity lane has static semantic arguments")
    ids = e-base+1
    offsets = data["entities_offsets"]
    result=np.array([np.isin(ids[lo:hi],unseen).any() for lo,hi in zip(offsets[:-1],offsets[1:])],dtype=bool)
    action_ids=a-base+1
    return result, sorted(set(map(int,ids[ids>0])) | set(map(int,action_ids[action_ids>0])))


def audit_partition(root, config, part):
    """Verify exact labels, sample identity, all scheduled seeds and unseen-card exclusion."""
    expected=expected_shards(config,part)
    report=dict(lanes={},games=0,rows=0,unknown_rows=0,
                unknown_games=0,unknown_ids_observed=[],statuses={})
    baseline={}
    seeds=set()
    unseen_games=set()
    unseen_ids=set()
    statuses=Counter()
    usable=defaultdict(Counter)
    for lane,flags in LANES.items():
        directory=lane_dir(root,lane,part)
        manifest=read_json(directory/"dataset.json")
        validation=config["held_matchups"] if part=="held" else config["retained_matchups"]
        checks=dict(native=config["library_sha256"],schema=5,feature_flags=flags,teacher=config["teacher"],
            teacher_sha256=None,seed=config["seeds"][part],games=config["train_games"] if part=="fit" else 0,
            validation_games=config["validation_games"] if part=="fit" else config["test_games"],
            train_matchups=["/".join(pair) for pair in config["retained_matchups"]],
            validation_matchups=["/".join(pair) for pair in validation],budget=config["budget"],
            match_limits=config["limits"],mask_cutoffs=True,open_lists=False,stack_context="entity-mean",
            examples=3,tactical_per_seat=2,value_only_per_seat=8,games_per_shard=8)
        if (any(manifest.get(k)!=v for k,v in checks.items())
                or any(manifest.get(k) for k in ("opponents","opponent_sha256","strict_neural","self_play_exploration",
                                               "cutoff_value","tiered_budgets","validation_tiered_budgets","completed_q"))):
            raise ValueError(f"Wrong collection configuration for {part}/{lane}")
        if set(p.name for p in directory.glob("train-*.npz"))|set(p.name for p in directory.glob("validation-*.npz")) != set(expected):
            raise ValueError(f"Missing or unexpected shards in {part}/{lane}")
        if manifest["collection_attempt_fields"][-1]!="cpu_ns":
            raise ValueError("Unexpected attempt schema")
        fingerprints={}
        for name,count in expected.items():
            path=directory/name
            with np.load(path,allow_pickle=False) as data:
                if int(data["completed_games"])!=count or int(data["skipped_limits"])!=0:
                    raise ValueError(f"Wrong game count: {path}")
                attempts=data["collection_attempts"]
                game_seeds=attempt_schedule(config,part,name,attempts,count)
                if not np.isin(data["seeds"],game_seeds).all() or not len(data["outcome"]):
                    raise ValueError(f"Missing examples or unscheduled seed: {path}")
                labels=label_digest(data,LABEL_FIELDS)
                # Compare gameplay work, not runtime. Same untrained teacher and seeds.
                control=label_digest({"attempts":attempts[:,:-1]},("attempts",))
                if lane=="identity":
                    baseline[name]=(labels,control)
                    if seeds.intersection(map(int,game_seeds)):
                        raise ValueError("Repeated game seed")
                    seeds.update(map(int,game_seeds))
                    statuses.update(map(int,attempts[:,1]))
                    exposure,observed=exposed_rows(data,config["identity_base"],config["identity_count"],config["unknown_nonbasic_ids"])
                    seen=set(observed)&set(config["unknown_ids"])
                    if part!="held" and seen:
                        raise ValueError(f"Held card appeared in {part}: {seen}")
                    unseen_ids.update(seen)
                    unseen_games.update(map(int,data["seeds"][exposure]))
                    report["unknown_rows"]+=int(exposure.sum())
                    report["rows"]+=len(data["outcome"])
                    report["games"]+=count
                    matchup=name.rsplit("-",1)[0]
                    for metric in ("value_weight","policy_weight"):
                        usable[matchup][metric]+=int(np.count_nonzero(data[metric]))
                elif baseline[name]!=(labels,control):
                    raise ValueError(f"Non-matched collection labels or behavior: {part}/{lane}/{name}")
            fingerprints[name]=digest(path)
        report["lanes"][lane]=dict(manifest_sha256=digest(directory/"dataset.json"),shards=fingerprints)
    if any(not c["policy_weight"] or not c["value_weight"] for c in usable.values()):
        raise ValueError(f"At least one matchup has no usable terminal or policy examples: {part}")
    if part=="held" and not report["unknown_rows"]:
        raise ValueError("Held test did not expose a held-out nonbasic card")
    report.update(usable_rows={k:dict(v) for k,v in usable.items()},
                  unknown_ids_observed=sorted(unseen_ids),unknown_games=len(unseen_games),
                  statuses={str(k):v for k,v in sorted(statuses.items())},seeds=sorted(seeds))
    return report


def collect_partition(root, library, config, part, jobs):
    for lane in LANES:
        execute(collect_options(root,library,config,lane,part,jobs))
    result=audit_partition(root,config,part)
    lock(root/f"{part}-audit.json",result)
    return result


def fit_models(root, library, config):
    fit=audit_partition(root,config,"fit")
    lock(root/"fit-audit.json",fit)
    if (root/"frozen-models.json").exists():
        return frozen_models(root,config)
    if (root/"seen-audit.json").exists() or (root/"held-audit.json").exists():
        raise ValueError("Test data already opened; do not refit after test evaluation")
    results={}
    initial=None
    native=runtime()
    for lane,flags in LANES.items():
        checkpoint,model=model_paths(root,lane)
        metrics=checkpoint.with_suffix(".metrics.json")
        command=[sys.executable,str(TOOLS/"train_native.py"),"train","--library",str(library),
            "--data",str(lane_dir(root,lane,"fit")),"--checkpoint",str(checkpoint),"--model",str(model),
            "--hidden","32","--seed",str(config["init_seed"]),"--epochs",str(config["epochs"]),
            "--batch-size","64","--learning-rate",".001","--relation-pooling","mean","--mean-entity-groups",
            "--fit-kernels","combined","--value-objective","mse","--resume-fit",
            "--archive-weights",str(root/"fit"/lane/"weights")]
        lock(root/"fit"/lane/"command.json",dict(args=command,shards=fit["lanes"][lane]))
        if not (checkpoint.exists() and model.exists() and metrics.exists()):
            execute(command)
        header=struct.unpack("<8sIIIII",model.read_bytes()[:28])
        if header!=(b"CARDPV10",32,flags|1,5,1,2):
            raise ValueError(f"Unexpected model export header: {lane}: {header}")
        init_path=root/"fit"/lane/"weights"/"initial.npz"
        init_weights=native.load_training_model(init_path).weights
        if initial is None:
            initial={k:v.copy() for k,v in init_weights.items()}
        elif set(initial)!=set(init_weights) or any(not np.array_equal(initial[k],init_weights[k]) for k in initial):
            raise ValueError("Representations do not share identical initial model weights")
        details=read_json(metrics)
        if details["dataset_sha256"]!=fit["lanes"][lane]["manifest_sha256"]:
            raise ValueError("Fit metrics use a different dataset")
        if len(details["epochs"])!=config["epochs"]+1 or details["stopped_early"]:
            raise ValueError("Incomplete fixed-epoch fit")
        results[lane]=dict(checkpoint_sha256=digest(checkpoint),model_sha256=digest(model),
                           metrics_sha256=digest(metrics),initial_sha256=digest(init_path),best_epoch=details["best_epoch"],
                           validation=details["epochs"][details["best_epoch"]])
    lock(root/"frozen-models.json",results)
    return results


def frozen_models(root,config):
    locked=read_json(root/"frozen-models.json")
    if audit_partition(root,config,"fit")!=read_json(root/"fit-audit.json"):
        raise ValueError("Fitting data changed")
    for lane in LANES:
        checkpoint,model=model_paths(root,lane)
        if digest(checkpoint)!=locked[lane]["checkpoint_sha256"] or digest(model)!=locked[lane]["model_sha256"]:
            raise ValueError("Frozen weights changed")
    return locked


def game_metrics(rows):
    by_game=defaultdict(list)
    for key,value in rows:
        by_game[key].append(value)
    return {key:float(np.mean(values)) for key,values in by_game.items()}


def metric_summary(items):
    return dict(games=len(items),mean=float(np.mean(list(items.values()))) if items else None,
                bootstrap_95=stratified_ci(sorted(items.items())))


def delta_metrics(left,right):
    if set(left)!=set(right):
        raise ValueError("Model metrics do not use matched test games")
    # Positive improvement means lower prediction error in the left lane.
    result=metric_summary({key:right[key]-left[key] for key in left})
    result["positive_signal"]=bool(result["bootstrap_95"] and result["bootstrap_95"][0]>0)
    return result


def score_partition(root, library, config, part, native):
    dll=native.bind(library)
    all_scores={}
    for lane in LANES:
        semantics=native.semantic_bundles(dll,identity=lane=="identity")
        checkpoint,_=model_paths(root,lane)
        model=native.load_training_model(checkpoint)
        model.configure_fitting("combined",semantics)
        rows=defaultdict(list)
        for name in sorted(expected_shards(config,part)):
            path=lane_dir(root,lane,part)/name
            _,first,second,_=name[:-4].split("-")
            with np.load(lane_dir(root,"identity",part)/name,allow_pickle=False) as data:
                exposure,_=exposed_rows(data,config["identity_base"],config["identity_count"],config["unknown_nonbasic_ids"])
            shard=native.Shard(path,semantics,schema=5)
            if len(exposure)!=len(shard):
                raise ValueError("Test exposure and feature rows differ")
            for lo in range(0,len(shard),64):
                hi=min(len(shard),lo+64)
                batch=native.from_shards([(shard,i) for i in range(lo,hi)],model.groups)
                scores=native.evaluate(model,batch)
                if len(scores)!=hi-lo:
                    raise ValueError("Evaluation dropped rows")
                for i,score in enumerate(scores,lo):
                    key=((first,second),int(shard.data["seeds"][i]),0)
                    values=dict(policy_kl=None if score[0] is None else score[0]-score[7],value_mse=score[1])
                    for metric,value in values.items():
                        if value is not None:
                            if not np.isfinite(value):
                                raise ValueError("Nonfinite heldout prediction")
                            rows["all/"+metric].append((key,float(value)))
                            if exposure[i]:
                                rows["exposed/"+metric].append((key,float(value)))
        # Empty metrics are explicit rather than disappearing from the report.
        keys=["all/policy_kl","all/value_mse"]
        if part=="held":
            keys+=["exposed/policy_kl","exposed/value_mse"]
        all_scores[lane]={key:game_metrics(rows[key]) for key in keys}
    keys=sorted(all_scores["identity"])
    if any(set(scores)!=set(keys) for scores in all_scores.values()):
        raise ValueError("Metric coverage differs between models")
    return dict(lanes={lane:{key:metric_summary(scores[key]) for key in keys} for lane,scores in all_scores.items()},
        comparisons={f"{a}-vs-{b}":{key:delta_metrics(all_scores[a][key],all_scores[b][key]) for key in keys}
                     for a,b in (("local","identity"),("context","local"),("context","identity"))})


def evaluate_test(root, library, config, native, jobs):
    frozen=frozen_models(root,config)
    audits={part:collect_partition(root,library,config,part,jobs) for part in ("seen","held")}
    fit_seeds=set(read_json(root/"fit-audit.json")["seeds"])
    seen,held=(set(audits[part]["seeds"]) for part in ("seen","held"))
    if fit_seeds&seen or fit_seeds&held or seen&held:
        raise ValueError("Test and training seed overlap")
    out=dict(config=config,models=frozen,audits=audits,
             scores={part:score_partition(root,library,config,part,native) for part in ("seen","held")},
             note="Game-weighted errors; exposed rows contain actor-visible exclusive nonbasic cards, not a random subset.")
    atomic_json(root/"p36-test-summary.json",out)
    return out


def arena(root,library,config,jobs):
    frozen=frozen_models(root,config)
    if not (root/"p36-test-summary.json").exists():
        raise ValueError("Finish the frozen test evaluation first")
    paths={lane:str(model_paths(root,lane)[1].resolve()) for lane in LANES}
    tasks=[]
    plans=[]
    for part in ("seen","held"):
        pairings=tuple(map(tuple,config["retained_matchups"] if part=="seen" else config["held_matchups"]))
        # Reuse the global matchup indices (rather than overlapping local prefixes).
        specs=[spec for spec in make_specs(PAIRINGS,config["seeds"]["arena"],config["arena_pairs"])
               if tuple(spec["colors"]) in pairings]
        for mode in ("value","full"):
            for a,b in (("local","identity"),("context","local")):
                lane=dict(name=f"{part}-{mode}-{a}-vs-{b}",candidate=a,opponent=b,
                          candidate_mode=mode,opponent_mode=mode)
                plans.append((lane,specs))
                for spec in specs:
                    dest=root/"arena"/lane["name"]/f'{spec["id"]:05d}.json'
                    if not dest.exists():
                        tasks.append((lane,spec))
    if tasks:
        with ProcessPoolExecutor(max_workers=jobs,initializer=init_worker,
                                 initargs=(str(library),paths,config)) as pool:
            for i,g in enumerate(pool.map(worker,tasks,chunksize=1),1):
                dest=root/"arena"/g["lane"]/f'{g["spec"]["id"]:05d}.json'
                atomic_json(dest,g)
                if i%10==0 or g["error"]:
                    print(f"{i}/{len(tasks)} {g['lane']} {g['outcome']}",flush=True)
    results={}
    for lane,specs in plans:
        games=[]
        for spec in specs:
            data=read_json(root/"arena"/lane["name"]/f'{spec["id"]:05d}.json')
            if data["lane"]!=lane["name"] or data["spec"]!=spec:
                raise ValueError("Arena resume mismatch")
            games.append(data)
        result=summarize(games,lane)
        ci=result["paired_bootstrap_95"]
        bounds=result["score_bounds_all_games"]
        result["positive_strength_signal"]=bool(result["valid"] and ci and bounds and ci[0]>.5 and bounds[0]>.5)
        results[lane["name"]]=result
    out=dict(config=config,models=frozen,lanes=results,
             note="Candidate and opponent are swapped by seed. Held and seen matchups have different deck distributions.")
    atomic_json(root/"p36-arena-summary.json",out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--holdout",choices=COLORS,default="red")
    parser.add_argument("--phase",choices=(*PHASES,"all"),default="all")
    for name,default in (("seed",2800000000),("train-games",32),("validation-games",8),
                         ("test-games",12),("arena-pairs",5),("epochs",6),("jobs",4)):
        parser.add_argument("--"+name,type=positive_int,default=default)
    args=parser.parse_args()
    args.library=args.library.resolve()
    root=args.output.resolve()
    native=runtime()
    config=plan(args,native)
    lock(root/"p36-config.json",config)
    phases=PHASES if args.phase=="all" else (args.phase,)
    for phase in phases:
        if phase=="collect":
            collect_partition(root,args.library,config,"fit",args.jobs)
        elif phase=="fit":
            fit_models(root,args.library,config)
        elif phase=="test":
            evaluate_test(root,args.library,config,native,args.jobs)
        else:
            arena(root,args.library,config,args.jobs)
    print(root,flush=True)


if __name__=="__main__":
    main()
