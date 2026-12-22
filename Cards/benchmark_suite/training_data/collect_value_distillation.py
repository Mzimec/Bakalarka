"""P34: collect paired student features and fixed teacher values at real MCTS roots/leaves."""
import argparse
from collections import Counter
import ctypes as c
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from benchmark_fitting import TOOLS, positive_int, write_report
from benchmark_value_path import (ValuePath, DecisionObserver, DecisionTrace, behavior_schedule, read_path)
from benchmark_leaf_distribution import report_identity
from leaf_distribution import Reservoir, stage
from value_path_diagnostics import PATH_STAGES, PATH_STATUSES


class DistillationSample(c.Structure):
    _fields_ = [("student", ValuePath), ("teacher_status", c.c_int32), ("teacher_value", c.c_double)]


DistillationObserver = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(DistillationSample))
MODES = ("teacher", "learner", "mixed")
KINDS = ("live_search", "final_leaf")


def schedule(pairings, train_seed, validation_seed, arena_seed, train_pairs, validation_pairs, arena_pairs):
    result = []
    seed_sets = {}
    for split, start, repeats in (("train", train_seed, train_pairs),
                                  ("validation", validation_seed, validation_pairs),
                                  ("arena", arena_seed, arena_pairs)):
        if not 0 < repeats < 10000:
            raise ValueError("Pairs per matchup must be in [1,9999]")
        seeds = {start+10000*i+j for i in range(len(pairings)) for j in range(repeats)}
        if not all(0 <= seed < 2**32 for seed in seeds):
            raise ValueError("Seed schedule exceeds native uint32")
        if any(seeds & old for old in seed_sets.values()):
            raise ValueError("Training, validation and arena seeds must be disjoint")
        seed_sets[split] = seeds
        if split == "arena":
            continue
        for mode in MODES:
            for colors, seed, starter, seats in behavior_schedule(pairings,start,repeats,mode):
                result.append(dict(id=len(result), split=split, mode=mode, colors=list(colors),
                                   seed=seed, starter=starter, seats=list(seats)))
    return result, seed_sets


def bind_distillation(native):
    dll = native._library
    common = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
              c.POINTER(native._Report))
    play = dll.cards_play_candidate_value_distillation_match
    play.argtypes = common+(c.POINTER(native.CandidateSearchOptions), c.c_void_p, c.c_void_p,
                           DistillationObserver, DecisionObserver, c.c_void_p, c.c_int)
    play.restype = c.c_int
    control = dll.cards_play_candidate_match
    control.argtypes = common+(DecisionObserver, c.c_void_p, c.c_int64, c.POINTER(native.CandidateSearchOptions))
    control.restype = c.c_int
    return play, control


def source_manifest(native, args):
    manifest = json.loads((args.data/"dataset.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 5 or native.digest(args.teacher) != manifest["teacher_sha256"]:
        raise ValueError("Need the original Schema 5 collection teacher")
    model = native.load_training_model(args.checkpoint)
    if (native.checkpoint_schema(args.checkpoint,model) != 5 or
            model.stack_context != manifest.get("stack_context","none") or model.value_objective != "mse"):
        raise ValueError("Checkpoint does not match the Schema 5 archive")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"source.pv"
        native.export_tactical(model,path,manifest["feature_flags"]|1,5)
        if native.digest(path) != native.digest(args.model):
            raise ValueError("Checkpoint does not reproduce the student .pv")
    return manifest, model


def shard_path(output, spec):
    return output/spec["split"]/f'{spec["id"]:05d}.npz'


def existing_game(np, path, spec):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["metadata"]))
        if meta["game"] != spec or len(archive["target"]) != meta["retained"]:
            raise ValueError(f"Existing shard does not match schedule: {path}")
        return meta


def collect_game(args, native, student, teacher, spec, play, production, options, open_lists, model, parity):
    np = native.np
    budget = (args.worlds,args.iterations,args.depth,args.settlement)
    handles = {"teacher":teacher, "learner":student}
    backend=58 if args.behavior_backend=="value" else 55
    agents = (native._Agent*2)(*[native._Agent(backend,3,*budget,handles[role]) for role in spec["seats"]])
    colors, seed, starter = spec["colors"], spec["seed"], spec["starter"]
    report, trace = native._Report(), DecisionTrace()
    samples = {(kind,band):Reservoir(args.roots_per_game_band if kind==KINDS[0] else args.leaves_per_game_band,
                                     args.sample_seed+spec["id"]*31+kind_idx*3+band)
               for kind_idx,kind in enumerate(KINDS) for band in range(3)}
    counts, errors = Counter(), []
    width = model.weights["wv"].size

    @DistillationObserver
    def observe(_, pointer):
        if errors:
            return
        try:
            pair=pointer.contents
            p=pair.student
            if (not 0<=p.stage<len(PATH_STAGES) or not 0<=p.observation.status<len(PATH_STATUSES)
                    or not 0<=pair.teacher_status<len(PATH_STATUSES)):
                raise ValueError("Invalid paired observation enum")
            kind=PATH_STAGES[p.stage]
            if kind not in KINDS:
                raise ValueError("Unexpected distillation stage")
            status=PATH_STATUSES[p.observation.status]
            label_status=PATH_STATUSES[pair.teacher_status]
            counts[f"{kind}/{status}/{label_status}"]+=1
            if status!="ok" or label_status!="ok":
                return  # Neither terminal nor failed rows receive synthetic labels.
            target=float(pair.teacher_value)
            if not np.isfinite(target) or abs(target)>1.000000000001:
                raise ValueError("Invalid teacher label")
            reservoir=samples[(kind,stage(p.observation.turn))]
            index=reservoir.reserve()
            if index is None:
                return
            row=read_path(np,p,width)
            row["target"]=target
            reservoir.store(index,row)
        except Exception as error:
            errors.append(error)

    started=perf_counter()
    game=native.create_game(colors,seed,starter,open_lists)
    ok=play(c.byref(game),agents,args.turn_limit,args.decision_limit,c.byref(report),options,
            student,teacher,observe,trace.callback,None,args.stride)
    if errors:
        raise errors[0]
    trace_summary=trace.summary()
    if not ok or not 0<=report.status<=3 or trace.count!=sum(report.decisions):
        raise RuntimeError(f"Distillation match failed: {spec}, {report_identity(report)}")
    if any(seat.get("heuristic_priors",0) or seat.get("heuristic_values",0) for seat in trace.work):
        raise RuntimeError("Behavior search used a heuristic fallback; no shard committed")
    if args.behavior_backend=="value" and any(s.get("neural_priors",0) for s in trace.work):
        raise RuntimeError("Value-only behavior unexpectedly used policy inference")
    control=None
    if parity:
        control_trace, old=DecisionTrace(),native._Report()
        game=native.create_game(colors,seed,starter,open_lists)
        ok=production(c.byref(game),agents,args.turn_limit,args.decision_limit,c.byref(old),
                      control_trace.callback,None,0,options)
        control=dict(action_trace_equal=trace_summary==control_trace.summary(),
                     report_equal=report_identity(report)==report_identity(old))
        if not ok or not all(control.values()):
            raise RuntimeError(f"Instrumentation changed behavior: {spec}, {control}")

    rows=[row for reservoir in samples.values() for row in reservoir.rows]
    if not rows or not all(any(r["path_stage"]==kind for r in rows) for kind in KINDS):
        raise RuntimeError(f"No paired root or leaf labels: {spec}")
    inputs=np.stack([r["inputs"] for r in rows])
    embedding=np.stack([r["embedding"] for r in rows])
    values=np.asarray([r["value"] for r in rows],dtype=np.float64)
    targets=np.asarray([r["target"] for r in rows],dtype=np.float64)
    # This gate verifies the exact state-layer input order, not merely the value head.
    reconstructed=np.tanh(inputs@model.weights["ws"]+model.weights["bs"])
    embedding_error=float(np.max(np.abs(reconstructed-embedding)))
    value_error=float(np.max(np.abs(np.tanh(embedding@model.weights["wv"]+model.weights["bv"][0])-values)))
    if max(embedding_error,value_error)>1e-10:
        raise ValueError(f"Student forward parity failed: {embedding_error}, {value_error}")
    meta=dict(game=spec,report=report_identity(report),trace=trace_summary,control=control,
              attempts=dict(counts),retained=len(rows),state_error=embedding_error,value_error=value_error,
              wall_seconds=perf_counter()-started)
    fields=dict(inputs=inputs,embedding=embedding,student_value=values,target=targets,
                kind=np.asarray([KINDS.index(r["path_stage"]) for r in rows],dtype=np.int8),
                metadata=np.asarray(json.dumps(meta,sort_keys=True)))
    for field in ("turn","phase","decision","viewer","actor","root_id","world_index","trajectory"):
        fields[field]=np.asarray([r[field] for r in rows],dtype=np.int32)
    return meta, fields


def run(args):
    sys.path.insert(0,str(TOOLS))
    import train_native as native
    np=native.np
    manifest,model=source_manifest(native,args)
    games,seed_sets=schedule(native.PAIRINGS,args.train_seed,args.validation_seed,args.arena_seed,
                             args.train_pairs,args.validation_pairs,args.arena_pairs)
    archive_seeds=set()
    for path in sorted(args.data.glob("*.npz")):
        with np.load(path,allow_pickle=False) as shard:
            if "seeds" in shard:
                archive_seeds.update(map(int,shard["seeds"]))
    if not archive_seeds or any(archive_seeds & values for values in seed_sets.values()):
        raise ValueError("Missing archive seed metadata or overlap with new game seeds")
    budget=[args.worlds,args.iterations,args.depth,args.settlement]
    identity=dict(version=1,archive_sha256=native.digest(args.data/"dataset.json"),
        student_sha256=native.digest(args.model),checkpoint_sha256=native.digest(args.checkpoint),
        teacher_sha256=native.digest(args.teacher),library_sha256=native.digest(args.library),
        feature_flags=manifest["feature_flags"]|1,hidden=model.hidden,open_lists=bool(manifest.get("open_lists",False)),
        budget=budget,limits=[args.turn_limit,args.decision_limit],candidate_mode="ranked",candidate_settings=[0,0,1],
        behavior_backend=args.behavior_backend,
        stride=args.stride,roots_per_game_band=args.roots_per_game_band,leaves_per_game_band=args.leaves_per_game_band,
        sample_seed=args.sample_seed,arena_seed=args.arena_seed,arena_pairs=args.arena_pairs,
        collection_seeds={k:sorted(v) for k,v in seed_sets.items()},games=games)
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    spec_file=output/"collection.json"
    if spec_file.exists():
        if json.loads(spec_file.read_text(encoding="utf-8"))!=identity:
            raise ValueError("Resume configuration differs; choose another output directory")
    else:
        write_report(spec_file,identity)
    if not (output/"completed.json").exists():
        for split in ("train","validation"):
            (output/split).mkdir(exist_ok=True)
    native.initialize(args.library,args.model.resolve(),tuple(budget),True,schema=5)
    teacher=None
    try:
        teacher=native.load_model(native._library,args.teacher.resolve(),(5,))
        play,production=bind_distillation(native)
        options=(native.CandidateSearchOptions*2)(*[native.CandidateSearchOptions(0,0,1) for _ in range(2)])
        controlled=set()
        records=[]
        for spec in games:
            path=shard_path(output,spec)
            key=tuple(spec["seats"])
            if path.exists():
                meta=existing_game(np,path,spec)
            else:
                meta,fields=collect_game(args,native,native._encoder,teacher,spec,play,production,options,
                                         identity["open_lists"],model,key not in controlled)
                temporary=path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream,**fields)
                temporary.replace(path)
            if meta["control"]:
                if not all(meta["control"].values()):
                    raise ValueError("Resumed game failed instrumentation parity")
                controlled.add(key)
            records.append(meta)
            print(f'{spec["id"]+1}/{len(games)} {spec["split"]}/{spec["mode"]} '
                  f'{spec["seed"]} status={meta["report"]["status"]} rows={meta["retained"]}',flush=True)
        if len(controlled)!=4:
            raise ValueError("Missing parity for a behavior seat assignment")
        if not (output/"completed.json").exists():
            write_report(output/"completed.json",dict(games=len(records),rows=sum(r["retained"] for r in records),
                controls=[r["control"] for r in records if r["control"]],
                state_error=max(r["state_error"] for r in records),value_error=max(r["value_error"] for r in records),
                statuses=dict(Counter(f'{r["game"]["split"]}/{r["game"]["mode"]}/{r["report"]["status"]}' for r in records)),
                attempts=dict(sum((Counter(r["attempts"]) for r in records),Counter()))))
    finally:
        if teacher:
            native._library.cards_pooled_model_destroy(teacher)
        native._library.cards_pooled_model_destroy(native._encoder)
        native._encoder=None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("library","data","checkpoint","model","teacher","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name,default in (("worlds",4),("iterations",128),("depth",12),("settlement",8),("stride",8),
                         ("turn-limit",50),("decision-limit",8000),("train-seed",3900001400),
                         ("validation-seed",4000001400),("arena-seed",4100001400),("train-pairs",1),
                         ("validation-pairs",1),("arena-pairs",2),("roots-per-game-band",32),
                         ("leaves-per-game-band",64),("sample-seed",83)):
        parser.add_argument(f"--{name}",type=positive_int,default=default)
    parser.add_argument("--behavior-backend",choices=("full","value"),default="value",
                        help="value-only matches the primary P34 arena; full matches P33b")
    run(parser.parse_args())


if __name__=="__main__":
    main()
