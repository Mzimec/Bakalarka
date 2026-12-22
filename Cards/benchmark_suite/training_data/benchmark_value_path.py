"""P33a: localize Schema 5 value distribution shift without changing search.

Compare archived roots, live dense-export and search roots, admitted sampled
roots, the first actual search edge (possibly compound), and exact final leaves.
"""

import argparse
from collections import Counter
import ctypes as c
import hashlib
import struct
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from benchmark_fitting import archived_inputs, positive_int, write_report
from benchmark_leaf_distribution import (EmbeddingObserver, LeafEmbedding, LEAF_FIELDS, arrays,
                                         bind_probe, report_identity, root_sample)


class ValuePath(c.Structure):
    _fields_ = [("observation", LeafEmbedding), ("stage", c.c_int32), ("action_kind", c.c_int32),
                ("atomic_advances", c.c_int32), ("state_inputs", c.POINTER(c.c_double)),
                ("state_inputs_size", c.c_size_t), ("global_width", c.c_size_t)]


PathObserver = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(ValuePath))



# NativeDecisionEvent prefix and counters. No wall time or borrowed pointers
# enter the digest; it covers every committed action and search work counter.
class DecisionEvent(c.Structure):
    _fields_ = [(name, c.c_int32) for name in
                ("turn", "phase", "decision", "actor", "options", "kind", "card",
                 "target", "ability", "second_target", "cost_card")] + [
                ("elapsed_ns", c.c_int64)] + [(name, c.c_int32) for name in
                ("trajectories", "advances", "nodes", "covered_actions", "root_actions")] + [
                ("root_statistics", c.c_void_p), ("root_statistics_count", c.c_size_t)] + [
                (name,c.c_int32) for name in ("neural_priors", "heuristic_priors",
                 "neural_values", "heuristic_values", "history_attempts", "history_advances",
                 "history_worlds", "history_candidates", "history_draws")]


DecisionObserver = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(DecisionEvent))
COUNTERS = ("neural_priors", "heuristic_priors", "neural_values", "heuristic_values")


class DecisionTrace:
    def __init__(self):
        self.hash = hashlib.sha256()
        self.count = 0
        self.work = [Counter(), Counter()]
        self.error = None
        self.callback = DecisionObserver(self.observe)

    def observe(self, _, pointer):
        try:
            event = pointer.contents
            fields = [getattr(event, name) for name,_ in DecisionEvent._fields_
                      if name not in ("elapsed_ns", "root_statistics", "root_statistics_count")]
            self.hash.update(struct.pack("<" + "i"*len(fields), *fields))
            self.count += 1
            self.work[event.actor].update({name:getattr(event,name) for name in COUNTERS})
            return 1
        except Exception as error:
            self.error = error
            return 0

    def summary(self):
        if self.error:
            raise self.error
        return dict(sha256=self.hash.hexdigest(), decisions=self.count,
                    neural_work=[dict(seat) for seat in self.work])


def behavior_schedule(pairings, seed, repeats, mode):
    roles = {"teacher": [("teacher","teacher")], "learner": [("learner","learner")],
             "mixed": [("teacher","learner"), ("learner","teacher")],
             None: [("learner","learner")]}[mode]
    return [(colors, seed + 10_000*i + repeat, starter, seats)
            for i, colors in enumerate(pairings) for repeat in range(repeats)
            for starter in (0,1) for seats in roles]

def read_path(np, sample, width):
    from value_path_diagnostics import PATH_STAGES, PATH_STATUSES, input_blocks

    o = sample.observation
    if not 0 <= sample.stage < len(PATH_STAGES) or not 0 <= o.status < len(PATH_STATUSES):
        raise ValueError("Unknown native stage/status")
    row = {name: getattr(o, name) for name in LEAF_FIELDS}
    row.update(status=PATH_STATUSES[o.status], path_stage=PATH_STAGES[sample.stage],
               value=o.neural, material=o.material, action_kind=sample.action_kind,
               atomic_advances=sample.atomic_advances, global_width=sample.global_width)
    if o.status:
        if o.embedding_size or sample.state_inputs_size:
            raise ValueError("Failed/terminal sample exposed numeric inputs")
        return row
    _, expected = input_blocks(sample.global_width, width)
    if (o.embedding_size != width or sample.state_inputs_size != expected
            or not bool(o.embedding) or not bool(sample.state_inputs)):
        raise ValueError("Unexpected value-path buffer shape")
    row["embedding"] = np.ctypeslib.as_array(o.embedding, shape=(width,)).copy()
    row["inputs"] = np.ctypeslib.as_array(sample.state_inputs, shape=(expected,)).copy()
    if not (np.isfinite(row["embedding"]).all() and np.isfinite(row["inputs"]).all()
            and np.isfinite([o.neural, o.material]).all()):
        raise ValueError("Nonfinite native value-path sample")
    return row


def legacy_key(o):
    return o.root_id, o.world_index, o.trajectory


def legacy_tuple(np, o):
    return tuple(getattr(o, field) for field in LEAF_FIELDS) + (
        o.material, o.neural, np.ctypeslib.as_array(o.embedding, (o.embedding_size,)).tobytes()
        if o.embedding_size else b"")


def sample_paths(args, native, manifest, model, archived_seeds):
    budget = (args.worlds, args.iterations, args.depth, args.settlement)
    native.initialize(args.library, args.model.resolve(), budget, True, schema=5)
    teacher = None
    try:
        if args.behavior:
            # Load teacher on the SAME DLL as the behavior and diagnostic learner.
            teacher = native.load_model(native._library, args.teacher_model.resolve(), (5,))
        return _sample_paths(args,native,manifest,model,archived_seeds,teacher)
    finally:
        if teacher:
            native._library.cards_pooled_model_destroy(teacher)
        native._library.cards_pooled_model_destroy(native._encoder)
        native._encoder = None


def _sample_paths(args, native, manifest, model, archived_seeds, teacher):
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE
    from leaf_distribution import Reservoir, STAGES, stage
    from value_path_diagnostics import PATH_STAGES, PathDiagnostics

    np = native.np
    width = model.weights["wv"].size
    budget = (args.worlds, args.iterations, args.depth, args.settlement)
    play = getattr(native._library, "cards_play_candidate_value_path_probe")
    play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                     c.POINTER(native._Report), c.POINTER(native.CandidateSearchOptions),
                     PathObserver, c.c_void_p, c.c_int)
    play.restype = c.c_int
    independent = args.behavior is not None
    if independent:
        play = native._library.cards_play_candidate_value_path_model_probe
        play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                         c.POINTER(native._Report), c.POINTER(native.CandidateSearchOptions),
                         c.c_void_p, PathObserver, DecisionObserver, c.c_void_p, c.c_int)
        play.restype = c.c_int
        control_play = native._library.cards_play_candidate_match
        control_play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                                 c.POINTER(native._Report), DecisionObserver, c.c_void_p, c.c_int64,
                                 c.POINTER(native.CandidateSearchOptions))
        control_play.restype = c.c_int
    legacy = bind_probe(native, "cards_play_candidate_embedding_probe", EmbeddingObserver) if args.check_legacy and not independent else None
    options = (native.CandidateSearchOptions * 2)(*[native.CandidateSearchOptions(0, 0, 1) for _ in range(2)])
    open_lists = bool(manifest.get("open_lists", False))
    schedule = behavior_schedule(native.PAIRINGS,args.seed,args.pairs_per_matchup,args.behavior)
    if (args.pairs_per_matchup >= 10_000 or max(s for _,s,_,_ in schedule) >= 2**32
            or any(s in archived_seeds for _,s,_,_ in schedule)):
        raise ValueError("Overlapping or overflowing probe seed schedule")

    samples = {(name, i): Reservoir(args.samples_per_stage, args.sample_seed + 100 + 3*j+i)
               for j, name in enumerate(PATH_STAGES) for i in range(len(STAGES))}
    diagnostics = PathDiagnostics(args.pair_quantile_sample, args.sample_seed + 1000)
    games, parity, max_error = [], None, 0.
    trace_controls, controlled_roles = [], set()
    handles = {"teacher":teacher, "learner":native._encoder}
    weights, bias = model.weights["wv"], model.weights["bv"][0]

    for index, (colors, seed, starter, roles) in enumerate(schedule):
        agents = (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, handles[role])
                                       for role in roles])
        trace = DecisionTrace() if independent else None
        diagnostics.reset_game()
        game, report = native.create_game(colors, seed, starter, open_lists), native._Report()
        counts, expected, errors = Counter(), {}, []
        started = perf_counter()

        @PathObserver
        def observe(_, pointer):
            nonlocal max_error
            if errors:
                return
            try:
                sample = pointer.contents
                row = read_path(np, sample, width)
                name = row["path_stage"]
                counts[(name, row["status"])] += 1
                diagnostics.add(row)
                if row["status"] == "ok":
                    error = abs(float(np.tanh(row["embedding"] @ weights + bias)) - row["value"])
                    max_error = max(max_error, error)
                    if error > 1e-10:
                        raise ValueError("Observed embedding does not reproduce native value")
                    # Retain embedding/context only, not the larger input blocks.
                    kept = {k:v for k,v in row.items() if k != "inputs"}
                    kept.update(seed=seed, starter=starter, matchup="/".join(colors),
                                viewer_behavior=roles[row["viewer"]])
                    samples[(name, stage(row["turn"]))].add(kept)
                if index == 0 and legacy and name == "final_leaf" and row["status"] != "terminal_state":
                    key = legacy_key(sample.observation)
                    if key in expected:
                        raise ValueError("Duplicate final leaf")
                    expected[key] = legacy_tuple(np, sample.observation)
            except Exception as error:
                errors.append(error)

        common = (c.byref(game), agents, args.turn_limit, args.decision_limit, c.byref(report), options)
        if independent:
            ok = play(*common, native._encoder, observe, trace.callback, None, args.stride)
            trace_summary = trace.summary()
        else:
            ok = play(*common, observe, None, args.stride)
            trace_summary = None
        if errors:
            raise errors[0]
        if not ok or not 0 <= report.status <= 3:
            raise RuntimeError(f"Path probe failed for {colors}, {seed}: {report_identity(report)}")
        diagnostics.finish_root()
        if index == 0 and legacy:
            old_report = native._Report()
            old_game = native.create_game(colors, seed, starter, open_lists)
            compared, discrepancies = [], []

            @EmbeddingObserver
            def old_observe(_, pointer):
                o = pointer.contents
                key = legacy_key(o)
                if key in expected:
                    if legacy_tuple(np, o) != expected.pop(key):
                        discrepancies.append(key)
                    compared.append(key)

            legacy_ok = legacy(c.byref(old_game), agents, args.turn_limit, args.decision_limit,
                               c.byref(old_report), options, old_observe, None)
            parity = dict(compared_leaves=len(compared), missing_leaves=len(expected),
                          differing_leaves=len(discrepancies), match_report_equal=report_identity(report)==report_identity(old_report))
            if not legacy_ok or not compared or expected or discrepancies or not parity["match_report_equal"]:
                raise RuntimeError(f"Path probe changed the legacy search: {parity}")
        if independent:
            if trace_summary["decisions"] != sum(report.decisions):
                raise RuntimeError("Decision trace did not cover all committed actions")
            if args.check_legacy and roles not in controlled_roles:
                control_trace, control_report = DecisionTrace(), native._Report()
                control_game = native.create_game(colors, seed, starter, open_lists)
                control_ok = control_play(c.byref(control_game),agents,args.turn_limit,args.decision_limit,
                                          c.byref(control_report),control_trace.callback,None,0,options)
                check = dict(seed=seed,starter=starter,seat_roles=roles,
                    action_trace_equal=trace_summary==control_trace.summary(),
                    match_report_equal=report_identity(report)==report_identity(control_report))
                if not control_ok or not check["action_trace_equal"] or not check["match_report_equal"]:
                    raise RuntimeError(f"Independent probe changed behavior: {check}")
                trace_controls.append(check)
                controlled_roles.add(roles)
        games.append(dict(matchup="/".join(colors), seed=seed, starter=starter, seat_roles=roles,
                          decision_trace=trace_summary, **report_identity(report),
                          counts={f"{k}/{s}": n for (k,s),n in sorted(counts.items())},
                          wall_seconds=perf_counter()-started))
        print(f"Path {index+1}/{len(schedule)} {colors} {seed} {roles}: {dict(counts)}", flush=True)
    if not any(samples[("live_export",i)].seen for i in range(len(STAGES))):
        raise ValueError("No successful live-export predictions; check the diagnostic native library")
    if not samples[("live_search",0)].seen or not any(samples[("final_leaf",i)].seen for i in range(len(STAGES))):
        raise ValueError("Probe produced no early roots or successful final leaves")
    return samples, dict(budget=budget, stride=args.stride, open_lists=open_lists, games=games,
                         parity=parity, independent_trace_controls=trace_controls,
                         behavior_mode=args.behavior, candidate_mode="ranked", candidate_settings=[0,0,1],
                         strict_neural=False, match_limits=[args.turn_limit,args.decision_limit],
                         outcomes=dict(Counter(str(g["status"]) for g in games)),
                         native_embedding_value_max_error=max_error, **diagnostics.report())


def archive_forward_control(args, native, semantics, model, rows):
    """Compare same archived rows on packed value-only, reference and native dense forwards."""
    np = native.np
    dll = native.bind(args.archive_library)
    handle = native.load_model(dll, args.model.resolve(), (5,))
    errors, native_errors, hidden_errors = [], [], []
    try:
        model.configure_fitting("reference", semantics)
        for band in rows:
            # One record per shard at most, until we have eight. No full archive re-read.
            selected = {}
            for row in band:
                selected.setdefault(row["shard"], row)
                if len(selected) == 8:
                    break
            for name, row in selected.items():
                shard = native.Shard(args.data / name, semantics, schema=5)
                item = shard.item(row["row"])
                reference = model._forward([(item.state, item.actions)])
                predicted = native.predict_tactical_export(dll, handle, model, reference)
                errors.append(abs(float(reference["values"][0]) - row["value"]))
                native_errors.append(abs(float(reference["values"][0]) - float(predicted["values"][0])))
                hidden_errors.append(float(np.max(np.abs(reference["hs"][0] - row["embedding"]))))
    finally:
        dll.cards_pooled_model_destroy(handle)
        model.configure_fitting("combined", semantics)
    if not errors:
        raise ValueError("No validation rows for archive forward control")
    return dict(rows=len(errors), archive_packed_vs_reference_value_max=max(errors),
                archive_packed_vs_reference_embedding_max=max(hidden_errors),
                archive_reference_vs_native_value_max=max(native_errors))


def support_report(np, train, validation, samples, width, minimum):
    from leaf_distribution import STAGES, compare_support, decision_name, phase_name
    from value_path_diagnostics import PATH_STAGES

    def matrix(rows):
        return np.asarray([r["embedding"] for r in rows], dtype=np.float64).reshape(-1,width)

    result, saved = {}, {}
    for i, band in enumerate(STAGES):
        a,b = train[i], validation[i]
        t,v = matrix(a), matrix(b)
        for name in PATH_STAGES:
            reservoir = samples[(name,i)]
            rows = reservoir.rows
            same = [r for r in rows if r["viewer"] == r["actor"]]
            by_context = {}
            for ph, dec in sorted({(r["phase"],r["decision"]) for r in same}):
                match = lambda r: r["phase"] == ph and r["decision"] == dec
                by_context[f"{phase_name(ph)}/{decision_name(dec)}"] = compare_support(
                    matrix([r for r in a if match(r)]), matrix([r for r in b if match(r)]),
                    matrix([r for r in same if match(r)]), minimum)
            result.setdefault(band,{})[name] = dict(successful=reservoir.seen, sampled=len(rows),
                all_requests=compare_support(t,v,matrix(rows),minimum),
                viewer_is_actor=compare_support(t,v,matrix(same),minimum),
                same_phase_decision_actor=by_context,
                by_viewer_behavior={role:dict(
                    sampled=sum(r["viewer_behavior"]==role for r in rows),
                    all_requests=compare_support(t,v,matrix([r for r in rows if r["viewer_behavior"]==role]),minimum),
                    viewer_is_actor=compare_support(t,v,matrix([r for r in same if r["viewer_behavior"]==role]),minimum))
                    for role in sorted({r["viewer_behavior"] for r in rows})})
            for field in ("embedding","value","turn","phase","decision","viewer","actor","seed","starter",
                          "root_id","world_index","trajectory","action_kind","atomic_advances","viewer_behavior"):
                saved[f"{name}_{i}_{field}"] = matrix(rows) if field=="embedding" else np.asarray([r[field] for r in rows])
    return result, saved


def run(args):
    manifest, native, semantics = archived_inputs(SimpleNamespace(data=args.data,library=args.archive_library,threads=args.threads))
    np = native.np
    if args.behavior and native.digest(args.teacher_model) != manifest.get("teacher_sha256"):
        raise ValueError("Behavior teacher must match the archived collection teacher SHA-256")
    model = native.load_training_model(args.checkpoint)
    if (manifest["schema"] != 5 or native.checkpoint_schema(args.checkpoint,model)!=5
            or model.value_objective!="mse" or model.stack_context!=manifest.get("stack_context","none")):
        raise ValueError("Expected matching Schema 5 MSE archive and checkpoint")
    args.output.mkdir(parents=True,exist_ok=False)
    export = args.output/"verified-reference.pv"
    native.export_tactical(model,export,manifest["feature_flags"]|1,5)
    if native.digest(export)!=native.digest(args.model):
        raise ValueError("Checkpoint does not match model export")
    model.configure_fitting("combined",semantics)
    width = model.weights["wv"].size
    started=perf_counter()
    train,ts,tr = root_sample(args,native,semantics,model,"train")
    validation,vs,vr = root_sample(args,native,semantics,model,"validation")
    control=archive_forward_control(args,native,semantics,model,validation)
    print(f"Archive forward control: {control}",flush=True)
    samples, probe=sample_paths(args,native,manifest,model,ts|vs)
    support,saved=support_report(np,train,validation,samples,width,args.minimum_group)
    for i in range(len(train)):
        for split,rows in (("train",train[i]),("validation",validation[i])):
            for field,value in arrays(np,rows,width).items():
                saved[f"{split}_{i}_{field}"]=value
    np.savez_compressed(args.output/"path-embeddings.npz",**saved)
    write_report(args.output/"summary.json",dict(schema_version=2,data=str(args.data),
        dataset_sha256=native.digest(args.data/"dataset.json"),archive_library_sha256=native.digest(args.archive_library),
        library_sha256=native.digest(args.library),checkpoint_sha256=native.digest(args.checkpoint),model_sha256=native.digest(args.model),
        seed=args.seed,sample_seed=args.sample_seed,hidden_width=width,archive_train=tr,archive_validation=vr,
        teacher_sha256=native.digest(args.teacher_model) if args.behavior else None,
        diagnostic_model_sha256=native.digest(args.model), collection_budget=manifest.get("budget"),
        collection_candidate_mode=manifest.get("candidate_mode"),
        sampling=dict(roots_per_stage=args.roots_per_stage, samples_per_stage=args.samples_per_stage,
                      minimum_group=args.minimum_group, pair_quantile_sample=args.pair_quantile_sample,
                      batch_size=args.batch_size, threads=args.threads),
        archive_seed_overlap=len(ts&vs),archive_forward_control=control,probe=probe,support=support,
        wall_seconds=perf_counter()-started,interpretation=[
            "Live export uses raw dense visitor-style features, before archive serialization; live search uses root InformationView.",
            "Live/search and sampled roots are paired by search and world; first/final states are paired by trajectory.",
            "First edge may execute compound actions; atomic_advances describes that first edge, not total trajectory work.",
            "For compound first edges only, first_atomic records the intermediate state after the first atomic action with a refreshed copy of the view.",
            "All extra predictions use separate scratch and are not backed up; final leaves use actual search inference only when the behavior and diagnostic models are identical.",
            "With an independent behavior lane, all embeddings and reported values use the same verified diagnostic learner; the two behavior models alone control actions.",
            "Mixed lanes include both model-to-seat assignments for every seed and starting player; all behavior lanes use ranked legacy bounded PUCT, not the original strict macro collector.",
            "All capped games are retained in probe counts and samples; they have no synthetic outcome value labels. Distances are descriptive and correlated within games.",
            "Terminal/failed observations contribute counts, never synthetic embeddings or value labels.",
            "Support thresholds are empirical distances to archived train embeddings; context slices may have insufficient samples.",
            "Paired deltas are descriptive, not independent samples or proof of value accuracy."]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive-library","library","data","checkpoint","model","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name,default in (("seed",3800001400),("sample-seed",71),("threads",4),("batch-size",64),
                         ("worlds",4),("iterations",128),("depth",12),("settlement",8),("turn-limit",50),
                         ("decision-limit",8000),("pairs-per-matchup",1),("roots-per-stage",2048),
                         ("samples-per-stage",2048),("minimum-group",32),("pair-quantile-sample",2048),("stride",8)):
        parser.add_argument(f"--{name}",type=positive_int,default=default)
    parser.add_argument("--check-legacy",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--behavior", choices=("teacher","learner","mixed"),
                        help="independent behavior experiment; --model remains the fixed diagnostic model")
    parser.add_argument("--teacher-model",type=Path,help="exact archived behavior teacher")
    args = parser.parse_args()
    if bool(args.behavior) != bool(args.teacher_model):
        parser.error("--behavior and --teacher-model must be supplied together")
    run(args)


if __name__=="__main__":
    main()
