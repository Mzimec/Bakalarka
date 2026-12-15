"""Run bounded self-play generations and promote candidates through a paired arena."""

import argparse
from contextlib import contextmanager
import json
from math import exp, fsum, isfinite, lgamma, log
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback
from uuid import uuid4

import train_native as native
from fitting_storage import CODECS, convert_dataset


TOOLS = Path(__file__).resolve().parent


@contextmanager
def run_lock(directory):
    # The OS releases the lock even if the runner is interrupted.
    with (directory / "run.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def invoke(emit, script, *arguments, blas_threads=None):
    command = [sys.executable, "-B", "-u", str(TOOLS / script), *map(str, arguments)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if blas_threads is not None:
        env.update(dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"),
                                 str(blas_threads)))
    # Keep cancellation scoped to this stage, including its collection or arena workers.
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", **group) as process:
        try:
            for line in process.stdout:
                emit(line, end="")
            returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                try:
                    if os.name == "nt":
                        process.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(process.pid, signal.SIGINT)
                except OSError:
                    process.kill()
                process.wait()
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def checkpoint(path, weights=None):
    return dict(model=str(path.resolve()), sha256=native.digest(path),
                weights=str(weights.resolve()) if weights else None,
                weights_sha256=native.digest(weights) if weights else None)


def initial_teacher(args, root):
    if not args.initial_model:
        weights = root / "initial.npz"
        model = root / "initial.pv"
        if not weights.exists():
            model_type = native.TacticalPolicyValueModel if args.schema in native.TACTICAL_SCHEMAS else native.DeepSetsPolicyValueModel
            initial_weights = (model_type(hidden=args.hidden, seed=args.seed) if args.relation_pooling == "sum"
                               and not args.mean_entity_groups and args.value_objective == "mse" else
                               native.TransitionPolicyValueModel(
                                   hidden=args.hidden, seed=args.seed, transition_weight=args.transition_weight,
                                   relation_pooling=args.relation_pooling, mean_entity_groups=args.mean_entity_groups,
                                   value_objective=args.value_objective, stack_context=args.stack_context))
            temporary = weights.with_suffix(".tmp")
            temporary.write_bytes(native.training_checkpoint(initial_weights, args.schema))
            temporary.replace(weights)
        if not model.exists():
            with TemporaryDirectory(dir=root) as directory:
                temporary = Path(directory) / "initial.pv"
                if args.schema in native.TACTICAL_SCHEMAS:
                    flags = (1 | (8 * args.opponent_features) | (16 * args.skip_untap_features)
                             | (32 * args.compound_move_features) | (64 * args.pregame_features))
                    native.export_tactical(native.load_training_model(weights), temporary, flags,
                                           args.schema, native.checkpoint_pooling(weights))
                else:
                    native.export_extended(weights, temporary, history=True)
                temporary.replace(model)
        args.initial_model, args.initial_checkpoint = model, weights
    initial = checkpoint(args.initial_model, args.initial_checkpoint)
    if args.schema == 5:
        with args.initial_model.open("rb") as stream:
            header = stream.read(16)
        expected = 16 * args.skip_untap_features + 32 * args.compound_move_features + 64 * args.pregame_features
        if len(header) < 16 or (int.from_bytes(header[12:16], "little") & 112) != expected:
            raise ValueError("Initial model must match all coverage feature switches; use an explicit coverage export")
    if not args.initial_checkpoint:
        return initial
    model = native.load_training_model(args.initial_checkpoint)
    if (native.checkpoint_schema(args.initial_checkpoint, model) != args.schema or model.hidden != args.hidden
            or native.checkpoint_pooling(args.initial_checkpoint) != args.relation_pooling
            or native.checkpoint_mean_entity_groups(args.initial_checkpoint) != args.mean_entity_groups
            or native.checkpoint_value_objective(args.initial_checkpoint) != args.value_objective
            or native.checkpoint_stack_context(args.initial_checkpoint) != args.stack_context):
        raise ValueError("Initial training checkpoint must match the requested schema, width, pooling and value objective")
    with args.initial_model.open("rb") as stream:
        magic = stream.read(8)
        stream.read(4)  # hidden width is already checked by the round trip below
        flags = int.from_bytes(stream.read(4), "little")
    with TemporaryDirectory(dir=root) as directory:
        export = Path(directory) / "check.pv"
        if magic in (b"CARDPV06", b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10"):
            native.export_tactical(model, export, flags, args.schema, args.relation_pooling)
        elif magic == b"CARDPV05":
            native.export_extended(args.initial_checkpoint, export, bool(flags))
        elif magic == b"CARDPV02":
            native.export_checkpoint(args.initial_checkpoint, export)
        else:
            raise ValueError("Initial checkpoint requires a Schema 2 export or a portable Schema 4 or 5 export")
        if native.digest(export) != initial["sha256"]:
            raise ValueError("The initial checkpoint and model export contain different weights")
    return initial


def paired_p_value(wins, losses):
    # Exact one-sided sign test over non-tied seed pairs. Bootstrap intervals
    # can be degenerate with one pair in each matchup.
    n = wins + losses
    if not n or wins <= losses:
        return 1.0
    constant = lgamma(n + 1) - n * log(2)
    return fsum(exp(constant - lgamma(k + 1) - lgamma(n - k + 1)) for k in range(wins, n + 1))


def decide(summary, threshold, minimum_pairs, alpha, minimum_completion=0.95):
    if (summary["completed_pairs"] < minimum_pairs
            or summary["completed_pairs"] < minimum_completion * summary["scheduled_pairs"]):
        return "too-few-completed-pairs"
    if (summary["paired_score"] >= threshold
            and paired_p_value(summary["paired_wins"], summary["paired_losses"]) <= alpha):
        return "promoted"
    return "incumbent-retained"


def new_attempt(directory, name):
    path = directory / f"{name}-{uuid4().hex[:12]}"
    path.mkdir()
    return path


def run_arena(args, work, name, candidate, baseline, flags, seed, emit):
    arena = work / f"{name}.json"
    if not arena.exists():
        attempt = new_attempt(work, name)
        emit(f"Running {name} arena in {attempt}")
        invoke(emit, "evaluate_native_prior.py", *flags, "--model", candidate["model"],
               "--baseline-model", baseline["model"], "--output", attempt,
               "--iterations", args.arena_iterations, "--pairs-per-matchup", args.pairs,
               "--clock-ms", args.arena_clock_ms, "--seed", seed)
        publish(arena, read(attempt / "summary.json"))
    summary = read(arena)
    if (summary["model_sha256"] != candidate["sha256"] or summary["baseline_sha256"] != baseline["sha256"]
            or summary["library_sha256"] != native.digest(args.library)):
        raise ValueError(f"{name} result does not match the candidate, baseline and library")
    return arena, summary


def generation(args, root, number, incumbent, best, teacher, previous, reference):
    work = root / f"generation-{number:03}"
    work.mkdir(exist_ok=True)
    path = work / "generation.log"
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        def emit(message, *, end="\n"):
            print(message, end=end, file=stream, flush=True)
            try:
                print(message, end=end, flush=True)
            except UnicodeEncodeError:
                encoding = sys.stdout.encoding
                print(message.encode(encoding, "backslashreplace").decode(encoding), end=end, flush=True)

        emit(f"\nStarting or resuming generation {number}. Log {path}")
        try:
            return run_generation(args, work, number, incumbent, best, teacher, previous, reference, emit)
        except (Exception, KeyboardInterrupt):
            traceback.print_exc(file=stream)
            raise


def run_generation(args, work, number, incumbent, best, teacher, previous, reference, emit):
    dataset = work / "data"
    visible = ["--open-lists"] if args.open_lists else []
    train_common = ["--library", args.library, "--depth", args.depth, "--worlds", args.worlds, "--jobs", args.jobs]
    holdout = (["--holdout-deck", args.holdout_deck] if args.holdout_deck else
               ["--holdout-card", args.holdout_card] if args.holdout_card else [])
    generalization = (["--generalization-deck", args.generalization_deck] if args.generalization_deck else
                      ["--generalization-card", args.generalization_card] if args.generalization_card else [])
    teacher_model = ["--teacher-model", teacher["model"]] if args.teacher in native.LEARNED_TEACHERS else []
    opponents = [value for name, weight in args.opponent for value in ("--opponent", f"{name}:{weight}")]
    if any(name == "puct-checkpoint" for name, _ in args.opponent):
        opponents.extend(("--opponent-model", incumbent["model"]))
    encoder_options = ["--opponent-features"] if args.opponent_features else []
    if args.skip_untap_features:
        encoder_options.append("--skip-untap-features")
    if args.compound_move_features:
        encoder_options.append("--compound-move-features")
    if args.pregame_features:
        encoder_options.append("--pregame-features")
    if args.strict_neural:
        encoder_options.append("--strict-neural")
    if args.candidate_mode != "ranked":
        encoder_options.extend(("--candidate-mode", args.candidate_mode))
    exploration = [value for key, setting in args.exploration.items() for value in ("--" + key.replace("_", "-"), setting)]
    games = args.initial_games if number == 1 and args.initial_games else args.games
    collect_progress = ["--collection-diagnostics"] if args.collection_diagnostics else []
    if args.game_timings:
        collect_progress.append("--game-timings")
    if args.tiered_budgets:
        collect_progress.append("--tiered-budgets")
    if args.validation_tiered_budgets:
        collect_progress.append("--validation-tiered-budgets")
    if args.cache_menus:
        collect_progress.append("--cache-menus")
    if args.collection_shards_per_pass:
        collect_progress.extend(("--max-shards", args.collection_shards_per_pass))
    transition_data = ["--transition-worlds", args.transition_worlds] if args.transition_worlds else []
    cutoff_target = ["--cutoff-value", args.cutoff_value] if args.cutoff_value is not None else []
    if args.mask_cutoffs:
        cutoff_target.append("--mask-cutoffs")
    if args.value_only_per_seat:
        collect_progress.extend(("--value-only-per-seat", args.value_only_per_seat))
    collect_config = ["--schema", args.schema, "--stack-context", args.stack_context,
                      "--output", dataset, "--seed", args.seed + 22_000_000 * (number - 1),
                      "--teacher", args.teacher, *teacher_model, *opponents, *encoder_options, *exploration,
                      "--iterations", args.teacher_iterations, "--games-per-matchup", games,
                      "--shard-size", args.shard_size, *collect_progress, *transition_data,
                      "--validation-games", args.validation_games, "--turn-limit", args.turn_limit,
                      "--decision-limit", args.decision_limit, *cutoff_target, *holdout, *generalization, *visible]
    trained = work / "trained.json"
    fitting_dataset = dataset if args.fit_storage == "dense" else work / "fit-data"
    if not trained.exists():
        emit("Collecting training and validation games")
        invoke(emit, "train_native.py", "collect", *train_common, *collect_config)
        if args.collection_shards_per_pass and not read(dataset / "collection.json")["complete"]:
            emit("Collection paused at the configured shard limit")
            return None
        if fitting_dataset != dataset:
            conversion = convert_dataset(dataset, fitting_dataset, args.fit_storage, resume=True)
            emit(f"Fitting archive uses {conversion['codec']} feature rows at {fitting_dataset}")
        attempt = work / "fit"
        attempt.mkdir(exist_ok=True)
        weights = attempt / "checkpoint.npz"
        model = attempt / "candidate.pv"
        replay = [value for path in previous for value in ("--replay-data", path)]
        warm_start = ["--warm-start", teacher["weights"]] if teacher["weights"] else []
        transition_fit = ["--transition-weight", args.transition_weight] if args.transition_weight else []
        fit_profile = ["--fit-profile", attempt / "fit-profile.json"] if args.profile_fitting else []
        fit_kernels = ["--fit-kernels", args.fit_kernels] if args.fit_kernels != "reference" else []
        fit_backend = ["--fit-backend", args.fit_backend] if args.fit_backend != "numpy" else []
        fit_precision = ["--fit-precision", args.fit_precision] if args.fit_precision != "float64" else []
        fit_transfer = ["--fit-transfer", args.fit_transfer] if args.fit_transfer != "separate" else []
        emit(f"Fitting the candidate in {attempt}")
        invoke(emit, "train_native.py", "train", "--library", args.library, "--data", fitting_dataset, "--checkpoint", weights,
               "--model", model, "--epochs", args.epochs, "--patience", args.patience, "--min-delta", args.min_delta,
               "--mix-shards", args.mix_shards, "--resume-fit",
               "--shard-cache-mib", args.shard_cache_mib,
               "--hidden", args.hidden, "--seed", number + 70, "--replay-capacity", args.replay_capacity,
               "--relation-pooling", args.relation_pooling, "--value-objective", args.value_objective,
               *(("--mean-entity-groups",) if args.mean_entity_groups else ()), *transition_fit, *fit_profile,
               *fit_kernels, *fit_backend, *fit_precision, *fit_transfer, *replay, *warm_start, blas_threads=args.fit_threads)
        publish(trained, checkpoint(model, weights))
    candidate = read(trained)
    if (native.digest(Path(candidate["model"])) != candidate["sha256"]
            or native.digest(Path(candidate["weights"])) != candidate["weights_sha256"]):
        raise ValueError(f"Candidate changed after training in generation {number}")
    flags = [*train_common, *holdout, *visible, "--neural-value"]
    if generalization:
        flags.extend((generalization[0].replace("--generalization-", "--exclude-"), generalization[1]))
    if args.mask_cutoffs or args.cutoff_value is not None:
        flags.extend(("--turn-limit", args.turn_limit, "--decision-limit", args.decision_limit))
    if args.teacher in ("puct-final-neural", "puct-final-bounded"):
        flags.append("--final-neural-value")
    if args.cache_menus:
        flags.extend(("--bounded-candidate", "--candidate-settings", "0", "0", "1",
                      "--baseline-candidate-settings", "0", "0", "1"))
    seed = 3_000_000_000 + args.seed % 100_000_000 + number * 100_000
    arena, summary = run_arena(args, work, "arena", candidate, best, flags, seed, emit)
    p_value = paired_p_value(summary["paired_wins"], summary["paired_losses"])
    alpha = args.alpha / args.generations
    best_decision = decide(summary, args.promotion_score, args.min_pairs, alpha, args.min_completion_rate)
    decision = best_decision
    reference_result = {}
    if reference and reference["sha256"] != best["sha256"]:
        path, score = run_arena(args, work, "reference", candidate, reference, flags, seed, emit)
        reference_result = dict(reference_arena=str(path), reference_score=score["paired_score"])
        emit(f"Generation {number} fixed-reference score {score['paired_score']}")
        if decision == "promoted" and decide(score, args.promotion_score, args.min_pairs, alpha,
                                              args.min_completion_rate) != "promoted":
            decision = "reference-gate"
    if decision == "promoted" and args.random_start and not reference:
        decision = "reference-required"
    if decision == "promoted" and (args.pregame_features or args.candidate_mode != "ranked"):
        # The existing arena dispatch still uses the legacy opening/candidate
        # contract. It is a useful diagnostic but not a promotion gate yet.
        decision = "experimental-search-arena"
    emit(f"Generation {number} {decision} (paired score {summary['paired_score']}, "
         f"95% interval {summary['paired_bootstrap_95']}, sign-test p={p_value:.4g})")
    prepared = {"fitting_dataset": str(fitting_dataset), "fit_storage": args.fit_storage} if fitting_dataset != dataset else {}
    if args.fit_kernels != "reference":
        prepared["fit_kernels"] = args.fit_kernels
    if args.shard_cache_mib:
        prepared["shard_cache_mib"] = args.shard_cache_mib
    return dict(number=number, decision=decision, candidate=candidate, dataset=str(dataset),
                self_play_teacher=teacher if teacher_model else None,
                arena=str(arena), paired_score=summary["paired_score"], interval=summary["paired_bootstrap_95"],
                sign_test_p=p_value, best_decision=best_decision, **reference_result, **prepared)


def verify_checkpoint(record):
    if native.digest(Path(record["model"])) != record["sha256"]:
        raise ValueError(f'The model changed during the training run: {record["model"]}')
    if record["weights"] and native.digest(Path(record["weights"])) != record["weights_sha256"]:
        raise ValueError(f'The training checkpoint changed during the run: {record["weights"]}')


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.library = args.library.resolve(strict=True)
    manifest = root / "state.json"
    args.random_start = not args.initial_model and args.teacher == "puct-final-neural"
    reference = checkpoint(args.arena_reference_model) if args.arena_reference_model else None
    options = vars(args).copy()
    for key in ("jobs", "output", "initial_model", "initial_checkpoint", "arena_reference_model",
                "collection_shards_per_pass", "pause_after_generation", "profile_fitting"):
        options.pop(key)
    if reference:
        options["arena_reference"] = reference
    options["library"] = str(args.library)
    options["library_sha256"] = native.digest(args.library)
    inherited = [path.resolve(strict=True) for path in args.replay_data]
    if inherited:
        options["replay_data"] = []
        for path in inherited:
            replay_path = path / "dataset.json"
            replay = read(replay_path)
            if (replay["native"] != options["library_sha256"] or replay["schema"] != args.schema
                    or replay.get("stack_context", "none") != args.stack_context):
                raise ValueError(f"Replay dataset requires the matching native library and encoder: {path}")
            options["replay_data"].append(dict(path=str(path), sha256=native.digest(replay_path)))
    for key in native.EXPLORATION_DEFAULTS:
        options.pop(key)
    if args.candidate_mode == "ranked":
        options.pop("candidate_mode")
    for key in ("opponent", "opponent_features", "skip_untap_features", "compound_move_features",
                "pregame_features", "strict_neural", "latest_self_play", "exploration", "replay_capacity", "random_start",
                "initial_games", "initial_training_games", "collection_diagnostics", "game_timings", "tiered_budgets",
                "validation_tiered_budgets", "replay_data", "cache_menus",
                "transition_worlds", "transition_weight", "cutoff_value", "mask_cutoffs", "value_only_per_seat",
                "generalization_deck", "generalization_card"):
        if not options[key]:
            options.pop(key)
    for key, default in zip(("turn_limit", "decision_limit"), native.COLLECTION_LIMITS):
        if options[key] == default:
            options.pop(key)
    if args.shard_size == native.COLLECTION_SHARD_SIZE:
        options.pop("shard_size")
    if args.relation_pooling == "sum":
        options.pop("relation_pooling")
    if not args.mean_entity_groups:
        options.pop("mean_entity_groups")
    if args.value_objective == "mse":
        options.pop("value_objective")
    if args.stack_context == "none":
        options.pop("stack_context")
    if args.mix_shards == 1:
        options.pop("mix_shards")
    if args.fit_kernels == "reference":
        options.pop("fit_kernels")
    if args.fit_backend == "numpy":
        options.pop("fit_backend")
    if args.fit_precision == "float64":
        options.pop("fit_precision")
    if args.fit_transfer == "separate":
        options.pop("fit_transfer")
    if args.fit_threads is None:
        options.pop("fit_threads")
    if args.fit_storage == "dense":
        options.pop("fit_storage")
    if not args.shard_cache_mib:
        options.pop("shard_cache_mib")
    if args.min_completion_rate == 0.95:
        options.pop("min_completion_rate")
    with run_lock(root):
        created_initial = args.initial_model is None
        initial = initial_teacher(args, root)
        options["initial"] = initial
        state = read(manifest) if manifest.exists() else dict(
            options=options, teacher=initial, generations=[], stalled=0,
            initial_experience=dict(source="random" if created_initial else "imported",
                                    training_games=0 if created_initial else args.initial_training_games))
        if state["options"] != options:
            raise ValueError("Use the original settings and library to resume this run")
        if state.get("stop_reason"):
            print(f"Run already finished ({state['stop_reason']}). Teacher {state['teacher']['model']}")
            return
        if args.pause_after_generation and len(state["generations"]) >= args.pause_after_generation:
            print(f"Generation {args.pause_after_generation} is already complete.", flush=True)
            return
        state.setdefault("best", state["teacher"])
        publish(manifest, state)
        while (len(state["generations"]) < args.generations
               and (args.latest_self_play or state["stalled"] < args.stop_after)):
            incumbent = state["teacher"]
            best = state["best"]
            teacher = state.get("self_play_teacher", incumbent)
            for record in (incumbent, best, teacher):
                verify_checkpoint(record)
            history = [*inherited, *(row.get("fitting_dataset", row["dataset"]) for row in state["generations"])]
            recent = history[-args.replay_generations:] if args.replay_generations else []
            if reference:
                verify_checkpoint(reference)
            result = generation(args, root, len(state["generations"]) + 1, incumbent, best, teacher,
                                recent, reference)
            if result is None:
                return
            state["generations"].append(result)
            if args.latest_self_play:
                state["self_play_teacher"] = result["candidate"]
            if result["best_decision"] == "promoted":
                state["best"] = result["candidate"]
            if result["decision"] == "promoted":
                state["teacher"] = result["candidate"]
                state["stalled"] = 0
            else:
                state["stalled"] += 1
            publish(manifest, state)
            if args.pause_after_generation == len(state["generations"]) < args.generations:
                print(f"Paused after generation {args.pause_after_generation}. Resume with the same run settings.", flush=True)
                return
        state["stop_reason"] = ("no-promotion" if not args.latest_self_play and state["stalled"] >= args.stop_after
                                else "generation-budget")
        publish(manifest, state)
        print(f"Finished ({state['stop_reason']}). Best model {state['best']['model']}. Incumbent {state['teacher']['model']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-model", type=Path, help="start from this model, or initialize randomly when omitted")
    parser.add_argument("--initial-checkpoint", type=Path, help="matching .npz for a warm start from generation one")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=native.LIBRARY)
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument("--holdout-deck", choices=native.COLORS)
    holdout.add_argument("--holdout-card")
    holdout.add_argument("--generalization-deck", choices=native.COLORS)
    holdout.add_argument("--generalization-card")
    parser.add_argument("--schema", type=int, choices=(2, *native.TACTICAL_SCHEMAS), default=4)
    parser.add_argument("--relation-pooling", choices=native.RELATION_POOLING, default="sum")
    parser.add_argument("--stack-context", choices=native.STACK_CONTEXTS, default="none")
    parser.add_argument("--mean-entity-groups", action="store_true")
    parser.add_argument("--value-objective", choices=native.VALUE_OBJECTIVES, default="mse")
    parser.add_argument("--teacher", choices=(*native.BUILTIN_TEACHERS, *native.LEARNED_TEACHERS), default="puct-neural")
    parser.add_argument("--latest-self-play", action="store_true",
                        help="train the next generation from the latest fitted model while the arena gates deployment")
    parser.add_argument("--opponent", action="append", type=native.opponent_spec, default=[], metavar="NAME:WEIGHT",
                        help="puct-checkpoint uses the generation's incumbent")
    parser.add_argument("--opponent-features", action="store_true", help="encode a public behavior profile")
    parser.add_argument("--skip-untap-features", action="store_true", help="encode pending skipped untaps (Schema 5)")
    parser.add_argument("--compound-move-features", action="store_true", help="encode staged card selections (Schema 5)")
    parser.add_argument("--pregame-features", action="store_true", help="searched opening decisions (Schema 5 strict)")
    parser.add_argument("--strict-neural", action="store_true", help="reject unsupported neural self-play decisions")
    parser.add_argument("--candidate-mode", choices=native.CANDIDATE_MODES, default="ranked")
    parser.add_argument("--open-lists", action="store_true")
    for name, default in (("generations", 5), ("stop-after", 2), ("games", 50), ("validation-games", 10),
                          ("worlds", 4), ("depth", 16), ("teacher-iterations", 512), ("arena-iterations", 128),
                          ("jobs", 4), ("hidden", 24), ("epochs", 8), ("patience", 2), ("pairs", 50), ("min-pairs", 40)):
        parser.add_argument(f"--{name}", type=native.count_arg, default=default)
    parser.add_argument("--initial-games", type=native.count_arg, help="training games per matchup before the first update")
    parser.add_argument("--initial-training-games", type=native.count_arg, help="known unique game count of the imported model")
    parser.add_argument("--shard-size", type=native.count_arg, default=native.COLLECTION_SHARD_SIZE)
    parser.add_argument("--collection-shards-per-pass", type=native.count_arg, help="pause after this many new shards per generation")
    parser.add_argument("--pause-after-generation", type=native.count_arg,
                        help="pause after this generation's model and arena results are saved")
    parser.add_argument("--collection-diagnostics", action="store_true")
    parser.add_argument("--game-timings", action="store_true", help="log game wall time during collection")
    parser.add_argument("--tiered-budgets", action="store_true", help="sample search budgets by training request")
    parser.add_argument("--validation-tiered-budgets", action="store_true", help="sample validation search budgets by request")
    parser.add_argument("--cache-menus", action="store_true", help="reuse exact-path menus in bounded collection searches")
    parser.add_argument("--transition-worlds", type=int, default=0, help="sample matched worlds for combat transition labels")
    parser.add_argument("--transition-weight", type=float, default=0, help="auxiliary combat transition loss weight")
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--mix-shards", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--profile-fitting", action="store_true", help="archive time and memory telemetry for future fits")
    parser.add_argument("--fit-kernels", choices=native.FIT_KERNELS, default="reference")
    parser.add_argument("--fit-backend", choices=native.FIT_BACKENDS, default="numpy")
    parser.add_argument("--fit-precision", choices=native.FIT_PRECISIONS, default="float64")
    parser.add_argument("--fit-transfer", choices=native.FIT_TRANSFER_MODES, default="separate")
    parser.add_argument("--fit-threads", type=native.count_arg, help="BLAS threads for fitting only")
    parser.add_argument("--fit-storage", choices=("dense", *CODECS), default="dense",
                        help="prepare a separate lossless fitting archive for each newly collected generation")
    parser.add_argument("--shard-cache-mib", type=int, default=0, help="fit-time byte budget for encoded shards in memory")
    parser.add_argument("--promotion-score", type=float, default=0.55)
    parser.add_argument("--min-completion-rate", type=float, default=0.95,
                        help="minimum fraction of mirrored pairs that must finish before promotion")
    parser.add_argument("--alpha", type=float, default=0.05, help="promotion error budget across all planned generations")
    parser.add_argument("--arena-clock-ms", type=float, default=0)
    parser.add_argument("--arena-reference-model", type=Path, help="evaluate and gate promotion against this fixed trained model")
    parser.add_argument("--seed", type=int, default=62_000_000)
    parser.add_argument("--replay-generations", type=int, default=2)
    parser.add_argument("--replay-data", type=Path, action="append", default=[],
                        help="include archived datasets from earlier runs, oldest first, in the replay window")
    parser.add_argument("--replay-capacity", type=int, default=0, help="cap active training positions")
    native.add_exploration_args(parser)
    native.add_collection_limit_args(parser)
    args = parser.parse_args()
    if args.fit_backend != "numpy" and args.fit_kernels != "combined":
        parser.error("PyTorch autograd requires --fit-kernels combined")
    if args.fit_backend == "numpy" and (args.fit_precision != "float64" or args.fit_transfer != "separate"):
        parser.error("Float32 and packed transfers require a PyTorch backend")
    if args.stack_context != "none" and (args.schema != 5 or args.relation_pooling != "mean" or not args.mean_entity_groups):
        parser.error("Stack context requires Schema 5 and dual mean pooling")
    if (args.relation_pooling != "sum" or args.mean_entity_groups or args.value_objective != "mse") and args.schema not in native.TACTICAL_SCHEMAS:
        parser.error("Normalized pooling and BCE require Schema 4 or 5")
    args.exploration = native.exploration_options(args, parser)
    if args.cache_menus and (args.schema not in native.TACTICAL_SCHEMAS or args.teacher != "puct-final-bounded"):
        parser.error("--cache-menus requires the schema 4 or 5 puct-final-bounded teacher")
    if (args.tiered_budgets or args.validation_tiered_budgets) and (args.schema not in native.TACTICAL_SCHEMAS or args.opponent or args.teacher_iterations != 256 or args.worlds > 8
                               or args.teacher not in ("puct-neural", "puct-final-neural", "puct-final-bounded")):
        parser.error("tiered budgets require Schema 4 or 5 neural self-play, a 256-trajectory ceiling and up to eight worlds")
    if args.cutoff_value is not None and not -1 < args.cutoff_value < 0:
        parser.error("--cutoff-value must be strictly between -1 and 0")
    if (not 0 <= args.value_only_per_seat <= 64
            or (args.mask_cutoffs or args.value_only_per_seat) and args.schema not in native.TACTICAL_SCHEMAS):
        parser.error("Use Schema 4 or 5 and 0–64 value-only samples per seat")
    try:
        _, matchups = native.matchup_splits(args.holdout_deck, args.holdout_card)
    except ValueError as error:
        parser.error(str(error))
    if (args.skip_untap_features or args.compound_move_features or args.pregame_features) and args.schema != 5:
        parser.error("Coverage feature switches require Schema 5")
    if args.strict_neural and (args.schema != 5 or args.teacher != "puct-final-bounded" or args.opponent):
        parser.error("Strict self-play requires Schema 5 puct-final-bounded without opponent mixing")
    if (args.pregame_features or args.candidate_mode != "ranked") and (not args.strict_neural or not args.latest_self_play):
        parser.error("Experimental search collection requires --strict-neural and --latest-self-play; legacy arenas cannot promote it")
    if ((args.initial_checkpoint or args.initial_training_games) and not args.initial_model
            or args.opponent_features and args.schema not in native.TACTICAL_SCHEMAS
            or args.latest_self_play and args.teacher not in native.LEARNED_TEACHERS
            or len({name for name, _ in args.opponent}) != len(args.opponent)
            or sum(weight for _, weight in args.opponent) > 1000):
        parser.error("check initial checkpoint, self-play teacher, opponent profile schema and opponent weights")
    if (not 0 <= args.transition_worlds <= 64 or not 0 <= args.transition_weight <= 1
            or bool(args.transition_worlds) != bool(args.transition_weight)
            or args.transition_worlds and args.schema not in native.TACTICAL_SCHEMAS):
        parser.error("enable combat transitions with schema 4 or 5, 1–64 transition worlds and a positive weight up to 1")
    if (not 0 <= args.replay_generations <= 100 or args.replay_capacity < 0 or args.shard_cache_mib < 0
            or args.replay_data and not args.replay_generations
            or not 0.5 <= args.promotion_score <= 1 or not 0 <= args.min_completion_rate <= 1 or args.generations > 100
            or not 0 < args.alpha < 1 or not 0 <= args.seed < 500_000_000 or args.open_lists and args.schema not in native.TACTICAL_SCHEMAS
            or not isfinite(args.min_delta) or args.min_delta < 0 or not 0 <= args.arena_clock_ms <= 60000
            or 0 < args.arena_clock_ms < 0.001
            or args.min_pairs > args.pairs * len(matchups)
            or args.pause_after_generation and args.pause_after_generation > args.generations):
        parser.error("invalid replay, promotion, generation, seed or schema settings")
    run(args)


if __name__ == "__main__":
    main()
