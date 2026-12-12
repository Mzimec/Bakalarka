"""Compare native encoder predictions and matching PUCT traces across library builds."""

import argparse
import ctypes as c
from hashlib import blake2b
from pathlib import Path
from statistics import median
from struct import pack
import sys
from time import perf_counter_ns, process_time_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import train_native as native
from game.simulation.native_match import _Observer
import numpy as np


class RequirementProfile(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in (
        "feature_ns", "forward_ns", "relation_allocations", "relation_allocated_bytes", "requirement_rows", "requirement_bytes",
    )]


def actions_key(actions):
    return tuple(tuple(getattr(action, name) for name, _ in native._Action._fields_) for action in actions)


def feature_digest(batch):
    digest = blake2b(digest_size=16)
    digest.update(pack("<QQ", batch.groups, batch.bundles))
    for name in ("states", "entities", "relations", "actions", "arguments"):
        rows = getattr(batch, name)
        digest.update(pack("<QQ", rows.count, rows.width))
        digest.update(c.string_at(rows.values, rows.count * rows.width * c.sizeof(c.c_double)))
        for column in ("owner", "source", "target", "bundle", "parent"):
            digest.update(c.string_at(getattr(rows, column), rows.count * c.sizeof(c.c_int64)))
    return digest.digest()


def benchmark(library, args):
    budget = (args.worlds, args.iterations, args.depth, 8)
    native.initialize(library, args.model.resolve(), budget, extended=True, teacher="uct-uniform-mana", schema=4)
    dll, model = native._library, native._encoder
    predict = dll.cards_native_predict_with_history
    predict.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(native.Knowledge), c.POINTER(native.PUBLIC_HISTORY),
                        c.POINTER(native._Action), c.c_size_t, native.DOUBLE, native.DOUBLE)
    predict.restype = c.c_int
    play = dll.cards_play_match
    play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                     c.POINTER(native._Report), _Observer, c.c_void_p, c.c_int)
    play.restype = c.c_int
    sample_keys, features, predictions, policy, leaf, trace, work, searches, games = [], [], [], [], [], [], [], [], []
    failures = []
    profiles = {"dense": [], "sparse": []}
    argument_density = []
    phase_profile = None
    if args.profile_requirements:
        phase_profile = dll.cards_profile_requirement_relations
        phase_profile.argtypes = (*predict.argtypes[:-2], c.c_size_t, c.c_int, c.POINTER(RequirementProfile))
        phase_profile.restype = c.c_int

    @native.FEATURE_VISITOR
    def observe_features(_, pointer, _embeddings, _hidden):
        batch = pointer.contents
        features.append(feature_digest(batch))
        if args.profile_requirements and batch.arguments.count:
            rows = native.matrix(batch.arguments)
            tactical = rows[np.any(rows[:, 11:] != 0, axis=1)]
            if tactical.size:
                argument_density.append((np.count_nonzero(tactical), tactical.size))

    @native.HISTORY_OBSERVER
    def observe_encoder(_, position, knowledge, pointer, history, _flags):
        try:
            event = pointer.contents
            count = event.root_statistics_count
            if not 2 <= count <= 32:
                return 1
            actions = (native._Action * count)(*(row.action for row in event.root_statistics[:count]))
            logits, value = (c.c_double * count)(), c.c_double()
            current = model, position, knowledge, history
            menu_call = (*current, actions, count, logits, c.byref(value))
            leaf_call = (*current, None, 0, None, c.byref(value))
            if not predict(*menu_call):
                return 1
            menu_value = value.value
            if not predict(*leaf_call):
                return 1
            if not dll.cards_visit_entity_features_with_history(*menu_call[:-2], observe_features, None):
                raise RuntimeError("The dense training visitor rejected an encodable prediction")
            sample_keys.append((event.turn, event.phase, event.decision, event.actor, actions_key(actions)))
            predictions.append((tuple(logits), menu_value, value.value))
            timings = ((menu_call, policy), (leaf_call, leaf))
            for arguments, samples in (timings if len(sample_keys) % 2 else reversed(timings)):
                start = perf_counter_ns()
                for _ in range(args.repeats):
                    predict(*arguments)
                samples.append((perf_counter_ns() - start) / args.repeats / 1000)
            if phase_profile:
                modes = ("dense", "sparse")
                for mode in (modes if len(sample_keys) % 2 else reversed(modes)):
                    result = RequirementProfile()
                    if not phase_profile(*menu_call[:-2], args.repeats, mode == "dense", c.byref(result)):
                        raise RuntimeError(f"Profiling the {mode} requirements failed")
                    if result.requirement_rows:
                        profiles[mode].append(tuple(getattr(result, name) for name, _ in result._fields_))
            return 1
        except Exception as error:
            failures.append(error)
            return 0

    @_Observer
    def observe_search(_, pointer):
        event = pointer.contents
        trace.append((event.turn, event.phase, event.decision, event.actor, event.options, actions_key((event.action,)),
                      event.trajectories, event.advances, event.neural_priors, event.neural_values))
        if event.neural_priors or event.neural_values:
            searches.append(event.elapsed_ns / 1000)
        return 1

    teacher = (native._Agent * 2)(*(native._Agent(*native._teacher[:2], *budget) for _ in range(2)))
    players = (native._Agent * 2)(*(native._Agent(0, 3, *budget, model) for _ in range(2)))
    limit = args.turns
    try:
        for pair in (("white", "red"), ("blue", "green")):
            game, report = native.create_game(pair, args.seed, 0, not args.closed_lists), native._Report()
            ok = dll.cards_play_training_match_with_history(c.byref(game), teacher, limit, 2000, c.byref(report),
                                                           observe_encoder, None)
            if failures:
                raise failures[0]
            if not ok or report.status not in range(4):
                raise RuntimeError(f"Encoder fixtures failed for {pair}, status {report.status}")
            report = native._Report()
            cpu_start = process_time_ns()
            start = perf_counter_ns()
            if not play(c.byref(game), players, limit, 2000, c.byref(report), observe_search, None, 0) or report.status not in range(4):
                raise RuntimeError(f"PUCT match failed for {pair}, status {report.status}")
            games.append(((perf_counter_ns() - start) / 1e9, (process_time_ns() - cpu_start) / 1e9))
            work.append((report.status, report.turn, report.lost_players, *report.trajectories, *report.advances))
    finally:
        dll.cards_pooled_model_destroy(model)
    if not sample_keys or not searches:
        raise RuntimeError("No encodable positions or neural PUCT searches")
    return sample_keys, features, predictions, trace, work, (policy, leaf, searches), games, profiles, argument_density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, action="append",
                        help="repeat to compare additional builds, putting the baseline first")
    parser.add_argument("--seed", type=int, default=527)
    parser.add_argument("--turns", type=native.count_arg, default=14)
    parser.add_argument("--repeats", type=native.count_arg, default=48)
    parser.add_argument("--iterations", type=native.count_arg, default=16)
    parser.add_argument("--worlds", type=native.count_arg, default=2)
    parser.add_argument("--depth", type=native.count_arg, default=8)
    parser.add_argument("--closed-lists", action="store_true")
    parser.add_argument("--profile-requirements", action="store_true", help="compare phase time and relation storage on the current build")
    args = parser.parse_args()
    reference = None
    for path in args.library:
        library = path.resolve(strict=True)
        keys, features, predictions, trace, work, timings, games, profiles, argument_density = benchmark(library, args)
        summary = (keys, features, predictions, trace, work)
        if reference is None:
            reference = summary
        elif reference != summary:
            for name, old, new in zip(("menus", "dense features", "predictions", "search trace", "match work"), reference, summary):
                if old != new:
                    first = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
                    raise RuntimeError(f"{name} first differ at {first} in {library.name} "
                                       f"({old[first:first + 1]} versus {new[first:first + 1]})")
        row = tuple(median(samples) for samples in timings)
        trajectories = sum(game[3] + game[4] for game in work)
        seconds, cpu_seconds = map(sum, zip(*games))
        cpu_rate = f"{trajectories / cpu_seconds:.0f}" if cpu_seconds else "n/a"
        completed = sum(game[0] in (0, 1) for game in work)
        print(f"{library.name} {len(keys)} menus and {len(timings[2])} neural searches | "
              f"median policy/value {row[0]:.1f} us, leaf {row[1]:.1f} us, PUCT {row[2]:.1f} us | "
              f"{trajectories / seconds:.0f} trajectories/wall s, {cpu_rate} trajectories/CPU s, "
              f"{len(trace) / seconds:.0f} game decisions/wall s "
              f"({completed}/{len(games)} finished games)", flush=True)
        for mode, samples in profiles.items():
            if samples:
                feature, forward, allocations, allocated, requirements, written = map(median, zip(*samples))
                print(f"{mode} {len(samples)} menus | feature {feature / args.repeats / 1000:.1f} us, "
                      f"forward {forward / args.repeats / 1000:.1f} us | {requirements:g} requirement rows, "
                      f"{written:.0f} payload bytes | {allocations:g} cold relation allocations, "
                      f"{allocated:.0f} allocated bytes", flush=True)
        if argument_density:
            nonzero, width = map(sum, zip(*argument_density))
            print(f"Tactical argument rows {nonzero / width:.2%} nonzero columns", flush=True)


if __name__ == "__main__":
    main()
