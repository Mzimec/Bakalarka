"""Replay an archived neural game and time matched searches on its live positions."""

import argparse
from contextlib import nullcontext
import ctypes as c
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from validation_cost import native
from encoder_cost import RequirementProfile, actions_key
from game.simulation.native_match import _Observer
from native.checks.differential import PositionImage
from native.tools.compare.search_comparison import Result, RootRow

ORDINARY = native.LEARNED_TEACHERS["puct-final-neural"]
BOUNDED = native.LEARNED_TEACHERS["puct-final-bounded"]
OFFER_MANA = 1

def bind_replay(library):
    dll = native.bind(library)
    ptr, integer, size = c.c_void_p, c.c_int32, c.c_size_t
    image = c.POINTER(PositionImage)
    config = c.POINTER(native.Config)
    bindings = (
        ("cards_start_game", ptr, c.POINTER(native._GameConfig)),
        ("cards_priority_destroy", None, ptr),
        ("cards_priority_history_create", ptr),
        ("cards_priority_history_destroy", None, ptr),
        ("cards_priority_history_enable_features", None, ptr),
        ("cards_priority_apply_with_history", integer, ptr, native._Action, ptr,
         c.POINTER(native.Knowledge), image, image),
        ("cards_priority_image", None, ptr, image),
        ("cards_priority_hash", c.c_uint64, ptr),
        ("cards_priority_clear_undo", None, ptr),
        ("cards_priority_actor", integer, ptr),
        ("cards_priority_actions", size, ptr, c.POINTER(native._Action), size),
        ("cards_priority_public_history", c.POINTER(native.PUBLIC_HISTORY), ptr, ptr),
        ("cards_visit_entity_features_with_history", integer, ptr, ptr, c.POINTER(native.Knowledge),
         c.POINTER(native.PUBLIC_HISTORY), c.POINTER(native._Action), size, native.FEATURE_VISITOR, ptr),
        ("cards_profile_requirement_relations", integer, ptr, ptr, c.POINTER(native.Knowledge),
         c.POINTER(native.PUBLIC_HISTORY), c.POINTER(native._Action), size, size, integer,
         c.POINTER(RequirementProfile)),
        ("cards_priority_search_report", integer, ptr, config, integer, c.POINTER(Result),
         c.POINTER(RootRow), size, c.POINTER(size)),
        ("cards_priority_choose_plan", integer, ptr, config, integer, c.POINTER(Result),
         c.POINTER(native._Action), size, c.POINTER(size)),
    )
    for name, result, *arguments in bindings:
        function = getattr(dll, name)
        function.restype = result
        function.argtypes = arguments
    return dll


def compare(dll, position, config, budgets, repeats):
    plan = (native._Action * 4096)()
    before = dll.cards_priority_hash(position)
    results = []
    for budget in budgets:
        config.iterations = budget
        expected = {}
        for repeat in range(repeats):
            for bounded in (False, True) if repeat % 2 == 0 else (True, False):
                result, count = Result(), c.c_size_t()
                cpu, wall = process_time_ns(), perf_counter_ns()
                if bounded:
                    ok = dll.cards_priority_choose_plan(position, c.byref(config), BOUNDED, c.byref(result),
                                                        plan, len(plan), c.byref(count))
                else:
                    ok = dll.cards_priority_search_report(position, c.byref(config), ORDINARY, c.byref(result),
                                                           None, 0, c.byref(count))
                wall, cpu = perf_counter_ns() - wall, process_time_ns() - cpu
                if not ok or result.search.trajectories != budget or before != dll.cards_priority_hash(position):
                    raise RuntimeError(f"Invalid search result for bounded={bounded}, budget={budget}")
                work = dict(worlds=result.worlds, trajectories=result.search.trajectories,
                            advances=result.search.advances, nodes=result.search.nodes,
                            root_actions=result.root_actions, covered=result.covered_actions,
                            neural_priors=result.neural_priors, neural_values=result.neural_values,
                            material_fallbacks=result.heuristic_values, history_advances=result.history_advances,
                            plan=actions_key(plan[:count.value] if bounded else (result.search.choice,)))
                if work != expected.setdefault(bounded, work):
                    raise RuntimeError(f"Search changed on repeat for bounded={bounded}, budget={budget}")
                results.append(dict(bounded=bounded, budget=budget, repeat=repeat, cpu_ns=cpu, wall_ns=wall, **work))
    return results


def profile_root(dll, position, model, knowledge, history):
    """Measure one representative policy call outside the timed searches."""
    count = dll.cards_priority_actions(position, None, 0)
    if not 0 < count <= 64:
        return {"atomic_actions": count, "profile": "menu outside diagnostic width"}
    actions = (native._Action * count)()
    if dll.cards_priority_actions(position, actions, count) != count:
        raise RuntimeError("The live menu changed during encoding measurement")
    public = dll.cards_priority_public_history(history, position)
    features = {"atomic_actions": count}

    @native.FEATURE_VISITOR
    def observe(_, pointer, _embeddings, _hidden):
        batch = pointer.contents
        features.update({name: getattr(batch, name).count for name in ("entities", "relations", "arguments")})

    arguments = (model, position, c.byref(knowledge), public, actions, count)
    if not dll.cards_visit_entity_features_with_history(*arguments, observe, None):
        return {**features, "profile": "unsupported action encoding"}
    profile, repeats = RequirementProfile(), 16
    if not dll.cards_profile_requirement_relations(*arguments, repeats, 0, c.byref(profile)):
        return {**features, "profile": "unsupported timing"}
    features.update(feature_ns=profile.feature_ns / repeats, forward_ns=profile.forward_ns / repeats,
                    relation_allocations=profile.relation_allocations,
                    relation_allocated_bytes=profile.relation_allocated_bytes,
                    requirement_rows=profile.requirement_rows)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="directory containing the archived dataset.json")
    parser.add_argument("--archive-library", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="current DLL used for both measured variants")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=133030006)
    parser.add_argument("--matchup", nargs=2, choices=native.COLORS, default=("white", "red"))
    parser.add_argument("--turn", type=int, nargs="+", required=True, help="first eligible search in each listed turn")
    parser.add_argument("--budget", type=native.count_arg, nargs="+", default=[24, 64, 128, 256])
    parser.add_argument("--repeats", type=native.count_arg, default=2)
    parser.add_argument("--offer-mana", action="store_true", help="enable explicit mana actions in both variants")
    parser.add_argument("--profile-root", action="store_true", help="time root encoding and inference separately")
    parser.add_argument("--save-actions", type=Path, help="save the archived action prefix for later experiments")
    args = parser.parse_args()
    manifest = json.loads((args.archive / "dataset.json").read_text(encoding="utf-8"))
    if (native.digest(args.archive_library) != manifest["native"]
            or native.digest(args.model) != manifest["teacher_sha256"]):
        raise ValueError("The archived engine or model does not match the dataset")
    budget = tuple(manifest["budget"])
    native.initialize(args.archive_library.resolve(), args.archive / f"encoder-v{manifest['schema']}.pv", budget,
                      True, manifest["teacher"], args.model.resolve(), manifest["schema"])
    dll = bind_replay(args.library.resolve())
    model = native.load_model(dll, args.model.resolve(), (manifest["schema"],))

    starter = (args.seed - manifest["seed"]) % 2
    game = native.create_game(args.matchup, args.seed, starter, manifest["open_lists"])
    replay_game = native._GameConfig.from_buffer_copy(game)
    if args.offer_mana:
        replay_game.menu_flags |= OFFER_MANA
    position = dll.cards_start_game(c.byref(replay_game))
    history = dll.cards_priority_history_create()
    if not position or not history:
        raise RuntimeError("Could not initialise replay")
    dll.cards_priority_history_enable_features(history)
    knowledge = native.Knowledge()
    before, after = PositionImage(), PositionImage()
    dll.cards_priority_image(position, c.byref(before))
    seed = [args.seed ^ 0x243f6a88, args.seed ^ 0x85a308d3]
    wanted = set(args.turn)
    report, failures = native._Report(), []
    archive = native._library.cards_play_match
    archive.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                        c.POINTER(native._Report), _Observer, c.c_void_p, c.c_int)
    archive.restype = c.c_int
    action_output = args.save_actions.open("x", encoding="utf-8", buffering=1) if args.save_actions else nullcontext()
    with action_output as action_log, args.output.open("x", encoding="utf-8", buffering=1) as output:
        output.write(json.dumps(dict(seed=args.seed, starter=starter, turns=args.turn, budgets=args.budget,
                                     archive_budget=budget, library=native.digest(args.library),
                                     archive_library=manifest["native"], model=manifest["teacher_sha256"],
                                     mana_menu=bool(replay_game.menu_flags & OFFER_MANA))) + "\n")
        if action_log:
            action_log.write(json.dumps(dict(seed=args.seed, starter=starter, model=manifest["teacher_sha256"],
                                             archive_library=manifest["native"], budget=budget,
                                             open_lists=manifest["open_lists"], matchup=args.matchup,
                                             offer_mana=args.offer_mana)) + "\n")

        @_Observer
        def replay(_, pointer):
            nonlocal before, after
            event = pointer.contents
            try:
                if (before.turn != event.turn or before.phase != event.phase
                        or dll.cards_priority_actor(position) != event.actor):
                    raise ValueError("Current engine diverged from the archived action sequence")
                if action_log:
                    row = {name: getattr(event, name) for name in
                           ("turn", "phase", "decision", "actor", "options", "trajectories")}
                    action_log.write(json.dumps(dict(row, action=actions_key((event.action,))[0])) + "\n")
                if event.turn in wanted and event.trajectories > 0 and event.decision <= 3:
                    config = native.Config(seed[event.actor], budget[0], budget[1], budget[2], knowledge,
                                           3, budget[3], model, history, 3)
                    comparisons = compare(dll, position, config, args.budget, args.repeats)
                    wanted.remove(event.turn)
                    row = dict(turn=event.turn, phase=event.phase, decision=event.decision, actor=event.actor,
                               seed=seed[event.actor], options=event.options, stack=before.stack_size,
                               battlefield=sum(card.zone == 3 for card in before.cards[:before.card_count]),
                               archive_search_ns=event.elapsed_ns, searches=comparisons)
                    if args.profile_root:
                        row["root_encoding"] = profile_root(dll, position, model, knowledge, history)
                    output.write(json.dumps(row) + "\n")
                    print(f"Compared turn {event.turn}, {row['battlefield']} permanents, "
                          f"{event.options} atomic options", flush=True)
                    if not wanted:
                        return 0
                if event.trajectories:
                    seed[event.actor] += 1
                if not dll.cards_priority_apply_with_history(position, event.action, history, c.byref(knowledge),
                                                             c.byref(before), c.byref(after)):
                    raise ValueError("Current engine rejected an archived move")
                dll.cards_priority_clear_undo(position)
                before, after = after, before
                return 1
            except Exception as error:
                failures.append(error)
                return 0

        try:
            turns, decisions = manifest["match_limits"]
            ok = archive(c.byref(game), native.match_agents("teacher", 0), turns, decisions,
                         c.byref(report), replay, None, 1)
            if failures:
                raise RuntimeError("Could not replay the archived game") from failures[0]
            if not ok or wanted:
                raise RuntimeError(f"Archived game stopped on turn {report.turn}. Missing turns {sorted(wanted)}")
        finally:
            dll.cards_priority_history_destroy(history)
            dll.cards_priority_destroy(position)
            dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    main()
