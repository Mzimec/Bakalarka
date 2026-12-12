"""Compare bounded candidate generation and search-local caching on a recorded game."""

import argparse
import ctypes as c
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from compare_bounded_positions import OFFER_MANA, PositionImage, Result, actions_key, bind_replay, native, profile_root


MODES = {
    "ranked64": (0, 0, 0),
    "random64": (64, 64, 0),
    "random32": (32, 32, 0),
    "random16": (16, 16, 0),
    "random8": (8, 8, 0),
    "ranked64-cache": (0, 0, 1),
    "random64-cache": (64, 64, 1),
    "random32x16-cache": (32, 16, 1),
    "random32x16": (32, 16, 0),
}
NEURAL_MODES = ("ranked64-repeat", "ranked64", "ranked64-cache")
FORWARD_STAGES = ("semantic", "entity", "entity_pool", "relation", "requirement", "relation_pool",
                  "global_state", "argument", "argument_tree", "action", "policy", "value")
FORWARD_COUNTS = ("batches", "state_batches", "reused_state_batches", "workspace_allocations", "workspace_bytes")
LEAF_COUNTS = ("leaf_predictions", "unique_leaf_inputs", "policy_leaf_overlap", "leaf_calls_with_prior_value")
STAGES = ("atomic", "combat", "ranking", "requests", "mana", "filtering",
          "policy", "value", "apply", "rollback", "sampling", "tree")
COUNTERS = ("state_encoding_ns", "action_encoding_ns", "forward_ns", "encoded_actions",
            "proposals", "scored_proposals", "random_attempts", "combat_plans", "request_plans", "mana_plans",
            "discarded_candidates", "node_visits", "internal_menus", "repeated_internal_menus",
            "cache_hits", "cache_misses", "cached_priors", "cache_entries", "cache_payload_bytes",
            "trajectory_fingerprint")


class Stage(c.Structure):
    _fields_ = [("calls", c.c_uint64), ("wall_ns", c.c_uint64)]


class MenuWork(c.Structure):
    _fields_ = [("menus", c.c_uint64), ("candidates", c.c_uint64)]


class Work(c.Structure):
    _fields_ = ([(name, Stage) for name in STAGES] + [(name, c.c_uint64) for name in COUNTERS]
                + [("by_request", MenuWork * 20), ("by_depth", MenuWork * 192)])

    def report(self):
        return {
            **{name: dict(calls=getattr(self, name).calls, wall_ns=getattr(self, name).wall_ns) for name in STAGES},
            **{name: getattr(self, name) for name in COUNTERS},
            **{name: {i: dict(menus=row.menus, candidates=row.candidates)
                      for i, row in enumerate(getattr(self, name)) if row.menus} for name in ("by_request", "by_depth")},
        }


class ForwardStage(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("calls", "rows", "wall_ns", "thread_cpu_ns")]


class ForwardWork(c.Structure):
    _fields_ = [(name, ForwardStage) for name in FORWARD_STAGES]
    _fields_ += [(name, c.c_uint64) for name in FORWARD_COUNTS]


class NeuralWork(c.Structure):
    _fields_ = [("search", Work), ("forward", ForwardWork)] + [(name, c.c_uint64) for name in LEAF_COUNTS]

    def report(self):
        return {
            **{name: {field: getattr(getattr(self.forward, name), field) for field, _ in ForwardStage._fields_}
               for name in FORWARD_STAGES},
            **{name: getattr(self.forward, name) for name in FORWARD_COUNTS},
            **{name: getattr(self, name) for name in LEAF_COUNTS},
        }


def compare(dll, position, config, modes, repeats, profile_inference):
    function = dll.cards_priority_neural_search if profile_inference else dll.cards_priority_candidate_search
    before = dll.cards_priority_hash(position)
    output, count = Result(), c.c_size_t()
    plan = (native._Action * 4096)()
    work = NeuralWork() if profile_inference else Work()
    options = {name: MODES[name.removesuffix("-repeat")] for name in modes}
    settings = {name: native.CandidateSearchOptions(*options[name]) for name in modes}
    scores = {name: {"options": options[name], "cpu_ns": [], "wall_ns": []} for name in modes}
    for repeat in range(repeats + 1):
        profiling = repeat == repeats
        indices = range(len(modes)) if repeat % 2 == 0 else reversed(range(len(modes)))
        for i in indices:
            name = modes[i]
            row = scores[name]
            cpu, wall = process_time_ns(), perf_counter_ns()
            extra = (name.endswith("-repeat"),) if profile_inference else ()
            ok = function(position, c.byref(config), c.byref(settings[name]), *extra, c.byref(output), plan,
                          len(plan), c.byref(count), c.byref(work) if profiling else None)
            wall, cpu = perf_counter_ns() - wall, process_time_ns() - cpu
            if not ok or not count.value or output.search.trajectories != config.iterations:
                raise RuntimeError(f"Search failed for {name}")
            if before != dll.cards_priority_hash(position):
                raise RuntimeError(f"Search mutated the live position for {name}")
            signature = dict(plan=actions_key(plan[:count.value]), worlds=output.worlds,
                             trajectories=output.search.trajectories, root_actions=output.root_actions,
                             nodes=output.search.nodes, advances=output.search.advances,
                             covered_actions=output.covered_actions, mean_value=output.mean_value,
                             neural_values=output.neural_values, history_advances=output.history_advances)
            if row.setdefault("result", signature) != signature:
                raise RuntimeError(f"Search result changed across repetitions for {name}")
            if profiling:
                search = work.search if profile_inference else work
                row.update(work=search.report(), neural_priors=output.neural_priors, profile_wall_ns=wall)
                if profile_inference:
                    row["inference"] = work.report()
            else:
                row["cpu_ns"].append(cpu)
                row["wall_ns"].append(wall)
    for name in modes:
        reference = name.removesuffix("-cache").removesuffix("-repeat")
        if name != reference and reference in scores:
            cached, baseline = scores[name], scores[reference]
            if (cached["result"] != baseline["result"]
                    or cached["work"]["trajectory_fingerprint"] != baseline["work"]["trajectory_fingerprint"]):
                raise RuntimeError(f"{name} changed the search trajectories for {reference}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, required=True, help="archived action prefix in JSONL format")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turn", type=int, nargs="+", required=True)
    parser.add_argument("--combat", action="store_true", help="capture the first searched attack or block in each turn")
    parser.add_argument("--iterations", type=native.count_arg, default=128)
    parser.add_argument("--repeats", type=native.count_arg, default=2)
    parser.add_argument("--modes", choices=(*MODES, "ranked64-repeat"), nargs="+")
    parser.add_argument("--profile-inference", action="store_true", help="profile the Schema 4 forward pass and leaf reuse")
    parser.add_argument("--width-model", action="append", type=Path, default=[],
                        help="profile this additional model on the same visible atomic root menu")
    args = parser.parse_args()
    modes = args.modes or (NEURAL_MODES if args.profile_inference else list(MODES))
    if "ranked64-repeat" in modes and not args.profile_inference:
        parser.error("ranked64-repeat requires --profile-inference")
    with args.actions.open(encoding="utf-8") as stream:
        archive = json.loads(next(stream))
        events = [json.loads(line) for line in stream]
    wanted = set(args.turn)
    decisions = (1, 2) if args.combat else (0, 1, 2, 3)
    available = {event["turn"] for event in events if event["trajectories"] and event["decision"] in decisions}
    if missing := wanted - available:
        parser.error(f"no matching decision captured for turns {sorted(missing)}")
    if native.digest(args.model) != archive["model"]:
        raise ValueError("The benchmark model does not match the recorded game")
    library = args.library.resolve()
    native.initialize(library, None, tuple(archive["budget"]))
    dll = bind_replay(library)
    function = dll.cards_priority_neural_search if args.profile_inference else dll.cards_priority_candidate_search
    extra = (c.c_int,) if args.profile_inference else ()
    function.argtypes = (c.c_void_p, c.POINTER(native.Config), c.POINTER(native.CandidateSearchOptions), *extra,
                         c.POINTER(Result), c.POINTER(native._Action), c.c_size_t, c.POINTER(c.c_size_t),
                         c.POINTER(NeuralWork if args.profile_inference else Work))
    function.restype = c.c_int
    model = native.load_model(dll, args.model.resolve(), (4,))
    game = native.create_game(archive.get("matchup", ("white", "red")), archive["seed"], archive["starter"], archive["open_lists"])
    game.menu_flags |= OFFER_MANA
    position = dll.cards_start_game(c.byref(game))
    history = dll.cards_priority_history_create()
    width_models = {}
    try:
        if not position or not history:
            raise RuntimeError("Could not initialise the benchmark position")
        dll.cards_priority_history_enable_features(history)
        for path in args.width_model:
            if path.name in width_models:
                raise ValueError(f"Duplicate width model name {path.name}")
            width_models[path.name] = native.load_model(dll, path.resolve(), (4,))
        knowledge = native.Knowledge()
        before, after = PositionImage(), PositionImage()
        dll.cards_priority_image(position, c.byref(before))
        seeds = [archive["seed"] ^ 0x243f6a88, archive["seed"] ^ 0x85a308d3]
        worlds, _, depth, settlement = archive["budget"]
        with args.output.open("x", encoding="utf-8", buffering=1) as output:
            output.write(json.dumps(dict(archive=archive, library=native.digest(args.library), modes=modes,
                                         turns=args.turn, iterations=args.iterations, repeats=args.repeats)) + "\n")
            for event in events:
                actor, turn, phase, decision = (event[name] for name in ("actor", "turn", "phase", "decision"))
                if (before.turn, before.phase, dll.cards_priority_actor(position)) != (turn, phase, actor):
                    raise ValueError("The current engine diverged from the archived action sequence")
                if turn in wanted and event["trajectories"] and decision in decisions:
                    config = native.Config(seeds[actor], worlds, args.iterations, depth, knowledge,
                                           3, settlement, model, history, 3)
                    scores = compare(dll, position, config, modes, args.repeats, args.profile_inference)
                    battlefield = sum(card.zone == 3 for card in before.cards[:before.card_count])
                    row = dict(turn=turn, phase=phase, decision=decision, actor=actor,
                               battlefield=battlefield, seed=seeds[actor], modes=scores)
                    if width_models:
                        row["root_width_profiles"] = {
                            name: profile_root(dll, position, handle, knowledge, history)
                            for name, handle in width_models.items()
                        }
                    output.write(json.dumps(row) + "\n")
                    print(f"Turn {turn}, {battlefield} permanents: " + ", ".join(
                        f"{mode} {median(row['cpu_ns']) / 1e6:.1f} CPU ms" for mode, row in scores.items()), flush=True)
                    wanted.remove(turn)
                    if not wanted:
                        break
                if event["trajectories"]:
                    seeds[actor] += 1
                if not dll.cards_priority_apply_with_history(position, native._Action(*event["action"]), history,
                                                             c.byref(knowledge), c.byref(before), c.byref(after)):
                    raise ValueError("The current engine rejected an archived move")
                dll.cards_priority_clear_undo(position)
                before, after = after, before
            if wanted:
                raise ValueError(f"No matching decision captured for turns {sorted(wanted)}")
    finally:
        for handle in width_models.values():
            dll.cards_pooled_model_destroy(handle)
        if history:
            dll.cards_priority_history_destroy(history)
        if position:
            dll.cards_priority_destroy(position)
        dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    main()
