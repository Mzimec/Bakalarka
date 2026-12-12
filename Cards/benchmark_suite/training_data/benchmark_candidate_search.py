"""Compare bounded candidate generation and search-local caching on a recorded game."""

import argparse
import ctypes as c
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from compare_bounded_positions import (
    OFFER_MANA, PositionImage, RequirementProfile, Result, actions_key, bind_replay, native, profile_root,
)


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
FORWARD_OPTIONS = {"ranked64-repeat": 1, "ranked64-original": 0, "ranked64-relation": 2, "ranked64-endpoints": 6,
                   "ranked64-semantics": 14, "ranked64-subtree": 94}
NEURAL_MODES = ("ranked64-original", "ranked64-relation", "ranked64-endpoints", "ranked64-semantics", "ranked64",
                "ranked64-original-cache", "ranked64-cache")
FORWARD_STAGES = ("semantic", "entity", "entity_pool", "relation", "requirement", "relation_pool",
                  "global_state", "argument", "argument_tree", "action", "policy", "value")
DETAIL_STAGES = ("requirement_features", "requirement_endpoints", "requirement_activation", "argument_tree_matrix",
                 "requirement_float_activation", "sampled_timer_overhead", "argument_subtree_lookup")
FORWARD_COUNTS = ("batches", "state_batches", "reused_state_batches", "workspace_allocations", "workspace_bytes",
                  "relation_endpoint_projections", "relation_endpoint_reuses",
                  "argument_endpoint_projections", "argument_endpoint_reuses", "argument_semantic_reuses",
                  "argument_feature_cells", "argument_nonzeros")
DETAIL_COUNTS = ("requirement_nonzeros", "requirement_activation_lanes", "argument_tree_products",
                 "requirement_feature_rows", "unique_requirement_features", "argument_subtrees",
                 "unique_argument_subtrees", "duplicate_subtrees_in_chunk")
GRAPH_COUNTS = ("graph_visible_cards", "graph_abilities", "graph_links", "graph_inactive_links",
                "graph_entity_pairs", "graph_unique_assessments", "graph_unsatisfied_rows", "graph_inactive_rows")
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
    _fields_ += [(name, ForwardStage) for name in DETAIL_STAGES] + [(name, c.c_uint64) for name in DETAIL_COUNTS]
    _fields_ += [("activation_ranges", c.c_uint64 * 5)]
    _fields_ += [("float_activation_abs_error", c.c_double), ("float_activation_max_error", c.c_double)]
    _fields_ += [(name, c.c_uint64) for name in GRAPH_COUNTS] + [("requirement_rows_by_mechanic", c.c_uint64 * 32)]
    _fields_ += [(name, c.c_uint64) for name in ("subtree_cache_hits", "subtree_cache_bytes", "subtree_cached_embeddings")]


class SubtreeWork(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("nodes", "unique", "within_chunk_duplicates")]


class NeuralWork(c.Structure):
    search_counts = (*LEAF_COUNTS, "trajectory_paths_fingerprint", "root_visits_fingerprint")
    _fields_ = [("search", Work), ("forward", ForwardWork)] + [(name, c.c_uint64) for name in search_counts]
    _fields_ += [("subtrees_by_request", SubtreeWork * 20), ("subtrees_by_turn", SubtreeWork * 3)]

    def report(self):
        return {
            **{name: {field: getattr(getattr(self.forward, name), field) for field, _ in ForwardStage._fields_}
               for name in (*FORWARD_STAGES, *DETAIL_STAGES)},
            **{name: getattr(self.forward, name) for name in (*FORWARD_COUNTS, *DETAIL_COUNTS, *GRAPH_COUNTS)},
            **{name: getattr(self, name) for name in self.search_counts},
            "activation_ranges": list(self.forward.activation_ranges),
            "float_activation_mean_error": self.forward.float_activation_abs_error / max(1, sum(self.forward.activation_ranges)),
            "float_activation_max_error": self.forward.float_activation_max_error,
            "requirement_rows_by_mechanic": {i: count for i, count in enumerate(self.forward.requirement_rows_by_mechanic) if count},
            **{name: getattr(self.forward, name) for name in ("subtree_cache_hits", "subtree_cache_bytes",
                                                              "subtree_cached_embeddings")},
            **{name: {i: {field: getattr(row, field) for field, _ in SubtreeWork._fields_}
                      for i, row in enumerate(getattr(self, name)) if row.nodes}
               for name in ("subtrees_by_request", "subtrees_by_turn")},
        }


def option_flags(mode):
    return FORWARD_OPTIONS.get(mode.removesuffix("-cache"), 30)


def candidate_options(mode):
    if mode == "schema5":
        return MODES["ranked64-cache"]
    if mode.removesuffix("-cache") in FORWARD_OPTIONS:
        return MODES["ranked64-cache" if mode.endswith("-cache") else "ranked64"]
    return MODES[mode]


def compare(dll, position, config, modes, repeats, profile_inference, detailed_profile=False, factorized_model=None):
    function = dll.cards_priority_neural_search_v2 if profile_inference else dll.cards_priority_candidate_search
    before = dll.cards_priority_hash(position)
    output, count = Result(), c.c_size_t()
    plan = (native._Action * 4096)()
    work = NeuralWork() if profile_inference else Work()
    options = {name: candidate_options(name) for name in modes}
    settings = {name: native.CandidateSearchOptions(*options[name]) for name in modes}
    factorized_config = native.Config.from_buffer_copy(config)
    if factorized_model:
        factorized_config.model = factorized_model
    scores = {name: {"options": options[name], "cpu_ns": [], "wall_ns": []} for name in modes}
    for repeat in range(repeats + 1):
        profiling = repeat == repeats
        indices = range(len(modes)) if repeat % 2 == 0 else reversed(range(len(modes)))
        for i in indices:
            name = modes[i]
            row = scores[name]
            cpu, wall = process_time_ns(), perf_counter_ns()
            flags = option_flags(name) | (32 if detailed_profile and profiling else 0)
            extra = (flags,) if profile_inference else ()
            arm = factorized_config if name == "schema5" else config
            ok = function(position, c.byref(arm), c.byref(settings[name]), *extra, c.byref(output), plan,
                          len(plan), c.byref(count), c.byref(work) if profiling else None)
            wall, cpu = perf_counter_ns() - wall, process_time_ns() - cpu
            if not ok or not count.value or output.search.trajectories != config.iterations:
                raise RuntimeError(f"Search failed for {name}, status={ok}, plan={count.value}, "
                                   f"trajectories={output.search.trajectories}/{config.iterations}")
            if before != dll.cards_priority_hash(position):
                raise RuntimeError(f"Search mutated the live position for {name}")
            signature = dict(plan=actions_key(plan[:count.value]), worlds=output.worlds,
                             trajectories=output.search.trajectories, root_actions=output.root_actions,
                             nodes=output.search.nodes, advances=output.search.advances,
                             covered_actions=output.covered_actions, mean_value=output.mean_value,
                             neural_values=output.neural_values, heuristic_values=output.heuristic_values,
                             history_advances=output.history_advances)
            if row.setdefault("result", signature) != signature:
                raise RuntimeError(f"Search result changed across repetitions for {name}")
            if profiling:
                search = work.search if profile_inference else work
                row.update(work=search.report(), neural_priors=output.neural_priors,
                           heuristic_priors=output.heuristic_priors, profile_wall_ns=wall)
                if profile_inference:
                    row["inference"] = work.report()
            else:
                row["cpu_ns"].append(cpu)
                row["wall_ns"].append(wall)
    for name in modes:
        reference = name.replace("-subtree", "") if "-subtree" in name else name.removesuffix("-cache")
        if name != reference and reference in scores:
            cached, baseline = scores[name], scores[reference]
            if (cached["result"] != baseline["result"]
                    or cached["work"]["trajectory_fingerprint"] != baseline["work"]["trajectory_fingerprint"]):
                raise RuntimeError(f"{name} changed the search trajectories for {reference}")
    if profile_inference and "ranked64-original" in scores:
        baseline = scores["ranked64-original"]
        for name, row in scores.items():
            row["agreement"] = {
                "selected_plan": row["result"]["plan"] == baseline["result"]["plan"],
                "root_visits": row["inference"]["root_visits_fingerprint"] == baseline["inference"]["root_visits_fingerprint"],
                "trajectory_paths": row["inference"]["trajectory_paths_fingerprint"]
                == baseline["inference"]["trajectory_paths_fingerprint"],
                "trajectory_and_value_bits": row["work"]["trajectory_fingerprint"]
                == baseline["work"]["trajectory_fingerprint"],
                "root_value_abs_diff": abs(row["result"]["mean_value"] - baseline["result"]["mean_value"]),
            }
    return scores


def exported_features(dll, model, position, knowledge, history, actions):
    """Own a copy of the exact native training export after the callback returns."""
    features = {}

    @native.FEATURE_VISITOR
    def observe(_, pointer, _embeddings, _hidden):
        batch = pointer.contents
        features["states"] = native.matrix(batch.states).copy()
        for name, columns in native.ROW_INDEXES.items():
            rows = getattr(batch, name)
            if name == "arguments":
                columns += ("parent",)
            values = native.matrix(rows).copy() if rows.count else native.np.empty((0, rows.width))
            indices = native.np.column_stack([getattr(rows, key)[:rows.count] for key in columns])
            features[name] = values, indices

    if not dll.cards_visit_entity_features_with_history(model, position, c.byref(knowledge), history,
                                                       actions, len(actions), observe, None):
        raise RuntimeError("Unable to export factorized benchmark features")
    return features


def assert_same_rows(before, after):
    native.np.testing.assert_array_equal(before["states"], after["states"])
    for field in native.ROW_INDEXES:
        for left, right in zip(before[field], after[field]):
            native.np.testing.assert_array_equal(left, right, err_msg=field)


def compare_factorized_features(dll, baseline, factorized, position, knowledge, history, image, actor):
    count = dll.cards_priority_actions(position, None, 0)
    actions = (native._Action * count)()
    if dll.cards_priority_actions(position, actions, count) != count:
        raise RuntimeError("The live menu changed during encoding measurement")
    public = dll.cards_priority_public_history(history, position)
    requirements = []
    exports = [exported_features(dll, model, position, knowledge, public, actions) for model in (baseline, factorized)]
    for features in exports:
        values, indices = features["relations"]
        requirement = values[:, 21] != 0  # Opportunity context starts at column 20.
        requirements.append((values[requirement], indices[requirement]))
        features["relations"] = values[~requirement], indices[~requirement]
    assert_same_rows(*exports)
    fact_rows, fact_indices = requirements[1]
    if (len(fact_rows) > len(requirements[0][0])
            or not native.np.all(native.np.abs(fact_rows[:, 0]) == math.log1p(1))
            or not native.np.all(fact_indices[:, 0] == fact_indices[:, 1])):
        raise RuntimeError("Factorized requirements must share pair trees and retain their bound entity and role")
    hidden_check = check_hidden_swap(dll, factorized, knowledge, image, actor)
    return {"requirements": [len(rows) for rows, _ in requirements], "invariant_rows": True,
            "hidden_swap_checked": hidden_check,
            "root_profiles": [profile_root(dll, position, model, knowledge, history) for model in (baseline, factorized)]}


def check_hidden_swap(dll, model, knowledge, image, actor):
    cards = image.cards[:image.card_count]
    pairs = ((i, j) for i, card in enumerate(cards) for j, other in enumerate(cards)
             if card.owner != actor and card.zone == 2 and not knowledge.public_hand[i // 32] & (1 << (i % 32))
             and other.owner == card.owner and other.zone == 1 and card.kind != other.kind)
    pair = next(pairs, None)
    if pair is None:
        return False
    i, j = pair
    swapped = PositionImage.from_buffer_copy(image)
    swapped.cards[i].kind, swapped.cards[j].kind = cards[j].kind, cards[i].kind
    public = [PositionImage.from_buffer_copy(frame) for frame in (image, swapped)]
    for frame in public:
        frame.cards[i].zone = 5  # Put the two different cards in a public graveyard as a positive control.
    positions = [dll.cards_priority_create(c.byref(frame)) for frame in (image, swapped, *public)]
    try:
        if not all(positions):
            raise RuntimeError("The hidden swap fixture could not be imported")
        empty = (native._Action * 0)()
        assert_same_rows(*(exported_features(dll, model, position, knowledge, None, empty) for position in positions[:2]))
        left, right = (exported_features(dll, model, position, knowledge, None, empty) for position in positions[2:])
        if all(native.np.array_equal(a, b) for a, b in zip(left["entities"], right["entities"])):
            raise RuntimeError("The revealed card did not change the actor's public features")
        return True
    finally:
        for position in positions:
            if position:
                dll.cards_priority_destroy(position)


def projection_inputs(dll, model, position, knowledge, public, actions, count):
    profile = RequirementProfile()
    arguments = (model, position, c.byref(knowledge), public, actions, count)
    if not dll.cards_profile_requirement_relations(*arguments, 1, 0, c.byref(profile)):
        raise RuntimeError("Unable to count requirement rows")
    result = {}

    def features(rows, i):
        begin = i * rows.width
        return tuple(rows.values[begin:begin + rows.width])

    @native.FEATURE_VISITOR
    def observe(_, pointer, _embeddings, _hidden):
        batch = pointer.contents
        relations = batch.relations
        requirements = set()
        for i in range(relations.count - profile.requirement_rows, relations.count):
            requirements.add((relations.source[i], relations.target[i], features(relations, i)))
        rows = batch.arguments
        # Intern complete subtrees bottom-up, including children in their original sibling order.
        children = [[] for _ in range(rows.count)]
        row_inputs, subtree_inputs = set(), {}
        nonzeros = 0
        for i in reversed(range(rows.count)):
            row_features = features(rows, i)
            nonzeros += sum(value != 0. for value in row_features)
            key = (rows.source[i], rows.target[i], rows.bundle[i], row_features)
            row_inputs.add(key)
            subtree = (key, tuple(reversed(children[i])))
            signature = subtree_inputs.setdefault(subtree, len(subtree_inputs))
            if rows.parent[i] >= 0:
                children[rows.parent[i]].append(signature)
        result.update(requirement_rows=profile.requirement_rows, unique_requirement_inputs=len(requirements),
                      argument_rows=rows.count, argument_width=rows.width, argument_nonzeros=nonzeros,
                      dense_argument_bytes=rows.count * rows.width * c.sizeof(c.c_double),
                      unique_argument_rows=len(row_inputs), unique_argument_subtrees=len(subtree_inputs))

    if not dll.cards_visit_entity_features_with_history(*arguments, observe, None) or not result:
        raise RuntimeError("Unable to inspect neural feature inputs")
    return result


def compare_predictions(dll, position, model, knowledge, history, actor, modes):
    """Compare visible inference inputs independently of PUCT feedback."""
    action_count = dll.cards_priority_actions(position, None, 0)
    if action_count > 4096:
        return {"atomic_actions": action_count, "skipped": "diagnostic menu exceeds 4096 actions"}
    actions = (native._Action * action_count)()
    if dll.cards_priority_actions(position, actions, action_count) != action_count:
        raise RuntimeError("The live menu changed during prediction comparison")
    public = dll.cards_priority_public_history(history, position)
    scores = (c.c_double * action_count)()
    value = c.c_double()
    flags = sorted({option_flags(name) for name in modes} | {0})

    def evaluate(mask, viewer, count):
        if not dll.cards_predict_neural_menu(model, position, viewer, c.byref(knowledge), public, actions,
                                            count, mask, scores, c.byref(value)):
            raise RuntimeError(f"Unable to compare neural predictions for mask {mask}, viewer {viewer}")
        return list(scores[:count]), value.value

    def probabilities(logits):
        maximum = max(logits, default=0.)
        weights = [math.exp(logit - maximum) for logit in logits]
        total = sum(weights)
        return [weight / total for weight in weights]

    baseline, baseline_value = evaluate(0, actor, action_count)
    _, opponent_value = evaluate(0, 1 - actor, 0)
    policy = probabilities(baseline)
    argmax = baseline.index(max(baseline)) if baseline else None
    results = {}
    for mask in flags:
        logits, estimate = evaluate(mask, actor, action_count)
        _, opponent_estimate = evaluate(mask, 1 - actor, 0)
        delta = [abs(left - right) for left, right in zip(baseline, logits)]
        row = dict(max_logit_abs_diff=max(delta, default=0.), mean_logit_abs_diff=sum(delta) / max(1, action_count),
                   actor_value_abs_diff=abs(baseline_value - estimate),
                   opponent_value_abs_diff=abs(opponent_value - opponent_estimate),
                   max_policy_abs_diff=max((abs(a - b) for a, b in zip(policy, probabilities(logits))), default=0.),
                   top_action=(logits.index(max(logits)) if logits else None) == argmax)
        if (not all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) for a, b in zip(baseline, logits))
                or max(row["actor_value_abs_diff"], row["opponent_value_abs_diff"], row["max_policy_abs_diff"]) > 1e-10):
            raise RuntimeError(f"Numerical prediction mismatch for mask {mask}: {row}")
        results[mask] = row
    return {"atomic_actions": action_count, "by_forward_options": results,
            "projection_inputs": projection_inputs(dll, model, position, knowledge, public, actions, action_count)}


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
    parser.add_argument("--modes", choices=tuple(dict.fromkeys((*MODES, *NEURAL_MODES, *FORWARD_OPTIONS,
                                                               "ranked64-subtree-cache"))), nargs="+")
    parser.add_argument("--profile-inference", action="store_true", help="profile the Schema 4 forward pass and leaf reuse")
    parser.add_argument("--detailed-profile", action="store_true", help="also sample kernel timings and audit subtree identities")
    parser.add_argument("--width-model", action="append", type=Path, default=[],
                        help="profile this additional model on the same visible atomic root menu")
    parser.add_argument("--factorized-model", type=Path,
                        help="compare Schema 5 using the identical weights and flags as the archived Schema 4 model")
    args = parser.parse_args()
    modes = args.modes or (NEURAL_MODES if args.profile_inference else list(MODES))
    if args.detailed_profile and not args.profile_inference:
        parser.error("--detailed-profile requires --profile-inference")
    if any(name not in MODES for name in modes) and not args.profile_inference:
        parser.error("forward ablations require --profile-inference")
    if args.factorized_model:
        original, factorized = args.model.read_bytes(), args.factorized_model.read_bytes()
        if (not args.profile_inference or original[:8] != b"CARDPV06" or factorized[:8] != b"CARDPV07"
                or original[8:] != factorized[8:]):
            parser.error("--factorized-model requires profiling and an identical model payload")
        modes = (*modes, "schema5")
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
    function = dll.cards_priority_neural_search_v2 if args.profile_inference else dll.cards_priority_candidate_search
    extra = (c.c_int,) if args.profile_inference else ()
    function.argtypes = (c.c_void_p, c.POINTER(native.Config), c.POINTER(native.CandidateSearchOptions), *extra,
                         c.POINTER(Result), c.POINTER(native._Action), c.c_size_t, c.POINTER(c.c_size_t),
                         c.POINTER(NeuralWork if args.profile_inference else Work))
    function.restype = c.c_int
    if args.profile_inference:
        dll.cards_predict_neural_menu.argtypes = (
            c.c_void_p, c.c_void_p, c.c_int, c.POINTER(native.Knowledge), c.c_void_p, c.POINTER(native._Action),
            c.c_size_t, c.c_int, c.POINTER(c.c_double), c.POINTER(c.c_double))
        dll.cards_predict_neural_menu.restype = c.c_int
    model = native.load_model(dll, args.model.resolve(), (4,))
    factorized_model = None
    game = native.create_game(archive.get("matchup", ("white", "red")), archive["seed"], archive["starter"], archive["open_lists"])
    game.menu_flags |= OFFER_MANA
    position = dll.cards_start_game(c.byref(game))
    history = dll.cards_priority_history_create()
    width_models = {}
    try:
        if not position or not history:
            raise RuntimeError("Could not initialise the benchmark position")
        dll.cards_priority_history_enable_features(history)
        if args.factorized_model:
            dll.cards_priority_create.argtypes = (c.POINTER(PositionImage),)
            dll.cards_priority_create.restype = c.c_void_p
            factorized_model = native.load_model(dll, args.factorized_model.resolve(), (5,))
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
                                         turns=args.turn, iterations=args.iterations, repeats=args.repeats,
                                         detailed_profile=args.detailed_profile,
                                         factorized_model=native.digest(args.factorized_model) if args.factorized_model else None)) + "\n")
            for event in events:
                actor, turn, phase, decision = (event[name] for name in ("actor", "turn", "phase", "decision"))
                if (before.turn, before.phase, dll.cards_priority_actor(position)) != (turn, phase, actor):
                    raise ValueError("The current engine diverged from the archived action sequence")
                if turn in wanted and event["trajectories"] and decision in decisions:
                    config = native.Config(seeds[actor], worlds, args.iterations, depth, knowledge,
                                           3, settlement, model, history, 3)
                    scores = compare(dll, position, config, modes, args.repeats, args.profile_inference,
                                     args.detailed_profile, factorized_model)
                    battlefield = sum(card.zone == 3 for card in before.cards[:before.card_count])
                    row = dict(turn=turn, phase=phase, decision=decision, actor=actor,
                               battlefield=battlefield, seed=seeds[actor], modes=scores)
                    if args.profile_inference:
                        row["prediction_agreement"] = compare_predictions(dll, position, model, knowledge, history, actor, modes)
                    if factorized_model:
                        row["factorized_features"] = compare_factorized_features(
                            dll, model, factorized_model, position, knowledge, history, before, actor)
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
        if factorized_model:
            dll.cards_pooled_model_destroy(factorized_model)
        for handle in width_models.values():
            dll.cards_pooled_model_destroy(handle)
        if history:
            dll.cards_priority_history_destroy(history)
        if position:
            dll.cards_priority_destroy(position)
        dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    main()
