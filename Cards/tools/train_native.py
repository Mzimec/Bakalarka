"""Collect native IS-MCTS self-play and train a policy/value checkpoint."""

import argparse
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import combinations
import json
from math import cos, isfinite, pi
import os
from pathlib import Path
import random
from shutil import copyfileobj
from statistics import mean, median
from struct import pack
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "Cards/artifacts/cpp-priority-build/Release/cards_priority.dll"
REFERENCE = ROOT / "Cards/artifacts/worktrees/cpp-mcts/Cards"
sys.path.insert(0, os.environ.get("CARDS_PYTHON_REFERENCE", str(REFERENCE)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from game.ai.training.deep_sets_model import DeepSetsPolicyValueModel
from game.ai.training.entity_features import (
    ACTION_SIZE, ARGUMENT_SIZE, ENTITY_SIZE, GLOBAL_SIZE, GROUPS, RELATION_SIZE, SEMANTIC_SIZE,
    EntityAction, EntityArgument, EntityState,
)
from game.ai.training.export_native_checkpoint import export_checkpoint
from game.ai.training.native_inference import _Batch, _Rows
from game.ai.training.tactical_features import TacticalEntityAction, TacticalEntityState, TACTICAL_ARGUMENT_SIZE
from game.ai.training.tactical_model import TacticalPolicyValueModel
from game.ai.training.training_model import PolicyValueModel
from game.cards.decks import load_arena_starter
from game.simulation.native_match import _Action, _Agent, _Event, _GameConfig, _Report
from native.tools.compare.search_comparison import Config, Knowledge
from fit_profile import FitProfile, unmeasured
from fitting_storage import EncodedRows, open_features
from packed_fitting import FIT_KERNELS, ROW_NAMES, FitTarget, FittingBatch, batch_inputs, from_shards
from transition_training import STACK_CONTEXTS, RELATION_POOLING, VALUE_OBJECTIVES, TRANSITION_FIELDS, TRANSITION_SCALE, TransitionPolicyValueModel

COLORS = ("white", "blue", "black", "red", "green")
TACTICAL_SCHEMAS = (4, 5)
FIT_BACKENDS = ("numpy", "torch-cpu", "torch-cuda")
FIT_PRECISIONS = ("float64", "float32")
FIT_TRANSFER_MODES = ("separate", "packed")
FIT_OPTIMIZER_DEFAULTS = dict(learning_rate_decay=1., value_loss_weight=1., clip_norm=5.)
LR_SCHEDULES = ("exponential", "constant", "plateau", "cosine")
LR_MIN_RATIO, LR_PLATEAU_PATIENCE = .1, 2
PAIRINGS = tuple(combinations(COLORS, 2))
LEARNED_TEACHERS = {"puct-neural": 0, "puct-greedy-32": 21, "puct-final-neural": 54, "puct-final-bounded": 55}
BUILTIN_TEACHERS = {"heuristic": (0, 2, None), "uct-uniform": (27, 0, None),
                    "uct-uniform-mana": (52, 0, None), "uct-greedy-32": (21, 0, None)}
OPPONENTS = {"modular": (3, 0, None), "puct-heuristic": BUILTIN_TEACHERS["heuristic"],
             "uct-uniform": BUILTIN_TEACHERS["uct-uniform"], "uct-uniform-mana": BUILTIN_TEACHERS["uct-uniform-mana"]}
DOUBLE = c.POINTER(c.c_double)
TRAINING_OBSERVER = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.POINTER(Knowledge), c.POINTER(_Event))
HISTORY_WIDTH, HISTORY_COLUMN = 16, 68
OPPONENT_WIDTH = 12
PUBLIC_HISTORY = (c.c_int32 * HISTORY_WIDTH) * 2


class SelfPlayExploration(c.Structure):
    _fields_ = [("root_noise", c.c_double), ("root_concentration", c.c_double),
                ("move_temperature", c.c_double), ("temperature_turns", c.c_int32)]


class CandidateSearchOptions(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("root_random_width", "internal_random_width", "cache_menus")]


EXPLORATION_DEFAULTS = dict(root_noise=0.0, root_concentration=10.0, move_temperature=0.0, temperature_turns=0)
TRAINING_CHEAP_SEARCH = 4
TIERED_BUDGET = dict(version=2, full_probability=0.25, main=[48, 256], attackers=[48, 256],
                     blockers=[24, 128], priority_and_other=[24, 128], move_choice=[16, 64], mana=[8, 32])
COLLECTION_LIMITS = (100, 8000)
COLLECTION_SHARD_SIZE = 25
ATTEMPT_FIELDS = ("seed", "status", "turns", "searches", "trajectories", "advances", "observed_roots",
                  "neural_values", "material_fallbacks", "cpu_ns")
MATCH_OUTCOMES = ("win", "draw", "turn_limit", "decision_limit", "aborted", "unsupported", "error")
HISTORY_OBSERVER = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.POINTER(Knowledge), c.POINTER(_Event),
                              c.POINTER(PUBLIC_HISTORY), c.c_uint32)


class CompletedQEvent(c.Structure):
    # Opt-in collection modes only; native NativeCompletedQEvent has the
    # unchanged NativeDecisionEvent as its first member.
    _fields_ = [("event", _Event), ("policy", DOUBLE)]


FEATURE_VISITOR = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(_Batch), DOUBLE, c.c_size_t)


class CombatTransitions(c.Structure):
    _fields_ = [("matched_worlds", c.c_int32), ("mean", (c.c_double * len(TRANSITION_FIELDS)) * 2)]


ROW_INDEXES = {
    "entities": ("owner", "bundle"),
    "relations": ("source", "target"),
    "actions": ("source", "bundle"),
    "arguments": ("owner", "source", "target", "bundle"),
}
ROW_WIDTHS = dict(entities=ENTITY_SIZE, relations=RELATION_SIZE, actions=ACTION_SIZE, arguments=ARGUMENT_SIZE)
_library = _encoder = _rosters = _budget = None
_teacher = (0, 2, None)
_opponents = {}
_strict_neural = False
COMPLETED_Q_MODES = {"neural-macro-completed-q": 11, "q20-macro-completed-q": 12}
CANDIDATE_MODES = {"ranked": 0, "atomic": 1, "sampled": 2, "neural": 3, "neural-macro": 4, **COMPLETED_Q_MODES}
_candidate_mode = "ranked"


def opponent_spec(text):
    name, separator, weight = text.partition(":")
    if not separator or name not in ("teacher", "puct-checkpoint", *OPPONENTS):
        raise argparse.ArgumentTypeError("opponents use NAME:WEIGHT with teacher, modular, puct-heuristic, "
                                         "uct-uniform, uct-uniform-mana or puct-checkpoint")
    return [name, count_arg(weight)]


def opponent_schedule(specs):
    """Interleave a weighted cycle and record each opponent's index within its own rotation."""
    credits = [0] * len(specs)
    weights = [weight for _, weight in specs]
    seen = [0] * len(specs)
    total = sum(weights)
    schedule = []
    for _ in range(total):
        for i, weight in enumerate(weights):
            credits[i] += weight
        chosen = max(range(len(specs)), key=credits.__getitem__)
        credits[chosen] -= total
        schedule.append((chosen, seen[chosen]))
        seen[chosen] += 1
    return schedule


def bind(path):
    dll = c.CDLL(str(path))
    for name, result, arguments in (
        ("cards_definition_id", c.c_int, (c.c_char_p, c.c_size_t)),
        ("cards_pooled_model_load", c.c_void_p, (c.c_char_p,)),
        ("cards_pooled_model_destroy", None, (c.c_void_p,)),
        ("cards_native_model_schema", c.c_int, (c.c_void_p,)),
        ("cards_play_training_match", c.c_int, (c.POINTER(_GameConfig), c.POINTER(_Agent), c.c_int,
            c.c_int, c.POINTER(_Report), TRAINING_OBSERVER, c.c_void_p)),
        ("cards_visit_entity_features", c.c_int, (c.c_void_p, c.c_void_p, c.POINTER(Knowledge),
            c.POINTER(_Action), c.c_size_t, FEATURE_VISITOR, c.c_void_p)),
        ("cards_entity_semantic_bundle", c.c_int, (c.c_size_t, DOUBLE, c.c_size_t, c.POINTER(c.c_size_t))),
    ):
        function = getattr(dll, name)
        function.argtypes, function.restype = arguments, result
    transitions = getattr(dll, "cards_priority_combat_transitions", None)
    if transitions:
        transitions.argtypes = (c.c_void_p, c.POINTER(Config), c.POINTER(_Action), c.POINTER(CombatTransitions))
        transitions.restype = c.c_int
    return dll


def load_model(dll, path, schemas=(2, *TACTICAL_SCHEMAS)):
    model = dll.cards_pooled_model_load(str(path).encode("utf-8"))
    if not model or dll.cards_native_model_schema(model) not in schemas:
        if model:
            dll.cards_pooled_model_destroy(model)
        raise RuntimeError(f"Unsupported native model {path}")
    return model


def add_collection_limit_args(parser):
    parser.add_argument("--turn-limit", type=count_arg, default=COLLECTION_LIMITS[0],
                        help="stop games that exceed this turn limit")
    parser.add_argument("--decision-limit", type=count_arg, default=COLLECTION_LIMITS[1],
                        help="stop games that exceed this decision limit for either seat")
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--cutoff-value", type=float,
                        help="retain capped games with a legacy value for both seats (-1 < value < 0)")
    cutoff.add_argument("--mask-cutoffs", action="store_true",
                        help="retain policy from capped games and omit their unknown terminal values")
    parser.add_argument("--value-only-per-seat", type=int, default=0,
                        help="sample this many played positions per seat that lack an eligible policy menu")


def add_exploration_args(parser):
    parser.add_argument("--root-noise", type=float, default=EXPLORATION_DEFAULTS["root_noise"],
                        help="fraction of Dirichlet noise mixed into neural root priors during training")
    parser.add_argument("--root-concentration", type=float, default=EXPLORATION_DEFAULTS["root_concentration"],
                        help="total Dirichlet concentration shared across the legal root actions")
    parser.add_argument("--move-temperature", type=float, default=EXPLORATION_DEFAULTS["move_temperature"],
                        help="sample the real move from temperature-adjusted training search visits")
    parser.add_argument("--temperature-turns", type=int, default=EXPLORATION_DEFAULTS["temperature_turns"],
                        help="last turn on which to use move temperature")


def exploration_options(args, parser):
    options = {key: getattr(args, key) for key in EXPLORATION_DEFAULTS}
    fraction, concentration, temperature, turns = options.values()
    if (not 0 <= fraction <= 1 or not isfinite(concentration) or concentration <= 0
            or not isfinite(temperature) or temperature < 0 or not 0 <= turns <= 100
            or bool(temperature) != bool(turns)):
        parser.error("check root noise, concentration, move temperature and its turn limit")
    if fraction or temperature:
        if args.teacher not in ("puct-neural", "puct-final-neural", "puct-final-bounded") or getattr(args, "legacy", False):
            parser.error("self-play exploration requires a rollout-free neural PUCT teacher and extended collection")
        return options
    return {}


def initialize(library, scaffold, budget, extended=False, teacher="heuristic", teacher_model=None, schema=2,
               opponent_model=None, strict_neural=False, candidate_mode="ranked"):
    global _library, _encoder, _rosters, _budget, _teacher, _opponents, _strict_neural, _candidate_mode
    if candidate_mode not in CANDIDATE_MODES or (candidate_mode != "ranked" and not strict_neural):
        raise ValueError("Neutral candidates require strict neural collection")
    _strict_neural = strict_neural
    _candidate_mode = candidate_mode
    _library = bind(library)
    _encoder = None
    if scaffold is not None:
        _encoder = load_model(_library, scaffold, (schema,) if extended else (2, *TACTICAL_SCHEMAS))
    _budget = budget
    _teacher = BUILTIN_TEACHERS.get(teacher, BUILTIN_TEACHERS["heuristic"])
    _opponents = OPPONENTS.copy()
    if extended:
        _library.cards_play_training_match_with_history.argtypes = (c.POINTER(_GameConfig), c.POINTER(_Agent),
            c.c_int, c.c_int, c.POINTER(_Report), HISTORY_OBSERVER, c.c_void_p)
        _library.cards_play_training_match_with_history.restype = c.c_int
        for name in ("cards_play_exploratory_training_match", "cards_play_tiered_training_match"):
            exploratory = getattr(_library, name, None)
            if exploratory:
                exploratory.argtypes = (*_library.cards_play_training_match_with_history.argtypes,
                                        c.POINTER(SelfPlayExploration), c.c_uint32)
                exploratory.restype = c.c_int
        cached = getattr(_library, "cards_play_cached_training_match", None)
        if cached:
            cached.argtypes = (*_library.cards_play_training_match_with_history.argtypes,
                               c.POINTER(SelfPlayExploration), c.c_uint32, c.c_int)
            cached.restype = c.c_int
        if strict_neural:
            from strict_neural import NativeNeuralFailure
            strict = _library.cards_play_strict_neural_training_match
            strict.argtypes = (*_library.cards_play_training_match_with_history.argtypes,
                               c.POINTER(SelfPlayExploration), c.c_int, c.c_int, c.POINTER(NativeNeuralFailure))
            strict.restype = c.c_int
            if candidate_mode != "ranked":
                neutral = _library.cards_play_neutral_training_match
                neutral.argtypes = (*strict.argtypes[:-1], c.c_int, strict.argtypes[-1])
                neutral.restype = c.c_int
            if candidate_mode in COMPLETED_Q_MODES:
                offset = _library.cards_completed_q_policy_offset
                offset.argtypes, offset.restype = (), c.c_size_t
                if offset() != CompletedQEvent.policy.offset:
                    raise RuntimeError("Native completed-Q event ABI differs from Python reference branch")
        _library.cards_visit_entity_features_with_history.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(Knowledge),
            c.POINTER(PUBLIC_HISTORY), c.POINTER(_Action), c.c_size_t, FEATURE_VISITOR, c.c_void_p)
        _library.cards_visit_entity_features_with_history.restype = c.c_int
        if teacher in LEARNED_TEACHERS:
            handle = load_model(_library, teacher_model)
            _teacher = (LEARNED_TEACHERS[teacher], 3, handle)
        if opponent_model:
            handle = _teacher[2] if teacher_model == opponent_model else load_model(_library, opponent_model)
            _opponents["puct-checkpoint"] = (LEARNED_TEACHERS["puct-neural"], 3, handle)
    _rosters = {}
    for color in COLORS:
        roster = []
        for name, copies in load_arena_starter(color).cards:
            encoded = name.encode("utf-8")
            kind = _library.cards_definition_id(encoded, len(encoded))
            if not kind:
                raise ValueError(f"{name} is missing from the native card catalog.")
            roster.extend([kind] * copies)
        _rosters[color] = roster


def matrix(rows):
    return np.ctypeslib.as_array(rows.values, (rows.count * rows.width,)).reshape(rows.count, rows.width)


def encode_root(position, knowledge, actions, *, history=None, extended=False, dtype=np.float32, model=None):
    encoded = {}
    errors = []

    @FEATURE_VISITOR
    def receive(_, pointer, _embeddings, _hidden):
        try:
            batch = pointer.contents
            encoded["state"] = matrix(batch.states)[0].astype(dtype)
            tactical = batch.states.width == TacticalEntityState.global_width
            for name, columns in ROW_INDEXES.items():
                rows = getattr(batch, name)
                if tactical and name == "arguments":
                    columns += ("parent",)
                encoded[name] = (
                    matrix(rows).astype(dtype) if rows.count else np.empty((0, rows.width), dtype=dtype),
                    np.column_stack([np.ctypeslib.as_array(getattr(rows, key), (rows.count,)) for key in columns]
                    ).astype(np.int32) if rows.count else np.empty((0, len(columns)), dtype=np.int32),
                )
        except Exception as error:
            errors.append(error)

    encoder = _encoder if model is None else model
    if extended:
        ok = _library.cards_visit_entity_features_with_history(
            encoder, position, knowledge, history, actions, len(actions), receive, None)
    else:
        ok = _library.cards_visit_entity_features(encoder, position, knowledge, actions, len(actions), receive, None)
    if errors:
        raise errors[0]
    return encoded if ok else None


def unpack_features(position, rows, semantics, tactical):
    entities, entity_meta = rows["entities"]
    relations, relation_meta = rows["relations"]
    actions, action_meta = rows["actions"]
    arguments, argument_meta = rows["arguments"]
    state_type = TacticalEntityState if tactical else EntityState
    state = state_type(tuple(position), entities, tuple(semantics[bundle] for _, bundle in entity_meta),
                       tuple(group for group, _ in entity_meta),
                       tuple((source, target, row) for row, (source, target) in zip(relations, relation_meta)))
    attached = [[] for _ in actions]
    local_ids = []
    parents = [[] for _ in actions]
    for row, (owner, source, target, bundle, *parent) in zip(arguments, argument_meta):
        if tactical:
            local_ids.append(len(attached[owner]))
            parents[owner].append(-1 if parent[0] < 0 else local_ids[parent[0]])
        attached[owner].append(EntityArgument(row, source, target, semantics[bundle]))
    if tactical:
        features = tuple(TacticalEntityAction(row, source, semantics[bundle], tuple(attached[j]), tuple(parents[j]))
                         for j, (row, (source, bundle)) in enumerate(zip(actions, action_meta)))
    else:
        features = tuple(EntityAction(row, source, semantics[bundle], tuple(attached[j]))
                         for j, (row, (source, bundle)) in enumerate(zip(actions, action_meta)))
    return state, features


def create_game(colors, seed, starter, open_lists=False):
    first, second = (_rosters[color] for color in colors)
    game = _GameConfig(seed, starter, 20, 7, 60, 4)
    game.deck_size[:] = (len(first), len(second))
    game.definitions[:len(first) + len(second)] = first + second
    if open_lists:
        game.menu_flags |= 4  # MenuFlag::open_decklists
    return game


def matchup_splits(holdout_deck=None, holdout_card=None):
    if not (holdout_deck or holdout_card):
        return PAIRINGS, PAIRINGS
    held = {holdout_deck} if holdout_deck else {
        color for color in COLORS if any(name.casefold() == holdout_card.casefold()
                                        for name, _ in load_arena_starter(color).cards)
    }
    training = tuple(pair for pair in PAIRINGS if not held.intersection(pair))
    validation = tuple(pair for pair in PAIRINGS if held.intersection(pair))
    if not training or not validation:
        raise ValueError("The holdout must leave both training and validation matchups")
    return training, validation


def collection_splits(holdout_deck=None, holdout_card=None, generalization_deck=None, generalization_card=None):
    if generalization_deck or generalization_card:
        retained, test = matchup_splits(generalization_deck, generalization_card)
        return retained, retained, test
    train, validation = matchup_splits(holdout_deck, holdout_card)
    return train, validation, ()


def play(colors, seed, starter, examples_per_seat, limits=COLLECTION_LIMITS):
    game = create_game(colors, seed, starter)
    agents = (_Agent * 2)(*(_Agent(0, 2, *_budget) for _ in range(2)))
    report = _Report()
    rng = random.Random(seed ^ 0xC1011EC7)
    pending = ([], [])
    eligible = [0, 0]
    errors = []

    @TRAINING_OBSERVER
    def observe(_, position, knowledge, pointer):
        try:
            event = pointer.contents
            count = event.root_statistics_count
            if not 2 <= count <= 64 or event.covered_actions < 2:
                return 1
            seat = event.actor
            eligible[seat] += 1
            reservoir = pending[seat]
            index = len(reservoir) if len(reservoir) < examples_per_seat else rng.randrange(eligible[seat])
            if index >= examples_per_seat:
                return 1
            rows = event.root_statistics[:count]
            actions = (_Action * count)(*(row.action for row in rows))
            item = encode_root(position, knowledge, actions)
            if item is not None:
                item["visits"] = np.asarray([row.visits for row in rows], dtype=np.int32)
                if index == len(reservoir):
                    reservoir.append(item)
                else:
                    reservoir[index] = item
        except Exception as error:
            errors.append(error)
            return 0
        return 1

    ok = _library.cards_play_training_match(c.byref(game), agents, *limits, c.byref(report), observe, None)
    if errors:
        raise RuntimeError(f"Native training observer failed on {colors}, seed {seed}") from errors[0]
    if not ok or report.status in (4, 5, 6):
        raise RuntimeError(f"Native match failed on {colors}, seed {seed}, status {report.status}.")
    if report.status in (2, 3):
        return None
    items = []
    for seat in range(2):
        outcome = 0 if report.status == 1 else (-1 if report.lost_players & (1 << seat) else 1)
        for item in pending[seat]:
            items.append((seed, seat, outcome, item))
    return items


def match_agents(opponent, teacher_seat):
    definitions = [_teacher, _teacher]
    if opponent != "teacher":
        definitions[1 - teacher_seat] = _opponents[opponent]
    return (_Agent * 2)(*(_Agent(backend, selection, *_budget, model)
                          for backend, selection, model in definitions))


def play_training_match(game, agents, report, observer, exploration=None, seat_mask=3, limits=COLLECTION_LIMITS,
                        tiered=False, cache_menus=False):
    args = (c.byref(game), agents, *limits, c.byref(report), observer, None)
    if _strict_neural:
        from strict_neural import NativeNeuralFailure, failure_details
        if seat_mask != 3:
            raise ValueError("Strict collection requires neural self-play in both seats")
        options = SelfPlayExploration(**(exploration or EXPLORATION_DEFAULTS))
        failure = NativeNeuralFailure()
        if _candidate_mode == "ranked":
            ok = _library.cards_play_strict_neural_training_match(*args, c.byref(options), int(tiered),
                                                                   int(cache_menus), c.byref(failure))
        else:
            ok = _library.cards_play_neutral_training_match(*args, c.byref(options), int(tiered),
                        int(cache_menus), CANDIDATE_MODES[_candidate_mode], c.byref(failure))
        if failure.kind:
            # Abort collection rather than train on a biased subset of games.
            # play_stratified has not emitted the buffered samples of this game.
            raise RuntimeError(f"Strict neural collection rejected a search: {failure_details(failure)}")
        return ok
    if exploration or tiered or cache_menus:
        options = SelfPlayExploration(**(exploration or EXPLORATION_DEFAULTS))
        if cache_menus:
            return _library.cards_play_cached_training_match(*args, c.byref(options), seat_mask, tiered)
        if tiered:
            return _library.cards_play_tiered_training_match(*args, c.byref(options), seat_mask)
        return _library.cards_play_exploratory_training_match(*args, c.byref(options), seat_mask)
    return _library.cards_play_training_match_with_history(*args)


def play_stratified(colors, seed, starter, examples_per_seat, tactical_per_seat, open_lists=False,
                    opponent="teacher", teacher_seat=0, exploration=None, limits=COLLECTION_LIMITS, attempts=None,
                    transition_worlds=0, cutoff_value=None, tiered=False, game_timings=False, cache_menus=False,
                    mask_cutoffs=False, value_only_per_seat=0):
    """Keep the best random keys per seat and stratum, then deduplicate overlapping samples."""
    game = create_game(colors, seed, starter, open_lists)
    agents = match_agents(opponent, teacher_seat)
    report = _Report()
    rng = random.Random(seed ^ 0xC1011EC7)
    value_rng = random.Random(seed ^ 0x5D1FA2E3)
    value_only = ([], [])
    value_seen = [0, 0]
    slots = (tuple([] for _ in range(7)), tuple([] for _ in range(7)))
    # Pregame roots have their own capped reservoir. They should not vanish
    # among the much more numerous postgame priority decisions.
    opening = ([], [])
    opening_rng = random.Random(seed ^ 0xD5C8A22D)
    earlier = ({}, {})
    timing_pairs = ([], [])
    paired_turns = (set(), set())
    errors = []
    serial = observed = neural_values = material_fallbacks = 0

    def retain_value(position, knowledge, history, event, flags):
        if not value_only_per_seat:
            return
        seat = event.actor
        value_seen[seat] += 1
        reservoir = value_only[seat]
        index = len(reservoir) if len(reservoir) < value_only_per_seat else value_rng.randrange(value_seen[seat])
        if index >= value_only_per_seat:
            return
        item = encode_root(position, knowledge, (_Action * 0)(), history=history, extended=True)
        if item is None:
            return
        public = np.ctypeslib.as_array(history.contents).copy() if history else np.zeros((2, HISTORY_WIDTH), dtype=np.int32)
        item.update(visits=np.empty(0, dtype=np.int32), q=np.empty(0, dtype=np.float32),
                    root_value=0., history=public, turn=event.turn, phase=event.phase,
                    decision=event.decision, decision_id=-value_seen[seat], context_flags=flags,
                    policy_weight=0., value_weight=1., search_trajectories=event.trajectories,
                    sample_buckets=1 << 8, timing_pair=0)
        reservoir[index:index + 1] = [item]

    @HISTORY_OBSERVER
    def observe(_, position, knowledge, pointer, history, flags):
        nonlocal serial, observed, neural_values, material_fallbacks
        try:
            event = pointer.contents
            if attempts is not None:
                observed += 1
                neural_values += event.neural_values
                material_fallbacks += event.heuristic_values
            if opponent != "teacher" and event.actor != teacher_seat:
                return 1
            count = event.root_statistics_count
            if not 2 <= count <= 64 or event.covered_actions < 2:
                retain_value(position, knowledge, history, event, flags)
                return 1
            serial += 1
            own_priority = not flags & 1 and event.decision == 0
            precombat = own_priority and event.phase == 4
            postcombat = own_priority and event.phase == 13
            buckets = (True, bool(flags & 2), bool(flags & 1), precombat,
                       own_priority and event.phase in (13, 14), event.decision in (1, 2, 3, 8, 11), count >= 5)
            updates = []
            for bucket, present in enumerate(buckets):
                limit = examples_per_seat if bucket == 0 else tactical_per_seat
                if not present or not limit:
                    continue
                reservoir = slots[event.actor][bucket]
                priority = rng.random()
                if len(reservoir) < limit:
                    updates.append((reservoir, len(reservoir), priority))
                else:
                    weakest = min(range(len(reservoir)), key=lambda index: reservoir[index][0])
                    if priority > reservoir[weakest][0]:
                        updates.append((reservoir, weakest, priority))
            if event.phase == 16:
                reservoir = opening[event.actor]
                priority = opening_rng.random()
                if len(reservoir) < 4:
                    updates.append((reservoir, len(reservoir), priority))
                else:
                    weakest = min(range(len(reservoir)), key=lambda index: reservoir[index][0])
                    if priority > reservoir[weakest][0]:
                        updates.append((reservoir, weakest, priority))
            keep_earlier = tactical_per_seat and precombat and event.turn not in earlier[event.actor]
            make_pair = (tactical_per_seat and postcombat and event.turn in earlier[event.actor]
                         and event.turn not in paired_turns[event.actor])
            if not (updates or keep_earlier or make_pair):
                retain_value(position, knowledge, history, event, flags)
                return 1
            rows = event.root_statistics[:count]
            actions = (_Action * count)(*(row.action for row in rows))
            item = encode_root(position, knowledge, actions, history=history, extended=True)
            if item is None:
                if event.phase == 16 or _strict_neural:
                    raise RuntimeError(f"Strict collection could not encode retained root: {event.decision}/{event.turn}")
                return 1
            visits = np.asarray([row.visits for row in rows], dtype=np.int32)
            q = np.asarray([row.mean_value if row.visits else 0 for row in rows], dtype=np.float32)
            if _candidate_mode in COMPLETED_Q_MODES:
                payload = c.cast(pointer, c.POINTER(CompletedQEvent)).contents
                if not payload.policy:
                    raise RuntimeError("Native completed-Q target missing")
                target = np.ctypeslib.as_array(payload.policy, shape=(count,)).astype(np.float32)
                if not np.isfinite(target).all() or (target < 0).any() or not np.isclose(target.sum(), 1., atol=1e-6):
                    raise RuntimeError("Invalid native completed-Q target")
                item["completed_policy"] = target
            public = np.ctypeslib.as_array(history.contents).copy() if history else np.zeros((2, HISTORY_WIDTH), dtype=np.int32)
            item.update(visits=visits, q=q, root_value=float(q @ (visits / visits.sum())), history=public,
                        turn=event.turn, phase=event.phase, decision=event.decision, decision_id=serial, context_flags=flags)
            if tiered or mask_cutoffs or value_only_per_seat:
                item.update(policy_weight=float(not (tiered and flags & TRAINING_CHEAP_SEARCH)), value_weight=1.0,
                            search_trajectories=event.trajectories)
            if transition_worlds and event.decision == 1 and count == 2 and {action.kind for action in actions} == {3, 4}:
                # The label sampler is independent of the teacher's play and sampling RNGs.
                config = Config(seed ^ ((serial * 0x9E3779B9) & 0xFFFFFFFF), transition_worlds, 0, 0, knowledge.contents)
                labels = CombatTransitions()
                if not _library.cards_priority_combat_transitions(position, c.byref(config), actions, c.byref(labels)):
                    raise RuntimeError(f"Failed to label attack/skip on turn {event.turn}")
                if labels.matched_worlds:
                    item["transition"] = np.ctypeslib.as_array(labels.mean).astype(np.float32)
                    item["transition_worlds"] = labels.matched_worlds
            for reservoir, index, priority in updates:
                entry = (priority, serial, item)
                if index == len(reservoir):
                    reservoir.append(entry)
                else:
                    reservoir[index] = entry
            if keep_earlier:
                earlier[event.actor][event.turn] = item
            if make_pair:
                reservoir = timing_pairs[event.actor]
                paired_turns[event.actor].add(event.turn)
                reservoir.append((rng.random(), earlier[event.actor].pop(event.turn), item))
                if len(reservoir) > tactical_per_seat:
                    reservoir.pop(min(range(len(reservoir)), key=lambda index: reservoir[index][0]))
        except Exception as error:
            errors.append(error)
            return 0
        return 1

    started = process_time_ns() if attempts is not None else 0
    wall_started = perf_counter_ns() if game_timings else 0
    try:
        ok = play_training_match(game, agents, report, observe, exploration,
                                 3 if opponent == "teacher" else 1 << teacher_seat, limits, tiered, cache_menus)
    except RuntimeError as error:
        raise RuntimeError(f"Native match failed on {colors}, seed {seed}, starter {starter}: {error}") from error
    if attempts is not None:
        row = (seed, report.status if ok else 6, report.turn, sum(report.searches), sum(report.trajectories),
               sum(report.advances), observed, neural_values, material_fallbacks, process_time_ns() - started)
        attempts.append((*row, perf_counter_ns() - wall_started) if game_timings else row)
    if errors:
        raise RuntimeError(f"Native history observer failed on {colors}, seed {seed}") from errors[0]
    if not ok or report.status in (4, 5, 6):
        raise RuntimeError(f"Native match failed on {colors}, seed {seed}, status {report.status}.")
    capped = report.status in (2, 3)
    if capped and cutoff_value is None and not mask_cutoffs:
        return None
    items = []
    for seat in range(2):
        outcome = (0 if mask_cutoffs else cutoff_value) if capped else (
            0 if report.status == 1 else (-1 if report.lost_players & (1 << seat) else 1))
        selected = {}
        masks = {}
        for bucket, reservoir in enumerate(slots[seat]):
            for _, decision_id, item in reservoir:
                selected[decision_id] = item
                masks[decision_id] = masks.get(decision_id, 0) | (1 << bucket)
        for _, decision_id, item in opening[seat]:
            selected[decision_id] = item
            masks[decision_id] = masks.get(decision_id, 0) | (1 << 9)
        pair_ids = {}
        for _, before, after in timing_pairs[seat]:
            for item in (before, after):
                decision_id = item["decision_id"]
                selected[decision_id] = item
                masks[decision_id] = masks.get(decision_id, 0) | (1 << len(slots[seat]))
                pair_ids[decision_id] = item["turn"]
        for decision_id, item in sorted(selected.items()):
            item["sample_buckets"] = masks[decision_id]
            item["timing_pair"] = pair_ids.get(decision_id, 0)
            if mask_cutoffs and capped:
                item["value_weight"] = 0.
                if not item["policy_weight"]:
                    continue
            items.append((seed, seat, outcome, item))
        if not (mask_cutoffs and capped):
            items.extend((seed, seat, outcome, item) for item in value_only[seat])
    return items


def save_shard(path, rows, games, skipped_limits, extended=False, matchups=None, attempts=None, transitions=False,
               cutoff_value=None, tiered=False, attempt_fields=ATTEMPT_FIELDS, masked=False):
    arrays = {
        "state": np.asarray([item["state"] for _, _, _, item in rows], dtype=np.float32),
        "seeds": np.asarray([seed for seed, _, _, _ in rows], dtype=np.uint32),
        "seats": np.asarray([seat for _, seat, _, _ in rows], dtype=np.int8),
        "outcome": np.asarray([outcome for _, _, outcome, _ in rows],
                              dtype=np.int8 if cutoff_value is None else np.float64),
        "completed_games": np.int32(games),
        "skipped_limits": np.int32(skipped_limits),
    }
    if cutoff_value is not None:
        arrays["cutoff_value"] = np.float64(cutoff_value)
    if tiered or masked:
        for field in ("policy_weight", "value_weight", "search_trajectories"):
            arrays[field] = np.asarray([item[field] for _, _, _, item in rows],
                                       dtype=np.int32 if field == "search_trajectories" else np.float32)
    if extended:
        arrays["root_value"] = np.asarray([item["root_value"] for _, _, _, item in rows], dtype=np.float32)
        arrays["history"] = np.asarray([item["history"] for _, _, _, item in rows], dtype=np.int32).reshape(-1, 2, HISTORY_WIDTH)
        for field in ("turn", "phase", "decision", "decision_id", "context_flags", "sample_buckets", "timing_pair"):
            arrays[field] = np.asarray([item[field] for _, _, _, item in rows], dtype=np.int32)
        arrays["q"] = np.concatenate([item["q"] for _, _, _, item in rows]) if rows else np.empty(0, dtype=np.float32)
    if matchups is not None:
        # Seed, opponent index, teacher seat, starting seat. Keep tags out of model features.
        arrays["game_matchups"] = np.asarray(matchups, dtype=np.uint32).reshape(-1, 4)
    if attempts is not None:
        arrays["collection_attempts"] = np.asarray(attempts, dtype=np.int64).reshape(-1, len(attempt_fields))
    if transitions:
        items = [item for _, _, _, item in rows]
        arrays["transition_worlds"] = np.asarray([item.get("transition_worlds", 0) for item in items], dtype=np.int32)
        parts = [item["transition"] if "transition" in item else np.zeros((len(item["visits"]), len(TRANSITION_FIELDS)))
                 for item in items]
        arrays["transitions"] = (np.concatenate(parts).astype(np.float32) if parts
                                 else np.empty((0, len(TRANSITION_FIELDS)), dtype=np.float32))
    if _candidate_mode in COMPLETED_Q_MODES:
        # Value-only items have no actions; never fabricate a policy for them.
        targets = [item["completed_policy"] if len(item["visits"]) else np.empty(0, dtype=np.float32)
                   for _, _, _, item in rows]
        arrays["completed_policy"] = np.concatenate(targets) if targets else np.empty(0, dtype=np.float32)
    if rows:
        arrays["visits"] = np.concatenate([item["visits"] for _, _, _, item in rows])
        for name in ROW_INDEXES:
            matrices, indices = zip(*(item[name] for _, _, _, item in rows))
            arrays[name] = np.concatenate(matrices)
            arrays[name + "_index"] = np.concatenate(indices)
            arrays[name + "_offsets"] = np.cumsum([0, *(len(part) for part in matrices)])
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def collect_shard(task):
    (path, pair, split, start, stop, examples_per_seat, tactical_per_seat, extended,
     seed, open_lists, specs, exploration, limits, diagnostics, transition_worlds, cutoff_value, tiered,
     game_timings, cache_menus, mask_cutoffs, value_only_per_seat) = task
    attempt_fields = (*ATTEMPT_FIELDS, "wall_ns") if game_timings else ATTEMPT_FIELDS
    rows = []
    attempts = [] if diagnostics else None
    skipped = 0
    schedule = opponent_schedule(specs)
    matchups = [] if specs else None
    for index in range(start, stop):
        base = seed + pair * 2_000_000 + split * 1_000_000 + index
        opponent, teacher_seat, starter = "teacher", 0, index % 2
        if schedule:
            cycle, slot = divmod(index + pair + split, len(schedule))
            opponent_index, occurrence = schedule[slot]
            opponent, weight = specs[opponent_index]
            occurrence += cycle * weight
            teacher_seat = (occurrence + pair + split) % 2
            if opponent != "teacher":
                starter = (occurrence // 2 + pair + split) % 2
        for retry in range(20):
            game_seed = base + retry * 10000
            if extended:
                items = play_stratified(PAIRINGS[pair], game_seed, starter, examples_per_seat,
                                        tactical_per_seat, open_lists, opponent, teacher_seat, exploration, limits,
                                        attempts, transition_worlds, cutoff_value, tiered, game_timings, cache_menus,
                                        mask_cutoffs, value_only_per_seat)
            else:
                items = play(PAIRINGS[pair], game_seed, starter, examples_per_seat, limits)
            if items is not None:
                rows.extend(items)
                if matchups is not None:
                    matchups.append((game_seed, opponent_index, teacher_seat, starter))
                break
            skipped += 1
        else:
            if attempts is not None:
                failed = path.with_suffix(f".failed-{os.getpid()}.json")
                failed.write_text(json.dumps([dict(zip(attempt_fields, row)) for row in attempts], indent=2) + "\n",
                                  encoding="utf-8")
            raise RuntimeError(f"Unable to finish {PAIRINGS[pair]} game {index}.")
    save_shard(path, rows, stop - start, skipped, extended, matchups, attempts, bool(transition_worlds), cutoff_value, tiered,
               attempt_fields, masked=mask_cutoffs or bool(value_only_per_seat))
    timing = ""
    if game_timings:
        slowest = max(attempts, key=lambda row: row[-1])
        timing = (f" | attempt wall mean {mean(row[-1] for row in attempts) / 1e9:.2f} s"
                  f" | max {slowest[-1] / 1e9:.2f} s (seed {slowest[0]}, turn {slowest[2]})")
    return path.name, stop - start, len(rows), skipped, timing


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def atomic_bytes(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode("utf-8"))


def export_extended(checkpoint, output, history):
    """Keep the v2 weight layout and mark the expanded native encoder in the header."""
    with TemporaryDirectory(dir=output.parent) as directory:
        plain = Path(directory) / "weights.pv"
        export_checkpoint(checkpoint, plain)
        with plain.open("rb") as source, output.open("xb") as stream:
            if source.read(8) != b"CARDPV02":
                raise ValueError("The expanded encoder requires Deep Sets v2 weights")
            stream.write(b"CARDPV05" + source.read(4) + pack("<I", int(history)))
            copyfileobj(source, stream)


def export_tactical(model, output, flags, schema=4, relation_pooling=None):
    if schema not in TACTICAL_SCHEMAS:
        raise ValueError(f"Unknown tactical export schema {schema}")
    if not 0 <= flags <= (255 if schema == 5 else 15) or (flags & 8 and not flags & 1):
        raise ValueError("Invalid tactical feature flags for the export schema")
    if flags & 128 and flags & 6 != 6:
        raise ValueError("Identity semantics require disabled deck and live features")
    layers = ("ws", "bs", "wa", "ba", "wsem", "bsem", "wentity", "bentity", "wrelation", "brelation",
              "wargument", "bargument", "wp", "wv", "bv", "wtree")
    declared_pooling = getattr(model, "relation_pooling", None)
    if relation_pooling is not None and declared_pooling is not None and relation_pooling != declared_pooling:
        raise ValueError("The export must match the fitted model's relation pooling")
    pooling_id = RELATION_POOLING.index(relation_pooling or declared_pooling or "sum")
    mean_entity_groups = getattr(model, "mean_entity_groups", False)
    stack_context = STACK_CONTEXTS.index(getattr(model, "stack_context", "none"))
    if stack_context:
        if schema != 5 or not mean_entity_groups or pooling_id != RELATION_POOLING.index("mean"):
            raise ValueError("Stack context requires Schema 5 and dual mean pooling")
        magic = b"CARDPV10"
    elif mean_entity_groups:
        magic = b"CARDPV09"
    elif pooling_id:
        magic = b"CARDPV08"
    else:
        magic = b"CARDPV07" if schema == 5 else b"CARDPV06"
    with output.open("xb") as stream:
        stream.write(pack("<8sII", magic, model.hidden, flags))
        if mean_entity_groups or pooling_id:
            stream.write(pack("<II", schema, pooling_id))
        if stack_context:
            stream.write(pack("<I", stack_context))
        for layer in layers:
            stream.write(model.weights[layer].astype("<f8", copy=False).tobytes(order="C"))


def training_checkpoint(model, schema):
    snapshot = model.to_bytes()
    pooling = getattr(model, "relation_pooling", "sum")
    mean_entity_groups = getattr(model, "mean_entity_groups", False)
    value_objective = getattr(model, "value_objective", "mse")
    stack_context = getattr(model, "stack_context", "none")
    if schema != 5 and pooling == "sum" and not mean_entity_groups and value_objective == "mse":
        return snapshot
    # Schema 5 uses the tactical model's tensor shapes and optimizer, but its
    # requirement inputs have different semantics.
    with np.load(BytesIO(snapshot), allow_pickle=False) as archive, BytesIO() as stream:
        metadata = {"native_schema": np.asarray(schema)}
        if pooling != "sum":
            metadata["relation_pooling"] = np.asarray(pooling)
        if mean_entity_groups:
            metadata["mean_entity_groups"] = np.asarray(True)
        if value_objective != "mse":
            metadata["value_objective"] = np.asarray(value_objective)
        if stack_context != "none":
            metadata["stack_context"] = np.asarray(stack_context)
        np.savez(stream, **archive, **metadata)
        return stream.getvalue()


def checkpoint_schema(path, model):
    with np.load(path, allow_pickle=False) as archive:
        schema = int(archive["native_schema"]) if "native_schema" in archive else model.feature_version
    if schema not in (model.feature_version, 5) or (schema == 5 and model.feature_version != 4):
        raise ValueError("Invalid native checkpoint schema")
    return schema


def checkpoint_pooling(path):
    with np.load(path, allow_pickle=False) as archive:
        pooling = str(archive["relation_pooling"]) if "relation_pooling" in archive else "sum"
    if pooling not in RELATION_POOLING:
        raise ValueError("Unknown checkpoint relation pooling")
    return pooling


def checkpoint_mean_entity_groups(path):
    with np.load(path, allow_pickle=False) as archive:
        return bool(archive["mean_entity_groups"]) if "mean_entity_groups" in archive else False


def checkpoint_value_objective(path):
    with np.load(path, allow_pickle=False) as archive:
        objective = str(archive["value_objective"]) if "value_objective" in archive else "mse"
    if objective not in VALUE_OBJECTIVES:
        raise ValueError("Unknown checkpoint value objective")
    return objective


def checkpoint_stack_context(path):
    with np.load(path, allow_pickle=False) as archive:
        context = str(archive["stack_context"]) if "stack_context" in archive else "none"
    if context not in STACK_CONTEXTS:
        raise ValueError("Unknown checkpoint stack context")
    return context


def load_training_model(path):
    base = PolicyValueModel.load(path)
    pooling = checkpoint_pooling(path)
    mean_entity_groups = checkpoint_mean_entity_groups(path)
    value_objective = checkpoint_value_objective(path)
    stack_context = checkpoint_stack_context(path)
    if pooling == "sum" and not mean_entity_groups and value_objective == "mse":
        return base
    if checkpoint_schema(path, base) not in TACTICAL_SCHEMAS:
        raise ValueError("Normalized pooling and BCE require Schema 4 or 5")
    model = TransitionPolicyValueModel(hidden=base.hidden, seed=0, transition_weight=0, relation_pooling=pooling,
                                      mean_entity_groups=mean_entity_groups, value_objective=value_objective,
                                      stack_context=stack_context)
    model.resume(base, path)
    return model


def pack_tactical_batch(model, data):
    """Keep the converted feature buffers alive alongside the ABI batch."""
    h = model.hidden
    rows = (
        _Rows(data["Xs"][:, :model.global_size]),
        _Rows(data["Xa"][:, :model.action_size], owner=data["aowners"], source=data["asource"], bundle=data["abundles"]),
        _Rows(data["Xsem"], owner=data["semowners"]),
        _Rows(data["Xe"][:, :-h], owner=data["egroups"], bundle=data["ebundles"]),
        _Rows(data["Xr"][:, :-2*h], owner=data["rowners"], source=data["rsource"], target=data["rtarget"]),
        _Rows(data["Xg"][:, :-3*h], owner=data["gowners"], source=data["gsource"], target=data["gtarget"],
              bundle=data["gbundles"], parent=data["argument_aux"][0]),
    )
    return _Batch(*rows, model.groups, len(data["pooled_sem"])), rows


def predict_tactical_export(dll, handle, model, reference):
    """Verify the saved model against the actual Python training feature rows."""
    data = reference
    batch, rows = pack_tactical_batch(model, data)
    predict = dll.cards_native_model_predict_features
    predict.argtypes = (c.c_void_p, c.POINTER(_Batch), DOUBLE, DOUBLE)
    predict.restype = c.c_bool
    logits, values = (np.empty_like(data[key]) for key in ("logits", "values"))
    if not predict(handle, c.byref(batch), logits.ctypes.data_as(DOUBLE), values.ctypes.data_as(DOUBLE)):
        raise RuntimeError("The native export rejected the tactical training features")
    return dict(logits=logits, values=values)


def collection_report(directory, completed, total, diagnostics, retain_cutoffs=False, attempt_fields=ATTEMPT_FIELDS):
    summary = dict(completed_games=completed, scheduled_games=total, complete=completed == total)
    if diagnostics:
        groups = defaultdict(list)
        for path in sorted(directory.glob("*.npz")):
            prefix = path.stem.rsplit("-", 1)[0]
            if prefix.startswith(("train-", "validation-")):
                with np.load(path, allow_pickle=False) as data:
                    groups[prefix].extend(data["collection_attempts"].tolist())

        def describe(rows):
            fields = dict(zip(attempt_fields, zip(*rows)))
            counts = {name: fields["status"].count(i) for i, name in enumerate(MATCH_OUTCOMES)}
            games = counts["win"] + counts["draw"]
            elapsed = sum(fields["cpu_ns"]) / 1e9
            values = sum(fields["neural_values"])
            fallbacks = sum(fields["material_fallbacks"])
            result = dict(attempts=len(rows), outcomes=counts, completed_ratio=games / len(rows),
                          completed_turns_mean=mean(turn for turn, status in zip(fields["turns"], fields["status"])
                                                    if status < 2) if games else None,
                          cpu_seconds=elapsed, trajectories=sum(fields["trajectories"]),
                          trajectories_per_cpu_second=sum(fields["trajectories"]) / elapsed if elapsed else None,
                          searches=sum(fields["searches"]), observed_roots=sum(fields["observed_roots"]),
                          neural_values=values, material_fallbacks=fallbacks,
                          observed_material_fallback_fraction=fallbacks / (values + fallbacks) if values + fallbacks else None)
            for clock in ("cpu_ns", "wall_ns"):
                if clock not in fields:
                    continue
                times = fields[clock]
                longest = max(range(len(times)), key=times.__getitem__)
                result[clock.replace("_ns", "_per_game")] = dict(
                    mean_seconds=mean(times) / 1e9, median_seconds=median(times) / 1e9,
                    p90_seconds=float(np.percentile(times, 90)) / 1e9,
                    p99_seconds=float(np.percentile(times, 99)) / 1e9, max_seconds=times[longest] / 1e9,
                    max_seed=fields["seed"][longest], max_turn=fields["turns"][longest],
                    max_status=MATCH_OUTCOMES[fields["status"][longest]])
            if retain_cutoffs:
                result["retained_cutoffs"] = counts["turn_limit"] + counts["decision_limit"]
            return result

        summary["matchups"] = {key: describe(rows) for key, rows in groups.items()}
        for split in ("train", "validation"):
            rows = [row for key, attempt_rows in groups.items() if key.startswith(f"{split}-") for row in attempt_rows]
            if rows:
                summary[split] = describe(rows)
                for clock in ("cpu_per_game", "wall_per_game"):
                    if clock in summary[split]:
                        metric = summary[split][clock]
                        print(f"{split} {clock}: mean {metric['mean_seconds']:.2f} s, "
                              f"median {metric['median_seconds']:.2f} s, p90 {metric['p90_seconds']:.2f} s, "
                              f"max {metric['max_seconds']:.2f} s at seed {metric['max_seed']} "
                              f"(turn {metric['max_turn']}, {metric['max_status']})", flush=True)
    temporary = directory / "collection.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / "collection.json")


def collect(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    budget = (args.worlds, args.iterations, args.depth, 8)
    config = dict(games=args.games_per_matchup, validation_games=args.validation_games, examples=args.examples_per_seat,
                  budget=list(budget), native=digest(args.library), schema=args.schema, games_per_shard=args.shard_size)
    if getattr(args, "strict_neural", False):
        symbol = ("cards_play_strict_neural_training_match" if getattr(args, "candidate_mode", "ranked") == "ranked"
                  else "cards_play_neutral_training_match")
        if not hasattr(bind(args.library.resolve()), symbol):
            raise ValueError("Rebuild the DLL for strict neural collection.")
        config["strict_neural"] = True
    if getattr(args, "candidate_mode", "ranked") != "ranked":
        config["candidate_mode"] = args.candidate_mode
    if getattr(args, "candidate_mode", "ranked") in COMPLETED_Q_MODES:
        config["completed_q"] = dict(version=1, scale=10., completion="prior-weighted-mixed-value",
                                     policy="compound-marginal", clean_prior=True, combat_width=64)
    retain_cutoffs = args.mask_cutoffs or args.cutoff_value is not None
    diagnostics = args.collection_diagnostics or args.game_timings or retain_cutoffs
    attempt_fields = (*ATTEMPT_FIELDS, "wall_ns") if args.game_timings else ATTEMPT_FIELDS
    if diagnostics:
        config["collection_attempt_fields"] = list(attempt_fields)
    if args.cutoff_value is not None:
        config["cutoff_value"] = args.cutoff_value
    if args.mask_cutoffs:
        config["mask_cutoffs"] = True
    if args.value_only_per_seat:
        config["value_only_per_seat"] = args.value_only_per_seat
    if args.tiered_budgets or args.validation_tiered_budgets:
        if not hasattr(bind(args.library.resolve()), "cards_play_tiered_training_match"):
            raise ValueError("Rebuild the DLL to collect with tiered budgets.")
    if args.tiered_budgets:
        config["tiered_budgets"] = TIERED_BUDGET
    if args.validation_tiered_budgets:
        config["validation_tiered_budgets"] = TIERED_BUDGET
    if args.cache_menus:
        if not hasattr(bind(args.library.resolve()), "cards_play_cached_training_match"):
            raise ValueError("Rebuild the DLL to collect with menu caching.")
        config["cache_menus"] = True
    if args.transition_worlds:
        if not hasattr(bind(args.library.resolve()), "cards_priority_combat_transitions"):
            raise ValueError("Rebuild the native library to collect combat transitions.")
        config["transitions"] = dict(version=1, worlds=args.transition_worlds, fields=list(TRANSITION_FIELDS))
    if args.seed != 62_000_000:
        config["seed"] = args.seed
    extended = not args.legacy
    training, validation, test = collection_splits(args.holdout_deck, args.holdout_card,
                                                  args.generalization_deck, args.generalization_card)
    partitions = training, validation
    if extended:
        config.update(format=3, tactical_per_seat=args.tactical_per_seat, holdout_deck=args.holdout_deck,
                      teacher=args.teacher, teacher_sha256=digest(args.teacher_model) if args.teacher_model else None,
                      train_matchups=["/".join(pair) for pair in partitions[0]],
                      validation_matchups=["/".join(pair) for pair in partitions[1]])
    if args.schema in TACTICAL_SCHEMAS:
        config.update(format=4, open_lists=args.open_lists, feature_flags=args.feature_flags)
    if args.stack_context != "none":
        config["stack_context"] = args.stack_context
    if args.holdout_card:
        config["holdout_card"] = args.holdout_card
    if test:
        config.update(generalization_deck=args.generalization_deck, generalization_card=args.generalization_card,
                      generalization_matchups=["/".join(pair) for pair in test])
    if args.opponent:
        config.update(opponents=args.opponent, opponent_sha256=digest(args.opponent_model) if args.opponent_model else None)
    limits = (args.turn_limit, args.decision_limit)
    if limits != COLLECTION_LIMITS:
        config["match_limits"] = list(limits)
    if args.exploration:
        config["self_play_exploration"] = args.exploration
        if not hasattr(bind(args.library.resolve()), "cards_play_exploratory_training_match"):
            raise ValueError("Rebuild the native library to collect with self-play exploration.")
    manifest = directory / "dataset.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("This output directory already has a different dataset configuration.")
    else:
        atomic_json(manifest, config)
    scaffold = directory / (f"encoder-v{args.schema}.pv" if args.schema in TACTICAL_SCHEMAS
                            else "encoder-history.pv" if extended else "encoder-v2.pv")
    if not scaffold.exists():
        source = directory / "encoder-seed.npz"
        temporary = scaffold.with_suffix(".tmp")
        if args.schema in TACTICAL_SCHEMAS:
            encoder = (TacticalPolicyValueModel(hidden=4, seed=13) if args.stack_context == "none" else
                       TransitionPolicyValueModel(hidden=4, seed=13, transition_weight=0, relation_pooling="mean",
                                                  mean_entity_groups=True, stack_context=args.stack_context))
            export_tactical(encoder, temporary, args.feature_flags | 1, args.schema)
        elif extended:
            source.write_bytes(DeepSetsPolicyValueModel(hidden=4, seed=13).to_bytes())
            export_extended(source, temporary, history=True)
        else:
            source.write_bytes(DeepSetsPolicyValueModel(hidden=4, seed=13).to_bytes())
            export_checkpoint(source, temporary)
        temporary.replace(scaffold)
    tasks = []
    completed = 0
    for split, games in enumerate((args.games_per_matchup, args.validation_games)):
        for start in range(0, games, config["games_per_shard"]):
            for pair, colors in enumerate(PAIRINGS):
                if colors not in partitions[split]:
                    continue
                path = directory / f"{'validation' if split else 'train'}-{'-'.join(colors)}-{start:04}.npz"
                stop = min(start + config["games_per_shard"], games)
                if path.exists():
                    completed += stop - start
                else:
                    tasks.append((path, pair, split, start, stop, args.examples_per_seat, args.tactical_per_seat,
                                  extended, args.seed, args.open_lists, args.opponent,
                                  args.exploration if split == 0 else None, limits, diagnostics,
                                  args.transition_worlds, args.cutoff_value,
                                  args.validation_tiered_budgets if split else args.tiered_budgets,
                                  args.game_timings, args.cache_menus, args.mask_cutoffs, args.value_only_per_seat))
    total = args.games_per_matchup * len(partitions[0]) + args.validation_games * len(partitions[1])
    print(f"Native collection: {completed}/{total} completed games, budget {budget}, {args.jobs} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize,
                             initargs=(args.library.resolve(), scaffold, budget, extended, args.teacher,
                                       args.teacher_model.resolve() if args.teacher_model else None, args.schema,
                                       args.opponent_model.resolve() if args.opponent_model else None,
                                       getattr(args, "strict_neural", False), getattr(args, "candidate_mode", "ranked"))) as pool:
        pending = tasks[:args.max_shards] if args.max_shards else tasks
        futures = [pool.submit(collect_shard, task) for task in pending]
        try:
            for future in as_completed(futures):
                name, games, examples, limits, timing = future.result()
                completed += games
                print(f"{completed}/{total} games | {name} | {examples} examples | {limits} limit retries{timing}", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    if args.max_shards or diagnostics:
        collection_report(directory, completed, total, diagnostics, retain_cutoffs, attempt_fields)
    if completed != total:
        print(f"Collection paused with {completed}/{total} games archived.", flush=True)


def semantic_bundles(dll, identity=False):
    bundles = []
    count = c.c_size_t()
    while dll.cards_entity_semantic_bundle(len(bundles), None, 0, c.byref(count)):
        values = np.empty((count.value, SEMANTIC_SIZE), dtype=np.float64)
        if not dll.cards_entity_semantic_bundle(len(bundles), values.ctypes.data_as(DOUBLE), count.value, c.byref(count)):
            raise RuntimeError("Could not read the entity semantic catalog.")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite entity semantics.")
        bundles.append(tuple(map(tuple, values.tolist())))
    if identity:
        count_identity = dll.cards_entity_identity_count
        count_identity.argtypes, count_identity.restype = (), c.c_size_t
        n = count_identity()
        if not 0 < n <= SEMANTIC_SIZE:
            raise ValueError("Identity bundle columns are not collision free")
        bundles.extend((tuple(row),) for row in np.eye(n, SEMANTIC_SIZE, dtype=np.float64))
    return bundles


def decoded_shard(path):
    with np.load(path, allow_pickle=False) as data:
        return open_features({name: data[name] for name in data.files})


class ShardCache:
    """Keep compact shards under a byte budget without changing sampling order."""

    def __init__(self, budget):
        self.budget = budget
        self.entries = OrderedDict()
        self.bytes = self.peak = self.hits = self.misses = self.evictions = self.uncached = 0

    def load(self, path, read):
        if path in self.entries:
            self.hits += 1
            self.entries.move_to_end(path)
            return self.entries[path][0]
        self.misses += 1
        shard = read(path)
        size = sum(array.nbytes for array in shard.data.values())
        if size > self.budget or not any(isinstance(array, EncodedRows) for array in shard.data.values()):
            self.uncached += 1
            return shard
        while self.bytes + size > self.budget:
            _, (_, removed) = self.entries.popitem(last=False)
            self.bytes -= removed
            self.evictions += 1
        self.entries[path] = shard, size
        self.bytes += size
        self.peak = max(self.bytes, self.peak)
        return shard

    def stats(self):
        return dict(budget_bytes=self.budget, retained_bytes=self.bytes, peak_retained_bytes=self.peak,
                    hits=self.hits, misses=self.misses, evictions=self.evictions, uncached=self.uncached)


def td_targets(data, trace_lambda, cheap_weight):
    """Mix later recorded same-seat roots into terminal outcomes before sampling batches."""
    values = data["outcome"].astype(np.float64, copy=True)
    decision_ids = data["decision_id"]
    eligible = (decision_ids > 0) & np.isin(values, (-1, 0, 1))
    if "value_weight" in data:
        eligible &= data["value_weight"] > 0
    tracks = defaultdict(list)
    for i in np.flatnonzero(eligible):
        tracks[int(data["seeds"][i]), int(data["seats"][i])].append(i)
    for track in tracks.values():
        later = None
        for i in sorted(track, key=decision_ids.__getitem__, reverse=True):
            if later is not None:
                confidence = cheap_weight if data["context_flags"][later] & TRAINING_CHEAP_SEARCH else 1.
                mix = (1 - trace_lambda) * confidence
                continuation = values[later]
                values[i] = continuation + mix * (float(data["root_value"][later]) - continuation)
            later = i
    return np.clip(values, -1., 1., out=values)


class Shard:
    def __init__(self, path, semantics, *, history=True, value_teacher_weight=0, policy_q_weight=0,
                 q_temperature=0.25, min_q_visits=2, schema=2, measure=unmeasured, td_lambda=1., td_cheap_weight=0.,
                 policy_target="visits"):
        if policy_target not in ("visits", "completed-q") or (policy_target == "completed-q" and policy_q_weight):
            raise ValueError("Invalid policy target combination")
        self.policy_target = policy_target
        self.semantics = semantics
        self.tactical = schema in TACTICAL_SCHEMAS
        self.value_teacher_weight = value_teacher_weight
        self.policy_q_weight = policy_q_weight
        self.q_temperature = q_temperature
        self.min_q_visits = min_q_visits
        self.data = measure("npz_decode", decoded_shard, path)
        measure("shard_validate", self.validate, path)
        self.td_values = None
        if td_lambda < 1 and len(self):
            if "history" not in self.data:
                raise ValueError(f"TD targets require saved decision order and root values: {path}")
            self.td_values = measure("td_targets", td_targets, self.data, td_lambda, td_cheap_weight)
        if not history and "history" in self.data and len(self):
            player_rows = np.isin(self.data["entities_index"][:, 0], (10, 11))
            if isinstance(self.data["entities"], EncodedRows):
                self.data["entities"] = self.data["entities"][:]
            self.data["entities"][player_rows, HISTORY_COLUMN:HISTORY_COLUMN + HISTORY_WIDTH + OPPONENT_WIDTH] = 0

    def validate(self, path):
        """Validate packed features once, including local references, before unpacking rows."""
        data = self.data

        def check(ok):
            if not ok:
                raise ValueError(f"Invalid native feature shard {path}.")

        scores = (-1, 0, 1)
        if "cutoff_value" in data:
            cutoff = data["cutoff_value"]
            check(cutoff.shape == () and -1 < cutoff < 0)
            scores = (*scores, cutoff.item())
        check(np.isin(data["outcome"], scores).all())
        masks = ("policy_weight", "value_weight", "search_trajectories")
        if any(field in data for field in masks):
            check(all(field in data and data[field].shape == (len(self),) for field in masks))
            for field in masks[:2]:
                check(np.isin(data[field], (0, 1)).all())
            moves = data["search_trajectories"]
            check(moves.dtype.kind in "iu" and np.all((0 <= moves) & (moves <= 1_000_000)))
        if not len(self):
            return
        state = data["state"]
        state_width = TacticalEntityState.global_width if self.tactical else GLOBAL_SIZE
        check(state.shape == (len(self), state_width) and np.isfinite(state).all())
        counts = {}
        widths = (dict(ROW_WIDTHS, entities=TacticalEntityState.entity_width,
                       relations=TacticalEntityState.relation_width, arguments=TACTICAL_ARGUMENT_SIZE)
                  if self.tactical else ROW_WIDTHS)
        for name, width in widths.items():
            rows, indexes, offsets = (data[key] for key in (name, name + "_index", name + "_offsets"))
            check(rows.shape == (len(rows), width) and (rows.finite() if isinstance(rows, EncodedRows) else np.isfinite(rows).all()))
            columns = len(ROW_INDEXES[name]) + (self.tactical and name == "arguments")
            check(indexes.shape == (len(rows), columns) and indexes.dtype.kind in "iu")
            check(offsets.shape == (len(self) + 1,) and offsets.dtype.kind in "iu"
                  and offsets[0] == 0 and offsets[-1] == len(rows) and (offsets[1:] >= offsets[:-1]).all())
            counts[name] = np.diff(offsets)
        has_policy_menu = counts["actions"] >= 2
        allowed_empty = counts["actions"] == 0
        if "policy_weight" in data:
            allowed_empty &= data["policy_weight"] == 0
        else:
            allowed_empty[:] = False
        check((has_policy_menu | allowed_empty).all() and (counts["entities"] > 0).all())

        def references(column, low, high):
            check(((column >= low) & (column < high)).all())

        groups, entity_bundles = data["entities_index"].T
        references(groups, 0, GROUPS)
        references(entity_bundles, 0, len(self.semantics))
        rel_source, rel_target = data["relations_index"].T
        rel_limit = np.repeat(counts["entities"], counts["relations"])
        references(rel_source, 0, rel_limit)
        references(rel_target, 0, rel_limit)
        action_source, action_bundles = data["actions_index"].T
        references(action_source, -1, np.repeat(counts["entities"], counts["actions"]))
        references(action_bundles, 0, len(self.semantics))
        owner, source, target, bundles, *parents = data["arguments_index"].T
        arg_limit = np.repeat(counts["entities"], counts["arguments"])
        references(owner, 0, np.repeat(counts["actions"], counts["arguments"]))
        references(source, -1, arg_limit)
        references(target, -1, arg_limit)
        references(bundles, 0, len(self.semantics))
        if parents:
            parent = parents[0]
            offsets = data["arguments_offsets"]
            child = np.arange(len(parent))
            start = np.repeat(offsets[:-1], counts["arguments"])
            links = parent >= 0
            previous = start[links] + parent[links]
            check((parent >= -1).all() and (previous < child[links]).all()
                  and (owner[previous] == owner[links]).all())
        visits = data["visits"]
        check(visits.shape == (len(data["actions"]),) and visits.dtype.kind in "iu" and (visits >= 0).all())
        offsets = data["actions_offsets"]
        totals = np.concatenate(([0], np.cumsum(visits, dtype=np.int64)))
        check((np.diff(totals[offsets])[has_policy_menu] > 0).all())
        if getattr(self, "policy_target", "visits") == "completed-q":
            check("completed_policy" in data)
        if "completed_policy" in data:
            target = data["completed_policy"]
            check(target.shape == visits.shape and target.dtype.kind == "f" and np.isfinite(target).all()
                  and (target >= 0).all())
            sums = np.diff(np.concatenate(([0.], np.cumsum(target, dtype=np.float64)))[offsets])
            check(np.allclose(sums[has_policy_menu], 1., atol=1e-6, rtol=0))
        if "history" in data:
            check(data["history"].shape == (len(self), 2, HISTORY_WIDTH) and (data["history"] >= 0).all())
            check(data["q"].shape == visits.shape and np.isfinite(data["q"]).all() and (np.abs(data["q"]) <= 1).all())
            check(data["root_value"].shape == (len(self),) and np.isfinite(data["root_value"]).all()
                  and (np.abs(data["root_value"]) <= 1).all())
            check(all(data[key].shape == (len(self),) for key in (
                "turn", "phase", "decision", "decision_id", "context_flags", "sample_buckets", "timing_pair")))
        elif self.value_teacher_weight or self.policy_q_weight:
            raise ValueError(f"Teacher targets are absent from legacy shard {path}")
        if "transitions" in data or "transition_worlds" in data:
            check("transitions" in data and "transition_worlds" in data)
            labels, worlds = data["transitions"], data["transition_worlds"]
            check(labels.shape == (len(data["actions"]), len(TRANSITION_FIELDS)) and np.isfinite(labels).all())
            check(worlds.shape == (len(self),) and worlds.dtype.kind in "iu" and np.all((0 <= worlds) & (worlds <= 64)))
            labeled = worlds > 0
            check("decision" in data and np.all(data["decision"][labeled] == 1) and np.all(counts["actions"][labeled] == 2))

    def __len__(self):
        return len(self.data["outcome"])

    def item(self, i):
        def part(name):
            low, high = self.data[name + "_offsets"][i:i + 2]
            return (tuple(map(tuple, self.data[name][low:high].tolist())), self.data[name + "_index"][low:high].tolist())

        state, features = unpack_features(self.data["state"][i].tolist(), {name: part(name) for name in ROW_INDEXES},
                                          self.semantics, self.tactical)
        # The reference model caches structural validation for these exact immutable
        # records. Packed validation above applies the same checks to complete arrays.
        state.__dict__["_validated_record"] = True
        for action in features:
            action.__dict__["_validated_record"] = True
        return Example(state, features, *self.target(i))

    def target(self, i):
        low, high = self.data["actions_offsets"][i:i + 2]
        visits = self.data["visits"][low:high]
        visit_policy = visits / visits.sum() if len(visits) else visits.astype(np.float64)
        policy = visit_policy
        if getattr(self, "policy_target", "visits") == "completed-q":
            policy = self.data["completed_policy"][low:high].astype(np.float64)
            if len(policy):
                policy /= policy.sum()
        if self.policy_q_weight:
            eligible = visits >= self.min_q_visits
            if eligible.sum() >= 2:
                q = self.data["q"][low:high][eligible]
                weights = np.exp((q - q.max()) / self.q_temperature)
                q_policy = np.zeros_like(visit_policy)
                q_policy[eligible] = weights / weights.sum()
                policy = (1 - self.policy_q_weight) * visit_policy + self.policy_q_weight * q_policy
        terminal = float(self.data["outcome"][i])
        value = terminal if self.td_values is None else float(self.td_values[i])
        if self.td_values is None and len(visits) and self.value_teacher_weight and terminal in (-1, 0, 1):
            value = (1 - self.value_teacher_weight) * terminal + self.value_teacher_weight * float(self.data["root_value"][i])
        worlds = self.data.get("transition_worlds")
        transition = self.data["transitions"][low:high] if worlds is not None and worlds[i] else None
        weights = (self.data["policy_weight"][i], self.data["value_weight"][i]) if "policy_weight" in self.data else (1.0, 1.0)
        return FitTarget(policy, value, visit_policy, terminal, transition, *weights)


class Example:
    def __init__(self, state, actions, policy, outcome, visit_policy, terminal, transition=None,
                 policy_weight=1.0, value_weight=1.0):
        self.state, self.actions, self.policy, self.outcome = state, actions, policy, outcome
        self.visit_policy, self.terminal = visit_policy, terminal
        self.transition = transition
        self.policy_weight, self.value_weight = policy_weight, value_weight


def policy_audit_row(target, visits, log_probabilities):
    """Score the fitted target and the original visit policy on the same row."""
    def entropy(distribution):
        positive = distribution[distribution > 0]
        return -float(positive @ np.log(positive))

    choice = int(np.argmax(log_probabilities))
    target_entropy = entropy(target)
    visit_entropy = entropy(visits)
    target_ce = -float(target @ log_probabilities)
    visit_ce = -float(visits @ log_probabilities)
    return dict(target_ce=target_ce, target_entropy=target_entropy,
                target_kl=target_ce - target_entropy,
                target_top1=float(target[choice] == target.max()),
                visit_ce=visit_ce, visit_entropy=visit_entropy,
                visit_kl=visit_ce - visit_entropy,
                visit_top1=float(visits[choice] == visits.max()),
                uniform_target_kl=float(np.log(len(target))) - target_entropy,
                uniform_target_top1=float(np.count_nonzero(target == target.max()) / len(target)),
                target_mass_at_choice=float(target[choice]))


def summarize_policy_audit(rows):
    if not rows:
        raise ValueError("Policy fitting audit requires policy labels in both splits")
    return dict(positions=len(rows), **{key: mean(row[key] for row in rows) for key in rows[0]})


def evaluate(model, batch, policy_audit=None):
    rows = []
    for row, (logits, value) in zip(batch, model.predict_batch(batch_inputs(batch))):
        ce = target_ce = hit = policy_entropy = visit_entropy = None
        if row.policy_weight:
            scores = np.asarray(logits)
            stable = scores - scores.max()
            log_probabilities = stable - np.log(np.exp(stable).sum())
            hit = bool(row.visit_policy[scores.argmax()] == row.visit_policy.max())
            positive = row.visit_policy[row.visit_policy > 0]
            visit_entropy = -float(positive @ np.log(positive))
            policy_entropy = -float(np.exp(log_probabilities) @ log_probabilities)
            ce, target_ce = -float(row.visit_policy @ log_probabilities), -float(row.policy @ log_probabilities)
            if policy_audit is not None:
                policy_audit.append(policy_audit_row(row.policy, row.visit_policy, log_probabilities))
        mse = target_mse = decisive_hit = predicted = actual = None
        if row.value_weight:
            mse, target_mse = (value - row.terminal) ** 2, (value - row.outcome) ** 2
            decisive_hit = np.sign(value) == row.terminal if abs(row.terminal) == 1 else None
            predicted, actual = (1 + float(value)) / 2, (1 + row.terminal) / 2
        rows.append((ce, mse, hit, decisive_hit, target_ce, target_mse, policy_entropy, visit_entropy, predicted, actual))
    return rows


def fair_replay_rows(paths, capacity, seed):
    """Choose one fixed set of examples across matchups and across their recorded game contexts."""
    matchups = defaultdict(lambda: defaultdict(list))
    opponent_names = {}
    for shard, path in enumerate(paths):
        if path.parent not in opponent_names:
            manifest = json.loads((path.parent / "dataset.json").read_text(encoding="utf-8"))
            opponent_names[path.parent] = [row[0] for row in manifest.get("opponents", ())]
        names = opponent_names[path.parent]
        matchup = path.stem.rsplit("-", 1)[0]
        with np.load(path, allow_pickle=False) as data:
            opponents = {int(row[0]): names[int(row[1])] for row in data["game_matchups"]} if "game_matchups" in data else {}
            turns = data["turn"] if "turn" in data else np.zeros(len(data["outcome"]), dtype=np.int32)
            for index, (turn, game_seed) in enumerate(zip(turns, data["seeds"])):
                stage = 0 if turn <= 8 else 1 if turn <= 16 else 2
                matchups[matchup][(stage, opponents.get(int(game_seed), "teacher"))].append((shard, index))

    def interleave(groups):
        pending = deque(map(iter, groups))
        while pending:
            stream = pending.popleft()
            row = next(stream, None)
            if row is not None:
                yield row
                pending.append(stream)

    rng = np.random.default_rng(seed)
    decks = []
    for contexts in matchups.values():
        for rows in contexts.values():
            rng.shuffle(rows)
        decks.append(interleave(contexts.values()))
    rng.shuffle(decks)
    selected = defaultdict(list)
    for count, (shard, index) in enumerate(interleave(decks)):
        if count == capacity:
            break
        selected[shard].append(index)
    return selected


def training_batches(paths, semantics, options, selected, batch_size, mix_shards, rng, *, load=None, measure=unmeasured,
                     pack=False, batch_order=None):
    """Keep the original batch sizes and mix rows from a bounded group of loaded shards."""
    order = rng.permutation(len(paths) if selected is None else list(selected))
    for group in range(0, len(order), mix_shards):
        sizes, rows = [], []
        shard_indices = {} if batch_order else None
        for index in order[group:group + mix_shards]:
            shard = load(paths[index]) if load else Shard(paths[index], semantics, **options)
            if shard_indices is not None:
                shard_indices[id(shard)] = index
            indexes = rng.permutation(len(shard) if selected is None else selected[index])
            rows.extend((shard, i) for i in indexes)
            sizes.extend(min(batch_size, len(indexes) - start) for start in range(0, len(indexes), batch_size))
        permutation = rng.permutation(len(rows)) if mix_shards > 1 and len(sizes) > 1 else range(len(rows))
        start = 0
        for size in sizes:
            batch = (rows[i] for i in permutation[start:start + size])
            if batch_order:
                batch = list(batch)
                batch_order.update(pack_order_batch(shard_indices, batch))
            if pack:
                yield measure("pack_shard_arrays", from_shards, list(batch), GROUPS)
            else:
                yield measure("batch_reconstruction", lambda: [shard.item(index) for shard, index in batch])
            start += size


def pack_order_batch(shard_indices, batch):
    """Use logical shard indices so a lossless conversion leaves the trace unchanged."""
    data = np.asarray([(shard_indices[id(shard)], row) for shard, row in batch], dtype="<i8")
    return pack("<Q", len(batch)) + data.tobytes()


def fitting_learning_rate(args, epoch, metrics):
    schedule = args.learning_rate_schedule
    if schedule == "exponential":
        return args.learning_rate * args.learning_rate_decay ** (epoch - 1)
    if schedule == "constant":
        return args.learning_rate
    if schedule == "cosine":
        fraction = (epoch - 1) / max(1, args.epochs - 1)
        ratio = args.learning_rate_min_ratio + (1 - args.learning_rate_min_ratio) * (1 + cos(pi * fraction)) / 2
        return args.learning_rate * ratio
    best, stale, reductions = float("inf"), 0, 0
    if getattr(args, "policy_fit_audit", False) and metrics:
        best = metrics[0]["policy_target_cross_entropy"]
    for row in metrics[1:]:
        loss = (row["policy_target_cross_entropy"] if getattr(args, "policy_fit_audit", False) else
                (row["policy_cross_entropy"] or 0.) + (row["value_mse"] or 0.))
        if loss < best - args.min_delta:
            best, stale = loss, 0
        else:
            stale += 1
            if stale == args.learning_rate_plateau_patience:
                stale = 0
                reductions += 1
    return args.learning_rate * max(args.learning_rate_min_ratio, args.learning_rate_decay ** reductions)


def fit(args):
    wall_started, cpu_started = perf_counter_ns(), process_time_ns()
    directory = args.data.resolve()
    manifest = json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    storage_path = directory / "feature-storage.json"
    fit_storage = json.loads(storage_path.read_text(encoding="utf-8"))["codec"] if storage_path.exists() else "dense"
    extended = manifest.get("format", 0) >= 3
    schema = manifest.get("schema", 2)
    if args.fit_kernels != "reference" and schema not in TACTICAL_SCHEMAS:
        raise ValueError("Optimized fitting kernels require a tactical Schema 4 or 5 dataset")
    pack_arrays = args.fit_kernels in ("arrays", "combined")
    stack_context = manifest.get("stack_context", "none")
    if stack_context != "none" and (schema != 5 or args.relation_pooling != "mean" or not args.mean_entity_groups):
        raise ValueError("Contextual training requires Schema 5 and dual mean pooling")
    if (args.relation_pooling != "sum" or args.mean_entity_groups or args.value_objective != "mse") and schema not in TACTICAL_SCHEMAS:
        raise ValueError("Normalized pooling and BCE require Schema 4 or 5 data")
    for archive in (args.archive_epochs, args.archive_weights):
        if not archive:
            continue
        if schema not in TACTICAL_SCHEMAS:
            raise ValueError("Epoch export requires Schema 4 or 5")
    enable_history = extended and args.history
    metadata = manifest.get("transitions", {})
    if args.transition_weight and (schema not in TACTICAL_SCHEMAS or metadata.get("version") != 1
                                   or metadata.get("fields") != list(TRANSITION_FIELDS)):
        raise ValueError("Transition training requires Schema 4 or 5 data collected with --transition-worlds.")
    dataset_library = args.dataset_library or args.library
    if digest(dataset_library) != manifest["native"]:
        raise ValueError("The native library differs from the build that generated this dataset.")
    training = sorted(directory.glob("train-*.npz"))
    validation = sorted(directory.glob("validation-*.npz"))

    policy_fit_audit = getattr(args, "policy_fit_audit", False)
    if policy_fit_audit and (args.value_loss_weight != 0 or args.transition_weight or args.replay_data
                             or args.replay_capacity or args.resume_fit):
        raise ValueError("Policy fitting audit requires policy-only, non-replay, non-resumed fitting")

    def count(paths):
        games = examples = 0
        for path in paths:
            with np.load(path) as data:
                games += int(data["completed_games"])
                examples += len(data["outcome"])
        return games, examples

    games, examples = count(training)
    new_games, new_examples = games, examples
    validation_games, validation_examples = count(validation)
    if ((games, validation_games) != (manifest["games"] * len(manifest.get("train_matchups", PAIRINGS)),
                                    manifest["validation_games"] * len(manifest.get("validation_matchups", PAIRINGS)))
            or not examples or not validation_examples):
        raise ValueError("The dataset is incomplete or empty.")
    journal = args.checkpoint.with_suffix(".resume.json") if args.resume_fit else None
    progress = json.loads(journal.read_text(encoding="utf-8")) if journal and journal.exists() else None
    resuming = progress is not None
    if (args.checkpoint.resolve() == args.model.resolve()
            or not progress and (args.checkpoint.exists() or args.model.exists())):
        raise ValueError("Choose new output paths for the checkpoint and native model.")
    for output in (args.checkpoint, args.model):
        output.parent.mkdir(parents=True, exist_ok=True)
    if args.fit_profile:
        fit_outputs = (args.checkpoint, args.model, args.checkpoint.with_suffix(".metrics.json"), journal)
        if ((args.fit_profile.exists() and not progress)
                or args.fit_profile.resolve() in {path.resolve() for path in fit_outputs if path}):
            raise ValueError("Choose a new and separate fitting profile path")
        args.fit_profile.parent.mkdir(parents=True, exist_ok=True)
    profile = (FitProfile(args.fit_profile, numpy=np.__version__, backend=args.fit_backend, precision=args.fit_precision,
                          transfer=args.fit_transfer,
                          batch_size=args.batch_size, mix_shards=args.mix_shards,
                          schema=schema, stack_context=stack_context, dataset=str(directory), replay_capacity=args.replay_capacity)
               if args.fit_profile else None)
    measure = profile.measure if profile else unmeasured
    shard_cache = ShardCache(args.shard_cache_mib * 2**20) if args.shard_cache_mib else None
    weighted_fields = ("tiered_budgets", "validation_tiered_budgets", "mask_cutoffs", "value_only_per_seat")
    weighted = any(field in manifest for field in weighted_fields)
    dataset_ids = {dataset_identity(manifest)}
    replay_datasets = []
    for previous in args.replay_data:
        replay = json.loads((previous / "dataset.json").read_text(encoding="utf-8"))
        identity = dataset_identity(replay)
        if identity in dataset_ids:
            continue
        weighted |= any(field in replay for field in weighted_fields)
        matching = ("native", "schema", "format", "holdout_deck", "holdout_card", "generalization_deck",
                    "generalization_card", "train_matchups", "validation_matchups", "feature_flags", "open_lists",
                    "stack_context", "mask_cutoffs", "cutoff_value", "strict_neural", "candidate_mode", "completed_q")
        if any(replay.get(field) != manifest.get(field) for field in matching):
            raise ValueError(f"Replay dataset uses different rules, features or holdout split: {previous}")
        previous_shards = sorted(previous.glob("train-*.npz"))
        previous_games, previous_examples = count(previous_shards)
        if previous_games != replay["games"] * len(replay.get("train_matchups", PAIRINGS)):
            raise ValueError(f"Incomplete replay dataset: {previous}")
        training.extend(previous_shards)
        games += previous_games
        examples += previous_examples
        dataset_ids.add(identity)
        replay_datasets.append(dict(identity=identity, games=previous_games, examples=previous_examples))
    selected = fair_replay_rows(training, args.replay_capacity, args.seed) if 0 < args.replay_capacity < examples else None
    if selected is not None:
        print(f"Replay retained {sum(map(len, selected.values()))}/{examples} positions for this fit.", flush=True)
    if args.transition_weight:
        def have_labels(paths, selection=None):
            for index in range(len(paths)) if selection is None else selection:
                with np.load(paths[index]) as data:
                    if "transition_worlds" in data:
                        worlds = data["transition_worlds"]
                        if np.any(worlds if selection is None else worlds[selection[index]]):
                            return True
            return False

        if not have_labels(training, selected) or not have_labels(validation):
            raise ValueError("Transition training requires labeled positions in both the active training data and validation.")
    dll = bind(args.library)
    identity_semantics = bool(manifest.get("feature_flags", 0) & 128)
    if identity_semantics and args.warm_start:
        raise ValueError("Identity control must start from a clean random initialization")
    semantics = semantic_bundles(dll if dataset_library.resolve() == args.library.resolve() else bind(dataset_library),
                                 identity=identity_semantics)
    model_type = TacticalPolicyValueModel if schema in TACTICAL_SCHEMAS else DeepSetsPolicyValueModel
    epoch_files = args.checkpoint.with_name(args.checkpoint.stem + "-epochs")
    completed_epoch = 0
    if journal:
        if journal.resolve() == args.model.resolve():
            raise ValueError("The fit journal and native model require separate paths.")
        # Refuse to pair recovered optimizer state with changed data or fit options.
        options = vars(args).copy()
        if not policy_fit_audit:
            options.pop("policy_fit_audit", None)
        if args.fit_backend == "numpy":
            options.pop("fit_backend")
        else:
            options["torch_version"] = version("torch")
        if args.fit_precision == "float64":
            options.pop("fit_precision")
        if args.fit_transfer == "separate":
            options.pop("fit_transfer")
        for name, default in FIT_OPTIMIZER_DEFAULTS.items():
            if options[name] == default:
                options.pop(name)
        for name, default in (("learning_rate_schedule", "exponential"), ("learning_rate_min_ratio", LR_MIN_RATIO),
                              ("learning_rate_plateau_patience", LR_PLATEAU_PATIENCE)):
            if options[name] == default:
                options.pop(name)
        if options["td_lambda"] == 1:
            options.pop("td_lambda")
            options.pop("td_cheap_weight")
        if options.get("policy_target") == "visits":
            options.pop("policy_target")
        settings = json.dumps(options, sort_keys=True, default=str)
        files = []
        for path in (*training, *validation):
            stat = path.stat()
            files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        threads = [os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")]
        identity = sha256(json.dumps([settings, files, manifest, replay_datasets, threads, np.__version__,
                                      digest(args.library), digest(args.warm_start) if args.warm_start else None],
                                      sort_keys=True).encode("utf-8")).hexdigest()
        if progress and (progress["version"] != 1 or progress["identity"] != identity):
            raise ValueError("Use the original datasets, checkpoint, and fitting settings to resume.")
        if not progress:
            progress = dict(version=1, identity=identity, metrics=[])
        completed_epoch = max(0, len(progress["metrics"]) - 1)
        if profile and progress["metrics"]:
            profile.restore(completed_epoch)
    warm_path = epoch_files / f"epoch-{completed_epoch:03}.npz" if completed_epoch else args.warm_start
    warm = PolicyValueModel.load(warm_path) if warm_path else None
    if warm and (checkpoint_schema(warm_path, warm) != schema or warm.hidden != args.hidden
                 or checkpoint_pooling(warm_path) != args.relation_pooling
                 or checkpoint_mean_entity_groups(warm_path) != args.mean_entity_groups
                 or checkpoint_value_objective(warm_path) != args.value_objective
                 or checkpoint_stack_context(warm_path) != stack_context):
        raise ValueError("Warm-start checkpoint must match training schema, hidden width, pooling and value objective")
    use_transition_model = (args.transition_weight or weighted or args.relation_pooling != "sum"
                            or args.mean_entity_groups or args.value_objective == "bce")
    if args.fit_kernels != "reference" and not use_transition_model:
        raise ValueError("Packed fitting requires the existing normalized, weighted, or transition-aware objective")
    if use_transition_model:
        model = TransitionPolicyValueModel(transition_weight=args.transition_weight, hidden=args.hidden, seed=args.seed,
                                           relation_pooling=args.relation_pooling, mean_entity_groups=args.mean_entity_groups,
                                           value_objective=args.value_objective, stack_context=stack_context)
        if warm:
            model.resume(warm, warm_path)
        model.configure_fitting(args.fit_kernels, semantics, measure if profile else None)
    else:
        model = warm if warm else model_type(hidden=args.hidden, seed=args.seed)
    if args.fit_backend != "numpy":
        from torch_fitting import TorchFitting

        backend = TorchFitting(model, args.fit_backend.removeprefix("torch-"), args.fit_precision, args.fit_transfer)
        model.loss_gradients = backend.loss_gradients
        if profile:
            profile.device_memory = backend.memory
            profile.report["settings"]["torch"] = backend.torch.__version__
            if backend.device.type == "cuda":
                profile.report["settings"]["device"] = backend.torch.cuda.get_device_name(backend.device)
    if profile:
        profile.instrument_model(model)
    rng = np.random.default_rng(args.seed)
    options = dict(schema=schema, history=enable_history, value_teacher_weight=args.value_teacher_weight, policy_q_weight=args.policy_q_weight,
                   q_temperature=args.q_temperature, min_q_visits=args.min_q_visits)
    if getattr(args, "policy_target", "visits") == "completed-q":
        if not manifest.get("completed_q"):
            raise ValueError("Dataset was not collected with completed-Q targets")
        options["policy_target"] = "completed-q"
    if args.td_lambda < 1:
        options.update(td_lambda=args.td_lambda, td_cheap_weight=args.td_cheap_weight)
    archives = [path for path in (args.archive_epochs, args.archive_weights) if path]
    if journal:
        if any(path.resolve() == epoch_files.resolve() for path in archives):
            raise ValueError("Use separate directories for fitting recovery and optional archives.")
        if not resuming:
            for path in [epoch_files, *archives]:
                if path.exists():
                    raise FileExistsError(f"Choose a new archive directory: {path}")
            atomic_json(journal, progress)
        epoch_files.mkdir(exist_ok=True)
    for archive in archives:
        archive.mkdir(parents=True, exist_ok=resuming)

    def read_shard(path):
        return measure("shard_load", Shard, path, semantics, **options, measure=measure)

    def load_shard(path):
        return shard_cache.load(path, read_shard) if shard_cache else read_shard(path)

    def archive_weights(label):
        if args.archive_weights:
            write_checkpoint(args.archive_weights / f"{label}.npz")

    def write_checkpoint(path):
        payload = measure("checkpoint_serialize", training_checkpoint, model, schema)
        measure("checkpoint_write", atomic_bytes, path, payload)

    def read_batch(shard, start, stop):
        if pack_arrays:
            return measure("pack_shard_arrays", from_shards, [(shard, i) for i in range(start, stop)], GROUPS)
        return [shard.item(i) for i in range(start, stop)]

    def validate(epoch, training_metrics=None):
        metrics = []
        validation_policy = [] if policy_fit_audit else None
        slices = defaultdict(list)
        transition_errors, transition_targets = [], []
        for path in validation:
            shard = load_shard(path)
            for start in range(0, len(shard), args.batch_size):
                stop = min(start + args.batch_size, len(shard))
                batch = read_batch(shard, start, stop) if pack_arrays else measure("batch_reconstruction", read_batch, shard, start, stop)
                scored = evaluate(model, batch, validation_policy) if policy_fit_audit else evaluate(model, batch)
                metrics.extend(scored)
                if args.transition_weight:
                    labeled = [item for item in batch if item.transition is not None]
                    if labeled:
                        truth = np.stack([item.transition for item in labeled])
                        inputs = batch_inputs(batch) if isinstance(batch, FittingBatch) else batch_inputs(labeled)
                        predictions = model.predict_transitions(inputs)
                        if isinstance(batch, FittingBatch):
                            counts = batch.features["counts"]
                            mask = np.repeat([item.transition is not None for item in batch], counts)
                            predictions = predictions[mask]
                        errors = predictions.reshape(truth.shape) - truth
                        transition_errors.append(errors)
                        transition_targets.append(truth)
                if extended:
                    for i, score in enumerate(scored, start):
                        flags = shard.data["context_flags"][i]
                        phase = shard.data["phase"][i]
                        for label, present in (
                            ("stack", flags & 2), ("opponent_turn", flags & 1),
                            ("main1_priority", phase == 4 and shard.data["decision"][i] == 0),
                            ("main2_priority", phase == 13 and shard.data["decision"][i] == 0),
                            ("timing_pair", shard.data["timing_pair"][i]),
                            ("wide_menu", shard.data["actions_offsets"][i + 1] - shard.data["actions_offsets"][i] >= 5),
                        ):
                            if present:
                                slices[label].append(score)
        (ce, mse, hit, correct, target_ce, target_mse, policy_entropy,
         visit_entropy, predicted_scores, actual_scores) = zip(*metrics)
        def average(values):
            present = [value for value in values if value is not None]
            return mean(present) if present else None

        policy_ce, root_entropy = average(ce), average(visit_entropy)
        result = dict(epoch=epoch, policy_cross_entropy=policy_ce, value_mse=average(mse), policy_top1=average(hit),
                      value_accuracy=average(map(lambda value: bool(value) if value is not None else None, correct)),
                      policy_target_cross_entropy=average(target_ce), value_target_mse=average(target_mse),
                      policy_entropy=average(policy_entropy), root_visit_entropy=root_entropy,
                      root_visit_policy_kl=policy_ce - root_entropy if policy_ce is not None else None,
                      policy_positions=sum(value is not None for value in ce),
                      value_positions=sum(value is not None for value in mse))
        if policy_fit_audit:
            if result["value_positions"]:
                raise ValueError("Policy fitting audit requires masked validation value labels")
            train_policy = []
            for path in training:
                shard = load_shard(path)
                for start in range(0, len(shard), args.batch_size):
                    stop = min(start + args.batch_size, len(shard))
                    scored = evaluate(model, read_batch(shard, start, stop), train_policy)
                    if any(row[1] is not None for row in scored):
                        raise ValueError("Policy fitting audit requires masked training value labels")
            result["policy_audit"] = dict(train=summarize_policy_audit(train_policy),
                                          validation=summarize_policy_audit(validation_policy))
            result["checkpoint_objective"] = "policy_target_cross_entropy"
        calibration = defaultdict(list)
        for prediction, actual in zip(predicted_scores, actual_scores):
            if actual is not None:
                calibration[min(9, max(0, int(prediction * 10)))].append((prediction, actual))
        result["expected_score_calibration"] = [
            dict(bin=index, positions=len(rows), predicted=mean(row[0] for row in rows), observed=mean(row[1] for row in rows))
            for index, rows in sorted(calibration.items())
        ]
        if training_metrics:
            result["training"] = training_metrics
        if transition_errors:
            raw = np.concatenate(transition_errors)
            targets = np.concatenate(transition_targets)
            contrast = raw[:, 1] - raw[:, 0]
            target_contrast = targets[:, 1] - targets[:, 0]
            result["transition"] = dict(positions=len(raw), mse=float(np.mean((raw / TRANSITION_SCALE) ** 2)),
                                        mae=dict(zip(TRANSITION_FIELDS, np.abs(raw).mean(axis=(0, 1)).tolist())),
                                        contrast_mae=dict(zip(TRANSITION_FIELDS, np.abs(contrast).mean(axis=0).tolist())),
                                        no_change_mse=float(np.mean((targets / TRANSITION_SCALE) ** 2)),
                                        no_change_contrast_mae=dict(zip(TRANSITION_FIELDS,
                                                                        np.abs(target_contrast).mean(axis=0).tolist())))
        if extended:
            result["slices"] = {key: dict(positions=len(rows), policy_top1=average(row[2] for row in rows),
                                          value_mse=average(row[1] for row in rows))
                                for key, rows in sorted(slices.items())}
        print(json.dumps(result), flush=True)
        return result

    print(f"Deep Sets schema {schema}: {games} train games ({examples} examples), "
          f"{validation_games} held-out games ({validation_examples} examples). Pooling: {args.relation_pooling}.", flush=True)
    metrics = progress["metrics"] if progress else []
    if not metrics:
        archive_weights("initial")
        if profile:
            profile.publish("setup")
        metrics.append(measure("validation", validate, 0))
        if profile:
            profile.publish("validation-000", validation_positions=validation_examples)
        if journal:
            atomic_json(journal, progress)
    elif profile:
        profile.publish(f"resume-{completed_epoch:03}")
    best_loss = progress.get("best_loss", float("inf")) if progress else float("inf")
    best_epoch = progress.get("best_epoch", 0) if progress else 0
    significant_loss = progress.get("significant_loss", float("inf")) if progress else float("inf")
    if policy_fit_audit:
        # The untrained initialization is a valid candidate in a capacity experiment.
        best_loss = significant_loss = metrics[0]["policy_target_cross_entropy"]
        best_epoch = 0
        write_checkpoint(args.checkpoint)
    stalled = progress.get("stalled", 0) if progress else 0
    updates = progress.get("updates", 0) if progress else 0
    if completed_epoch:
        rng.bit_generator.state = progress["rng"]
        print(f"Resuming fitting after completed epoch {completed_epoch} ({updates} updates).", flush=True)
    for epoch in range(completed_epoch + 1, args.epochs + 1):
        if args.patience and stalled >= args.patience:
            break
        batch_order = sha256() if profile else None
        first_update = updates
        learning_rate = fitting_learning_rate(args, epoch, metrics)
        feature_rows = dict(entities=0, relations=0, arguments=0, actions=0)
        losses = dict(policy_loss=0.0, value_loss=0.0, gradient_norm=0.0)
        fitted = 0
        max_gradient_norm = 0.0
        labeled_positions, transition_loss = 0, 0.0
        for batch in training_batches(training, semantics, options, selected, args.batch_size, args.mix_shards, rng,
                                      load=load_shard if profile or shard_cache else None, measure=measure, pack=pack_arrays,
                                      batch_order=batch_order):
            metrics_batch = measure("training_update", model.train_batch, batch, learning_rate=learning_rate,
                                    value_weight=args.value_loss_weight, clip_norm=args.clip_norm)
            if profile and isinstance(batch, FittingBatch):
                for name in ROW_NAMES:
                    feature_rows[name] += len(batch.features[name])
            elif profile:
                feature_rows["entities"] += sum(len(row.state.entities) for row in batch)
                feature_rows["relations"] += sum(len(row.state.relations) for row in batch)
                feature_rows["actions"] += sum(len(row.actions) for row in batch)
                feature_rows["arguments"] += sum(len(action.arguments) for row in batch for action in row.actions)
            updates += 1
            if updates in (1, 5):
                archive_weights(f"batch-{updates:03}")
            max_gradient_norm = max(max_gradient_norm, metrics_batch["gradient_norm"])
            fitted += len(batch)
            for key in losses:
                losses[key] += len(batch) * metrics_batch[key]
            if args.transition_weight:
                labeled = sum(item.transition is not None for item in batch)
                labeled_positions += labeled
                transition_loss += labeled * metrics_batch["transition_loss"]
        training_metrics = {key: total / fitted for key, total in losses.items()}
        training_metrics["learning_rate"] = learning_rate
        if batch_order:
            training_metrics["batch_order_sha256"] = batch_order.hexdigest()
        training_metrics["max_gradient_norm"] = max_gradient_norm
        if args.transition_weight:
            training_metrics.update(transition_loss=transition_loss / labeled_positions, transition_positions=labeled_positions)
        result = measure("validation", validate, epoch, training_metrics)
        metrics.append(result)
        archive_weights(f"epoch-{epoch:03}")
        if args.archive_epochs:
            flags = (manifest["feature_flags"] | 1) if enable_history else (manifest["feature_flags"] & ~8)
            measure("native_export", export_tactical, model, args.archive_epochs / f"epoch-{epoch:03}.pv", flags, schema,
                    args.relation_pooling)
        loss = (result["policy_target_cross_entropy"] if policy_fit_audit else
                (result["policy_cross_entropy"] or 0.) + (result["value_mse"] or 0.))
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            model.training_games_seen = games
            if not journal:
                write_checkpoint(args.checkpoint)
        if loss < significant_loss - args.min_delta:
            significant_loss, stalled = loss, 0
        else:
            stalled += 1
        if journal:
            write_checkpoint(epoch_files / f"epoch-{epoch:03}.npz")
        if profile:
            profile.publish(f"epoch-{epoch:03}", training_positions=fitted, validation_positions=validation_examples,
                            updates=updates - first_update, feature_rows=feature_rows,
                            shard_cache=shard_cache.stats() if shard_cache else None)
        if journal:
            progress.update(best_loss=best_loss, best_epoch=best_epoch, significant_loss=significant_loss,
                            stalled=stalled, updates=updates, rng=rng.bit_generator.state)
            # The journal commits the epoch after its optimizer snapshot and profile are on disk.
            atomic_json(journal, progress)
    if journal:
        payload = measure("checkpoint_read", (epoch_files / f"epoch-{best_epoch:03}.npz").read_bytes)
        measure("checkpoint_write", atomic_bytes, args.checkpoint, payload)
    trained = measure("checkpoint_load", load_training_model, args.checkpoint)
    export = args.model.with_name(args.model.name + ".tmp")
    if schema in TACTICAL_SCHEMAS:
        measure("native_export", export_tactical, trained, export, (manifest["feature_flags"] | 1) if enable_history else
                (manifest["feature_flags"] & ~8), schema, args.relation_pooling)
    elif extended:
        measure("native_export", export_extended, args.checkpoint, export, history=enable_history)
    else:
        measure("native_export", export_checkpoint, args.checkpoint, export)
    shard = next(Shard(path, semantics, **options) for path in validation if count([path])[1])
    batch = [shard.item(i) for i in range(min(len(shard), 16))]
    items = [(example.state, example.actions) for example in batch]
    reference = measure("export_reference_prediction", trained._forward, items)
    if args.fit_kernels != "reference":
        trained.configure_fitting(args.fit_kernels, semantics)
        optimized_batch = read_batch(shard, 0, len(batch)) if pack_arrays else batch
        optimized = measure("export_optimized_prediction", trained._forward, batch_inputs(optimized_batch))
        for key in ("logits", "values"):
            np.testing.assert_allclose(reference[key], optimized[key], atol=1e-10, rtol=1e-10)
        trained.configure_fitting("reference", semantics)
    handle = load_model(dll, export.resolve(), (schema,))
    try:
        if schema in TACTICAL_SCHEMAS and hasattr(dll, "cards_native_model_predict_features"):
            predictions = measure("export_native_prediction", predict_tactical_export, dll, handle, trained, reference)
        else:
            trained._native_library = str(args.library.resolve())
            predictions = measure("export_native_prediction", trained._forward, items, use_native=True)
        for key in ("logits", "values"):
            np.testing.assert_allclose(reference[key], predictions[key], atol=1e-10, rtol=1e-10)
    finally:
        dll.cards_pooled_model_destroy(handle)
    export.replace(args.model)
    if profile:
        profile.publish("export")
    atomic_json(args.checkpoint.with_suffix(".metrics.json"), dict(
        wall_seconds=(perf_counter_ns() - wall_started) / 1e9, cpu_seconds=(process_time_ns() - cpu_started) / 1e9,
        train_games=games, train_examples=examples, validation_games=validation_games,
        new_training_games=new_games, replay_training_games=games - new_games, new_training_examples=new_examples,
        available_training_examples=examples, selected_training_examples=sum(map(len, selected.values())) if selected is not None else examples,
        replay_datasets=replay_datasets, dataset_identity=dataset_identity(manifest),
        replay_capacity=args.replay_capacity, fit_examples=sum(map(len, selected.values())) if selected is not None else examples,
        validation_examples=validation_examples, encoder=f"schema-{schema}", relation_pooling=args.relation_pooling,
        mix_shards=args.mix_shards, fit_kernels=args.fit_kernels, fit_storage=fit_storage, fit_backend=args.fit_backend,
        fit_precision=args.fit_precision, fit_transfer=args.fit_transfer,
        learning_rate_schedule=args.learning_rate_schedule,
        shard_cache_mib=args.shard_cache_mib,
        mean_entity_groups=args.mean_entity_groups, value_objective=args.value_objective, stack_context=stack_context,
        stopped_early=len(metrics) - 1 < args.epochs,
        dataset_sha256=digest(directory / "dataset.json"),
        targets=(dict(options, transition_weight=args.transition_weight) if args.transition_weight else options),
        best_epoch=best_epoch, epochs=metrics))


def count_arg(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def dataset_identity(manifest):
    """Canonical identity of the collection settings, including the seed and teacher."""
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_args = commands.add_parser("collect", help="generate native self-play with teacher labels and public history")
    collect_args.add_argument("--output", type=Path, required=True)
    collect_args.add_argument("--games-per-matchup", type=int, default=500,
                              help="training games per matchup (zero collects validation only)")
    collect_args.add_argument("--validation-games", type=int, default=50,
                              help="validation games per matchup (zero collects training only)")
    collect_args.add_argument("--examples-per-seat", type=count_arg, default=3)
    collect_args.add_argument("--tactical-per-seat", type=int, default=2, help="extra candidates per tactical bucket and seat")
    holdout = collect_args.add_mutually_exclusive_group()
    holdout.add_argument("--holdout-deck", choices=COLORS, help="reserve every matchup with this ANB deck for validation")
    holdout.add_argument("--holdout-card", help="reserve every matchup containing this card for validation")
    holdout.add_argument("--generalization-deck", choices=COLORS, help="reserve this deck for a separate final test")
    holdout.add_argument("--generalization-card", help="reserve decks containing this card for a separate final test")
    collect_args.add_argument("--teacher", choices=(*BUILTIN_TEACHERS, *LEARNED_TEACHERS),
                              default="heuristic")
    collect_args.add_argument("--teacher-model", type=Path, help="native model for the PUCT teacher")
    collect_args.add_argument("--opponent", action="append", type=opponent_spec, default=[], metavar="NAME:WEIGHT")
    collect_args.add_argument("--opponent-model", type=Path, help="native model for the puct-checkpoint opponent")
    collect_args.add_argument("--opponent-features", action="store_true", help="encode a public behavior profile")
    collect_args.add_argument("--skip-untap-features", action="store_true", help="encode pending skipped untaps (Schema 5)")
    collect_args.add_argument("--compound-move-features", action="store_true",
                              help="encode effect-driven move and staged discard requests (Schema 5)")
    collect_args.add_argument("--pregame-features", action="store_true", help="searched opening decisions (Schema 5 strict)")
    collect_args.add_argument("--candidate-mode", choices=CANDIDATE_MODES, default="ranked",
                              help="candidate generation for strict neural self-play")
    collect_args.add_argument("--strict-neural", action="store_true",
                              help="abort Schema 5 bounded self-play on neural inference failure")
    collect_args.add_argument("--schema", type=int, choices=(2, *TACTICAL_SCHEMAS), default=2)
    collect_args.add_argument("--stack-context", choices=STACK_CONTEXTS, default="none")
    collect_args.add_argument("--seed", type=int, default=62_000_000, help="base seed for a dataset")
    collect_args.add_argument("--open-lists", action="store_true", help="expose both deck profiles to the tactical encoder")
    collect_args.add_argument("--deck-features", action=argparse.BooleanOptionalAction, default=True)
    collect_args.add_argument("--live-features", action=argparse.BooleanOptionalAction, default=True)
    collect_args.add_argument("--identity-semantics", action="store_true",
                              help="Schema 5 card-ID semantic control; requires --no-deck-features --no-live-features")
    collect_args.add_argument("--legacy", action="store_true", help="keep the previous dataset format and collection policy")
    collect_args.add_argument("--iterations", type=count_arg, default=32)
    collect_args.add_argument("--worlds", type=count_arg, default=4)
    collect_args.add_argument("--depth", type=count_arg, default=8)
    add_exploration_args(collect_args)
    add_collection_limit_args(collect_args)
    collect_args.add_argument("--jobs", type=count_arg, default=8)
    collect_args.add_argument("--shard-size", type=count_arg, default=COLLECTION_SHARD_SIZE)
    collect_args.add_argument("--max-shards", type=count_arg, help="collect this many new shards in this invocation")
    collect_args.add_argument("--collection-diagnostics", action="store_true", help="archive per-attempt work and termination status")
    collect_args.add_argument("--game-timings", action="store_true",
                              help="log wall-clock game timings by shard and report whole-run percentiles")
    collect_args.add_argument("--cache-menus", action="store_true", help="reuse exact-path menus in bounded neural search")
    collect_args.add_argument("--tiered-budgets", action="store_true",
                              help="randomize training search budgets by decision type and mask cheap policy targets")
    collect_args.add_argument("--validation-tiered-budgets", action="store_true",
                              help="apply the same budget schedule and policy masks to validation")
    collect_args.add_argument("--transition-worlds", type=int, default=0,
                              help="sample this many matched worlds per attack/skip training target")
    fit_args = commands.add_parser("train", help="fit one Deep Sets v2 model across all matchups")
    fit_args.add_argument("--data", type=Path, required=True)
    fit_args.add_argument("--checkpoint", type=Path, required=True)
    fit_args.add_argument("--model", type=Path, required=True)
    fit_args.add_argument("--epochs", type=count_arg, default=3)
    fit_args.add_argument("--policy-fit-audit", action="store_true",
                          help="audit both fixed policy splits and select checkpoints by fitted target CE, including epoch zero")
    fit_args.add_argument("--patience", type=int, default=0, help="stop after this many stale validation epochs (0 disables)")
    fit_args.add_argument("--min-delta", type=float, default=0.0)
    fit_args.add_argument("--replay-data", type=Path, action="append", default=[])
    fit_args.add_argument("--replay-capacity", type=int, default=0, help="maximum active training positions (0 uses all data)")
    fit_args.add_argument("--warm-start", type=Path)
    fit_args.add_argument("--resume-fit", action="store_true", help="save and resume fitting at completed epochs")
    fit_args.add_argument("--archive-epochs", type=Path, help="directory for tactical snapshots after each fitting epoch")
    fit_args.add_argument("--archive-weights", type=Path, help="archive weights at initialization, batches 1 and 5, and each epoch")
    fit_args.add_argument("--relation-pooling", choices=RELATION_POOLING, default="sum")
    fit_args.add_argument("--mean-entity-groups", action="store_true", help="ablate sum pooling within each entity group")
    fit_args.add_argument("--value-objective", choices=VALUE_OBJECTIVES, default="mse")
    fit_args.add_argument("--dataset-library", type=Path, help="original collection DLL when evaluating a new inference build")
    fit_args.add_argument("--batch-size", type=count_arg, default=64)
    fit_args.add_argument("--fit-profile", type=Path, help="write detailed fitting time and memory telemetry to a new JSON file")
    fit_args.add_argument("--shard-cache-mib", type=int, default=0,
                          help="bounded decoded payload cache for losslessly encoded shards")
    fit_args.add_argument("--fit-kernels", choices=FIT_KERNELS, default="reference",
                          help="opt into packed tactical NumPy kernels or an ablation")
    fit_args.add_argument("--fit-backend", choices=FIT_BACKENDS, default="numpy",
                          help="use PyTorch autograd on packed batches with the original optimizer")
    fit_args.add_argument("--fit-precision", choices=FIT_PRECISIONS, default="float64",
                          help="floating precision for PyTorch forward and backward; NumPy Adam remains float64")
    fit_args.add_argument("--fit-transfer", choices=FIT_TRANSFER_MODES, default="separate",
                          help="stage PyTorch features in contiguous floating and index buffers")
    fit_args.add_argument("--mix-shards", type=int, choices=range(1, 65), default=1,
                          help="shuffle batches across at most this many loaded shards")
    fit_args.add_argument("--hidden", type=count_arg, default=24)
    fit_args.add_argument("--seed", type=int, default=71)
    fit_args.add_argument("--learning-rate", type=float, default=0.001)
    fit_args.add_argument("--learning-rate-schedule", choices=LR_SCHEDULES, default="exponential")
    fit_args.add_argument("--learning-rate-min-ratio", type=float, default=LR_MIN_RATIO,
                          help="fraction of the initial rate at the end of cosine or plateau decay")
    fit_args.add_argument("--learning-rate-plateau-patience", type=count_arg, default=LR_PLATEAU_PATIENCE)
    for name, default in FIT_OPTIMIZER_DEFAULTS.items():
        fit_args.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    fit_args.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                          help="enable public history for training and native inference")
    fit_args.add_argument("--value-teacher-weight", type=float, default=0,
                          help="mix this share of root teacher value into the terminal value target")
    fit_args.add_argument("--td-lambda", type=float, default=1., help="retained same-seat root trace; 1 uses the terminal outcome")
    fit_args.add_argument("--td-cheap-weight", type=float, default=0., help="relative bootstrap weight of reduced-budget roots")
    fit_args.add_argument("--policy-q-weight", type=float, default=0, help="mix this share of the softmax of action Q into policy")
    fit_args.add_argument("--policy-target", choices=("visits", "completed-q"), default="visits",
                          help="select saved completed-Q probabilities instead of normalized visits")
    fit_args.add_argument("--q-temperature", type=float, default=0.25)
    fit_args.add_argument("--min-q-visits", type=count_arg, default=2)
    fit_args.add_argument("--transition-weight", type=float, default=0, help="weight for the auxiliary combat transition loss")
    for command in (collect_args, fit_args):
        command.add_argument("--library", type=Path, default=LIBRARY)
    args = parser.parse_args()
    if args.command == "collect":
        args.exploration = exploration_options(args, parser)
        if args.cache_menus and (args.schema not in TACTICAL_SCHEMAS or args.legacy or args.teacher != "puct-final-bounded"):
            parser.error("--cache-menus requires the schema 4 or 5 puct-final-bounded teacher")
        if args.games_per_matchup < 0:
            parser.error("--games-per-matchup must be nonnegative")
        if args.validation_games < 0:
            parser.error("--validation-games must be nonnegative")
        if args.games_per_matchup == args.validation_games == 0:
            parser.error("collect at least one training or validation game per matchup")
        if (args.tiered_budgets or args.validation_tiered_budgets) and (args.schema not in TACTICAL_SCHEMAS or args.legacy or args.teacher not in ("puct-neural", "puct-final-neural", "puct-final-bounded")
                                   or args.opponent or args.iterations != 256 or args.worlds > 8):
            parser.error("tiered budgets require Schema 4 or 5 neural self-play, a 256-trajectory ceiling and up to eight worlds")
        if max(args.turn_limit, args.decision_limit) > 2**31 - 1:
            parser.error("match limits must fit in a signed 32-bit integer")
        if args.cutoff_value is not None and (args.legacy or not -1 < args.cutoff_value < 0):
            parser.error("--cutoff-value requires non-legacy collection and a value strictly between -1 and 0")
        if (not 0 <= args.value_only_per_seat <= 64
                or (args.mask_cutoffs or args.value_only_per_seat) and (args.legacy or args.schema not in TACTICAL_SCHEMAS)):
            parser.error("Use Schema 4 or 5 and 0–64 value-only samples per seat")
        if args.skip_untap_features and (args.schema != 5 or args.legacy):
            parser.error("--skip-untap-features requires non-legacy Schema 5")
        if args.compound_move_features and (args.schema != 5 or args.legacy):
            parser.error("--compound-move-features requires non-legacy Schema 5")
        if args.strict_neural and (args.schema != 5 or args.legacy or args.teacher != "puct-final-bounded"
                or not args.teacher_model or args.opponent):
            parser.error("--strict-neural requires Schema 5 puct-final-bounded self-play without opponent mixing")
        # A non-neural teacher may export the same opening-capable feature schema
        # without performing strict neural opening search. Learned teachers still
        # need the strict path for this switch.
        if (args.candidate_mode != "ranked" or (args.pregame_features and args.teacher in LEARNED_TEACHERS)) and not args.strict_neural:
            parser.error("Neural opening and neutral candidate modes require --strict-neural")
        if args.candidate_mode == "q20-macro-completed-q" and (args.root_noise or args.move_temperature):
            parser.error("Q20 already explores with Gumbel; do not add Dirichlet or visit-temperature sampling")
        if args.identity_semantics and (args.schema != 5 or args.legacy or args.deck_features or args.live_features):
            parser.error("Identity semantics require Schema 5 with no deck or live features")
        args.feature_flags = (128 * args.identity_semantics + 2 * (not args.deck_features) + 4 * (not args.live_features)
                              + 8 * args.opponent_features + 16 * args.skip_untap_features
                              + 32 * args.compound_move_features + 64 * args.pregame_features)
        # A learned teacher and the collection encoder must agree on the new opt-in fields.
        if args.teacher_model and args.schema == 5:
            with args.teacher_model.open("rb") as stream:
                header = stream.read(16)
            if len(header) < 16 or (int.from_bytes(header[12:16], "little") & 112) != (args.feature_flags & 112):
                parser.error("Teacher model must match all three coverage feature switches")
        if args.stack_context != "none" and (args.schema != 5 or args.legacy):
            parser.error("Stack context requires Schema 5 collection")
        if not 0 <= args.seed <= 0xFFFFFFFF - 20_000_000:
            parser.error("dataset seed is out of range")
        if args.legacy and (args.generalization_deck or args.generalization_card):
            parser.error("A generalization test split requires extended collection")
        if (args.schema in TACTICAL_SCHEMAS and args.legacy) or (args.schema == 2 and (args.feature_flags or args.open_lists)):
            parser.error("feature switches and --open-lists require non-legacy schema 4 or 5")
        if not 1 <= args.worlds <= min(args.iterations, 64) or args.depth > 128 or args.iterations > 1_000_000:
            parser.error("invalid native search budget")
        if max(args.games_per_matchup, args.validation_games) > 10000 or args.jobs > 61:
            parser.error("maximums are 10000 games per matchup and 61 workers")
        if not 0 <= args.tactical_per_seat <= 64 or args.examples_per_seat > 64:
            parser.error("use at most 64 examples per seat and bucket")
        if (args.teacher in LEARNED_TEACHERS) != bool(args.teacher_model):
            parser.error("only the learned PUCT teachers require --teacher-model")
        opponents = {name for name, _ in args.opponent}
        if (len(opponents) != len(args.opponent) or sum(weight for _, weight in args.opponent) > 1000
                or ("puct-checkpoint" in opponents) != bool(args.opponent_model)):
            parser.error("use unique opponents, at most 1000 total weight, and --opponent-model for puct-checkpoint")
        if (args.collection_diagnostics or args.game_timings) and args.legacy:
            parser.error("collection diagnostics require extended games")
        if not 0 <= args.transition_worlds <= 64 or (args.transition_worlds and args.schema not in TACTICAL_SCHEMAS):
            parser.error("combat transition collection requires schema 4 or 5 and 1–64 transition worlds")
        if args.legacy and (args.holdout_deck or args.holdout_card or args.teacher != "heuristic" or args.opponent):
            parser.error("legacy collection uses the original teacher and all ANB deck pairs")
        collect(args)
    else:
        if (args.patience < 0 or not isfinite(args.min_delta) or args.min_delta < 0
                or args.replay_capacity < 0 or args.shard_cache_mib < 0):
            parser.error("patience, minimum delta and replay capacity must be nonnegative")
        if args.hidden > 1024 or not isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("use 1–1024 hidden units and a positive finite learning rate")
        if (not 0 < args.learning_rate_decay <= 1 or not isfinite(args.clip_norm) or args.clip_norm <= 0
                or not isfinite(args.value_loss_weight) or args.value_loss_weight < 0):
            parser.error("invalid epoch decay, clipping norm or value loss weight")
        if not 0 < args.learning_rate_min_ratio <= 1 or (args.learning_rate_schedule == "plateau" and args.learning_rate_decay == 1):
            parser.error("plateau requires a decay factor below 1 and the learning-rate floor must be in (0,1]")
        if not (0 <= args.value_teacher_weight <= 1 and 0 <= args.policy_q_weight <= 1
                and isfinite(args.q_temperature) and args.q_temperature > 0):
            parser.error("use target weights between 0 and 1 and a positive finite Q temperature")
        if args.policy_target == "completed-q" and args.policy_q_weight:
            parser.error("Completed-Q and the legacy Q blend are alternative policy targets")
        if (not 0 <= args.td_lambda <= 1 or not 0 <= args.td_cheap_weight <= 1
                or args.td_lambda < 1 and args.value_teacher_weight):
            parser.error("use TD settings in [0,1] and choose either the TD or current-root value target")
        if not 0 <= args.transition_weight <= 1:
            parser.error("transition weight must be between 0 and 1")
        if args.fit_backend != "numpy" and args.fit_kernels != "combined":
            parser.error("PyTorch autograd requires --fit-kernels combined")
        if args.fit_backend == "numpy" and (args.fit_precision != "float64" or args.fit_transfer != "separate"):
            parser.error("Float32 and packed transfers require a PyTorch backend")
        fit(args)


if __name__ == "__main__":
    main()
