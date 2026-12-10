"""Collect native IS-MCTS self-play and train a shared Deep Sets v2 checkpoint."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as c
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
import os
from pathlib import Path
import random
from shutil import copyfileobj
from statistics import mean
from struct import pack
import sys
from tempfile import TemporaryDirectory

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
from game.ai.training.native_inference import _Batch
from game.cards.decks import load_arena_starter
from game.simulation.native_match import _Action, _Agent, _Event, _GameConfig, _Report
from native.tools.compare.search_comparison import Knowledge

COLORS = ("white", "blue", "black", "red", "green")
PAIRINGS = tuple(combinations(COLORS, 2))
DOUBLE = c.POINTER(c.c_double)
TRAINING_OBSERVER = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.POINTER(Knowledge), c.POINTER(_Event))
HISTORY_WIDTH, HISTORY_COLUMN = 16, 68
PUBLIC_HISTORY = (c.c_int32 * HISTORY_WIDTH) * 2
HISTORY_OBSERVER = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.POINTER(Knowledge), c.POINTER(_Event),
                              c.POINTER(PUBLIC_HISTORY), c.c_uint32)
FEATURE_VISITOR = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(_Batch), DOUBLE, c.c_size_t)
ROW_INDEXES = {
    "entities": ("owner", "bundle"),
    "relations": ("source", "target"),
    "actions": ("source", "bundle"),
    "arguments": ("owner", "source", "target", "bundle"),
}
ROW_WIDTHS = dict(entities=ENTITY_SIZE, relations=RELATION_SIZE, actions=ACTION_SIZE, arguments=ARGUMENT_SIZE)
_library = _encoder = _rosters = _budget = None
_teacher = (0, 2, None)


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
    return dll


def initialize(library, scaffold, budget, extended=False, teacher="heuristic", teacher_model=None):
    global _library, _encoder, _rosters, _budget, _teacher
    _library = bind(library)
    _encoder = None
    if scaffold is not None:
        _encoder = _library.cards_pooled_model_load(str(scaffold).encode("utf-8"))
        if not _encoder or _library.cards_native_model_schema(_encoder) != 2:
            raise RuntimeError("The schema-2 native encoder scaffold could not be loaded.")
    _budget = budget
    _teacher = (0, 2, None)
    if extended:
        _library.cards_play_training_match_with_history.argtypes = (c.POINTER(_GameConfig), c.POINTER(_Agent),
            c.c_int, c.c_int, c.POINTER(_Report), HISTORY_OBSERVER, c.c_void_p)
        _library.cards_play_training_match_with_history.restype = c.c_int
        _library.cards_visit_entity_features_with_history.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(Knowledge),
            c.POINTER(PUBLIC_HISTORY), c.POINTER(_Action), c.c_size_t, FEATURE_VISITOR, c.c_void_p)
        _library.cards_visit_entity_features_with_history.restype = c.c_int
        if teacher == "uct-uniform":
            _teacher = (27, 0, None)
        elif teacher == "uct-uniform-mana":
            _teacher = (52, 0, None)
        elif teacher == "uct-greedy-32":
            _teacher = (21, 0, None)
        elif teacher == "puct-greedy-32":
            handle = _library.cards_pooled_model_load(str(teacher_model).encode("utf-8"))
            if not handle or _library.cards_native_model_schema(handle) != 2:
                raise RuntimeError("The teacher must use an ANB-compatible schema-2 model")
            _teacher = (21, 3, handle)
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


def encode_root(position, knowledge, actions, *, history=None, extended=False):
    encoded = {}
    errors = []

    @FEATURE_VISITOR
    def receive(_, pointer, _embeddings, _hidden):
        try:
            batch = pointer.contents
            encoded["state"] = matrix(batch.states)[0].astype(np.float32)
            for name, columns in ROW_INDEXES.items():
                rows = getattr(batch, name)
                encoded[name] = (
                    matrix(rows).astype(np.float32) if rows.count else np.empty((0, rows.width), dtype=np.float32),
                    np.column_stack([np.ctypeslib.as_array(getattr(rows, key), (rows.count,)) for key in columns]
                    ).astype(np.int16) if rows.count else np.empty((0, len(columns)), dtype=np.int16),
                )
        except Exception as error:
            errors.append(error)

    if extended:
        ok = _library.cards_visit_entity_features_with_history(
            _encoder, position, knowledge, history, actions, len(actions), receive, None)
    else:
        ok = _library.cards_visit_entity_features(_encoder, position, knowledge, actions, len(actions), receive, None)
    if errors:
        raise errors[0]
    return encoded if ok else None


def create_game(colors, seed, starter):
    first, second = (_rosters[color] for color in colors)
    game = _GameConfig(seed, starter, 20, 7, 60, 4)
    game.deck_size[:] = (len(first), len(second))
    game.definitions[:len(first) + len(second)] = first + second
    return game


def play(colors, seed, starter, examples_per_seat):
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

    ok = _library.cards_play_training_match(c.byref(game), agents, 100, 8000, c.byref(report), observe, None)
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


def play_stratified(colors, seed, starter, examples_per_seat, tactical_per_seat):
    """Keep the best random keys per seat and stratum, then deduplicate overlapping samples."""
    game = create_game(colors, seed, starter)
    backend, selection, model = _teacher
    agents = (_Agent * 2)(*(_Agent(backend, selection, *_budget, model) for _ in range(2)))
    report = _Report()
    rng = random.Random(seed ^ 0xC1011EC7)
    slots = (tuple([] for _ in range(7)), tuple([] for _ in range(7)))
    earlier = ({}, {})
    timing_pairs = ([], [])
    paired_turns = (set(), set())
    errors = []
    serial = 0

    @HISTORY_OBSERVER
    def observe(_, position, knowledge, pointer, history, flags):
        nonlocal serial
        try:
            event = pointer.contents
            count = event.root_statistics_count
            if not 2 <= count <= 64 or event.covered_actions < 2:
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
            keep_earlier = tactical_per_seat and precombat and event.turn not in earlier[event.actor]
            make_pair = (tactical_per_seat and postcombat and event.turn in earlier[event.actor]
                         and event.turn not in paired_turns[event.actor])
            if not (updates or keep_earlier or make_pair):
                return 1
            rows = event.root_statistics[:count]
            actions = (_Action * count)(*(row.action for row in rows))
            item = encode_root(position, knowledge, actions, history=history, extended=True)
            if item is None:
                return 1
            visits = np.asarray([row.visits for row in rows], dtype=np.int32)
            q = np.asarray([row.mean_value if row.visits else 0 for row in rows], dtype=np.float32)
            public = np.ctypeslib.as_array(history.contents).copy() if history else np.zeros((2, HISTORY_WIDTH), dtype=np.int32)
            item.update(visits=visits, q=q, root_value=float(q @ (visits / visits.sum())), history=public,
                        turn=event.turn, phase=event.phase, decision=event.decision, decision_id=serial, context_flags=flags)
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

    ok = _library.cards_play_training_match_with_history(c.byref(game), agents, 100, 8000, c.byref(report), observe, None)
    if errors:
        raise RuntimeError(f"Native history observer failed on {colors}, seed {seed}") from errors[0]
    if not ok or report.status in (4, 5, 6):
        raise RuntimeError(f"Native match failed on {colors}, seed {seed}, status {report.status}.")
    if report.status in (2, 3):
        return None
    items = []
    for seat in range(2):
        outcome = 0 if report.status == 1 else (-1 if report.lost_players & (1 << seat) else 1)
        selected = {}
        masks = {}
        for bucket, reservoir in enumerate(slots[seat]):
            for _, decision_id, item in reservoir:
                selected[decision_id] = item
                masks[decision_id] = masks.get(decision_id, 0) | (1 << bucket)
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
            items.append((seed, seat, outcome, item))
    return items


def save_shard(path, rows, games, skipped_limits, extended=False):
    arrays = {
        "state": np.asarray([item["state"] for _, _, _, item in rows], dtype=np.float32),
        "seeds": np.asarray([seed for seed, _, _, _ in rows], dtype=np.uint32),
        "seats": np.asarray([seat for _, seat, _, _ in rows], dtype=np.int8),
        "outcome": np.asarray([outcome for _, _, outcome, _ in rows], dtype=np.int8),
        "completed_games": np.int32(games),
        "skipped_limits": np.int32(skipped_limits),
    }
    if extended:
        arrays["root_value"] = np.asarray([item["root_value"] for _, _, _, item in rows], dtype=np.float32)
        arrays["history"] = np.asarray([item["history"] for _, _, _, item in rows], dtype=np.int32).reshape(-1, 2, HISTORY_WIDTH)
        for field in ("turn", "phase", "decision", "decision_id", "context_flags", "sample_buckets", "timing_pair"):
            arrays[field] = np.asarray([item[field] for _, _, _, item in rows], dtype=np.int32)
        arrays["q"] = np.concatenate([item["q"] for _, _, _, item in rows]) if rows else np.empty(0, dtype=np.float32)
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
    path, pair, split, start, stop, examples_per_seat, tactical_per_seat, extended = task
    rows = []
    skipped = 0
    for index in range(start, stop):
        base = 62_000_000 + pair * 2_000_000 + split * 1_000_000 + index
        for retry in range(20):
            if extended:
                items = play_stratified(PAIRINGS[pair], base + retry * 10000, index % 2, examples_per_seat, tactical_per_seat)
            else:
                items = play(PAIRINGS[pair], base + retry * 10000, index % 2, examples_per_seat)
            if items is not None:
                rows.extend(items)
                break
            skipped += 1
        else:
            raise RuntimeError(f"Unable to finish {PAIRINGS[pair]} game {index}.")
    save_shard(path, rows, stop - start, skipped, extended)
    return path.name, stop - start, len(rows), skipped


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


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


def collect(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    budget = (args.worlds, args.iterations, args.depth, 8)
    config = dict(games=args.games_per_matchup, validation_games=args.validation_games, examples=args.examples_per_seat,
                  budget=list(budget), native=digest(args.library), schema=2, games_per_shard=25)
    extended = not args.legacy
    partitions = (PAIRINGS, PAIRINGS)
    if args.holdout_deck:
        partitions = (tuple(pair for pair in PAIRINGS if args.holdout_deck not in pair),
                      tuple(pair for pair in PAIRINGS if args.holdout_deck in pair))
    if extended:
        config.update(format=3, tactical_per_seat=args.tactical_per_seat, holdout_deck=args.holdout_deck,
                      teacher=args.teacher, teacher_sha256=digest(args.teacher_model) if args.teacher_model else None,
                      train_matchups=["/".join(pair) for pair in partitions[0]],
                      validation_matchups=["/".join(pair) for pair in partitions[1]])
    manifest = directory / "dataset.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("This output directory already has a different dataset configuration.")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    scaffold = directory / ("encoder-history.pv" if extended else "encoder-v2.pv")
    if not scaffold.exists():
        source = directory / "encoder-seed.npz"
        source.write_bytes(DeepSetsPolicyValueModel(hidden=4, seed=13).to_bytes())
        if extended:
            export_extended(source, scaffold, history=True)
        else:
            export_checkpoint(source, scaffold)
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
                    tasks.append((path, pair, split, start, stop, args.examples_per_seat, args.tactical_per_seat, extended))
    total = args.games_per_matchup * len(partitions[0]) + args.validation_games * len(partitions[1])
    print(f"Native collection: {completed}/{total} completed games, budget {budget}, {args.jobs} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize,
                             initargs=(args.library.resolve(), scaffold, budget, extended, args.teacher,
                                       args.teacher_model.resolve() if args.teacher_model else None)) as pool:
        futures = [pool.submit(collect_shard, task) for task in tasks]
        try:
            for future in as_completed(futures):
                name, games, examples, limits = future.result()
                completed += games
                print(f"{completed}/{total} games | {name} | {examples} examples | {limits} limit retries", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def semantic_bundles(dll):
    bundles = []
    count = c.c_size_t()
    while dll.cards_entity_semantic_bundle(len(bundles), None, 0, c.byref(count)):
        values = np.empty((count.value, SEMANTIC_SIZE), dtype=np.float64)
        if not dll.cards_entity_semantic_bundle(len(bundles), values.ctypes.data_as(DOUBLE), count.value, c.byref(count)):
            raise RuntimeError("Could not read the entity semantic catalog.")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite entity semantics.")
        bundles.append(tuple(map(tuple, values.tolist())))
    return bundles


class Shard:
    def __init__(self, path, semantics, *, history=True, value_teacher_weight=0, policy_q_weight=0,
                 q_temperature=0.25, min_q_visits=2):
        self.semantics = semantics
        self.value_teacher_weight = value_teacher_weight
        self.policy_q_weight = policy_q_weight
        self.q_temperature = q_temperature
        self.min_q_visits = min_q_visits
        with np.load(path) as data:
            self.data = {name: data[name] for name in data.files}
        self.validate(path)
        if not history and "history" in self.data and len(self):
            player_rows = np.isin(self.data["entities_index"][:, 0], (10, 11))
            self.data["entities"][player_rows, HISTORY_COLUMN:HISTORY_COLUMN + HISTORY_WIDTH] = 0

    def validate(self, path):
        """Validate packed features once, including local references, before unpacking rows."""
        data = self.data

        def check(ok):
            if not ok:
                raise ValueError(f"Invalid native feature shard {path}.")

        check(np.isin(data["outcome"], (-1, 0, 1)).all())
        if not len(self):
            return
        state = data["state"]
        check(state.shape == (len(self), GLOBAL_SIZE) and np.isfinite(state).all())
        counts = {}
        for name, width in ROW_WIDTHS.items():
            rows, indexes, offsets = (data[key] for key in (name, name + "_index", name + "_offsets"))
            check(rows.shape == (len(rows), width) and np.isfinite(rows).all())
            check(indexes.shape == (len(rows), len(ROW_INDEXES[name])) and indexes.dtype.kind in "iu")
            check(offsets.shape == (len(self) + 1,) and offsets.dtype.kind in "iu"
                  and offsets[0] == 0 and offsets[-1] == len(rows) and (offsets[1:] >= offsets[:-1]).all())
            counts[name] = np.diff(offsets)
        check((counts["actions"] >= 2).all() and (counts["entities"] > 0).all())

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
        owner, source, target, bundles = data["arguments_index"].T
        arg_limit = np.repeat(counts["entities"], counts["arguments"])
        references(owner, 0, np.repeat(counts["actions"], counts["arguments"]))
        references(source, -1, arg_limit)
        references(target, -1, arg_limit)
        references(bundles, 0, len(self.semantics))
        visits = data["visits"]
        check(visits.shape == (len(data["actions"]),) and visits.dtype.kind in "iu" and (visits >= 0).all())
        check((np.add.reduceat(visits, data["actions_offsets"][:-1]) > 0).all())
        if "history" in data:
            check(data["history"].shape == (len(self), 2, HISTORY_WIDTH) and (data["history"] >= 0).all())
            check(data["q"].shape == visits.shape and np.isfinite(data["q"]).all() and (np.abs(data["q"]) <= 1).all())
            check(data["root_value"].shape == (len(self),) and np.isfinite(data["root_value"]).all()
                  and (np.abs(data["root_value"]) <= 1).all())
            check(all(data[key].shape == (len(self),) for key in (
                "turn", "phase", "decision", "decision_id", "context_flags", "sample_buckets", "timing_pair")))
        elif self.value_teacher_weight or self.policy_q_weight:
            raise ValueError(f"Teacher targets are absent from legacy shard {path}")

    def __len__(self):
        return len(self.data["outcome"])

    def item(self, i):
        def part(name):
            low, high = self.data[name + "_offsets"][i:i + 2]
            return (tuple(map(tuple, self.data[name][low:high].tolist())), self.data[name + "_index"][low:high].tolist())

        entities, entity_meta = part("entities")
        relations, relation_meta = part("relations")
        actions, action_meta = part("actions")
        arguments, argument_meta = part("arguments")
        state = EntityState(tuple(self.data["state"][i].tolist()), entities,
                            tuple(self.semantics[bundle] for _, bundle in entity_meta),
                            tuple(group for group, _ in entity_meta),
                            tuple((source, target, row) for row, (source, target) in zip(relations, relation_meta)))
        attached = [[] for _ in actions]
        for row, (owner, source, target, bundle) in zip(arguments, argument_meta):
            attached[owner].append(EntityArgument(row, source, target, self.semantics[bundle]))
        features = tuple(EntityAction(row, source, self.semantics[bundle], tuple(attached[j]))
                         for j, (row, (source, bundle)) in enumerate(zip(actions, action_meta)))
        # The reference model caches structural validation for these exact immutable
        # records. Packed validation above applies the same checks to complete arrays.
        state.__dict__["_validated_record"] = True
        for action in features:
            action.__dict__["_validated_record"] = True
        low, high = self.data["actions_offsets"][i:i + 2]
        visits = self.data["visits"][low:high]
        visit_policy = visits / visits.sum()
        policy = visit_policy
        if self.policy_q_weight:
            eligible = visits >= self.min_q_visits
            if eligible.sum() >= 2:
                q = self.data["q"][low:high][eligible]
                weights = np.exp((q - q.max()) / self.q_temperature)
                q_policy = np.zeros_like(visit_policy)
                q_policy[eligible] = weights / weights.sum()
                policy = (1 - self.policy_q_weight) * visit_policy + self.policy_q_weight * q_policy
        terminal = float(self.data["outcome"][i])
        value = terminal
        if self.value_teacher_weight:
            value = (1 - self.value_teacher_weight) * terminal + self.value_teacher_weight * float(self.data["root_value"][i])
        return Example(state, features, policy, value, visit_policy, terminal)


class Example:
    def __init__(self, state, actions, policy, outcome, visit_policy, terminal):
        self.state, self.actions, self.policy, self.outcome = state, actions, policy, outcome
        self.visit_policy, self.terminal = visit_policy, terminal


def evaluate(model, batch):
    rows = []
    for row, (logits, value) in zip(batch, model.predict_batch([(item.state, item.actions) for item in batch])):
        scores = np.asarray(logits)
        stable = scores - scores.max()
        log_probabilities = stable - np.log(np.exp(stable).sum())
        hit = row.visit_policy[scores.argmax()] == row.visit_policy.max()
        decisive_hit = np.sign(value) == row.terminal if row.terminal else None
        rows.append((-float(row.visit_policy @ log_probabilities), (value - row.terminal) ** 2, bool(hit), decisive_hit,
                     -float(row.policy @ log_probabilities), (value - row.outcome) ** 2))
    return rows


def fit(args):
    directory = args.data.resolve()
    manifest = json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    extended = manifest.get("format") == 3
    enable_history = extended and args.history
    if digest(args.library) != manifest["native"]:
        raise ValueError("The native library differs from the build that generated this dataset.")
    training = sorted(directory.glob("train-*.npz"))
    validation = sorted(directory.glob("validation-*.npz"))

    def count(paths):
        games = examples = 0
        for path in paths:
            with np.load(path) as data:
                games += int(data["completed_games"])
                examples += len(data["outcome"])
        return games, examples

    games, examples = count(training)
    validation_games, validation_examples = count(validation)
    if ((games, validation_games) != (manifest["games"] * len(manifest.get("train_matchups", PAIRINGS)),
                                    manifest["validation_games"] * len(manifest.get("validation_matchups", PAIRINGS)))
            or not examples or not validation_examples):
        raise ValueError("The dataset is incomplete or empty.")
    if args.checkpoint.resolve() == args.model.resolve() or args.checkpoint.exists() or args.model.exists():
        raise ValueError("Choose new output paths for the checkpoint and native model.")
    for output in (args.checkpoint, args.model):
        output.parent.mkdir(parents=True, exist_ok=True)
    semantics = semantic_bundles(bind(args.library))
    model = DeepSetsPolicyValueModel(hidden=args.hidden, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    options = dict(history=enable_history, value_teacher_weight=args.value_teacher_weight, policy_q_weight=args.policy_q_weight,
                   q_temperature=args.q_temperature, min_q_visits=args.min_q_visits)

    def validate(epoch):
        metrics = []
        slices = defaultdict(list)
        for path in validation:
            shard = Shard(path, semantics, **options)
            for start in range(0, len(shard), args.batch_size):
                stop = min(start + args.batch_size, len(shard))
                scored = evaluate(model, [shard.item(i) for i in range(start, stop)])
                metrics.extend(scored)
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
        ce, mse, hit, correct, target_ce, target_mse = zip(*metrics)
        decisive = [value for value in correct if value is not None]
        result = dict(epoch=epoch, policy_cross_entropy=mean(ce), value_mse=mean(mse), policy_top1=mean(hit),
                      value_accuracy=mean(map(bool, decisive)) if decisive else None,
                      policy_target_cross_entropy=mean(target_ce), value_target_mse=mean(target_mse))
        if extended:
            result["slices"] = {key: dict(positions=len(rows), policy_top1=mean(row[2] for row in rows),
                                          value_mse=mean(row[1] for row in rows))
                                for key, rows in sorted(slices.items())}
        print(json.dumps(result), flush=True)
        return result

    print(f"Deep Sets v2: {games} train games ({examples} examples), "
          f"{validation_games} held-out games ({validation_examples} examples).", flush=True)
    metrics = [validate(0)]
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        for index in rng.permutation(len(training)):
            shard = Shard(training[index], semantics, **options)
            order = rng.permutation(len(shard))
            for start in range(0, len(shard), args.batch_size):
                batch = [shard.item(i) for i in order[start:start + args.batch_size]]
                model.train_batch(batch, learning_rate=args.learning_rate)
        result = validate(epoch)
        metrics.append(result)
        loss = result["policy_cross_entropy"] + result["value_mse"]
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            model.training_games_seen = games
            temporary = args.checkpoint.with_suffix(".tmp")
            temporary.write_bytes(model.to_bytes())
            temporary.replace(args.checkpoint)
    if extended:
        export_extended(args.checkpoint, args.model, history=enable_history)
    else:
        export_checkpoint(args.checkpoint, args.model)
    dll = bind(args.library)
    handle = dll.cards_pooled_model_load(str(args.model.resolve()).encode("utf-8"))
    if not handle:
        raise RuntimeError("The exported checkpoint failed to load into the native engine.")
    dll.cards_pooled_model_destroy(handle)
    args.checkpoint.with_suffix(".metrics.json").write_text(json.dumps(dict(
        train_games=games, train_examples=examples, validation_games=validation_games,
        validation_examples=validation_examples, encoder="extended-v2" if extended else "v2",
        dataset_sha256=digest(directory / "dataset.json"), targets=options,
        best_epoch=best_epoch, epochs=metrics), indent=2) + "\n", encoding="utf-8")


def count_arg(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_args = commands.add_parser("collect", help="generate native self-play with teacher labels and public history")
    collect_args.add_argument("--output", type=Path, required=True)
    collect_args.add_argument("--games-per-matchup", type=count_arg, default=500)
    collect_args.add_argument("--validation-games", type=count_arg, default=50, help="additional games per matchup")
    collect_args.add_argument("--examples-per-seat", type=count_arg, default=3)
    collect_args.add_argument("--tactical-per-seat", type=int, default=2, help="extra candidates per tactical bucket and seat")
    collect_args.add_argument("--holdout-deck", choices=COLORS, help="reserve every matchup with this ANB deck for validation")
    collect_args.add_argument("--teacher", choices=("heuristic", "uct-uniform", "uct-uniform-mana", "uct-greedy-32", "puct-greedy-32"),
                              default="heuristic")
    collect_args.add_argument("--teacher-model", type=Path, help="native model for the PUCT teacher")
    collect_args.add_argument("--legacy", action="store_true", help="keep the previous dataset format and collection policy")
    collect_args.add_argument("--iterations", type=count_arg, default=32)
    collect_args.add_argument("--worlds", type=count_arg, default=4)
    collect_args.add_argument("--depth", type=count_arg, default=8)
    collect_args.add_argument("--jobs", type=count_arg, default=8)
    fit_args = commands.add_parser("train", help="fit one Deep Sets v2 model across all matchups")
    fit_args.add_argument("--data", type=Path, required=True)
    fit_args.add_argument("--checkpoint", type=Path, required=True)
    fit_args.add_argument("--model", type=Path, required=True)
    fit_args.add_argument("--epochs", type=count_arg, default=3)
    fit_args.add_argument("--batch-size", type=count_arg, default=64)
    fit_args.add_argument("--hidden", type=count_arg, default=24)
    fit_args.add_argument("--seed", type=int, default=71)
    fit_args.add_argument("--learning-rate", type=float, default=0.001)
    fit_args.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                          help="enable public history for training and native inference")
    fit_args.add_argument("--value-teacher-weight", type=float, default=0,
                          help="mix this share of root teacher value into the terminal value target")
    fit_args.add_argument("--policy-q-weight", type=float, default=0, help="mix this share of the softmax of action Q into policy")
    fit_args.add_argument("--q-temperature", type=float, default=0.25)
    fit_args.add_argument("--min-q-visits", type=count_arg, default=2)
    for command in (collect_args, fit_args):
        command.add_argument("--library", type=Path, default=LIBRARY)
    args = parser.parse_args()
    if args.command == "collect":
        if not 1 <= args.worlds <= min(args.iterations, 64) or args.depth > 128 or args.iterations > 1_000_000:
            parser.error("invalid native search budget")
        if max(args.games_per_matchup, args.validation_games) > 10000 or args.jobs > 61:
            parser.error("maximums are 10000 games per matchup and 61 workers")
        if not 0 <= args.tactical_per_seat <= 64 or args.examples_per_seat > 64:
            parser.error("use at most 64 examples per seat and bucket")
        if (args.teacher == "puct-greedy-32") != bool(args.teacher_model):
            parser.error("only the PUCT teacher requires --teacher-model")
        if args.legacy and (args.holdout_deck or args.teacher != "heuristic"):
            parser.error("legacy collection uses the original teacher and all ANB deck pairs")
        collect(args)
    else:
        if args.hidden > 1024 or not isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("use 1–1024 hidden units and a positive finite learning rate")
        if not (0 <= args.value_teacher_weight <= 1 and 0 <= args.policy_q_weight <= 1
                and isfinite(args.q_temperature) and args.q_temperature > 0):
            parser.error("use target weights between 0 and 1 and a positive finite Q temperature")
        fit(args)


if __name__ == "__main__":
    main()
