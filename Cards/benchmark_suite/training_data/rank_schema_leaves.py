"""Compare successor value rankings with a stronger root search on recorded positions."""

import argparse
import ctypes as c
import json
from pathlib import Path

from compare_bounded_positions import BOUNDED, OFFER_MANA, PositionImage, Result, RootRow, bind_replay, native
from profile_schema_latents import correlation, ranks


def compare(dll, position, before, history, knowledge, config, models):
    rows, count, result = (RootRow * 4096)(), c.c_size_t(), Result()
    if not dll.cards_priority_search_report(position, c.byref(config), BOUNDED, c.byref(result), rows, len(rows), c.byref(count)):
        raise RuntimeError(f"Reference search failed on turn {before.turn}")
    actor = dll.cards_priority_actor(position)
    public = dll.cards_priority_public_history(history, position)
    # Freeze the observed prefix for both heads. Counterfactual commits update
    # visible card evidence without appending to the actual game's history.
    prefix = native.PUBLIC_HISTORY.from_buffer_copy(public.contents) if public else None
    mark, key = dll.cards_priority_mark(position), dll.cards_priority_hash(position)
    estimates = {schema: [] for schema in models}
    reference = []
    eligible = 0
    after = PositionImage()
    for row in rows[:count.value]:
        if row.visits < 4:
            continue
        eligible += 1
        evidence = native.Knowledge.from_buffer_copy(knowledge)
        action = native._Action.from_buffer_copy(row.action)
        if not dll.cards_priority_apply_with_history(position, action, None, c.byref(evidence), c.byref(before), c.byref(after)):
            continue
        predicted = {}
        try:
            if after.lost_players:
                lost = after.lost_players
                score = 0. if lost == 3 else -1. if lost == 1 << actor else 1.
                predicted = dict.fromkeys(models, score)
            else:
                for schema, model in models.items():
                    value = c.c_double()
                    if dll.cards_predict_neural_menu(model, position, actor, c.byref(evidence),
                                                     c.byref(prefix) if prefix is not None else None,
                                                     None, 0, 30, None, c.byref(value)):
                        predicted[schema] = value.value
        finally:
            if not dll.cards_priority_undo(position, mark) or dll.cards_priority_hash(position) != key:
                raise RuntimeError("Counterfactual did not restore the live root")
        if len(predicted) == len(models):
            reference.append(row.mean_value)
            for schema, value in predicted.items():
                estimates[schema].append(value)
    target = native.np.asarray(reference)
    left, right = native.np.triu_indices(len(target), 1)
    direction = target[left] - target[right]
    distinct = direction != 0
    scores = {}
    for schema, predictions in estimates.items():
        values = native.np.asarray(predictions)
        diff = (values[left] - values[right])[distinct]
        agreement = native.np.sign(diff) == native.np.sign(direction[distinct])
        scores[schema] = dict(rank=correlation(ranks(values), ranks(target)),
                              pairwise_accuracy=float((agreement.sum() + .5 * (diff == 0).sum()) / len(diff)) if len(diff) else None)
    return dict(reference_trajectories=result.search.trajectories, eligible=eligible, compared=len(reference),
                scored_pairs=int(distinct.sum()), scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turn", type=int, nargs="+", required=True)
    parser.add_argument("--iterations", type=native.count_arg, default=512)
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    with args.actions.open(encoding="utf-8") as stream:
        archive = json.loads(next(stream))
        events = [json.loads(line) for line in stream]
    native.initialize(library, None, tuple(archive["budget"]))
    dll = bind_replay(library)
    dll.cards_priority_mark.argtypes, dll.cards_priority_mark.restype = (c.c_void_p,), c.c_size_t
    dll.cards_priority_undo.argtypes, dll.cards_priority_undo.restype = (c.c_void_p, c.c_size_t), c.c_int
    dll.cards_predict_neural_menu.argtypes = (c.c_void_p, c.c_void_p, c.c_int, c.POINTER(native.Knowledge),
        c.POINTER(native.PUBLIC_HISTORY), c.POINTER(native._Action), c.c_size_t, c.c_int, native.DOUBLE, native.DOUBLE)
    dll.cards_predict_neural_menu.restype = c.c_int
    teacher = native.load_model(dll, args.teacher.resolve(strict=True))
    models = {schema: native.load_model(dll, (args.models / f"schema-{schema}/agent.pv").resolve(strict=True), (schema,))
              for schema in native.TACTICAL_SCHEMAS}
    game = native.create_game(archive.get("matchup", ("white", "red")), archive["seed"], archive["starter"], archive["open_lists"])
    game.menu_flags |= OFFER_MANA
    position, history = dll.cards_start_game(c.byref(game)), dll.cards_priority_history_create()
    try:
        if not position or not history:
            raise RuntimeError("Could not initialise replay")
        dll.cards_priority_history_enable_features(history)
        knowledge, before, after = native.Knowledge(), PositionImage(), PositionImage()
        dll.cards_priority_image(position, c.byref(before))
        wanted = set(args.turn)
        worlds, _, depth, settlement = archive["budget"]
        rows = []
        for event in events:
            if (before.turn, before.phase, dll.cards_priority_actor(position)) != (event["turn"], event["phase"], event["actor"]):
                raise RuntimeError("The live replay diverged")
            turn = before.turn
            if turn in wanted and event["trajectories"] and event["decision"] == 0:
                config = native.Config(archive["seed"] + turn, worlds, args.iterations, depth, knowledge, 3,
                                       settlement, teacher, history, 3)
                rows.append(dict(turn=turn, **compare(dll, position, before, history, knowledge, config, models)))
                wanted.remove(turn)
                if not wanted:
                    break
            if not dll.cards_priority_apply_with_history(position, native._Action(*event["action"]), history,
                                                         c.byref(knowledge), c.byref(before), c.byref(after)):
                raise RuntimeError("The current engine rejected a recorded move")
            dll.cards_priority_clear_undo(position)
            before, after = after, before
        if wanted:
            raise ValueError(f"No searched priority decisions for turns {sorted(wanted)}")
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(rows, output, indent=2)
            output.write("\n")
    finally:
        if history:
            dll.cards_priority_history_destroy(history)
        if position:
            dll.cards_priority_destroy(position)
        for model in (*models.values(), teacher):
            dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    main()
