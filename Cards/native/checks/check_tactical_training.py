"""Check exported tactical inference on live native observations."""

import argparse
from collections import Counter
import ctypes as c
from pathlib import Path
from struct import unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import train_native as native
from generate_ability_bundles import bundles
from game.ai.evaluation.semantic_encoding import node

import numpy as np


def check_ability_associations():
    def trigger(event, outcome):
        ability = node("ability", (node("resolution", (node(outcome, amount=1),)), node("trigger", event=event)))
        return {"semantic": ability.to_dict()}

    def encode(triggers):
        return bundles({"abilities": [], "triggers": triggers})

    first = [trigger("attacker_declared", "draw"), trigger("card_moved", "gain_life")]
    second = [trigger("attacker_declared", "gain_life"), trigger("card_moved", "draw")]
    assert Counter(row for ability in encode(first) for row in ability) == Counter(
        row for ability in encode(second) for row in ability)
    assert encode(first) != encode(second) and encode(first) == encode(first[::-1])


def check(library, weights, exported):
    check_ability_associations()
    model = native.load_training_model(weights)
    schema = native.checkpoint_schema(weights, model)
    native.initialize(library, exported, (2, 16, 8, 8), True, "uct-uniform-mana", schema=schema)
    dll = native._library
    with exported.open("rb") as stream:
        header = stream.read(16)
    opponent_features = header[:8] in (b"CARDPV06", b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10") and bool(unpack("<I", header[12:16])[0] & 8)
    semantics = native.semantic_bundles(dll)
    predict = dll.cards_native_predict_with_history
    predict.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(native.Knowledge), c.POINTER(native.PUBLIC_HISTORY),
                        c.POINTER(native._Action), c.c_size_t, native.DOUBLE, native.DOUBLE)
    predict.restype = c.c_int
    agents = (native._Agent * 2)(*(native._Agent(*native._teacher[:2], *native._budget, None) for _ in range(2)))
    worst = 0.0
    positions = 0
    comparisons = set()
    profiled = 0
    for pair in (("white", "red"), ("blue", "green")):
        for open_lists in (False, True):
            game = native.create_game(pair, 527, 0, open_lists)
            report = native._Report()
            failures = []

            @native.HISTORY_OBSERVER
            def observe(_, position, knowledge, pointer, history, flags):
                nonlocal worst, positions, profiled
                try:
                    event = pointer.contents
                    count = event.root_statistics_count
                    if not 2 <= count <= 64:
                        return 1
                    actions = (native._Action * count)(*(row.action for row in event.root_statistics[:count]))
                    row = native.encode_root(position, knowledge, actions, history=history, extended=True, dtype=np.float64)
                    if row is None:
                        return 1
                    assert row["state"][56] > 0 and bool(row["state"][71]) == open_lists
                    assert np.count_nonzero(row["entities"][0][:, 0] < 0) > 0, "missing intrinsic ability entities"
                    entities, indexes = row["entities"]
                    column = native.HISTORY_COLUMN + native.HISTORY_WIDTH
                    profile = entities[:, column:column + native.OPPONENT_WIDTH]
                    relative = indexes[:, 0]
                    assert not np.any(profile[relative == 10])
                    opponent = profile[relative == 11][0]
                    if opponent_features:
                        counts = history.contents[1 - event.actor]
                        assert opponent[0] == counts[0] / (sum(counts[:3]) + 4)
                        assert opponent[9] == counts[9] / (sum(counts[6:10]) + 4)
                        profiled += bool(np.any(opponent))
                    else:
                        assert not np.any(opponent)
                    features = native.unpack_features(row["state"].tolist(), {
                        name: (tuple(map(tuple, values.tolist())), indexes.tolist())
                        for name in native.ROW_INDEXES for values, indexes in (row[name],)
                    }, semantics, True)
                    python = model._forward([features])
                    logits, value = (c.c_double * count)(), c.c_double()
                    assert predict(native._encoder, position, knowledge, history, actions, count, logits, c.byref(value))
                    error = max(np.max(np.abs(python["logits"] - np.asarray(logits))),
                                abs(python["values"][0] - value.value))
                    leaf = c.c_double()
                    assert predict(native._encoder, position, knowledge, history, None, 0, None, c.byref(leaf))
                    error = max(error, abs(python["values"][0] - leaf.value))
                    assert error < 1e-10, error
                    worst = max(worst, error)
                    positions += 1
                    comparisons.add((pair, open_lists))
                    return 1
                except Exception as error:
                    failures.append(error)
                    return 0

            ok = dll.cards_play_training_match_with_history(c.byref(game), agents, 5, 400, c.byref(report), observe, None)
            if failures:
                raise failures[0]
            assert ok and report.status in range(4)
    assert len(comparisons) == 4
    assert not opponent_features or profiled > 0
    print(f"{positions} live positions across two deck pairings and both visibility modes. Max native/Python error {worst:.3g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=native.LIBRARY)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    check(args.library, args.checkpoint, args.model)
