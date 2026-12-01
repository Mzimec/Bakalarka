"""Compare encoder v1 and neural IS-MCTS against the existing Python contract."""

from argparse import ArgumentParser
import ctypes as c
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    print("NumPy is needed for pooled encoder parity tests.")
    raise SystemExit(77)

from native import generated_catalog_dir
from native.checks.differential import Action, KIND, PASS, load_library, python_position
from native.tools.catalog.generate_encoder_catalog import catalog
from game.ai.decisions.search_decision import DecisionProjector
from game.ai.information.knowledge import PlayerKnowledge
from game.ai.information.search_recall import PlayerRecall
from game.ai.training.export_native_checkpoint import export_checkpoint
from game.ai.training.training_features import ACTION_SIZE, STATE_SIZE, encode_training
from game.ai.training.training_model import PolicyValueModel
from game.cards.decks import load_arena_starter
from game.enums import ZoneType
from game.simulation.match_runner import TournamentPlayer, run_tournament
from native.tools.compare.search_comparison import Config, Knowledge, Result, RootRow


def configure(dll):
    pointer = c.c_void_p
    scalar = c.POINTER(c.c_double)
    knowledge = c.POINTER(Knowledge)
    actions = c.POINTER(Action)
    signatures = {
        "cards_encode_pooled_v1": (c.c_int, pointer, knowledge, c.c_int, actions, c.c_size_t, scalar, scalar),
        "cards_pooled_model_load": (pointer, c.c_char_p),
        "cards_pooled_model_destroy": (None, pointer),
        "cards_pooled_predict_v1": (c.c_int, pointer, pointer, knowledge, actions, c.c_size_t, scalar, scalar),
        "cards_priority_search_report": (c.c_int, pointer, c.POINTER(Config), c.c_int,
                                         c.POINTER(Result), c.POINTER(RootRow), c.c_size_t, c.POINTER(c.c_size_t)),
    }
    for name, (result, *arguments) in signatures.items():
        method = getattr(dll, name)
        method.restype, method.argtypes = result, arguments


def fixture(case, prefix, *, adapt=None):
    captured = []
    def capture(request, options):
        if adapt is not None:
            request, options = adapt(request, options)
        state = request.state
        controller = request.player.controller
        controller.knowledge = PlayerKnowledge()
        projected = DecisionProjector(request, tuple(options.values()), PlayerRecall()).build()
        rows = dict((id(option), key) for key, option in options.items())
        actions = [Action(*rows[id(projected.bind(action))]) for action in projected.information.actions]
        captured.append((state, controller.card_ids, projected.information, actions))
    image, _ = python_position(case, prefix, observe=capture)
    state, ids, information, actions = captured[0]
    if not image.phase:
        image.phase, image.turn = state.turn.phase.value, state.turn.number
        for player in state.players:
            top = -1
            for card in player.deck.values():
                slot = ids[id(card)]
                image.cards[slot].next_in_library = top
                top = slot
            image.library_top[player.idx] = top
        for card in state.get_cards(from_zones=(ZoneType.BATTLEFIELD,)):
            if id(card) in ids and card.is_summoning_sick(state):
                image.cards[ids[id(card)]].controlled_since = image.turn
    return image, information, (Action * len(actions))(*actions)


def check_vectors(dll, position, information, actions, model, handle):
    expected_state, expected_actions = encode_training(information)
    state, rows = (c.c_double * STATE_SIZE)(), (c.c_double * (len(actions)*ACTION_SIZE))()
    assert dll.cards_encode_pooled_v1(position, None, -1, actions, len(actions), state, rows)
    feature_rows = np.asarray(rows).reshape((-1, ACTION_SIZE))
    def compare(label, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        mismatch = np.argwhere(~np.isclose(actual, expected, atol=1e-12, rtol=0))
        assert not len(mismatch), (label, [(tuple(index), actual[tuple(index)], expected[tuple(index)])
                                          for index in mismatch[:25]])
    compare("state", state, expected_state)
    compare([action.key() for action in actions], feature_rows, expected_actions)
    logits, value = (c.c_double * len(actions))(), c.c_double()
    assert dll.cards_pooled_predict_v1(handle, position, None, actions, len(actions), logits, c.byref(value))
    expected_logits, expected_value = model.predict_batch([(expected_state, expected_actions)])[0]
    compare("logits", logits, expected_logits)
    compare("value", value.value, expected_value)
    return np.asarray(state).copy(), feature_rows.copy(), np.asarray(logits).copy()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    dll = load_library(args.library)
    configure(dll)
    assert (generated_catalog_dir() / "encoder_catalog.inc").read_text(encoding="utf-8").splitlines() == list(catalog())
    with TemporaryDirectory(dir=args.library.resolve().parent) as directory:
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = Path(directory) / "seeded.npz"
            checkpoint.write_bytes(PolicyValueModel(hidden=16).to_bytes())
        exported = Path(directory) / "weights.pv"
        export_checkpoint(checkpoint, exported)
        truncated = Path(directory) / "invalid.pv"
        truncated.write_bytes(exported.read_bytes()[:-1])
        assert not dll.cards_pooled_model_load(str(truncated).encode("utf-8"))
        handle = dll.cards_pooled_model_load(str(exported).encode("utf-8"))
        assert handle
        model = PolicyValueModel.load(checkpoint)
        cases = [
            ("lethal_shock", ()), ("answered_shock", ()), ("full_roster", ()),
            ("answered_shock", ((1, 1, 257), PASS)),
            ("cast_guardian", ()), ("cast_angel", ()), ("land_play", ()),
            ("aura_damage", ()), ("activated_delver", ()),
            ("eternal_thirst", ()), ("eternal_thirst_batch", ()), ("mardu_discard", ()), ("rabid_bite", ()),
            ("nightmare_swamps", ()), ("nightmare_zero", ()), ("winged_discount", ()),
            ("caryatid_bundle", ()), ("caryatid_multicolor", ()), ("tunneler_target", ()),
            ("tactical_block", (PASS,)*6 + ((4, 4, 257), PASS, PASS, (5, 5, 4))),
        ]
        try:
            for name, moves in cases:
                image, information, actions = fixture(name, moves)
                position = dll.create(c.byref(image))
                assert position, (name, moves)
                try:
                    before = dll.hash(position)
                    expected = check_vectors(dll, position, information, actions, model, handle)
                    assert dll.hash(position) == before and not dll.mark(position)
                    if name == "answered_shock" and not moves:
                        hidden = next(row for row in image.cards[:image.card_count] if row.owner == 1 and row.zone == 2)
                        hidden.kind = KIND["Opt"]
                        assert image.library_top[1] >= 0
                        image.cards[image.library_top[1]].kind = KIND["Forest"]
                        other = dll.create(c.byref(image))
                        try:
                            assert other
                            for a, b in zip(check_vectors(dll, other, information, actions, model, handle), expected):
                                np.testing.assert_array_equal(a, b)
                        finally:
                            dll.destroy(other)
                        result, count = Result(), c.c_size_t()
                        stats = (RootRow * len(actions))()
                        config = Config(11, 1, 1, 1, Knowledge(), 3, 0, handle)
                        assert dll.cards_priority_search_report(position, c.byref(config), 0, c.byref(result),
                                                               stats, len(stats), c.byref(count))
                        assert result.search.trajectories == 1
                        assert result.neural_priors == 1 and not result.heuristic_priors
                        assert result.neural_values == 1 and not result.heuristic_values
                        assert result.search.choice.key() == actions[int(np.argmax(expected[2]))].key()
                        assert dll.hash(position) == before and not dll.mark(position)
                    if name == "aura_damage":
                        creature = next(row for row in image.cards[:image.card_count] if row.kind == KIND["Sworn Guardian"])
                        creature.temporary_power += 1
                        modified = dll.create(c.byref(image))
                        assert modified
                        try:
                            result, count = Result(), c.c_size_t()
                            config = Config(11, 1, 1, 1, Knowledge(), 3, 0, handle)
                            assert dll.cards_priority_search_report(modified, c.byref(config), 0, c.byref(result),
                                                                   None, 0, c.byref(count))
                            assert not result.neural_priors and result.heuristic_priors == 1
                        finally:
                            dll.destroy(modified)
                except AssertionError as error:
                    raise AssertionError((name, moves, *error.args)) from error
                finally:
                    dll.destroy(position)
        finally:
            dll.cards_pooled_model_destroy(handle)
        players = (
            TournamentPlayer("Neural", load_arena_starter("red"), {
                "type": "native-ismcts", "selection": "neural_puct", "pooled_model": str(exported),
                "worlds": 2, "iterations": 16,
            }),
            TournamentPlayer("Heuristic", load_arena_starter("white"), {
                "type": "native-ismcts", "selection": "heuristic_puct", "worlds": 2, "iterations": 16,
            }),
        )
        results = run_tournament(None, players, seed=13, max_turns=4, native_library=args.library,
                                 collect_decision_stats=False)
        assert len(results) == 2 and all(result.status in {"turn_limit", "win", "draw"} for result in results), results
    print(f"Pooled v1 encoder: {len(cases)} Python/native positions, logits, values, hidden-information and IS-MCTS checks.")


if __name__ == "__main__":
    main()
