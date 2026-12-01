"""Compare native Deep Sets graphs and checkpoint predictions to Python."""

from collections import Counter
import ctypes as c
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from native.checks.encoder_test import configure, fixture, np
from native.checks.differential import Action, KIND, PASS, load_library
from native.tools.compare.search_comparison import Config, Knowledge, Result
from game.ai.training.deep_sets_model import DeepSetsPolicyValueModel
from game.ai.training.deck_model import DeckPolicyValueModel
from game.ai.training.export_native_checkpoint import export_checkpoint
from game.ai.training.native_inference import _Batch
from game.ai.training.tactical_model import TacticalPolicyValueModel
from game.cards.catalog import game_catalog
from game.cards.decks import load_arena_starter
from game.game_actions.generation.decision_abstraction.combat_frames import CombatDecisionFrame, CombatNextOption, CombatNextRequest
from game.game_actions.generation.decision_abstraction.requests import DeclareAttackersRequest, DeclareBlockersRequest
from game.enums import ZoneType
from game.simulation.match_runner import TournamentPlayer, run_tournament


FeatureVisitor = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(_Batch), c.POINTER(c.c_double), c.c_size_t)


def features(dll, model, position, actions):
    def receive(_, pointer, semantic_pointer, hidden):
        batch = pointer.contents
        embedded = np.ctypeslib.as_array(semantic_pointer, (batch.bundles * hidden,)).reshape((-1, hidden))
        for key in ("states", "entities", "relations", "actions", "arguments"):
            rows = getattr(batch, key)
            output[key] = [
                (rows.owner[i], rows.source[i], rows.target[i], rounded(rows.values[i*rows.width:(i+1)*rows.width]),
                 rounded(embedded[rows.bundle[i]]), rows.parent[i])
                for i in range(rows.count)
            ]
    output = {}
    assert dll.cards_visit_entity_features(model, position, None, actions, len(actions), FeatureVisitor(receive), None)
    return output


def rounded(values):
    return tuple(np.asarray(values).round(decimals=10))


def argument_forest(rows):
    children = [[] for _ in rows]
    roots = []
    for index, (parent, _) in enumerate(rows):
        if parent >= 0:
            assert parent < index
            children[parent].append(index)
        else:
            roots.append(index)
    def key(index):
        return rows[index][1], frozenset(Counter(key(child) for child in children[index]).items())
    return Counter(map(key, roots))


def compare_graph(actual, state, actions, model):
    empty = (0.,) * model.hidden
    def semantics(rows):
        w = model.weights
        return rounded(np.tanh(np.asarray(rows) @ w["wsem"] + w["bsem"]).sum(axis=0)) if rows else empty

    assert actual["states"][0][3] == rounded(state.globals)
    entities = [(group, row, bundle) for group, _, _, row, bundle, _ in actual["entities"]]
    expected = [(g, rounded(row), semantics(rows)) for g, row, rows in zip(state.groups, state.entities, state.semantics)]
    assert Counter(entities) == Counter(expected), ("entities", len(entities), len(expected))
    assert Counter((entities[s], entities[t], row) for _, s, t, row, _, _ in actual["relations"]) == Counter(
        (expected[s], expected[t], rounded(row)) for s, t, row in state.relations), "relations"
    assert len(actual["actions"]) == len(actions)
    def endpoint(rows, index):
        return rows[index] if index >= 0 else None

    offset = 0
    for index, (got, want) in enumerate(zip(actual["actions"], actions)):
        _, source, _, row, bundle, _ = got
        assert (row, bundle, endpoint(entities, source)) == (
            rounded(want.features), semantics(want.semantics), endpoint(expected, want.source)), ("action", index)
        matches = [(parent - offset if parent >= 0 else -1,
                    (row, bundle, endpoint(entities, s), endpoint(entities, t)))
                   for actor, s, t, row, bundle, parent in actual["arguments"] if actor == index]
        parents = getattr(want, "argument_parents", (-1,) * len(want.arguments))
        references = [(parent, (rounded(row.features), semantics(row.semantics),
                       endpoint(expected, row.source), endpoint(expected, row.target)))
                      for parent, row in zip(parents, want.arguments)]
        assert argument_forest(matches) == argument_forest(references), ("arguments", index, len(matches), len(references))
        offset += len(matches)


def adapt_combat(request, menu):
    if not isinstance(request, (DeclareAttackersRequest, DeclareBlockersRequest)):
        return request, menu
    ids = request.player.controller.card_ids
    cards = {ids[id(card)]: card for card in request.state.get_cards(from_zones=(ZoneType.BATTLEFIELD,))}
    options = {move: CombatNextOption(None if move[2] < 0 else request.state.players[move[2]-256]
                                    if move[2] >= 256 else cards[move[2]]) for move in menu}
    card = next(iter(menu))[1]
    targets = tuple(option.target for option in options.values() if option.target is not None)
    kind = "attackers" if isinstance(request, DeclareAttackersRequest) else "blockers"
    return CombatNextRequest(request.state, request.player, CombatDecisionFrame(kind, (cards[card],), (targets,))), options


def compare(dll, model, handle, name, moves, *, hidden_check=False):
    with model.semantic_encoder.projecting():
        image, information, actions = fixture(name, moves, adapt=adapt_combat)
    position = dll.create(c.byref(image))
    assert position
    try:
        digest = dll.hash(position)
        state, expected = model.feature_encoder.encode(information)
        compare_graph(features(dll, handle, position, actions), state, expected, model)
        logits, value = (c.c_double * len(actions))(), c.c_double()
        assert dll.cards_native_predict(handle, position, None, actions, len(actions), logits, c.byref(value))
        reference_logits, reference_value = model.predict_batch([(state, expected)])[0]
        np.testing.assert_allclose(logits, reference_logits, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(value.value, reference_value, atol=1e-10, rtol=1e-10)
        if hidden_check:
            wide = (Action * (len(actions) * 17))(*(list(actions) * 17))
            expanded = (c.c_double * len(wide))()
            assert dll.cards_native_predict(handle, position, None, wide, len(wide), expanded, c.byref(value))
            np.testing.assert_allclose(expanded, np.tile(reference_logits, 17), atol=1e-10, rtol=1e-10)
            image.cards[image.library_top[1]].kind = KIND["Forest"]
            hidden = next(row for row in image.cards[:image.card_count] if row.owner == 1 and row.zone == 2)
            hidden.kind = KIND["Opt"]
            alternate = dll.create(c.byref(image))
            assert alternate
            try:
                assert features(dll, handle, position, actions) == features(dll, handle, alternate, actions)
            finally:
                dll.destroy(alternate)
            result, count = Result(), c.c_size_t()
            config = Config(11, 1, 1, 1, Knowledge(), 3, 0, handle)
            assert dll.cards_priority_search_report(position, c.byref(config), 0, c.byref(result), None, 0, c.byref(count))
            assert result.neural_priors == result.neural_values == 1
            assert result.search.choice.key() == actions[int(np.argmax(logits))].key()
        assert dll.hash(position) == digest and not dll.mark(position)
    finally:
        dll.destroy(position)


def run(library):
    dll = load_library(library)
    configure(dll)
    dll.cards_native_predict.argtypes = dll.cards_pooled_predict_v1.argtypes
    dll.cards_native_predict.restype = c.c_int
    dll.cards_native_model_schema.argtypes = (c.c_void_p,)
    dll.cards_native_model_schema.restype = c.c_int
    dll.cards_visit_entity_features.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(Knowledge), c.POINTER(Action),
                                                c.c_size_t, FeatureVisitor, c.c_void_p)
    dll.cards_visit_entity_features.restype = c.c_int
    decks = tuple(map(load_arena_starter, ("white", "red")))
    cases = [
        ("answered_shock", ()), ("answered_shock", ((1, 1, 257), PASS)),
        ("ability_chain", ()), ("etb_guardian", ((1, 5, -1), PASS, PASS)),
        ("aura_damage", ()), ("activated_delver", ((14, 0, -1),)),
        ("eternal_thirst_batch", ()), ("mardu_discard", (PASS, PASS)),
        ("rabid_bite", (PASS, (1, 10, 5), PASS, PASS, PASS, PASS)),
        ("caryatid_bundle", ()), ("caryatid_multicolor", ()), ("nightmare_swamps", ()),
        ("mana_actions", ()), ("caryatid_menu_two", ()),
        ("combat_trade", (PASS,)*6), ("combat_trade", (PASS,)*6 + ((4, 2, 257), PASS, PASS)),
        ("tactical_block", (PASS,)*6 + ((4, 4, 257), PASS, PASS, (5, 5, 4))),
        ("opt_scry", ((1, 3, -1), PASS, PASS)),
        ("windreader_optional", (PASS,)*6 + ((4, 2, 257), (4, 3, 257), PASS, PASS)),
    ]
    with TemporaryDirectory(dir=library.parent) as folder:
        for factory in (DeepSetsPolicyValueModel, DeckPolicyValueModel, TacticalPolicyValueModel):
            model = factory(hidden=8)
            checkpoint = Path(folder) / "weights.npz"
            checkpoint.write_bytes(model.to_bytes())
            output = Path(folder) / f"v{model.feature_version}.pv"
            export_checkpoint(checkpoint, output, decks=decks if model.feature_version >= 3 else ())
            if model.feature_version >= 3:
                model.bind_decks(decks, game_catalog())
            handle = dll.cards_pooled_model_load(str(output.resolve()).encode("utf-8"))
            assert handle and dll.cards_native_model_schema(handle) == model.feature_version
            try:
                for name, moves in cases:
                    try:
                        compare(dll, model, handle, name, moves, hidden_check=name == "answered_shock" and not moves)
                    except AssertionError as error:
                        raise AssertionError((model.feature_version, name, moves, *error.args)) from error
            finally:
                dll.cards_pooled_model_destroy(handle)
            players = (
                TournamentPlayer("Neural", decks[0], {"type": "native-ismcts", "selection": "neural_puct",
                    "pooled_model": str(output), "worlds": 2, "iterations": 8}),
                TournamentPlayer("Heuristic", decks[1], {"type": "native-ismcts", "worlds": 2, "iterations": 8}),
            )
            results = run_tournament(None, players, seed=13, max_turns=3, native_library=library,
                                     collect_decision_stats=False)
            assert len(results) == 2 and all(result.status in {"win", "draw", "turn_limit"} for result in results)
            if model.feature_version >= 3:
                swapped = (
                    TournamentPlayer(players[0].name, decks[1], players[0].controller),
                    TournamentPlayer(players[1].name, decks[0], players[1].controller),
                )
                rejected = run_tournament(None, swapped, seed=13, max_turns=1, native_library=library)
                assert all(item.status == "unsupported" for item in rejected)
            print(f"Encoder v{model.feature_version}: {len(cases)} graph and prediction comparisons, two matches.")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
