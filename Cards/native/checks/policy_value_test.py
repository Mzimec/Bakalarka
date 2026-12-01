"""Compare native and NumPy inference using the same checkpoint and feature rows."""

import contextlib
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != 'numpy':
        raise
    print('NumPy is needed for policy/value parity tests.')
    sys.exit(77)

from game.ai.training.deck_features import DeckEntityState
from game.ai.training.deck_model import DeckPolicyValueModel
from game.ai.training.deep_sets_model import DeepSetsPolicyValueModel
from game.ai.training.entity_features import EntityAction, EntityArgument, EntityState
from game.ai.training.tactical_features import TacticalEntityAction, TacticalEntityState
from game.ai.training.tactical_model import TacticalPolicyValueModel
from game.ai.training.training_features import ACTION_SIZE, STATE_SIZE
from game.ai.training.training_model import PolicyValueModel


def check_model(model, library, batch, values):
    expected = model.predict_batch(batch)
    expected_values = [model.value(state) for state in values]
    revision = model.revision
    model = PolicyValueModel.from_bytes(model.to_bytes())
    model.use_native_inference(library)
    actual = model.predict_batch(batch)
    assert len(actual) == len(expected)
    for (logits, value), (reference_logits, reference_value) in zip(actual, expected):
        np.testing.assert_allclose(logits, reference_logits, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(value, reference_value, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose([model.value(state) for state in values], expected_values, rtol=1e-11, atol=1e-12)
    assert model.revision == revision
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).value(values[0]), expected_values[0],
                               rtol=1e-11, atol=1e-12)
    with contextlib.suppress(ValueError):
        model.predict_batch([])
        raise AssertionError('native inference accepted an empty batch')


def check_search_configuration(library):
    from game.ai.sampling.game_origin import GameOrigin
    from game.cards.catalog import game_catalog
    from game.cards.decks import load_arena_starter
    from game.simulation.config import make_controller
    from game.simulation.match_runner import run_match

    decks = tuple(load_arena_starter(color) for color in ('red', 'white'))
    origin = GameOrigin(decks, game_catalog, starting_player_idx=0)
    with TemporaryDirectory(dir=library.resolve().parent) as directory:
        checkpoint = Path(directory) / 'model.npz'
        checkpoint.write_bytes(PolicyValueModel(hidden=11).to_bytes())
        settings = {
            'type': 'mcts',
            'mcts': {
                'deck_knowledge': 'both_lists', 'selection': 'puct', 'prior': 'neural', 'value_model': 'neural',
                'model_checkpoint': str(checkpoint), 'model_native_library': str(library),
                'worlds': 1, 'iterations': 4, 'max_depth': 1, 'max_extensions': 0, 'max_advances': 24,
            },
        }
        agents = (make_controller(settings, seed=17, max_decisions=1000, search_origin=origin),
                  make_controller({'type': 'simple'}, seed=18, max_decisions=1000))
        match = run_match(('red', 'white'), None, seed=17, starting_player=0, max_turns=3,
                          controllers=agents, decklists=decks, names=origin.names)
        assert match.status in {'win', 'draw', 'turn_limit'}, match.error
        model = agents[0].search.action_prior.model
        assert model._native_library == str(library.resolve())
        assert model.cache.counts['inference_ms'] > 0.


def check_entities(model, library, state_type, action_type, rng):
    def row(width):
        return tuple(rng.normal(0., .25, width).tolist())

    semantics = tuple(row(model.semantic_size) for _ in range(3))
    state = state_type(row(model.global_size), tuple(row(model.entity_size) for _ in range(3)),
                       (semantics, (), semantics[:1]), (0, 0, 9),
                       ((0, 1, row(model.relation_size)), (2, 1, row(model.relation_size))))
    empty = state_type(row(model.global_size), (), (), (), ())

    def action(source, endpoints, parents):
        arguments = tuple(EntityArgument(row(model.argument_size), index, target, semantics[:2])
                          for index, target in endpoints)
        kwargs = {'argument_parents': parents} if model.model_version == 4 else {}
        return action_type(row(model.action_size), source, semantics, arguments, **kwargs)

    first = action(0, ((0, 1), (-1, 0), (2, 1), (1, -1), (0, 1)), (-1, 0, 1, 0, -1))
    second = action(1, ((2, 1),), (-1,))
    pass_action = action(-1, (), ())
    check_model(model, library, [(state, (first, second, pass_action)), (empty, ()),
                                 (empty, (pass_action,)), (state, (second,))], [state, empty])


def main(library):
    rng = np.random.default_rng(793)
    states = rng.normal(0., .25, (3, STATE_SIZE))
    menus = [rng.normal(0., .25, (count, ACTION_SIZE)) for count in (2, 5, 1)]
    check_model(PolicyValueModel(hidden=11, seed=73), library, list(zip(states, menus)), states)
    for model_type, state_type, action_type in (
        (DeepSetsPolicyValueModel, EntityState, EntityAction),
        (DeckPolicyValueModel, DeckEntityState, EntityAction),
        (TacticalPolicyValueModel, TacticalEntityState, TacticalEntityAction),
    ):
        check_entities(model_type(hidden=11, seed=73), library, state_type, action_type, rng)
    check_search_configuration(library)
    print('Native policy/value parity verified for checkpoint schemas 1–4.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
