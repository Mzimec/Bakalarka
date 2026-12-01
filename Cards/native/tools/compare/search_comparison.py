"""Compare the Python and C++ IS-MCTS implementations at matched live roots."""

import argparse
import ctypes as c
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from game.ai.agents.decision_maker import DeclareAttackersRequest, PriorityDecisionRequest
from game.ai.decisions.search_actions import PlayerActionBuilder
from game.ai.sampling.game_origin import GameOrigin
from game.cards.catalog import game_catalog
from game.cards.decks import load_arena_starter
from game.game_actions.resolution.action_processor import ActionProcessor
from game.game_loop.game_loop import GameLoop
from game.game_state import State
from game.simulation.search_config import make_search_controller

from native.checks.differential import Action, CAPACITY, ReferenceResolutionEngine, SearchResult, load_library
from native.checks.setup_differential import DuelController, GameConfig, check_case


class Knowledge(c.Structure):
    _fields_ = [('library_top', c.c_int32 * 2), ('library_bottom', c.c_int32 * 2),
                ('public_hand', c.c_uint32 * (CAPACITY // 32))]


class Config(c.Structure):
    _fields_ = [('seed', c.c_uint32), ('worlds', c.c_int32), ('iterations', c.c_int32), ('depth', c.c_int32),
                ('knowledge', Knowledge), ('selection', c.c_int32), ('settlement_steps', c.c_int32),
                ('model', c.c_void_p), ('history', c.c_void_p), ('history_options', c.c_uint32)]

class Result(c.Structure):
    _fields_ = [('search', SearchResult), ('worlds', c.c_int32), ('root_actions', c.c_int32),
                ('covered_actions', c.c_int32), ('mean_value', c.c_double),
                *((field, c.c_int32) for field in ('neural_priors', 'heuristic_priors', 'neural_values',
                  'heuristic_values', 'history_attempts', 'history_advances', 'history_worlds',
                  'history_candidates', 'history_draws'))]


class RootRow(c.Structure):
    _fields_ = [('action', Action), ('visits', c.c_int32), ('mean_value', c.c_double)]


def token_revision(card):
    # The green/black reference pairing starts each capture without token slots.
    assert not card.is_token
    return card.zone_revision


def native_run(native, config, action_count, samples):
    search = native.dll.cards_priority_search_report
    output, rows, count = Result(), (RootRow * action_count)(), c.c_size_t()
    before, marker, key = bytes(native.read()), native.dll.mark(native.position), native.dll.hash(native.position)
    samples_ms = []
    expected = None
    for run in range(samples + 1):
        start = perf_counter_ns()
        ok = search(native.position, c.byref(config), 0, c.byref(output), rows, action_count, c.byref(count))
        elapsed = (perf_counter_ns() - start) / 1e6
        assert ok and 0 < count.value == output.root_actions <= action_count, (ok, count.value, action_count)
        assert output.search.trajectories == config.iterations
        assert native.dll.mark(native.position) == marker and native.dll.hash(native.position) == key
        signature = (bytes(output), bytes(rows))
        if run:
            assert signature == expected
            samples_ms.append(elapsed)
        expected = signature
    assert bytes(native.read()) == before
    menu = {row.action.key(): (row.visits, row.mean_value if row.visits else None) for row in rows[:count.value]}
    assert sum(visits for visits, _ in menu.values()) == config.iterations
    return samples_ms, output, menu


class ComparisonController(DuelController):
    def __init__(self, native, state, seed, decks, args):
        super().__init__(native, state, seed)
        self.origin = GameOrigin(decks, game_catalog, starting_player_idx=0)
        self.args = args
        self.roots = {}
        self.trace_counts = {}

    def _decide(self, request):
        self.request = request
        return super()._decide(request)

    def _next(self, options):
        image = self.check()
        matching = False
        if len(options) > 1:
            if isinstance(self.request, PriorityDecisionRequest):
                if image.stack_size:
                    label = 'response'
                    matching = any(action[0] == 1 for action in options)
                else:
                    label = 'main' if any(action[0] == 1 for action in options) else 'land'
                    matching = image.turn >= 5 and image.main_phase and len(options) >= 4
            elif isinstance(self.request, DeclareAttackersRequest):
                label = 'attack'
                matching = image.turn >= 5 and len(options) == 2 and len(tuple(self.request.options)) == 2
            if matching and label not in self.roots:
                self.measure(label, image, options)
        for label, index in self.roots.items():
            # The differential driver checks each remaining menu, full state, undo and import.
            if self.native.actions - index < self.args.depth:
                self.trace_counts[label] = self.trace_counts.get(label, 0) + 1
        return super()._next(options)

    def root_mapping(self, options):
        builder = PlayerActionBuilder(self.request)
        if isinstance(options, Mapping):
            return {builder.action(value): key for key, value in options.items()}
        attack = next(action for action in options if action[0] == 4)
        skip = next(action for action in options if action[0] == 3)
        return {builder.action(option): attack if option.declarations else skip for option in self.request.options}

    def measure(self, label, image, options):
        self.roots[label] = self.native.actions
        args = self.args
        mapping = self.root_mapping(options)
        assert self.native.menu() == set(mapping.values()) == set(options)
        config = Config(args.seed, args.worlds, args.iterations, args.depth, Knowledge(), 0, args.extensions)
        native_ms, cpp, cpp_menu = native_run(self.native, config, len(mapping), args.native_repeats)
        print(f'Root {label}: turn={image.turn} phase={image.phase} player={self.request.player.idx + 1} '
              f'life={tuple(image.life)} actions={len(mapping)} scripted_index={self.native.actions}', flush=True)
        cpp_ms = median(native_ms)
        print(f'  C++: {cpp_ms:.4f} ms, range=({min(native_ms):.4f}, {max(native_ms):.4f}), '
              f'{cpp.search.trajectories} completed, {cpp.search.advances} advances, {cpp.search.nodes} nodes, '
              f'choice={cpp.search.choice.key()}, visited={cpp.covered_actions}/{cpp.root_actions}', flush=True)
        policies = ('horizon', 'first_leaf') if args.leaf_policy == 'both' else (args.leaf_policy,)
        for policy in policies:
            self.measure_python(image, mapping, cpp_ms, cpp_menu, policy)

    def measure_python(self, image, mapping, cpp_ms, cpp_menu, policy):
        args = self.args
        runs = []
        for repeat in range(args.repeats):
            settings = dict(deck_knowledge='both_lists', search_seed=args.seed, selection='uct', prior='uniform',
                            worlds=args.worlds, iterations=args.iterations, max_depth=args.depth,
                            max_extensions=args.extensions, max_advances=32768, reuse_world=True,
                            checkpoint_limit=8, checkpoint_admission='resumed', compress_forced=True,
                            information_set_leaf_policy=policy)
            agent = make_search_controller(settings, self.origin, max_decisions=10000)
            player = self.request.player
            original = player.controller
            fixture_fields = {name: vars(self.state).pop(name) for name in
                              ('roster', 'card_ids', 'token_slots', 'token_offsets', 'token_revision')}
            player.controller = agent
            try:
                started = perf_counter_ns()
                decision = agent.decide(self.request)
                decision_ms = (perf_counter_ns() - started) / 1e6
            finally:
                player.controller = original
                vars(self.state).update(fixture_fields)
            detail = decision.info['mcts']
            run = agent.last_search
            assert run is not None, (image.turn, image.phase, detail['reason'], detail['unsupported_detail'])
            metrics = run.metrics
            runs.append((run, detail, decision_ms))
            assert set(mapping) == {estimate.action for estimate in run.estimates}
            assert metrics.worlds_built == args.worlds and metrics.iterations_started == args.iterations
            print(f'  Python {policy} #{repeat + 1}: {metrics.elapsed_ms:.2f} ms, {metrics.cpu_ms:.2f} ms CPU, '
                  f'{metrics.iterations_completed}/{metrics.iterations_started} completed, '
                  f'{metrics.advance_attempts} logical advances, {metrics.simulator_advance_calls} new, '
                  f'{metrics.transition_cache_hits} hits, {metrics.information_nodes} nodes, '
                  f'{metrics.world_restores} restores, {metrics.first_leaf_evaluations} first leaves, '
                  f'fallback={run.used_fallback}, interruptions={metrics.interruption_reasons}', flush=True)
        run = runs[0][0]
        python_ms = median(item.metrics.elapsed_ms for item, _, _ in runs)
        print(f'  Python {policy} median: {python_ms:.2f} ms / {python_ms / cpp_ms:.1f}x C++; '
              f'Python decision {median(ms for _, _, ms in runs):.2f} ms, '
              f'capture {median(detail["stage_ms"].get("snapshot_ms", 0) for _, detail, _ in runs):.2f} ms')
        print(f'  Chosen: Python={mapping[run.choice]}')
        python_rows = {mapping[estimate.action]: (estimate.visits, estimate.mean_value) for estimate in run.estimates}
        assert all({mapping[estimate.action]: (estimate.visits, estimate.mean_value)
                    for estimate in other.estimates} == python_rows and other.choice == run.choice for other, _, _ in runs)
        for key in sorted(python_rows):
            name = self.cards[key[1]].name if key[0] and key[1] < len(self.cards) else ''
            print(f'    {key} {name}: Python={python_rows[key]}, C++={cpp_menu.get(key, "pruned")}')
        print(flush=True)


def compare_duel(native, state, seed, *, decks, args):
    state.token_slots, state.token_offsets = [], {}
    state.token_revision = token_revision
    controller = ComparisonController(native, state, seed, decks, args)
    for player in state.players:
        player.controller = controller
    GameLoop(None, ActionProcessor(ReferenceResolutionEngine(controller))).run(state)
    controller.check(stop=2)
    assert len(controller.roots) >= 2, controller.roots
    print(f'Checked the scripted continuation from each root: {controller.trace_counts}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--iterations', type=int, default=128)
    parser.add_argument('--worlds', type=int, default=4)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--extensions', type=int, default=8)
    parser.add_argument('--seed', type=int, default=31, help='Search seed; the matched duel uses seed 2026.')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--native-repeats', type=int, default=101)
    parser.add_argument('--leaf-policy', choices=('horizon', 'first_leaf', 'both'), default='both')
    args = parser.parse_args()
    if min(args.iterations, args.worlds, args.depth, args.repeats, args.native_repeats) < 1 or args.extensions < 0:
        parser.error('Search budgets and repeats must be positive, and extensions nonnegative.')
    dll = load_library(args.library)
    dll.cards_start_game.restype = c.c_void_p
    dll.cards_start_game.argtypes = (c.POINTER(GameConfig),)
    dll.cards_priority_clear_undo.restype = None
    dll.cards_priority_clear_undo.argtypes = (c.c_void_p,)
    dll.cards_priority_search_report.restype = c.c_int
    dll.cards_priority_search_report.argtypes = (c.c_void_p, c.POINTER(Config), c.c_int, c.POINTER(Result),
                                                c.POINTER(RootRow), c.c_size_t, c.POINTER(c.c_size_t))
    decks = tuple(load_arena_starter(color) for color in ('green', 'black'))
    print(f'IS-MCTS UCT: {args.iterations} iterations, {args.worlds} worlds, '
          f'depth {args.depth}, extensions {args.extensions}, search seed {args.seed}', flush=True)
    check_case(dll, 'Green vs Black', decks, 7, 0, (0, 0), 2026,
               duel_runner=partial(compare_duel, decks=decks, args=args), state_type=State)


if __name__ == '__main__':
    main()
