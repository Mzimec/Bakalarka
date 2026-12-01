"""Time one complete self-play duel in each engine from the same opening."""

import argparse
from collections import Counter
import ctypes as c
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

from game.ai.sampling.game_origin import GameOrigin
from game.cards.catalog import game_catalog
from game.cards.decks import load_arena_starter
from game.simulation.match_runner import TournamentPlayer, run_match
from game.simulation.native_match import NativeTournament, _Observer, _Report
from game.simulation.search_config import make_search_controller

from native.checks.differential import load_library
from native.checks.setup_differential import GameConfig, ReferenceShuffle, check_case


def check_opening(library, decks, seed):
    dll = load_library(library)
    dll.cards_start_game.argtypes = (c.POINTER(GameConfig),)
    dll.cards_start_game.restype = c.c_void_p
    dll.cards_priority_clear_undo.argtypes = (c.c_void_p,)
    dll.cards_priority_clear_undo.restype = None
    check_case(dll, 'Opening parity', decks, 7, 0, (0, 0), seed)


def measure_native(args, decks):
    config = dict(type='native-ismcts', worlds=args.worlds, iterations=args.iterations,
                  depth=args.depth, settlement_steps=args.extensions)
    tournament = NativeTournament(args.library, tuple(TournamentPlayer(deck.name, deck, config) for deck in decks))
    games = [tournament.run(None, seed=args.seed, starting_player=0, max_turns=100, max_decisions=10000,
                            collect_decision_stats=False) for _ in range(args.native_repeats)]
    result = games[0]
    assert result.status in {'win', 'draw'}, result
    assert all((game.status, game.turns, game.winner_index, game.decisions, game.search_diagnostics)
               == (result.status, result.turns, result.winner_index, result.decisions, result.search_diagnostics)
               for game in games)
    names = tuple(name for deck in decks for name, count in deck.cards for _ in range(count))
    opening, trace = [], []
    search_ns = 0

    def receive(_, pointer):
        nonlocal search_ns
        event = pointer.contents
        action = event.action
        if event.turn == 0:
            opening.append((event.actor, action.kind))
        elif not event.decision and action.kind in (1, 2, 14):
            name = names[action.card] if 0 <= action.card < len(names) else '<token>'
            trace.append((event.turn, event.phase, event.actor, 'land' if action.kind == 2 else 'ability', name))
        if event.trajectories:
            search_ns += event.elapsed_ns
        return 1

    observed = _Report()
    tournament.play(c.byref(tournament.game), tournament.agents, 100, 10000, c.byref(observed),
                    _Observer(receive), None, 0)
    assert opening == [(0, 9), (1, 9)], opening
    assert observed.turn == result.turns and sum(observed.decisions) == result.decisions
    elapsed = median(game.elapsed_seconds for game in games)
    print(f'C++: {elapsed:.6f} s median, winner={result.winner_index}, turn={result.turns}, '
          f'{result.decisions} requests, {sum(observed.searches)} searches, {sum(observed.trajectories)} trajectories, '
          f'{sum(observed.advances)} advances, {search_ns / 1e9:.6f} s search selection', flush=True)
    return elapsed, trace


def measure_python(args, decks):
    origin = GameOrigin(decks, game_catalog, names=tuple(deck.name for deck in decks), starting_player_idx=0)
    settings = dict(deck_knowledge='both_lists', selection='uct', prior='uniform', search_seed=31,
                    worlds=args.worlds, iterations=args.iterations, max_depth=args.depth, max_extensions=args.extensions,
                    max_advances=32768, reuse_world=True, checkpoint_limit=8,
                    checkpoint_admission='resumed', compress_forced=True)
    agents = tuple(make_search_controller(settings, origin, max_decisions=10000) for _ in decks)
    opening, trace = [], []
    counters, warnings = Counter(), Counter()
    turn = 0
    started = perf_counter()

    def record(agent, request, detail):
        nonlocal turn
        action = agent.recall.entries[-1].readonly()
        kind = action['kind']
        if kind == 'MulliganOption':
            opening.append((request.player.idx, action['take_mulligan']))
        elif type(request).__name__ == 'PriorityDecisionRequest' and kind in ('LandPlayAction', 'AbilityAction'):
            is_land = kind == 'LandPlayAction'
            name = action['card' if is_land else 'source']['name']
            trace.append((request.state.turn.number, request.state.turn.phase.value, request.player.idx,
                          'land' if is_land else 'ability', name))
        if detail['used_search']:
            counters['searches'] += 1
            metrics = (detail['search'] or {}).get('metrics', {})
            counters['logical advances'] += metrics.get('advance_attempts', 0)
            counters['completed trajectories'] += metrics.get('iterations_completed', 0)
            counters['search ms'] += detail['stage_ms']['search_ms']
        if detail['used_fallback'] and kind != 'MulliganOption':
            warnings[detail['reason']] += 1
        if request.state is not None and request.state.turn.number > turn:
            turn = request.state.turn.number
            if turn % 2 == 0:
                print(f'  Python turn {turn}: {counters["searches"]} searches, '
                      f'{perf_counter() - started:.1f} s so far', flush=True)

    for agent in agents:
        agent.on_search_decision = lambda request, detail, agent=agent: record(agent, request, detail)
    cpu = process_time()
    with patch('game.game_loop.setup.Random', ReferenceShuffle):
        result = run_match(origin.names, seed=args.seed, starting_player=0, max_turns=100, max_decisions=10000,
                           controllers=agents, names=origin.names, decklists=decks, collect_decision_stats=False)
    cpu = process_time() - cpu
    assert result.status in {'win', 'draw'}, result.error
    assert opening == [(0, False), (1, False)], opening
    print(f'Python: {result.elapsed_seconds:.6f} s wall / {cpu:.6f} s CPU, '
          f'winner={result.winner_index}, turn={result.turns}, {result.decisions} requests, '
          f'counters={dict(counters)}, fallback={dict(warnings)}', flush=True)
    return result.elapsed_seconds, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--iterations', type=int, default=128)
    parser.add_argument('--worlds', type=int, default=4)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--extensions', type=int, default=8)
    parser.add_argument('--native-repeats', type=int, default=11)
    args = parser.parse_args()
    if args.native_repeats < 1:
        parser.error('--native-repeats must be positive')
    decks = tuple(load_arena_starter(color) for color in ('green', 'black'))
    print(f'Green vs Black, seed={args.seed}, iterations={args.iterations}, worlds={args.worlds}, '
          f'depth={args.depth}, extensions={args.extensions}, selection=uct', flush=True)
    check_opening(args.library, decks, args.seed)
    elapsed_native, native_trace = measure_native(args, decks)
    elapsed_python, python_trace = measure_python(args, decks)
    print(f'Full match ratio: {elapsed_python / elapsed_native:.1f}x')
    for number, (native_action, python_action) in enumerate(zip(native_trace, python_trace), 1):
        if native_action != python_action:
            print(f'First different non-pass priority action #{number}: C++={native_action}, Python={python_action}')
            break
    else:
        print(f'Matched priority action prefix; trace lengths C++={len(native_trace)}, Python={len(python_trace)}')


if __name__ == '__main__':
    main()
