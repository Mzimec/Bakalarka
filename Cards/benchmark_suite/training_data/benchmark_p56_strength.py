"""P56: sequential, paired equal-clock strength arena with fixed openings."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import benchmark_timed_search as bench

EXPANSION = 'infoset-cache'
FRONTIER = 'infoset-cache-frontier'
LANES = ((EXPANSION, bench.BASELINE), (FRONTIER, bench.BASELINE),
         (FRONTIER, EXPANSION))


def run(args):
    target = args.output / 'summary.json'
    if target.exists():
        raise ValueError('Choose a fresh output directory')
    os.environ['CARDS_INFORMATION_CACHE_LIGHT'] = '1'
    os.environ.pop('CARDS_INFORMATION_CACHE_FAST', None)
    source = json.loads(args.roster_summary.read_text(encoding='utf-8'))
    rosters = source['rosters']
    specs = [s for s in bench.arena.schedule(
        [x.split('/') for x in args.matchups], args.seed, args.pairs_per_matchup, 0)
        if s['lane'] == 'arena']
    expected = 2 * len(args.matchups) * args.pairs_per_matchup
    if len(specs) != expected:
        raise RuntimeError(f'Unexpected schedule size: {len(specs)} != {expected}')
    state = dict(status='running', config={k: str(v) if isinstance(v, Path) else v
                 for k, v in vars(args).items()}, rosters=rosters, lanes={},
                 library_sha256=bench.p37.digest(args.library),
                 model_sha256=bench.p37.digest(args.model),
                 script_sha256=bench.p37.digest(Path(__file__)),
                 cache_mode='light', games_per_lane=expected)
    def save():
        bench.p37.write_json(target, state)
    save()
    handles = []
    openings = {}
    try:
        dll = bench.bind(str(args.library.resolve()))
        for _ in range(4):
            handles.append(bench.p44.load(dll, args))
        candidate, opponent, oa, ob = handles
        for index, clock in enumerate(args.clock_ms):
            for a, b in (LANES if index % 2 == 0 else LANES[::-1]):
                label = f'{clock}ms-{a}-vs-{b}'
                state['active_lane'] = label
                save()
                for model, profile in zip(handles, (a, b, bench.BASELINE, bench.BASELINE)):
                    bench.p45.configure(dll, model, profile)
                games = []
                start = perf_counter()
                for spec in specs:
                    game = bench.run_game(dll, candidate, opponent, rosters, spec,
                                          args, clock, opening_models=[oa, ob])
                    bench.p37.write_json(args.output / label / f"{spec['id']:05}.json", game)
                    bench.check_openings([game], openings)
                    games.append(game)
                    print(label, f'{len(games)}/{expected}', game['outcome'], flush=True)
                summary = bench.summarize(games, args, clock)
                work = summary['phase_work']['postgame']
                summary['inference'] = {
                    role: bench.inference_summary(dll, model, profile, work[role])
                    for role, model, profile in (('candidate', candidate, a), ('opponent', opponent, b))}
                summary.update(candidate_profile=a, opponent_profile=b,
                               wall_seconds=perf_counter()-start)
                state['lanes'][label] = summary
                save()
                print(json.dumps(dict(lane=label, outcomes=summary['outcomes'],
                    score=summary['completed_pair_score'], timing=summary['timing_quality'])), flush=True)
        state.update(status='complete', active_lane=None, opening_unique_deals=len(openings))
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        save()
        for model in handles:
            dll.cards_pooled_model_destroy(model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'model', 'roster-summary', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--matchups', nargs='+', choices=['/'.join(x) for x in bench.p37.PAIRINGS],
                   default=['/'.join(x) for x in bench.p37.PAIRINGS])
    p.add_argument('--clock-ms', nargs='+', type=int, default=[25, 100, 200])
    for name, default in (('pairs-per-matchup', 10), ('max-iterations', 65536),
                          ('opening-iterations', 512), ('worlds', 4), ('depth', 12),
                          ('settlement', 8), ('turn-limit', 50), ('decision-limit', 8000),
                          ('precision', 2), ('reuse', 1), ('seed', 4291000000)):
        p.add_argument('--'+name, type=int, default=default)
    args = p.parse_args()
    if not (1 <= args.worlds <= min(64, args.opening_iterations, args.max_iterations)
            and args.opening_iterations <= 4096 and args.max_iterations <= 65536
            and 1 <= args.pairs_per_matchup <= 20 and 1 <= args.depth <= 64
            and 0 <= args.settlement <= 64 and 1 <= args.turn_limit <= 100
            and 1 <= args.decision_limit <= 8000 and args.precision in (0, 1, 2)
            and args.reuse in (0, 1, 2) and 0 <= args.seed < 2**32-1200000
            and all(1 <= x <= 1000 for x in args.clock_ms)
            and len(set(args.clock_ms)) == len(args.clock_ms)
            and len(set(args.matchups)) == len(args.matchups)):
        p.error('Invalid arena settings')
    run(args)


if __name__ == '__main__':
    main()
