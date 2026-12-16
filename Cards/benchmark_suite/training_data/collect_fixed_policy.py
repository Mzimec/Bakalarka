"""Collect high-budget policy labels on fixed, cheaply generated game roots.

Two replay passes separate position selection from labeling. Value loss is
masked: a frozen untrained neural search is not an independent value teacher.
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import random
import struct
from collections import defaultdict, Counter
from statistics import mean
from time import perf_counter


def resolve_public_history(public, history_type, serial):
    """The first decision has no committed history; later roots must match it."""
    if public:
        return public
    if serial == 0:
        # SearchHistory is attached to the position by the first committed action.
        # Before that, neural search uses the default zero public feature summary.
        return c.pointer(history_type())
    raise RuntimeError(f'Missing public history after {serial} committed decisions')


def choose_roots(candidates, limit, seed):
    """Balance approximate driver menu widths; never inspect teacher Q."""
    buckets = defaultdict(list)
    for row in candidates:
        width = row['width']
        bucket = 0 if width == 2 else 1 if width <= 4 else 2 if width <= 8 else 3
        buckets[bucket].append(row)
    rng = random.Random(seed)
    for rows in buckets.values():
        rng.shuffle(rows)
    chosen = []
    while len(chosen) < limit and any(buckets.values()):
        for bucket in (3, 2, 1, 0):
            if buckets[bucket] and len(chosen) < limit:
                chosen.append(buckets[bucket].pop())
    return sorted(chosen, key=lambda row: row['id'])


def merge_labels(labels):
    """Preserve real visit counts; average independent completed policies."""
    import numpy as np
    if not labels:
        raise ValueError('No teacher labels')
    keys = labels[0]['keys']
    visits = np.zeros(len(keys), dtype=np.int64)
    totals = np.zeros(len(keys), dtype=np.float64)
    policy = np.zeros(len(keys), dtype=np.float64)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate policy action')
    for label in labels:
        other = label['keys']
        if len(other) != len(keys) or set(other) != set(keys):
            raise ValueError('Teacher policy menu changed across seeds')
        index = {key: i for i, key in enumerate(other)}
        order = [index[key] for key in keys]
        n = np.asarray(label['visits'])[order]
        q = np.asarray(label['q'])[order]
        p = np.asarray(label['policy'])[order]
        if (n.dtype.kind not in 'iu' or (n < 0).any() or not n.sum()
                or not np.isfinite(q).all() or (np.abs(q) > 1.0000001).any()
                or not np.isfinite(p).all() or (p < 0).any()
                or not np.isclose(p.sum(), 1., atol=1e-6, rtol=0)):
            raise ValueError('Invalid teacher labels')
        visits += n
        totals += n * q
        policy += p / p.sum()
    if visits.sum() > 1_000_000:
        raise ValueError('Combined budget exceeds shard limit')
    q = np.divide(totals, visits, out=np.zeros_like(totals), where=visits > 0)
    return dict(visits=visits.astype(np.int32), q=q.astype(np.float32),
                completed_policy=(policy / len(labels)).astype(np.float32),
                root_value=float(totals.sum() / visits.sum()))


def collect(args):
    from benchmark_gumbel_calibration import bind as bind_replay
    import train_native as native
    from strict_neural import NativeNeuralFailure, failure_details
    from game.simulation.native_match import _Observer
    from native.checks.differential import PositionImage
    from native.tools.compare.search_comparison import Result
    np = native.np
    payload = args.model.read_bytes()
    if len(payload) < 28 or payload[:8] != b'CARDPV10':
        raise ValueError('Use the current contextual schema-5 CARDPV10 model')
    flags = struct.unpack_from('<I', payload, 12)[0]
    stack_index = struct.unpack_from('<I', payload, 24)[0]
    if flags & 113 != 113 or stack_index != 2:
        raise ValueError('Model requires history, compound, untap, pregame and entity-mean features')
    matchups = [tuple(x.split('-')) for x in args.matchups]
    if (len(set(map(frozenset, matchups))) != len(matchups)
            or any(len(x) != 2 or x[0] == x[1] or not set(x) <= set(native.COLORS) for x in matchups)):
        raise ValueError('Invalid or duplicate matchups')
    driver_budget = (args.worlds, args.driver_budget, args.depth, 8)
    native.initialize(args.library, args.model, driver_budget, True, schema=5,
                      strict_neural=True, candidate_mode='neural-macro-completed-q')
    dll = native._library
    bind_replay(dll, native, Result, PositionImage, NativeNeuralFailure, _Observer)
    Row = dict(native._Event._fields_)['root_statistics']._type_
    f = dll.cards_priority_fixed_teacher
    f.argtypes = (c.c_void_p, c.POINTER(native.Config), c.POINTER(native.CandidateSearchOptions),
                  c.POINTER(Result), c.POINTER(Row), c.POINTER(c.c_double), c.c_size_t,
                  c.POINTER(c.c_size_t), c.POINTER(c.c_uint64), c.POINTER(NativeNeuralFailure))
    f.restype = c.c_int
    dll.cards_priority_public_history.argtypes = (c.c_void_p, c.c_void_p)
    dll.cards_priority_public_history.restype = c.POINTER(native.PUBLIC_HISTORY)
    scratch = (Row * 65536)(), (c.c_double * 65536)()
    opts = native.CandidateSearchOptions(64, 64, 1)
    base = native.CandidateSearchOptions(0, 0, 1)
    agents = (native._Agent * 2)(*[native._Agent(55, 3, *driver_budget, native._encoder) for _ in range(2)])
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(format=4, schema=5, native=native.digest(args.library), feature_flags=flags & 126,
                    stack_context='entity-mean', open_lists=False, games=args.games_per_matchup,
                    validation_games=args.validation_games, train_matchups=['/'.join(x) for x in matchups],
                    validation_matchups=['/'.join(x) for x in matchups], games_per_shard=1,
                    seed=args.seed, strict_neural=True, candidate_mode='neural-macro-completed-q',
                    teacher='puct-final-bounded', teacher_sha256=native.digest(args.model),
                    budget=[args.worlds, args.iterations, args.depth, 8], mask_cutoffs=True,
                    completed_q=dict(version=1, scale=10., completion='prior-weighted-mixed-value',
                                     policy='compound-marginal', clean_prior=True, combat_width=64),
                    fixed_policy=dict(version=1, seed_offsets=args.seed_offsets, driver_budget=list(driver_budget),
                                      positions_per_game=args.positions_per_game, value_labels='masked',
                                      aggregation='sum-visits, visit-weighted-Q, mean-completed-policy'))
    native.atomic_json(args.output / 'plan.json', manifest)
    semantics = native.semantic_bundles(dll)

    def label(position, knowledge, history, event, game_seed, serial, context_flags):
        labels = []
        actions = None
        for offset in args.seed_offsets:
            seed = (game_seed ^ (serial * 0x9E3779B9) ^ (event.actor * 0x85A308D3)) + offset
            config = native.Config(seed & 0xffffffff, args.worlds, args.iterations, args.depth,
                                   knowledge, 3, 8, native._encoder, history, 3)
            result, error = Result(), NativeNeuralFailure()
            count, fingerprint = c.c_size_t(), c.c_uint64()
            before = dll.cards_priority_hash(position)
            start = perf_counter()
            ok = f(position, c.byref(config), c.byref(opts), c.byref(result), *scratch, len(scratch[0]),
                   c.byref(count), c.byref(fingerprint), c.byref(error))
            elapsed = perf_counter() - start
            if not ok or error.kind or before != dll.cards_priority_hash(position):
                raise RuntimeError(f'Fixed teacher failed: {failure_details(error)}')
            if result.heuristic_priors or result.heuristic_values:
                raise RuntimeError('Non-neural teacher fallback')
            if count.value <= 1 or count.value > 64:
                return None, dict(reason='policy-width', width=count.value)
            if result.search.trajectories != args.iterations:
                raise RuntimeError('Teacher budget mismatch')
            rows = scratch[0][:count.value]
            keys = [tuple(getattr(row.action, name) for name, _ in native._Action._fields_) for row in rows]
            if actions is None:
                actions = (native._Action * len(keys))(*(native._Action(*key) for key in keys))
            labels.append(dict(keys=keys, visits=[r.visits for r in rows], q=[r.mean_value if r.visits else 0. for r in rows],
                               policy=list(scratch[1][:count.value]), fingerprint=fingerprint.value, seconds=elapsed,
                               worlds=result.worlds))
        try:
            merged = merge_labels(labels)
        except ValueError as error:
            # Different generated policy menus are not interchangeable labels.
            if str(error) == 'Teacher policy menu changed across seeds':
                return None, dict(reason='menu-changed')
            raise
        if int(merged['visits'].sum()) != args.iterations * len(args.seed_offsets):
            raise RuntimeError('Grouped visit total differs from search work')
        public = dll.cards_priority_public_history(history, position)
        try:
            public = resolve_public_history(public, native.PUBLIC_HISTORY, serial)
        except RuntimeError as error:
            raise RuntimeError(f'{error}: seed={game_seed}, turn={event.turn}, '
                               f'phase={event.phase}, decision={event.decision}') from error
        item = native.encode_root(position, c.byref(knowledge), actions, history=public, extended=True)
        if item is None or len(item['actions'][0]) != len(actions):
            raise RuntimeError('Fixed teacher action encoding mismatch')
        item.update(merged, history=np.ctypeslib.as_array(public.contents).copy(), turn=event.turn,
                    phase=event.phase, decision=event.decision, decision_id=serial, context_flags=context_flags,
                    sample_buckets=1, timing_pair=0, policy_weight=1., value_weight=0.,
                    search_trajectories=int(merged['visits'].sum()))
        first = np.asarray(labels[0]['visits'], dtype=float)
        first /= first.sum()
        tv = []
        for other in labels[1:]:
            ix = {key: i for i, key in enumerate(other['keys'])}
            p = np.asarray([other['visits'][ix[key]] for key in labels[0]['keys']], dtype=float)
            p /= p.sum()
            tv.append(float(np.abs(first - p).sum() / 2))
        audit = dict(width=len(actions), fingerprints=[x['fingerprint'] for x in labels],
                     worlds=[x['worlds'] for x in labels], seconds=sum(x['seconds'] for x in labels),
                     visit_tv=mean(tv) if tv else None, trajectories=int(merged['visits'].sum()))
        return item, audit

    def replay(colors, game_seed, starter, selected=None):
        game = native.create_game(colors, game_seed, starter, False)
        game.menu_flags |= 1
        position = dll.cards_start_game(c.byref(game))
        history = dll.cards_priority_history_create()
        try:
            if not position or not history:
                raise RuntimeError('Failed to create replay')
            dll.cards_priority_history_enable_features(history)
            knowledge = native.Knowledge()
            before, after = PositionImage(), PositionImage()
            dll.cards_priority_image(position, c.byref(before))
            report, failure = native._Report(), NativeNeuralFailure()
            errors, candidates, items, audits = [], [], [], []
            serial = 0
            pending = {} if selected is None else {row['id']: row for row in selected}
            @_Observer
            def observe(_, pointer):
                nonlocal serial, before, after
                try:
                    event = pointer.contents
                    if (before.turn != event.turn or before.phase != event.phase
                            or dll.cards_priority_actor(position) != event.actor):
                        raise RuntimeError('Driver replay diverged')
                    if selected is None and event.trajectories > 0 and event.root_actions > 1:
                        candidates.append(dict(id=serial, width=event.root_actions, turn=event.turn,
                                               phase=event.phase, decision=event.decision, actor=event.actor,
                                               hash=dll.cards_priority_hash(position)))
                    if serial in pending:
                        row = pending.pop(serial)
                        if (row['hash'] != dll.cards_priority_hash(position) or row['actor'] != event.actor
                                or row['decision'] != event.decision):
                            raise RuntimeError('Selected position changed between driver passes')
                        flags = int(before.active != event.actor) | (2 if before.stack_size else 0)
                        item, audit = label(position, knowledge, history, event, game_seed, serial, flags)
                        audits.append(dict(id=serial, turn=event.turn, phase=event.phase, decision=event.decision,
                                           actor=event.actor, **audit))
                        if item is not None:
                            items.append((game_seed, event.actor, 0, item))
                    if not dll.cards_priority_apply_with_history(position, event.action, history, c.byref(knowledge),
                                                                 c.byref(before), c.byref(after)):
                        raise RuntimeError('Replay rejected driver action')
                    dll.cards_priority_clear_undo(position)
                    before, after = after, before
                    serial += 1
                    return 1
                except Exception as error:
                    errors.append(error)
                    return 0
            ok = dll.cards_play_neutral_candidate_match(c.byref(game), agents, args.turn_limit, args.decision_limit,
                    c.byref(report), observe, None, (native.CandidateSearchOptions * 2)(base, base),
                    (c.c_int * 2)(0, 0), c.byref(failure))
            if errors:
                raise RuntimeError(f'Driver failed on {colors}, seed={game_seed}') from errors[0]
            if not ok or failure.kind or report.status not in (0, 1, 2, 3) or pending:
                raise RuntimeError(f'Driver failed or selected roots missing: {failure_details(failure)}')
            return candidates, items, audits, dict(status=report.status, turns=report.turn, decisions=serial,
                                                    lost_players=report.lost_players)
        finally:
            if history: dll.cards_priority_history_destroy(history)
            if position: dll.cards_priority_destroy(position)

    report = dict(splits={})
    try:
        for split, games in (('train', args.games_per_matchup), ('validation', args.validation_games)):
            summary = dict(source_games=0, positions=0, selected=0, widths={}, games=[])
            for mi, colors in enumerate(matchups):
                for index in range(games):
                    seed = args.seed + mi * 10000 + index + (1000000 if split == 'validation' else 0)
                    starter = (mi + index) % 2
                    candidates, _, _, first = replay(colors, seed, starter)
                    chosen = choose_roots(candidates, args.positions_per_game, seed ^ 0xC1011EC7)
                    _, items, audit, second = replay(colors, seed, starter, chosen)
                    if first != second:
                        raise RuntimeError('Driver outcome changed across replay passes')
                    path = args.output / f'{split}-{ "-".join(colors)}-{index:04}.npz'
                    if not items:
                        raise RuntimeError(f'No policy labels for {colors}, seed={seed}')
                    native.save_shard(path, items, 1, 0, extended=True, masked=True)
                    # Run the production shard validator for both target paths.
                    for target in ('visits', 'completed-q'):
                        native.Shard(path, semantics, schema=5, policy_target=target)
                    summary['source_games'] += 1
                    summary['positions'] += len(items)
                    summary['selected'] += len(chosen)
                    summary['games'].append(dict(seed=seed, matchup=list(colors), driver=first,
                                                 candidates=len(candidates), selected=len(chosen), rows=audit))
                    print(f'{split} {colors} {seed}: {len(items)}/{len(chosen)} labels', flush=True)
            summary['widths'] = dict(Counter(row['width'] for g in summary['games'] for row in g['rows'] if 'reason' not in row))
            summary['missing'] = len(matchups) * games * args.positions_per_game - summary['positions']
            summary['teacher_seconds'] = sum(row.get('seconds', 0.) for g in summary['games'] for row in g['rows'])
            report['splits'][split] = summary
            native.atomic_json(args.output / 'summary.json', report)
        native.atomic_json(args.output / 'dataset.json', manifest)
    finally:
        dll.cards_pooled_model_destroy(native._encoder)
        native._encoder = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'model', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--matchups', nargs='+', default=['white-blue','white-black','white-red','blue-black','blue-green','black-red','black-green','red-green'])
    parser.add_argument('--seed-offsets', nargs='+', type=int, default=[0, 100003])
    for name, default in (('games-per-matchup', 4), ('validation-games', 2), ('positions-per-game', 8),
                          ('seed', 3486451400), ('worlds', 16), ('iterations', 4096), ('depth', 32),
                          ('driver-budget', 32), ('turn-limit', 50), ('decision-limit', 8000)):
        parser.add_argument(f'--{name}', type=int, default=default)
    args = parser.parse_args()
    if (not 1 <= args.worlds <= min(64, args.driver_budget, args.iterations)
            or not 1 <= args.depth <= 128 or not 1 <= args.driver_budget <= 1000000
            or not 1 <= args.iterations * len(args.seed_offsets) <= 1000000
            or len(args.seed_offsets) < 2 or len(set(x & 0xffffffff for x in args.seed_offsets)) != len(args.seed_offsets)
            or not 1 <= args.games_per_matchup < 10000 or not 1 <= args.validation_games < 10000
            or not 1 <= args.positions_per_game <= 64 or not 0 <= args.seed <= 0xffffffff - 2000000
            or not 1 <= args.turn_limit < 2**31 or not 1 <= args.decision_limit < 2**31):
        parser.error('Invalid fixed policy collection configuration')
    collect(args)


if __name__ == '__main__':
    main()
