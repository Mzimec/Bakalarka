"""Audit independent-seed teacher stability from calibration roots.jsonl.

The high-budget PUCT reference is a neural search proxy, not a terminal
rollout label. Never compare across different observable positions or slates.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median


def avg(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


def grouped(row):
    """Marginalize compound payment/declaration arms to the logged policy keys."""
    groups = defaultdict(lambda: [0, 0.0])
    raw_keys = set()
    selected = []
    for arm in row['arms']:
        raw, key = tuple(arm['key']), tuple(arm['policy_key'])
        n, q = arm['visits'], arm['mean_value']
        if raw in raw_keys or not isinstance(n, int) or n < 0 or not isfinite(q) or abs(q) > 1.000001:
            raise ValueError('Invalid or duplicate root arm')
        raw_keys.add(raw)
        groups[key][0] += n
        groups[key][1] += n * q
        if arm['selected']:
            if not n:
                raise ValueError('Selected arm has no visits')
            selected.append(key)
    if len(selected) != 1 or selected[0] != tuple(row['selected_policy_key']):
        raise ValueError('Inconsistent selected policy key')
    if sum(n for n, _ in groups.values()) != row['trajectories']:
        raise ValueError('Root visit total differs from search trajectories')
    return dict(groups), selected[0]


def supported_q(groups, min_visits):
    return {key: total / n for key, (n, total) in groups.items() if n >= min_visits}


def compare(a, b, min_visits):
    """Symmetric menu/target comparison and directed choice regret A -> B.

    Regret is restricted to the supported actions in B; no fabricated value
    is assigned to missing or insufficiently visited choices. TV is reported
    only when both policy slates contain exactly the same keys.
    """
    ga, choice_a = grouped(a)
    gb, choice_b = grouped(b)
    common = set(ga) & set(gb)
    union = set(ga) | set(gb)
    qa, qb = supported_q(ga, min_visits), supported_q(gb, min_visits)
    same_menu = set(ga) == set(gb)
    tv = None
    if same_menu:
        na = sum(n for n, _ in ga.values())
        nb = sum(n for n, _ in gb.values())
        tv = 0.5 * sum(abs(ga[k][0] / na - gb[k][0] / nb) for k in ga)
    # At least two supported alternatives are required for an informative regret.
    regret = max(qb.values()) - qb[choice_a] if choice_a in qb and len(qb) >= 2 else None
    return dict(same_menu=same_menu, menu_jaccard=len(common) / len(union),
                choice_agreement=choice_a == choice_b,
                visit_tv=tv, regret=regret,
                supported_common=len(set(qa) & set(qb)),
                distinct_world_fingerprint=a['world_fingerprint'] != b['world_fingerprint'])


def comparison_summary(rows):
    return dict(comparisons=len(rows), same_menu_rate=avg(r['same_menu'] for r in rows),
                menu_jaccard=avg(r['menu_jaccard'] for r in rows),
                choice_agreement=avg(r['choice_agreement'] for r in rows),
                visit_tv=avg(r['visit_tv'] for r in rows),
                visit_tv_comparisons=sum(r['visit_tv'] is not None for r in rows),
                supported_regret_comparisons=sum(r['regret'] is not None for r in rows),
                mean_regret=avg(r['regret'] for r in rows),
                same_menu_mean_regret=avg(r['regret'] for r in rows if r['same_menu']),
                supported_common_mean=avg(r['supported_common'] for r in rows),
                distinct_world_fingerprint_rate=avg(r['distinct_world_fingerprint'] for r in rows))


def width_band(width):
    return '1' if width == 1 else '2' if width == 2 else '3-4' if width <= 4 else '5-8' if width <= 8 else '9-16' if width <= 16 else '17+'


def audit(records, min_visits=8):
    if min_visits < 1:
        raise ValueError('min_visits must be positive')
    positions = defaultdict(list)
    refs = {}
    lanes = defaultdict(list)
    identities = set()
    for row in records:
        key = (row['position_id'], row['slate'], row['seed'])
        identity = (*key, row['preset'], row['budget'])
        if identity in identities:
            raise ValueError(f'Duplicate search: {identity}')
        identities.add(identity)
        grouped(row)
        if row['preset'] == 'reference':
            if key in refs:
                raise ValueError(f'Duplicate reference: {key}')
            refs[key] = row
            positions[key[:2]].append(row)
        else:
            lanes[(row['slate'], row['preset'], row['budget'])].append(row)
    if not refs or not lanes:
        raise ValueError('Require reference and measured searches')
    for rows in lanes.values():
        for row in rows:
            if (row['position_id'], row['slate'], row['seed']) not in refs:
                raise ValueError('Measured search is missing its same-seed reference')
    # Cross-seed comparisons deliberately avoid claiming independent game samples.
    ref_pairs = defaultdict(list)
    width_counts = defaultdict(int)
    reference_rows = defaultdict(list)
    for (position, slate), rows in positions.items():
        if len({r['budget'] for r in rows}) != 1:
            raise ValueError('Reference budget changed within a position')
        for r in rows:
            groups, _ = grouped(r)
            width = len(groups)
            width_counts[(slate, width_band(width))] += 1
            qs = sorted(supported_q(groups, min_visits).values(), reverse=True)
            reference_rows[slate].append(dict(width=width, coverage=sum(n > 0 for n, _ in groups.values()) / width,
                supported=len(qs), gap=qs[0] - qs[1] if len(qs) >= 2 else None, ms=r['elapsed_ns'] / 1e6))
        for a, b in combinations(rows, 2):
            ref_pairs[slate].extend([compare(a, b, min_visits), compare(b, a, min_visits)])
    results = []
    for (slate, preset, budget), rows in sorted(lanes.items()):
        same, cross, repeat = [], [], []
        by_position = defaultdict(list)
        by_width = defaultdict(list)
        for r in rows:
            key = (r['position_id'], slate, r['seed'])
            same.append(compare(r, refs[key], min_visits))
            comparisons = [compare(r, ref, min_visits) for ref in positions[key[:2]] if ref['seed'] != r['seed']]
            cross.extend(comparisons)
            width = len(grouped(refs[key])[0])
            by_width[width_band(width)].extend(comparisons)
            by_position[r['position_id']].append(r)
        for trials in by_position.values():
            for a, b in combinations(trials, 2):
                repeat.extend([compare(a, b, min_visits), compare(b, a, min_visits)])
        results.append(dict(slate=slate, preset=preset, budget=budget, searches=len(rows),
            positions=len(by_position), median_ms=median(r['elapsed_ns'] / 1e6 for r in rows),
            coverage=avg(r['coverage'] for r in rows), same_seed_reference=comparison_summary(same),
            cross_seed_reference=comparison_summary(cross), repeat_seed_stability=comparison_summary(repeat),
            cross_seed_by_policy_width={band: comparison_summary(items) for band, items in by_width.items()}))
    return dict(min_visits=min_visits, unique_positions=len({key[0] for key in refs}),
        reference_searches=len(refs), reference_by_slate={slate: dict(searches=len(rows),
            mean_policy_width=avg(r['width'] for r in rows), mean_policy_coverage=avg(r['coverage'] for r in rows),
            mean_supported_actions=avg(r['supported'] for r in rows), mean_top_two_q_gap=avg(r['gap'] for r in rows),
            median_ms=median(r['ms'] for r in rows), width_counts={band: n for (s, band), n in width_counts.items() if s == slate},
            cross_seed_stability=comparison_summary(ref_pairs[slate])) for slate, rows in reference_rows.items()},
        results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-visits', type=int, default=8)
    args = parser.parse_args()
    with args.roots.open(encoding='utf-8-sig') as stream:
        result = audit((json.loads(line) for line in stream if line.strip()), args.min_visits)
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
