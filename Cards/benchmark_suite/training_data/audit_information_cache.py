"""P54: multi-seed fixed-work cache parity and exact-input audit."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'model', 'roster-summary', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[4289100000, 4289200000, 4289300000])
    p.add_argument('--matchups', nargs='+', default=['white/blue','red/green','blue/black','black/red','green/white'])
    p.add_argument('--iterations', type=int, default=512)
    p.add_argument('--worlds', type=int, default=4)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not 1 <= args.worlds <= args.iterations <= 4096:
        p.error('Invalid seeds or budget')
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CARDS_INFORMATION_CACHE_LIGHT='1', CARDS_INFORMATION_CACHE_FAST='0')
    script = Path(__file__).with_name('benchmark_information_cache.py')
    report = dict(status='running', cases=[], totals=dict(hits=0, verified=0, input_mismatches=0, failures=0, capacity_bypasses=0))
    target = args.output/'audit.json'
    def save():
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    save()
    try:
        for seed in args.seeds:
            out = args.output/str(seed)
            subprocess.run([sys.executable, str(script), '--library', str(args.library), '--model', str(args.model), '--roster-summary', str(args.roster_summary), '--output', str(out), '--seed', str(seed), '--matchups', *args.matchups, '--max-iterations', str(args.iterations), '--worlds', str(args.worlds), '--repeats', '1'], env=env, check=True)
            data = json.loads((out/'summary.json').read_text(encoding='utf-8'))
            if data['status'] != 'complete' or not all(r['parity'] for r in data['rows']):
                raise RuntimeError('Fixed-work parity failed')
            if len(data['verification']) != len(args.matchups):
                raise RuntimeError('Incomplete verification')
            for row in data['verification']:
                c = row['cache']
                report['cases'].append(dict(seed=seed, **row))
                for key in report['totals']:
                    report['totals'][key] += c[key]
                save()
                if not c['hits'] or c['verified'] != c['hits'] or c['input_mismatches'] or c['failures']:
                    raise RuntimeError(f'Exact audit failed: {seed}, {row["matchup"]}')
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
