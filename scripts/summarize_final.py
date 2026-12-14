"""Audit paired tasks, archive scores and compute final report metrics."""
import argparse
import json
from pathlib import Path

import numpy as np

from go2_gs_image_nav.scripts.benchmark import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'reg30': (11101, 12101, 13101), 'reg20': (21101, 22101), 'blind': (31101, 32101, 33101)}


def metrics(rows):
    def values(key):
        return [r[key] for r in rows if r[key] is not None]
    def median(key):
        return float(np.median(values(key))) if values(key) else None
    scored = [r for r in rows if r['success'] is not None]
    summary = dict(n=len(rows), reached=sum(r['status']=='reached' for r in rows),
                   success=sum(values('success')) if scored else None,
                   false_arrival=sum(values('false_arrival')) if scored else None,
                   contact_free_success=sum(r['success'] and not r['contact'] for r in scored) if scored else None,
                   rmse_n=len(values('rmse_m')),
                   contact=sum(values('contact')), fallen=sum(values('fallen')), median_m=median('actual_m'),
                   median_rmse=median('rmse_m'), median_scale=median('scale'), spl_n=len(values('spl')),
                   spl=float(np.mean(values('spl'))) if values('spl') else None,
                   wall_s=float(np.mean(values('wall_s'))))
    for kind in ('switch_accepted', 'switch_rejected', 'recover'):
        gain = [a-b for r in rows for _, event, a, b in r['changes'] if kind == event]
        summary[kind] = dict(n=len(gain), improved=sum(v>0 for v in gain),
                             median_m=float(np.median(gain)) if gain else None,
                             mean_m=float(np.mean(gain)) if gain else None)
    return summary


def latency(traces):
    rows = [t['result'] for t in traces]
    if any(r['reused'] for r in rows):
        raise ValueError('cached measurements are not valid for latency')
    def pct(x):
        return [len(x), *np.percentile(x, [50, 95]).tolist()] if x else [0, None, None]
    tick = [v for t in traces for v in t['ticks']]
    return dict(begin=pct([r['begin_ms'] for r in rows if r['begin_ms'] is not None]),
                tick=pct(tick), over_33ms=sum(v>1000/30 for v in tick),
                review=pct([v for t in traces for v in t['review_ms']]),
                recover=pct([v for t in traces for v in t['recover_ms']]))


def audit(rows):
    index = {}
    for row in rows:
        key = row['profile'], row['seed'], row['case'], row['photo']
        group = index.setdefault(key, {})
        if row['variant'] in group:
            raise ValueError(f'duplicate result for {key}')
        group[row['variant']] = row['task']
    expected = {('standard', seed, case, None) for seeds in SEEDS.values() for seed in seeds for case in range(10)}
    expected.update((profile, 41101, case, None) for profile in ('slip','gain','extended') for case in range(5))
    expected.update(('external', 41101, 0, photo) for photo in ('doorway','humanoid'))
    if expected != set(index):
        raise ValueError(f'evaluation matrix mismatch: {expected.symmetric_difference(index)}')
    for key, group in index.items():
        required = VARIANTS if key[0]=='standard' else ('base','final')
        if len(set(group.values())) != 1 or set(group) != set(required):
            raise ValueError(f'unpaired tasks at {key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--timing', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'docs'/'final')
    args = parser.parse_args()
    rows = []
    for folder in args.directories:
        rows.extend(json.loads(line) for line in (folder/'results.jsonl').read_text().splitlines())
    audit(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row['profile'] == 'external':
            # Older logs stored distance to the estimated projection under actual_m.
            row['length'] = None
            row.setdefault('projection_m', row['actual_m'])
            row['actual_m'] = None
            name = 'external-{variant}-{seed}-{case}-{photo}.json'.format(**row)
            path = next(folder/name for folder in args.directories if (folder/name).exists())
            trace = json.loads(path.read_text())
            trace['result'] = row
            (args.output/name).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
    summary = {}
    for name, seeds in dict(**SEEDS, all=sum(SEEDS.values(), ())).items():
        summary[name] = {variant: metrics([r for r in rows if r['seed'] in seeds and r['profile']=='standard'
                                           and r['variant']==variant]) for variant in VARIANTS}
    for name in sorted({r['profile'] for r in rows} - {'standard'}):
        summary[name] = {v: metrics([r for r in rows if r['profile']==name and r['variant']==v])
                         for v in ('base','final')}
    summary['latency'] = {}
    for variant in ('base','final'):
        traces = [json.loads(f.read_text()) for f in sorted(args.timing.glob(f'standard-{variant}-*.json'))]
        if traces:
            summary['latency'][variant] = latency(traces)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    with (args.output/'results.jsonl').open('w') as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    for name, table in summary.items():
        for variant, stats in table.items():
            print(name, variant, [stats[k] for k in ('success','n','contact','median_m','spl')] if 'n' in stats else stats)


if __name__ == '__main__':
    main()
