"""
Aggregate benchmark runs into comparison tables (markdown + JSON for the report).

  python bench/analyze.py --run a100_upstream=results/a100_v1/upstream --run a100_port=results/a100_v1/port \
                          --run tpu_port=results/tpu_v1 --baseline a100_upstream --out results/summary
"""
import os
import sys
import json
import argparse
import statistics as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import COMPARABLE_STAGES  # noqa: E402

# On-demand list prices (USD / device-hour) used for cost-per-asset; override with --price.
DEFAULT_PRICES = {'a100': 2.50, 'tpu': 2.70}   # HF Jobs a100-large; Cloud TPU v6e on-demand per chip


def load_runs(path):
    rows = [json.loads(l) for l in open(os.path.join(path, 'runs.jsonl'))]
    for r in rows:
        r['comparable'] = sum(r['stages'].get(k, 0.0) for k in COMPARABLE_STAGES)
    return rows


def per_image(rows, key):
    """{image_idx: {'first': value of run 0, 'warm': median of runs >= 1}}"""
    out = {}
    for i in sorted({r['image_idx'] for r in rows}):
        rs = [r for r in rows if r['image_idx'] == i and r['seed'] == rows[0]['seed']]
        get = (lambda r: r['stages'].get(key, 0.0)) if key in COMPARABLE_STAGES + ['total', 'mesh_extract', 'fill_holes'] else (lambda r: r[key])
        warm = [get(r) for r in rs if r['run'] >= 1]
        out[i] = {'first': get([r for r in rs if r['run'] == 0][0]), 'warm': st.median(warm) if warm else None,
                  'image': rs[0]['image']}
    return out


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return float(st.geometric_mean(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='name=path')
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--price', action='append', default=[], help='name=usd_per_hour')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs = dict(x.split('=', 1) for x in args.run)
    prices = dict((k, float(v)) for k, v in (x.split('=') for x in args.price))
    data = {n: load_runs(p) for n, p in runs.items()}
    os.makedirs(args.out, exist_ok=True)

    summary = {'runs': {}, 'per_image': {}}
    for name, rows in data.items():
        price = prices.get(name, DEFAULT_PRICES['tpu' if 'tpu' in name else 'a100'])
        img = per_image(rows, 'comparable')
        stages = {k: per_image(rows, k) for k in COMPARABLE_STAGES}
        warm = [v['warm'] for v in img.values() if v['warm'] is not None]
        first = [v['first'] for v in img.values()]
        summary['runs'][name] = {
            'n_images': len(img), 'price_per_hour': price,
            'warm_median_s': st.median(warm) if warm else None, 'warm_mean_s': st.mean(warm) if warm else None,
            'first_median_s': st.median(first), 'first_mean_s': st.mean(first),
            'warm_cost_per_asset_usd': (st.mean(warm) * price / 3600) if warm else None,
            'stage_warm_mean_s': {k: st.mean([v['warm'] for v in s.values() if v['warm'] is not None] or [0]) for k, s in stages.items()},
            'stage_first_mean_s': {k: st.mean([v['first'] for v in s.values()]) for k, s in stages.items()},
            'peak_mem_gb_max': max(r['peak_mem_gb'] or 0 for r in rows),
        }
        summary['per_image'][name] = {
            i: {'image': v['image'], 'first': v['first'], 'warm': v['warm'],
                'hr_tokens': next((r.get('hr_tokens') for r in rows if r['image_idx'] == i and r.get('hr_tokens')), None),
                'stages_warm': {k: stages[k][i]['warm'] for k in COMPARABLE_STAGES},
                'stages_first': {k: stages[k][i]['first'] for k in COMPARABLE_STAGES}}
            for i, v in img.items()}

    base = summary['per_image'][args.baseline]
    for name in data:
        if name == args.baseline:
            continue
        pi = summary['per_image'][name]
        common = [i for i in pi if i in base]
        summary['runs'][name]['speedup_vs_baseline_warm_geomean'] = geomean(
            [base[i]['warm'] / pi[i]['warm'] for i in common if pi[i]['warm'] and base[i]['warm']])
        summary['runs'][name]['speedup_vs_baseline_first_geomean'] = geomean(
            [base[i]['first'] / pi[i]['first'] for i in common])
        summary['runs'][name]['stage_speedup_warm_geomean'] = {
            k: geomean([base[i]['stages_warm'][k] / pi[i]['stages_warm'][k] for i in common
                        if pi[i]['stages_warm'][k] and base[i]['stages_warm'][k]]) for k in COMPARABLE_STAGES}

    json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=2, default=float)

    # Markdown tables
    L = ['| run | images | warm median (s) | warm mean (s) | first-seen mean (s) | speedup vs baseline (warm, geomean) | $/asset (warm) | peak mem (GB) |',
         '|---|---|---|---|---|---|---|---|']
    for n, s in summary['runs'].items():
        sp = s.get('speedup_vs_baseline_warm_geomean')
        L.append(f"| {n} | {s['n_images']} | {s['warm_median_s']:.2f} | {s['warm_mean_s']:.2f} | {s['first_mean_s']:.2f} | "
                 f"{'baseline' if n == args.baseline else (f'{sp:.2f}x' if sp else '-')} | {s['warm_cost_per_asset_usd']:.4f} | {s['peak_mem_gb_max']:.1f} |")
    L += ['', '| stage | ' + ' | '.join(f'{n} warm (s)' for n in summary['runs']) + ' |',
          '|---|' + '---|' * len(summary['runs'])]
    for k in COMPARABLE_STAGES:
        L.append(f'| {k} | ' + ' | '.join(f"{s['stage_warm_mean_s'][k]:.2f}" for s in summary['runs'].values()) + ' |')
    open(os.path.join(args.out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
