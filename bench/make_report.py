"""
Build the benchmark report (report/index.html): embeds all result JSON into a self-contained page.

  python bench/make_report.py
"""
import os
import json
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results')


def load(p, default=None):
    p = os.path.join(R, p)
    if not os.path.exists(p):
        return default
    if p.endswith('.jsonl'):
        return [json.loads(l) for l in open(p)]
    return json.load(open(p))


# top-level stages that run in PyTorch on every platform (+ the timed TPU offload); cumesh hole
# filling (CUDA-only, not PyTorch) is excluded everywhere
COMPARABLE = ['cond_512', 'cond_1024', 'ss_flow', 'ss_decode', 'shape_flow_lr', 'shape_upsample',
              'shape_flow_hr', 'tex_flow', 'shape_decode', 'tex_decode', 'offload', 'reload']


def per_image(rows):
    """{image_idx: {first, warm, stages_first, stages_warm, tokens, vertices}} from runs.jsonl rows (seed 0)."""
    out = {}
    for i in sorted({r['image_idx'] for r in rows}):
        rs = [r for r in rows if r['image_idx'] == i]
        first = [r for r in rs if r['run'] == 0][0]
        warm = [r for r in rs if r['run'] >= 1]
        comp = lambda r: sum(r['stages'].get(k, 0.0) for k in COMPARABLE)  # noqa: E731
        sw = {k: st.median([r['stages'].get(k, 0.0) for r in warm]) for k in COMPARABLE} if warm else None
        out[i] = {
            'image': rs[0]['image'][:12], 'first': comp(first), 'warm': st.median([comp(r) for r in warm]) if warm else None,
            'first_wall': first['wall_seconds'],
            'warm_wall': st.median(r['wall_seconds'] for r in warm) if warm else None,
            'stages_first': {k: first['stages'].get(k, 0.0) for k in COMPARABLE}, 'stages_warm': sw,
            'tokens': next((r.get('hr_tokens') for r in rs if r.get('hr_tokens')), None),
            'vertices': first['num_vertices'], 'peak_mem_gb': max(r['peak_mem_gb'] or 0 for r in rs),
        }
    return out


def main():
    runs = {
        'a100_upstream': ('a100_v1/upstream/runs.jsonl', 'A100 · original', 2.50),
        'a100_port': ('a100_v1/port_final/runs.jsonl', 'A100 · port', 2.50),
        'tpu_port': ('tpu_v1/runs.jsonl', 'TPU v6e · initial port', 2.70),
        'tpu_opt': ('tpu_opt/runs.jsonl', 'TPU v6e · optimized', 2.70),
    }
    data = {'platforms': {}, 'parity': {}, 'meta': {}}
    for key, (path, label, price) in runs.items():
        rows = load(path)
        if not rows:
            continue
        pi = per_image(rows)
        warm = [v['warm'] for v in pi.values() if v['warm'] is not None]
        first = [v['first'] for v in pi.values()]
        data['platforms'][key] = {
            'label': label, 'price': price, 'per_image': pi,
            'first_wall_mean': st.mean(v['first_wall'] for v in pi.values()),
            'warm_wall_mean': st.mean(v['warm_wall'] for v in pi.values() if v['warm_wall'] is not None),
            'warm_median': st.median(warm), 'warm_mean': st.mean(warm),
            'first_median': st.median(first), 'first_mean': st.mean(first),
            'cost_per_asset': st.mean(warm) * price / 3600,
            'peak_mem_gb': max(v['peak_mem_gb'] for v in pi.values()),
        }
    base = data['platforms']['a100_upstream']['per_image']
    for key, p in data['platforms'].items():
        rat = [base[i]['warm'] / p['per_image'][i]['warm'] for i in p['per_image'] if i in base]
        p['speed_vs_baseline'] = st.geometric_mean(rat)
        ratf = [base[i]['first'] / p['per_image'][i]['first'] for i in p['per_image'] if i in base]
        p['first_speed_vs_baseline'] = st.geometric_mean(ratf)

    data['parity']['a100_port'] = (load('a100_v1/parity_port_cuda.json') or {}).get('results')
    data['parity']['tpu_port'] = (load('tpu_v1/parity_tpu.json') or {}).get('results')
    data['parity']['tpu_highest'] = (load('tpu_highest/parity_tpu_highest.json') or {}).get('results')
    data['parity']['tpu_opt'] = (load('tpu_opt/parity_tpu_opt.json') or {}).get('results')
    pw = load('tpu_opt/prewarm.jsonl')
    if pw:
        data['prewarm'] = [{'order': r['order'], 'image': r['image'][:12], 'total': r['stages']['total'],
                            'comparable': sum(r['stages'].get(k, 0.0) for k in COMPARABLE),
                            'compiles': r.get('compile_cache_misses'), 'tokens': r.get('hr_tokens')} for r in pw]
    c0, c1 = load('a100_v1/port_cfg0/runs.jsonl'), load('a100_v1/port_cfg1/runs.jsonl')
    if c0 and c1:
        data['gpu_cfg'] = {'off': per_image(c0), 'on': per_image(c1)}
    data['initial_check'] = per_image(load('initial_check/runs.jsonl') or []) if load('initial_check/runs.jsonl') else None
    hp = load('tpu_highest/runs.jsonl')
    if hp:
        data['precision_cost'] = {'highest': per_image(hp)}
    data['warmup'] = {
        'a100_upstream': load('a100_v1/upstream/warmup.json'),
        'a100_port': load('a100_v1/port_final/warmup.json'),
        'tpu_port': load('tpu_v1/warmup.json'),
    }
    data['meta'] = {
        'tpu_env': load('tpu_v1/env.json'), 'gpu_env': load('a100_v1/upstream/env.json'),
        'tpu_opt_env': load('tpu_opt/env.json'),
    }

    release = load('release_validation/optimized/runs.jsonl') or []
    replay = load('release_validation/parity_tpu.json') or {}
    expected = {(r['image_idx'], r['image'], r['run']) for r in load(runs['a100_upstream'][0])
                if r['seed'] == 0 and r['run'] in (0, 1)}
    measured = {(r['image_idx'], r['image'], r['run']) for r in release
                if r['seed'] == 0 and r['impl'] == 'port' and r['device'] == 'tpu'
                and r['pipeline_type'] == '1024_cascade'}
    complete = measured == expected and len(release) == len(expected)
    checks = [r for r in release if r['run'] == 1 and 'final_asset_pass' in r]
    candidate = {
        'timed_rows': len(release), 'complete': complete,
        'assets_checked': len(checks), 'assets_passed': sum(r['final_asset_pass'] for r in checks),
        'stages_checked': len(replay.get('results', {})), 'stage_failures': len(replay.get('failures', {})),
        'stages_passed': replay.get('passed', False),
    }
    if complete:
        paired = per_image(release)
        candidate['warm_speed'] = st.geometric_mean(base[i]['warm'] / row['warm'] for i, row in paired.items())
        candidate['warm_mean'] = st.mean(row['warm'] for row in paired.values())
        candidate['warm_median'] = st.median(row['warm'] for row in paired.values())
        candidate['warm_wall_mean'] = st.mean(row['warm_wall'] for row in paired.values())
        candidate['first_mean'] = st.mean(row['first'] for row in paired.values())
        candidate['first_wall_mean'] = st.mean(row['first_wall'] for row in paired.values())
    data['parity']['tpu_corrected'] = replay.get('results')
    candidate['assets'] = [
        dict(image=r['image'][:12], fscore=r['final_asset']['geometry']['fscore@0.005'],
             tex_iou=r['final_asset']['texture']['iou'], tex_l2=r['final_asset']['texture'].get('rel_l2'),
             passed=r['final_asset_pass'])
        for r in checks
    ]
    data['release_validation'] = candidate

    os.makedirs(os.path.join(ROOT, 'report'), exist_ok=True)
    tpl = open(os.path.join(ROOT, 'report', 'template.html')).read()
    html = tpl.replace('/*__DATA__*/null', json.dumps(data, default=float, separators=(',', ':')))
    open(os.path.join(ROOT, 'report', 'index.html'), 'w').write(html)
    json.dump(data, open(os.path.join(ROOT, 'report', 'data.json'), 'w'), indent=1, default=float)
    print('wrote report/index.html', len(html) // 1024, 'KB')


if __name__ == '__main__':
    main()
