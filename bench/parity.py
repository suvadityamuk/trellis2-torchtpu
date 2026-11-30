"""
Teacher-forced per-stage parity: feed the *reference* (upstream, A100) inputs of every stage
into the port on the target device and compare against the reference outputs.
Isolates per-stage numerical error from error accumulated across stages (thresholded
decisions like occupancy > 0 make free-running outputs diverge).

  python bench/parity.py --device tpu --records results/a100/upstream --out results/parity_tpu.json
"""
import os
import sys
import json
import glob
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H   # noqa: E402
import metrics as MX  # noqa: E402
from validation import validate_stages

FLOW_MODELS = {
    'ss_flow': ('sparse_structure_sampler', 'sparse_structure_flow_model'),
    'shape_flow_lr': ('shape_slat_sampler', 'shape_slat_flow_model_512'),
    'shape_flow_hr': ('shape_slat_sampler', 'shape_slat_flow_model_1024'),
    'tex_flow': ('tex_slat_sampler', 'tex_slat_flow_model_1024'),
}


def release_records(image_dir, record_dir, offset, count, seed):
    images = sorted(p for p in Path(image_dir).glob('*') if p.is_file())[offset:offset + count]
    names = [f'{p.stem[:12]}_s{seed}' for p in images]
    if count <= 0 or len(set(names)) != count:
        raise ValueError(f'expected {count} distinct benchmark images in {image_dir}')
    return {name: Path(record_dir) / f'record_{name}.pt' for name in names}


def save_results(path, env, results, expected, failures=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    complete = set(results) == set(expected)
    payload = dict(env=env, results=results, expected=sorted(expected), complete=complete,
                   passed=complete and not failures, failures=failures or {})
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='tpu')
    ap.add_argument('--records', required=True)
    ap.add_argument('--image-dir', default=os.path.join(H.ROOT, 'third_party', 'TRELLIS.2', 'assets', 'example_image'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--sensitivity', action='store_true', help='also measure flow noise floor (CUDA: flash vs math SDPA)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N records')
    ap.add_argument('--decode-offload', action='store_true', help='move flow models to host for decoder stages (32 GB HBM)')
    ap.add_argument('--records-only', default=None, help='comma list of record name prefixes to run')
    ap.add_argument('--merge', action='store_true', help='add results to an existing --out file')
    ap.add_argument('--matmul-precision', default=None, help="torch.set_float32_matmul_precision ('highest'|'high'|'medium')")
    ap.add_argument('--require-complete', action='store_true', help='fail if the selected or merged records do not cover the expected image set')
    ap.add_argument('--num-images', type=int, default=8)
    ap.add_argument('--image-offset', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    expected = release_records(args.image_dir, args.records, args.image_offset, args.num_images, args.seed)
    names = list(expected)[:args.limit or None]
    if args.records_only:
        prefixes = args.records_only.split(',')
        if any(not any(n.startswith(p) for n in names) for p in prefixes):
            ap.error('requested record prefix is absent from the benchmark set')
        names = [n for n in names if any(n.startswith(p) for p in prefixes)]
    if not names or any(not expected[n].is_file() for n in names):
        ap.error(f'missing reference records in {args.records}: {[n for n in names if not expected[n].is_file()]}')

    import torch
    from PIL import Image
    if args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)
    pipe = H.load_pipeline('port', args.device)
    from trellis2.modules.sparse import SparseTensor
    dev = torch.device(args.device)
    D = lambda x: H.from_cpu(x, dev, SparseTensor)  # noqa: E731
    images = {os.path.splitext(os.path.basename(p))[0][:12]: p for p in glob.glob(os.path.join(args.image_dir, '*'))}

    import time
    def timed(fn):
        H.sync(args.device)
        t0 = time.perf_counter()
        out = fn()
        H.sync(args.device)
        return out, time.perf_counter() - t0

    from trellis2.utils.tensor_ops import clear_shared_tables

    def replay(name):
        rec = torch.load(expected[name], weights_only=True, map_location='cpu', mmap=True)
        r = {}
        print(f'== {name}', flush=True)

        # DINOv3 conditioning from the same preprocessed image
        img = pipe.preprocess_image(Image.open(images[name.rsplit('_s', 1)[0]]))
        for res in (512, 1024):
            out, dt = timed(lambda: pipe.get_cond([img], res)['cond'])
            out = out.cpu()
            r[f'cond_{res}'] = {**MX.tensor_stats(out, rec[f'cond_{res}']['out']['cond']), 'seconds': dt}

        # Flow models: 12-step sampling with reference noise / cond
        for stage, (sampler_attr, model_key) in FLOW_MODELS.items():
            s = rec[stage]
            sampler = getattr(pipe, sampler_attr)
            x0, kw = D(s['args'][0]), D(s['kwargs'])
            out, dt = timed(lambda: sampler.sample(pipe.models[model_key], x0, **kw, verbose=False).samples)
            ref = s['out']
            if isinstance(ref, dict) and ref.get('__sparse__'):
                r[stage] = MX.sparse_feats_on_common(out.coords.cpu(), out.feats.float().cpu(), ref['coords'], ref['feats'].float())
            else:
                r[stage] = MX.tensor_stats(out.float().cpu(), ref.float())
            r[stage]['seconds'] = dt
            if args.sensitivity and args.device.startswith('cuda'):
                # Noise floor: identical port code, only the SDPA kernel changes (flash -> memory-efficient;
                # the math kernel would materialize a 12 x T x T attention matrix).
                from torch.nn.attention import sdpa_kernel, SDPBackend
                try:
                    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                        alt = sampler.sample(pipe.models[model_key], x0, **kw, verbose=False).samples
                    if hasattr(out, 'feats'):
                        r[stage]['self_noise'] = MX.tensor_stats(alt.feats.float().cpu(), out.feats.float().cpu())
                    else:
                        r[stage]['self_noise'] = MX.tensor_stats(alt.float().cpu(), out.float().cpu())
                except Exception as e:
                    r[stage]['self_noise'] = {'error': repr(e)[:200]}

        # Decoders at 1024^3 do not fit next to the flow models in 32 GB HBM (TPU v6e): move flow
        # models + image encoder to host for the decoder stages (as run_bench --decode-offload does).
        if args.decode_offload:
            for k in FLOW_MODELS.values():
                pipe.models[k[1]].to('cpu')
            pipe.image_cond_model.to('cpu')
            out = x0 = kw = None                # drop device references from the flow stages
            torch.accelerator.empty_cache()

        # Sparse-structure decoder: logits and resulting occupancy
        s = rec['ss_decode']
        x0 = D(s['args'][0])
        out, dt = timed(lambda: pipe.models['sparse_structure_decoder'](x0))
        out = out.float().cpu()
        r['ss_decode'] = MX.tensor_stats(out, s['out'].float())
        occ_o, occ_r = out > 0, s['out'].float() > 0
        r['ss_decode']['seconds'] = dt
        r['ss_decode']['occupancy_iou'] = ((occ_o & occ_r).sum() / (occ_o | occ_r).sum()).item()

        # Cascade upsampling -> high-res coordinates
        s = rec['shape_upsample']
        x0 = D(s['args'][0])
        out, dt = timed(lambda: pipe.models['shape_slat_decoder'].upsample(x0, **s['kwargs']))
        r['shape_upsample'] = {**MX.coord_iou(out.cpu(), s['out']), 'seconds': dt}

        # Shape decoder -> mesh (+ subdivision structure)
        s = rec['shape_decode']
        dec = pipe.models['shape_slat_decoder']
        dec.set_resolution(rec['final_res'] if 'final_res' in rec else 1024)
        x0 = D(s['args'][0])
        (meshes, subs), dt = timed(lambda: dec(x0, **s['kwargs']))
        ref_mesh, ref_subs = s['out'][0][0], s['out'][1]
        # flatten before the host copy: a narrow [N, 3] tensor is lane-padded on TPU (29.7M faces -> >21 GB copy)
        to_np3 = lambda t: t.reshape(-1).cpu().reshape(-1, 3).numpy()
        r['shape_decode'] = MX.mesh_distance(to_np3(meshes[0].vertices), to_np3(meshes[0].faces),
                                             ref_mesh['vertices'].numpy(), ref_mesh['faces'].numpy())
        r['shape_decode']['seconds'] = dt
        r['shape_decode']['subs_iou'] = [MX.coord_iou(o.coords.cpu(), rr['coords'])['iou'] for o, rr in zip(subs, ref_subs, strict=True)]

        del meshes, subs, x0, out

        # Texture decoder guided by the reference subdivision structure
        s = rec['tex_decode']
        x0, kw = D(s['args'][0]), D(s['kwargs'])
        out, dt = timed(lambda: pipe.models['tex_slat_decoder'](x0, **kw))
        r['tex_decode'] = {**MX.sparse_feats_on_common(out.coords.cpu(), out.feats.float().cpu(), s['out']['coords'], s['out']['feats'].float()), 'seconds': dt}

        return r

    env = H.env_info(args.device)
    env['matmul_precision'] = torch.get_float32_matmul_precision()
    results = {}
    failures = {}
    if args.merge and os.path.exists(args.out):
        previous = json.loads(Path(args.out).read_text())
        if previous['env'] != env or set(previous.get('expected', [])) != set(expected):
            raise ValueError('cannot merge parity measurements from a different environment or image set')
        results = previous['results']
        if not set(results) <= set(expected):
            raise ValueError('unexpected record in previous results')
        for name, stages in results.items():
            try:
                validate_stages(stages)
            except (ValueError, KeyError) as error:
                failures[name] = str(error)
    for name in names:
        try:
            stages = replay(name)
        finally:
            clear_shared_tables()
        try:
            validate_stages(stages)
            failures.pop(name, None)
        except (ValueError, KeyError) as error:
            failures[name] = str(error)
        results[name] = stages
        save_results(args.out, env, results, expected, failures)
        print(json.dumps(stages, indent=1), flush=True)
        if args.decode_offload and name != names[-1]:
            for _, key in FLOW_MODELS.values():
                pipe.models[key].to(dev)
            pipe.image_cond_model.to(dev)
    if failures:
        raise SystemExit(f'per-stage comparisons outside tolerance: {failures}')
    if args.require_complete and set(results) != set(expected):
        raise ValueError(f'incomplete replay: missing {sorted(set(expected) - set(results))}')


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main()
