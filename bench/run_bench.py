"""
TRELLIS.2 latency benchmark (same script for GPU upstream, GPU port, TPU port).

Example:
  python bench/run_bench.py --impl upstream --device cuda --num-images 8 --repeats 3 --out results/a100_upstream
  python bench/run_bench.py --impl port --device tpu --num-images 8 --repeats 3 --out results/tpu_port

Per image: run #0 is the first time the pipeline sees that image's shapes (on TPU this
includes XLA compilation for every new shape), runs #1.. are repeats of the same input.
A global warmup on a separate image precedes everything (unless --no-warmup).
"""
import os
import sys
import json
import glob
import time
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402


def _cache_misses():
    """TorchTPU compile-cache misses so far (private API used by its own perflab), or None."""
    try:
        import torch
        return int(torch.tpu._get_cache_misses())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--impl', choices=['upstream', 'port'], required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pipeline-type', default='1024_cascade')
    ap.add_argument('--image-dir', default=os.path.join(H.ROOT, 'third_party', 'TRELLIS.2', 'assets', 'example_image'))
    ap.add_argument('--num-images', type=int, default=8)
    ap.add_argument('--image-offset', type=int, default=1, help='image 0 is reserved for global warmup')
    ap.add_argument('--images', default=None, help='comma-separated benchmark image indices (overrides --num-images)')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--repeats', type=int, default=3, help='runs per (image, seed); run 0 is first-seen')
    ap.add_argument('--no-warmup', action='store_true')
    ap.add_argument('--prewarm', type=int, default=0,
                    help='before benchmarking, run this many images disjoint from the benchmark set (from --prewarm-offset) '
                         'once each, as a server that has already seen traffic; logged to prewarm.jsonl')
    ap.add_argument('--prewarm-offset', type=int, default=9)
    ap.add_argument('--record', type=int, default=0, help='record stage I/O for the first N images (seed 0, run 0)')
    ap.add_argument('--decode-offload', action='store_true', help='move flow models to host during decode (upstream low_vram strategy; needed for 32 GB HBM)')
    ap.add_argument('--offload-min-tokens', type=int, default=0, help='only offload when the high-res stage has at least this many tokens')
    ap.add_argument('--matmul-precision', default=None, help="torch.set_float32_matmul_precision ('highest'|'high'|'medium')")
    ap.add_argument('--final-references', type=Path, help='compare the last repeat per image/seed to an upstream record after timing')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import torch
    from PIL import Image
    if args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',')]
    images = sorted(glob.glob(os.path.join(args.image_dir, '*')))
    if not images or args.num_images <= 0 or args.repeats <= 0 or args.image_offset < 0:
        ap.error('supply an image directory and positive image/repeat counts')
    if not args.images and len(images) < args.image_offset + args.num_images:
        ap.error('image directory has fewer benchmark inputs than requested')
    if args.final_references and any((Path(args.out) / f).exists() for f in ('runs.jsonl', 'env.json')):
        ap.error('use a fresh result directory for final-asset validation')
    warm_img, bench_imgs = images[0], images[args.image_offset:args.image_offset + args.num_images]
    idx_list = list(range(len(bench_imgs)))
    if args.images:
        idx_list = [int(i) for i in args.images.split(',')]
        bench_imgs = [images[args.image_offset + i] for i in idx_list]

    def reference_path(img_path, seed):
        return args.final_references / f'record_{Path(img_path).stem[:12]}_s{seed}.pt'

    if args.final_references and not args.final_references.is_dir():
        ap.error(f'missing reference directory: {args.final_references}')
    prewarm_imgs = images[args.prewarm_offset:args.prewarm_offset + args.prewarm]
    if len(prewarm_imgs) != args.prewarm or set(prewarm_imgs).intersection(bench_imgs):
        ap.error('prewarm inputs must exist and be disjoint from benchmark inputs')

    t0 = time.perf_counter()
    pipe = H.load_pipeline(args.impl, args.device, pipeline_type=args.pipeline_type)
    H.sync(args.device)
    load_s = time.perf_counter() - t0
    timer = H.StageTimer(args.device)
    H.instrument(pipe, timer)
    if args.decode_offload:
        H.enable_decode_offload(pipe, timer, args.offload_min_tokens)

    info = H.env_info(args.device)
    info.update(vars(args))
    info['final_references'] = str(args.final_references) if args.final_references else None
    info['load_seconds'] = load_s
    info['tier3_cache'] = os.environ.get('TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT')
    info['matmul_precision'] = torch.get_float32_matmul_precision()
    try:
        import importlib.metadata as md
        info['torch_tpu'] = md.version('torch_tpu') if args.device.startswith('tpu') else None
    except Exception:
        pass
    json.dump(info, open(os.path.join(args.out, 'env.json'), 'w'), indent=2)
    print(json.dumps(info, indent=2), flush=True)

    failed_assets = []

    def run_once(img_path, seed, record=False, compare_final=False):
        img = pipe.preprocess_image(Image.open(img_path))   # CPU only (inputs are RGBA -> no rembg)
        timer.reset(record=record)
        H.reset_peak(args.device)
        misses0 = _cache_misses()
        t = time.perf_counter()
        with timer.span('total'):
            meshes = pipe.run(img, seed=seed, preprocess_image=False, pipeline_type=args.pipeline_type)
        wall = time.perf_counter() - t
        m = meshes[0]
        health = H.check_outputs(m)
        stages = timer.summary()
        stats = {
            'num_vertices': int(m.vertices.shape[0]), 'num_faces': int(m.faces.shape[0]),
            'num_tex_voxels': int(m.coords.shape[0]),
            'peak_mem_gb': H.peak_mem_gb(args.device), 'wall_seconds': wall,
            'ss_tokens': timer.meta.get('shape_flow_lr_tokens'), 'hr_tokens': timer.meta.get('shape_flow_hr_tokens'),
            'health': health,
            'compile_cache_misses': (_cache_misses() - misses0) if misses0 is not None else None,
        }
        if compare_final:
            import metrics
            from validation import validate_asset
            ref = torch.load(reference_path(img_path, seed), weights_only=True, map_location='cpu', mmap=True)
            comparison = metrics.final_asset(m, ref, hole_filling=getattr(pipe, 'fill_holes', m.vertices.is_cuda))
            print('final asset', Path(img_path).name, seed, json.dumps(comparison), flush=True)
            stats['final_asset'] = comparison
            try:
                validate_asset(comparison)
                stats['final_asset_pass'] = True
            except ValueError as error:
                stats['final_asset_pass'] = False
                stats['final_asset_error'] = str(error)
                failed_assets.append((Path(img_path).name, seed, str(error)))
        if record:
            rec = timer.record
            rec['final_mesh'] = H.to_cpu(m)
            rec['final_tex'] = {'coords': m.coords.cpu(), 'attrs': m.attrs.cpu()}
            name = os.path.splitext(os.path.basename(img_path))[0][:12]
            torch.save(rec, os.path.join(args.out, f'record_{name}_s{seed}.pt'))
        return stages, stats

    if not args.no_warmup:
        print(f'[warmup] {os.path.basename(warm_img)}', flush=True)
        st, ss = run_once(warm_img, seeds[0])
        with open(os.path.join(args.out, 'warmup.json'), 'w') as f:
            json.dump({'stages': st, 'stats': ss}, f, indent=2)
        print(f"[warmup] total={st['total']:.2f}s", flush=True)

    if args.prewarm:
        t_pw = time.perf_counter()
        with open(os.path.join(args.out, 'prewarm.jsonl'), 'a') as f:
            for j, img_path in enumerate(prewarm_imgs):
                stages, stats = run_once(img_path, seeds[0])
                f.write(json.dumps({'image': os.path.basename(img_path), 'order': j, 'stages': stages, **stats}) + '\n'); f.flush()
                print(f"[prewarm {j}] compiles={stats['compile_cache_misses']} total={stages['total']:.2f}s tokens={stats['hr_tokens']}", flush=True)
        info['prewarm_seconds'] = time.perf_counter() - t_pw
        json.dump(info, open(os.path.join(args.out, 'env.json'), 'w'), indent=2)

    if args.final_references:
        for img_path in bench_imgs:
            for seed in seeds:
                if not reference_path(img_path, seed).is_file():
                    ap.error(f'missing upstream record: {reference_path(img_path, seed)}')

    with open(os.path.join(args.out, 'runs.jsonl'), 'a') as f:
        for ii, img_path in zip(idx_list, bench_imgs):
            for seed in seeds:
                for r in range(args.repeats):
                    rec = (ii < args.record and seed == seeds[0] and r == 0)
                    stages, stats = run_once(img_path, seed, record=rec, compare_final=args.final_references and r == args.repeats - 1)
                    row = {'image': os.path.basename(img_path), 'image_idx': ii, 'seed': seed, 'run': r,
                           'impl': args.impl, 'device': args.device, 'pipeline_type': args.pipeline_type,
                           'stages': stages, **stats}
                    f.write(json.dumps(row) + '\n'); f.flush()
                    print(f"[{ii}:{seed}:{r}] compiles={stats['compile_cache_misses']} total={stages['total']:.2f}s " +
                          ' '.join(f'{k}={v:.2f}' for k, v in stages.items() if k != 'total'), flush=True)

    if failed_assets:
        raise SystemExit(f'final-asset comparisons outside tolerance: {failed_assets}')


if __name__ == '__main__':
    main()
