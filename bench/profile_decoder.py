"""
Break down sparse-decoder time by operation category (device-synchronized), using a recorded input.

  python bench/profile_decoder.py --device tpu --record ~/refs/a100_upstream/record_22a868bac8e6_s0.pt
"""
import os
import sys
import time
import argparse
import functools
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='tpu')
    ap.add_argument('--record', required=True)
    ap.add_argument('--which', default='shape_decode', choices=['shape_decode', 'tex_decode', 'shape_upsample'])
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--drop-frac', type=float, default=0.0, help='after the first run, drop this fraction of input voxels (new exact sizes, same buckets)')
    args = ap.parse_args()

    import torch
    H.import_trellis('port')
    import trellis2.models as M
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.sparse.conv import conv_torch as CT
    import trellis2.modules.sparse.spatial.spatial2channel as S2C
    from trellis2.modules.norm import LayerNorm32
    import json
    from huggingface_hub import hf_hub_download

    cfg = json.load(open(hf_hub_download('microsoft/TRELLIS.2-4B', 'pipeline.json')))['args']['models']
    key = {'shape_decode': 'shape_slat_decoder', 'shape_upsample': 'shape_slat_decoder', 'tex_decode': 'tex_slat_decoder'}[args.which]
    model = M.from_pretrained(f"microsoft/TRELLIS.2-4B/{cfg[key]}").eval().to(args.device)
    if hasattr(model, 'set_resolution'):
        model.set_resolution(1024)
    rec = torch.load(args.record, weights_only=False)[args.which]
    dev = torch.device(args.device)
    x = H.from_cpu(rec['args'][0], dev, SparseTensor)
    kw = H.from_cpu(rec['kwargs'], dev, SparseTensor)

    T = defaultdict(float)
    N = defaultdict(int)
    C = defaultdict(int)          # new compiled programs per category
    misses = lambda: int(torch.tpu._get_cache_misses()) if args.device.startswith('tpu') else 0

    def timed(cat, fn):
        @functools.wraps(fn)
        def w(*a, **k):
            H.sync(args.device)
            m0 = misses()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            H.sync(args.device)
            T[cat] += time.perf_counter() - t0
            N[cat] += 1
            C[cat] += misses() - m0
            return out
        return w

    # leaf-level categories (non-overlapping)
    CT.build_neighbor_map = timed('conv.neighbor_map', CT.build_neighbor_map)
    calls = []
    _orig_conv = CT.submanifold_conv3d
    def conv_rec(feats, nbr, weight, bias=None):
        H.sync(args.device); t0 = time.perf_counter()
        out = _orig_conv(feats, nbr, weight, bias)
        H.sync(args.device); dt = time.perf_counter() - t0
        calls.append((feats.shape[0], feats.shape[1], weight.shape[0], str(feats.dtype), dt))
        return out
    CT.submanifold_conv3d = timed('conv.gather_matmul', conv_rec)
    S2C.SparseChannel2Spatial.forward = timed('c2s', S2C.SparseChannel2Spatial.forward)
    LayerNorm32.forward = timed('layernorm32', LayerNorm32.forward)
    torch.nn.Linear.forward = timed('linear', torch.nn.Linear.forward)
    import trellis2.utils.tensor_ops as TO
    TO.NeighborTable.__init__ = timed('  nt.build', TO.NeighborTable.__init__)
    TO.NeighborTable.lookup = timed('  nt.lookup', TO.NeighborTable.lookup)
    import trellis2.modules.sparse.conv.conv_torch as CT2
    CT2._conv_rows = timed('  conv.rows(chunk)', CT2._conv_rows)
    import trellis2.utils.fdg_mesh as FM
    import trellis2.models.sc_vaes.fdg_vae as FV
    FV.flexible_dual_grid_to_mesh = timed('mesh_extract', FV.flexible_dual_grid_to_mesh)

    with torch.inference_mode():
        for r in range(args.runs):
            if r == 1 and args.drop_frac > 0:
                keep = torch.rand(x.coords.shape[0], device=x.coords.device) >= args.drop_frac
                keep_idx = keep.nonzero()[:, 0]
                x = SparseTensor(x.feats.index_select(0, keep_idx), x.coords.index_select(0, keep_idx))
            T.clear(); N.clear(); C.clear()
            m_run = misses()
            H.sync(args.device)
            t0 = time.perf_counter()
            if args.which == 'shape_upsample':
                model.upsample(x, **kw)
            else:
                model(x, **kw)
            H.sync(args.device)
            total = time.perf_counter() - t0
            print(f'== run {r}: total {total:.2f}s  (input tokens {x.coords.shape[0]})  new programs: {misses() - m_run}')
            for k in sorted(T, key=T.get, reverse=True):
                print(f'  {k:22s} {T[k]:9.2f}s  calls={N[k]}  new_programs={C[k]}')
            if r == args.runs - 1:
                agg = {}
                for n, ci, co, dt_, sec in calls:
                    a = agg.setdefault((n, ci, co, dt_), [0, 0.0]); a[0] += 1; a[1] += sec
                for (n, ci, co, dt_), (c, sec) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
                    print(f'    conv N={n:>9d} Ci={ci:4d} Co={co:4d} {dt_:14s} calls={c:3d} total={sec:7.2f}s per={sec/c*1000:8.1f}ms')
            calls.clear()
            print(f'  {"other (unattributed)":22s} {total - sum(T.values()) + sum(v for k, v in T.items() if k.startswith("  ")):9.2f}s', flush=True)


if __name__ == '__main__':
    main()
