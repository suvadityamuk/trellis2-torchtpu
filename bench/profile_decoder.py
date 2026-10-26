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

    def timed(cat, fn):
        @functools.wraps(fn)
        def w(*a, **k):
            H.sync(args.device)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            H.sync(args.device)
            T[cat] += time.perf_counter() - t0
            N[cat] += 1
            return out
        return w

    # leaf-level categories (non-overlapping)
    CT.build_neighbor_map = timed('conv.neighbor_map', CT.build_neighbor_map)
    CT.submanifold_conv3d = timed('conv.gather_matmul', CT.submanifold_conv3d)
    S2C.SparseChannel2Spatial.forward = timed('c2s', S2C.SparseChannel2Spatial.forward)
    LayerNorm32.forward = timed('layernorm32', LayerNorm32.forward)
    torch.nn.Linear.forward = timed('linear', torch.nn.Linear.forward)
    import trellis2.utils.tensor_ops as TO
    TO.VoxelTable.__init__ = timed('  vt.build', TO.VoxelTable.__init__)
    TO.VoxelTable.lookup_cols = timed('  vt.lookup', TO.VoxelTable.lookup_cols)
    captured = {}
    orig_bnm = CT.build_neighbor_map
    def capture_bnm(coords, *a):
        if 'coords' not in captured or coords.shape[0] > captured['coords'].shape[0]:
            captured['coords'] = coords
        return orig_bnm(coords, *a)
    CT.build_neighbor_map = capture_bnm
    import trellis2.utils.fdg_mesh as FM
    import trellis2.models.sc_vaes.fdg_vae as FV
    FV.flexible_dual_grid_to_mesh = timed('mesh_extract', FV.flexible_dual_grid_to_mesh)

    with torch.inference_mode():
        for r in range(args.runs):
            T.clear(); N.clear()
            H.sync(args.device)
            t0 = time.perf_counter()
            if args.which == 'shape_upsample':
                model.upsample(x, **kw)
            else:
                model(x, **kw)
            H.sync(args.device)
            total = time.perf_counter() - t0
            print(f'== run {r}: total {total:.2f}s  (input tokens {x.coords.shape[0]})')
            for k in sorted(T, key=T.get, reverse=True):
                print(f'  {k:22s} {T[k]:9.2f}s  calls={N[k]}')
            print(f'  {"other (unattributed)":22s} {total - sum(T.values()) + sum(v for k, v in T.items() if k.startswith("  ")):9.2f}s', flush=True)

        # step-by-step timing of one neighbor lookup on the largest real level
        c = captured['coords']
        def st(name, fn):
            for _ in range(2):
                H.sync(args.device); t0 = time.perf_counter(); y = fn(); H.sync(args.device)
            print(f'    {name:34s} {1000*(time.perf_counter()-t0):8.2f} ms', flush=True); return y
        print(f'== lookup breakdown, N={c.shape[0]}')
        tab = st('build', lambda: TO.VoxelTable(c))
        print(f'    bricks={tab.num_bricks} local_entries={tab.local.shape[0]} slot_entries={tab.slot.shape[0]}')
        b, x, y, z = st('coords -> columns', lambda: c.int().t().contiguous().unbind(0))
        cols = [b, x + 1, y, z]
        vol = tab.B ** tab.D
        inside = st('inside mask', lambda: ((cols[0] >= 0) & ((cols[1] >> 3) + 1 < tab.gdims[1]) & ((cols[2] >> 3) + 1 < tab.gdims[2]) & ((cols[3] >> 3) + 1 < tab.gdims[3])))
        bkey = st('brick key', lambda: tab._brick_key(cols))
        s_ = st('slot gather', lambda: tab.slot.index_select(0, bkey))
        lk = st('local key', lambda: s_ * vol + tab._local_key(cols))
        st('local gather', lambda: tab.local.index_select(0, lk))
        st('full lookup_cols', lambda: tab.lookup_cols(cols))
        st('sorted-idx local gather', lambda: tab.local.index_select(0, torch.sort(lk)[0]))
        st('feats gather [N,64] bf16', lambda: torch.randn(c.shape[0], 64, device=c.device, dtype=torch.bfloat16).index_select(0, torch.randint(0, c.shape[0], (c.shape[0],), device=c.device)))


if __name__ == '__main__':
    main()
