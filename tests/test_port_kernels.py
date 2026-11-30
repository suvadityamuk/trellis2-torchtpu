"""
Device-agnostic unit tests for the pure-PyTorch replacements in port/trellis2.
Run on CPU (locally), CUDA (HF job) or TPU:  DEVICE=tpu python -m pytest tests/test_port_kernels.py
"""
import os, sys
os.environ.setdefault('SPARSE_CONV_BACKEND', 'torch')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
# small chunks so the fixed-size chunked code paths (used for multi-million-voxel decodes) are exercised
os.environ.setdefault('TRELLIS_ROW_CHUNK', '1000')
os.environ.setdefault('TORCH_CONV_CHUNK', '1000')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'port'))
import torch
import torch.nn.functional as F
import pytest

DEVICE = os.environ.get('DEVICE', 'cpu')
# TPU defaults fp32 matmuls to a single bf16 pass; these tests check exact semantics.
torch.set_float32_matmul_precision('highest')


def random_voxels(B=2, R=24, p=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    occ = torch.rand(B, R, R, R, generator=g) < p
    return torch.argwhere(occ).int()          # [N, 4] (b, x, y, z), batch-contiguous


def test_conv_matches_dense_conv3d():
    from trellis2.modules.sparse.conv.conv_torch import build_neighbor_map, submanifold_conv3d
    coords = random_voxels()
    N, Ci, Co, R = coords.shape[0], 16, 8, 24
    feats = torch.randn(N, Ci, dtype=torch.float64)
    w = torch.randn(Co, 3, 3, 3, Ci, dtype=torch.float64)   # flex_gemm layout (Co, Kx, Ky, Kz, Ci)
    b = torch.randn(Co, dtype=torch.float64)
    # dense reference: zero-filled grid, cross-correlation, sampled at active sites
    grid = torch.zeros(2, Ci, R, R, R, dtype=torch.float64)
    c = coords.long()
    grid[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]] = feats
    ref = F.conv3d(grid, w.permute(0, 4, 1, 2, 3), b, padding=1)[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]]
    nbr = build_neighbor_map(coords.to(DEVICE), (3, 3, 3), (1, 1, 1))   # [K, N]
    for algo in ['loop', 'im2col']:
        import trellis2.modules.sparse.conv.conv_torch as ct
        ct.TORCH_CONV_ALGO = algo
        out = submanifold_conv3d(feats.float().to(DEVICE), nbr, w.float().to(DEVICE), b.float().to(DEVICE)).cpu().double()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3), (algo, (out - ref).abs().max())


def test_rope_real_matches_complex():
    from trellis2.modules.attention.rope import RotaryPositionEmbedder
    torch.manual_seed(0)
    pe = RotaryPositionEmbedder(128, 3)
    idx = torch.randint(0, 64, (500, 3)).float()
    phases = pe(idx)                                   # [L, 64, 2]
    x = torch.randn(2, 500, 12, 128)
    # upstream complex formulation (with padding to head_dim/2)
    ang = torch.outer(idx.reshape(-1), pe.freqs).reshape(500, -1)
    ang = torch.cat([ang, torch.zeros(500, 64 - ang.shape[1])], dim=-1)
    ph_c = torch.polar(torch.ones_like(ang), ang)
    ref = torch.view_as_real(torch.view_as_complex(x.reshape(2, 500, 12, 64, 2)) * ph_c.unsqueeze(-2)).reshape(x.shape)
    out = RotaryPositionEmbedder.apply_rotary_embedding(x.to(DEVICE), phases.to(DEVICE)).cpu()
    assert torch.allclose(out, ref, atol=1e-4)


def test_varlen_sdpa_matches_block_diagonal():
    from trellis2.modules.sparse.attention.full_attn import _varlen_sdpa
    torch.manual_seed(0)
    ql, kl = [37, 100, 5], [50, 9, 64]
    q, k, v = torch.randn(sum(ql), 4, 32), torch.randn(sum(kl), 4, 32), torch.randn(sum(kl), 4, 32)
    mask = torch.zeros(sum(ql), sum(kl), dtype=torch.bool)
    qs = ks = 0
    for a, c in zip(ql, kl):
        mask[qs:qs + a, ks:ks + c] = True; qs += a; ks += c
    ref = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask).transpose(0, 1)
    out = _varlen_sdpa(q.to(DEVICE), k.to(DEVICE), v.to(DEVICE), ql, kl).cpu()
    assert torch.allclose(out, ref, atol=1e-4)


def test_fdg_mesh_lookup_matches_dict():
    from trellis2.utils.fdg_mesh import _lookup
    coords = random_voxels(B=1, R=16)[:, 1:]
    grid = torch.tensor([16, 16, 16], dtype=torch.int32)
    q = torch.randint(-1, 18, (4000, 3)).int()
    table = {tuple(c): i for i, c in enumerate(coords.tolist())}
    ref = torch.tensor([table.get(tuple(x), -1) if all(0 <= t < 16 for t in x) else -1 for x in q.tolist()])
    out = _lookup(coords.to(DEVICE), q.to(DEVICE), grid).cpu()
    assert torch.equal(out, ref)


def test_fdg_mesh_end_to_end_small():
    from trellis2.utils.fdg_mesh import flexible_dual_grid_to_mesh
    coords = random_voxels(B=1, R=16, p=0.3)[:, 1:]
    N = coords.shape[0]
    torch.manual_seed(0)
    v, f = flexible_dual_grid_to_mesh(coords.to(DEVICE), torch.rand(N, 3).to(DEVICE), (torch.rand(N, 3) > 0.5).to(DEVICE),
                                      torch.rand(N, 1).to(DEVICE), aabb=[[-0.5] * 3, [0.5] * 3], grid_size=16)
    assert v.shape == (N, 3) and f.shape[1] == 3 and f.shape[0] > 0 and int(f.max()) < N


def test_unique_rows_matches_unique_dim():
    from trellis2.utils.tensor_ops import unique_rows
    c = torch.randint(0, 9, (5000, 4)).int()
    assert torch.equal(unique_rows(c.to(DEVICE)).cpu(), c.unique(dim=0))


def test_channel2spatial_matches_upstream_formulation():
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.sparse.spatial.spatial2channel import SparseChannel2Spatial
    torch.manual_seed(0)
    coords = random_voxels(B=1, R=20, p=0.2)
    N = coords.shape[0]
    feats = torch.randn(N, 8 * 5)
    sub = torch.rand(N, 8) > 0.6
    out = SparseChannel2Spatial(2)(SparseTensor(feats.to(DEVICE), coords.to(DEVICE)),
                                   SparseTensor(sub.to(DEVICE), coords.to(DEVICE)))
    # upstream reference (repeat_interleave formulation)
    N_leaf = sub.sum(-1); subidx = sub.nonzero()[:, -1]
    nc = coords.clone(); nc[:, 1:] *= 2
    nc = torch.repeat_interleave(nc, N_leaf, dim=0)
    for i in range(3):
        nc[:, i + 1] += subidx // 2 ** i % 2
    idx = torch.repeat_interleave(torch.arange(N), N_leaf)
    ref = feats.reshape(N * 8, -1)[idx * 8 + subidx]
    assert torch.equal(out.coords.cpu(), nc)
    assert torch.allclose(out.feats.cpu(), ref)


def test_voxel_table_matches_dict():
    from trellis2.utils.tensor_ops import VoxelTable
    c = random_voxels(B=2, R=30, p=0.1)
    t = VoxelTable(c.to(DEVICE))
    q = torch.cat([torch.randint(-1, 3, (5000, 1)), torch.randint(-10, 40, (5000, 3))], 1).int()
    d = {tuple(r): i for i, r in enumerate(c.tolist())}
    ref = torch.tensor([d.get(tuple(r), len(c)) for r in q.tolist()])
    assert torch.equal(t.lookup(q.to(DEVICE)).cpu().long(), ref)


def _fdg_reference(coords, dual_vertices, intersected, split_weight, grid=16):
    """Direct transcription of o_voxel.flexible_dual_grid_to_mesh (train=False) with a dict hashmap."""
    offs = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                         [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                         [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], dtype=torch.int)
    N = coords.shape[0]
    table = {tuple(c): i for i, c in enumerate(coords.tolist())}
    conn = (coords.reshape(N, 1, 1, 3) + offs.unsqueeze(0))[intersected]
    M = conn.shape[0]
    ids = torch.tensor([table.get(tuple(c), -1) if all(0 <= t < grid for t in c) else -1
                        for c in conn.reshape(-1, 3).tolist()]).reshape(M, 4)
    quads = ids[(ids >= 0).all(1)]
    vs = 1.0 / grid
    verts = (coords.float() + dual_vertices) * vs + torch.tensor([-0.5, -0.5, -0.5])
    sw = split_weight[quads]
    s1, s2 = torch.tensor([0, 1, 2, 0, 2, 3]), torch.tensor([0, 1, 3, 3, 1, 2])
    tris = torch.where(sw[:, 0] * sw[:, 2] > sw[:, 1] * sw[:, 3], quads[:, s1], quads[:, s2]).reshape(-1, 3)
    return verts, tris


def test_fdg_mesh_matches_upstream_algorithm():
    from trellis2.utils.fdg_mesh import flexible_dual_grid_to_mesh
    torch.manual_seed(0)
    coords = random_voxels(B=1, R=16, p=0.35)[:, 1:].contiguous()
    N = coords.shape[0]
    dv, inter, sw = torch.rand(N, 3), torch.rand(N, 3) > 0.5, torch.rand(N, 1)
    rv, rf = _fdg_reference(coords, dv, inter, sw)
    v, f = flexible_dual_grid_to_mesh(coords.to(DEVICE), dv.to(DEVICE), inter.to(DEVICE), sw.to(DEVICE),
                                      aabb=[[-0.5] * 3, [0.5] * 3], grid_size=16)
    assert torch.allclose(v.cpu(), rv, atol=1e-6)
    assert torch.equal(f.cpu().long(), rf.long())


def test_query_padding_is_exact():
    import trellis2.modules.sparse.attention.full_attn as FA
    torch.manual_seed(0)
    q, k, v = torch.randn(1000, 4, 32), torch.randn(700, 4, 32), torch.randn(700, 4, 32)
    ref = FA._varlen_sdpa(q.to(DEVICE), k.to(DEVICE), v.to(DEVICE), [1000], [700]).cpu()
    FA.PAD_Q = 256
    try:
        out = FA._varlen_sdpa(q.to(DEVICE), k.to(DEVICE), v.to(DEVICE), [1000], [700]).cpu()
    finally:
        FA.PAD_Q = 0
    assert torch.allclose(out, ref, atol=1e-5)


def test_cfg_batching_matches_separate_passes():
    import trellis2.pipelines.samplers.classifier_free_guidance_mixin as M
    from trellis2.pipelines.samplers.flow_euler import FlowEulerCfgSampler
    from trellis2.modules.sparse import SparseTensor
    torch.manual_seed(0)

    class Toy(torch.nn.Module):   # per-sample conditioning, like the flow models
        def forward(self, x, t, cond):
            c = cond.mean(dim=1)                                  # [B, C]
            s = (t / 1000).view(-1, 1)                            # [B, 1]
            if hasattr(x, 'coords'):
                return x * (1 + s) + c[:, :x.feats.shape[1]]
            return x * (1 + s.view(-1, 1, 1)) + c[:, :x.shape[1], None]
    sampler, model = FlowEulerCfgSampler(sigma_min=1e-5), Toy()
    cond, neg = torch.randn(1, 7, 16).to(DEVICE), torch.zeros(1, 7, 16, device=DEVICE)
    dense = torch.randn(1, 8, 5).to(DEVICE)
    coords = torch.cat([torch.zeros(40, 1, dtype=torch.int32), torch.randint(0, 9, (40, 3)).int()], 1)
    sparse = SparseTensor(torch.randn(40, 8).to(DEVICE), coords.to(DEVICE))
    for x in [dense, sparse]:
        outs = []
        for flag in [False, True]:
            M.CFG_BATCH = flag
            p = sampler._inference_model(model, x, 0.7, cond, neg, guidance_strength=7.5, guidance_rescale=0.7)
            outs.append(p.feats if hasattr(p, 'feats') else p)
        M.CFG_BATCH = False
        assert torch.allclose(outs[0], outs[1], atol=1e-5)


def _small_decoders():
    from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    kw = dict(model_channels=[64, 32, 32, 16, 16], latent_channels=8, num_blocks=[1, 1, 1, 1, 0],
              block_type=['SparseConvNeXtBlock3d'] * 5, up_block_type=['SparseResBlockC2S3d'] * 4, block_args=[{}] * 5)
    torch.manual_seed(0)
    shape_dec = FlexiDualGridVaeDecoder(resolution=256, **kw).eval()
    tex_dec = SparseUnetVaeDecoder(out_channels=6, pred_subdiv=False, **kw).eval()
    for m in (shape_dec, tex_dec):          # fully random weights so every path (incl. zero-init ones) is active
        for p_ in m.parameters():
            p_.data = torch.randn_like(p_) * 0.2
    return shape_dec.to(DEVICE), tex_dec.to(DEVICE)


def test_bucketed_decoders_match_unbucketed():
    import trellis2.utils.bucketing as BK
    from trellis2.modules.sparse import SparseTensor
    shape_dec, tex_dec = _small_decoders()
    coords = random_voxels(B=1, R=16, p=0.12)
    g = torch.Generator().manual_seed(1)
    slat = SparseTensor(torch.randn(coords.shape[0], 8, generator=g).to(DEVICE), coords.to(DEVICE))
    tslat = SparseTensor(torch.randn(coords.shape[0], 8, generator=g).to(DEVICE), coords.to(DEVICE))
    outs = {}
    for flag in [False, True]:
        BK.ENABLED = flag
        try:
            with torch.no_grad():
                (meshes, subs) = shape_dec(slat, return_subs=True)
                up = shape_dec.upsample(slat, upsample_times=4)
                tex = tex_dec(tslat, guide_subs=subs)
        finally:
            BK.ENABLED = False
        outs[flag] = (meshes[0].vertices.cpu(), meshes[0].faces.cpu(), [s.coords.cpu() for s in subs], up.cpu(), tex.coords.cpu(), tex.feats.cpu())
    a, b = outs[False], outs[True]
    assert a[0].shape[0] > 0 and a[1].shape[0] > 0
    assert torch.allclose(a[0], b[0], atol=1e-5)
    assert torch.equal(a[1], b[1])
    assert all(torch.equal(x, y) for x, y in zip(a[2], b[2]))
    assert torch.equal(a[3], b[3]) and torch.equal(a[4], b[4])
    assert torch.allclose(a[5], b[5], atol=1e-4)


def test_flow_fast_path_matches_original(monkeypatch):
    import trellis2.models.flow_fast as FF
    from trellis2.models.structured_latent_flow import SLatFlowModel
    from trellis2.modules.sparse import SparseTensor
    torch.manual_seed(0)
    m = SLatFlowModel(resolution=16, in_channels=8, model_channels=96, cond_channels=32, out_channels=8, num_blocks=2,
                      num_heads=3, mlp_ratio=2.0, pe_mode='rope', share_mod=True, qk_rms_norm=True,
                      qk_rms_norm_cross=True, initialization='scaled').eval().to(DEVICE)
    for p_ in m.parameters():
        p_.data = torch.randn_like(p_) * 0.1
    # Consecutive assets may get the same Python object ID after the first is released.
    monkeypatch.setattr(FF, 'id', lambda _: 42, raising=False)
    for B, seed in [(1, 0), (1, 1), (2, 0)]:
        c = random_voxels(B=1, R=12, p=0.2)
        if seed:
            # Keep token count and feature ordering, vary only spatial positions.
            c = c[torch.randperm(len(c), generator=torch.Generator().manual_seed(seed))]
        coords = torch.cat([torch.cat([torch.full_like(c[:, :1], b), c[:, 1:]], 1) for b in range(B)]).to(DEVICE)
        x = SparseTensor(torch.randn(coords.shape[0], 8).to(DEVICE), coords)
        t = torch.tensor([300.0, 700.0][:B], device=DEVICE)
        cond = torch.randn(B, 7, 32, device=DEVICE)
        with torch.no_grad():
            FF.FAST = False
            ref = m(x, t, cond).feats.cpu()
            FF.FAST = True
            out = m(x, t, cond).feats.cpu()
            FF.FAST = False
        assert torch.allclose(out, ref, atol=1e-4), (B, (out - ref).abs().max())


def test_decoder_keeps_two_assets_separate(monkeypatch):
    from trellis2.utils import bucketing as BK
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    decoder, texture = _small_decoders()
    coords = torch.tensor([[0, 2, 1, 2], [0, 2, 2, 2], [1, 2, 1, 2], [1, 2, 2, 2]], dtype=torch.int32)
    latent = SparseTensor(torch.randn(4, 8).to(DEVICE), coords.to(DEVICE))
    pipe = Trellis2ImageTo3DPipeline()
    pipe.models = {'shape_slat_decoder': decoder, 'tex_slat_decoder': texture}
    pipe.low_vram = False
    pipe.pbr_attr_layout = {}
    # This focused public decode test can run on CUDA hosts without CuMesh.
    if DEVICE.startswith('cuda'):
        pipe.fill_holes = False
    monkeypatch.setattr(BK, 'ENABLED', False)
    reference = pipe.decode_latent(latent, latent, 256)
    monkeypatch.setattr(BK, 'ENABLED', True)
    actual = pipe.decode_latent(latent, latent, 256)
    assert len(actual) == len(reference) == 2
    for a, b in zip(actual, reference):
        assert torch.equal(a.faces.cpu(), b.faces.cpu())
        assert torch.equal(a.coords.cpu(), b.coords.cpu())
        torch.testing.assert_close(a.vertices.cpu(), b.vertices.cpu())
        torch.testing.assert_close(a.attrs.cpu(), b.attrs.cpu())


def test_guidance_cache_follows_coordinates(monkeypatch):
    import trellis2.pipelines.samplers.classifier_free_guidance_mixin as guidance
    # Simulate immediate Python object-ID reuse across consecutive equal-length inputs.
    monkeypatch.setattr(guidance, 'id', lambda _: 42, raising=False)
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.samplers.flow_euler import FlowEulerCfgSampler

    class CoordinateModel(torch.nn.Module):
        def forward(self, x, t, cond):
            return x.replace(x.coords[:, 1:2].float())

    sampler = FlowEulerCfgSampler(sigma_min=1e-5)
    model = CoordinateModel()
    cond = torch.ones(1, 1, 1, device=DEVICE)
    coords = torch.tensor([[0, 1, 0, 1], [0, 2, 0, 1]], dtype=torch.int32, device=DEVICE)
    x = SparseTensor(torch.zeros(2, 1, device=DEVICE), coords)
    for i in range(5):
        moved = coords.clone()
        moved[:, 1] += i
        current = x.replace(x.feats, moved)
        pos, neg = sampler._batched_pos_neg(model, current, 0.5, cond, cond)
        for out in (pos, neg):
            assert torch.equal(out.feats.cpu(), moved[:, 1:2].float().cpu())
