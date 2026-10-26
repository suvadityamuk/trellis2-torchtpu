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
    nbr = build_neighbor_map(coords.to(DEVICE), (3, 3, 3), (1, 1, 1))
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
