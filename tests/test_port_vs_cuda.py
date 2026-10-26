"""
Port kernels vs the original CUDA implementations used by upstream TRELLIS.2.
Runs only where flex_gemm / flash_attn / o_voxel are installed (the HF GPU job).
"""
import os, sys
os.environ.setdefault('SPARSE_CONV_BACKEND', 'torch')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
# small chunks so the fixed-size chunked code paths (used for multi-million-voxel decodes) are exercised
os.environ.setdefault('TRELLIS_ROW_CHUNK', '1000')
os.environ.setdefault('TORCH_CONV_CHUNK', '1000')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'port'))
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def surface_voxels(R=64, seed=0):
    """Shell of a sphere: similar sparsity pattern to TRELLIS structured latents."""
    g = torch.arange(R).float()
    x, y, z = torch.meshgrid(g, g, g, indexing='ij')
    d = ((x - R / 2) ** 2 + (y - R / 2) ** 2 + (z - R / 2) ** 2).sqrt()
    occ = (d - R / 3).abs() < 1.0
    c = torch.argwhere(occ).int()
    return torch.cat([torch.zeros_like(c[:, :1]), c], dim=1).contiguous()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_conv_vs_flex_gemm(dtype):
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    from trellis2.modules.sparse.conv.conv_torch import build_neighbor_map, submanifold_conv3d
    torch.manual_seed(0)
    coords = surface_voxels().cuda()
    N, Ci, Co = coords.shape[0], 64, 96
    feats = torch.randn(N, Ci, device='cuda', dtype=dtype)
    w = (torch.randn(Co, 3, 3, 3, Ci, device='cuda') * 0.05).to(dtype)
    b = torch.randn(Co, device='cuda', dtype=dtype)
    flex_gemm.ops.spconv.set_algorithm('masked_implicit_gemm_splitk')   # TRELLIS.2 default
    spatial = (coords[:, 1:].max(0).values + 1).tolist()
    ref, _ = sparse_submanifold_conv3d(feats, coords, torch.Size([1, Ci, *spatial]), w, b, None, (1, 1, 1))
    out = submanifold_conv3d(feats, build_neighbor_map(coords, (3, 3, 3), (1, 1, 1)), w, b)
    err = (out.float() - ref.float()).abs().max().item()
    scale = ref.float().abs().max().item()
    # flex_gemm's Triton kernels use TF32 for fp32 inputs (~1e-3 relative); a layout bug would be O(1)
    assert err / scale < (2e-3 if dtype == torch.float32 else 5e-3), (err, scale)


def test_sparse_attention_vs_flash_attn():
    import flash_attn
    from trellis2.modules.sparse.attention.full_attn import _varlen_sdpa
    torch.manual_seed(0)
    ql, kl = [3000, 1234], [1029, 1029]
    q = torch.randn(sum(ql), 12, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(sum(kl), 12, 128, device='cuda', dtype=torch.bfloat16)
    v = torch.randn(sum(kl), 12, 128, device='cuda', dtype=torch.bfloat16)
    cq = torch.tensor([0, ql[0], sum(ql)], device='cuda', dtype=torch.int32)
    ck = torch.tensor([0, kl[0], sum(kl)], device='cuda', dtype=torch.int32)
    ref = flash_attn.flash_attn_varlen_func(q, k, v, cq, ck, max(ql), max(kl))
    out = _varlen_sdpa(q, k, v, ql, kl)
    assert (out.float() - ref.float()).abs().max().item() < 2e-2


def test_mesh_extraction_vs_o_voxel():
    from o_voxel.convert import flexible_dual_grid_to_mesh as ref_fn
    from trellis2.utils.fdg_mesh import flexible_dual_grid_to_mesh
    torch.manual_seed(0)
    coords = surface_voxels(R=96)[:, 1:].contiguous().cuda()
    N = coords.shape[0]
    dv = torch.rand(N, 3, device='cuda')
    inter = torch.rand(N, 3, device='cuda') > 0.4
    sw = torch.rand(N, 1, device='cuda')
    kw = dict(aabb=[[-0.5] * 3, [0.5] * 3], grid_size=96, train=False)
    rv, rf = ref_fn(coords, dv, inter, sw, **kw)
    v, f = flexible_dual_grid_to_mesh(coords, dv, inter, sw, **kw)
    assert torch.allclose(v, rv)
    assert torch.equal(f.long(), rf.long())
