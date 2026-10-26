"""
Pure-PyTorch submanifold sparse convolution (device agnostic: CUDA, CPU, TPU).

Numerically mirrors flex_gemm's `sparse_submanifold_conv3d`:
  - weight layout (Co, Kx, Ky, Kz, Ci), kernel offsets enumerated with
    meshgrid(indexing='ij') over the (x, y, z) coordinate columns,
  - missing neighbors contribute zero.

The neighbor map is built once per coordinate set (sort + searchsorted, no hashmap)
and cached on the SparseTensor exactly like the flex_gemm backend caches its own.
The GEMM is done offset-by-offset (gather -> matmul -> accumulate) so peak memory
is O(N * max(Ci, Co)) instead of O(N * K * Ci) for an explicit im2col.
"""
import math
import os
import torch
import torch.nn as nn
from .. import SparseTensor
from ....utils.tensor_ops import row_chunks, pad_rows


# 'loop': accumulate one kernel offset at a time (low memory).
# 'im2col': one big gather + a single GEMM per row chunk (fewer, larger ops).
TORCH_CONV_ALGO = os.environ.get('TORCH_CONV_ALGO', 'loop')
TORCH_CONV_CHUNK = int(os.environ.get('TORCH_CONV_CHUNK', 1 << 20))


def sparse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    assert stride == 1 and (padding is None), 'torch backend only supports submanifold sparse convolution (stride=1, padding=None)'

    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size, ) * 3
    self.stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride, ) * 3
    self.dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation, ) * 3

    self.weight = nn.Parameter(torch.empty((out_channels, in_channels, *self.kernel_size)))
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)

    torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    # Same parameter layout as the flex_gemm backend so checkpoints load unchanged:
    # (Co, Ci, Kd, Kh, Kw) -> (Co, Kd, Kh, Kw, Ci)
    self.weight = nn.Parameter(self.weight.permute(0, 2, 3, 4, 1).contiguous())


def build_neighbor_map(coords: torch.Tensor, kernel_size, dilation) -> torch.Tensor:
    """
    Args:
        coords: [N, 4] int (batch, x, y, z)
    Returns:
        [N, K] int32 neighbor indices into coords; N (one past the end) marks a missing neighbor.
    Built one kernel offset at a time so peak memory stays O(N) (decoders reach millions of voxels).
    """
    device = coords.device
    N = coords.shape[0]
    c = coords.long()
    # Pad every spatial extent by the kernel radius so out-of-range neighbors
    # can never alias a valid key, then linearize.
    r = [(k // 2) * d for k, d in zip(kernel_size, dilation)]
    ext = (c[:, 1:].max(0).values + 1).tolist()
    W, H, D = [e + 2 * ri for e, ri in zip(ext, r)]
    base = ((c[:, 0] * W + (c[:, 1] + r[0])) * H + (c[:, 2] + r[1])) * D + (c[:, 3] + r[2])
    sorted_keys, order = torch.sort(base)
    order = order.int()
    missing = torch.full((N,), N, dtype=torch.int32, device=device)

    offsets = torch.stack(torch.meshgrid(
        *[torch.arange(-(k // 2) * d, k // 2 * d + 1, d) for k, d in zip(kernel_size, dilation)],
        indexing='ij'
    ), dim=-1).reshape(-1, 3).tolist()                       # kernel order matches flex_gemm
    cols = []
    for dx, dy, dz in offsets:
        q = base + (dx * H + dy) * D + dz                     # linearized key of coords + offset
        pos = torch.searchsorted(sorted_keys, q).clamp_(max=N - 1)
        cols.append(torch.where(sorted_keys[pos] == q, order[pos], missing))
    return torch.stack(cols, dim=1)


def _conv_rows(feats_pad: torch.Tensor, nbr: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    Co, K, Ci = w.shape
    if TORCH_CONV_ALGO == 'im2col':
        cols = feats_pad.index_select(0, nbr.reshape(-1)).reshape(-1, K * Ci)
        return cols @ w.reshape(Co, K * Ci).t()
    out = None
    for k in range(K):
        y = feats_pad.index_select(0, nbr[:, k]) @ w[:, k].t()
        out = y if out is None else out + y
    return out


def submanifold_conv3d(feats: torch.Tensor, nbr: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    """
    Args:
        feats: [N, Ci]
        nbr: [N, K] neighbor map from `build_neighbor_map`
        weight: [Co, Kx, Ky, Kz, Ci]
    Rows are processed in fixed-size chunks (last one padded with the "missing" index), which
    bounds per-program memory and gives every chunk the same static shape (compile reuse on TPU).
    """
    N, Ci = feats.shape
    Co = weight.shape[0]
    K = nbr.shape[1]
    w = weight.reshape(Co, K, Ci)
    feats_pad = torch.cat([feats, feats.new_zeros(1, Ci)], dim=0)                        # row N is zero
    chunk = TORCH_CONV_CHUNK
    if N <= chunk:
        out = _conv_rows(feats_pad, nbr, w)
    else:
        out = torch.cat([_conv_rows(feats_pad, pad_rows(nbr[s:e], chunk, N), w)[:e - s]
                         for s, e in row_chunks(N, chunk)], dim=0)
    if bias is not None:
        out = out + bias
    return out


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kd, Kh, Kw, Ci = self.weight.shape
    cache_key = f'SubMConv3d_torch_neighbor_cache_{Kw}x{Kh}x{Kd}_dilation{self.dilation}'
    nbr = x.get_spatial_cache(cache_key)
    if nbr is None:
        nbr = build_neighbor_map(x.coords, (Kd, Kh, Kw), self.dilation)
        x.register_spatial_cache(cache_key, nbr)
    out = submanifold_conv3d(x.feats, nbr, self.weight, self.bias)
    return x.replace(out)


def sparse_inverse_conv3d_init(self, *args, **kwargs):
    raise NotImplementedError('SparseInverseConv3d with torch backend is not implemented yet')


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError('SparseInverseConv3d with torch backend is not implemented yet')
