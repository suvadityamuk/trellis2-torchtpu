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
from ....utils.tensor_ops import row_chunks, NeighborTable


# 'loop': accumulate one kernel offset at a time (low memory).
# 'im2col': one big gather + a single GEMM per row chunk (fewer, larger ops).
TORCH_CONV_ALGO = os.environ.get('TORCH_CONV_ALGO', 'loop')
# Rows per chunk. On TPU a gather costs ~O(table size) regardless of rows gathered, so small
# chunks multiply the cost (1M-row chunks: 25.6 s vs 0.9 s unchunked for one conv at 14.8M
# voxels); chunking only exists as a memory bound for extreme inputs.
TORCH_CONV_CHUNK = int(os.environ.get('TORCH_CONV_CHUNK', 1 << 24))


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


# Opt-in: share neighbor maps between sparse tensors with identical coordinates (the texture decoder
# runs on exactly the shape decoder's coordinates at every level). Maps above SHARE_MAX_N voxels are
# not kept, to bound HBM. Cleared by clear_shared_neighbor_maps() after each decode.
SHARE_MAPS = os.environ.get('TRELLIS_SHARE_NEIGHBOR_MAPS', '0') == '1'
SHARE_MAX_N = int(os.environ.get('TRELLIS_SHARE_MAX_N', 8_000_000))
_SHARED = {}


def clear_shared_neighbor_maps():
    _SHARED.clear()


def _fingerprint(coords: torch.Tensor):
    c = coords.int()
    w = torch.tensor([1, 2654435761 & 0x7fffffff, 40503, 2246822519 & 0x7fffffff], dtype=torch.int32, device=c.device)
    return (c.shape[0], int(c.sum()), int((c * w).sum()))


def build_neighbor_map(coords: torch.Tensor, kernel_size, dilation):
    if SHARE_MAPS and coords.shape[0] <= SHARE_MAX_N:
        key = (_fingerprint(coords), tuple(kernel_size), tuple(dilation))
        hit = _SHARED.get(key)
        if hit is not None and torch.equal(hit[0], coords):
            return hit[1]
        out = _build_neighbor_map(coords, kernel_size, dilation)
        _SHARED[key] = (coords, out)
        return out
    return _build_neighbor_map(coords, kernel_size, dilation)


def _build_neighbor_map(coords: torch.Tensor, kernel_size, dilation):
    """
    Args:
        coords: [N, 4] int (batch, x, y, z)
    Returns:
        (idx, valid): [K, N] int32 / bool, one row per kernel offset in flex_gemm's kernel order.
        idx[k, i] is the row of voxel i's k-th neighbor; where that neighbor is missing, idx holds
        i itself and valid is False (the gathered row is zeroed). Pointing missing entries at a
        shared sentinel row would create long runs of equal gather indices, which are ~15x slower
        than unique indices on TPU.
    """
    assert tuple(kernel_size) == (3, 3, 3) and tuple(dilation) == (1, 1, 1), 'torch backend: 3x3x3, dilation 1'
    table = NeighborTable(coords)
    N = coords.shape[0]
    own = torch.arange(N, dtype=torch.int32, device=coords.device)
    offsets = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing='ij'), dim=-1).reshape(-1, 3).tolist()
    n = table.lookup_many(offsets)                             # [27, N], kernel order matches flex_gemm
    valid = n != N
    return torch.where(valid, n, own.unsqueeze(0)), valid


def _conv_rows(feats: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """idx/valid: [K, n] for n output voxels; w: [Co, K, Ci]."""
    Co, K, Ci = w.shape
    if TORCH_CONV_ALGO == 'im2col':
        cols = feats.index_select(0, idx.reshape(-1)).reshape(K, -1, Ci)                 # [K, n, Ci]
        cols = cols * valid.unsqueeze(-1).to(cols.dtype)
        return torch.einsum('knc,okc->no', cols, w)
    # Rows are selected with *device-tensor* indices: TorchTPU bakes Python-scalar indices into
    # compiled programs, so idx[k] / w[:, k] would compile 27 variants per shape for every new input.
    wk_all = w.permute(1, 2, 0).contiguous()                                 # [K, Ci, Co]
    validf = valid.to(feats.dtype)
    out = None
    for kt in _k_index(K, feats.device):
        g = feats.index_select(0, idx.index_select(0, kt).view(-1)) * validf.index_select(0, kt).view(-1, 1)
        y = g @ wk_all.index_select(0, kt).view(Ci, Co)
        out = y if out is None else out + y
    return out


_K_INDEX = {}


def _k_index(K, device):
    key = (K, str(device))
    if key not in _K_INDEX:
        _K_INDEX[key] = [torch.tensor([k], dtype=torch.int32, device=device) for k in range(K)]
    return _K_INDEX[key]


def submanifold_conv3d(feats: torch.Tensor, nbr, weight: torch.Tensor, bias=None) -> torch.Tensor:
    """
    Args:
        feats: [N, Ci]
        nbr: (idx, valid) neighbor map from `build_neighbor_map`
        weight: [Co, Kx, Ky, Kz, Ci]
    Rows are processed in fixed-size chunks (last one padded and masked), which bounds per-program
    memory and gives every chunk the same static shape (compile reuse on TPU).
    """
    idx, valid = nbr
    N, Ci = feats.shape
    Co = weight.shape[0]
    K = idx.shape[0]
    w = weight.reshape(Co, K, Ci)
    chunk = TORCH_CONV_CHUNK
    if N <= chunk:
        out = _conv_rows(feats, idx, valid, w)
    else:
        # contiguous slices: strided views of the [K, N] map trigger expensive relayouts on TPU
        out = torch.cat([_conv_rows(feats, _pad_cols(idx[:, s:e].contiguous(), chunk, 0),
                                    _pad_cols(valid[:, s:e].contiguous(), chunk, False), w)[:e - s]
                         for s, e in row_chunks(N, chunk)], dim=0)
    if bias is not None:
        out = out + bias
    return out


def _pad_cols(x: torch.Tensor, n: int, value) -> torch.Tensor:
    if x.shape[1] == n:
        return x
    return torch.cat([x, x.new_full((x.shape[0], n - x.shape[1]), value)], dim=1)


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
