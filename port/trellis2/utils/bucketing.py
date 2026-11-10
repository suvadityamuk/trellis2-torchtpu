"""
Shape bucketing for the sparse decoders (TPU optimization, opt-in with TRELLIS_BUCKET=1).

TorchTPU compiles one XLA program per op per input shape. The sparse decoders' sizes (voxels per
level, occupied bricks, halo insertions, mesh selections) are data dependent, so every new asset
would compile hundreds of new programs. With bucketing, every such size is padded up to a value on
a fixed geometric grid, so different assets reuse the same compiled programs.

Padding voxels live in batch index `PAD_BATCH` (the real data is batch 0): they can never be a
neighbor of a real voxel, their subdivision is masked off, and they sit after all real rows, so
real outputs are exactly the unpadded ones followed by padding that is stripped at the end.
The number of real rows travels in the sparse tensor's spatial cache under 'n_real'.
"""
import math
import os
import torch

ENABLED = os.environ.get('TRELLIS_BUCKET', '0') == '1'
RATIO = float(os.environ.get('TRELLIS_BUCKET_RATIO', '1.25'))
MIN_BUCKET = 1024
PAD_BATCH = 1


def bucket(n: int) -> int:
    """Smallest grid value strictly greater than n (always leaves >= 1 padding row)."""
    b = MIN_BUCKET
    while b <= n:
        b = int(math.ceil(b * RATIO / 128) * 128)
    return b


def pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def n_real(x):
    return x.get_spatial_cache('n_real') if hasattr(x, 'get_spatial_cache') else None


def pad_sparse(x):
    """Pad a batch-0 SparseTensor to bucket(N) rows; padding = zero features at (PAD_BATCH, 0, 0, 0)."""
    from ..modules.sparse import SparseTensor
    n = x.feats.shape[0]
    B = bucket(n)
    feats = torch.cat([x.feats, x.feats.new_zeros(B - n, *x.feats.shape[1:])], dim=0)
    pc = x.coords.new_zeros(B - n, x.coords.shape[1])
    pc[:, 0] = PAD_BATCH
    out = SparseTensor(feats, torch.cat([x.coords, pc], dim=0), scale=x._scale)
    out.register_spatial_cache('n_real', n)
    return out


def strip(x, n=None):
    """Drop padding rows (keeps feats/coords of the first n rows)."""
    from ..modules.sparse import SparseTensor
    n = n_real(x) if n is None else n
    if n is None:
        return x
    return SparseTensor(x.feats[:n], x.coords[:n], scale=x._scale)


def pad_rows_to(t: torch.Tensor, rows: int, value=0) -> torch.Tensor:
    if t.shape[0] >= rows:
        return t
    return torch.cat([t, t.new_full((rows - t.shape[0], *t.shape[1:]), value)], dim=0)


def pad_index(idx: torch.Tensor, fill: int):
    """Pad a 1-D index tensor (e.g. a nonzero result) to bucket(len); returns (padded, real_len)."""
    n = idx.shape[0]
    return pad_rows_to(idx, bucket(n), fill), n


def static_nonzero(mask: torch.Tensor, fill: int):
    """
    1-D nonzero with a bucketed, static output length: returns (idx [bucket(count)], count).
    idx[:count] equals mask.nonzero()[:, 0]; the remaining entries are `fill`.
    torch.nonzero's exact-length output would flow into every downstream op and force large programs
    to recompile for each new asset; here only the scalar count crosses to the host. Implemented with a
    static-shape sort (fast on TPU), not a scatter with duplicate indices. `fill` must be static
    (e.g. derived from the bucketed size), never from the real count.
    """
    M = mask.shape[0]
    count = int(mask.sum())
    B = bucket(count)
    L = max(M, B)
    dt = torch.int32 if 2 * L < 2**31 else torch.long      # int32 keys: half the sort's memory
    ar = torch.arange(L, device=mask.device, dtype=dt)
    m = pad_rows_to(mask, L, False)
    keys = torch.where(m, ar, ar + L)
    s = torch.sort(keys)[0][:B]
    return torch.where(s < L, s, torch.full_like(s, fill)).long(), count


def static_nonzero_concat(masks, fill: int):
    """
    Static-length nonzero over the concatenation of several equal-length masks, compacted mask by mask
    (bounded sort size: one sort over 27 x 20M entries needed ~9 GB of program scratch). Returns indices
    into the concatenation; fill entries may appear between masks, so use only where order is irrelevant.
    """
    outs, n = [], masks[0].shape[0]
    for j, m in enumerate(masks):
        idx, c = static_nonzero(m, -1)
        outs.append(torch.where(idx >= 0, idx + j * n, torch.full_like(idx, fill)))
    return torch.cat(outs)


def real_mask(n: int, n_real) -> torch.Tensor:
    """Device bool mask of the first n_real rows out of n (n_real as a device scalar avoids baking it in)."""
    return torch.arange(n, device=n_real.device) < n_real
