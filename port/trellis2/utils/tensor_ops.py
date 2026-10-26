"""Device-portable replacements for ops missing on some PyTorch backends (e.g. TorchTPU 0.2.0)."""
import os
import torch


def unique_rows(coords: torch.Tensor) -> torch.Tensor:
    """
    Same result as `coords.unique(dim=0)` for non-negative integer coordinates
    (lexicographically sorted unique rows), via a 1-D unique on row-major linearized keys.
    `aten::unique_dim` is not implemented on TPU.
    """
    c = coords.long()
    ext = (c.max(0).values + 1).tolist()
    key = c[:, 0]
    for i in range(1, c.shape[1]):
        key = key * ext[i] + c[:, i]
    key = torch.unique(key, sorted=True)
    out = []
    for i in range(c.shape[1] - 1, 0, -1):
        out.append(key % ext[i])
        key = key // ext[i]
    out.append(key)
    return torch.stack(out[::-1], dim=1).to(coords.dtype)


ROW_CHUNK = int(os.environ.get('TRELLIS_ROW_CHUNK', 1 << 20))


def row_chunks(n: int, chunk: int = None):
    """Yield (start, stop) covering range(n) in fixed-size chunks."""
    chunk = chunk or ROW_CHUNK
    for s in range(0, n, chunk):
        yield s, min(s + chunk, n)


def pad_rows(x: torch.Tensor, rows: int, value=0) -> torch.Tensor:
    """Pad dim 0 up to `rows` so every chunk has the same (static) shape -> one compiled program."""
    if x.shape[0] == rows:
        return x
    return torch.cat([x, x.new_full((rows - x.shape[0], *x.shape[1:]), value)], dim=0)


def chunked_index_select(src: torch.Tensor, idx: torch.Tensor, chunk: int = None) -> torch.Tensor:
    """src.index_select(0, idx) in fixed-size chunks (bounds per-program memory on TPU)."""
    chunk = chunk or ROW_CHUNK
    n = idx.shape[0]
    if n <= chunk:
        return src.index_select(0, idx)
    outs = []
    for s, e in row_chunks(n, chunk):
        outs.append(src.index_select(0, pad_rows(idx[s:e], chunk))[:e - s])
    return torch.cat(outs, dim=0)
