"""Device-portable replacements for ops missing on some PyTorch backends (e.g. TorchTPU 0.2.0)."""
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
