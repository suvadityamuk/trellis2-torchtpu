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


class VoxelTable:
    """
    Exact voxel -> row-index lookup built from dense tables only (no hashing, no binary search):
    a dense grid of BxBxB bricks maps a brick to a slot, and a dense B^3 table per occupied brick
    maps a local position to the voxel's row. Lookups are two gathers, which suits TPUs
    (vectorized binary search / searchsorted is ~100x slower there). Memory is
    O(grid / B^3 + occupied_bricks * B^3), i.e. proportional to the occupied surface.

    TPU notes: all integer math is int32 (no native int64 ALU), power-of-two bricks turn div/mod
    into shift/mask, and coordinates are handled as separate 1-D columns: an [N, 4] tensor's
    minor dim is padded to 128 lanes on TPU, making every op on it ~32x more expensive.

    coords: [N, 1 + D] int (batch, spatial...) with non-negative spatial coordinates.
    lookup(q) / lookup_cols(cols) return the row index for each query, or `missing` (default N)
    if absent. Out-of-grid queries are handled and return `missing`.
    """

    def __init__(self, coords: torch.Tensor, brick: int = 8):
        assert brick & (brick - 1) == 0, 'brick must be a power of two'
        self.B = brick
        self.shift = brick.bit_length() - 1
        cols = list(coords.int().t().contiguous().unbind(0))      # [1 + D] x [N]
        self.N = cols[0].shape[0]
        self.D = len(cols) - 1
        nb = int(cols[0].max()) + 1 if self.N else 1
        ext = [int(x.max()) + 1 if self.N else 1 for x in cols[1:]]
        # +1 brick of padding on each side so neighbor queries never fall outside the grid
        self.gdims = [nb] + [e // brick + 3 for e in ext]
        assert self._numel(self.gdims) < 2**31, 'brick grid too large for int32 keys'
        bkey = self._brick_key(cols)
        occ = torch.zeros(self._numel(self.gdims), dtype=torch.int32, device=coords.device)
        occ.index_fill_(0, bkey.long(), 1)                        # build-time only; needs int64
        slot = torch.cumsum(occ, 0, dtype=torch.int32) - 1
        self.num_bricks = int(occ.sum())
        # unoccupied bricks point at a dummy slot (index num_bricks) whose entries are all `missing`
        self.slot = torch.where(occ.bool(), slot, torch.full_like(slot, self.num_bricks))
        vol = brick ** self.D
        assert (self.num_bricks + 1) * vol < 2**31, 'too many occupied bricks for int32 keys'
        self.local = torch.full(((self.num_bricks + 1) * vol,), self.N, dtype=torch.int32, device=coords.device)
        self.local.index_copy_(0, (self.slot.index_select(0, bkey) * vol + self._local_key(cols)).long(),
                               torch.arange(self.N, dtype=torch.int32, device=coords.device))

    @staticmethod
    def _numel(dims):
        n = 1
        for d in dims:
            n *= d
        return n

    def _brick_key(self, cols):
        key = cols[0]
        for i in range(self.D):
            key = key * self.gdims[i + 1] + ((cols[i + 1] >> self.shift) + 1)
        return key

    def _local_key(self, cols):
        key = cols[1] & (self.B - 1)
        for i in range(1, self.D):
            key = (key << self.shift) | (cols[i + 1] & (self.B - 1))
        return key

    def lookup_cols(self, cols, missing: int = None) -> torch.Tensor:
        """cols: list of 1 + D int32 [M] tensors (batch, spatial...)."""
        vol = self.B ** self.D
        inside = (cols[0] >= 0) & (cols[0] < self.gdims[0])
        for i in range(self.D):
            bi = (cols[i + 1] >> self.shift) + 1
            inside &= (bi >= 0) & (bi < self.gdims[i + 1])
        bkey = torch.where(inside, self._brick_key(cols), torch.zeros_like(cols[0]))
        s = torch.where(inside, self.slot.index_select(0, bkey), torch.full_like(bkey, self.num_bricks))
        out = self.local.index_select(0, s * vol + self._local_key(cols))
        if missing is not None and missing != self.N:
            out = torch.where(out == self.N, torch.full_like(out, missing), out)
        return out

    def lookup(self, q: torch.Tensor, missing: int = None) -> torch.Tensor:
        """q: [M, 1 + D] int."""
        return self.lookup_cols(list(q.int().t().contiguous().unbind(0)), missing)


class NeighborTable:
    """
    Exact lookup of `voxel + offset` (each offset component in {-1, 0, 1}) -> row index, for all
    voxels of a sparse tensor. Designed around TPU gather behaviour:

    * Each occupied 8^3 brick owns a dense 10^3 table covering the brick plus a 1-voxel halo, so
      every neighbor of a voxel is found in the voxel's *own* brick table: one gather per offset,
      with unique and nearly sorted indices (the fast case on TPU).
    * A voxel's brick slot is computed once with sort + cumsum (no gather). Gathers whose indices
      come in runs of equal values -- e.g. "brick of each voxel" in coordinate order -- are
      ~15x slower than unique sorted gathers on TPU, so they are avoided on the hot path.
    * int32 math, power-of-two bricks (shift/mask), 1-D coordinate columns.

    Missing neighbors return N. Memory: ~(num_bricks) * 1000 * 4 bytes.
    """
    B, SHIFT, H = 8, 3, 10   # brick size, log2, halo table edge (B + 2)

    def __init__(self, coords: torch.Tensor):
        dev = coords.device
        b, x, y, z = coords.int().t().contiguous().unbind(0)
        self.N = N = b.shape[0]
        S, B, Hh = self.SHIFT, self.B, self.H
        self.lx, self.ly, self.lz = x & (B - 1), y & (B - 1), z & (B - 1)
        bx, by, bz = (x >> S) + 1, (y >> S) + 1, (z >> S) + 1           # +1: room for the -1 neighbor brick
        nb = int(b.max()) + 1
        self.g = [nb, int(bx.max()) + 2, int(by.max()) + 2, int(bz.max()) + 2]
        assert self.g[0] * self.g[1] * self.g[2] * self.g[3] < 2**31
        key = lambda b_, x_, y_, z_: ((b_ * self.g[1] + x_) * self.g[2] + y_) * self.g[3] + z_
        bkey = key(b, bx, by, bz)

        # slot of every voxel's brick via sort + cumsum (no run-heavy gather)
        sk, order = torch.sort(bkey)
        new = torch.ones_like(sk)
        new[1:] = (sk[1:] != sk[:-1]).int()
        s_sorted = torch.cumsum(new, 0, dtype=torch.int32) - 1
        self.num_bricks = int(s_sorted[-1]) + 1 if N else 0
        self.s = torch.empty_like(s_sorted)
        self.s.index_copy_(0, order, s_sorted)
        # dense brick-key -> slot table (only used at build time, for halo insertion)
        junk = self.num_bricks                                           # writes for unoccupied bricks land here
        slot = torch.full((self.g[0] * self.g[1] * self.g[2] * self.g[3],), junk, dtype=torch.int32, device=dev)
        first = new.nonzero()[:, 0]
        slot.index_copy_(0, sk.index_select(0, first).long(), s_sorted.index_select(0, first))

        vol = Hh ** 3
        self.table = torch.full(((self.num_bricks + 1) * vol,), N, dtype=torch.int32, device=dev)
        rows = torch.arange(N, dtype=torch.int32, device=dev)
        # voxel v appears in brick (own + e) at halo coordinate l - 8e + 1, valid only if in [0, 9]
        for ex in (-1, 0, 1):
            for ey in (-1, 0, 1):
                for ez in (-1, 0, 1):
                    rx, ry, rz = self.lx - B * ex + 1, self.ly - B * ey + 1, self.lz - B * ez + 1
                    if ex == ey == ez == 0:
                        pos = self.s * vol + (rx * Hh + ry) * Hh + rz
                        self.table.index_copy_(0, pos.long(), rows)
                        continue
                    m = (rx >= 0) & (rx < Hh) & (ry >= 0) & (ry < Hh) & (rz >= 0) & (rz < Hh)
                    sel = m.nonzero()[:, 0]
                    if sel.numel() == 0:
                        continue
                    tkey = key(b.index_select(0, sel), bx.index_select(0, sel) + ex,
                               by.index_select(0, sel) + ey, bz.index_select(0, sel) + ez)
                    ts = slot.index_select(0, tkey)
                    pos = ts * vol + (rx.index_select(0, sel) * Hh + ry.index_select(0, sel)) * Hh + rz.index_select(0, sel)
                    self.table.index_copy_(0, pos.long(), sel.int())
        # the junk brick may have received writes; it is never read (lookups use each voxel's own brick)

    def lookup(self, dx: int, dy: int, dz: int, rows: torch.Tensor = None) -> torch.Tensor:
        """Row index of voxel + (dx, dy, dz) for every voxel (or for `rows`), N if absent."""
        assert max(abs(dx), abs(dy), abs(dz)) <= 1
        Hh = self.H
        s, lx, ly, lz = self.s, self.lx, self.ly, self.lz
        if rows is not None:
            s, lx, ly, lz = (t.index_select(0, rows) for t in (s, lx, ly, lz))
        pos = s * Hh ** 3 + ((lx + (1 + dx)) * Hh + (ly + (1 + dy))) * Hh + (lz + (1 + dz))
        return self.table.index_select(0, pos)
