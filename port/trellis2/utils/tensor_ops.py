"""Device-portable replacements for ops missing on some PyTorch backends (e.g. TorchTPU 0.2.0)."""
import os
import torch
from . import bucketing as BK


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


# Rows per chunk for very large gathers (memory bound only; see TORCH_CONV_CHUNK on why chunks are costly).
# 4M rows: a single 16M-row gather program reserves ~15 GB of scratch on TPU (failed at the largest
# assets); gather time depends mostly on the source table size, so smaller chunks cost little time.
ROW_CHUNK = int(os.environ.get('TRELLIS_ROW_CHUNK', 1 << 22))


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
        if BK.ENABLED:
            # static grid per decoder level: size from power-of-two extents, not data maxima
            self.g = [nb] + [((BK.pow2(int(c.max()) + 1) - 1) >> S) + 3 for c in (x, y, z)]
        assert self.g[0] * self.g[1] * self.g[2] * self.g[3] < 2**31
        key = lambda b_, x_, y_, z_: ((b_ * self.g[1] + x_) * self.g[2] + y_) * self.g[3] + z_
        bkey = key(b, bx, by, bz)

        # Work in brick-sorted voxel order: voxels of a brick are contiguous, so per-voxel brick
        # quantities can be expanded from per-brick values with scatter-at-run-start + cumsum
        # (gathers whose indices form runs of equal values are ~15x slower on TPU).
        sk, order = torch.sort(bkey)
        order = order.int()
        new = torch.ones_like(sk)
        new[1:] = (sk[1:] != sk[:-1]).int()
        s_sorted = torch.cumsum(new, 0, dtype=torch.int32) - 1                 # brick slot, sorted order
        self.num_bricks = int(s_sorted[-1]) + 1 if N else 0
        self.s = torch.empty_like(s_sorted)
        self.s.index_copy_(0, order.long(), s_sorted)                           # back to voxel order
        if BK.ENABLED:
            # bucketed brick count with a static-length run-start list: padded entries point at the
            # extra, discarded column N and repeat the last real brick (identical slot values, zero deltas)
            first, nb_real = BK.static_nonzero(new.bool(), N)
            self.num_bricks = BK.bucket(nb_real)
        else:
            first = new.nonzero()[:, 0]                                         # run starts (unique, sorted)
            nb_real = first.shape[0]
        brick_keys = sk.index_select(0, first.clamp(max=N - 1))                 # [bricks], sorted
        # dense brick-key -> slot table; unoccupied bricks map to a junk slot (never read)
        junk = self.num_bricks
        slot = torch.full((self.g[0] * self.g[1] * self.g[2] * self.g[3],), junk, dtype=torch.int32, device=dev)
        ar_b = torch.arange(first.shape[0], dtype=torch.int32, device=dev)
        slot_vals = torch.minimum(ar_b, new.sum(dtype=torch.int32) - 1)         # device-scalar clamp (not compiled in)
        slot.index_copy_(0, brick_keys.long(), slot_vals)

        vol = Hh ** 3
        # Layout: [occupied bricks | junk brick] * vol (the junk brick absorbs nothing and is never read).
        self.table = torch.full(((self.num_bricks + 1) * vol,), N, dtype=torch.int32, device=dev)
        lxs, lys, lzs = (t.index_select(0, order) for t in (self.lx, self.ly, self.lz))  # sorted order
        g1, g2, g3 = self.g[1], self.g[2], self.g[3]
        # voxel v appears in brick (own + e) at halo coordinate l - 8e + 1, valid only if in [0, 9].
        # Vectorized over the 27 offsets e (offsets are device tensors, not Python scalars: TorchTPU
        # compiles scalar constants into programs, so a Python loop over e would compile 27 programs
        # per level per new input). Processed in 3 slabs of 9 to bound memory. Valid entries (~1.95N
        # of 27N) are compacted with one nonzero and inserted with ONE scatter (scatter cost is per
        # update on TPU).
        E = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(27, 3).to(dev, torch.int32)
        delta = (E[:, 0] * g2 + E[:, 1]) * g3 + E[:, 2]                         # brick-key offset of brick + e
        nb_all = slot.index_select(0, (brick_keys.unsqueeze(0) + delta.unsqueeze(1)).reshape(-1)).view(27, -1)
        d_all = torch.cat([nb_all[:, :1], nb_all[:, 1:] - nb_all[:, :-1]], dim=1)   # per-brick slot deltas
        positions, masks = [], []
        for sl in range(3):
            e = E[sl * 9:(sl + 1) * 9]                                          # [9, 3]
            rx = lxs.unsqueeze(0) - B * e[:, :1] + 1                            # [9, N]
            ry = lys.unsqueeze(0) - B * e[:, 1:2] + 1
            rz = lzs.unsqueeze(0) - B * e[:, 2:3] + 1
            # expand per-brick slot -> per-voxel (brick-sorted order): scatter deltas at run starts, cumsum
            ts = torch.cumsum(torch.zeros(9, N + 1, dtype=torch.int32, device=dev).index_copy(1, first, d_all[sl * 9:(sl + 1) * 9]), 1, dtype=torch.int32)[:, :N]
            m = (rx >= 0) & (rx < Hh) & (ry >= 0) & (ry < Hh) & (rz >= 0) & (rz < Hh)
            positions.append((ts * vol + (rx * Hh + ry) * Hh + rz).reshape(-1))
            masks.append(m.reshape(-1))
        pos_all = torch.cat(positions)
        if BK.ENABLED:
            # static-length insertion list: padded entries write into the junk brick (never read)
            pos_all = torch.cat([pos_all, pos_all.new_full((1,), self.num_bricks * vol)])
            per_offset = [m for slab in masks for m in slab.view(-1, N).unbind(0)]     # 27 masks of N
            keep = BK.static_nonzero_concat(per_offset, pos_all.shape[0] - 1)
        else:
            keep = torch.cat(masks).nonzero()[:, 0]
        rows_sorted = order.index_select(0, (keep % N).int()) if N else order
        self.table.index_copy_(0, pos_all.index_select(0, keep).long(), rows_sorted)
        # the junk brick may have received writes; it is never read (lookups use each voxel's own brick)

    def lookup_many(self, offsets) -> torch.Tensor:
        """[len(offsets), N] row indices for each (dx, dy, dz) offset, with a single gather."""
        Hh = self.H
        base = self.s * Hh ** 3 + ((self.lx + 1) * Hh + (self.ly + 1)) * Hh + (self.lz + 1)
        o = torch.tensor(offsets, dtype=torch.int32, device=base.device)          # device tensor: one program
        K = len(offsets)
        slab = 9 if K % 9 == 0 else K
        # gather in slabs of 9 offsets: a single 27N-index gather needs >15 GB of program scratch at
        # ~20M voxels (the per-slab program is the same for every slab, so it compiles once)
        outs = []
        for s0 in range(0, K, slab):
            os_ = o[s0:s0 + slab]
            pos = base.unsqueeze(0) + ((os_[:, :1] * Hh + os_[:, 1:2]) * Hh + os_[:, 2:3])
            outs.append(self.table.index_select(0, pos.reshape(-1)).view(os_.shape[0], -1))
        return torch.cat(outs, dim=0)

    def lookup(self, dx: int, dy: int, dz: int, rows: torch.Tensor = None) -> torch.Tensor:
        """Row index of voxel + (dx, dy, dz) for every voxel (or for `rows`), N if absent."""
        assert max(abs(dx), abs(dy), abs(dz)) <= 1
        Hh = self.H
        s, lx, ly, lz = self.s, self.lx, self.ly, self.lz
        if rows is not None:
            s, lx, ly, lz = (t.index_select(0, rows) for t in (s, lx, ly, lz))
        pos = s * Hh ** 3 + ((lx + (1 + dx)) * Hh + (ly + (1 + dy))) * Hh + (lz + (1 + dz))
        return self.table.index_select(0, pos)


# Opt-in (TRELLIS_SHARE_NEIGHBOR_MAPS=1): share NeighborTables between tensors with identical
# coordinates. The texture decoder runs on exactly the shape decoder's coordinates at every level and
# mesh extraction on its final level, so each table is built once instead of up to three times.
# Tables are compact (~1000 int32 per occupied brick); cleared after each decode.
SHARE_TABLES = os.environ.get('TRELLIS_SHARE_NEIGHBOR_MAPS', '0') == '1'
_TABLES = {}


def clear_shared_tables():
    _TABLES.clear()


def _fingerprint(coords: torch.Tensor):
    c = coords.int()
    w = torch.tensor([1, 2654435761 & 0x7fffffff, 40503, 2246822519 & 0x7fffffff], dtype=torch.int32, device=c.device)
    return (tuple(c.shape), int(c.sum()), int((c * w).sum()))


def get_neighbor_table(coords: torch.Tensor) -> 'NeighborTable':
    """NeighborTable for [N, 4] (batch, x, y, z) coords, shared across identical coordinates when enabled."""
    if not SHARE_TABLES:
        return NeighborTable(coords)
    key = _fingerprint(coords)
    hit = _TABLES.get(key)
    if hit is not None and torch.equal(hit[0], coords.int()):
        return hit[1]
    t = NeighborTable(coords)
    _TABLES[key] = (coords.int(), t)
    return t
