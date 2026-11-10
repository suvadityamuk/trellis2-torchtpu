"""
Pure-PyTorch flexible-dual-grid -> mesh extraction (inference path).

Port of `o_voxel.convert.flexible_dual_grid_to_mesh`. The only native piece upstream is a
CUDA hashmap (insert voxel -> index, look up edge-neighbor voxels). It is replaced here by
sort + searchsorted over linearized voxel keys, which runs on any PyTorch device.
Out-of-range neighbors are invalid in both implementations (o_voxel bounds-checks lookups).

Set TRELLIS_MESH_BACKEND=o_voxel to call the original CUDA implementation instead
(used to validate this port on GPU).
"""
from typing import *
import os
import numpy as np
import torch
from . import bucketing as BK
from .tensor_ops import chunked_index_select as gather, row_chunks, pad_rows, ROW_CHUNK, VoxelTable, NeighborTable, get_neighbor_table

__all__ = ["flexible_dual_grid_to_mesh"]

MESH_BACKEND = os.environ.get('TRELLIS_MESH_BACKEND', 'torch')

_EDGE_NEIGHBOR_VOXEL_OFFSET = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
]
_QUAD_SPLIT_1 = [0, 1, 2, 0, 2, 3]
_QUAD_SPLIT_2 = [0, 1, 3, 3, 1, 2]


def _lookup(coords: torch.Tensor, queries: torch.Tensor, grid_size: torch.Tensor) -> torch.Tensor:
    """
    Index of each query voxel in `coords`, or -1 if absent / out of the grid.
    coords: [N, 3] int, queries: [M, 3] int. Replaces o_voxel's CUDA hashmap with a dense
    two-level voxel table (exact; out-of-grid queries can never match an in-grid voxel).
    """
    table = VoxelTable(torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1))
    q = torch.cat([torch.zeros_like(queries[:, :1]), queries], dim=1)
    return table.lookup(q, missing=-1).long()


@torch.no_grad()
def flexible_dual_grid_to_mesh(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    split_weight: Union[torch.Tensor, None],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    train: bool = False,
    batch: torch.Tensor = None,
    n_real: int = None,
):
    """
    batch / n_real (bucketed decoders): per-row batch index (padding rows in a separate batch, so they
    never neighbor real voxels) and the number of real rows; padding rows must not be intersected.
    Outputs contain real vertices only.
    """
    if MESH_BACKEND == 'o_voxel' or train:
        from o_voxel.convert import flexible_dual_grid_to_mesh as _ovoxel_impl
        return _ovoxel_impl(coords, dual_vertices, intersected_flag, split_weight,
                            aabb=aabb, voxel_size=voxel_size, grid_size=grid_size, train=train)

    device = coords.device
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=device)
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size] * 3
        voxel_size = torch.as_tensor(np.array(voxel_size), dtype=torch.float32, device=device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size] * 3
        grid_size = torch.as_tensor(np.array(grid_size), dtype=torch.int32, device=device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size

    # Column-wise (one 1-D tensor per axis) throughout: narrow [N, 3] / [M, 4] tensors have their
    # minor dim padded to 128 lanes on TPU, so row-major small-width math is ~30-40x more expensive.
    N = dual_vertices.shape[0]
    cx, cy, cz = coords.int().t().contiguous().unbind(0)
    bcol = torch.zeros_like(cx) if batch is None else batch.int()
    table = get_neighbor_table(torch.stack([bcol, cx, cy, cz], dim=1))   # shared with the decoder's final level

    # Upstream: connected = (coords[:, None, None] + offs)[intersected_flag] -> (M, 4, 3), then
    # hashmap lookups. Here: look up every (axis, corner) offset for all voxels (unique, sorted
    # gather indices -- the fast case on TPU), then pick the intersected (voxel, axis) pairs with a
    # 1-D nonzero over the flattened [N, 3] mask (same row-major order as upstream).
    bucketed = n_real is not None and BK.ENABLED
    if bucketed:
        # static-length selection; padded entries point at the last (padding) voxel and are masked below
        sel, M = BK.static_nonzero(intersected_flag.reshape(-1), (N - 1) * 3)
    else:
        sel = intersected_flag.reshape(-1).nonzero()[:, 0]
        M = sel.shape[0]
    offs = [tuple(_EDGE_NEIGHBOR_VOXEL_OFFSET[a][j]) for j in range(4) for a in range(3)]
    looked = table.lookup_many(offs).view(4, 3 * N)                                         # [corner, axis*N + v]
    sel_am = (sel % 3) * N + torch.div(sel, 3, rounding_mode='floor')                        # (v, a) -> a*N + v
    corner_idx = [gather(looked[j], sel_am) for j in range(4)]                               # [M] each
    valid = (corner_idx[0] != N) & (corner_idx[1] != N) & (corner_idx[2] != N) & (corner_idx[3] != N)
    if bucketed:
        valid = valid & BK.real_mask(sel.shape[0], torch.tensor(M, device=device))
        keep, L = BK.static_nonzero(valid, 0)          # padded quads are dropped from the output below
    else:
        keep = valid.nonzero()[:, 0]
        L = keep.shape[0]
    q = [gather(ci, keep).clamp(max=N - 1) for ci in corner_idx]   # clamp only affects padded entries                                              # 4 x (L,)

    vs = voxel_size.float()
    vx = (cx.float() + dual_vertices[:, 0]) * vs[0] + aabb[0, 0]
    vy = (cy.float() + dual_vertices[:, 1]) * vs[1] + aabb[0, 1]
    vz = (cz.float() + dual_vertices[:, 2]) * vs[2] + aabb[0, 2]
    mesh_vertices = torch.stack([vx, vy, vz], dim=1)
    # quad split 1: (0,1,2), (0,2,3); split 2: (0,1,3), (3,1,2)
    tri1 = [q[0], q[1], q[2], q[0], q[2], q[3]]
    tri2 = [q[0], q[1], q[3], q[3], q[1], q[2]]
    if split_weight is None:
        def P(i):
            return gather(vx, i), gather(vy, i), gather(vz, i)
        def cross(a, b):
            return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
        def sub(a, b):
            return a[0] - b[0], a[1] - b[1], a[2] - b[2]
        def align(t):   # upstream: |cross(t1-t0, t2-t0) . cross(t2-t1, t3-t1)| over the 6-tuple t
            p0, p1, p2, p3 = P(t[0]), P(t[1]), P(t[2]), P(t[3])
            n0 = cross(sub(p1, p0), sub(p2, p0))
            n1 = cross(sub(p2, p1), sub(p3, p1))
            return (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).abs()
        use1 = align(tri1) > align(tri2)
    else:
        sw = split_weight.reshape(-1).float()
        w = [gather(sw, qi) for qi in q]
        use1 = w[0] * w[2] > w[1] * w[3]
    faces = [torch.where(use1, a, b) for a, b in zip(tri1, tri2)]                          # 6 x (L,)
    mesh_triangles = torch.stack(faces, dim=1).reshape(-1, 3)
    if n_real is not None:
        mesh_vertices, mesh_triangles = mesh_vertices[:n_real], mesh_triangles[:2 * L]
    return mesh_vertices, mesh_triangles
