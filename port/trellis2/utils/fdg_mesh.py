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
from .tensor_ops import chunked_index_select as gather, row_chunks, pad_rows, ROW_CHUNK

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
    coords: [N, 3] int, queries: [M, 3] int. Large query sets are processed in fixed-size chunks.
    """
    W, H, D = [int(g) + 2 for g in grid_size.tolist()]   # +1 padding on each side -> no aliasing
    def lin(c):
        c = c.long() + 1
        return (c[:, 0] * H + c[:, 1]) * D + c[:, 2]
    sorted_keys, order = torch.sort(lin(coords))
    gs = grid_size.to(queries.device)
    def run(q):
        qk = lin(q)
        pos = torch.searchsorted(sorted_keys, qk).clamp_(max=sorted_keys.shape[0] - 1)
        found = (sorted_keys.index_select(0, pos) == qk) & ((q >= 0) & (q < gs)).all(dim=1)
        return torch.where(found, order.index_select(0, pos), torch.full_like(pos, -1))
    M = queries.shape[0]
    if M <= ROW_CHUNK:
        return run(queries)
    return torch.cat([run(pad_rows(queries[s:e], ROW_CHUNK))[:e - s] for s, e in row_chunks(M)], dim=0)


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
):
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

    N = dual_vertices.shape[0]
    offs = torch.tensor(_EDGE_NEIGHBOR_VOXEL_OFFSET, dtype=torch.int, device=device)      # (3, 4, 3)
    # Upstream: (coords[:, None, None] + offs)[intersected_flag]. A multi-dim boolean mask over
    # an (N, 3, 4, 3) tensor lowers very poorly on TPU (~50 s / >20 GB at 4M voxels), so select
    # (voxel, axis) pairs with a 1-D nonzero (same row-major order) and gather rows instead.
    sel = intersected_flag.reshape(-1).nonzero()[:, 0]
    vox, axis = sel // 3, sel % 3
    connected_voxel = gather(coords, vox)[:, None, :] + gather(offs, axis)  # (M, 4, 3)
    M = connected_voxel.shape[0]
    idx = _lookup(coords, connected_voxel.reshape(-1, 3), grid_size).reshape(M, 4)
    valid = (idx >= 0).all(dim=1)
    quad_indices = gather(idx, valid.nonzero()[:, 0]).int()                        # (L, 4)

    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
    split_1 = torch.tensor(_QUAD_SPLIT_1, dtype=torch.long, device=device)
    split_2 = torch.tensor(_QUAD_SPLIT_2, dtype=torch.long, device=device)
    if split_weight is None:
        def align(tris):
            v = mesh_vertices
            p = [gather(v, tris[:, j].long()) for j in range(4)]
            n0 = torch.cross(p[1] - p[0], p[2] - p[0], dim=-1)
            n1 = torch.cross(p[2] - p[1], p[3] - p[1], dim=-1)
            return (n0 * n1).sum(dim=1, keepdim=True).abs()
        t0 = quad_indices[:, split_1]
        t1 = quad_indices[:, split_2]
        mesh_triangles = torch.where(align(t0) > align(t1), t0, t1).reshape(-1, 3)
    else:
        sw = gather(split_weight.reshape(-1), quad_indices.reshape(-1).long()).reshape(-1, 4)
        mesh_triangles = torch.where(
            (sw[:, 0] * sw[:, 2] > sw[:, 1] * sw[:, 3])[:, None],
            quad_indices[:, split_1],
            quad_indices[:, split_2],
        ).reshape(-1, 3)
    return mesh_vertices, mesh_triangles
