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
    coords: [N, 3] int, queries: [M, 3] int.
    """
    W, H, D = [int(g) + 2 for g in grid_size.tolist()]   # +1 padding on each side -> no aliasing
    def lin(c):
        c = c.long() + 1
        return (c[:, 0] * H + c[:, 1]) * D + c[:, 2]
    keys = lin(coords)
    sorted_keys, order = torch.sort(keys)
    qk = lin(queries)
    pos = torch.searchsorted(sorted_keys, qk).clamp_(max=keys.shape[0] - 1)
    gs = grid_size.to(queries.device)
    in_grid = ((queries >= 0) & (queries < gs)).all(dim=1)
    found = (sorted_keys[pos] == qk) & in_grid
    return torch.where(found, order[pos], torch.full_like(pos, -1))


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
    offs = torch.tensor(_EDGE_NEIGHBOR_VOXEL_OFFSET, dtype=torch.int, device=device).unsqueeze(0)
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + offs                       # (N, 3, 4, 3)
    connected_voxel = edge_neighbor_voxel[intersected_flag]                       # (M, 4, 3)
    M = connected_voxel.shape[0]
    idx = _lookup(coords, connected_voxel.reshape(-1, 3), grid_size).reshape(M, 4)
    valid = (idx >= 0).all(dim=1)
    quad_indices = idx[valid].int()                                               # (L, 4)

    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
    split_1 = torch.tensor(_QUAD_SPLIT_1, dtype=torch.long, device=device)
    split_2 = torch.tensor(_QUAD_SPLIT_2, dtype=torch.long, device=device)
    if split_weight is None:
        def align(tris):
            v = mesh_vertices
            n0 = torch.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]], dim=-1)
            n1 = torch.cross(v[tris[:, 2]] - v[tris[:, 1]], v[tris[:, 3]] - v[tris[:, 1]], dim=-1)
            return (n0 * n1).sum(dim=1, keepdim=True).abs()
        t0 = quad_indices[:, split_1]
        t1 = quad_indices[:, split_2]
        mesh_triangles = torch.where(align(t0) > align(t1), t0, t1).reshape(-1, 3)
    else:
        sw = split_weight[quad_indices]
        mesh_triangles = torch.where(
            sw[:, 0] * sw[:, 2] > sw[:, 1] * sw[:, 3],
            quad_indices[:, split_1],
            quad_indices[:, split_2],
        ).reshape(-1, 3)
    return mesh_vertices, mesh_triangles
