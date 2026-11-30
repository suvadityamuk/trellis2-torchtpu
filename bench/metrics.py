"""Numerical / geometric comparison metrics (CPU, numpy/scipy)."""
import numpy as np
import torch


def tensor_stats(out: torch.Tensor, ref: torch.Tensor) -> dict:
    o, r = out.double().flatten(), ref.double().flatten()
    diff = o - r
    return {
        'rel_l2': (diff.norm() / r.norm().clamp_min(1e-12)).item(),
        'max_abs': diff.abs().max().item(),
        'mean_abs': diff.abs().mean().item(),
        'cosine': torch.nn.functional.cosine_similarity(o, r, dim=0).item(),
    }


def _keys(coords: torch.Tensor) -> np.ndarray:
    c = coords.long().numpy()
    return np.ascontiguousarray(c).view([('', c.dtype)] * c.shape[1]).ravel()


def coord_iou(a: torch.Tensor, b: torch.Tensor) -> dict:
    ka, kb = _keys(a), _keys(b)
    inter = np.intersect1d(ka, kb).size
    union = np.union1d(ka, kb).size
    return {'iou': inter / max(union, 1), 'n_out': int(a.shape[0]), 'n_ref': int(b.shape[0])}


def sparse_feats_on_common(out_c, out_f, ref_c, ref_f) -> dict:
    """Compare features of two sparse tensors on their common coordinates."""
    ko, kr = _keys(out_c), _keys(ref_c)
    common, io, ir = np.intersect1d(ko, kr, return_indices=True)
    res = coord_iou(out_c, ref_c)
    if common.size:
        res.update(tensor_stats(out_f[torch.from_numpy(io)], ref_f[torch.from_numpy(ir)]))
    return res


def sample_surface(v: np.ndarray, f: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    idx = rng.choice(len(f), size=n, p=area / area.sum())
    u, w = rng.random(n), rng.random(n)
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    t = tri[idx]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + w[:, None] * (t[:, 2] - t[:, 0])


def mesh_distance(v1, f1, v2, f2, n: int = 200_000, thresholds=(0.001, 0.002, 0.005), voxel: float = 1 / 1024) -> dict:
    """
    Geometric agreement of two meshes (units: the [-0.5, 0.5]^3 cube; one voxel at 1024^3 = ~0.001).
    - vertex_nn_*: distance from each vertex to the nearest vertex of the other mesh (in voxels).
      Extracted meshes have one vertex per voxel, so this directly measures vertex displacement.
    - chamfer_l1 / fscore: surface samples of one mesh vs the *vertices* of the other (dense, ~1 per
      voxel), so the sampling noise floor is ~half a voxel; 'self_chamfer_l1' measures that floor
      (mesh 2's samples vs its own vertices).
    """
    from scipy.spatial import cKDTree
    v1, v2 = np.asarray(v1, np.float32), np.asarray(v2, np.float32)
    t1, t2 = cKDTree(v1), cKDTree(v2)
    rng = np.random.default_rng(0)
    s1 = v1[rng.choice(len(v1), size=min(n, len(v1)), replace=False)]
    s2 = v2[rng.choice(len(v2), size=min(n, len(v2)), replace=False)]
    dv12, _ = t2.query(s1, workers=-1)
    dv21, _ = t1.query(s2, workers=-1)
    p1, p2 = sample_surface(v1, np.asarray(f1), n), sample_surface(v2, np.asarray(f2), n)
    d12, _ = t2.query(p1, workers=-1)
    d21, _ = t1.query(p2, workers=-1)
    dself, _ = t2.query(p2, workers=-1)
    res = {
        'vertex_nn_mean_vox': 0.5 * (dv12.mean() + dv21.mean()) / voxel,
        'vertex_nn_p99_vox': max(np.percentile(dv12, 99), np.percentile(dv21, 99)) / voxel,
        'vertex_exact_frac': 0.5 * ((dv12 < 1e-6).mean() + (dv21 < 1e-6).mean()),
        'chamfer_l1': 0.5 * (d12.mean() + d21.mean()), 'self_chamfer_l1': dself.mean(),
        'hausdorff_95': max(np.percentile(d12, 95), np.percentile(d21, 95)),
        'n_vertices': [len(v1), len(v2)], 'n_faces': [len(f1), len(f2)],
    }
    for t in thresholds:
        p, r = (d12 < t).mean(), (d21 < t).mean()
        res[f'fscore@{t}'] = 2 * p * r / max(p + r, 1e-12)
    return res


def final_asset(mesh, reference, *, hole_filling=False):
    """Match CUDA hole-filling policy when comparing outputs on the 1024 grid."""
    ref_mesh = (reference['final_mesh'] if hole_filling
                else reference['shape_decode']['out'][0][0])
    ref_tex = reference['final_tex']

    def host_rows(t):
        # A flat transfer avoids TPU lane padding on narrow multi-million-row tensors.
        return t.detach().reshape(-1).cpu().reshape(t.shape)

    return {
        'geometry': mesh_distance(host_rows(mesh.vertices).numpy(), host_rows(mesh.faces).numpy(),
                                  ref_mesh['vertices'].numpy(), ref_mesh['faces'].numpy()),
        'texture': sparse_feats_on_common(host_rows(mesh.coords), host_rows(mesh.attrs).float(),
                                          ref_tex['coords'], ref_tex['attrs'].float()),
    }
