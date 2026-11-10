from typing import *
import torch
import torch.nn as nn
from ....utils.tensor_ops import chunked_index_select
from ....utils import bucketing as BK
from .. import SparseTensor


class SparseSpatial2Channel(nn.Module):
    """
    Downsample a sparse tensor by a factor of `factor`.
    Implemented as rearranging its features from spatial to channel.
    """
    def __init__(self, factor: int = 2):
        super(SparseSpatial2Channel, self).__init__()
        self.factor = factor

    def forward(self, x: SparseTensor) -> SparseTensor:
        DIM = x.coords.shape[-1] - 1
        cache = x.get_spatial_cache(f'spatial2channel_{self.factor}')
        if cache is None:
            coord = list(x.coords.unbind(dim=-1))
            for i in range(DIM):
                coord[i+1] = coord[i+1] // self.factor
            subidx = x.coords[:, 1:] % self.factor
            subidx = sum([subidx[..., i] * self.factor ** i for i in range(DIM)])

            MAX = [(s + self.factor - 1) // self.factor for s in x.spatial_shape]
            OFFSET = torch.cumprod(torch.tensor(MAX[::-1]), 0).tolist()[::-1] + [1]
            code = sum([c * o for c, o in zip(coord, OFFSET)])
            code, idx = code.unique(return_inverse=True)

            new_coords = torch.stack(
                [code // OFFSET[0]] +
                [(code // OFFSET[i+1]) % MAX[i] for i in range(DIM)],
                dim=-1
            )
        else:
            new_coords, idx, subidx = cache
            
        new_feats = torch.zeros(new_coords.shape[0] * self.factor ** DIM, x.feats.shape[1], device=x.feats.device, dtype=x.feats.dtype)
        new_feats[idx * self.factor ** DIM + subidx] = x.feats

        out = SparseTensor(new_feats.reshape(new_coords.shape[0], -1), new_coords, None if x._shape is None else torch.Size([x._shape[0], x._shape[1] * self.factor ** DIM]))
        out._scale = tuple([s * self.factor for s in x._scale])
        out._spatial_cache = x._spatial_cache
        
        if cache is None:
            x.register_spatial_cache(f'spatial2channel_{self.factor}', (new_coords, idx, subidx))
            out.register_spatial_cache(f'channel2spatial_{self.factor}', (x.coords, idx, subidx))
            out.register_spatial_cache(f'shape', torch.Size(MAX))
            if self.training:
                subdivision = torch.zeros((new_coords.shape[0], self.factor ** DIM), device=x.device, dtype=torch.bool)
                subdivision[idx, subidx] = True
                out.register_spatial_cache(f'subdivision', subdivision)
                
        return out


class SparseChannel2Spatial(nn.Module):
    """
    Upsample a sparse tensor by a factor of `factor`.
    Implemented as rearranging its features from channel to spatial.
    """
    def __init__(self, factor: int = 2):
        super(SparseChannel2Spatial, self).__init__()
        self.factor = factor

    def forward(self, x: SparseTensor, subdivision: Optional[SparseTensor] = None) -> SparseTensor:
        DIM = x.coords.shape[-1] - 1

        cache = x.get_spatial_cache(f'channel2spatial_{self.factor}')
        if cache is None:
            if subdivision is None:
                raise ValueError('Cache not found. Provide subdivision tensor or pair SparseChannel2Spatial with SparseSpatial2Channel.')
            else:
                sub = subdivision.feats         # [N, self.factor ** DIM]
                # Upstream: subidx = sub.nonzero()[:, -1] and parent rows via repeat_interleave(N_leaf).
                # A 1-D nonzero over the flattened mask yields the same (row-major) order and gives
                # parent/child directly; repeat_interleave and 2-D nonzero are very slow on TPU.
                nr = BK.n_real(x) if BK.ENABLED else None
                if nr is not None:
                    # bucketed decoder: padding rows never subdivide (real count as a device scalar, so it
                    # is not compiled into the program)
                    sub = sub & BK.real_mask(sub.shape[0], torch.tensor(nr, device=sub.device)).unsqueeze(1)
                    # static-length children list; padding entries are children of the last (padding) row
                    flat, n_children = BK.static_nonzero(sub.reshape(-1), (sub.shape[0] - 1) * self.factor ** DIM)
                else:
                    flat = sub.reshape(-1).nonzero()[:, 0]
                idx = torch.div(flat, self.factor ** DIM, rounding_mode='floor')
                subidx = flat - idx * self.factor ** DIM
                new_coords = chunked_index_select(x.coords, idx)
                new_coords = torch.cat([new_coords[:, :1], new_coords[:, 1:] * self.factor], dim=1)
                for i in range(DIM):
                    new_coords[:, i+1] += (subidx // self.factor ** i % self.factor).to(new_coords.dtype)
        else:
            new_coords, idx, subidx = cache

        x_feats = x.feats.reshape(x.feats.shape[0] * self.factor ** DIM, -1)
        # == x_feats[idx * f**DIM + subidx]; chunked row gather bounds per-program memory on TPU
        new_feats = chunked_index_select(x_feats, idx * self.factor ** DIM + subidx)
        out = SparseTensor(new_feats, new_coords, None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // self.factor ** DIM]))
        out._scale = tuple([s / self.factor for s in x._scale])
        if cache is not None:           # only keep cache when subdiv following it
            out._spatial_cache = x._spatial_cache
        elif BK.ENABLED and BK.n_real(x) is not None:
            out.register_spatial_cache('n_real', n_children)
        return out
