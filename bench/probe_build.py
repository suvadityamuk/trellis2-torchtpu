import os, sys, time, torch
sys.path.insert(0, 'port')
dev = 'tpu'
def st(name, fn, n=2):
    for _ in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); torch.accelerator.synchronize()
    print(f'{name:50s} {1000*(time.perf_counter()-t0):9.1f} ms', flush=True); return y
# sphere shell at 1024^3 with ~15M voxels (TRELLIS final-level-like surface occupancy)
R, r0, th = 1024, 470, 5
g = torch.arange(R)
cs = []
for x0 in range(0, R, 64):
    x = g[x0:x0 + 64].view(-1, 1, 1).float(); y = g.view(1, -1, 1).float(); z = g.view(1, 1, -1).float()
    d = ((x - R / 2) ** 2 + (y - R / 2) ** 2 + (z - R / 2) ** 2).sqrt()
    c = torch.argwhere((d - r0).abs() < th / 2); c[:, 0] += x0; cs.append(c)
c = torch.cat(cs).int(); c = torch.cat([torch.zeros_like(c[:, :1]), c], 1).to(dev)
N = c.shape[0]; print('N', N)
from trellis2.utils.tensor_ops import NeighborTable
t = st('NeighborTable build total', lambda: NeighborTable(c))
print('bricks', t.num_bricks, 'table', t.table.shape[0])
b, x, y, z = c.t().contiguous().unbind(0)
bk = st('brick key', lambda: (((b * 130 + (x >> 3) + 1) * 130 + (y >> 3) + 1) * 130 + (z >> 3) + 1))
sk, order = st('sort N int32', lambda: torch.sort(bk))
new = torch.ones_like(sk); new[1:] = (sk[1:] != sk[:-1]).int()
st('cumsum N int32', lambda: torch.cumsum(new, 0, dtype=torch.int32))
st('nonzero N', lambda: new.nonzero())
pos = (torch.arange(N, device=dev, dtype=torch.int32) * 13) % t.table.shape[0]
st('index_copy_ N into table (spread)', lambda: t.table.clone().index_copy_(0, pos.long(), order.int()))
st('table.clone (baseline)', lambda: t.table.clone())
first = new.nonzero()[:, 0]
d = torch.ones(first.shape[0], dtype=torch.int32, device=dev)
st('zeros.index_copy(first, d) + cumsum', lambda: torch.cumsum(torch.zeros_like(sk).index_copy(0, first, d), 0, dtype=torch.int32))
st('lookup (one offset)', lambda: t.lookup(1, 0, -1))
