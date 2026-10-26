import time, sys, torch
sys.path.insert(0, 'port')
from trellis2.utils.tensor_ops import VoxelTable
dev='tpu'; N=4_000_000
g=torch.Generator().manual_seed(0)
c=torch.unique(torch.randint(0, 512, (N, 3), generator=g) * torch.tensor([1, 1, 1]), dim=0)
c=torch.cat([torch.zeros_like(c[:, :1]), c], 1).int().to(dev)
def t(name, fn, n=3):
    for i in range(n):
        torch.accelerator.synchronize(); t0=time.perf_counter(); y=fn(); torch.accelerator.synchronize(); dt=time.perf_counter()-t0
    print(f'{name:30s} {dt*1000:8.1f} ms', flush=True); return y
tab=t('build', lambda: VoxelTable(c))
t('lookup x1', lambda: tab.lookup(c))
off=torch.tensor([0,1,0,0],device=dev,dtype=torch.int32)
t('lookup shifted', lambda: tab.lookup(c+off))
t('add only', lambda: c+off)
t('index_select 1-D int32', lambda: tab.local.index_select(0, c[:,1]*512+c[:,2]))
t('shift+mask', lambda: ((c[:,1]>>3)<<9) | (c[:,2]&7))
