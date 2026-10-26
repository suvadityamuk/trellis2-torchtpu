"""Micro-probe: which indexing formulations scale on TorchTPU (memory/time)?"""
import time, sys, torch
dev = 'tpu'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000
x = torch.randn(N, 64, device=dev, dtype=torch.bfloat16)
k = torch.arange(N, device=dev, dtype=torch.int64)
idx = torch.randint(0, N, (N,), device=dev)
idx32 = idx.int()
mask = torch.rand(N, device=dev) > 0.5
def t(name, fn):
    torch.accelerator.synchronize()
    try:
        for i in range(2):
            t0 = time.perf_counter(); y = fn(); s = float(y.float().sum().item()); dt = time.perf_counter() - t0
        print(f'{name:38s} ok  {dt*1000:9.1f} ms  peak={torch.accelerator.max_memory_allocated()/2**30:.2f}G', flush=True)
    except Exception as e:
        print(f'{name:38s} FAIL {str(e).splitlines()[0][:120]}', flush=True)
    torch.accelerator.reset_peak_memory_stats()
t('x[idx] (aten.index, int64)', lambda: x[idx])
t('x[idx32] (aten.index, int32)', lambda: x[idx32])
t('x.index_select(0, idx)', lambda: x.index_select(0, idx))
t('x.index_select(0, idx32)', lambda: x.index_select(0, idx32))
t('torch.gather rows', lambda: torch.gather(x, 0, idx[:, None].expand(-1, 64)))
t('k[idx] 1-D int64', lambda: k[idx])
t('k.index_select(0, idx) 1-D', lambda: k.index_select(0, idx))
t('x[mask] (boolean)', lambda: x[mask])
t('x.index_select(0, mask.nonzero()[:,0])', lambda: x.index_select(0, mask.nonzero()[:, 0]))
t('searchsorted', lambda: torch.searchsorted(torch.sort(k)[0], idx))
t('sort int64', lambda: torch.sort(idx)[0])
