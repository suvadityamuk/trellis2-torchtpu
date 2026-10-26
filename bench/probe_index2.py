import time, sys, torch
dev = 'tpu'; N = int(sys.argv[1])
coords = torch.randint(0, 1024, (N, 3), device=dev, dtype=torch.int32)
off = torch.randint(0, 2, (1, 3, 4, 3), device=dev, dtype=torch.int32)
mask = torch.rand(N, 3, device=dev) > 0.5
q = torch.randint(0, N, (N, 4), device=dev, dtype=torch.int32)
split = torch.tensor([0, 1, 2, 0, 2, 3], device=dev)
v = torch.randn(N, 3, device=dev)
w = torch.rand(N, 1, device=dev)
def t(name, fn):
    torch.accelerator.synchronize()
    try:
        t0 = time.perf_counter(); y = fn(); s = float(y.float().sum().item()); dt = time.perf_counter() - t0
        print(f'{name:45s} ok  {dt*1000:9.1f} ms  peak={torch.accelerator.max_memory_allocated()/2**30:.2f}G', flush=True)
    except Exception as e:
        print(f'{name:45s} FAIL {str(e).splitlines()[0][:150]}', flush=True)
    torch.accelerator.reset_peak_memory_stats()
env = coords.reshape(N, 1, 1, 3) + off
t('env[mask] (N,3,4,3)[(N,3) bool]', lambda: env[mask])
t('q[:, split] (column index)', lambda: q[:, split])
t('q.index_select(1, split)', lambda: q.index_select(1, split))
t('v[q[:,1]] (row gather)', lambda: v[q[:, 1].long()])
t('w[q] (2-D index into (N,1))', lambda: w[q.long()])
t('w[:,0].index_select(0,q.flatten()).view', lambda: w[:, 0].index_select(0, q.flatten().long()).view(N, 4))
