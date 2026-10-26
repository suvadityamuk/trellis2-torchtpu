import time, torch
dev='tpu'; N=4_000_000; T=1_800_000
tab=torch.arange(T, device=dev, dtype=torch.int32)
def st(name, idx):
    for _ in range(2):
        torch.accelerator.synchronize(); t0=time.perf_counter(); y=tab.index_select(0, idx); torch.accelerator.synchronize()
    print(f'{name:45s} {1000*(time.perf_counter()-t0):8.2f} ms', flush=True)
g=torch.Generator().manual_seed(0)
st('random (few dups)', torch.randint(0, T, (N,), generator=g).int().to(dev))
for d in [4, 16, 87, 1000]:
    u=N//d
    st(f'{u} distinct values, random order (x{d})', torch.randint(0, u, (N,), generator=g).int().mul(T//u).to(dev))
    st(f'{u} distinct values, sorted runs (x{d})', torch.arange(N).div(d, rounding_mode='floor').int().mul(T//u).clamp(max=T-1).to(dev))
st('all the same index', torch.zeros(N, dtype=torch.int32, device=dev))
