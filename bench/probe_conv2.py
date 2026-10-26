import time, torch
dev = 'tpu'
def st(name, fn, n=3):
    for _ in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); torch.accelerator.synchronize()
    print(f'{name:60s} {1000*(time.perf_counter()-t0):9.1f} ms', flush=True); return y
g = torch.Generator().manual_seed(0)
C = 1 << 20
for N in [2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000]:
    for Ci, dt in [(64, torch.float16), (64, torch.bfloat16), (64, torch.float32)]:
        f = torch.randn(N, Ci, device=dev).to(dt)
        loc = (torch.arange(C) * (N // C)).int().to(dev)       # unique, spread over the table, sorted
        rnd = torch.randint(0, N, (C,), generator=g).int().to(dev)
        st(f'table N={N/1e6:4.0f}M Ci={Ci} {str(dt):15s} gather 1M sorted-spread', lambda: f.index_select(0, loc))
        st(f'table N={N/1e6:4.0f}M Ci={Ci} {str(dt):15s} gather 1M random', lambda: f.index_select(0, rnd))
        del f
