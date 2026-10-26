"""Conv building blocks at TRELLIS decoder shapes on TPU."""
import time, sys, torch
dev = 'tpu'
def st(name, fn, n=3):
    for _ in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); torch.accelerator.synchronize()
    print(f'{name:70s} {1000*(time.perf_counter()-t0):9.1f} ms', flush=True); return y
for N, Ci, Co in [(3_700_000, 128, 512), (14_800_000, 64, 64)]:
    f = torch.randn(N, Ci, device=dev, dtype=torch.bfloat16)
    w = torch.randn(Co, Ci, device=dev, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    # neighbor-like index: mostly local (i + small offset), unique
    for C in [1 << 20, 1 << 22]:
        idx = (torch.arange(C) + 37).clamp(max=N - 1).int().to(dev)
        rnd = torch.randint(0, N, (C,), generator=g).int().to(dev)
        tag = f'N={N/1e6:.1f}M Ci={Ci} Co={Co} chunk={C>>20}M'
        st(f'{tag} gather local idx', lambda: f.index_select(0, idx))
        st(f'{tag} gather random idx', lambda: f.index_select(0, rnd))
        x = f[:C].contiguous()
        st(f'{tag} matmul [C,Ci]@[Ci,Co]', lambda: x @ w.t())
        y = torch.randn(C, Co, device=dev, dtype=torch.bfloat16)
        st(f'{tag} add [C,Co]', lambda: y + y)
        m = torch.ones(C, device=dev, dtype=torch.bool)
        st(f'{tag} mask-mul [C,Ci]', lambda: x * m.unsqueeze(-1).to(x.dtype))
    st(f'N={N/1e6:.1f}M full gather local idx (no chunk)', lambda: f.index_select(0, (torch.arange(N, device=dev, dtype=torch.int32) + 37).clamp(max=N - 1)))
    del f
