import time, torch
import torch.nn.functional as F
dev = 'tpu'
def bench(name, fn, flops, n=3):
    for i in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); float(y[0, 0, 0, 0]); dt = time.perf_counter() - t0
    print(f'{name:60s} {dt*1000:9.1f} ms  {flops/dt/1e12:7.1f} TFLOP/s', flush=True); return y
for T in [47692, 20936, 11229, 5665]:
    q, k, v = (torch.randn(1, 12, T, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    fl = 4 * T * T * 128 * 12
    r = bench(f'self T={T}', lambda: F.scaled_dot_product_attention(q, k, v), fl)
    for m in [512, 2048]:
        P = (T + m - 1) // m * m
        qp = torch.cat([q, q.new_zeros(1, 12, P - T, 128)], 2)
        o = bench(f'self T={T} queries padded to {P} (keys exact)', lambda: F.scaled_dot_product_attention(qp, k, v)[:, :, :T], fl)
        print('   max err', (o.float() - r.float()).abs().max().item())
