"""Attention throughput on TPU at TRELLIS.2 shapes: [1, 12, T, 128] bf16 self-attn, and cross-attn vs 4101 keys."""
import time, sys, torch
import torch.nn.functional as F
dev = 'tpu'
def bench(name, fn, flops, n=3):
    for i in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); float(y[0, 0, 0, 0]); dt = time.perf_counter() - t0
    print(f'{name:55s} {dt*1000:9.1f} ms  {flops/dt/1e12:7.1f} TFLOP/s', flush=True)
for T in [int(a) for a in sys.argv[1:]] or [47692, 49152, 20936, 20480]:
    q, k, v = (torch.randn(1, 12, T, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    fl = 4 * T * T * 128 * 12
    bench(f'sdpa self T={T}', lambda: F.scaled_dot_product_attention(q, k, v), fl)
    kc, vc = (torch.randn(1, 12, 4101, 128, device=dev, dtype=torch.bfloat16) for _ in range(2))
    bench(f'sdpa cross T={T} x 4101', lambda: F.scaled_dot_product_attention(q, kc, vc), 4 * T * 4101 * 128 * 12)
    if T % 2048 == 0:
        for blk in [512, 1024, 2048]:
            try:
                bench(f'splash self T={T} block={blk}', lambda: torch.tpu.ops.splash_sdpa(q, k, v, scale=128 ** -0.5, is_causal=False, block_q=blk, block_kv=blk), fl)
            except Exception as e:
                print(f'splash block={blk} FAIL {str(e).splitlines()[0][:150]}')
    x = torch.randn(T, 1536, device=dev, dtype=torch.bfloat16); w = torch.randn(1536 * 3, 1536, device=dev, dtype=torch.bfloat16)
    bench(f'linear qkv T={T}', lambda: (x @ w.t())[None, None], 2 * T * 1536 * 4608)
