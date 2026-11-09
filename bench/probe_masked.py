"""Clean retest: key-padding-masked SDPA on TPU (correctness with host read-back, speed vs unpadded)."""
import time, torch
import torch.nn.functional as F
dev = 'tpu'
def bench(fn, n=3):
    for _ in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); y.float().sum().item(); dt = time.perf_counter() - t0
    return y, dt
for T, P in [(7000, 8192), (20936, 22528), (47692, 49152)]:
    q, k, v = (torch.randn(1, 12, T, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    ref, t_ref = bench(lambda: F.scaled_dot_product_attention(q, k, v))
    pad = lambda x: torch.cat([x, x.new_zeros(1, 12, P - T, 128)], dim=2)
    qp, kp, vp = pad(q), pad(k), pad(v)
    valid = (torch.arange(P, device=dev) < T)
    for name, mask in [('bool [1,1,1,P]', valid.view(1, 1, 1, P)),
                       ('additive bf16 [1,1,1,P]', torch.where(valid, 0.0, -1e4).to(torch.bfloat16).view(1, 1, 1, P))]:
        try:
            out, t = bench(lambda: F.scaled_dot_product_attention(qp, kp, vp, attn_mask=mask))
            o = out[:, :, :T].float().cpu()
            err = (o - ref.float().cpu()).abs().max().item()
            print(f'T={T} pad={P} {name:24s} {t*1000:8.1f} ms (unpadded {t_ref*1000:7.1f} ms) max_err={err:.4f} nan={bool(torch.isnan(o).any())}', flush=True)
        except Exception as e:
            print(f'T={T} {name} FAIL {str(e).splitlines()[0][:160]}', flush=True)
