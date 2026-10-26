import time, torch
import torch.nn.functional as F
dev = 'tpu'
def bench(name, fn, flops, n=3):
    for i in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); float(y[0, 0, 0, 0]); dt = time.perf_counter() - t0
    print(f'{name:60s} {dt*1000:9.1f} ms  {flops/dt/1e12:7.1f} TFLOP/s', flush=True)
    return y
T, P = 47692, 49152
q, k, v = (torch.randn(1, 12, T, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
fl = 4 * T * T * 128 * 12
ref = bench('unpadded', lambda: F.scaled_dot_product_attention(q, k, v), fl)
pad = lambda x: torch.cat([x, x.new_zeros(1, 12, P - T, 128)], dim=2)
qp, kp, vp = pad(q), pad(k), pad(v)
valid = torch.arange(P, device=dev) < T
m_bool = valid.view(1, 1, 1, P)
o = bench('padded + bool key mask [1,1,1,P]', lambda: F.scaled_dot_product_attention(qp, kp, vp, attn_mask=m_bool), fl)
print('  max err vs unpadded', (o[:, :, :T].float() - ref.float()).abs().max().item())
m_add = torch.where(valid, 0.0, float('-inf')).to(torch.bfloat16).view(1, 1, 1, P)
o = bench('padded + additive bias [1,1,1,P]', lambda: F.scaled_dot_product_attention(qp, kp, vp, attn_mask=m_add), fl)
print('  max err vs unpadded', (o[:, :, :T].float() - ref.float()).abs().max().item())
m_full = m_add.expand(1, 12, P, P)
try:
    o = bench('padded + additive bias expanded [1,12,P,P]', lambda: F.scaled_dot_product_attention(qp, kp, vp, attn_mask=m_full), fl)
except Exception as e:
    print('expanded FAIL', str(e).splitlines()[0][:150])
# queries padded only, keys exact (cross-attn style)
kc, vc = (torch.randn(1, 12, 4101, 128, device=dev, dtype=torch.bfloat16) for _ in range(2))
r = bench('cross unpadded T', lambda: F.scaled_dot_product_attention(q, kc, vc), 4 * T * 4101 * 128 * 12)
o = bench('cross queries padded to P', lambda: F.scaled_dot_product_attention(qp, kc, vc), 4 * T * 4101 * 128 * 12)
print('  max err', (o[:, :, :T].float() - r.float()).abs().max().item())
