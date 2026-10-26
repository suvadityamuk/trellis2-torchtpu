import os, sys, time, torch
sys.path.insert(0, 'port')
os.environ['SPARSE_CONV_BACKEND'] = 'torch'
import trellis2.modules.sparse.conv.conv_torch as CT
dev = 'tpu'
def st(name, fn, n=2):
    for _ in range(n):
        torch.accelerator.synchronize(); t0 = time.perf_counter(); y = fn(); torch.accelerator.synchronize()
    print(f'{name:60s} {1000*(time.perf_counter()-t0):9.1f} ms', flush=True); return y
N, Ci, Co, K = 14_800_000, 64, 64, 27
f = torch.randn(N, Ci, device=dev, dtype=torch.float16)
w = torch.randn(Co, 3, 3, 3, Ci, device=dev, dtype=torch.float16) * 0.05
b = torch.zeros(Co, device=dev, dtype=torch.float16)
ar = torch.arange(N, dtype=torch.int32, device=dev)
idx = torch.stack([(ar + (k - 13) * 1000) % N for k in range(K)])
valid = torch.ones(K, N, dtype=torch.bool, device=dev)
for chunk in [1 << 20, 1 << 22, 1 << 24]:
    CT.TORCH_CONV_CHUNK = chunk
    st(f'submanifold_conv3d chunk={chunk>>20}M', lambda: CT.submanifold_conv3d(f, (idx, valid), w, b))
CT.TORCH_CONV_CHUNK = 1 << 20
st('slice idx[:, s:e] (1M)', lambda: idx[:, 5_000_000:5_000_000 + (1 << 20)].contiguous())
st('slice valid[:, s:e] (1M)', lambda: valid[:, 5_000_000:5_000_000 + (1 << 20)].contiguous())
ic = idx[:, :1 << 20].contiguous(); vc = valid[:, :1 << 20].contiguous()
wr = w.reshape(Co, K, Ci)
st('_conv_rows one chunk', lambda: CT._conv_rows(f, ic, vc, wr))
st('one offset gather', lambda: f.index_select(0, ic[0]))
st('one offset gather*mask', lambda: f.index_select(0, ic[0]) * vc[0].unsqueeze(-1).to(f.dtype))
g = f.index_select(0, ic[0])
st('one offset matmul', lambda: g @ wr[:, 0].t())
