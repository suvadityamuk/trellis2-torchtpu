"""Eager vs block-compiled SLat flow forward at real shapes, using a recorded A100 input (noise coords + cond)."""
import os, sys, time, json, torch
sys.path.insert(0, 'port'); sys.path.insert(0, 'bench')
os.environ.setdefault('ATTN_BACKEND', 'sdpa'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa'); os.environ.setdefault('SPARSE_CONV_BACKEND', 'torch')
import harness as H
import trellis2.models as M
from trellis2.modules.sparse import SparseTensor
from huggingface_hub import hf_hub_download
cfg = json.load(open(hf_hub_download('microsoft/TRELLIS.2-4B', 'pipeline.json')))['args']['models']
m = M.from_pretrained(f"microsoft/TRELLIS.2-4B/{cfg['shape_slat_flow_model_1024']}").eval().to('tpu')
rec = torch.load(sys.argv[1], weights_only=False)['shape_flow_hr']
x = H.from_cpu(rec['args'][0], torch.device('tpu'), SparseTensor); cond = rec['kwargs']['cond'].to('tpu')
T = x.feats.shape[0]
def run(n=3):
    t = torch.full((1,), 500.0, device='tpu')
    with torch.inference_mode():
        for _ in range(n):
            torch.accelerator.synchronize(); t0 = time.perf_counter(); y = m(x, t, cond); y.feats.float().sum().item(); dt = time.perf_counter() - t0
    return dt
print(f'T={T} eager forward {run()*1000:.1f} ms', flush=True)
for blk in m.blocks:
    blk.forward = torch.compile(blk.forward, dynamic=False)
t0 = time.perf_counter(); run(1); print(f'first compiled forward (incl. compile) {time.perf_counter()-t0:.1f} s', flush=True)
print(f'T={T} compiled forward {run()*1000:.1f} ms', flush=True)
