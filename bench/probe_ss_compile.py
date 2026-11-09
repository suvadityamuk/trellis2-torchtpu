import os, sys, time, json, torch
sys.path.insert(0, 'port')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
import trellis2.models as M
from huggingface_hub import hf_hub_download
cfg = json.load(open(hf_hub_download('microsoft/TRELLIS.2-4B', 'pipeline.json')))['args']['models']
m = M.from_pretrained(f"microsoft/TRELLIS.2-4B/{cfg['sparse_structure_flow_model']}").eval().to('tpu')
def run(B, n=3):
    x = torch.randn(B, 8, 16, 16, 16, device='tpu'); t = torch.full((B,), 500.0, device='tpu'); c = torch.randn(B, 1029, 1024, device='tpu')
    with torch.inference_mode():
        for _ in range(n):
            torch.accelerator.synchronize(); t0 = time.perf_counter(); y = m(x, t, c); y.float().sum().item(); dt = time.perf_counter() - t0
    return dt
print('eager  B=1 %.1f ms  B=2 %.1f ms' % (run(1) * 1000, run(2) * 1000), flush=True)
t0 = time.perf_counter()
for blk in m.blocks:
    blk.forward = torch.compile(blk.forward, dynamic=False)
a = run(1, 1); b = run(2, 1); print('first compiled calls (incl. compile): B=1 %.1f s  B=2 %.1f s' % (a, b), flush=True)
print('compiled B=1 %.1f ms  B=2 %.1f ms' % (run(1) * 1000, run(2) * 1000), flush=True)
