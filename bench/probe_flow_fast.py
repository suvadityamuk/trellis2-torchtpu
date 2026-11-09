"""Original eager vs fast compiled flow forward at real shapes; bucket reuse across two assets."""
import os, sys, time, json, torch
os.environ.update(ATTN_BACKEND='sdpa', SPARSE_ATTN_BACKEND='sdpa', SPARSE_CONV_BACKEND='torch',
                  TRELLIS_BUCKET='1', TRELLIS_FLOW_FAST='1', TRELLIS_FLOW_COMPILE='1')
sys.path.insert(0, 'port'); sys.path.insert(0, 'bench')
import harness as H
import trellis2.models as M
import trellis2.models.flow_fast as FF
from trellis2.modules.sparse import SparseTensor
from huggingface_hub import hf_hub_download
cfg = json.load(open(hf_hub_download('microsoft/TRELLIS.2-4B', 'pipeline.json')))['args']['models']
m = M.from_pretrained(f"microsoft/TRELLIS.2-4B/{cfg['shape_slat_flow_model_1024']}").eval().to('tpu')
def load(path):
    rec = torch.load(path, weights_only=False)['shape_flow_hr']
    return H.from_cpu(rec['args'][0], torch.device('tpu'), SparseTensor), rec['kwargs']['cond'].to('tpu')
misses = lambda: int(torch.tpu._get_cache_misses())
def run(x, cond, n=3):
    t = torch.full((1,), 500.0, device='tpu')
    with torch.inference_mode():
        for _ in range(n):
            torch.accelerator.synchronize(); t0 = time.perf_counter(); y = m(x, t, cond); y.feats.float().sum().item(); dt = time.perf_counter() - t0
    return dt, y
R = os.path.expanduser('~/refs/a100_upstream/')
xa, ca = load(R + 'record_0e4984a9b376_s0.pt'); xb, cb = load(R + 'record_0f168a4b1b6e_s0.pt')
FF.FAST = False
te, ye = run(xa, ca); print(f'A T={xa.feats.shape[0]} original eager: {te*1000:.0f} ms/forward', flush=True)
FF.FAST = True
m0 = misses(); t0 = time.perf_counter(); run(xa, ca, 1); print(f'A fast first call (compile): {time.perf_counter()-t0:.1f} s, programs compiled: {misses()-m0}', flush=True)
tf, yf = run(xa, ca); print(f'A fast compiled: {tf*1000:.0f} ms/forward  speedup {te/tf:.2f}x  max|diff| vs eager {(yf.feats.float()-ye.feats.float()).abs().max().item():.4f}', flush=True)
m0 = misses(); t0 = time.perf_counter(); run(xb, cb, 1); print(f'B T={xb.feats.shape[0]} (same bucket) first call: {time.perf_counter()-t0:.1f} s, programs compiled: {misses()-m0}', flush=True)
tb, _ = run(xb, cb); print(f'B fast compiled: {tb*1000:.0f} ms/forward', flush=True)
