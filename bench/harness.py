"""
Shared benchmark harness for TRELLIS.2 on CUDA (upstream or port) and TPU (port).

- Loads the pipeline from either the pristine upstream checkout or the port.
- Instruments the same stage boundaries in both by wrapping pipeline/sampler/module
  methods with device-synchronized timers (nested spans are recorded separately).
- Optionally records every stage's inputs/outputs (on CPU) for teacher-forced parity.
"""
import os
import sys
import time
import json
import math
import functools
import hashlib
from pathlib import Path
from importlib.metadata import version
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------
def sync(device: str):
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elif device.startswith('tpu'):
        torch.accelerator.synchronize()


def reset_peak(device: str):
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    elif device.startswith('tpu'):
        torch.accelerator.reset_peak_memory_stats()


def peak_mem_gb(device: str) -> Optional[float]:
    try:
        if device.startswith('cuda'):
            return torch.cuda.max_memory_allocated() / 2**30
        if device.startswith('tpu'):
            return torch.accelerator.max_memory_allocated() / 2**30
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Pipeline loading
# ---------------------------------------------------------------------------
def import_trellis(impl: str):
    """impl: 'upstream' (pristine microsoft/TRELLIS.2) or 'port' (this repo)."""
    path = {
        'upstream': os.environ.get('TRELLIS_UPSTREAM', os.path.join(ROOT, 'third_party', 'TRELLIS.2')),
        'port': os.path.join(ROOT, 'port'),
    }[impl]
    sys.path.insert(0, path)
    import trellis2
    assert os.path.dirname(os.path.dirname(trellis2.__file__)) == path, trellis2.__file__
    return trellis2


def load_pipeline(impl: str, device: str, model_id: str = 'microsoft/TRELLIS.2-4B', pipeline_type: str = '1024_cascade'):
    trellis2 = import_trellis(impl)
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    check_strict_loading(trellis2)
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(model_id)
    pipe.low_vram = False              # keep all models resident: time compute, not host<->device shuttling
    pipe.to(torch.device(device))
    # Models the benchmarked path never touches stay on host on every platform (they don't affect
    # timing; they only cost HBM): the 512 texture flow (unused by *_cascade) and BiRefNet (inputs
    # already carry alpha, so preprocess_image skips background removal).
    if pipeline_type != '512' and 'tex_slat_flow_model_512' in pipe.models:
        pipe.models['tex_slat_flow_model_512'].cpu()
    if pipe.rembg_model is not None:
        pipe.rembg_model.cpu()
    if impl == 'port':
        try:
            from trellis2.utils import tpu_opt
            tpu_opt.apply(pipe)
        except ImportError:
            pass          # the initial port (tag tpu-initial) has no optimization switches
    # DINOv3 / rembg are moved by pipe.to() only when low_vram=False (set above).
    return pipe


def check_strict_loading(trellis2):
    """
    Upstream loads checkpoints with strict=False, so a renamed/missing parameter silently
    stays randomly initialized. Wrap trellis2.models.from_pretrained to assert that the
    model's state_dict keys exactly match the checkpoint's.
    """
    import trellis2.models as M
    if getattr(M, '_strict_patched', False):
        return
    orig = M.from_pretrained

    def from_pretrained(path, **kwargs):
        model = orig(path, **kwargs)
        if os.path.exists(f"{path}.safetensors"):
            model_file = f"{path}.safetensors"
        else:
            from huggingface_hub import hf_hub_download
            parts = path.split('/')
            model_file = hf_hub_download(f'{parts[0]}/{parts[1]}', '/'.join(parts[2:]) + '.safetensors')
        from safetensors import safe_open
        with safe_open(model_file, 'pt') as f:
            ckpt_keys = set(f.keys())
        model_keys = {k for k in model.state_dict().keys() if 'rope_phases' not in k}
        if ckpt_keys != model_keys:
            raise RuntimeError(f'{path}: missing={sorted(model_keys - ckpt_keys)[:8]} unexpected={sorted(ckpt_keys - model_keys)[:8]}')
        return model
    M.from_pretrained = from_pretrained
    M._strict_patched = True


# ---------------------------------------------------------------------------
# Serialization helpers (implementation-agnostic, CPU)
# ---------------------------------------------------------------------------
def to_cpu(x):
    """Convert tensors / SparseTensors / containers into plain CPU structures."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if hasattr(x, 'feats') and hasattr(x, 'coords'):
        return {'__sparse__': True, 'feats': x.feats.detach().cpu(), 'coords': x.coords.detach().cpu()}
    if hasattr(x, 'vertices') and hasattr(x, 'faces'):
        return {'__mesh__': True, 'vertices': x.vertices.detach().cpu(), 'faces': x.faces.detach().cpu()}
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return repr(type(x))


def from_cpu(x, device, SparseTensor):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict) and x.get('__sparse__'):
        return SparseTensor(feats=x['feats'].to(device), coords=x['coords'].to(device))
    if isinstance(x, dict):
        return {k: from_cpu(v, device, SparseTensor) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(from_cpu(v, device, SparseTensor) for v in x)
    return x


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------
class StageTimer:
    def __init__(self, device: str):
        self.device = device
        self.spans: List[Dict[str, Any]] = []
        self.record: Optional[Dict[str, Any]] = None   # set to {} to capture stage I/O
        self.counts: Dict[str, int] = {}
        self.meta: Dict[str, Any] = {}

    def reset(self, record: bool = False):
        self.spans = []
        self.counts = {}
        self.meta = {}
        self.record = {} if record else None

    @contextmanager
    def span(self, name: str):
        sync(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            sync(self.device)
            self.spans.append({'name': name, 'seconds': time.perf_counter() - t0})

    def summary(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.spans:
            out[s['name']] = out.get(s['name'], 0.0) + s['seconds']
        return out


def _wrap(timer: StageTimer, fn, name_fn, record_io: bool = False, record_rng: bool = False):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        name = name_fn(*args, **kwargs)
        rng = torch.get_rng_state() if (record_rng and timer.record is not None) else None
        with timer.span(name):
            out = fn(*args, **kwargs)
        sparse_in = next((a for a in args if hasattr(a, 'coords')), None)
        if sparse_in is not None:
            timer.meta[f'{name}_tokens'] = int(sparse_in.coords.shape[0])
        if record_io and timer.record is not None:
            timer.record[name] = {
                'args': to_cpu([a for a in args if not isinstance(a, torch.nn.Module)]),
                'kwargs': to_cpu({k: v for k, v in kwargs.items() if not isinstance(v, torch.nn.Module) and k not in ('verbose', 'tqdm_desc')}),
                'out': to_cpu(out.samples if hasattr(out, 'samples') else out),
                'rng_state': rng,
            }
        return out
    return wrapped


def instrument(pipe, timer: StageTimer):
    """Wrap stage boundaries. Works identically for upstream and port."""
    # Conditioning (called once per resolution)
    pipe.get_cond = _wrap(timer, pipe.get_cond, lambda image, resolution, *a, **k: f'cond_{resolution}', record_io=True)

    # Flow samplers: name by call order within a run
    def sampler_name(prefix, names):
        def name(*args, **kwargs):
            i = timer.counts.get(prefix, 0)
            timer.counts[prefix] = i + 1
            return names[min(i, len(names) - 1)]
        return name
    pipe.sparse_structure_sampler.sample = _wrap(timer, pipe.sparse_structure_sampler.sample, sampler_name('ss', ['ss_flow']), True, True)
    pipe.shape_slat_sampler.sample = _wrap(timer, pipe.shape_slat_sampler.sample, sampler_name('shape', ['shape_flow_lr', 'shape_flow_hr']), True, True)
    pipe.tex_slat_sampler.sample = _wrap(timer, pipe.tex_slat_sampler.sample, sampler_name('tex', ['tex_flow']), True, True)

    # Decoders
    ssd = pipe.models['sparse_structure_decoder']
    ssd.forward = _wrap(timer, ssd.forward, lambda *a, **k: 'ss_decode', True)
    shd = pipe.models['shape_slat_decoder']
    shd.upsample = _wrap(timer, shd.upsample, lambda *a, **k: 'shape_upsample', True)
    shd.forward = _wrap(timer, shd.forward, lambda *a, **k: 'shape_decode', True)
    txd = pipe.models['tex_slat_decoder']
    txd.forward = _wrap(timer, txd.forward, lambda *a, **k: 'tex_decode', True)

    # Mesh extraction (nested inside shape_decode)
    import trellis2.models.sc_vaes.fdg_vae as fdg
    if not getattr(fdg, '_bench_wrapped', False):
        fdg.flexible_dual_grid_to_mesh = _wrap(timer, fdg.flexible_dual_grid_to_mesh, lambda *a, **k: 'mesh_extract')
        fdg._bench_wrapped = True

    # cumesh hole filling (CUDA only; reported separately, excluded from comparable totals)
    from trellis2.representations.mesh.base import Mesh
    if not getattr(Mesh, '_bench_wrapped', False):
        Mesh.fill_holes = _wrap(timer, Mesh.fill_holes, lambda *a, **k: 'fill_holes')
        Mesh._bench_wrapped = True

    # Coordinate bookkeeping between stages (argwhere / unique etc.) is the residual of total - stages.
    return pipe


def enable_decode_offload(pipe, timer: 'StageTimer', min_tokens: int = 0):
    """
    Fit the 1024^3 decode in 32 GB HBM (TPU v6e) the way upstream's low_vram mode does: move the
    flow models and the image encoder to host before decoding and back afterwards. Both transfers
    are timed ('offload' / 'reload') and are part of the run total.
    """
    names = [k for k in pipe.models if 'flow' in k and next(pipe.models[k].parameters()).device.type != 'cpu']
    dev = pipe._device
    orig = pipe.decode_latent

    @functools.wraps(orig)
    def decode_latent(*args, **kwargs):
        # optional policy: small assets fit next to the flow models, skip the round trip
        if min_tokens and timer.meta.get('shape_flow_hr_tokens', 0) < min_tokens:
            return orig(*args, **kwargs)
        with timer.span('offload'):
            for k in names:
                pipe.models[k].to('cpu')
            pipe.image_cond_model.to('cpu')
            if hasattr(torch, 'accelerator') and torch.accelerator.is_available():
                torch.accelerator.empty_cache()
        out = orig(*args, **kwargs)
        with timer.span('reload'):
            for k in names:
                pipe.models[k].to(dev)
            pipe.image_cond_model.to(dev)
        return out
    pipe.decode_latent = decode_latent
    return pipe


def check_outputs(mesh) -> dict:
    """Force a host read of the outputs: on TPU a failed execution only poisons its outputs."""
    if not mesh.faces.numel() or not mesh.vertices.numel() or not mesh.attrs.numel():
        raise RuntimeError('empty mesh or texture output')
    v = mesh.vertices.float()
    stats = {'vertex_abs_sum': float(v.abs().sum().item()), 'attr_mean': float(mesh.attrs.float().mean().item()),
             'faces_min': int(mesh.faces.min().item()), 'faces_max': int(mesh.faces.max().item())}
    if (not math.isfinite(stats['vertex_abs_sum']) or not math.isfinite(stats['attr_mean'])
            or stats['faces_min'] < 0 or stats['faces_max'] >= mesh.vertices.shape[0]):
        raise RuntimeError(f'invalid outputs: {stats}')
    return stats


# Top-level (non-nested) stages that are PyTorch on both platforms.
COMPARABLE_STAGES = [
    'cond_512', 'cond_1024', 'ss_flow', 'ss_decode', 'shape_flow_lr', 'shape_upsample',
    'shape_flow_hr', 'tex_flow', 'shape_decode', 'tex_decode', 'offload', 'reload',
]


def env_info(device: str) -> Dict[str, Any]:
    root = Path(ROOT)
    source = hashlib.sha256()
    for directory in ('bench', 'port'):
        for path in sorted((root / directory).rglob('*.py')):
            source.update(path.relative_to(root).as_posix().encode() + b'\0')
            source.update(hashlib.sha256(path.read_bytes()).digest())
    info = {'torch': torch.__version__, 'device': device, 'python': sys.version.split()[0],
            'source_sha256': source.hexdigest(), 'matmul_precision': torch.get_float32_matmul_precision()}
    try:
        if device.startswith('cuda'):
            info['gpu'] = torch.cuda.get_device_name()
            info['cuda'] = torch.version.cuda
        elif device.startswith('tpu'):
            import torch_tpu  # noqa
            info['tpu'] = str(torch.tpu.get_device_properties())
            info['torch_tpu'] = version('torch_tpu')
    except Exception as e:
        info['err'] = repr(e)
    for k in ['ATTN_BACKEND', 'SPARSE_ATTN_BACKEND', 'SPARSE_CONV_BACKEND', 'TRELLIS_HALF_DTYPE',
              'TORCH_TPU_DEFER_AND_FUSE', 'TORCH_CONV_ALGO', 'TRELLIS_MESH_BACKEND',
              'TRELLIS_CFG_BATCH', 'TRELLIS_BUCKET', 'TRELLIS_SHARE_NEIGHBOR_MAPS', 'TRELLIS_COMPILE_SS',
              'TRELLIS_FLOW_FAST', 'TRELLIS_FLOW_COMPILE', 'TRELLIS_ATTN_PAD_Q']:
        info[k] = os.environ.get(k)
    return info
