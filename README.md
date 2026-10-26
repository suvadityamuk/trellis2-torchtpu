# TRELLIS.2 on TorchTPU

A port of [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (pinned at `75fbf01`) inference to
[TorchTPU](https://github.com/google-pytorch/torch_tpu), plus a benchmark against the original CUDA pipeline.

- `port/trellis2/` — the upstream `trellis2` package with every CUDA-only piece of the inference path replaced by
  pure PyTorch, so it runs on TPU (and CUDA/CPU):
  - `modules/sparse/conv/conv_torch.py` — submanifold sparse conv (flex_gemm weight layout and kernel order)
  - `utils/tensor_ops.py` — `NeighborTable` (halo brick tables) and other TPU-friendly index ops
  - `modules/sparse/attention/full_attn.py` — SDPA varlen attention backend (+ optional exact query padding)
  - `modules/attention/rope.py`, `modules/sparse/attention/rope.py` — RoPE without complex dtypes
  - `utils/fdg_mesh.py` — flexible-dual-grid mesh extraction (replaces o-voxel's CUDA hashmap)
  - `modules/sparse/spatial/spatial2channel.py` — channel-to-spatial upsampling without `repeat_interleave`
- `bench/` — harness, benchmark runner, teacher-forced parity, analysis, report generator, TPU probes
- `tests/` — port kernels vs independent references (any device) and vs flex_gemm / flash_attn / o-voxel (CUDA)
- `jobs/` — HF Jobs entrypoints that rebuild upstream's CUDA environment (torch 2.6 / cu124, flash-attn 2.7.3,
  FlexGEMM, CuMesh, o-voxel, nvdiffrast) on `a100-large`
- `results/` — raw runs (`runs.jsonl`), parity JSON, environment dumps
- `report/` — report template, generated `index.html` and `data.json`

## Backend selection

```bash
# original CUDA backends (upstream code or port)
ATTN_BACKEND=flash_attn SPARSE_ATTN_BACKEND=flash_attn SPARSE_CONV_BACKEND=flex_gemm
# pure PyTorch backends (port; required on TPU)
ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=torch
```

Optional: `TRELLIS_ATTN_PAD_Q=2048` (exact query padding for TPU flash attention), `TRELLIS_HALF_DTYPE`
(dtype for the fp16 VAE decoders; default float16 like upstream).

## Reproduce

TPU (v6e-1 VM, runtime `v2-alpha-tpuv6e`):

```bash
scripts/tpu.sh sync
scripts/tpu.sh run "uv pip install torch_tpu==0.2.0 transformers==4.57.1 ... "   # see scripts/tpu.sh + bench/ for deps
scripts/tpu.sh run "ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=torch \
  python bench/run_bench.py --impl port --device tpu --num-images 8 --repeats 2 --decode-offload --out results/tpu_v1"
scripts/tpu.sh run "... python bench/parity.py --device tpu --records ~/refs/a100_upstream --decode-offload --out results/parity_tpu.json"
```

GPU (HF Jobs; code and results live in an HF bucket mounted at `/mnt`):

```bash
scripts/push_code.sh
hf jobs run --flavor a100-large --secrets HF_TOKEN -v hf://buckets/<user>/trellis-torchtpu-bench:/mnt \
  -e RUN_TAG=a100_v1 -e MODE=both -e "BENCH_ARGS=--num-images 8 --repeats 3 --record 8" \
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel bash /mnt/code/jobs/gpu_bench.sh
```

Report:

```bash
python bench/make_report.py   # -> report/index.html
```

## Scope

Everything in `Trellis2ImageTo3DPipeline.run()` that is PyTorch upstream runs through TorchTPU. Not ported (not
PyTorch, CUDA-only, outside the timed region on every platform): CuMesh hole filling and the GLB / texture-baking
post-processing (`o_voxel.postprocess`, nvdiffrast).
