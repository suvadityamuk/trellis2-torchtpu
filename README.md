![TRELLIS.2 on TorchTPU — two views of a TPU-generated crown](media/hero.gif)

# TRELLIS.2 on TorchTPU

## Introduction

This repository ports Microsoft’s TRELLIS.2 image-to-3D pipeline to PyTorch on Cloud TPU. It benchmarks the 1024 cascade on one TPU v6e chip against the original CUDA implementation on an NVIDIA A100 80 GB. Each run starts with an RGBA image and ends with a mesh and textured voxels. [Paper](https://huggingface.co/papers/2512.14692) · [Upstream revision](https://github.com/microsoft/TRELLIS.2/tree/75fbf0183001ed9876c8dbb35de6b68552ee08bd) · [TorchTPU](https://github.com/google-pytorch/torch_tpu) · [Fine-tuning guide](https://huggingface.co/blog/3d-lora-finetuning)

## Quickstart

On a Cloud TPU v6e VM (runtime `v2-alpha-tpuv6e`) with this repository checked out, install the pinned runtime once and load the TPU settings. The backend variables must be set before `trellis2` is imported. The model needs access to the gated [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) repositories.

```bash
bash scripts/tpu_setup.sh
source ~/venv/bin/activate
source bench/opt_env.sh   # SDPA attention, torch sparse conv and the optimization switches
```

```python
import sys
sys.path.insert(0, "port")

import torch
import trimesh
from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import tpu_opt

pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipe.low_vram = False          # keep every model resident on the TPU
pipe.to(torch.device("tpu"))
tpu_opt.apply(pipe)            # reads the switches set by bench/opt_env.sh

mesh = pipe.run(Image.open("input.png"), seed=0)[0]   # 1024 cascade
trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy()).export("output.glb")
```

Use an RGBA image with a transparent background, as in the benchmark; RGB inputs go through RMBG-2.0 first. The first call on a new input compiles, so expect it to be much slower than later calls (see first-seen against warm times below). The export writes the untextured mesh; texture baking is outside this port.

## Changes from the original implementation

| Component | What the port implements | Where to check it |
|---|---|---|
| Sparse convolution and neighbor lookup | Submanifold convolution with the FlexGEMM weight layout and kernel order, plus shared voxel neighbor tables | [Convolution](port/trellis2/modules/sparse/conv/conv_torch.py) and [coordinate lookup](port/trellis2/utils/tensor_ops.py) |
| Attention and position encoding | Variable-length SDPA, optional query padding and rotary embeddings using real-valued operations | [Sparse attention](port/trellis2/modules/sparse/attention/full_attn.py) and [rotary embeddings](port/trellis2/modules/attention/rope.py) |
| Flow sampling | Compiled flow blocks, reusable coordinate preparation and batched classifier-free guidance | [Flow blocks](port/trellis2/models/flow_fast.py) and [guidance](port/trellis2/pipelines/samplers/classifier_free_guidance_mixin.py) |
| Geometry and texture decoding | Bucketed single-image decoding, per-sample decoding for batches, sparse upsampling and flexible-dual-grid mesh extraction | [Decoders](port/trellis2/models/sc_vaes), [mesh extraction](port/trellis2/utils/fdg_mesh.py) and [spatial upsampling](port/trellis2/modules/sparse/spatial/spatial2channel.py) |
| Image-to-3D pipeline | Conditioning, sparse structure sampling, shape and texture sampling, mesh and texture-voxel output | [Public pipeline](port/trellis2/pipelines/trellis2_image_to_3d.py) |
| Benchmark and correctness checks | Stage timing, output health, upstream stage replay, free-running asset comparison and kernel tests | [Benchmark](bench/run_bench.py), [stage replay](bench/parity.py), [metrics](bench/metrics.py) and [tests](tests) |
| Hardware runs and evidence | A100 job and TPU VM entry points, raw runs with environments, generated benchmark tables | [A100 jobs](jobs), [TPU helper](scripts/tpu.sh), [results](results) and [HTML report](report/index.html) |

The CUDA pipeline fills mesh holes with CuMesh. The TPU pipeline returns the decoded mesh directly. The comparable stage totals exclude hole filling on both devices. A100 full-call times include it. Texture baking, file export and rendering are outside the benchmark.

## Benchmark numbers

The 1024 cascade measurements use the same eight RGBA images, batch size one and seed zero.
Latency is the sum of the instrumented stages. Warm speed is the geometric mean of the per-image
speed ratios. The A100 has two warm repeats per image and the TPU has one.

| Configuration | Runs | Median warm | Mean warm | Mean first-seen | Warm speed vs A100 original |
|---|---:|---:|---:|---:|---:|
| A100 original, upstream 75fbf01 | 24 | 30.5 s | 44.8 s | 74.3 s | 1.00× |
| A100 pure-PyTorch port | 24 | 38.3 s | 52.8 s | 52.7 s | 0.84× |
| TPU initial port, tag `tpu-initial` | 16 | 68.1 s | 84.1 s | 672.7 s | 0.48× |
| TPU optimized, before the cache fixes | 16 | 47.7 s | 56.6 s | 172.6 s | 0.81× |
| **Corrected TPU v6e-1, GCP rerun** | **16** | **48.0 s** | **56.9 s** | **177.9 s** | **0.80×** |

The corrected TPU averaged **58.1 s warm and 216.0 s first-seen** for the full timed pipeline
call. It started with an empty compilation cache and processed six disjoint warm-up images in
24.7 minutes before the timed runs. The historical optimized TPU used the same warm-up protocol
and averaged 57.8 s warm and 210.5 s first-seen for the full call. The initial TPU and both
A100 configurations each used one warm-up image. First-seen timings reflect those different
warm-up histories. [Corrected timing rows](results/release_validation/optimized/runs.jsonl) ·
[Warm-up rows](results/release_validation/optimized/prewarm.jsonl) ·
[Runtime and flags](results/release_validation/optimized/env.json) ·
[Model revisions](results/release_validation/model_revisions.json) ·
[Measured source checksums](results/release_validation/runtime-files.sha256)

| Release check | Evidence on the corrected implementation | Remaining verification |
|---|---|---|
| Coordinate caches, multi-sample geometry and public non-CUDA decoding | CPU and GCP v6e tests pass, including a TPU run with compiled flow and shared tables | Single-sample full-model inference covered below. Multi-sample coverage uses small decoder fixtures |
| Output validation | Invalid-output tests passed on CPU and GCP v6e. All 16 timed runs and six warm-ups produced finite, nonempty outputs with valid face indices | Complete for this workload |
| Stage parity | All eight upstream records passed all ten stage checks in a single corrected TPU process. The same bounds cover 26 historical replays | Complete for these eight inputs |
| Final geometry and texture | 0/8 corrected TPU assets and 0/8 archived A100 port assets met all provisional targets | Set a quality acceptance criterion using upstream variability or visual ratings. Repeat paired TPU validation after a model or evaluation change |
| Performance | 16/16 corrected TPU timings saved with a fresh compilation cache, 0.80× archived A100 warm stage speed | Complete for this version and workload |
| CUDA reference kernels | Historical A100 logs are in `results/a100_v1` | Run the current suite with the CUDA extensions |

| Free-running metric vs upstream | Provisional target | Corrected TPU median | TPU images within target | Archived A100 port median | A100 images within target |
|---|---:|---:|---:|---:|---:|
| Surface F-score at 0.005 | ≥ 0.90 | 0.7713 | 0/8 | 0.7653 | 0/8 |
| Texture coordinate IoU | ≥ 0.10 | 0.1070 | 4/8 | 0.0904 | 4/8 |
| Relative texture L2 on common coordinates | ≤ 0.30 | 0.1892 | 8/8 | 0.1742 | 7/8 |

In the [corrected stage replay](results/release_validation/parity_tpu.json), the median shape-decoder
vertex displacement was 0.0116 voxel, the lowest occupancy IoU was 0.99844, and the largest
texture-decoder relative L2 was 0.00556. These comparisons use the recorded upstream inputs
at each stage. Each independently generated TPU asset fell below the provisional surface target (range 0.5614–0.8275).
In six of eight archived A100 pairs, a change in occupied voxels also left every shared texture voxel
with a different noise vector, despite the identical seed. [Archived A100 comparisons](results/release_validation/a100_asset_check.json)

The [CPU results](results/release_validation/cpu-tests.txt), [v6e results](results/release_validation/tpu-tests.log)
and [compiled-flow v6e results](results/release_validation/tpu-compiled-tests.log) record
25 CPU passes and 24 passes in each TPU suite, with four CUDA-only skips. The additional CPU
test uses a synthetic pipeline to verify that every timing survives a failed quality gate. The kernel suite uses highest matmul precision for
numerical comparisons. The full performance run uses the default precision.

The optimized configuration enables decoder shape bucketing for single-sample inference, compiled
flow transformers, batched guidance, shared neighbor tables, query padding, and decoder offload at
15,000 high-resolution tokens. Multi-sample decoding uses the ordinary per-sample mesh path.

<details>
<summary>Reproduce the benchmark</summary>

Create the A100 references once with an authenticated Hugging Face CLI. Set `BUCKET` to an HF
bucket you control. Use a new run tag for each measurement. Recording applies to the first run
of each image.

```bash
: "${BUCKET:?Set BUCKET to hf://buckets/OWNER/BUCKET}"
export RUN_TAG="a100-validation-$(date -u +%Y%m%dT%H%M%SZ)"
scripts/push_code.sh "$BUCKET"
hf jobs run --flavor a100-large --secrets HF_TOKEN -v "$BUCKET:/mnt" \
  -e RUN_TAG="$RUN_TAG" -e MODE=both -e "BENCH_ARGS=--num-images 8 --repeats 3 --record 8" \
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel bash /mnt/code/jobs/gpu_bench.sh
```

On an existing GCP v6e-1 VM with runtime `v2-alpha-tpuv6e`, set `TPU_NAME` and `ZONE` locally.
The setup installs the pinned runtime and checks out the example images at upstream commit
`75fbf01`. The device tests use synthetic inputs. Full inference also requires access to the
DINOv3 and RMBG model repositories. Authenticate the model environment on the VM with an account
approved for both. For bucket downloads, authenticate the current HF CLI on the VM or transfer
the eight upstream record files into `~/refs/a100_upstream`. Use a fresh VM result directory.
The report reads `results/release_validation/optimized/runs.jsonl` and
`results/release_validation/parity_tpu.json` in the local checkout. Pull a new run into a
separate local directory to preserve the checked-in evidence.

```bash
scripts/tpu.sh sync
scripts/tpu.sh setup
scripts/tpu.sh run 'DEVICE=tpu python -m pytest -q tests'
scripts/tpu.sh run "uvx --from huggingface_hub hf buckets sync '$BUCKET/results/$RUN_TAG/upstream' ~/refs/a100_upstream --include 'record_*.pt'"
scripts/tpu.sh run 'source bench/opt_env.sh; python bench/parity.py --require-complete --device tpu --decode-offload --records ~/refs/a100_upstream --out results/release_validation/parity_tpu.json'
scripts/tpu.sh run 'source bench/opt_env.sh; export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=$(mktemp -d); python bench/run_bench.py --impl port --device tpu --num-images 8 --repeats 2 --no-warmup --prewarm 6 $OPT_ARGS --final-references ~/refs/a100_upstream --out results/release_validation/optimized'
mkdir -p rerun
scripts/tpu.sh pull '~/bench/results/release_validation' rerun/
```

Generate the self-contained HTML report with `python bench/make_report.py`. [Report](report/index.html) · [Report data](report/data.json)

</details>

## Results

The hero shows two views of one crown generated by an earlier TRELLIS.2 port on a TPU v6e. That run used the 1024 cascade and seed 42, producing a mesh with 11,351,150 triangles. The benchmark above used seed zero on the corrected implementation. [Crown run record and view angles](media/crown.json) · [Download the GIF](media/hero.gif) · [Download the 720p social video](media/hero.mp4)

<details>
<summary>View the crown GIF</summary>

![Two saved TPU views of the same gold and purple crown](media/hero.gif)

</details>

On the corrected TPU port, every measured output had a nonempty mesh, finite vertex and texture values, and valid face indices. All eight stage replays passed. Across independently generated assets, four of eight met the texture-coordinate overlap target and all eight met the common-coordinate texture error target. The median surface F-score was 0.7713 against the provisional target of 0.90. [Per-image generation metrics](results/release_validation/optimized/runs.jsonl) · [Stage replay](results/release_validation/parity_tpu.json)

## Related

Part of [TRELLIS.2 everywhere](https://huggingface.co/collections/hugging-3d/trellis2-everywhere-6b062cf7d5ae3eca49def35b), built on Microsoft's [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) ([paper](https://huggingface.co/papers/2512.14692)).

| | Hugging Face | GitHub |
|---|---|---|
| Guide | [The Definitive Fine-Tuning Guide for 3D Generation Models](https://huggingface.co/blog/3d-lora-finetuning) | |
| Fine-tuning (LoRA) | [footwear LoRA](https://huggingface.co/suvadityamuk/trellis-2-finetune-gso) · [trainer Space](https://huggingface.co/spaces/hugging-3d/3d-model-lora-trainer) · [subset builder](https://huggingface.co/spaces/hugging-3d/data-finetuning-subset-builder) | [trellis2-finetuning](https://github.com/suvadityamuk/trellis2-finetuning) |
| Data | [GSO footwear](https://huggingface.co/datasets/suvadityamuk/gso-footwear-trellis2-latents) · [GSO](https://huggingface.co/datasets/hugging-3d/gso-trellis2-latents) · [Smithsonian](https://huggingface.co/datasets/hugging-3d/smithsonian-trellis2-latents) · [NASA](https://huggingface.co/datasets/hugging-3d/nasa-trellis2-latents) latents | |
| Diffusers port | [TRELLIS.2-4B-diffusers-3d](https://huggingface.co/suvadityamuk/TRELLIS.2-4B-diffusers-3d) | [diffusers-3d](https://github.com/suvadityamuk/diffusers-3d) |
| NVIDIA (CUDA C++) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-cuda) · [Space](https://huggingface.co/spaces/suvadityamuk/trellis2-cuda) | [trellis2-cuda](https://github.com/suvadityamuk/trellis2-cuda) |
| Apple Silicon (Metal) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-metal) | [trellis2-metal](https://github.com/suvadityamuk/trellis2-metal) |
| AMD (ROCm/HIP) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-rocm) | [trellis2-rocm](https://github.com/suvadityamuk/trellis2-rocm) |
| TPU (TorchTPU) | | [trellis2-torchtpu](https://github.com/suvadityamuk/trellis2-torchtpu) |

## Citation

To cite this implementation and its TPU benchmark results, use the BibTeX entry below. The link points to the revision containing the reported measurements.

```bibtex
@misc{mukherjee2026trellis2torchtpu,
  author       = {Mukherjee, Suvaditya},
  title        = {{TRELLIS.2} on {TorchTPU}},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/suvadityamuk/trellis2-torchtpu/tree/e5818d3a396743b65791e7d734788dfbbd6db000},
  note         = {Benchmark revision e5818d3}
}
```

## Licensing information

The port and benchmark code use the MIT License and retain Microsoft’s upstream copyright notice. Microsoft also releases the TRELLIS.2-4B weights under MIT. Separately distributed dependencies and checkpoints have their own terms, including the DINOv3 image encoder and RMBG-2.0 background remover. [Repository license](LICENSE) · [TRELLIS.2 model card](https://huggingface.co/microsoft/TRELLIS.2-4B) · [DINOv3 terms](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) · [RMBG-2.0 terms](https://huggingface.co/briaai/RMBG-2.0)

---

This work was supported by the generous GCP credits offered by the Google ML Developer Program
