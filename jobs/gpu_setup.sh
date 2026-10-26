#!/usr/bin/env bash
# Reproduce upstream TRELLIS.2's CUDA environment (setup.sh: torch 2.6.0/cu124, flash-attn 2.7.3,
# nvdiffrast v0.4.0, CuMesh, FlexGEMM, o-voxel) inside pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel.
# Native extensions are built once for sm_80 (A100) and cached as wheels in the mounted bucket.
set -euxo pipefail
BUCKET=${BUCKET:-/mnt}
WHEELS=$BUCKET/wheels/cu124-torch2.6-sm80
UPSTREAM_COMMIT=75fbf0183001ed9876c8dbb35de6b68552ee08bd
FLEXGEMM_COMMIT=${FLEXGEMM_COMMIT:-6dd94a859c26ee8246888502eada3dd8ad85532e}
export TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=${MAX_JOBS:-12} DEBIAN_FRONTEND=noninteractive

apt-get update -qq && apt-get install -y -qq git libgl1 libglib2.0-0 ninja-build > /dev/null
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"

# Upstream code at the pinned commit (with the eigen submodule for o-voxel)
mkdir -p /work && cd /work
if [ ! -d TRELLIS.2 ]; then
  git clone -q https://github.com/microsoft/TRELLIS.2 && git -C TRELLIS.2 checkout -q $UPSTREAM_COMMIT
fi

if [ ! -f "$WHEELS/.done" ]; then
  mkdir -p "$WHEELS"
  # eigen submodule (gitlab) is only needed to build o-voxel; retry transient network failures
  for i in 1 2 3 4; do git -C /work/TRELLIS.2 submodule update --init --recursive -q && break; sleep $((2**i)); done
  PYTAG=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
  pip download -q --no-deps -d "$WHEELS" \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-${PYTAG}-${PYTAG}-linux_x86_64.whl"
  pip wheel -q --no-build-isolation --no-deps -w "$WHEELS" git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0
  git clone -q --recursive https://github.com/JeffreyXiang/CuMesh /work/CuMesh
  git clone -q --recursive https://github.com/JeffreyXiang/FlexGEMM /work/FlexGEMM && git -C /work/FlexGEMM checkout -q $FLEXGEMM_COMMIT
  { echo "cumesh $(git -C /work/CuMesh rev-parse HEAD)"; echo "flexgemm $(git -C /work/FlexGEMM rev-parse HEAD)"; } > "$WHEELS/commits.txt"
  pip wheel -q --no-build-isolation --no-deps -w "$WHEELS" /work/CuMesh
  pip wheel -q --no-build-isolation --no-deps -w "$WHEELS" /work/FlexGEMM
  pip wheel -q --no-build-isolation --no-deps -w "$WHEELS" /work/TRELLIS.2/o-voxel
  touch "$WHEELS/.done"
fi
cat "$WHEELS/commits.txt"
pip install -q --no-deps "$WHEELS"/*.whl

# Python deps (setup.sh --basic, minus training/UI-only packages); transformers pinned to 4.57.1 (upstream DINOv3 code needs the 4.x module layout)
pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless trimesh "transformers==4.57.1" \
  safetensors huggingface_hub zstandard kornia timm scipy pytest \
  "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
python -c "import flash_attn, flex_gemm, cumesh, o_voxel, nvdiffrast.torch; print('cuda deps ok')"
