#!/usr/bin/env bash
# One-time TPU VM setup with the exact versions used for the initial benchmark (keep them pinned:
# torch_tpu only requires torch>=2.11, so an unpinned install can silently change every number).
set -euo pipefail
sudo apt-get update -qq && sudo apt-get install -y -qq libgoogle-perftools-dev git > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
if [ ! -x ~/venv/bin/python ]; then uv venv --python 3.12 ~/venv; fi
source ~/venv/bin/activate
uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.14.1+cpu" "torchvision==0.29.1+cpu" "torch_tpu==0.2.0" "libtpu==0.0.51" "jax==0.12.0.1" "jaxlib==0.12.0.1" \
  "transformers==4.57.1" "huggingface_hub==0.36.2" "numpy==2.5.4" "pillow==13.0.0" "safetensors==0.8.0" \
  easydict scipy tqdm imageio trimesh opencv-python-headless timm kornia pytest
python -c "import torch; x=torch.randn(4,4,device='tpu'); print(torch.__version__, (x@x).sum().item(), torch.tpu.get_device_properties())"

mkdir -p ~/bench/third_party
upstream=~/bench/third_party/TRELLIS.2
revision=75fbf0183001ed9876c8dbb35de6b68552ee08bd
if [ ! -d "$upstream" ]; then
  git clone --no-checkout https://github.com/microsoft/TRELLIS.2 "$upstream"
  git -C "$upstream" checkout --detach "$revision"
fi
test "$(git -C "$upstream" rev-parse HEAD)" = "$revision"
