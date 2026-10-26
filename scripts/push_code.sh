#!/usr/bin/env bash
# Stage port/ bench/ tests/ jobs/ into the HF bucket under code/ (read by HF GPU jobs).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$(mktemp -d)
rsync -a --exclude '__pycache__' "$ROOT"/{port,bench,tests,jobs} "$STAGE"/
HF_TOKEN=$(cat ~/.config/trellis-bench/hf_token) hf buckets sync "$STAGE" hf://buckets/suvadityamuk/trellis-torchtpu-bench/code --delete 2>&1 | grep -v Hint | tail -2
rm -rf "$STAGE"
