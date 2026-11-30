#!/usr/bin/env bash
# Stage port/ bench/ tests/ jobs/ into the HF bucket under code/ (read by HF GPU jobs).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUCKET=${1:?Usage: scripts/push_code.sh hf://buckets/OWNER/BUCKET}
[[ "$BUCKET" =~ ^hf://buckets/[^/]+/[^/]+$ ]] || { echo "Expected an HF bucket URI" >&2; exit 2; }
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
rsync -a --exclude '__pycache__' "$ROOT"/{port,bench,tests,jobs} "$STAGE"/
hf buckets sync "$STAGE" "$BUCKET/code"
