#!/usr/bin/env bash
# HF Job entrypoint: set up the upstream CUDA env, then run the benchmark + parity tests.
# Env: RUN_TAG (results subdir), BENCH_ARGS (extra args), MODE (upstream|port|both|tests)
set -euxo pipefail
BUCKET=${BUCKET:-/mnt}
bash $BUCKET/code/jobs/gpu_setup.sh
rm -rf /work/bench && cp -r $BUCKET/code /work/bench && cd /work/bench
mkdir -p third_party && ln -sfn /work/TRELLIS.2 third_party/TRELLIS.2
OUT=$BUCKET/results/${RUN_TAG:-a100}
mkdir -p $OUT
nvidia-smi > $OUT/nvidia-smi.txt
pip freeze > $OUT/pip-freeze.txt
MODE=${MODE:-both}
has() { [ "$MODE" = both ] || [[ ",$MODE," == *",$1,"* ]]; }   # MODE: both | comma list of tests,upstream,port,parity

if has upstream && has parity; then
  BENCH_ARGS=${BENCH_ARGS:---num-images 8 --repeats 3 --record 8}
fi
if has tests; then
  # port kernels vs independent references, and vs the CUDA originals (flex_gemm / flash_attn / o_voxel)
  DEVICE=cuda python -m pytest -q tests 2>&1 | tee $OUT/tests${TAG_SUFFIX:-}.txt
fi
if has upstream; then
  ATTN_BACKEND=flash_attn SPARSE_ATTN_BACKEND=flash_attn SPARSE_CONV_BACKEND=flex_gemm \
    python bench/run_bench.py --impl upstream --device cuda --out $OUT/upstream ${BENCH_ARGS:-} 2>&1 | tee $OUT/upstream.log
fi
if has port; then
  ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=torch \
    python bench/run_bench.py --impl port --device cuda --out ${PORT_OUT:-$OUT/port} ${BENCH_ARGS:-} 2>&1 | tee $OUT/port.log
fi
if has parity; then
  # teacher-forced parity of the port vs upstream on the same GPU (isolates implementation from hardware)
  ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=torch \
    python bench/parity.py --require-complete --device cuda --records ${REF_DIR:-$OUT/upstream} --out $OUT/parity_port_cuda${TAG_SUFFIX:-}.json ${PARITY_ARGS:-} 2>&1 | tail -n 200 > $OUT/parity${TAG_SUFFIX:-}.log
fi
echo DONE
