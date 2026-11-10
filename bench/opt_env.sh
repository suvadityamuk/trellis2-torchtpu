# TPU-optimized configuration (every switch is an exact rewrite; see port/trellis2/utils/tpu_opt.py)
export ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=torch
export TRELLIS_CFG_BATCH=1 TRELLIS_BUCKET=1 TRELLIS_SHARE_NEIGHBOR_MAPS=1 TRELLIS_COMPILE_SS=1
export TRELLIS_FLOW_FAST=1 TRELLIS_FLOW_COMPILE=1 TRELLIS_ATTN_PAD_Q=2048
OPT_ARGS="--decode-offload --offload-min-tokens 15000"   # default fp32 matmul precision, as in the initial port
