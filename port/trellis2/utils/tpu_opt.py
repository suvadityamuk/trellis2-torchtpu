"""
Runtime switches for the TPU-optimized configuration (all opt-in, all exact rewrites):

  TRELLIS_COMPILE_SS=1          torch.compile the sparse-structure flow transformer. Its input is a
                                fixed 16^3 grid for every image, so it compiles once (per batch size)
                                and removes per-op eager dispatch overhead.
  TRELLIS_CFG_BATCH=1           guided + unguided passes as one batch of 2 (samplers)
  TRELLIS_BUCKET=1              shape bucketing for the sparse decoders (utils/bucketing.py)
  TRELLIS_SHARE_NEIGHBOR_MAPS=1 reuse decoder neighbor tables across identical coordinates
  TRELLIS_ATTN_PAD_Q=<n>        exact query padding for TPU flash attention
"""
import os
import torch


def apply(pipe):
    if os.environ.get('TRELLIS_COMPILE_SS', '0') == '1':
        key = 'sparse_structure_flow_model'
        pipe.models[key] = torch.compile(pipe.models[key], dynamic=False)
    return pipe
