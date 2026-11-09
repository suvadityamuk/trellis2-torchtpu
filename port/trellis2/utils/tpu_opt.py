"""
Runtime switches for the TPU-optimized configuration (all opt-in, all exact rewrites):

  TRELLIS_COMPILE_SS=1          torch.compile the sparse-structure flow transformer. Its input is a
                                fixed 16^3 grid for every image, so it compiles once (per batch size)
                                and removes per-op eager dispatch overhead.
  TRELLIS_CFG_BATCH=1           guided + unguided passes as one batch of 2 (samplers)
  TRELLIS_BUCKET=1              shape bucketing for the sparse decoders (utils/bucketing.py)
  TRELLIS_SHARE_NEIGHBOR_MAPS=1 reuse decoder neighbor tables across identical coordinates
  TRELLIS_ATTN_PAD_Q=<n>        exact query padding for TPU flash attention
  TRELLIS_FLOW_FAST=1           bucketed functional forward for the structured-latent flows
                                (models/flow_fast.py); TRELLIS_FLOW_COMPILE=1 compiles its pieces
"""
import os
import torch


def apply(pipe):
    # every transformer block shares one code object: TorchDynamo's default limit (8 compiled entries
    # per code object) would silently leave blocks 9-30 in eager mode
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.accumulated_cache_size_limit = 8192
    if os.environ.get('TRELLIS_COMPILE_SS', '0') == '1':
        # compile the 30 transformer blocks (all of the compute); the timestep embedder creates a CPU
        # tensor that TorchTPU's compiler rejects, and is negligible anyway
        for blk in pipe.models['sparse_structure_flow_model'].blocks:
            blk.forward = torch.compile(blk.forward, dynamic=False)
    return pipe
