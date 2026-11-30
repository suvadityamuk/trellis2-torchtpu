from typing import *
import os
import torch

# Opt-in: run the conditional and unconditional passes as one batch of 2 (same math, half the model
# calls, larger matmuls). Upstream runs them as two separate batch-1 forwards.
CFG_BATCH = os.environ.get('TRELLIS_CFG_BATCH', '0') == '1'


def _dup_batch(x, other=None):
    """Stack x with `other` (default: x itself) along the batch dim. Supports dense and sparse."""
    other = x if other is None else other
    if hasattr(x, 'coords'):
        from ...modules.sparse import SparseTensor
        c2 = other.coords.clone()
        c2[:, 0] += x.shape[0]
        return SparseTensor(feats=torch.cat([x.feats, other.feats], dim=0), coords=torch.cat([x.coords, c2], dim=0))
    return torch.cat([x, other], dim=0)


def _split_batch(x, like):
    """Inverse of _dup_batch for the model output: (first half, second half), shaped like `like`."""
    if hasattr(x, 'coords'):
        n = like.feats.shape[0]
        return like.replace(x.feats[:n]), like.replace(x.feats[n:])
    b = like.shape[0]
    return x[:b], x[b:]


class ClassifierFreeGuidanceSamplerMixin:
    """
    A mixin class for samplers that apply classifier-free guidance.
    """

    def _batched_pos_neg(self, model, x_t, t, cond, neg_cond, **kwargs):
        # The batch-2 sparse input is rebuilt from a cached template so its spatial cache (layout,
        # RoPE phases) is computed once per sampling run instead of every step.
        if hasattr(x_t, 'coords'):
            entry = x_t.get_spatial_cache('cfg_batch_template')
            if entry is None or entry[0] is not x_t.coords or entry[1] is not model:
                x2 = _dup_batch(x_t)
                x_t.register_spatial_cache('cfg_batch_template', (x_t.coords, model, x2))
            else:
                x2 = entry[2].replace(torch.cat([x_t.feats, x_t.feats], dim=0))
        else:
            x2 = _dup_batch(x_t)
        kw2 = {k: (_dup_batch(v) if isinstance(v, torch.Tensor) or hasattr(v, 'coords') else v) for k, v in kwargs.items()}
        pred = super()._inference_model(model, x2, t, torch.cat([cond, neg_cond], dim=0), **kw2)
        return _split_batch(pred, x_t)

    def _inference_model(self, model, x_t, t, cond, neg_cond, guidance_strength, guidance_rescale=0.0, **kwargs):
        if guidance_strength == 1:
            return super()._inference_model(model, x_t, t, cond, **kwargs)
        elif guidance_strength == 0:
            return super()._inference_model(model, x_t, t, neg_cond, **kwargs)
        else:
            if CFG_BATCH:
                pred_pos, pred_neg = self._batched_pos_neg(model, x_t, t, cond, neg_cond, **kwargs)
            else:
                pred_pos = super()._inference_model(model, x_t, t, cond, **kwargs)
                pred_neg = super()._inference_model(model, x_t, t, neg_cond, **kwargs)
            pred = guidance_strength * pred_pos + (1 - guidance_strength) * pred_neg

            # CFG rescale
            if guidance_rescale > 0:
                x_0_pos = self._pred_to_xstart(x_t, t, pred_pos)
                x_0_cfg = self._pred_to_xstart(x_t, t, pred)
                std_pos = x_0_pos.std(dim=list(range(1, x_0_pos.ndim)), keepdim=True)
                std_cfg = x_0_cfg.std(dim=list(range(1, x_0_cfg.ndim)), keepdim=True)
                x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
                x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
                pred = self._xstart_to_pred(x_t, t, x_0)

            return pred
