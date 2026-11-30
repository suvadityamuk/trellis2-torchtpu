"""
TPU-optimized forward for the structured-latent flow transformers (opt-in: TRELLIS_FLOW_FAST=1).

Same math as SLatFlowModel.forward / ModulatedSparseTransformerCrossBlock, restructured so that
torch.compile can produce one XLA program per piece that every block and every asset reuses:

* Tokens are padded to a bucketed length (utils/bucketing.py). Padding forms its own batch segment.
  Attention runs per segment (exactly as the varlen backend does), so real tokens never attend to
  padding and no attention mask is needed (TorchTPU 0.2.0's masked SDPA returns NaN).
* Each block is three pure-tensor functions split at the two attention calls; block weights are
  passed as inputs, so one compiled graph serves all 30 blocks (no per-module guards).
* Per-segment modulation is expanded with a static one-hot matmul instead of per-segment Python
  slicing, so nothing in the compiled graphs depends on the real token count.
* Attention itself runs eagerly at the exact segment lengths (one cheap per-op program per new size).

TRELLIS_FLOW_COMPILE=1 additionally wraps the three pieces in torch.compile (used on TPU).
"""
import os
import torch
import torch.nn.functional as F
from ..utils import bucketing as BK
from ..modules.attention.rope import _polar_real, _apply_rope_real

FAST = os.environ.get('TRELLIS_FLOW_FAST', '0') == '1'
COMPILE = os.environ.get('TRELLIS_FLOW_COMPILE', '0') == '1'


def _ln32(x, w=None, b=None, eps=1e-6):
    return F.layer_norm(x.float(), x.shape[-1:], w, b, eps).to(x.dtype)


def _rms(x, gamma, scale):
    return (F.normalize(x.float(), dim=-1) * gamma * scale).to(x.dtype)


def _expand(onehot, m):
    # [Tb, B+1] @ [B+1, K] -> [Tb, K]: per-token copy of its segment's vector (exact: one-hot rows)
    return onehot @ torch.cat([m, m.new_zeros(1, m.shape[1])], dim=0)


def piece_pre(feats, onehot, mod, phases, w_qkv, b_qkv, g_q, g_k, rms_scale: float, H: int):
    """modulation expansion, norm1 + modulate, qkv projection, qk RMS norm, RoPE."""
    me = _expand(onehot, mod)                                           # [Tb, 6C]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = me.chunk(6, dim=1)
    h = _ln32(feats) * (1 + scale_msa) + shift_msa
    qkv = F.linear(h, w_qkv, b_qkv).reshape(feats.shape[0], 3, H, -1)
    q, k, v = qkv.unbind(dim=1)
    q, k = _rms(q, g_q, rms_scale), _rms(k, g_k, rms_scale)
    q, k = _apply_rope_real(q, phases), _apply_rope_real(k, phases)
    return q, k, v, me


def piece_mid(feats, attn, me, w_o, b_o, n2_w, n2_b, w_q, b_q, g_q, cond, w_kv, b_kv, g_k, rms_scale: float, H: int):
    """self-attn output + gate + residual, norm2, cross-attn q / kv projections and RMS norms."""
    gate_msa = me.chunk(6, dim=1)[2]
    feats = feats + F.linear(attn.reshape(feats.shape[0], -1), w_o, b_o) * gate_msa
    h = _ln32(feats, n2_w, n2_b)
    q = _rms(F.linear(h, w_q, b_q).reshape(feats.shape[0], H, -1), g_q, rms_scale)
    kv = F.linear(cond, w_kv, b_kv).reshape(*cond.shape[:2], 2, H, -1)
    k, v = kv.unbind(dim=2)
    return feats, q, _rms(k, g_k, rms_scale), v


def piece_post(feats, cross, me, w_o, b_o, w1, b1, w2, b2):
    """cross-attn output + residual, norm3 + modulate, MLP, gate + residual."""
    _, _, _, shift_mlp, scale_mlp, gate_mlp = me.chunk(6, dim=1)
    feats = feats + F.linear(cross.reshape(feats.shape[0], -1), w_o, b_o)
    h = _ln32(feats) * (1 + scale_mlp) + shift_mlp
    h = F.linear(F.gelu(F.linear(h, w1, b1), approximate='tanh'), w2, b2)
    return feats + h * gate_mlp


_PIECES = None


def _pieces():
    global _PIECES
    if _PIECES is None:
        if COMPILE:
            _PIECES = tuple(torch.compile(f, dynamic=False, fullgraph=True) for f in (piece_pre, piece_mid, piece_post))
        else:
            _PIECES = (piece_pre, piece_mid, piece_post)
    return _PIECES


def _self_attention(q, k, v, segs):
    """Per-segment SDPA (exact varlen semantics), segments = [(start, stop), ...] incl. the padding one."""
    outs = []
    for s, e in segs:
        o = F.scaled_dot_product_attention(q[s:e].transpose(0, 1).unsqueeze(0), k[s:e].transpose(0, 1).unsqueeze(0),
                                           v[s:e].transpose(0, 1).unsqueeze(0))
        outs.append(o[0].transpose(0, 1))
    return torch.cat(outs, dim=0)


def _cross_attention(q, k, v, segs, n_real_segs):
    """Segment b attends to context b; the padding segment gets zeros."""
    outs = []
    for b, (s, e) in enumerate(segs):
        if b < n_real_segs:
            o = F.scaled_dot_product_attention(q[s:e].transpose(0, 1).unsqueeze(0), k[b].transpose(0, 1).unsqueeze(0),
                                               v[b].transpose(0, 1).unsqueeze(0))
            outs.append(o[0].transpose(0, 1))
        else:
            outs.append(q.new_zeros(e - s, q.shape[1], v.shape[-1]))
    return torch.cat(outs, dim=0)


class _Prep:
    """Per-coordinate-set state reused across the sampler's steps (padding, one-hot, RoPE phases)."""
    def __init__(self, model, h):
        coords = h.coords
        layout = h.layout
        self.B = len(layout)
        self.T = coords.shape[0]
        self.Tb = BK.bucket(self.T)
        self.segs = [(sl.start, sl.stop) for sl in layout] + [(self.T, self.Tb)]
        seg = torch.full((self.Tb,), self.B, dtype=torch.long, device=coords.device)
        for b, (s, e) in enumerate(self.segs[:-1]):
            seg[s:e] = b
        self.onehot = F.one_hot(seg, self.B + 1).to(model.dtype)
        rope = model.blocks[0].self_attn.rope
        pc = torch.cat([coords[:, 1:], coords.new_zeros(self.Tb - self.T, coords.shape[1] - 1)], dim=0)
        phases = rope._get_phases(pc.reshape(-1)).reshape(self.Tb, -1, 2)
        if phases.shape[-2] < rope.head_dim // 2:
            padn = rope.head_dim // 2 - phases.shape[-2]
            phases = torch.cat([phases, _polar_real(torch.zeros(self.Tb, padn, device=phases.device))], dim=-2)
        self.phases = phases



def fast_forward(model, x, t, cond, concat_cond=None):
    from ..modules import sparse as sp
    from ..modules.utils import manual_cast
    if concat_cond is not None:
        x = sp.sparse_cat([x, concat_cond], dim=-1)
    h = model.input_layer(x)
    h = manual_cast(h, model.dtype)
    t_emb = model.t_embedder(t)
    if model.share_mod:
        t_emb = model.adaLN_modulation(t_emb)
    t_emb = manual_cast(t_emb, model.dtype)
    cond = manual_cast(cond, model.dtype)
    assert model.share_mod and model.pe_mode == 'rope' and model.qk_rms_norm and model.qk_rms_norm_cross

    # Feature replacements share the spatial cache. Coordinate replacements may share it too.
    entry = h.get_spatial_cache('flow_fast_prep')
    if entry is None or entry[0] is not h.coords or entry[1] is not model or entry[2] != model.dtype:
        prep = _Prep(model, h)
        h.register_spatial_cache('flow_fast_prep', (h.coords, model, model.dtype, prep))
    else:
        prep = entry[3]
    feats = torch.cat([h.feats, h.feats.new_zeros(prep.Tb - prep.T, h.feats.shape[1])], dim=0)
    pre, mid, post = _pieces()
    for blk in model.blocks:
        sa, ca, mlp = blk.self_attn, blk.cross_attn, blk.mlp.mlp
        H = sa.num_heads
        mod = (blk.modulation + t_emb).type(t_emb.dtype)
        q, k, v, me = pre(feats, prep.onehot, mod, prep.phases, sa.to_qkv.weight, sa.to_qkv.bias,
                          sa.q_rms_norm.gamma, sa.k_rms_norm.gamma, sa.q_rms_norm.scale, H)
        attn = _self_attention(q, k, v, prep.segs)
        feats, q2, k2, v2 = mid(feats, attn, me, sa.to_out.weight, sa.to_out.bias, blk.norm2.weight, blk.norm2.bias,
                                ca.to_q.weight, ca.to_q.bias, ca.q_rms_norm.gamma, cond, ca.to_kv.weight, ca.to_kv.bias,
                                ca.k_rms_norm.gamma, ca.q_rms_norm.scale, H)
        cross = _cross_attention(q2, k2, v2, prep.segs, prep.B)
        feats = post(feats, cross, me, ca.to_out.weight, ca.to_out.bias, mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias)
    h = h.replace(feats[:prep.T])
    h = manual_cast(h, x.dtype)
    h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
    return model.out_layer(h)
