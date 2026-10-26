from typing import *
import torch
import torch.nn as nn


def _polar_real(angles: torch.Tensor) -> torch.Tensor:
    """Real-valued replacement for torch.polar(1, angles): [..., F] -> [..., F, 2] (cos, sin)."""
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)


def _apply_rope_real(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """
    Same math as view_as_real(view_as_complex(x.float()) * phases) but without complex
    dtypes (a poor fit for TPU). x: [..., L, H, D]; phases: [L, D/2, 2] (cos, sin).
    """
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    cos, sin = phases[..., 0].unsqueeze(-2), phases[..., 1].unsqueeze(-2)
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.reshape(x.shape).to(x.dtype)


class RotaryPositionEmbedder(nn.Module):
    def __init__(
        self, 
        head_dim: int,
        dim: int = 3,
        rope_freq: Tuple[float, float] = (1.0, 10000.0)
    ):
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        self.freqs = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** (self.freqs))
        
    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        self.freqs = self.freqs.to(indices.device)
        phases = torch.outer(indices, self.freqs)
        phases = _polar_real(phases)
        return phases
    
    @staticmethod
    def apply_rotary_embedding(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        return _apply_rope_real(x, phases)
        
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            indices (torch.Tensor): [..., N, C] tensor of spatial positions
        Returns:
            [..., N, head_dim // 2, 2] (cos, sin) phases
        """
        assert indices.shape[-1] == self.dim, f"Last dim of indices must be {self.dim}"
        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1, 2)
        if phases.shape[-2] < self.head_dim // 2:
            padn = self.head_dim // 2 - phases.shape[-2]
            phases = torch.cat([phases, _polar_real(
                torch.zeros(*phases.shape[:-2], padn, device=phases.device)
            )], dim=-2)
        return phases
