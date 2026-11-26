import torch
from torch import Tensor, nn


class InputEncoder(nn.Module):
    """Encode a feature vector or masked sequence into one latent vector."""

    def __init__(self, input_dim: int, latent_dim: int = 32):
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError("input_dim and latent_dim must be positive")
        self.input_dim = input_dim
        self.projection = nn.Linear(input_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim not in (2, 3):
            raise ValueError("x must have shape [B,F] or [B,L,F]")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected {self.input_dim} features, got {x.shape[-1]}")
        if not torch.isfinite(x).all():
            raise ValueError("input contains NaN or infinity")
        encoded = self.norm(torch.tanh(self.projection(x)))
        if encoded.ndim == 2:
            if mask is not None:
                raise ValueError("mask is only supported for sequence input")
            return encoded
        if mask is None:
            return encoded.mean(dim=1)
        if mask.shape != encoded.shape[:2]:
            raise ValueError("mask must have shape [B,L]")
        weights = mask.to(device=x.device, dtype=encoded.dtype).unsqueeze(-1)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
