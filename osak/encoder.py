import torch
from torch import Tensor, nn


class InputEncoder(nn.Module):
    """Encode vectors or sequences into a small common latent space."""

    def __init__(self, input_dim: int, latent_dim: int = 32):
        super().__init__()
        self.projection = nn.Linear(input_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim == 2:
            x = x.unsqueeze(-1) if self.projection.in_features == 1 else x
        elif x.ndim == 3:
            x = x.mean(dim=1)
        return self.norm(torch.tanh(self.projection(x)))
