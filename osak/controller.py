import torch
from torch import Tensor, nn


class ComputationalController(nn.Module):
    """Learn a differentiable stopping probability for each sample."""

    def __init__(self, latent_dim: int = 32, max_steps: int = 6):
        super().__init__()
        self.max_steps = max_steps
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.predictor(x)).squeeze(-1)
