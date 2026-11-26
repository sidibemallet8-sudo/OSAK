import torch
from torch import Tensor, nn


class ComputationalController(nn.Module):
    """Predict per-example halting hazards for adaptive-computation weighting."""

    def __init__(self, latent_dim: int = 32, max_steps: int = 6):
        super().__init__()
        if latent_dim < 1 or max_steps < 1:
            raise ValueError("latent_dim and max_steps must be positive")
        self.max_steps = max_steps
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, pooled_state: Tensor) -> Tensor:
        """Return halting probability in (0,1) for each batch item."""
        return torch.sigmoid(self.predictor(pooled_state)).squeeze(-1)
