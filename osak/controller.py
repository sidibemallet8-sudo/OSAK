import torch
from torch import Tensor, nn


class ComputationalController(nn.Module):
    """Predict a per-example halt hazard from the current recurrent state."""

    def __init__(self, latent_dim: int = 32, max_steps: int = 6):
        super().__init__()
        if latent_dim < 1 or max_steps < 1:
            raise ValueError("latent_dim and max_steps must be positive")
        self.max_steps = max_steps
        self.predictor = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))

    def forward(self, current_state: Tensor) -> Tensor:
        if current_state.ndim != 2:
            raise ValueError("controller input must have shape [B,D]")
        return torch.sigmoid(self.predictor(current_state)).squeeze(-1)
