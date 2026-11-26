import torch
from torch import Tensor, nn


class AdaptiveOperatorEngine(nn.Module):
    """A pool of small contextual operators applied to latent units."""

    def __init__(self, latent_dim: int = 32, num_operators: int = 4):
        super().__init__()
        self.num_operators = num_operators
        self.operators = nn.ModuleList([
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU()),
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU()),
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Tanh()),
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Identity()),
        ])
        self.selector = nn.Linear(latent_dim, num_operators)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        weights = torch.softmax(self.selector(x), dim=-1)
        mixed = sum(weight * operator(x) for weight, operator in zip(weights.unbind(-1), self.operators))
        return mixed, weights
