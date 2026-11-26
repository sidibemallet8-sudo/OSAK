import torch
from torch import Tensor, nn


class AdaptiveOperatorEngine(nn.Module):
    """Contextual mixture of lightweight nonlinear and linear operators."""

    def __init__(self, latent_dim: int = 32, num_operators: int = 4):
        super().__init__()
        if num_operators != 4:
            raise ValueError("the current operator pool has exactly four operators")
        self.num_operators = num_operators
        self.operators = nn.ModuleList([
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU()),
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU()),
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Tanh()),
            nn.Linear(latent_dim, latent_dim),
        ])
        self.selector = nn.Linear(latent_dim, num_operators)

    def forward(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        if nodes.ndim != 3:
            raise ValueError("nodes must have shape [batch, units, latent_dim]")
        weights = torch.softmax(self.selector(nodes), dim=-1)
        candidates = torch.stack([operator(nodes) for operator in self.operators], dim=-2)
        mixed = (candidates * weights.unsqueeze(-1)).sum(dim=-2)
        return mixed, weights
