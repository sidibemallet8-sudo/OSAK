import torch
from torch import Tensor, nn


class AdaptiveOperatorEngine(nn.Module):
    """Per-unit soft mixture of four learned operator candidates."""

    def __init__(self, latent_dim: int = 32, num_operators: int = 4):
        super().__init__()
        if latent_dim < 1 or num_operators != 4:
            raise ValueError("latent_dim must be positive; this implementation has four operators")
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
            raise ValueError("nodes must have shape [B,N,D]")
        weights = torch.softmax(self.selector(nodes), dim=-1)
        values = torch.stack([operator(nodes) for operator in self.operators], dim=-2)
        return (values * weights.unsqueeze(-1)).sum(dim=-2), weights
