import torch
from torch import Tensor, nn


class DynamicTopologyGenerator(nn.Module):
    """Generate context-dependent, differentiable edge weights between units."""

    def __init__(self, latent_dim: int = 32, num_units: int = 8):
        super().__init__()
        if latent_dim < 1 or num_units < 1:
            raise ValueError("latent_dim and num_units must be positive")
        self.num_units = num_units
        self.query = nn.Linear(latent_dim, latent_dim, bias=False)
        self.key = nn.Linear(latent_dim, latent_dim, bias=False)
        self.unit_scorer = nn.Linear(latent_dim, 1)
        self.scale = latent_dim ** -0.5

    def forward(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        """Return row-normalized adjacency [B,N,N] and node importance [B,N]."""
        if nodes.ndim != 3 or nodes.shape[1] != self.num_units:
            raise ValueError("nodes must have shape [batch, num_units, latent_dim]")
        q, k = self.query(nodes), self.key(nodes)
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        adjacency = torch.softmax(logits, dim=-1)
        importance = torch.softmax(self.unit_scorer(nodes).squeeze(-1), dim=-1)
        return adjacency, importance
