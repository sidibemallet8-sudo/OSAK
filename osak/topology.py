import torch
from torch import Tensor, nn


class DynamicTopologyGenerator(nn.Module):
    """Predict sparse directed adjacency weights between latent units."""

    def __init__(self, latent_dim: int = 32, num_units: int = 8):
        super().__init__()
        self.num_units = num_units
        self.unit_projection = nn.Linear(latent_dim, num_units)
        self.edge_logits = nn.Linear(latent_dim, num_units * num_units)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        batch = x.shape[0]
        unit_scores = torch.softmax(self.unit_projection(x), dim=-1)
        logits = self.edge_logits(x).view(batch, self.num_units, self.num_units)
        logits = logits + torch.eye(self.num_units, device=x.device).unsqueeze(0) * 0.5
        adjacency = torch.sigmoid(logits)
        return adjacency, unit_scores
