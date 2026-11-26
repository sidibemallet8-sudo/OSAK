import torch
from torch import Tensor, nn


def sparse_neighbor_aggregate(states: Tensor, neighbor_indices: Tensor, edge_weights: Tensor) -> Tensor:
    """Weighted Top-K neighbor aggregation using gather (no dense adjacency).

    Shapes: states [B,N,D], indices [B,N,K], weights [B,N,K]. Rows whose
    selected weights sum to zero return zero. Gradients flow through states
    and weights, but not through discrete neighbor indices.
    """
    if states.ndim != 3 or neighbor_indices.ndim != 3 or edge_weights.ndim != 3:
        raise ValueError("all inputs must be rank-3 tensors")
    batch, n_units, dim = states.shape
    if neighbor_indices.shape[:2] != (batch, n_units) or edge_weights.shape != neighbor_indices.shape:
        raise ValueError("indices and weights must have matching [B,N,K] shapes")
    if neighbor_indices.dtype != torch.long:
        raise TypeError("neighbor_indices must be torch.long")
    if any(t.device != states.device for t in (neighbor_indices, edge_weights)):
        raise ValueError("all inputs must be on the same device")
    if not torch.isfinite(states).all() or not torch.isfinite(edge_weights).all():
        raise ValueError("states and weights must be finite")
    k = neighbor_indices.shape[-1]
    if k == 0:
        return states.new_zeros(batch, n_units, dim)
    if torch.any((neighbor_indices < 0) | (neighbor_indices >= n_units)):
        raise IndexError("neighbor index outside [0,N)")
    expanded = states.unsqueeze(1).expand(batch, n_units, n_units, dim)
    gathered = torch.gather(expanded, 2, neighbor_indices.unsqueeze(-1).expand(batch, n_units, k, dim))
    denom = edge_weights.sum(dim=-1, keepdim=True)
    eps = torch.finfo(edge_weights.dtype).tiny
    normalized = torch.where(denom > eps, edge_weights / denom.clamp_min(eps), torch.zeros_like(edge_weights))
    return (gathered * normalized.unsqueeze(-1)).sum(dim=2)


class DynamicTopologyGenerator(nn.Module):
    """Exact row-wise Top-K selection with O(B*N) score working memory.

    Candidate scoring is still O(B*N*N*D) compute. Only selected edge indices
    and differentiable selected weights are retained for message passing.
    """

    def __init__(self, latent_dim: int = 32, num_units: int = 8, k_neighbors: int = 4):
        super().__init__()
        if latent_dim < 1 or num_units < 1 or k_neighbors < 0:
            raise ValueError("latent_dim/num_units must be positive and k_neighbors nonnegative")
        self.latent_dim = latent_dim
        self.num_units = num_units
        self.k_neighbors = min(k_neighbors, num_units)
        self.edge_logits = nn.Linear(latent_dim, latent_dim, bias=False)
        self.unit_scorer = nn.Linear(latent_dim, 1)
        self.scale = latent_dim ** -0.5

    def forward(self, nodes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if nodes.ndim != 3 or nodes.shape[1:] != (self.num_units, self.latent_dim):
            raise ValueError("nodes must have shape [B,N,D] matching topology configuration")
        if not torch.isfinite(nodes).all():
            raise ValueError("node states contain NaN or infinity")
        batch, n_units, _ = nodes.shape
        importance = torch.softmax(self.unit_scorer(nodes).squeeze(-1), dim=-1)
        k = self.k_neighbors
        if k == 0:
            return (torch.empty(batch, n_units, 0, dtype=torch.long, device=nodes.device),
                    nodes.new_empty(batch, n_units, 0), importance)
        queries = self.edge_logits(nodes)
        indices_by_source, weights_by_source = [], []
        for source in range(n_units):
            scores = torch.einsum("bd,bnd->bn", queries[:, source], nodes) * self.scale
            values, indices = torch.topk(scores, k, dim=-1, sorted=True)
            indices_by_source.append(indices)
            weights_by_source.append(torch.softmax(values, dim=-1))
        return torch.stack(indices_by_source, 1), torch.stack(weights_by_source, 1), importance

    @torch.no_grad()
    def dense_adjacency(self, nodes: Tensor) -> Tensor:
        """Reconstruct dense adjacency for diagnostics only; never used in forward."""
        indices, weights, _ = self(nodes)
        dense = nodes.new_zeros(nodes.shape[0], self.num_units, self.num_units)
        if self.k_neighbors:
            dense.scatter_(-1, indices, weights)
        return dense
