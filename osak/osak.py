import torch
from torch import Tensor, nn

from .encoder import InputEncoder
from .topology import DynamicTopologyGenerator
from .operators import AdaptiveOperatorEngine
from .controller import ComputationalController


class OSAK(nn.Module):
    """Optimized Structural Adaptation Kernel: adaptive depth, topology and operators."""

    def __init__(self, input_dim: int, output_dim: int, latent_dim: int = 32,
                 num_units: int = 8, max_steps: int = 6, edge_threshold: float = 0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_units = num_units
        self.max_steps = max_steps
        self.edge_threshold = edge_threshold
        self.encoder = InputEncoder(input_dim, latent_dim)
        self.topology = DynamicTopologyGenerator(latent_dim, num_units)
        self.operators = AdaptiveOperatorEngine(latent_dim, num_operators=4)
        self.controller = ComputationalController(latent_dim, max_steps)
        self.units = nn.Parameter(torch.randn(num_units, latent_dim) * 0.02)
        self.output = nn.Linear(latent_dim * num_units, output_dim)

    def forward(self, x: Tensor) -> dict:
        encoded = self.encoder(x)
        adjacency, unit_scores = self.topology(encoded)
        active_edges = (adjacency >= self.edge_threshold).float()
        operator_weights = []
        stop_prob = self.controller(encoded)

        state = self.units.unsqueeze(0).expand(encoded.shape[0], -1, -1).clone()
        state = state + encoded.unsqueeze(1)
        trace = []
        continued = torch.ones(encoded.shape[0], dtype=torch.bool, device=x.device)

        for step in range(self.max_steps):
            mixed, weights = self.operators(state.mean(dim=1))
            operator_weights.append(weights.detach())

            message = torch.bmm(adjacency, state)
            # Mean aggregation of active incoming edges.
            denominator = active_edges.sum(dim=-1, keepdim=True).clamp_min(1.0)
            aggregated = message / denominator
            state = continued[:, None, None] * (state + 0.2 * aggregated) + (~continued[:, None, None]) * state

            step_stop = (step + 1) >= self.max_steps
            step_stop = step_stop | (torch.rand_like(stop_prob) < stop_prob)
            trace.append(step_stop.detach())
            continued = continued & ~step_stop

        final = state.mean(dim=1) + mixed
        logits = self.output(final.reshape(final.shape[0], -1))
        structural_trace = {
            "active_edges": active_edges,
            "unit_scores": unit_scores,
            "operator_weights": operator_weights,
            "stop_probability": stop_prob,
            "steps_completed": torch.stack(trace).sum(dim=0).detach() if trace else torch.tensor([]),
        }
        return {"logits": logits, "trace": structural_trace}
