import torch
from torch import Tensor, nn

from .controller import ComputationalController
from .encoder import InputEncoder
from .operators import AdaptiveOperatorEngine
from .topology import DynamicTopologyGenerator


class OSAK(nn.Module):
    """CPU-sized research prototype for jointly adaptive graph computation.

    The model performs a bounded number of recurrent message-passing steps.
    A learned halting distribution weights intermediate predictions (ACT-like).
    The graph is differentiable and dense; thresholded edge counts in the trace
    are diagnostics, not sparse-kernel execution or a speed guarantee.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 32,
        num_units: int = 8,
        max_steps: int = 6,
        halt_epsilon: float = 1e-4,
    ):
        super().__init__()
        if output_dim < 1 or not 0.0 < halt_epsilon < 1.0:
            raise ValueError("output_dim must be positive and halt_epsilon in (0,1)")
        self.latent_dim = latent_dim
        self.num_units = num_units
        self.max_steps = max_steps
        self.halt_epsilon = halt_epsilon
        self.encoder = InputEncoder(input_dim, latent_dim)
        self.topology = DynamicTopologyGenerator(latent_dim, num_units)
        self.operators = AdaptiveOperatorEngine(latent_dim)
        self.controller = ComputationalController(latent_dim, max_steps)
        self.units = nn.Parameter(torch.randn(num_units, latent_dim) * 0.02)
        self.message_scale = nn.Parameter(torch.tensor(0.2))
        self.output = nn.Linear(latent_dim, output_dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> dict[str, object]:
        encoded = self.encoder(x, mask=mask)
        batch_size = encoded.shape[0]
        state = self.units.unsqueeze(0) + encoded.unsqueeze(1)
        survival = encoded.new_ones(batch_size)
        weighted_readout = encoded.new_zeros(batch_size, self.latent_dim)
        halt_weights, halt_probs, edge_counts, operator_traces = [], [], [], []
        expected_steps = encoded.new_zeros(batch_size)

        for step in range(self.max_steps):
            adjacency, importance = self.topology(state)
            operator_values, operator_weights = self.operators(state)
            messages = torch.bmm(adjacency, state)
            state = state + self.message_scale * messages + operator_values
            pooled = (state * importance.unsqueeze(-1)).sum(dim=1)
            halt_prob = self.controller(pooled)

            if step == self.max_steps - 1:
                weight = survival
            else:
                weight = survival * halt_prob
            weighted_readout = weighted_readout + weight.unsqueeze(-1) * pooled
            expected_steps = expected_steps + weight * float(step + 1)
            survival = survival * (1.0 - halt_prob) if step < self.max_steps - 1 else survival * 0.0

            halt_weights.append(weight)
            halt_probs.append(halt_prob)
            edge_counts.append((adjacency >= (1.0 / self.num_units)).sum(dim=(-1, -2)))
            operator_traces.append(operator_weights)

        logits = self.output(weighted_readout)
        trace = {
            "halt_weights": torch.stack(halt_weights, dim=1),
            "halt_probabilities": torch.stack(halt_probs, dim=1),
            "expected_steps": expected_steps,
            "active_edge_counts": torch.stack(edge_counts, dim=1),
            "operator_weights": torch.stack(operator_traces, dim=1),
        }
        return {"logits": logits, "trace": trace}

    @staticmethod
    def parameter_count(model: nn.Module) -> int:
        """Count trainable parameters."""
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
