import torch
from torch import Tensor, nn

from .controller import ComputationalController
from .encoder import InputEncoder
from .operators import AdaptiveOperatorEngine
from .topology import DynamicTopologyGenerator, sparse_neighbor_aggregate


class OSAK(nn.Module):
    """CPU-sized adaptive sparse graph model; see docs for scientific limits."""

    def __init__(self, input_dim: int, output_dim: int, latent_dim: int = 32,
                 num_units: int = 8, max_steps: int = 6, k_neighbors: int = 4,
                 halt_threshold: float = 0.5):
        super().__init__()
        if output_dim < 1 or not 0 < halt_threshold < 1:
            raise ValueError("output_dim must be positive and halt_threshold in (0,1)")
        self.latent_dim, self.num_units, self.max_steps = latent_dim, num_units, max_steps
        self.halt_threshold = halt_threshold
        self.encoder = InputEncoder(input_dim, latent_dim)
        self.topology = DynamicTopologyGenerator(latent_dim, num_units, k_neighbors)
        self.operators = AdaptiveOperatorEngine(latent_dim)
        self.controller = ComputationalController(latent_dim, max_steps)
        self.units = nn.Parameter(torch.randn(num_units, latent_dim) * 0.02)
        self.message_scale = nn.Parameter(torch.tensor(0.2))
        self.output = nn.Linear(latent_dim, output_dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> dict[str, object]:
        encoded = self.encoder(x, mask)
        batch = encoded.shape[0]
        state = self.units.unsqueeze(0) + encoded.unsqueeze(1)
        done = torch.zeros(batch, dtype=torch.bool, device=encoded.device)
        survival = encoded.new_ones(batch)
        readout = encoded.new_zeros(batch, self.latent_dim)
        eval_logits = encoded.new_zeros(batch, self.output.out_features)
        expected_steps = encoded.new_zeros(batch)
        steps_executed = torch.zeros(batch, dtype=torch.long, device=encoded.device)
        trace = {key: [] for key in ("halt_weights", "halt_probabilities", "neighbor_indices", "edge_weights", "operator_weights")}

        for step in range(self.max_steps):
            active = (torch.arange(batch, device=encoded.device) if self.training
                      else torch.nonzero(~done, as_tuple=False).flatten())
            if active.numel() == 0:
                break
            h = state.index_select(0, active)
            indices, edges, importance = self.topology(h)
            messages = sparse_neighbor_aggregate(h, indices, edges)
            op_values, op_weights = self.operators(h)
            next_state = h + self.message_scale * messages + op_values
            pooled = (next_state * importance.unsqueeze(-1)).sum(dim=1)
            halt = self.controller(pooled)
            last = step == self.max_steps - 1

            if self.training:
                mass = survival.index_select(0, active)
                halt_mass = mass if last else mass * halt
                readout = readout.index_add(0, active, halt_mass.unsqueeze(-1) * pooled)
                expected_steps = expected_steps.index_add(0, active, halt_mass * float(step + 1))
                survival = survival.index_add(0, active, -halt_mass)
                steps_executed[active] = step + 1
                recorded_mass = halt_mass
            else:
                should_halt = (halt >= self.halt_threshold) | last
                halted = active[should_halt]
                eval_logits = eval_logits.index_copy(0, halted, self.output(pooled[should_halt]))
                expected_steps[halted] = float(step + 1)
                done[halted] = True
                steps_executed[active] = step + 1
                recorded_mass = should_halt.to(encoded.dtype)

            state = state.index_copy(0, active, next_state)
            full_indices = torch.full((batch, self.num_units, self.topology.k_neighbors), -1,
                                      dtype=torch.long, device=encoded.device).index_copy(0, active, indices)
            full_edges = encoded.new_zeros(batch, self.num_units, self.topology.k_neighbors).index_copy(0, active, edges)
            full_ops = encoded.new_zeros(batch, self.num_units, self.operators.num_operators).index_copy(0, active, op_weights)
            full_mass = encoded.new_zeros(batch).index_copy(0, active, recorded_mass)
            full_halt = encoded.new_zeros(batch).index_copy(0, active, halt)
            for key, value in (("neighbor_indices", full_indices), ("edge_weights", full_edges),
                               ("operator_weights", full_ops), ("halt_weights", full_mass),
                               ("halt_probabilities", full_halt)):
                trace[key].append(value)

        logits = self.output(readout) if self.training else eval_logits
        trace.update({"expected_steps": expected_steps, "steps_executed": steps_executed})
        return {"logits": logits, "trace": {key: (torch.stack(value, dim=1) if isinstance(value, list) else value)
                                                 for key, value in trace.items()}}

    @staticmethod
    def parameter_count(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
