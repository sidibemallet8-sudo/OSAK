# OSAK

**Optimized Structural Adaptation Kernel** is a CPU-oriented research prototype for studying the joint adaptation of graph message passing, operator mixtures, and intermediate computation depth.

> Research code, not a validated state-of-the-art method. No performance results are claimed. Current graph and operator computations are dense, and all configured recurrent steps execute.

## Quick start (Windows 10 / CPU)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
pytest -q
python examples/train_xor.py
```

Install a PyTorch build appropriate for your Python and CPU environment if the default package command is unsuitable; see the official PyTorch installation selector.

## Model

```python
import torch
from osak import OSAK

model = OSAK(input_dim=2, output_dim=2, latent_dim=16, num_units=4, max_steps=3)
result = model(torch.tensor([[0.0, 1.0]]))
logits = result["logits"]
trace = result["trace"]
```

Inputs may be `[batch, features]` or `[batch, sequence_length, features]`. For sequences, an optional boolean mask marks valid positions. Sequence inputs are currently mean-pooled; this version is not a sequence-to-sequence model.

The trace exposes `halt_weights`, `halt_probabilities`, `expected_steps`, `active_edge_counts`, and `operator_weights`. These are diagnostics. `active_edge_counts` is thresholded dense adjacency, not sparse execution; `expected_steps` is a learned readout statistic, not measured latency reduction.

## Scientific paper and protocol

See [docs/OSAK_PAPER.md](docs/OSAK_PAPER.md) for a paper-style research proposal, mathematical description, limitations, baselines, and reproducibility protocol. It explicitly distinguishes proposed experiments from obtained results.

## Repository map

- `osak/`: independently testable encoder, topology, operators, controller, model.
- `examples/train_xor.py`: small CPU XOR smoke experiment.
- `tests/`: forward, masking, trace, and gradient tests.
- `docs/OSAK_PAPER.md`: paper-style description and experimental plan.
- `docs/EXPERIMENT_PROTOCOL.md`: experiment recording requirements.

## Current limitations / next steps

1. Build task generators and baselines for parity, copy, reversal, and long-distance dependencies.
2. Add compute-budget penalties and ablations, tuned only on validation data.
3. Add standardized parameter/FLOP/latency/memory logging and multiple random seeds.
4. Investigate actual early exit and sparse kernels before claiming runtime efficiency.
5. Review novelty against prior work and seek independent reproduction.

## License

MIT
