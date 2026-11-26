# Reproducible experiment protocol

## Evidence labels

Distinguish implemented code, automated test results, measured results, and planned studies. Do not equate theoretical FLOPs, edge counts, or expected depth with measured speed. Preserve negative, failed, and incomplete runs.

## Current scripts

- `pytest -q`: automated module and CPU smoke tests.
- `python examples/train_xor.py --seed 7`: single-seed XOR optimizer-runner; writes raw CSV only when executed. It is a smoke experiment, not evidence of generalization or convergence.
- `python -m benchmarks.bench_aggregation ...`: dense vs Top-K aggregation forward/backward timings with warm-up and environment details. It excludes topology search.

No generated result file is added without an actual run. The available repository editing interface does not execute Python, so test and measurement outcomes must come from CI or a local CPU run and must not be fabricated.

## Planned science comparison

Evaluate XOR, k-bit parity, copy, reversal, and a controlled long-distance dependency. Compare matched Transformer, static graph, dynamic topology with fixed operators, and full OSAK. Separate train/validation/test generators; fix and record seeds; match update, data, parameter and compute budgets as closely as possible; report mismatches. Aim for at least five seeds, save individual raw records and report mean and standard deviation. Include test loss/accuracy and length generalization, parameters, FLOP counting convention, latency median/dispersion, memory, gradient health, and machine/software metadata.
